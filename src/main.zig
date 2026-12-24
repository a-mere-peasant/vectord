const std = @import("std");
const vectord = @import("vectord");

const net = std.Io.net;
const posix = std.posix;

/// Used when no socket path is given on the command line.
const default_socket_path = "/tmp/vectord.sock";

/// Write end of the self-pipe used by the shutdown signal handler. Signal
/// handlers may only perform async-signal-safe work, so they write one byte
/// and let the accept loop do the actual shutdown.
var shutdown_pipe: [2]posix.fd_t = .{ -1, -1 };

/// Tracks connections so shutdown can interrupt idle clients and wait for all
/// connection threads to finish before the server is deinitialized.
const ConnectionSet = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    idle: std.Io.Condition = .init,
    fds: std.ArrayList(posix.fd_t) = .empty,
    active: usize = 0,
    shutting_down: bool = false,

    fn init(io: std.Io) ConnectionSet {
        return .{ .io = io };
    }

    fn deinit(cs: *ConnectionSet, gpa: std.mem.Allocator) void {
        cs.fds.deinit(gpa);
    }

    /// Registers a socket before its thread is spawned. Returns false once
    /// shutdown has begun, in which case the caller must close the socket.
    fn register(cs: *ConnectionSet, gpa: std.mem.Allocator, fd: posix.fd_t) !bool {
        cs.mutex.lockUncancelable(cs.io);
        defer cs.mutex.unlock(cs.io);

        if (cs.shutting_down) return false;
        try cs.fds.append(gpa, fd);
        cs.active += 1;
        return true;
    }

    /// Removes a socket from the shutdown list. Called before its fd is
    /// closed, so shutdown never touches a reused descriptor.
    fn unregister(cs: *ConnectionSet, fd: posix.fd_t) void {
        cs.mutex.lockUncancelable(cs.io);
        defer cs.mutex.unlock(cs.io);

        for (cs.fds.items, 0..) |candidate, i| {
            if (candidate == fd) {
                _ = cs.fds.swapRemove(i);
                return;
            }
        }
    }

    /// Marks one connection thread fully finished, after its socket is closed.
    fn finish(cs: *ConnectionSet) void {
        cs.mutex.lockUncancelable(cs.io);
        defer cs.mutex.unlock(cs.io);

        std.debug.assert(cs.active > 0);
        cs.active -= 1;
        cs.idle.signal(cs.io);
    }

    /// Stops accepting new connections and wakes every connection thread
    /// blocked on a read or write. `shutdown(2)` leaves the fd open, so the
    /// owning thread remains responsible for closing it.
    fn beginShutdown(cs: *ConnectionSet) void {
        cs.mutex.lockUncancelable(cs.io);
        defer cs.mutex.unlock(cs.io);

        cs.shutting_down = true;
        for (cs.fds.items) |fd| {
            _ = posix.system.shutdown(fd, posix.SHUT.RDWR);
        }
    }

    fn wait(cs: *ConnectionSet) void {
        cs.mutex.lockUncancelable(cs.io);
        defer cs.mutex.unlock(cs.io);

        while (cs.active > 0) {
            cs.idle.waitUncancelable(cs.io, &cs.mutex);
        }
    }
};

fn onShutdownSignal(_: posix.SIG) callconv(.c) void {
    const byte = [1]u8{1};
    _ = posix.system.write(shutdown_pipe[1], &byte, 1);
}

fn printUsage() void {
    std.debug.print(
        "usage: vectord [--data-dir DIR] [--wal-sync=MODE] [socket-path]\n" ++
            "  --data-dir DIR     enable snapshot + WAL persistence in DIR\n" ++
            "  --wal-sync=MODE    WAL durability: page-cache (default), periodic, fsync, io_uring\n" ++
            "  --fsync            compatibility alias for --wal-sync=fsync\n" ++
            "  socket-path        Unix socket path (default: {s})\n",
        .{default_socket_path},
    );
}

fn parseWalSync(value: []const u8) ?vectord.store.WalSync {
    if (std.mem.eql(u8, value, "page-cache")) return .page_cache;
    if (std.mem.eql(u8, value, "periodic")) return .periodic;
    if (std.mem.eql(u8, value, "fsync")) return .fsync;
    if (std.mem.eql(u8, value, "io_uring")) return .io_uring;
    return null;
}

/// `vectord [--data-dir DIR] [--wal-sync=MODE] [socket-path]`
///
/// Runs in the foreground on a Unix domain socket, serving the line protocol
/// defined in `proto.zig` with one thread per connection. Commands share the
/// database through the `proto.Server` lock.
///
/// With `--data-dir`, the server restores the snapshot/WAL at startup, logs
/// every mutation, checkpoints periodically, and writes a final snapshot on
/// graceful shutdown. Without it, the server is pure in-memory.
///
/// SIGINT and SIGTERM trigger a graceful shutdown: stop accepting, wake active
/// connections, wait for their threads, close the listener, and remove the
/// socket path.
pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var exit_code: u8 = 0;
    // Declared early so it runs after the resource-cleanup defers.
    defer if (exit_code != 0) std.process.exit(exit_code);

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var socket_path: []const u8 = default_socket_path;
    var socket_set = false;
    var data_dir: ?[]const u8 = null;
    var wal_sync: vectord.store.WalSync = .page_cache;
    var wal_sync_set = false;

    var arg_i: usize = 1;
    while (arg_i < args.len) : (arg_i += 1) {
        const arg = args[arg_i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        }
        if (std.mem.eql(u8, arg, "--data-dir")) {
            arg_i += 1;
            if (arg_i >= args.len) {
                printUsage();
                std.process.exit(2);
            }
            data_dir = args[arg_i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--fsync")) {
            wal_sync = .fsync;
            wal_sync_set = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--wal-sync") or std.mem.startsWith(u8, arg, "--wal-sync=")) {
            const value: []const u8 = if (std.mem.eql(u8, arg, "--wal-sync")) blk: {
                arg_i += 1;
                if (arg_i >= args.len) {
                    printUsage();
                    std.process.exit(2);
                }
                break :blk args[arg_i];
            } else arg["--wal-sync=".len..];
            wal_sync = parseWalSync(value) orelse {
                std.debug.print("vectord: unknown --wal-sync mode {s}\n", .{value});
                printUsage();
                std.process.exit(2);
            };
            wal_sync_set = true;
            continue;
        }
        if (std.mem.startsWith(u8, arg, "--")) {
            std.debug.print("vectord: unknown option {s}\n", .{arg});
            printUsage();
            std.process.exit(2);
        }
        if (socket_set) {
            std.debug.print("vectord: unexpected argument {s}\n", .{arg});
            printUsage();
            std.process.exit(2);
        }
        socket_path = arg;
        socket_set = true;
    }
    if (wal_sync_set and data_dir == null) {
        std.debug.print("vectord: --fsync/--wal-sync requires --data-dir\n", .{});
        printUsage();
        std.process.exit(2);
    }

    // Self-pipe: the signal handler writes, the accept loop polls the read end.
    // The write end is deliberately left blocking; only INT/TERM use it and a
    // pipe holds far more pending bytes than the process should ever see.
    switch (posix.errno(posix.system.pipe(&shutdown_pipe))) {
        .SUCCESS => {},
        else => |err| return posix.unexpectedErrno(err),
    }
    defer _ = posix.system.close(shutdown_pipe[0]);
    defer _ = posix.system.close(shutdown_pipe[1]);

    const signal_action: posix.Sigaction = .{
        .handler = .{ .handler = onShutdownSignal },
        .mask = posix.sigemptyset(),
        .flags = 0,
    };
    posix.sigaction(.INT, &signal_action, null);
    posix.sigaction(.TERM, &signal_action, null);

    var server = if (data_dir) |dir| blk: {
        const persistent = vectord.proto.Server.initPersistent(gpa, io, dir, .{ .wal_sync = wal_sync }) catch |err| {
            switch (err) {
                error.DataDirLocked => std.debug.print("vectord: data dir {s} is already in use by another process\n", .{dir}),
                error.IoUringUnavailable => std.debug.print("vectord: io_uring WAL sync is unavailable on this system\n", .{}),
                else => std.debug.print("vectord: could not open data dir {s}: {s}\n", .{ dir, @errorName(err) }),
            }
            std.process.exit(1);
        };
        std.debug.print(
            "vectord: persistence enabled at {s} (wal-sync={s})\n",
            .{ dir, @tagName(wal_sync) },
        );
        if (persistent.store) |st| {
            const rec = st.recovery;
            std.debug.print(
                "vectord: recovery snapshot={s} collections={d} wal_applied={d} wal_skipped={d} wal_discarded_bytes={d}\n",
                .{
                    if (rec.snapshot_loaded) "loaded" else "none",
                    rec.collections,
                    rec.wal_records_applied,
                    rec.wal_records_skipped,
                    rec.wal_discarded_bytes,
                },
            );
        }
        break :blk persistent;
    } else try vectord.proto.Server.init(gpa);
    var server_deinited = false;
    defer if (!server_deinited) {
        _ = server.deinit(gpa);
    };

    var connections = ConnectionSet.init(io);
    defer connections.deinit(gpa);

    // A previous run that was killed leaves the socket file behind, and
    // bind() refuses to reuse it. Removing it first makes restarts reliable.
    const dir = std.Io.Dir.cwd();
    dir.deleteFile(io, socket_path) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };

    const address = try net.UnixAddress.init(socket_path);
    var listener = try address.listen(io, .{});
    defer listener.deinit(io);
    defer dir.deleteFile(io, socket_path) catch {};

    std.debug.print("vectord: listening on {s}\n", .{socket_path});

    // The listener is polled here instead of calling accept() directly, so a
    // signal can wake the loop even while no client is connecting.
    var poll_fds = [_]posix.pollfd{
        .{ .fd = listener.socket.handle, .events = posix.POLL.IN, .revents = 0 },
        .{ .fd = shutdown_pipe[0], .events = posix.POLL.IN, .revents = 0 },
    };

    while (true) {
        poll_fds[0].revents = 0;
        poll_fds[1].revents = 0;
        _ = try posix.poll(&poll_fds, -1);

        if (poll_fds[1].revents != 0) {
            // Drain one wake-up byte; the shutdown below handles the rest.
            var buf: [16]u8 = undefined;
            _ = posix.read(shutdown_pipe[0], &buf) catch {};
            break;
        }

        if (poll_fds[0].revents & posix.POLL.IN == 0) continue;

        const stream = listener.accept(io) catch |err| {
            // A failed accept says nothing about existing connections; keep
            // serving instead of taking the daemon down.
            std.debug.print("vectord: accept failed: {s}\n", .{@errorName(err)});
            continue;
        };
        const fd = stream.socket.handle;

        const registered = connections.register(gpa, fd) catch |err| {
            std.debug.print("vectord: could not track connection: {s}\n", .{@errorName(err)});
            stream.close(io);
            continue;
        };
        if (!registered) {
            // Shutdown began between poll and registration; do not start a
            // thread that would outlive the server.
            stream.close(io);
            break;
        }

        // One detached thread per connection: the accept loop never blocks on
        // a slow client. `connections.wait` keeps the server alive until every
        // thread has exited.
        const thread = std.Thread.spawn(.{}, connectionThread, .{ &server, gpa, io, stream, &connections }) catch |err| {
            std.debug.print("vectord: could not spawn connection thread: {s}\n", .{@errorName(err)});
            connections.unregister(fd);
            connections.finish();
            stream.close(io);
            continue;
        };
        thread.detach();
    }

    std.debug.print("vectord: shutting down\n", .{});
    connections.beginShutdown();
    connections.wait();

    const checkpoint_ok = server.deinit(gpa);
    server_deinited = true;
    if (!checkpoint_ok) exit_code = 1;
}

fn connectionThread(server: *vectord.proto.Server, gpa: std.mem.Allocator, io: std.Io, stream: net.Stream, connections: *ConnectionSet) void {
    defer connections.finish();

    serveConnection(server, gpa, io, stream, connections) catch |err| {
        std.debug.print("vectord: connection ended: {s}\n", .{@errorName(err)});
    };
}

/// Serves one client until it disconnects, running one request per line.
fn serveConnection(server: *vectord.proto.Server, gpa: std.mem.Allocator, io: std.Io, stream: net.Stream, connections: *ConnectionSet) !void {
    defer stream.close(io);
    // Declared after close, so it runs first: never let shutdown see a closed
    // descriptor that the kernel may have already reused.
    defer connections.unregister(stream.socket.handle);

    const read_buffer = try gpa.alloc(u8, vectord.proto.max_line_length + 1);
    defer gpa.free(read_buffer);
    var write_buffer: [4096]u8 = undefined;

    var reader = stream.reader(io, read_buffer);
    var writer = stream.writer(io, &write_buffer);

    var response: std.ArrayList(u8) = .empty;
    defer response.deinit(gpa);

    while (true) {
        // `takeDelimiter` (not `takeDelimiterExclusive`) treats end-of-stream
        // as a delimiter, so a final line without a trailing newline is still
        // served, and a clean EOF returns null.
        const maybe_line = reader.interface.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                // The too-long line was not consumed, so we cannot resync;
                // report it and end this connection. Write directly instead
                // of appending to `response`, which still holds the previous
                // command's reply.
                try writer.interface.writeAll("ERR BadRequest\n");
                try writer.interface.flush();
                return;
            },
            else => return err,
        };
        const line = maybe_line orelse return;

        response.clearRetainingCapacity();
        try server.execute(io, gpa, line, &response);

        try writer.interface.writeAll(response.items);
        try writer.interface.flush();
    }
}
