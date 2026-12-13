const std = @import("std");
const vectord = @import("vectord");

const net = std.Io.net;

/// Used when no socket path is given on the command line.
const default_socket_path = "/tmp/vectord.sock";

/// `vectord [socket-path]`
///
/// Runs in the foreground on a Unix domain socket, serving the line protocol
/// defined in `proto.zig` with one thread per connection. Commands share the
/// database through the `proto.Server` lock.
pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const socket_path = if (args.len > 1) args[1] else default_socket_path;

    var server = try vectord.proto.Server.init(gpa);
    defer server.deinit(gpa);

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

    while (true) {
        const stream = listener.accept(io) catch |err| {
            // A failed accept says nothing about existing connections; keep
            // serving instead of taking the daemon down.
            std.debug.print("vectord: accept failed: {s}\n", .{@errorName(err)});
            continue;
        };

        // One detached thread per connection: the accept loop never blocks on
        // a slow client. The `Server` outlives every thread (main never
        // returns), and its RwLock serializes mutations.
        const thread = std.Thread.spawn(.{}, connectionThread, .{ &server, gpa, io, stream }) catch |err| {
            std.debug.print("vectord: could not spawn connection thread: {s}\n", .{@errorName(err)});
            stream.close(io);
            continue;
        };
        thread.detach();
    }
}

fn connectionThread(server: *vectord.proto.Server, gpa: std.mem.Allocator, io: std.Io, stream: net.Stream) void {
    serveConnection(server, gpa, io, stream) catch |err| {
        std.debug.print("vectord: connection ended: {s}\n", .{@errorName(err)});
    };
}

/// Serves one client until it disconnects, running one request per line.
fn serveConnection(server: *vectord.proto.Server, gpa: std.mem.Allocator, io: std.Io, stream: net.Stream) !void {
    defer stream.close(io);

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
                // report it and end this connection.
                try response.appendSlice(gpa, "ERR BadRequest\n");
                try writer.interface.writeAll(response.items);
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
