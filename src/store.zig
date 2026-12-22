//! Optional on-disk persistence for vectord.
//!
//! The store is a conventional snapshot + write-ahead log:
//!
//!  * Every acknowledged mutation appends one length-prefixed, checksummed
//!    record to `wal.log` (page-cache by default, periodically synced through
//!    `--wal-sync=periodic`, or written/synced through `--wal-sync=fsync` or
//!    `--wal-sync=io_uring`).
//!  * `snapshot.bin` is an atomic, checksummed copy of all live state plus
//!    the last applied WAL sequence number.
//!  * Shutdown and compaction write a fresh snapshot and truncate the WAL.
//!  * Startup loads the snapshot, then replays WAL records newer than the
//!    snapshot. A partial/corrupt tail is truncated, which recovers a torn
//!    final write.
//!
//! The advisory IVF index is deliberately not persisted. It is rebuildable
//! and `SEARCH_ANN` already falls back to exact search when no index exists.

const std = @import("std");
const builtin = @import("builtin");
const db = @import("db.zig");

const snapshot_name = "snapshot.bin";
const wal_name = "wal.log";
const lock_name = "LOCK";
const snapshot_magic = [8]u8{ 'V', 'E', 'C', 'T', 'D', 'B', '0', '1' };
const snapshot_version: u32 = 1;
const wal_header_len: usize = 16;
const wal_max_payload: usize = 1024 * 1024;
const wal_compact_bytes: u64 = 64 * 1024 * 1024;
const checkpoint_retry_min_bytes: u64 = 4 * 1024 * 1024;
const checkpoint_retry_max_bytes: u64 = 64 * 1024 * 1024;

const record_new_collection: u8 = 1;
const record_add_vector: u8 = 2;
const record_delete_vector: u8 = 3;
const record_set_text: u8 = 4;
const record_drop_collection: u8 = 5;

/// Errors possible while opening or recovering a data directory.
pub const StoreError = error{
    OutOfMemory,
    PersistenceFailed,
    CorruptPersistence,
    DataDirLocked,
    IoUringUnavailable,
};

/// Errors possible after startup for a normal persisted mutation/checkpoint.
pub const StoreWriteError = error{
    OutOfMemory,
    PersistenceFailed,
};

pub const WalSync = enum {
    /// Write WAL records to the OS page cache. Survives process crashes but
    /// not necessarily a power loss.
    page_cache,
    /// Acknowledge mutations after their WAL record reaches the OS page cache,
    /// then fsync dirty WAL data from a background thread every interval. This
    /// keeps page-cache acknowledgment latency while bounding (rather than
    /// eliminating) the power-loss window.
    periodic,
    /// Write and fsync every WAL record before acknowledging it.
    fsync,
    /// Link each WAL write with an io_uring fsync and wait for both
    /// completions before acknowledging the mutation.
    io_uring,
};

pub const Options = struct {
    /// WAL write/sync durability mode. Defaults to page-cache writes.
    wal_sync: WalSync = .page_cache,
    /// Background sync cadence for `.periodic`; must be positive.
    periodic_sync_interval: std.Io.Duration = std.Io.Duration.fromMilliseconds(10),
};

pub const RecoveryStats = struct {
    snapshot_loaded: bool = false,
    collections: usize = 0,
    wal_records_applied: u64 = 0,
    wal_records_skipped: u64 = 0,
    wal_discarded_bytes: u64 = 0,
};

const WalRing = struct {
    ring: std.os.linux.IoUring,

    fn init() error{IoUringUnavailable}!WalRing {
        if (builtin.os.tag != .linux) return error.IoUringUnavailable;
        const linux = std.os.linux;
        var ring = linux.IoUring.init(8, 0) catch return error.IoUringUnavailable;
        errdefer ring.deinit();

        // Smoke-test enter under the current seccomp/sandbox policy so startup
        // fails clearly instead of discovering the problem on the first write.
        _ = ring.nop(0) catch return error.IoUringUnavailable;
        const submitted = ring.submit() catch return error.IoUringUnavailable;
        if (submitted != 1) return error.IoUringUnavailable;
        const cqe = ring.copy_cqe() catch return error.IoUringUnavailable;
        if (cqe.res < 0) return error.IoUringUnavailable;
        return .{ .ring = ring };
    }

    fn deinit(self: *WalRing) void {
        self.ring.deinit();
    }

    fn writeAllAndSync(
        self: *WalRing,
        fd: std.os.linux.fd_t,
        data: []const u8,
        offset: u64,
    ) error{PersistenceFailed}!void {
        var written: usize = 0;
        while (written < data.len) {
            const chunk = data[written..];
            const write_sqe = self.ring.write(1, fd, chunk, offset + written) catch return error.PersistenceFailed;
            write_sqe.link_next();
            _ = self.ring.fsync(2, fd, 0) catch return error.PersistenceFailed;
            const submitted = self.ring.submit() catch return error.PersistenceFailed;
            if (submitted != 2) return error.PersistenceFailed;

            var write_res: ?i32 = null;
            var fsync_res: ?i32 = null;
            while (write_res == null or fsync_res == null) {
                const cqe = self.ring.copy_cqe() catch return error.PersistenceFailed;
                switch (cqe.user_data) {
                    1 => write_res = cqe.res,
                    2 => fsync_res = cqe.res,
                    else => return error.PersistenceFailed,
                }
            }

            const wr = write_res.?;
            const fr = fsync_res.?;
            if (wr <= 0) return error.PersistenceFailed;
            const progress: usize = @intCast(wr);
            if (progress > chunk.len) return error.PersistenceFailed;
            if (fr < 0) return error.PersistenceFailed;
            written += progress;
        }
    }

    fn sync(self: *WalRing, fd: std.os.linux.fd_t) error{PersistenceFailed}!void {
        _ = self.ring.fsync(1, fd, 0) catch return error.PersistenceFailed;
        const submitted = self.ring.submit() catch return error.PersistenceFailed;
        if (submitted != 1) return error.PersistenceFailed;
        const cqe = self.ring.copy_cqe() catch return error.PersistenceFailed;
        if (cqe.user_data != 1 or cqe.res < 0) return error.PersistenceFailed;
    }
};

/// Background WAL syncer for `.periodic` mode. Allocated separately from the
/// `Store` because the store value moves while being returned/installed.
const PeriodicSyncer = struct {
    io: std.Io,
    wal_file: std.Io.File,
    interval: std.Io.Duration,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    /// Serializes actual WAL fsyncs with checkpoint truncation.
    wal_io_mutex: std.Io.Mutex = .init,
    dirty: bool = false,
    stop: bool = false,
    failed: std.atomic.Value(bool) = .init(false),
    sync_count: std.atomic.Value(u64) = .init(0),
    thread: std.Thread = undefined,

    fn create(
        gpa: std.mem.Allocator,
        io: std.Io,
        wal_file: std.Io.File,
        interval: std.Io.Duration,
    ) StoreError!*PeriodicSyncer {
        const self = gpa.create(PeriodicSyncer) catch return error.OutOfMemory;
        self.* = .{
            .io = io,
            .wal_file = wal_file,
            .interval = interval,
        };
        self.thread = std.Thread.spawn(.{}, run, .{self}) catch {
            gpa.destroy(self);
            return error.PersistenceFailed;
        };
        return self;
    }

    fn destroy(self: *PeriodicSyncer, gpa: std.mem.Allocator) void {
        const io = self.io;
        self.mutex.lockUncancelable(io);
        self.stop = true;
        self.cond.signal(io);
        self.mutex.unlock(io);
        self.thread.join();
        gpa.destroy(self);
    }

    fn markDirty(self: *PeriodicSyncer) void {
        const io = self.io;
        self.mutex.lockUncancelable(io);
        const was_dirty = self.dirty;
        self.dirty = true;
        self.mutex.unlock(io);
        if (!was_dirty) self.cond.signal(io);
    }

    /// Truncates and syncs the WAL as part of a successful checkpoint, while
    /// excluding the background syncer from the file operation.
    fn truncateAndSync(self: *PeriodicSyncer, file: *const std.Io.File) error{PersistenceFailed}!void {
        const io = self.io;
        self.wal_io_mutex.lockUncancelable(io);
        defer self.wal_io_mutex.unlock(io);

        file.setLength(io, 0) catch return error.PersistenceFailed;
        file.sync(io) catch return error.PersistenceFailed;

        self.mutex.lockUncancelable(io);
        self.dirty = false;
        self.failed.store(false, .release);
        self.mutex.unlock(io);
    }

    fn run(self: *PeriodicSyncer) void {
        const io = self.io;
        self.mutex.lockUncancelable(io);
        while (true) {
            while (!self.stop and !self.dirty) {
                self.cond.waitUncancelable(io, &self.mutex);
            }
            if (self.stop) break;

            // Coalesce writes that arrive before the interval expires.
            const timeout: std.Io.Timeout = .{ .duration = .{
                .raw = self.interval,
                .clock = .awake,
            } };
            self.cond.waitTimeout(io, &self.mutex, timeout) catch |err| switch (err) {
                error.Timeout => {},
                error.Canceled => {
                    if (self.stop) break;
                    continue;
                },
            };
            if (self.stop) break;
            if (!self.dirty) continue; // checkpoint cleared the dirty state

            self.dirty = false;
            self.mutex.unlock(io);

            self.wal_io_mutex.lockUncancelable(io);
            const sync_result = self.wal_file.sync(io);
            self.wal_io_mutex.unlock(io);

            if (sync_result) |_| {
                _ = self.sync_count.fetchAdd(1, .monotonic);
            } else |_| {
                self.failed.store(true, .release);
            }

            self.mutex.lockUncancelable(io);
        }
        self.mutex.unlock(io);
    }
};

fn writeLockInfo(lock_file: std.Io.File, io: std.Io) void {
    const pid: i64 = if (builtin.os.tag == .linux) @intCast(std.os.linux.getpid()) else 0;
    const started_s: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
    var buf: [128]u8 = undefined;
    const info = std.fmt.bufPrint(&buf, "pid={d} started_s={d}\n", .{ pid, started_s }) catch return;
    lock_file.setLength(io, 0) catch return;
    lock_file.writePositionalAll(io, info, 0) catch return;
}

const SnapshotWriter = struct {
    w: *std.Io.Writer,
    crc: std.hash.Crc32,

    fn bytes(self: *SnapshotWriter, data: []const u8) !void {
        self.crc.update(data);
        try self.w.writeAll(data);
    }

    fn int(self: *SnapshotWriter, comptime T: type, value: T) !void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, value, .little);
        try self.bytes(&buf);
    }
};

pub const Store = struct {
    io: std.Io,
    dir: std.Io.Dir,
    lock_file: std.Io.File,
    wal_file: std.Io.File,
    ring: ?WalRing = null,
    periodic: ?*PeriodicSyncer = null,
    wal_sync: WalSync = .page_cache,
    wal_offset: u64 = 0,
    last_seq: u64 = 0,
    failed: bool = false,
    checkpoint_backoff_bytes: u64 = 0,
    checkpoint_retry_offset: u64 = 0,
    recovery: RecoveryStats = .{},
    payload: std.ArrayList(u8) = .empty,
    record: std.ArrayList(u8) = .empty,

    /// Creates/opens the data directory, restores the snapshot, replays the
    /// WAL into `database`/`live`, and leaves the WAL open for appends.
    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        data_dir: []const u8,
        database: *db.Database,
        live: *std.ArrayList(bool),
        options: Options,
    ) StoreError!Store {
        if (data_dir.len == 0) return error.PersistenceFailed;
        if (options.wal_sync == .periodic and options.periodic_sync_interval.nanoseconds <= 0) {
            return error.PersistenceFailed;
        }

        const cwd = std.Io.Dir.cwd();
        // `iterate` avoids O_PATH on Linux, so the handle can be fsynced after
        // snapshot replacement.
        var dir = cwd.createDirPathOpen(io, data_dir, .{ .open_options = .{ .iterate = true } }) catch return error.PersistenceFailed;
        errdefer dir.close(io);

        // Hold an exclusive advisory lock for the lifetime of the store. The
        // OS releases it on exit, so a stale LOCK file after a crash is fine.
        const lock_file = dir.createFile(io, lock_name, .{
            .read = true,
            .truncate = false,
            .lock = .exclusive,
            .lock_nonblocking = true,
        }) catch |err| switch (err) {
            error.WouldBlock => return error.DataDirLocked,
            else => return error.PersistenceFailed,
        };
        errdefer lock_file.close(io);
        // Contents are diagnostic only; they are not part of the lock protocol.
        writeLockInfo(lock_file, io);

        var self: Store = .{
            .io = io,
            .dir = dir,
            .lock_file = lock_file,
            .wal_file = undefined,
            .wal_sync = options.wal_sync,
        };
        errdefer self.payload.deinit(gpa);
        errdefer self.record.deinit(gpa);

        try self.loadSnapshot(gpa, database, live);

        const wal_file = dir.createFile(io, wal_name, .{
            .read = true,
            .truncate = false,
        }) catch return error.PersistenceFailed;
        errdefer wal_file.close(io);
        self.wal_file = wal_file;

        if (options.wal_sync == .io_uring) {
            self.ring = WalRing.init() catch |err| return @as(StoreError, err);
        }
        errdefer if (self.ring) |*ring| ring.deinit();

        try self.replayWal(gpa, database, live);

        if (options.wal_sync == .periodic) {
            self.periodic = try PeriodicSyncer.create(
                gpa,
                io,
                wal_file,
                options.periodic_sync_interval,
            );
        }
        return self;
    }

    /// Closes files and frees scratch buffers. Callers that want a final
    /// snapshot call `checkpoint` first (the server does this on graceful
    /// shutdown); calling `deinit` alone simulates a crash.
    pub fn deinit(self: *Store, gpa: std.mem.Allocator) void {
        if (self.periodic) |periodic| {
            periodic.destroy(gpa);
            self.periodic = null;
        }
        self.payload.deinit(gpa);
        self.record.deinit(gpa);
        if (self.ring) |*ring| ring.deinit();
        self.wal_file.close(self.io);
        self.lock_file.close(self.io);
        self.dir.close(self.io);
        self.* = undefined;
    }

    pub fn isFailed(self: *const Store) bool {
        if (self.failed) return true;
        if (self.periodic) |periodic| return periodic.failed.load(.acquire);
        return false;
    }

    /// Number of completed background WAL syncs in `.periodic` mode.
    pub fn periodicSyncCount(self: *const Store) u64 {
        const periodic = self.periodic orelse return 0;
        return periodic.sync_count.load(.acquire);
    }

    pub fn shouldCompact(self: *const Store) bool {
        return !self.isFailed() and
            self.wal_offset >= wal_compact_bytes and
            self.wal_offset >= self.checkpoint_retry_offset;
    }

    fn noteCheckpointFailure(self: *Store) void {
        self.checkpoint_backoff_bytes = if (self.checkpoint_backoff_bytes == 0)
            checkpoint_retry_min_bytes
        else
            @min(self.checkpoint_backoff_bytes * 2, checkpoint_retry_max_bytes);
        self.checkpoint_retry_offset = self.wal_offset +| self.checkpoint_backoff_bytes;
    }

    fn syncWal(self: *Store) StoreWriteError!void {
        if (self.ring) |*ring| {
            ring.sync(self.wal_file.handle) catch return error.PersistenceFailed;
        } else {
            self.wal_file.sync(self.io) catch return error.PersistenceFailed;
        }
    }

    pub fn logNewCollection(
        self: *Store,
        gpa: std.mem.Allocator,
        handle: u32,
        dims: u16,
        elem_size: u8,
        signed: bool,
    ) StoreWriteError!void {
        self.payload.clearRetainingCapacity();
        self.payload.append(gpa, record_new_collection) catch return error.OutOfMemory;
        try self.payloadInt(gpa, u32, handle);
        try self.payloadInt(gpa, u16, dims);
        try self.payloadInt(gpa, u8, elem_size);
        try self.payloadInt(gpa, u8, if (signed) 1 else 0);
        try self.appendRecord(gpa, self.payload.items);
    }

    pub fn logAddVector(
        self: *Store,
        gpa: std.mem.Allocator,
        handle: u32,
        id: u64,
        raw: []const u8,
    ) StoreWriteError!void {
        if (1 + 4 + 8 + raw.len > wal_max_payload) return error.PersistenceFailed;
        self.payload.clearRetainingCapacity();
        self.payload.append(gpa, record_add_vector) catch return error.OutOfMemory;
        try self.payloadInt(gpa, u32, handle);
        try self.payloadInt(gpa, u64, id);
        self.payload.appendSlice(gpa, raw) catch return error.OutOfMemory;
        try self.appendRecord(gpa, self.payload.items);
    }

    pub fn logDeleteVector(
        self: *Store,
        gpa: std.mem.Allocator,
        handle: u32,
        id: u64,
    ) StoreWriteError!void {
        self.payload.clearRetainingCapacity();
        self.payload.append(gpa, record_delete_vector) catch return error.OutOfMemory;
        try self.payloadInt(gpa, u32, handle);
        try self.payloadInt(gpa, u64, id);
        try self.appendRecord(gpa, self.payload.items);
    }

    pub fn logSetText(
        self: *Store,
        gpa: std.mem.Allocator,
        handle: u32,
        id: u64,
        text: []const u8,
    ) StoreWriteError!void {
        if (text.len > std.math.maxInt(u32)) return error.PersistenceFailed;
        if (1 + 4 + 8 + 4 + text.len > wal_max_payload) return error.PersistenceFailed;
        self.payload.clearRetainingCapacity();
        self.payload.append(gpa, record_set_text) catch return error.OutOfMemory;
        try self.payloadInt(gpa, u32, handle);
        try self.payloadInt(gpa, u64, id);
        try self.payloadInt(gpa, u32, @intCast(text.len));
        self.payload.appendSlice(gpa, text) catch return error.OutOfMemory;
        try self.appendRecord(gpa, self.payload.items);
    }

    pub fn logDropCollection(
        self: *Store,
        gpa: std.mem.Allocator,
        handle: u32,
    ) StoreWriteError!void {
        self.payload.clearRetainingCapacity();
        self.payload.append(gpa, record_drop_collection) catch return error.OutOfMemory;
        try self.payloadInt(gpa, u32, handle);
        try self.appendRecord(gpa, self.payload.items);
    }

    /// Writes a fresh snapshot containing the current memory state and, once
    /// it is atomically in place, truncates the WAL. The snapshot records
    /// `last_seq`, so a crash between the rename and the truncation cannot
    /// replay already-snapshotted records twice.
    pub fn checkpoint(
        self: *Store,
        database: *const db.Database,
        live: []const bool,
    ) StoreWriteError!void {
        // The snapshot (including its parent-directory fsync) must be durable
        // before the WAL can be discarded.
        self.writeSnapshotFile(database, live) catch {
            self.noteCheckpointFailure();
            return error.PersistenceFailed;
        };
        if (self.periodic) |periodic| {
            periodic.truncateAndSync(&self.wal_file) catch {
                self.failed = true;
                return error.PersistenceFailed;
            };
        } else {
            self.wal_file.setLength(self.io, 0) catch {
                self.failed = true;
                return error.PersistenceFailed;
            };
            self.syncWal() catch {
                self.failed = true;
                return error.PersistenceFailed;
            };
        }
        self.wal_offset = 0;
        self.failed = false;
        self.checkpoint_backoff_bytes = 0;
        self.checkpoint_retry_offset = 0;
    }

    fn syncDir(self: *const Store) StoreWriteError!void {
        if (builtin.os.tag == .windows) return;
        while (true) {
            switch (std.posix.errno(std.posix.system.fsync(self.dir.handle))) {
                .SUCCESS => return,
                .INTR => continue,
                else => return error.PersistenceFailed,
            }
        }
    }

    fn payloadInt(self: *Store, gpa: std.mem.Allocator, comptime T: type, value: T) StoreWriteError!void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, value, .little);
        self.payload.appendSlice(gpa, &buf) catch return error.OutOfMemory;
    }

    fn appendRecord(self: *Store, gpa: std.mem.Allocator, payload: []const u8) StoreWriteError!void {
        if (self.isFailed()) return error.PersistenceFailed;
        if (payload.len == 0 or payload.len > wal_max_payload) return error.PersistenceFailed;
        const seq = self.last_seq + 1;
        if (seq == 0) return error.PersistenceFailed;

        self.record.resize(gpa, wal_header_len + payload.len) catch return error.OutOfMemory;

        var seq_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &seq_bytes, seq, .little);
        std.mem.writeInt(u32, self.record.items[0..4], @intCast(payload.len), .little);
        @memcpy(self.record.items[4..12], &seq_bytes);

        var crc = std.hash.Crc32.init();
        crc.update(&seq_bytes);
        crc.update(payload);
        std.mem.writeInt(u32, self.record.items[12..16], crc.final(), .little);
        @memcpy(self.record.items[wal_header_len..], payload);

        const record_len = self.record.items.len;
        if (self.wal_sync == .io_uring) {
            if (self.ring) |*ring| {
                ring.writeAllAndSync(self.wal_file.handle, self.record.items, self.wal_offset) catch {
                    self.failed = true;
                    return error.PersistenceFailed;
                };
            } else {
                self.failed = true;
                return error.PersistenceFailed;
            }
        } else {
            self.wal_file.writePositionalAll(self.io, self.record.items, self.wal_offset) catch {
                self.failed = true;
                return error.PersistenceFailed;
            };
            if (self.wal_sync == .fsync) {
                self.wal_file.sync(self.io) catch {
                    self.failed = true;
                    return error.PersistenceFailed;
                };
            }
        }
        self.wal_offset += @intCast(record_len);
        self.last_seq = seq;
        if (self.wal_sync == .periodic) {
            if (self.periodic) |periodic| {
                periodic.markDirty();
            } else {
                self.failed = true;
                return error.PersistenceFailed;
            }
        }
    }

    fn loadSnapshot(
        self: *Store,
        gpa: std.mem.Allocator,
        database: *db.Database,
        live: *std.ArrayList(bool),
    ) StoreError!void {
        if (database.collections.items.len != 0 or live.items.len != 0) return error.PersistenceFailed;

        const data = self.dir.readFileAlloc(self.io, snapshot_name, gpa, .unlimited) catch |err| {
            if (err == error.FileNotFound) return;
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return error.PersistenceFailed;
        };
        defer gpa.free(data);
        self.recovery.snapshot_loaded = true;

        // Magic(8) + version(4) + last_seq(8) + slot_count(4) + checksum(4)
        if (data.len < 8 + 4 + 8 + 4 + 4) return error.CorruptPersistence;
        const body = data[0 .. data.len - 4];
        const expected_crc = std.mem.readInt(u32, data[data.len - 4 ..][0..4], .little);
        if (std.hash.Crc32.hash(body) != expected_crc) return error.CorruptPersistence;

        var r = std.Io.Reader.fixed(body);
        var magic: [8]u8 = undefined;
        r.readSliceAll(&magic) catch return error.CorruptPersistence;
        if (!std.mem.eql(u8, &magic, &snapshot_magic)) return error.CorruptPersistence;

        const version = r.takeInt(u32, .little) catch return error.CorruptPersistence;
        if (version != snapshot_version) return error.CorruptPersistence;
        const last_seq = r.takeInt(u64, .little) catch return error.CorruptPersistence;
        const slot_count = r.takeInt(u32, .little) catch return error.CorruptPersistence;
        if (slot_count > db.max_collections) return error.CorruptPersistence;

        for (0..slot_count) |_| {
            const is_live = r.takeInt(u8, .little) catch return error.CorruptPersistence;
            switch (is_live) {
                0 => {
                    _ = database.add_collection(gpa, 1, false, 1) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.CorruptPersistence,
                    };
                    try live.append(gpa, false);
                },
                1 => try self.loadCollection(gpa, &r, database, live),
                else => return error.CorruptPersistence,
            }
        }

        if (r.bufferedLen() != 0) return error.CorruptPersistence;
        self.last_seq = last_seq;
    }

    fn loadCollection(
        self: *Store,
        gpa: std.mem.Allocator,
        r: *std.Io.Reader,
        database: *db.Database,
        live: *std.ArrayList(bool),
    ) StoreError!void {
        _ = self;
        const dims_u16 = r.takeInt(u16, .little) catch return error.CorruptPersistence;
        if (dims_u16 == 0 or dims_u16 > 2047) return error.CorruptPersistence;
        const elem_size = r.takeInt(u8, .little) catch return error.CorruptPersistence;
        if (elem_size == 0 or elem_size > 32) return error.CorruptPersistence;
        const signed_byte = r.takeInt(u8, .little) catch return error.CorruptPersistence;
        if (signed_byte > 1) return error.CorruptPersistence;
        const next_id = r.takeInt(u64, .little) catch return error.CorruptPersistence;
        const count = r.takeInt(u64, .little) catch return error.CorruptPersistence;
        if (count > next_id) return error.CorruptPersistence;

        const stride: usize = @as(usize, @intCast(dims_u16)) * elem_size;
        const min_record_len = 8 + stride + 4; // id + raw bytes + text length
        if (count > @as(u64, @intCast(r.bufferedLen() / min_record_len))) {
            return error.CorruptPersistence;
        }

        const c = database.add_collection(gpa, elem_size, signed_byte == 1, @intCast(dims_u16)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CorruptPersistence,
        };
        try live.append(gpa, true);

        const raw_buf = gpa.alloc(u8, stride) catch return error.OutOfMemory;
        defer gpa.free(raw_buf);

        var restored: u64 = 0;
        while (restored < count) : (restored += 1) {
            const id = r.takeInt(u64, .little) catch return error.CorruptPersistence;
            if (id >= next_id) return error.CorruptPersistence;
            r.readSliceAll(raw_buf) catch return error.CorruptPersistence;

            const text_len = r.takeInt(u32, .little) catch return error.CorruptPersistence;
            if (text_len > r.bufferedLen()) return error.CorruptPersistence;
            var text_buf: []u8 = &.{};
            if (text_len > 0) {
                text_buf = gpa.alloc(u8, text_len) catch return error.OutOfMemory;
                r.readSliceAll(text_buf) catch {
                    gpa.free(text_buf);
                    return error.CorruptPersistence;
                };
            }
            defer if (text_buf.len > 0) gpa.free(text_buf);

            c.restore_vector(gpa, id, raw_buf, text_buf) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.CorruptPersistence,
            };
        }

        if (@as(u64, @intCast(c.count())) != count) return error.CorruptPersistence;
        c.next_id = next_id;
    }

    fn replayWal(
        self: *Store,
        gpa: std.mem.Allocator,
        database: *db.Database,
        live: *std.ArrayList(bool),
    ) StoreError!void {
        const file_len = self.wal_file.length(self.io) catch return error.PersistenceFailed;
        var read_buf: [64 * 1024]u8 = undefined;
        var file_reader = self.wal_file.reader(self.io, &read_buf);
        const r = &file_reader.interface;
        var valid_end: u64 = 0;
        var applied: u64 = 0;
        var skipped: u64 = 0;

        while (true) {
            const header = r.takeArray(wal_header_len) catch |err| switch (err) {
                error.EndOfStream => break,
                else => return error.PersistenceFailed,
            };
            const payload_len = std.mem.readInt(u32, header[0..4], .little);
            const seq = std.mem.readInt(u64, header[4..12], .little);
            const expected_crc = std.mem.readInt(u32, header[12..16], .little);
            if (payload_len == 0 or payload_len > wal_max_payload) break;

            const payload = gpa.alloc(u8, payload_len) catch return error.OutOfMemory;
            defer gpa.free(payload);
            r.readSliceAll(payload) catch |err| switch (err) {
                error.EndOfStream => break,
                else => return error.PersistenceFailed,
            };

            var crc = std.hash.Crc32.init();
            crc.update(header[4..12]);
            crc.update(payload);
            if (crc.final() != expected_crc) break;

            if (seq > self.last_seq) {
                if (seq != self.last_seq + 1) return error.CorruptPersistence;
                self.applyRecord(gpa, database, live, payload) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.CorruptPersistence,
                };
                self.last_seq = seq;
                applied += 1;
            } else {
                skipped += 1;
            }
            valid_end += wal_header_len + @as(u64, payload_len);
        }

        if (file_len > valid_end) self.recovery.wal_discarded_bytes = file_len - valid_end;
        if (file_len != valid_end) {
            self.wal_file.setLength(self.io, valid_end) catch return error.PersistenceFailed;
            self.syncWal() catch return error.PersistenceFailed;
        }
        self.recovery.wal_records_applied = applied;
        self.recovery.wal_records_skipped = skipped;
        self.recovery.collections = live.items.len;
        self.wal_offset = valid_end;
    }

    fn collectionAt(database: *db.Database, live: []const bool, handle: u32) ?*db.Collection {
        if (handle >= live.len or !live[handle]) return null;
        return &database.collections.items[handle];
    }

    fn applyRecord(
        self: *Store,
        gpa: std.mem.Allocator,
        database: *db.Database,
        live: *std.ArrayList(bool),
        payload: []const u8,
    ) StoreError!void {
        _ = self;
        if (payload.len == 0) return error.CorruptPersistence;
        const rec_type = payload[0];
        const body = payload[1..];

        switch (rec_type) {
            record_new_collection => {
                if (body.len != 4 + 2 + 1 + 1) return error.CorruptPersistence;
                var r = std.Io.Reader.fixed(body);
                const handle = r.takeInt(u32, .little) catch return error.CorruptPersistence;
                const dims = r.takeInt(u16, .little) catch return error.CorruptPersistence;
                const elem_size = r.takeInt(u8, .little) catch return error.CorruptPersistence;
                const signed_byte = r.takeInt(u8, .little) catch return error.CorruptPersistence;
                if (dims == 0 or dims > 2047 or elem_size == 0 or elem_size > 32 or signed_byte > 1) {
                    return error.CorruptPersistence;
                }
                if (@as(u64, handle) != live.items.len or live.items.len != database.collections.items.len) {
                    return error.CorruptPersistence;
                }
                _ = database.add_collection(gpa, elem_size, signed_byte == 1, @intCast(dims)) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.CorruptPersistence,
                };
                try live.append(gpa, true);
            },
            record_add_vector => {
                if (body.len < 4 + 8) return error.CorruptPersistence;
                var r = std.Io.Reader.fixed(body);
                const handle = r.takeInt(u32, .little) catch return error.CorruptPersistence;
                const id = r.takeInt(u64, .little) catch return error.CorruptPersistence;
                const c = collectionAt(database, live.items, handle) orelse return error.CorruptPersistence;
                if (id != c.next_id) return error.CorruptPersistence;
                const raw = body[4 + 8 ..];
                if (raw.len != @as(usize, c.size) * c.elem_size) return error.CorruptPersistence;
                c.restore_vector(gpa, id, raw, &.{}) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.CorruptPersistence,
                };
                c.next_id = id + 1;
            },
            record_delete_vector => {
                if (body.len != 4 + 8) return error.CorruptPersistence;
                var r = std.Io.Reader.fixed(body);
                const handle = r.takeInt(u32, .little) catch return error.CorruptPersistence;
                const id = r.takeInt(u64, .little) catch return error.CorruptPersistence;
                const c = collectionAt(database, live.items, handle) orelse return error.CorruptPersistence;
                _ = c.delete_vector(gpa, id) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.CorruptPersistence,
                };
            },
            record_set_text => {
                if (body.len < 4 + 8 + 4) return error.CorruptPersistence;
                var r = std.Io.Reader.fixed(body);
                const handle = r.takeInt(u32, .little) catch return error.CorruptPersistence;
                const id = r.takeInt(u64, .little) catch return error.CorruptPersistence;
                const text_len = r.takeInt(u32, .little) catch return error.CorruptPersistence;
                if (body.len != 4 + 8 + 4 + text_len) return error.CorruptPersistence;
                const text = body[4 + 8 + 4 ..];
                const c = collectionAt(database, live.items, handle) orelse return error.CorruptPersistence;
                c.set_text(gpa, id, text) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.CorruptPersistence,
                };
            },
            record_drop_collection => {
                if (body.len != 4) return error.CorruptPersistence;
                var r = std.Io.Reader.fixed(body);
                const handle = r.takeInt(u32, .little) catch return error.CorruptPersistence;
                if (handle >= live.items.len or !live.items[handle]) return error.CorruptPersistence;
                database.collections.items[handle].deinit(gpa);
                live.items[handle] = false;
            },
            else => return error.CorruptPersistence,
        }
    }

    fn writeSnapshotFile(
        self: *Store,
        database: *const db.Database,
        live: []const bool,
    ) !void {
        if (database.collections.items.len != live.len) return error.PersistenceFailed;

        var atomic = try self.dir.createFileAtomic(self.io, snapshot_name, .{ .replace = true });
        defer atomic.deinit(self.io);

        var write_buf: [64 * 1024]u8 = undefined;
        var file_writer = atomic.file.writer(self.io, &write_buf);
        var sw = SnapshotWriter{
            .w = &file_writer.interface,
            .crc = std.hash.Crc32.init(),
        };

        try sw.bytes(&snapshot_magic);
        try sw.int(u32, snapshot_version);
        try sw.int(u64, self.last_seq);
        try sw.int(u32, @intCast(live.len));

        for (live, 0..) |is_live, handle| {
            if (!is_live) {
                try sw.int(u8, 0);
                continue;
            }
            const c = &database.collections.items[handle];
            try sw.int(u8, 1);
            try sw.int(u16, @intCast(c.size));
            try sw.int(u8, c.elem_size);
            try sw.int(u8, if (c.signed) 1 else 0);
            try sw.int(u64, c.next_id);
            try sw.int(u64, @intCast(c.count()));

            var slot: usize = 0;
            while (slot < c.alive.bit_length) : (slot += 1) {
                if (!c.alive.isSet(slot)) continue;
                const raw = c.vector_bytes(slot) orelse return error.PersistenceFailed;
                const text = c.texts.items[slot];
                if (text.len > std.math.maxInt(u32)) return error.PersistenceFailed;
                try sw.int(u64, c.slot_id.items[slot]);
                try sw.bytes(raw);
                try sw.int(u32, @intCast(text.len));
                try sw.bytes(text);
            }
        }

        try file_writer.interface.flush();
        try file_writer.interface.writeInt(u32, sw.crc.final(), .little);
        try file_writer.interface.flush();
        try atomic.file.sync(self.io);
        try atomic.replace(self.io);
        try self.syncDir();
    }
};
