//! Optional on-disk persistence for vectord.
//!
//! The store is a conventional snapshot + write-ahead log:
//!
//!  * Every acknowledged mutation appends one length-prefixed, checksummed
//!    record to `wal.log` (written through the kernel; optionally fsynced on
//!    every record with `--fsync`).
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
};

/// Errors possible after startup for a normal persisted mutation/checkpoint.
pub const StoreWriteError = error{
    OutOfMemory,
    PersistenceFailed,
};

pub const Options = struct {
    /// Call `fsync` after every WAL record. Off by default: records are still
    /// written to the OS page cache, which survives a process crash.
    fsync: bool = false,
};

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
    wal_offset: u64 = 0,
    last_seq: u64 = 0,
    sync_each: bool = false,
    failed: bool = false,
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

        var self: Store = .{
            .io = io,
            .dir = dir,
            .lock_file = lock_file,
            .wal_file = undefined,
            .sync_each = options.fsync,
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

        try self.replayWal(gpa, database, live);
        return self;
    }

    /// Closes files and frees scratch buffers. Callers that want a final
    /// snapshot call `checkpoint` first (the server does this on graceful
    /// shutdown); calling `deinit` alone simulates a crash.
    pub fn deinit(self: *Store, gpa: std.mem.Allocator) void {
        self.payload.deinit(gpa);
        self.record.deinit(gpa);
        self.wal_file.close(self.io);
        self.lock_file.close(self.io);
        self.dir.close(self.io);
        self.* = undefined;
    }

    pub fn shouldCompact(self: *const Store) bool {
        return !self.failed and self.wal_offset >= wal_compact_bytes;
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
        self.writeSnapshotFile(database, live) catch return error.PersistenceFailed;
        self.wal_file.setLength(self.io, 0) catch {
            self.failed = true;
            return error.PersistenceFailed;
        };
        self.wal_file.sync(self.io) catch {
            self.failed = true;
            return error.PersistenceFailed;
        };
        self.wal_offset = 0;
        self.failed = false;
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
        if (self.failed) return error.PersistenceFailed;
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

        self.wal_file.writePositionalAll(self.io, self.record.items, self.wal_offset) catch {
            self.failed = true;
            return error.PersistenceFailed;
        };
        self.wal_offset += @intCast(self.record.items.len);
        self.last_seq = seq;

        if (self.sync_each) {
            self.wal_file.sync(self.io) catch {
                self.failed = true;
                return error.PersistenceFailed;
            };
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
            }
            valid_end += wal_header_len + @as(u64, payload_len);
        }

        if (file_len != valid_end) {
            self.wal_file.setLength(self.io, valid_end) catch return error.PersistenceFailed;
            self.wal_file.sync(self.io) catch return error.PersistenceFailed;
        }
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
