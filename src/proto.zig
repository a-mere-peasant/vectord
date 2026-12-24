//! Line-oriented command protocol for vectord.
//!
//! The wire format is plain text: one command per line, LF-terminated, fields
//! separated by spaces. Responses are one or more LF-terminated lines. Every
//! command produces either a success response or an `ERR` line; malformed
//! input never crashes the interpreter.
//!
//! The command table (collection handles are returned by `NEW`, never reused):
//!
//!   PING                                        -> `PONG`
//!   NEW <dims> <elem_bytes> <signed|unsigned>   -> `OK <collection_id>`
//!   LIST                                        -> `OK <n>` + n `COLLECTION` lines
//!   ADD <collection_id> <d0> ... <dN>           -> `OK <vector_id>`
//!   DEL <collection_id> <vector_id>             -> `OK <vector_id>`
//!   SEARCH <collection_id> <k> <q0> ... <qN>    -> `OK <n>` + n `HIT` lines
//!   INDEX <collection_id> BUILD [nlist] [nprobe] -> `OK <nlist> <nprobe>`
//!   INDEX <collection_id> STATUS                -> `OK <state> <nlist> <nprobe> <indexed>`
//!   INDEX <collection_id> PROBE <nprobe>        -> `OK <nprobe>`
//!   INDEX <collection_id> DROP                  -> `OK`
//!   SEARCH_ANN <collection_id> <k> <q0> ... <qN> -> `OK <n>` + n `HIT` lines
//!   SETTEXT <collection_id> <vector_id> <text>  -> `OK`
//!   GETTEXT <collection_id> <vector_id>         -> `OK <text>` or `OK`
//!   DROP <collection_id>                        -> `OK`
//!
//! Notes:
//!  * SEARCH is always exact. SEARCH_ANN uses the IVF index when ready and
//!    falls back to exact search when there is no index or it is dirty.
//!  * With persistence enabled, state-changing commands (`NEW`, `ADD`, `DEL`,
//!    `SETTEXT`, `DROP`) are logged to the WAL before returning success. The
//!    advisory IVF index is not persisted; rebuild it after a restart.
//!  * `k == 0` in SEARCH means "all live vectors"; hits are best-first.
//!  * `HIT <id> <score>` is followed by the vector's text, if it has one.
//!  * SETTEXT takes the rest of the line verbatim (it may contain spaces).
//!    Trailing whitespace is stripped with the line; empty text clears it.
//!  * Commands are case-sensitive.
//!
//! The universe of integer values on the wire is `i256` decimal; the engine
//! validates each value against the collection's declared element type.

const std = @import("std");
const builtin = @import("builtin");
const db = @import("db.zig");
const store_mod = @import("store.zig");

/// Longest accepted request line. Longer lines are rejected as `BadRequest`
/// rather than buffered without bound.
pub const max_line_length: usize = 64 * 1024;

/// Errors a single command can fail with. `OutOfMemory` is special: it is
/// reported to the caller (the connection should be closed), not turned into
/// an `ERR` line. `DoesNotExist` from the engine is translated by each
/// command into `NoSuchCollection`/`NoSuchVector`.
const CommandError = db.CollectionError || error{
    BadRequest,
    UnknownCommand,
    NoSuchCollection,
    NoSuchVector,
    NoSuchIndex,
    PersistenceFailed,
    CorruptPersistence,
};

/// One connection's command interpreter and the state behind it.
///
/// Collections are addressed by their position in `db.collections`, which is
/// stable because handles are never reused — `DROP` empties the collection and
/// clears its `live` flag instead of removing it. (The cost is that a dropped
/// handle keeps its slot, so `max_collections` counts lifetime creates.)
pub const Server = struct {
    db: db.Database,

    /// Per handle: whether the collection is still live. Index-aligned with
    /// `db.collections.items`.
    live: std.ArrayList(bool),

    /// Cached count of `true` entries in `live` so `LIST` avoids a double scan.
    live_count: usize = 0,

    /// Guards `db` and `live`: `SEARCH`/`GETTEXT`/`LIST`/`PING` hold it
    /// shared, every mutation holds it exclusively.
    lock: std.Io.RwLock = .init,

    /// Optional snapshot + WAL persistence. Null means pure in-memory mode.
    store: ?store_mod.Store = null,

    pub fn init(gpa: std.mem.Allocator) db.DBCreationError!Server {
        var database = try db.Database.init(gpa);
        errdefer database.deinit(gpa);
        const live = try std.ArrayList(bool).initCapacity(gpa, db.Database.initial_collection_capacity);
        return .{ .db = database, .live = live, .live_count = 0, .lock = .init };
    }

    /// Creates a server backed by `data_dir`. Existing state is restored from
    /// its snapshot and WAL before the server starts accepting clients.
    pub fn initPersistent(
        gpa: std.mem.Allocator,
        io: std.Io,
        data_dir: []const u8,
        options: store_mod.Options,
    ) !Server {
        var database = try db.Database.init(gpa);
        errdefer database.deinit(gpa);
        var live = try std.ArrayList(bool).initCapacity(gpa, db.Database.initial_collection_capacity);
        errdefer live.deinit(gpa);

        const st = try store_mod.Store.init(gpa, io, data_dir, &database, &live, options);
        var live_count: usize = 0;
        for (live.items) |is_live| {
            if (is_live) live_count += 1;
        }
        return .{ .db = database, .live = live, .live_count = live_count, .lock = .init, .store = st };
    }

    /// Returns whether the final persistence checkpoint succeeded. In-memory
    /// servers always return true.
    pub fn deinit(s: *Server, gpa: std.mem.Allocator) bool {
        var checkpoint_ok = true;
        if (s.store) |*st| {
            st.checkpoint(&s.db, s.live.items) catch |err| {
                if (!builtin.is_test) {
                    std.debug.print("vectord: final checkpoint failed: {s}\n", .{@errorName(err)});
                }
                checkpoint_ok = false;
            };
            st.deinit(gpa);
            s.store = null;
        }
        s.live.deinit(gpa);
        s.db.deinit(gpa);
        return checkpoint_ok;
    }

    /// A failed WAL write leaves memory possibly ahead of disk; stop accepting
    /// further state mutations instead of diverging further.
    fn ensurePersistReady(s: *Server) CommandError!void {
        if (s.store) |*st| {
            if (st.isFailed()) return error.PersistenceFailed;
        }
    }

    /// Summarize the WAL after a committed mutation. Checkpoint failures do
    /// not fail the command: the WAL record is already durable/queued.
    fn maybeCompact(s: *Server) void {
        if (s.store) |*st| {
            if (!st.shouldCompact()) return;
            st.checkpoint(&s.db, s.live.items) catch |err| {
                std.debug.print("vectord: periodic checkpoint failed: {s}\n", .{@errorName(err)});
            };
        }
    }

    /// Interprets one request line and appends the response bytes to `out`.
    ///
    /// Only `error.OutOfMemory` escapes: every protocol/engine error is
    /// rendered as an `ERR` line, and the server can keep the connection open.
    ///
    /// Safe to call concurrently from multiple connection threads: read-only
    /// commands share the lock, mutations take it exclusively. `out` must be
    /// connection-local.
    pub fn execute(s: *Server, io: std.Io, gpa: std.mem.Allocator, line: []const u8, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        if (line.len > max_line_length) {
            return writeError(out, gpa, error.BadRequest);
        }
        const trimmed = std.mem.trim(u8, line, " \r\n");

        var tokens = std.mem.tokenizeScalar(u8, trimmed, ' ');
        const command = tokens.next();
        const shared = isReadOnlyCommand(command, tokens);
        if (shared) {
            s.lock.lockSharedUncancelable(io);
        } else {
            s.lock.lockUncancelable(io);
        }
        defer if (shared) s.lock.unlockShared(io) else s.lock.unlock(io);

        s.dispatch(gpa, trimmed, command, &tokens, out) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => try writeError(out, gpa, err),
        };
    }

    fn dispatch(
        s: *Server,
        gpa: std.mem.Allocator,
        line: []const u8,
        maybe_command: ?[]const u8,
        tokens: *std.mem.TokenIterator(u8, .scalar),
        out: *std.ArrayList(u8),
    ) CommandError!void {
        const command = maybe_command orelse return error.BadRequest;

        if (std.mem.eql(u8, command, "PING")) {
            try out.appendSlice(gpa, "PONG\n");
            return;
        }

        if (std.mem.eql(u8, command, "NEW")) {
            try s.ensurePersistReady();
            const dims_tok = tokens.next() orelse return error.BadRequest;
            const elem_tok = tokens.next() orelse return error.BadRequest;
            const signed_tok = tokens.next() orelse return error.BadRequest;
            if (tokens.next() != null) return error.BadRequest;

            const dims = std.fmt.parseInt(u11, dims_tok, 10) catch return error.BadRequest;
            const elem_size = std.fmt.parseInt(u8, elem_tok, 10) catch return error.BadRequest;
            if (dims == 0) return error.BadRequest;
            const signed = if (std.mem.eql(u8, signed_tok, "signed"))
                true
            else if (std.mem.eql(u8, signed_tok, "unsigned"))
                false
            else
                return error.BadRequest;

            if (elem_size == 0 or elem_size > 32) return error.InvalidElementType;
            if (s.db.collections.items.len == db.max_collections) return error.MaxCollectionsReached;

            // Reserve both handle slots before logging, so a failure can never
            // misalign `live` with `db.collections` or leave the WAL ahead of
            // memory.
            try s.live.ensureUnusedCapacity(gpa, 1);
            try s.db.collections.ensureUnusedCapacity(gpa, 1);

            const handle = s.live.items.len;
            if (s.store) |*st| {
                try st.logNewCollection(gpa, @intCast(handle), dims, elem_size, signed);
            }
            _ = try s.db.add_collection(gpa, elem_size, signed, dims);
            s.live.appendAssumeCapacity(true);
            s.live_count += 1;
            s.maybeCompact();
            try out.print(gpa, "OK {d}\n", .{handle});
            return;
        }

        if (std.mem.eql(u8, command, "LIST")) {
            if (tokens.next() != null) return error.BadRequest;

            try out.print(gpa, "OK {d}\n", .{s.live_count});
            for (s.live.items, 0..) |is_live, handle| {
                if (!is_live) continue;
                const c = &s.db.collections.items[handle];
                try out.print(gpa, "COLLECTION {d} {d} {d} {s} {d}\n", .{
                    handle,
                    c.size,
                    c.elem_size,
                    if (c.signed) "signed" else "unsigned",
                    c.count(),
                });
            }
            return;
        }

        if (std.mem.eql(u8, command, "ADD")) {
            try s.ensurePersistReady();
            const handle = try nextU64(tokens);
            const c = s.collection(handle) orelse return error.NoSuchCollection;

            var values_buf: [2047]i256 = undefined;
            const values = try parseValuesInto(tokens, &values_buf, c.size);

            const id = if (s.store) |*st| blk: {
                const stride: usize = @as(usize, c.size) * c.elem_size;
                var stack_raw: [8192]u8 = undefined;
                const heap_raw: []u8 = if (stride > stack_raw.len) try gpa.alloc(u8, stride) else &.{};
                defer if (stride > stack_raw.len) gpa.free(heap_raw);
                const raw: []u8 = if (stride <= stack_raw.len) stack_raw[0..stride] else heap_raw;

                try c.encodeVectorInto(values, raw);
                const prep = try c.prepareAdd(gpa);
                errdefer c.rollbackAdd(gpa, prep);
                try st.logAddVector(gpa, @intCast(handle), prep.id, raw);
                break :blk c.commitAddRaw(gpa, prep, raw);
            } else try c.add_vector(gpa, values);

            s.maybeCompact();
            try out.print(gpa, "OK {d}\n", .{id});
            return;
        }

        if (std.mem.eql(u8, command, "DEL")) {
            try s.ensurePersistReady();
            const handle = try nextU64(tokens);
            const vector_id = try nextU64(tokens);
            const c = s.collection(handle) orelse return error.NoSuchCollection;

            if (!c.has_vector(vector_id)) return error.NoSuchVector;
            try c.free_list.ensureUnusedCapacity(gpa, 1);
            if (s.store) |*st| {
                try st.logDeleteVector(gpa, @intCast(handle), vector_id);
            }
            _ = c.delete_vector(gpa, vector_id) catch |err| switch (err) {
                error.DoesNotExist => return error.NoSuchVector,
                else => return err,
            };
            s.maybeCompact();
            try out.print(gpa, "OK {d}\n", .{vector_id});
            return;
        }

        if (std.mem.eql(u8, command, "SEARCH")) {
            const handle = try nextU64(tokens);
            const k_tok = tokens.next() orelse return error.BadRequest;
            const k = std.fmt.parseInt(u16, k_tok, 10) catch return error.BadRequest;
            const c = s.collection(handle) orelse return error.NoSuchCollection;

            var query_buf: [2047]i256 = undefined;
            const query = try parseValuesInto(tokens, &query_buf, c.size);

            const hits = try c.search(gpa, query, k);
            defer gpa.free(hits);

            try formatHits(gpa, out, c, hits);
            return;
        }

        if (std.mem.eql(u8, command, "INDEX")) {
            const handle = try nextU64(tokens);
            const action = tokens.next() orelse return error.BadRequest;
            const c = s.collection(handle) orelse return error.NoSuchCollection;

            if (std.mem.eql(u8, action, "BUILD")) {
                var nlist: ?u32 = null;
                var nprobe: ?u32 = null;

                if (tokens.next()) |nlist_tok| {
                    nlist = std.fmt.parseInt(u32, nlist_tok, 10) catch return error.BadRequest;
                    if (nlist.? == 0 or nlist.? > db.max_ivf_nlist) return error.BadRequest;

                    if (tokens.next()) |nprobe_tok| {
                        nprobe = std.fmt.parseInt(u32, nprobe_tok, 10) catch return error.BadRequest;
                        if (nprobe.? == 0) return error.BadRequest;
                    }
                }
                if (tokens.next() != null) return error.BadRequest;

                const built = try c.buildIvf(gpa, nlist, nprobe);
                try out.print(gpa, "OK {d} {d}\n", .{ built.nlist, built.nprobe });
                return;
            }

            if (std.mem.eql(u8, action, "STATUS")) {
                if (tokens.next() != null) return error.BadRequest;
                const status = c.ivfStatus();
                try out.print(gpa, "OK {s} {d} {d} {d}\n", .{
                    @tagName(status.state),
                    status.nlist,
                    status.nprobe,
                    status.indexed,
                });
                return;
            }

            if (std.mem.eql(u8, action, "PROBE")) {
                const nprobe_tok = tokens.next() orelse return error.BadRequest;
                const nprobe = std.fmt.parseInt(u32, nprobe_tok, 10) catch return error.BadRequest;
                if (nprobe == 0) return error.BadRequest;
                if (tokens.next() != null) return error.BadRequest;

                const actual = c.setIvfNprobe(nprobe) orelse return error.NoSuchIndex;
                try out.print(gpa, "OK {d}\n", .{actual});
                return;
            }

            if (std.mem.eql(u8, action, "DROP")) {
                if (tokens.next() != null) return error.BadRequest;
                c.dropIvf(gpa);
                try out.appendSlice(gpa, "OK\n");
                return;
            }

            return error.BadRequest;
        }

        if (std.mem.eql(u8, command, "SEARCH_ANN")) {
            const handle = try nextU64(tokens);
            const k_tok = tokens.next() orelse return error.BadRequest;
            const k = std.fmt.parseInt(u16, k_tok, 10) catch return error.BadRequest;
            if (k == 0) return error.BadRequest;
            const c = s.collection(handle) orelse return error.NoSuchCollection;

            var query_buf: [2047]i256 = undefined;
            const query = try parseValuesInto(tokens, &query_buf, c.size);

            const hits = try c.searchAnn(gpa, query, k);
            defer gpa.free(hits);

            try formatHits(gpa, out, c, hits);
            return;
        }

        if (std.mem.eql(u8, command, "SETTEXT")) {
            try s.ensurePersistReady();
            // Text is the rest of the line, so it is parsed by hand rather
            // than by the whitespace tokenizer.
            const rest = std.mem.trimStart(u8, line[command.len..], " ");
            const handle_end = std.mem.indexOfScalar(u8, rest, ' ') orelse return error.BadRequest;
            const handle = std.fmt.parseInt(u64, rest[0..handle_end], 10) catch return error.BadRequest;

            const after_handle = std.mem.trimStart(u8, rest[handle_end + 1 ..], " ");
            const id_end = std.mem.indexOfScalar(u8, after_handle, ' ');
            const id_tok = if (id_end) |idx| after_handle[0..idx] else after_handle;
            const vector_id = std.fmt.parseInt(u64, id_tok, 10) catch return error.BadRequest;
            const text = if (id_end) |idx| after_handle[idx + 1 ..] else "";

            const c = s.collection(handle) orelse return error.NoSuchCollection;
            if (!c.has_vector(vector_id)) return error.NoSuchVector;
            const copy = try gpa.dupe(u8, text);
            errdefer gpa.free(copy);
            if (s.store) |*st| {
                try st.logSetText(gpa, @intCast(handle), vector_id, text);
            }
            c.replace_text_owned(gpa, vector_id, copy);
            s.maybeCompact();
            try out.appendSlice(gpa, "OK\n");
            return;
        }

        if (std.mem.eql(u8, command, "GETTEXT")) {
            const handle = try nextU64(tokens);
            const vector_id = try nextU64(tokens);
            if (tokens.next() != null) return error.BadRequest;
            const c = s.collection(handle) orelse return error.NoSuchCollection;

            if (!c.has_vector(vector_id)) return error.NoSuchVector;
            if (c.get_text(vector_id)) |text| {
                try out.appendSlice(gpa, "OK ");
                try out.appendSlice(gpa, text);
                try out.append(gpa, '\n');
            } else {
                try out.appendSlice(gpa, "OK\n");
            }
            return;
        }

        if (std.mem.eql(u8, command, "DROP")) {
            try s.ensurePersistReady();
            const handle = try nextU64(tokens);
            if (tokens.next() != null) return error.BadRequest;
            const c = s.collection(handle) orelse return error.NoSuchCollection;
            if (s.store) |*st| {
                try st.logDropCollection(gpa, @intCast(handle));
            }
            c.deinit(gpa);
            s.live.items[@intCast(handle)] = false;
            s.live_count -= 1;
            s.maybeCompact();
            try out.appendSlice(gpa, "OK\n");
            return;
        }

        return error.UnknownCommand;
    }

    /// Resolves a public handle to a live collection, or null if the handle is
    /// unknown or its collection was dropped.
    fn collection(s: *Server, handle: u64) ?*db.Collection {
        if (handle >= s.live.items.len) return null;
        const idx: usize = @intCast(handle);
        if (!s.live.items[idx]) return null;
        return &s.db.collections.items[idx];
    }
};

fn formatHits(gpa: std.mem.Allocator, out: *std.ArrayList(u8), c: *const db.Collection, hits: []const db.Hit) error{OutOfMemory}!void {
    try out.print(gpa, "OK {d}\n", .{hits.len});
    const has_text = c.text_count > 0;
    for (hits) |hit| {
        try out.print(gpa, "HIT {d} {d}", .{ hit.id, hit.score });
        if (has_text) {
            if (c.get_text(hit.id)) |text| {
                try out.append(gpa, ' ');
                try out.appendSlice(gpa, text);
            }
        }
        try out.append(gpa, '\n');
    }
}

/// Commands that only observe shared state and therefore run under the
/// shared lock. Everything else — including unknown commands — runs under
/// the exclusive lock. `INDEX ... STATUS` is the only index subcommand that
/// is read-only; BUILD/PROBE/DROP mutate the collection.
fn isReadOnlyCommand(maybe_command: ?[]const u8, rest_tokens: std.mem.TokenIterator(u8, .scalar)) bool {
    const command = maybe_command orelse return false;

    if (std.mem.eql(u8, command, "PING") or
        std.mem.eql(u8, command, "LIST") or
        std.mem.eql(u8, command, "SEARCH") or
        std.mem.eql(u8, command, "SEARCH_ANN") or
        std.mem.eql(u8, command, "GETTEXT"))
    {
        return true;
    }

    if (std.mem.eql(u8, command, "INDEX")) {
        var peek = rest_tokens;
        _ = peek.next() orelse return false; // collection handle
        const action = peek.next() orelse return false;
        return std.mem.eql(u8, action, "STATUS");
    }

    return false;
}

/// Parses the next whitespace-separated token as an unsigned decimal integer.
fn nextU64(tokens: *std.mem.TokenIterator(u8, .scalar)) CommandError!u64 {
    const tok = tokens.next() orelse return error.BadRequest;
    return std.fmt.parseInt(u64, tok, 10) catch error.BadRequest;
}

/// Fast decimal `i256` parser: uses native `i64` parsing for tokens up to 18
/// bytes (which always fit in `i64` if valid), falling back to full `i256`
/// parsing only for longer tokens.
inline fn parseFastI256(tok: []const u8) CommandError!i256 {
    if (tok.len <= 18) {
        const v = std.fmt.parseInt(i64, tok, 10) catch return error.BadRequest;
        return v;
    }
    return std.fmt.parseInt(i256, tok, 10) catch error.BadRequest;
}

/// Consumes every remaining token as an `i256` decimal into `buf` without heap
/// allocation. Preserves error precedence: an invalid integer anywhere in the
/// token stream reports `BadRequest`, and a count != `expected_dims` reports
/// `DimensionMismatch`.
fn parseValuesInto(
    tokens: *std.mem.TokenIterator(u8, .scalar),
    buf: *[2047]i256,
    expected_dims: usize,
) CommandError![]const i256 {
    var count: usize = 0;
    while (tokens.next()) |tok| {
        const value = try parseFastI256(tok);
        if (count < expected_dims) {
            buf[count] = value;
        }
        count += 1;
    }
    if (count != expected_dims) return error.DimensionMismatch;
    return buf[0..expected_dims];
}

/// Renders any command failure as a stable, machine-readable error line.
fn writeError(out: *std.ArrayList(u8), gpa: std.mem.Allocator, err: anyerror) error{OutOfMemory}!void {
    const code: []const u8 = switch (err) {
        error.BadRequest => "BadRequest",
        error.UnknownCommand => "UnknownCommand",
        error.NoSuchCollection => "NoSuchCollection",
        error.NoSuchVector => "NoSuchVector",
        error.NoSuchIndex => "NoSuchIndex",
        error.DimensionMismatch => "DimensionMismatch",
        error.ValueOutOfRange => "ValueOutOfRange",
        error.InvalidElementType => "InvalidElementType",
        error.MaxCollectionsReached => "MaxCollectionsReached",
        else => "Internal",
    };
    try out.print(gpa, "ERR {s}\n", .{code});
}

const testing = std.testing;

/// Runs one request and returns the response as a caller-owned slice.
fn send(s: *Server, line: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(testing.allocator);
    try s.execute(std.testing.io, testing.allocator, line, &out);
    return out.toOwnedSlice(testing.allocator);
}

fn expectResponse(s: *Server, line: []const u8, expected: []const u8) !void {
    const got = try send(s, line);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(expected, got);
}

test "protocol: vector lifecycle, search, text, and list" {
    var s = try Server.init(testing.allocator);
    defer _ = s.deinit(testing.allocator);

    try expectResponse(&s, "PING", "PONG\n");
    try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");
    try expectResponse(&s, "NEW 3 2 signed", "OK 1\n");

    try expectResponse(&s, "ADD 0 1 2", "OK 0\n");
    try expectResponse(&s, "ADD 0 5 6", "OK 1\n");
    try expectResponse(&s, "ADD 0 10 20", "OK 2\n");

    // Best-first dot product, k = 2.
    try expectResponse(&s, "SEARCH 0 2 5 6", "OK 2\nHIT 2 170\nHIT 1 61\n");

    // Text participates in results and round-trips with spaces intact.
    try expectResponse(&s, "SETTEXT 0 1 hello, big world", "OK\n");
    try expectResponse(&s, "GETTEXT 0 1", "OK hello, big world\n");
    try expectResponse(&s, "GETTEXT 0 2", "OK\n");
    try expectResponse(&s, "SEARCH 0 2 5 6", "OK 2\nHIT 2 170\nHIT 1 61 hello, big world\n");

    // Deleting frees the id and the text; the hit list shrinks.
    try expectResponse(&s, "DEL 0 1", "OK 1\n");
    try expectResponse(&s, "GETTEXT 0 1", "ERR NoSuchVector\n");
    try expectResponse(&s, "SEARCH 0 2 5 6", "OK 2\nHIT 2 170\nHIT 0 17\n");

    try expectResponse(&s, "LIST", "OK 2\nCOLLECTION 0 2 1 unsigned 2\nCOLLECTION 1 3 2 signed 0\n");
}

test "protocol: drop empties a collection and frees its handle" {
    var s = try Server.init(testing.allocator);
    defer _ = s.deinit(testing.allocator);

    const waited = try send(&s, "NEW 2 1 unsigned");
    testing.allocator.free(waited);
    const added = try send(&s, "ADD 0 1 2");
    testing.allocator.free(added);
    try testing.expectEqual(@as(usize, 1), s.db.collections.items[0].count());

    try expectResponse(&s, "DROP 0", "OK\n");
    try testing.expectEqual(@as(usize, 0), s.db.collections.items[0].count());
    try expectResponse(&s, "LIST", "OK 0\n");
    try expectResponse(&s, "ADD 0 1 2", "ERR NoSuchCollection\n");
    try expectResponse(&s, "DROP 0", "ERR NoSuchCollection\n");

    // Handles are never reused: the next collection is handle 1.
    try expectResponse(&s, "NEW 1 1 unsigned", "OK 1\n");
    try expectResponse(&s, "ADD 1 255", "OK 0\n");
}

test "protocol: malformed input and engine errors are reported, not fatal" {
    var s = try Server.init(testing.allocator);
    defer _ = s.deinit(testing.allocator);

    try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");

    try expectResponse(&s, "BOGUS", "ERR UnknownCommand\n");
    try expectResponse(&s, "", "ERR BadRequest\n");
    try expectResponse(&s, "NEW 2 1", "ERR BadRequest\n");
    try expectResponse(&s, "NEW 2 1 maybe", "ERR BadRequest\n");
    try expectResponse(&s, "NEW 0 1 unsigned", "ERR BadRequest\n");
    try expectResponse(&s, "NEW 2 0 unsigned", "ERR InvalidElementType\n");
    try expectResponse(&s, "NEW 2 33 unsigned", "ERR InvalidElementType\n");

    try expectResponse(&s, "ADD 9 1 2", "ERR NoSuchCollection\n");
    try expectResponse(&s, "ADD 0 1", "ERR DimensionMismatch\n");
    try expectResponse(&s, "ADD 0 1 2 3", "ERR DimensionMismatch\n");
    try expectResponse(&s, "ADD 0 1 x", "ERR BadRequest\n");
    try expectResponse(&s, "ADD 0 1 300", "ERR ValueOutOfRange\n");
    try expectResponse(&s, "ADD 0 -1 2", "ERR ValueOutOfRange\n");
    try expectResponse(&s, "SEARCH 0 0 1", "ERR DimensionMismatch\n");
    try expectResponse(&s, "SEARCH 0 nope 1 2", "ERR BadRequest\n");

    try expectResponse(&s, "DEL 0 42", "ERR NoSuchVector\n");
    try expectResponse(&s, "SETTEXT 0 42 hi", "ERR NoSuchVector\n");
    try expectResponse(&s, "GETTEXT 0 42", "ERR NoSuchVector\n");
    try expectResponse(&s, "GETTEXT 1 0", "ERR NoSuchCollection\n");
    try expectResponse(&s, "SETTEXT 0 0", "ERR NoSuchVector\n");

    // The session is still usable after all of the above.
    try expectResponse(&s, "ADD 0 7 8", "OK 0\n");
    try expectResponse(&s, "SEARCH 0 1 7 8", "OK 1\nHIT 0 113\n");
}

test "protocol: k = 0 returns all hits; empty text clears a payload" {
    var s = try Server.init(testing.allocator);
    defer _ = s.deinit(testing.allocator);

    try expectResponse(&s, "NEW 1 1 unsigned", "OK 0\n");
    try expectResponse(&s, "ADD 0 1", "OK 0\n");
    try expectResponse(&s, "ADD 0 2", "OK 1\n");

    try expectResponse(&s, "SETTEXT 0 0 payload", "OK\n");
    try expectResponse(&s, "SETTEXT 0 0", "OK\n");
    try expectResponse(&s, "GETTEXT 0 0", "OK\n");

    // Empty collection: search succeeds with zero hits.
    try expectResponse(&s, "NEW 1 1 unsigned", "OK 1\n");
    try expectResponse(&s, "SEARCH 1 0 5", "OK 0\n");
}

test "protocol: IVF index build, status, probe, ANN search, and drop" {
    var s = try Server.init(testing.allocator);
    defer _ = s.deinit(testing.allocator);

    try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");
    try expectResponse(&s, "ADD 0 1 2", "OK 0\n");
    try expectResponse(&s, "ADD 0 2 1", "OK 1\n");
    try expectResponse(&s, "ADD 0 9 9", "OK 2\n");
    try expectResponse(&s, "ADD 0 10 10", "OK 3\n");

    try expectResponse(&s, "INDEX 0 STATUS", "OK none 0 0 0\n");
    try expectResponse(&s, "SEARCH_ANN 0 2 5 5", "OK 2\nHIT 3 100\nHIT 2 90\n");

    try expectResponse(&s, "INDEX 0 BUILD 2 2", "OK 2 2\n");
    try expectResponse(&s, "INDEX 0 STATUS", "OK ready 2 2 4\n");
    try expectResponse(&s, "SEARCH_ANN 0 2 5 5", "OK 2\nHIT 3 100\nHIT 2 90\n");

    try expectResponse(&s, "INDEX 0 PROBE 1", "OK 1\n");
    try expectResponse(&s, "INDEX 0 STATUS", "OK ready 2 1 4\n");

    try expectResponse(&s, "ADD 0 7 7", "OK 4\n");
    try expectResponse(&s, "INDEX 0 STATUS", "OK ready 2 1 5\n");
    try expectResponse(&s, "DEL 0 4", "OK 4\n");
    try expectResponse(&s, "INDEX 0 STATUS", "OK ready 2 1 4\n");

    try expectResponse(&s, "INDEX 0 DROP", "OK\n");
    try expectResponse(&s, "INDEX 0 STATUS", "OK none 0 0 0\n");
    try expectResponse(&s, "SEARCH_ANN 0 2 5 5", "OK 2\nHIT 3 100\nHIT 2 90\n");

    try expectResponse(&s, "INDEX 0 BUILD 0", "ERR BadRequest\n");
    try expectResponse(&s, "INDEX 0 BUILD 2 0", "ERR BadRequest\n");
    try expectResponse(&s, "INDEX 0 PROBE", "ERR BadRequest\n");
    try expectResponse(&s, "INDEX 0 PROBE 0", "ERR BadRequest\n");
    try expectResponse(&s, "INDEX 0 PROBE 1", "ERR NoSuchIndex\n");
    try expectResponse(&s, "INDEX 0 NOPE", "ERR BadRequest\n");
    try expectResponse(&s, "INDEX 0", "ERR BadRequest\n");
    try expectResponse(&s, "INDEX 9 STATUS", "ERR NoSuchCollection\n");
    try expectResponse(&s, "SEARCH_ANN 0 0 1 2", "ERR BadRequest\n");
    try expectResponse(&s, "SEARCH_ANN 0 1 1", "ERR DimensionMismatch\n");
    try expectResponse(&s, "SEARCH_ANN 9 1 1 2", "ERR NoSuchCollection\n");
}

fn testDataDir(tmp: *std.testing.TmpDir) ![]u8 {
    return std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/data", .{tmp.sub_path});
}

fn abandonPersistentServer(s: *Server) void {
    if (s.store) |*st| {
        st.deinit(testing.allocator);
        s.store = null;
    }
    s.live.deinit(testing.allocator);
    s.db.deinit(testing.allocator);
}

fn appendIntLe(list: *std.ArrayList(u8), comptime T: type, value: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, value, .little);
    try list.appendSlice(testing.allocator, &buf);
}

test "persistence: data dir lock is exclusive and stale lock reopens" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    var first = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
    try expectResponse(&first, "NEW 1 1 unsigned", "OK 0\n");
    try expectResponse(&first, "ADD 0 7", "OK 0\n");

    const lock_path = try std.fmt.allocPrint(testing.allocator, "{s}/LOCK", .{data_dir});
    defer testing.allocator.free(lock_path);
    const lock_info = try std.Io.Dir.cwd().readFileAlloc(testing.io, lock_path, testing.allocator, .limited(256));
    defer testing.allocator.free(lock_info);
    try testing.expect(std.mem.indexOf(u8, lock_info, "pid=") != null);
    try testing.expect(std.mem.indexOf(u8, lock_info, "started_s=") != null);

    try testing.expectError(
        error.DataDirLocked,
        Server.initPersistent(testing.allocator, testing.io, data_dir, .{}),
    );

    _ = first.deinit(testing.allocator);

    // LOCK is intentionally left behind; the OS released the advisory lock.
    var second = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
    defer _ = second.deinit(testing.allocator);
    try expectResponse(&second, "SEARCH 0 1 7", "OK 1\nHIT 0 49\n");
}

test "persistence: corrupt snapshot fails startup" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    {
        var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
        defer _ = s.deinit(testing.allocator);
        try expectResponse(&s, "NEW 1 1 unsigned", "OK 0\n");
        try expectResponse(&s, "ADD 0 7", "OK 0\n");
    }

    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/snapshot.bin", .{data_dir});
    defer testing.allocator.free(snapshot_path);
    {
        const f = try std.Io.Dir.cwd().openFile(testing.io, snapshot_path, .{ .mode = .read_write });
        defer f.close(testing.io);
        const bad = [1]u8{'X'};
        try f.writePositionalAll(testing.io, &bad, 0);
    }

    try testing.expectError(
        error.CorruptPersistence,
        Server.initPersistent(testing.allocator, testing.io, data_dir, .{}),
    );
}

test "persistence: corrupt snapshot text length is rejected before allocation" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    // Create the directory, then simulate a crash before any snapshot exists.
    {
        var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
        abandonPersistentServer(&s);
    }

    var snapshot: std.ArrayList(u8) = .empty;
    defer snapshot.deinit(testing.allocator);
    try snapshot.appendSlice(testing.allocator, "VECTDB01");
    try appendIntLe(&snapshot, u32, 1); // version
    try appendIntLe(&snapshot, u64, 0); // last_seq
    try appendIntLe(&snapshot, u32, 1); // slot count
    try snapshot.append(testing.allocator, 1); // live collection
    try appendIntLe(&snapshot, u16, 1); // dims
    try snapshot.append(testing.allocator, 1); // elem_size
    try snapshot.append(testing.allocator, 0); // unsigned
    try appendIntLe(&snapshot, u64, 1); // next_id
    try appendIntLe(&snapshot, u64, 1); // count
    try appendIntLe(&snapshot, u64, 0); // vector id
    try snapshot.append(testing.allocator, 7); // raw vector byte
    try appendIntLe(&snapshot, u32, std.math.maxInt(u32)); // bogus text length
    const crc = std.hash.Crc32.hash(snapshot.items);
    try appendIntLe(&snapshot, u32, crc);

    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/snapshot.bin", .{data_dir});
    defer testing.allocator.free(snapshot_path);
    {
        const f = try std.Io.Dir.cwd().createFile(testing.io, snapshot_path, .{ .truncate = true });
        defer f.close(testing.io);
        try f.writePositionalAll(testing.io, snapshot.items, 0);
    }

    try testing.expectError(
        error.CorruptPersistence,
        Server.initPersistent(testing.allocator, testing.io, data_dir, .{}),
    );
}

test "persistence: WAL sequence gap fails startup" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    {
        var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
        try expectResponse(&s, "NEW 1 1 unsigned", "OK 0\n");
        try expectResponse(&s, "ADD 0 7", "OK 0\n");
        abandonPersistentServer(&s);
    }

    const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wal.log", .{data_dir});
    defer testing.allocator.free(wal_path);
    {
        const wal = try std.Io.Dir.cwd().openFile(testing.io, wal_path, .{ .mode = .read_write });
        defer wal.close(testing.io);
        const len = try wal.length(testing.io);
        const data = try testing.allocator.alloc(u8, len);
        defer testing.allocator.free(data);
        _ = try wal.readPositionalAll(testing.io, data, 0);

        const first_len = std.mem.readInt(u32, data[0..4], .little);
        const second_off: usize = 16 + first_len;
        const second_len = std.mem.readInt(u32, data[second_off..][0..4], .little);
        const second_payload = data[second_off + 16 .. second_off + 16 + second_len];
        const second_seq_offset: u64 = second_off + 4;

        // Keep the CRC valid while introducing a sequence gap (2 -> 3).
        var seq_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &seq_bytes, 3, .little);
        var crc = std.hash.Crc32.init();
        crc.update(&seq_bytes);
        crc.update(second_payload);
        var crc_bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &crc_bytes, crc.final(), .little);

        try wal.writePositionalAll(testing.io, &seq_bytes, second_seq_offset);
        try wal.writePositionalAll(testing.io, &crc_bytes, second_off + 12);
    }

    try testing.expectError(
        error.CorruptPersistence,
        Server.initPersistent(testing.allocator, testing.io, data_dir, .{}),
    );
}

test "persistence: graceful restart restores handles, ids, text, and empty collections" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    {
        var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
        defer _ = s.deinit(testing.allocator);

        try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");
        try expectResponse(&s, "ADD 0 3 4", "OK 0\n");
        try expectResponse(&s, "SETTEXT 0 0 alpha beta", "OK\n");
        try expectResponse(&s, "ADD 0 1 2", "OK 1\n");
        try expectResponse(&s, "DEL 0 1", "OK 1\n");
        try expectResponse(&s, "ADD 0 5 6", "OK 2\n");
        try expectResponse(&s, "SETTEXT 0 2 omega", "OK\n");
        try expectResponse(&s, "DROP 0", "OK\n");

        try expectResponse(&s, "NEW 2 2 signed", "OK 1\n");
        try expectResponse(&s, "ADD 1 -1 2", "OK 0\n");
        try expectResponse(&s, "SETTEXT 1 0 neg", "OK\n");
        try expectResponse(&s, "INDEX 1 BUILD 1 1", "OK 1 1\n");

        try expectResponse(&s, "NEW 1 1 unsigned", "OK 2\n");
    }

    {
        var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
        defer _ = s.deinit(testing.allocator);
        try testing.expect(s.store.?.recovery.snapshot_loaded);
        try testing.expectEqual(@as(u64, 0), s.store.?.recovery.wal_records_applied);

        try expectResponse(&s, "LIST", "OK 2\nCOLLECTION 1 2 2 signed 1\nCOLLECTION 2 1 1 unsigned 0\n");
        try expectResponse(&s, "SEARCH 1 10 -1 2", "OK 1\nHIT 0 5 neg\n");
        try expectResponse(&s, "GETTEXT 0 0", "ERR NoSuchCollection\n");
        try expectResponse(&s, "GETTEXT 1 0", "OK neg\n");
        try expectResponse(&s, "SEARCH_ANN 1 10 -1 2", "OK 1\nHIT 0 5 neg\n");

        // The advisory index is not persisted; ANN fell back to exact above.
        try expectResponse(&s, "INDEX 1 STATUS", "OK none 0 0 0\n");

        // Vector ids and lifetime collection handles keep advancing.
        try expectResponse(&s, "ADD 1 3 4", "OK 1\n");
        try expectResponse(&s, "ADD 2 7", "OK 0\n");
        try expectResponse(&s, "NEW 2 1 unsigned", "OK 3\n");
        try expectResponse(&s, "ADD 3 8 9", "OK 0\n");
    }
}

test "persistence: WAL replay recovers mutations and ignores a torn tail" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    {
        var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
        try testing.expectEqual(store_mod.WalSync.page_cache, s.store.?.wal_sync);
        try testing.expect(s.store.?.periodic == null);
        try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");
        try expectResponse(&s, "ADD 0 1 2", "OK 0\n");
        try expectResponse(&s, "ADD 0 3 4", "OK 1\n");
        try expectResponse(&s, "SETTEXT 0 0 first", "OK\n");
        try expectResponse(&s, "DEL 0 0", "OK 0\n");
        try expectResponse(&s, "ADD 0 5 6", "OK 2\n");
        try expectResponse(&s, "SETTEXT 0 2 second", "OK\n");

        try expectResponse(&s, "NEW 1 1 unsigned", "OK 1\n");
        try expectResponse(&s, "ADD 1 9", "OK 0\n");
        try expectResponse(&s, "DROP 1", "OK\n");
        try expectResponse(&s, "NEW 2 1 unsigned", "OK 2\n");

        // Simulate a crash: close files without writing a snapshot.
        abandonPersistentServer(&s);
    }

    // Append a torn final record. Startup must recover the valid prefix.
    const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wal.log", .{data_dir});
    defer testing.allocator.free(wal_path);
    {
        const wal = try std.Io.Dir.cwd().openFile(testing.io, wal_path, .{ .mode = .read_write });
        defer wal.close(testing.io);
        const len = try wal.length(testing.io);
        try wal.writePositionalAll(testing.io, "torn-wal-tail", len);
    }

    {
        var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
        defer _ = s.deinit(testing.allocator);
        try testing.expect(!s.store.?.recovery.snapshot_loaded);
        try testing.expect(s.store.?.recovery.wal_records_applied > 0);
        try testing.expect(s.store.?.recovery.wal_discarded_bytes > 0);

        try expectResponse(&s, "LIST", "OK 2\nCOLLECTION 0 2 1 unsigned 2\nCOLLECTION 2 2 1 unsigned 0\n");
        try expectResponse(&s, "SEARCH 0 10 5 6", "OK 2\nHIT 2 61 second\nHIT 1 39\n");
        try expectResponse(&s, "GETTEXT 0 0", "ERR NoSuchVector\n");
        try expectResponse(&s, "GETTEXT 0 2", "OK second\n");
        try expectResponse(&s, "ADD 0 7 8", "OK 3\n");
        try expectResponse(&s, "ADD 2 4 5", "OK 0\n");
        try expectResponse(&s, "NEW 1 1 unsigned", "OK 3\n");

        // The torn suffix was truncated; only valid WAL bytes remain.
        const wal = try std.Io.Dir.cwd().openFile(testing.io, wal_path, .{});
        defer wal.close(testing.io);
        var wal_reader = wal.reader(testing.io, &.{});
        const data = try wal_reader.interface.allocRemaining(testing.allocator, .unlimited);
        defer testing.allocator.free(data);
        try testing.expect(std.mem.indexOf(u8, data, "torn-wal-tail") == null);
    }
}

test "persistence: final checkpoint failure is reported" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
    try expectResponse(&s, "NEW 1 1 unsigned", "OK 0\n");

    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/snapshot.bin", .{data_dir});
    defer testing.allocator.free(snapshot_path);
    try std.Io.Dir.cwd().createDir(testing.io, snapshot_path, .default_dir);

    try testing.expect(!s.deinit(testing.allocator));
}

test "persistence: WAL sync modes survive replay, torn tail, and checkpoint" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try testDataDir(&tmp);
    defer testing.allocator.free(base_dir);

    const modes = [_]store_mod.WalSync{ .page_cache, .periodic, .fsync, .io_uring };
    for (modes, 0..) |mode, mode_i| {
        const data_dir = try std.fmt.allocPrint(testing.allocator, "{s}/mode-{d}", .{ base_dir, mode_i });
        defer testing.allocator.free(data_dir);

        {
            var s = Server.initPersistent(testing.allocator, testing.io, data_dir, .{ .wal_sync = mode }) catch |err| switch (err) {
                error.IoUringUnavailable => continue,
                else => return err,
            };
            try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");
            try expectResponse(&s, "ADD 0 1 2", "OK 0\n");
            try expectResponse(&s, "SETTEXT 0 0 mode", "OK\n");
            abandonPersistentServer(&s);
        }

        const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wal.log", .{data_dir});
        defer testing.allocator.free(wal_path);
        {
            const wal = try std.Io.Dir.cwd().openFile(testing.io, wal_path, .{ .mode = .read_write });
            defer wal.close(testing.io);
            const len = try wal.length(testing.io);
            try wal.writePositionalAll(testing.io, "torn", len);
        }

        {
            var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{ .wal_sync = mode });
            try expectResponse(&s, "SEARCH 0 10 1 2", "OK 1\nHIT 0 5 mode\n");
            try expectResponse(&s, "ADD 0 3 4", "OK 1\n");
            try testing.expectEqual(@as(u64, 3), s.store.?.recovery.wal_records_applied);
            try testing.expect(s.store.?.recovery.wal_discarded_bytes >= 4);
            try testing.expect(s.deinit(testing.allocator));
        }

        {
            var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{ .wal_sync = mode });
            defer _ = s.deinit(testing.allocator);
            try testing.expect(s.store.?.recovery.snapshot_loaded);
            try expectResponse(&s, "SEARCH 0 10 3 4", "OK 2\nHIT 1 25\nHIT 0 11 mode\n");
        }
    }
}

test "persistence: periodic WAL mode syncs dirty records in background" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{
        .wal_sync = .periodic,
        .periodic_sync_interval = std.Io.Duration.fromMilliseconds(2),
    });
    try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");
    try expectResponse(&s, "ADD 0 1 2", "OK 0\n");

    const base_syncs = s.store.?.periodicSyncCount();
    var attempts: usize = 0;
    while (s.store.?.periodicSyncCount() == base_syncs and attempts < 500) : (attempts += 1) {
        std.Io.sleep(testing.io, std.Io.Duration.fromMilliseconds(1), .awake) catch {};
    }
    try testing.expect(s.store.?.periodicSyncCount() > base_syncs);
    try testing.expect(!s.store.?.isFailed());

    try expectResponse(&s, "ADD 0 3 4", "OK 1\n");
    const after_add = s.store.?.periodicSyncCount();
    attempts = 0;
    while (s.store.?.periodicSyncCount() == after_add and attempts < 500) : (attempts += 1) {
        std.Io.sleep(testing.io, std.Io.Duration.fromMilliseconds(1), .awake) catch {};
    }
    try testing.expect(s.store.?.periodicSyncCount() > after_add);
    try testing.expect(s.deinit(testing.allocator));

    var reopened = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{
        .wal_sync = .periodic,
        .periodic_sync_interval = std.Io.Duration.fromMilliseconds(2),
    });
    defer _ = reopened.deinit(testing.allocator);
    try expectResponse(&reopened, "SEARCH 0 10 3 4", "OK 2\nHIT 1 25\nHIT 0 11\n");
}

test "persistence: WAL write failure leaves in-memory state unchanged" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data_dir = try testDataDir(&tmp);
    defer testing.allocator.free(data_dir);

    var s = try Server.initPersistent(testing.allocator, testing.io, data_dir, .{});
    defer _ = s.deinit(testing.allocator);

    try expectResponse(&s, "NEW 2 1 unsigned", "OK 0\n");
    try expectResponse(&s, "ADD 0 1 2", "OK 0\n");
    try expectResponse(&s, "SETTEXT 0 0 original", "OK\n");

    const st = &s.store.?;

    // Inject a failure inside `appendRecord` (io_uring mode without a ring).
    st.wal_sync = .io_uring;
    try expectResponse(&s, "NEW 2 1 unsigned", "ERR Internal\n");
    try testing.expect(st.isFailed());
    st.wal_sync = .page_cache;
    st.failed = false;
    try expectResponse(&s, "LIST", "OK 1\nCOLLECTION 0 2 1 unsigned 1\n");

    st.wal_sync = .io_uring;
    try expectResponse(&s, "ADD 0 3 4", "ERR Internal\n");
    try testing.expect(st.isFailed());
    st.wal_sync = .page_cache;
    st.failed = false;
    try expectResponse(&s, "LIST", "OK 1\nCOLLECTION 0 2 1 unsigned 1\n");
    try expectResponse(&s, "SEARCH 0 10 1 2", "OK 1\nHIT 0 5 original\n");

    st.wal_sync = .io_uring;
    try expectResponse(&s, "SETTEXT 0 0 updated", "ERR Internal\n");
    try testing.expect(st.isFailed());
    st.wal_sync = .page_cache;
    st.failed = false;
    try expectResponse(&s, "GETTEXT 0 0", "OK original\n");

    st.wal_sync = .io_uring;
    try expectResponse(&s, "DEL 0 0", "ERR Internal\n");
    try testing.expect(st.isFailed());
    st.wal_sync = .page_cache;
    st.failed = false;
    try expectResponse(&s, "GETTEXT 0 0", "OK original\n");

    st.wal_sync = .io_uring;
    try expectResponse(&s, "DROP 0", "ERR Internal\n");
    try testing.expect(st.isFailed());
    st.wal_sync = .page_cache;
    st.failed = false;
    try expectResponse(&s, "LIST", "OK 1\nCOLLECTION 0 2 1 unsigned 1\n");

    // Failed ADD did not consume vector id 1, and failed NEW did not consume handle 1.
    try expectResponse(&s, "ADD 0 3 4", "OK 1\n");
    try expectResponse(&s, "NEW 2 1 unsigned", "OK 1\n");
}
