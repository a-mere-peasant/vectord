const std = @import("std");
const kernels = @import("kernels.zig");
const ivf_mod = @import("ivf.zig");
const Ivf = ivf_mod.Ivf;

/// A collection of vectors of user-chosen integer types.
///
/// The user declares, per collection, the type of one dimension as a signed
/// integer of at most 256 bits. Since the type is a runtime option, it is
/// stored type-erased: dimensions are kept as little-endian bytes in a flat
/// buffer, described by `elem_size` (width in bytes) and `signed`. The API's
/// interchange type is `i256`, which can represent every supported stored
/// type: `get` sign- or zero-extends into `i256`, and `add_vector`
/// validates that each element fits the declared type.
///
/// The vectors are stored in one flat, contiguous byte buffer. Each vector
/// lives in a *slot*: slot `s` owns `size * elem_size` bytes starting at
/// `slot_offset.items[s]`. Deleting a vector never moves data — its slot is
/// marked dead (cleared in `alive`) and pushed onto `free_list`, so a later
/// add can reclaim it (recycled slots reuse their exact byte span). This
/// layout is cache friendly and lets similarity scans read each vector as a
/// single contiguous slice.
///
/// Every vector receives a monotonically increasing id when added (`next_id`),
/// unique for the collection's lifetime and never reused, even though slots
/// are recycled. Ids are the public handle; slots are internal storage.
///
/// Note that a `Collection` owns its vector buffer; treat a duplicated
/// `Collection` value as a view, not a second owner. It also owns each
/// slot's text payload (`texts`), which is freed when the vector is deleted
/// and by `deinit`.
///
/// One search result: the vector's public id and its similarity score.
/// `score` is a dot product (raw similarity, not a distance — higher means
/// more similar); decode layer is `f64`, so scores are approximate for
/// extreme i256 magnitudes (beyond ~2^53 the f64 mantissa truncates).
pub const Hit = struct {
    id: u64,
    score: f64,
};

/// State of a collection's advisory index.
pub const IvfState = enum { none, ready, dirty };

/// Read-only index state for the protocol layer.
pub const IvfStatus = struct {
    state: IvfState,
    nlist: u32 = 0,
    nprobe: u32 = 0,
    indexed: usize = 0,
};

/// Result of a successful IVF build.
pub const IvfBuild = struct {
    nlist: u32,
    nprobe: u32,
};

/// Upper bound on coarse centroids accepted by a build. Larger values make
/// the coarse search expensive without meaningfully improving recall.
pub const max_ivf_nlist: u32 = 4096;

/// Training sample cap for the k-means pass. Assignment still visits every
/// live vector, but centroids are learned from this many points.
const ivf_sample_size: usize = 10_000;

/// Number of Lloyd iterations for the initial implementation.
const ivf_train_iterations: usize = 8;

/// Sort comparator: best (highest) score first.
fn scoreDesc(_: void, a: Hit, b: Hit) bool {
    return a.score > b.score;
}

/// Inserts `hit` into a list kept sorted by descending score (binary search,
/// then shift). Used only for the bounded top-k buffer during a search.
fn insertHit(gpa: std.mem.Allocator, hits: *std.ArrayList(Hit), hit: Hit) !void {
    var lo: usize = 0;
    var hi: usize = hits.items.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (hits.items[mid].score >= hit.score) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    try hits.insert(gpa, lo, hit);
}

/// Writes `value` as `elem_size` little-endian bytes. Used for both stored
/// vectors and the temporary query buffer, so the two encodings cannot drift.
fn writeElementLE(dst: []u8, value: i256, elem_size: u8) void {
    var raw: u256 = @bitCast(value);
    for (0..elem_size) |i| {
        dst[i] = @truncate(raw);
        raw >>= 8;
    }
}

/// Decodes one element from its little-endian stored bytes, sign- or
/// zero-extending it into `i256`.
fn decodeElementLE(bytes: []const u8, signed: bool) i256 {
    var raw: u256 = 0;
    for (bytes, 0..) |byte, i| {
        raw |= @as(u256, byte) << @intCast(8 * i);
    }

    const bits: u32 = @as(u32, @intCast(bytes.len)) * 8;
    if (signed) {
        const sign_bit: u256 = @as(u256, 1) << @as(u8, @intCast(bits - 1));
        if (raw & sign_bit != 0 and bits < 256) {
            raw |= @as(u256, std.math.maxInt(u256)) << @as(u8, @intCast(bits));
        }
    }
    return @bitCast(raw);
}

/// Shared top-k buffer for both the typed and the generic search paths.
const TopK = struct {
    gpa: std.mem.Allocator,
    hits: std.ArrayList(Hit) = .empty,
    limit: usize,
    want_all: bool,

    fn init(gpa: std.mem.Allocator, limit: usize, want_all: bool) TopK {
        return .{ .gpa = gpa, .limit = limit, .want_all = want_all };
    }

    fn deinit(self: *TopK) void {
        self.hits.deinit(self.gpa);
    }

    /// The current worst score once the buffer is full, or null while the
    /// result can still accept any hit without pruning.
    fn worst(self: *const TopK) ?f64 {
        if (self.want_all or self.hits.items.len < self.limit) return null;
        return self.hits.items[self.hits.items.len - 1].score;
    }

    fn add(self: *TopK, hit: Hit) !void {
        if (self.want_all) {
            try self.hits.append(self.gpa, hit);
        } else if (self.hits.items.len < self.limit) {
            try insertHit(self.gpa, &self.hits, hit);
        } else if (hit.score > self.hits.items[self.hits.items.len - 1].score) {
            _ = self.hits.pop();
            try insertHit(self.gpa, &self.hits, hit);
        }
    }

    fn finish(self: *TopK) ![]Hit {
        if (self.want_all) std.mem.sort(Hit, self.hits.items, {}, scoreDesc);
        return self.hits.toOwnedSlice(self.gpa);
    }
};

pub const Collection = struct {
    /// Width in bytes of one stored dimension (1..32).
    elem_size: u8,
    /// Whether one stored dimension is signed.
    signed: bool,
    /// Number of dimensions per vector (the runtime stride into `dims`).
    size: u11,
    /// All stored vectors, back to back, in little-endian bytes. Each slot's
    /// span starts at `slot_offset.items[slot]` and is `stride` bytes long.
    dims: std.ArrayList(u8),

    /// Per slot: the text payload associated with the vector (bytes owned by
    /// this collection). Slot-aligned with `dims`/`slot_offset`/`slot_id`.
    /// A zero-length entry means "no text"; dead slots never own text.
    texts: std.ArrayList([]u8),

    /// Per slot: the Euclidean (L2) norm of the stored vector, cached for
    /// search pruning. Slot-aligned with the other parallel arrays. Dead
    /// slots may hold a stale value (it is refreshed when a slot is
    /// recycled).
    norms: std.ArrayList(f64),

    /// Per slot: start of the slot's byte span within `dims`.
    slot_offset: std.ArrayList(u32),

    /// Per slot: the id of the vector currently occupying it (reverse of the
    /// id→slot mapping). Updated when a slot is recycled under a fresh id.
    slot_id: std.ArrayList(u64),

    vector_to_slot: std.AutoHashMapUnmanaged(u64, u32),

    /// Dead slots whose storage can be reclaimed by the next add.
    free_list: std.ArrayList(u32),

    /// Per slot: whether the slot currently holds a live vector.
    alive: std.DynamicBitSetUnmanaged,

    /// Id of the next vector added (monotonic, never reused). Grows with
    /// total successful adds; unrelated to the slot count, which is bounded
    /// by the high-water mark of live vectors.
    next_id: u64 = 0,

    /// Advisory IVF index. Null until `INDEX ... BUILD`; exact search never
    /// consults it. Incremental updates happen after a vector commit and may
    /// mark it dirty, in which case ANN search falls back to exact search.
    ivf_index: ?Ivf = null,

    /// Number of live (stored) vectors. The bitmap is the tally.
    pub fn count(c: *const Collection) usize {
        return c.alive.count();
    }

    /// Returns the bytes of the vector stored in `slot` as one contiguous
    /// slice. Returns null if the slot does not exist or is free (tombstoned).
    pub fn vector_bytes(c: *const Collection, slot: usize) ?[]u8 {
        if (slot >= c.alive.bit_length or !c.alive.isSet(slot)) return null;
        const stride_bytes: usize = @as(usize, c.size) * c.elem_size;
        const start: usize = c.slot_offset.items[slot];
        return c.dims.items[start..][0..stride_bytes];
    }

    /// Returns dimension `dim` of the vector stored in `slot`, extended into
    /// `i256`. Returns null if the slot does not exist or is free, or if
    /// `dim` is out of range.
    pub fn get(c: *const Collection, slot: usize, dim: usize) ?i256 {
        if (dim >= c.size) return null;
        const bytes = c.vector_bytes(slot) orelse return null;
        const start = dim * c.elem_size;
        return decodeElementLE(bytes[start..][0..c.elem_size], c.signed);
    }

    /// Returns the stored bytes for the live vector with `vector_id`, or null
    /// if that id is unknown or tombstoned.
    pub fn vectorBytesById(c: *const Collection, vector_id: u64) ?[]const u8 {
        const slot = c.vector_to_slot.get(vector_id) orelse return null;
        if (!c.alive.isSet(slot)) return null;
        const bytes = c.vector_bytes(slot) orelse return null;
        return bytes;
    }

    /// Attaches `text` to the vector with `vector_id`, replacing any previous
    /// payload. The bytes are copied; the caller keeps ownership of `text`.
    /// Empty text clears the payload.
    ///
    /// Throws `error.DoesNotExist` if no live vector has that id, and
    /// `error.OutOfMemory` if the copy fails — in which case the previous
    /// payload stays untouched.
    pub fn set_text(c: *Collection, gpa: std.mem.Allocator, vector_id: u64, text: []const u8) CollectionError!void {
        const slot: u32 = c.vector_to_slot.get(vector_id) orelse return error.DoesNotExist;
        if (!c.alive.isSet(slot)) return error.DoesNotExist;

        // Copy first: on OOM the old payload must stay intact.
        const copy = try gpa.dupe(u8, text);
        c.replace_text_owned(gpa, vector_id, copy);
    }

    /// Commits a caller-allocated text payload to a live vector, freeing the
    /// previous payload if any. Infallible so callers can log to the WAL
    /// after allocating the replacement and before mutating state.
    pub fn replace_text_owned(c: *Collection, gpa: std.mem.Allocator, vector_id: u64, owned_text: []u8) void {
        const slot: u32 = c.vector_to_slot.get(vector_id).?;
        std.debug.assert(c.alive.isSet(slot));
        const old = c.texts.items[slot];
        c.texts.items[slot] = owned_text;
        if (old.len > 0) gpa.free(old);
    }

    /// Returns the text payload of the vector with `vector_id`, or null if
    /// the vector does not exist, is no longer live, or has no text.
    pub fn get_text(c: *const Collection, vector_id: u64) ?[]const u8 {
        const slot: u32 = c.vector_to_slot.get(vector_id) orelse return null;
        if (!c.alive.isSet(slot)) return null;
        const text = c.texts.items[slot];
        if (text.len == 0) return null;
        return text;
    }

    /// Whether `vector_id` currently names a live vector in this collection.
    pub fn has_vector(c: *const Collection, vector_id: u64) bool {
        const slot = c.vector_to_slot.get(vector_id) orelse return false;
        return c.alive.isSet(slot);
    }

    /// Releases every buffer owned by the collection, leaving it empty (no
    /// vectors, no text, no ids). Safe to call more than once, which is what
    /// lets the owner and `Database.deinit` both run it.
    pub fn deinit(c: *Collection, gpa: std.mem.Allocator) void {
        if (c.ivf_index) |*idx| idx.deinit(gpa);
        c.ivf_index = null;
        for (c.texts.items) |text| {
            if (text.len > 0) gpa.free(text);
        }
        c.texts.deinit(gpa);
        c.norms.deinit(gpa);
        c.dims.deinit(gpa);
        c.slot_offset.deinit(gpa);
        c.slot_id.deinit(gpa);
        c.vector_to_slot.deinit(gpa);
        c.free_list.deinit(gpa);
        c.alive.deinit(gpa);
        c.* = .{
            .elem_size = c.elem_size,
            .signed = c.signed,
            .size = c.size,
            .dims = .empty,
            .texts = .empty,
            .norms = .empty,
            .slot_offset = .empty,
            .slot_id = .empty,
            .vector_to_slot = .empty,
            .free_list = .empty,
            .alive = .{},
            .next_id = 0,
        };
    }

    /// Adds a vector to the collection, returning its newly assigned id —
    /// unique for the collection's lifetime, never reused, consumed only on
    /// success. On failure nothing is stored (and on `ValueOutOfRange`
    /// nothing is even allocated).
    ///
    /// Throws `error.DimensionMismatch` unless `elems.len == size` dimensions,
    /// `error.ValueOutOfRange` if any element does not fit in the declared
    /// type, and `error.OutOfMemory` if the allocator cannot provide the
    /// memory needed.
    pub fn add_vector(c: *Collection, gpa: std.mem.Allocator, elems: []const i256) CollectionError!u64 {
        if (elems.len != c.size) return error.DimensionMismatch;
        const stride: usize = elems.len * c.elem_size;

        // 1. Pure validation: no allocation, no mutation. A rejected vector
        //    must not leave any partial growth behind.
        for (elems) |elem| {
            if (!c.fits(elem)) return error.ValueOutOfRange;
        }

        // The id this vector will get. Consumed (and `next_id` advanced)
        // only after every write has succeeded.
        const id = c.next_id;

        // Cache the norm while the validated elements are in hand. Pure math:
        // cannot fail, and is the same value whether the slot is new or
        // recycled.
        var norm_sq: f64 = 0;
        for (elems) |elem| {
            const f: f64 = @floatFromInt(elem);
            norm_sq += f * f;
        }
        const norm = @sqrt(norm_sq);

        var slot: u32 = undefined;
        var start: usize = undefined;
        var grown = false;
        var recycled = false;

        if (c.free_list.pop()) |s| {
            // Recycle: all parallel arrays already cover `s`, and `dims`
            // already has its byte span. Nothing is grown; bytes are
            // overwritten in place.
            recycled = true;
            slot = s;
            start = c.slot_offset.items[slot];
        } else {
            grown = true;
            slot = @intCast(c.slot_offset.items.len); // new index in every parallel array
            start = c.dims.items.len; // fresh span = current end of the flat buffer
        }

        // 2. Fallible part, all-or-nothing. Any failure below restores the
        //    collection exactly: the slot goes back to the free list, the id
        //    mapping is removed, no id is consumed, no half-live vector.
        errdefer {
            _ = c.vector_to_slot.remove(id);
            if (grown) {
                c.dims.shrinkRetainingCapacity(start);
                c.slot_id.shrinkRetainingCapacity(slot);
                c.slot_offset.shrinkRetainingCapacity(slot);
                c.texts.shrinkRetainingCapacity(slot);
                c.norms.shrinkRetainingCapacity(slot);
                // Shrinking the mask array is a truncation, so it cannot
                // fail with any allocator we use.
                c.alive.resize(gpa, slot, false) catch unreachable;
            } else if (recycled) {
                // The slot was popped from the free list: put it back.
                // Capacity is guaranteed after the pop.
                c.free_list.appendAssumeCapacity(slot);
            }
        }

        if (grown) {
            try c.alive.resize(gpa, @as(usize, slot) + 1, false); // new bits born dead
            try c.slot_offset.append(gpa, @intCast(start));
            try c.slot_id.append(gpa, id);
            try c.texts.append(gpa, &.{});
            try c.norms.append(gpa, norm);
            try c.dims.resize(gpa, start + stride);
        }
        // Both paths need the id → slot bridge: a recycled slot gets a new
        // id, and the old id must resolve again after this point.
        try c.vector_to_slot.put(gpa, id, slot);

        // 3. Commit — infallible from this point on: all writes target
        //    memory that already exists (the bitmap, populated parallel
        //    entries, and the slot's byte span).
        for (elems, 0..) |elem, i| {
            const base = start + i * c.elem_size;
            writeElementLE(c.dims.items[base..][0..c.elem_size], elem, c.elem_size);
        }
        c.alive.set(slot);
        c.slot_id.items[slot] = id; // recycled slots take the new id here
        c.norms.items[slot] = norm; // ...and the new norm here
        c.next_id = id + 1;

        // Post-commit only: an index update may fail, but it must never turn
        // a successful vector add into a failure. A dirty index makes ANN
        // search fall back to exact search until REBUILD repairs it.
        c.indexAddSlot(gpa, id, slot);
        return id;
    }

    /// Restores a live vector from persisted raw bytes and text. This is a
    /// low-level recovery hook: it appends a fresh internal slot for an
    /// explicit public id and does not change `next_id` or update the IVF
    /// index. The persistence loader is responsible for validating ids and
    /// restoring `next_id` after the collection is complete.
    pub fn restore_vector(
        c: *Collection,
        gpa: std.mem.Allocator,
        vector_id: u64,
        raw: []const u8,
        text: []const u8,
    ) CollectionError!void {
        const stride: usize = @as(usize, c.size) * c.elem_size;
        if (raw.len != stride) return error.DimensionMismatch;
        if (c.has_vector(vector_id)) return error.DoesNotExist;

        var norm_sq: f64 = 0;
        for (0..c.size) |dim| {
            const value = decodeElementLE(raw[dim * c.elem_size ..][0..c.elem_size], c.signed);
            const f: f64 = @floatFromInt(value);
            norm_sq += f * f;
        }
        const norm = @sqrt(norm_sq);

        var text_copy: []u8 = &.{};
        if (text.len > 0) text_copy = try gpa.dupe(u8, text);
        errdefer if (text_copy.len > 0) gpa.free(text_copy);

        const slot: u32 = @intCast(c.slot_offset.items.len);
        const start: usize = c.dims.items.len;

        errdefer {
            _ = c.vector_to_slot.remove(vector_id);
            c.dims.shrinkRetainingCapacity(start);
            c.slot_id.shrinkRetainingCapacity(slot);
            c.slot_offset.shrinkRetainingCapacity(slot);
            c.texts.shrinkRetainingCapacity(slot);
            c.norms.shrinkRetainingCapacity(slot);
            c.alive.resize(gpa, slot, false) catch unreachable;
        }

        try c.alive.resize(gpa, @as(usize, slot) + 1, false);
        try c.slot_offset.append(gpa, @intCast(start));
        try c.slot_id.append(gpa, vector_id);
        try c.texts.append(gpa, text_copy);
        try c.norms.append(gpa, norm);
        try c.dims.resize(gpa, start + stride);
        try c.vector_to_slot.put(gpa, vector_id, slot);

        @memcpy(c.dims.items[start..][0..stride], raw);
        c.alive.set(slot);
    }

    /// Deletes the vector with `vector_id`, returning that id.
    ///
    /// The slot is tombstoned (its bytes and metadata stay put until a later
    /// add recycles them); its text payload is freed immediately. Throws
    /// `error.DoesNotExist` if no live vector has that id, and
    /// `error.OutOfMemory` if the free list cannot grow — in which case
    /// nothing is deleted.
    pub fn delete_vector(c: *Collection, gpa: std.mem.Allocator, vector_id: u64) CollectionError!u64 {
        const slot: u32 = c.vector_to_slot.get(vector_id) orelse return error.DoesNotExist;
        if (!c.alive.isSet(slot)) return error.DoesNotExist;

        // Fallible first: on OOM the vector must remain live and reachable.
        try c.free_list.append(gpa, slot);

        // Commit (infallible). The id mapping is removed so that a stale
        // client reference fails loudly instead of hitting whatever lands
        // in this slot next (the ABA hazard ids exist to prevent).
        c.alive.unset(slot);
        _ = c.vector_to_slot.remove(vector_id);

        // The dead slot must own no text (see the `texts` field doc).
        const text = c.texts.items[slot];
        if (text.len > 0) gpa.free(text);
        c.texts.items[slot] = &.{};

        // Post-commit index bookkeeping. Deletion is not allowed to fail; if
        // the id is unexpectedly absent the index is marked dirty instead.
        c.indexRemove(vector_id);
        return vector_id;
    }

    /// Dot-product similarity search over all live vectors.
    ///
    /// Returns up to `k` hits sorted best-first (highest dot product). Pass
    /// `k == 0` for all live vectors. The query must have exactly `size`
    /// dimensions. The returned slice is owned by the caller and must be
    /// freed with `gpa`.
    ///
    /// For 1- and 2-byte elements the scan uses typed SIMD kernels over the
    /// stored little-endian bytes, with integer accumulation that is exact
    /// for the supported dimension range. Wider elements, and queries whose
    /// values do not fit the collection type, use the generic `f64`/`i256`
    /// path. That path is approximate beyond ~2^53, as before. Tombstoned
    /// slots are skipped by both paths.
    ///
    /// For `k > 0`, candidates are pruned with Cauchy–Schwarz: since
    /// `dot(q, v) <= ||q|| * ||v||`, a vector whose cached norm makes that
    /// bound no better than the current kth score cannot enter the result,
    /// so its dimensions are never decoded. A tiny relative slack keeps
    /// rounding in the cached norms from pruning a possible tie.
    ///
    /// Throws `error.DimensionMismatch` and `error.OutOfMemory`.
    pub fn search(c: *const Collection, gpa: std.mem.Allocator, query: []const i256, k: u16) CollectionError![]Hit {
        if (query.len != c.size) return error.DimensionMismatch;

        // The norm is needed for pruning on both paths; compute it once.
        var query_norm_sq: f64 = 0;
        for (query) |elem| {
            const f: f64 = @floatFromInt(elem);
            query_norm_sq += f * f;
        }
        const query_norm = @sqrt(query_norm_sq);

        // Typed fast path. Values must fit the stored type: otherwise the
        // generic path preserves the historical behavior for arbitrary i256
        // query components.
        if (kernels.little_endian and (c.elem_size <= 2 or c.elem_size == 4) and c.queryFits(query)) {
            const query_bytes = try c.encodeQuery(gpa, query);
            defer gpa.free(query_bytes);

            switch (c.elem_size) {
                1 => return if (c.signed)
                    c.searchTyped(gpa, query_bytes, query_norm, k, i32, kernels.dotI8)
                else
                    c.searchTyped(gpa, query_bytes, query_norm, k, u32, kernels.dotU8),
                2 => return if (c.signed)
                    c.searchTyped(gpa, query_bytes, query_norm, k, i64, kernels.dotI16)
                else
                    c.searchTyped(gpa, query_bytes, query_norm, k, u64, kernels.dotU16),
                4 => return if (c.signed)
                    c.searchTyped(gpa, query_bytes, query_norm, k, f64, kernels.dotI32)
                else
                    c.searchTyped(gpa, query_bytes, query_norm, k, f64, kernels.dotU32),
                else => unreachable,
            }
        }

        return c.searchGeneric(gpa, query, query_norm, k);
    }

    /// Whether every query component fits this collection's element type.
    fn queryFits(c: *const Collection, query: []const i256) bool {
        for (query) |elem| {
            if (!c.fits(elem)) return false;
        }
        return true;
    }

    /// Validates `elems` against the collection schema and encodes them as
    /// little-endian bytes suitable for storage or WAL logging.
    pub fn encode_vector(c: *const Collection, gpa: std.mem.Allocator, elems: []const i256) CollectionError![]u8 {
        if (elems.len != c.size) return error.DimensionMismatch;
        for (elems) |elem| {
            if (!c.fits(elem)) return error.ValueOutOfRange;
        }
        return c.encodeQuery(gpa, elems);
    }

    /// Encodes validated query components into the same little-endian layout
    /// as stored vectors.
    fn encodeQuery(c: *const Collection, gpa: std.mem.Allocator, query: []const i256) ![]u8 {
        const bytes = try gpa.alloc(u8, query.len * @as(usize, c.elem_size));
        errdefer gpa.free(bytes);

        for (query, 0..) |elem, i| {
            const base = i * @as(usize, c.elem_size);
            writeElementLE(bytes[base..][0..c.elem_size], elem, c.elem_size);
        }
        return bytes;
    }

    /// Typed scan: the kernel reads the stored bytes and the pre-encoded query
    /// directly, then the integer result is converted to f64 once per vector.
    fn searchTyped(
        c: *const Collection,
        gpa: std.mem.Allocator,
        query_bytes: []const u8,
        query_norm: f64,
        k: u16,
        comptime Acc: type,
        comptime dot: fn ([]const u8, []const u8) Acc,
    ) CollectionError![]Hit {
        const want_all = k == 0;
        const limit: usize = if (want_all) std.math.maxInt(usize) else k;
        var top = TopK.init(gpa, limit, want_all);
        errdefer top.deinit();
        if (!want_all) try top.hits.ensureTotalCapacity(gpa, limit);

        const stride: usize = @as(usize, c.size) * c.elem_size;
        const dims_ptr = c.dims.items.ptr;
        const offsets = c.slot_offset.items;
        const slot_ids = c.slot_id.items;
        const norms = c.norms.items;
        const scaled_qnorm = query_norm * (1.0 + 1e-12);
        var full = false;
        var worst: f64 = -std.math.inf(f64);

        var slot: usize = 0;
        while (slot < c.alive.bit_length) : (slot += 1) {
            if (!c.alive.isSet(slot)) continue;

            if (full and scaled_qnorm * norms[slot] <= worst) continue;

            const start: usize = offsets[slot];
            const bytes = dims_ptr[start..][0..stride];
            const score: f64 = if (Acc == f64) dot(bytes, query_bytes) else @floatFromInt(dot(bytes, query_bytes));
            if (want_all) {
                try top.hits.append(gpa, .{ .id = slot_ids[slot], .score = score });
            } else if (!full) {
                try insertHit(gpa, &top.hits, .{ .id = slot_ids[slot], .score = score });
                if (top.hits.items.len == limit) {
                    full = true;
                    worst = top.hits.items[limit - 1].score;
                }
            } else if (score > worst) {
                _ = top.hits.pop();
                try insertHit(gpa, &top.hits, .{ .id = slot_ids[slot], .score = score });
                worst = top.hits.items[limit - 1].score;
            }
        }

        return top.finish();
    }

    /// Generic path for wide elements and out-of-range query components.
    fn searchGeneric(
        c: *const Collection,
        gpa: std.mem.Allocator,
        query: []const i256,
        query_norm: f64,
        k: u16,
    ) CollectionError![]Hit {
        const q = try gpa.alloc(f64, query.len);
        defer gpa.free(q);
        for (query, 0..) |elem, i| q[i] = @floatFromInt(elem);

        const want_all = k == 0;
        const limit: usize = if (want_all) std.math.maxInt(usize) else k;
        var top = TopK.init(gpa, limit, want_all);
        errdefer top.deinit();

        const elem_size: usize = c.elem_size;
        const stride: usize = @as(usize, c.size) * elem_size;
        const dims_ptr = c.dims.items.ptr;
        const offsets = c.slot_offset.items;
        const slot_ids = c.slot_id.items;
        const norms = c.norms.items;
        const scaled_qnorm = query_norm * (1.0 + 1e-12);
        const signed = c.signed;

        var slot: usize = 0;
        while (slot < c.alive.bit_length) : (slot += 1) {
            if (!c.alive.isSet(slot)) continue;

            if (top.worst()) |worst| {
                if (scaled_qnorm * norms[slot] <= worst) continue;
            }

            const bytes = dims_ptr[@as(usize, offsets[slot])..][0..stride];
            var score: f64 = 0;
            var dim: usize = 0;
            while (dim < c.size) : (dim += 1) {
                const stored = decodeElementLE(bytes[dim * elem_size ..][0..elem_size], signed);
                score += q[dim] * @as(f64, @floatFromInt(stored));
            }

            try top.add(.{ .id = slot_ids[slot], .score = score });
        }

        return top.finish();
    }

    /// Builds a fresh IVF index and swaps it in only after every allocation
    /// and list assignment succeeds. The previous index, if any, stays usable
    /// when the build fails.
    ///
    /// `nlist` and `nprobe` are optional; defaults are sqrt(live vectors) and
    /// 8 probes respectively. Builds are synchronous and must be called under
    /// the server's exclusive lock.
    pub fn buildIvf(
        c: *Collection,
        gpa: std.mem.Allocator,
        nlist_opt: ?u32,
        nprobe_opt: ?u32,
    ) CollectionError!IvfBuild {
        const live = c.count();
        const live_u32: u32 = @intCast(@min(live, @as(usize, std.math.maxInt(u32))));

        var nlist: u32 = nlist_opt orelse blk: {
            if (live_u32 == 0) break :blk 1;
            const root = @sqrt(@as(f64, @floatFromInt(live_u32)));
            var n: u32 = @intFromFloat(@ceil(root));
            if (n == 0) n = 1;
            break :blk n;
        };
        if (nlist == 0) nlist = 1;
        if (nlist > max_ivf_nlist) nlist = max_ivf_nlist;
        if (live_u32 > 0 and nlist > live_u32) nlist = live_u32;

        const sample_count = @min(live, ivf_sample_size);
        if (sample_count > 0 and nlist > sample_count) nlist = @intCast(sample_count);
        if (nlist == 0) nlist = 1;

        var nprobe = nprobe_opt orelse @max(1, @min(nlist, 8));
        nprobe = @max(1, @min(nprobe, nlist));

        const dims: usize = c.size;
        var built = try Ivf.init(gpa, dims, nlist, nprobe);
        errdefer built.deinit(gpa);

        if (sample_count > 0) {
            const sample = try gpa.alloc(f32, sample_count * dims);
            defer gpa.free(sample);

            // Deterministic evenly spread sample over live slots.
            var stored: usize = 0;
            var seen: usize = 0;
            var slot: usize = 0;
            while (slot < c.alive.bit_length and stored < sample_count) : (slot += 1) {
                if (!c.alive.isSet(slot)) continue;
                if (seen == (stored * live) / sample_count) {
                    c.copySlotToF32(slot, sample[stored * dims ..][0..dims]);
                    stored += 1;
                }
                seen += 1;
            }
            try built.train(gpa, sample[0 .. stored * c.size], stored, ivf_train_iterations);
        }

        if (live > 0) {
            const scratch = try gpa.alloc(f32, dims);
            defer gpa.free(scratch);

            var slot: usize = 0;
            while (slot < c.alive.bit_length) : (slot += 1) {
                if (!c.alive.isSet(slot)) continue;
                c.copySlotToF32(slot, scratch);
                try built.addId(gpa, built.nearest(scratch), c.slot_id.items[slot], @intCast(slot));
            }
        }

        built.dirty = false;
        if (c.ivf_index) |*old| old.deinit(gpa);
        c.ivf_index = built;
        return .{ .nlist = nlist, .nprobe = nprobe };
    }

    pub fn ivfStatus(c: *const Collection) IvfStatus {
        if (c.ivf_index) |*idx| {
            return .{
                .state = if (idx.dirty) .dirty else .ready,
                .nlist = idx.nlist,
                .nprobe = idx.nprobe,
                .indexed = idx.indexedCount(),
            };
        }
        return .{ .state = .none };
    }

    pub fn dropIvf(c: *Collection, gpa: std.mem.Allocator) void {
        if (c.ivf_index) |*idx| idx.deinit(gpa);
        c.ivf_index = null;
    }

    /// Updates nprobe without rebuilding. Returns the effective value, or
    /// null when the collection has no index.
    pub fn setIvfNprobe(c: *Collection, nprobe: u32) ?u32 {
        if (c.ivf_index) |*idx| {
            idx.setNprobe(nprobe);
            return idx.nprobe;
        }
        return null;
    }

    /// Approximate search: IVF candidates are exact-reranked directly from
    /// the probed inverted lists (zero-copy candidate traversal, no per-vector
    /// hash lookup) through the same typed kernel dispatch as exact search.
    /// If the index is absent or dirty, this falls back to exact search.
    pub fn searchAnn(c: *const Collection, gpa: std.mem.Allocator, query: []const i256, k: u16) CollectionError![]Hit {
        if (query.len != c.size) return error.DimensionMismatch;

        if (c.ivf_index) |*idx| {
            if (idx.dirty or k == 0) return c.search(gpa, query, k);

            const query_f32 = try gpa.alloc(f32, query.len);
            defer gpa.free(query_f32);
            for (query, 0..) |elem, i| query_f32[i] = @floatFromInt(elem);

            var stack_lists: [64]u32 = undefined;
            const probe = @min(idx.nprobe, idx.nlist);
            const list_ids = if (probe <= stack_lists.len)
                stack_lists[0..idx.selectProbeLists(query_f32, &stack_lists)]
            else
                try idx.selectProbeListsAlloc(gpa, query_f32);
            defer if (probe > stack_lists.len) gpa.free(list_ids);

            return c.searchIvfLists(gpa, query, k, idx, list_ids);
        }

        return c.search(gpa, query, k);
    }

    /// Exact-scoring pass directly over the selected IVF inverted lists.
    /// Uses cached internal slots verified against `alive` and `slot_id` to
    /// skip hash-map lookups and avoid copying candidate arrays.
    fn searchIvfLists(
        c: *const Collection,
        gpa: std.mem.Allocator,
        query: []const i256,
        k: u16,
        idx: *const Ivf,
        list_ids: []const u32,
    ) CollectionError![]Hit {
        var query_norm_sq: f64 = 0;
        for (query) |elem| {
            const f: f64 = @floatFromInt(elem);
            query_norm_sq += f * f;
        }
        const query_norm = @sqrt(query_norm_sq);

        if (kernels.little_endian and (c.elem_size <= 2 or c.elem_size == 4) and c.queryFits(query)) {
            const query_bytes = try c.encodeQuery(gpa, query);
            defer gpa.free(query_bytes);

            switch (c.elem_size) {
                1 => return if (c.signed)
                    c.searchIvfListsTyped(gpa, query_bytes, query_norm, k, idx, list_ids, i32, kernels.dotI8)
                else
                    c.searchIvfListsTyped(gpa, query_bytes, query_norm, k, idx, list_ids, u32, kernels.dotU8),
                2 => return if (c.signed)
                    c.searchIvfListsTyped(gpa, query_bytes, query_norm, k, idx, list_ids, i64, kernels.dotI16)
                else
                    c.searchIvfListsTyped(gpa, query_bytes, query_norm, k, idx, list_ids, u64, kernels.dotU16),
                4 => return if (c.signed)
                    c.searchIvfListsTyped(gpa, query_bytes, query_norm, k, idx, list_ids, f64, kernels.dotI32)
                else
                    c.searchIvfListsTyped(gpa, query_bytes, query_norm, k, idx, list_ids, f64, kernels.dotU32),
                else => unreachable,
            }
        }

        return c.searchIvfListsGeneric(gpa, query, query_norm, k, idx, list_ids);
    }

    fn searchIvfListsTyped(
        c: *const Collection,
        gpa: std.mem.Allocator,
        query_bytes: []const u8,
        query_norm: f64,
        k: u16,
        idx: *const Ivf,
        list_ids: []const u32,
        comptime Acc: type,
        comptime dot: fn ([]const u8, []const u8) Acc,
    ) CollectionError![]Hit {
        const want_all = k == 0;
        const limit: usize = if (want_all) std.math.maxInt(usize) else k;
        var top = TopK.init(gpa, limit, want_all);
        errdefer top.deinit();
        if (!want_all) try top.hits.ensureTotalCapacity(gpa, limit);

        const stride: usize = @as(usize, c.size) * c.elem_size;
        const dims_ptr = c.dims.items.ptr;
        const offsets = c.slot_offset.items;
        const slot_ids = c.slot_id.items;
        const norms = c.norms.items;
        const bit_len = c.alive.bit_length;
        const scaled_qnorm = query_norm * (1.0 + 1e-12);
        const prefetch_dist: usize = 8;
        var full = false;
        var worst: f64 = -std.math.inf(f64);

        for (list_ids) |list_idx| {
            const ids = idx.lists.items[list_idx].items;
            const slots = idx.slot_lists.items[list_idx].items;
            std.debug.assert(ids.len == slots.len);

            for (ids, slots, 0..) |id, slot_u32, pos| {
                if (pos + prefetch_dist < slots.len) {
                    const pslot: usize = slots[pos + prefetch_dist];
                    if (pslot < bit_len) {
                        const pstart: usize = offsets[pslot];
                        @prefetch(dims_ptr + pstart, .{ .rw = .read, .locality = 1, .cache = .data });
                    }
                }

                const slot: usize = slot_u32;
                if (slot >= bit_len or !c.alive.isSet(slot) or slot_ids[slot] != id) continue;

                if (full and scaled_qnorm * norms[slot] <= worst) continue;

                const bytes = dims_ptr[@as(usize, offsets[slot])..][0..stride];
                const score: f64 = if (Acc == f64) dot(bytes, query_bytes) else @floatFromInt(dot(bytes, query_bytes));
                if (want_all) {
                    try top.hits.append(gpa, .{ .id = id, .score = score });
                } else if (!full) {
                    try insertHit(gpa, &top.hits, .{ .id = id, .score = score });
                    if (top.hits.items.len == limit) {
                        full = true;
                        worst = top.hits.items[limit - 1].score;
                    }
                } else if (score > worst) {
                    _ = top.hits.pop();
                    try insertHit(gpa, &top.hits, .{ .id = id, .score = score });
                    worst = top.hits.items[limit - 1].score;
                }
            }
        }

        return top.finish();
    }

    fn searchIvfListsGeneric(
        c: *const Collection,
        gpa: std.mem.Allocator,
        query: []const i256,
        query_norm: f64,
        k: u16,
        idx: *const Ivf,
        list_ids: []const u32,
    ) CollectionError![]Hit {
        const q = try gpa.alloc(f64, query.len);
        defer gpa.free(q);
        for (query, 0..) |elem, i| q[i] = @floatFromInt(elem);

        const want_all = k == 0;
        const limit: usize = if (want_all) std.math.maxInt(usize) else k;
        var top = TopK.init(gpa, limit, want_all);
        errdefer top.deinit();

        const elem_size: usize = c.elem_size;
        const stride: usize = @as(usize, c.size) * elem_size;
        const dims_ptr = c.dims.items.ptr;
        const offsets = c.slot_offset.items;
        const slot_ids = c.slot_id.items;
        const norms = c.norms.items;
        const bit_len = c.alive.bit_length;
        const scaled_qnorm = query_norm * (1.0 + 1e-12);
        const signed = c.signed;

        for (list_ids) |list_idx| {
            const ids = idx.lists.items[list_idx].items;
            const slots = idx.slot_lists.items[list_idx].items;
            std.debug.assert(ids.len == slots.len);

            for (ids, slots) |id, slot_u32| {
                const slot: usize = slot_u32;
                if (slot >= bit_len or !c.alive.isSet(slot) or slot_ids[slot] != id) continue;

                if (top.worst()) |worst| {
                    if (scaled_qnorm * norms[slot] <= worst) continue;
                }

                const bytes = dims_ptr[@as(usize, offsets[slot])..][0..stride];
                var score: f64 = 0;
                var dim: usize = 0;
                while (dim < c.size) : (dim += 1) {
                    const stored = decodeElementLE(bytes[dim * elem_size ..][0..elem_size], signed);
                    score += q[dim] * @as(f64, @floatFromInt(stored));
                }
                try top.add(.{ .id = id, .score = score });
            }
        }

        return top.finish();
    }

    fn copySlotToF32(c: *const Collection, slot: usize, out: []f32) void {
        std.debug.assert(out.len == c.size);
        const elem_size: usize = c.elem_size;
        const stride: usize = @as(usize, c.size) * elem_size;
        const bytes = c.dims.items[@as(usize, c.slot_offset.items[slot])..][0..stride];

        if (kernels.little_endian) {
            switch (c.elem_size) {
                1 => {
                    if (c.signed) {
                        for (bytes, out) |b, *dst| {
                            dst.* = @floatFromInt(@as(i8, @bitCast(b)));
                        }
                    } else {
                        for (bytes, out) |b, *dst| {
                            dst.* = @floatFromInt(b);
                        }
                    }
                    return;
                },
                2 => {
                    if (c.signed) {
                        for (out, 0..) |*dst, dim| {
                            const v = @as(*align(1) const i16, @ptrCast(bytes.ptr + dim * 2)).*;
                            dst.* = @floatFromInt(v);
                        }
                    } else {
                        for (out, 0..) |*dst, dim| {
                            const v = @as(*align(1) const u16, @ptrCast(bytes.ptr + dim * 2)).*;
                            dst.* = @floatFromInt(v);
                        }
                    }
                    return;
                },
                else => {},
            }
        }

        for (out, 0..) |*dst, dim| {
            dst.* = @floatFromInt(decodeElementLE(bytes[dim * elem_size ..][0..elem_size], c.signed));
        }
    }

    /// Post-commit index update. Failure marks the index dirty and leaves the
    /// vector committed; the caller never sees an index error.
    fn indexAddSlot(c: *Collection, gpa: std.mem.Allocator, id: u64, slot: usize) void {
        if (c.ivf_index) |*idx| {
            if (idx.dirty) return;
            const scratch = gpa.alloc(f32, @as(usize, c.size)) catch {
                idx.dirty = true;
                return;
            };
            defer gpa.free(scratch);

            c.copySlotToF32(slot, scratch);
            idx.addId(gpa, idx.nearest(scratch), id, @intCast(slot)) catch {
                idx.dirty = true;
            };
        }
    }

    fn indexRemove(c: *Collection, id: u64) void {
        if (c.ivf_index) |*idx| {
            if (idx.dirty) return;
            if (!idx.removeId(id)) idx.dirty = true;
        }
    }

    /// Whether `value` fits in this collection's declared dimension type.
    fn fits(c: *const Collection, value: i256) bool {
        if (!c.signed and value < 0) return false;
        const bits: u32 = @as(u32, c.elem_size) * 8;
        if (c.signed) {
            // 32-byte elements cover the whole i256 range, so everything fits.
            if (bits == 256) return true;
            const half: u256 = @as(u256, 1) << @as(u8, @intCast(bits - 1));
            const half_i: i256 = @bitCast(half); // positive: bits < 256
            return value >= -half_i and value < half_i;
        } else {
            const max: u256 = @as(u256, std.math.maxInt(u256)) >> @as(u8, @intCast(256 - bits));
            return value >= 0 and @as(u256, @bitCast(value)) <= max;
        }
    }
};

/// Hard upper bound on the number of collections a database can hold.
pub const max_collections: usize = 10_000;

/// Errors that can occur while initializing a database.
pub const DBCreationError = error{
    /// The allocator could not provide the memory needed to create the database.
    OutOfMemory,
};

/// Errors that can occur while creating collections or storing vectors.
pub const CollectionError = error{
    /// The allocator could not provide the memory needed.
    OutOfMemory,
    /// The database already holds the maximum number of collections.
    MaxCollectionsReached,
    /// The declared dimension width must be 1..32 bytes.
    InvalidElementType,
    /// The vector's dimension count differs from the collection's `size`.
    DimensionMismatch,
    /// An element does not fit in the collection's declared dimension type.
    ValueOutOfRange,
    /// An element does not exist in the collection.
    DoesNotExist,
};

pub const Database = struct {
    collections: std.ArrayList(Collection),

    /// Number of collection slots reserved when the database is created.
    pub const initial_collection_capacity = 10;

    /// Creates an empty database with space reserved for
    /// `initial_collection_capacity` collections.
    ///
    /// Throws `error.OutOfMemory` if the allocator cannot provide the memory
    /// for the initial capacity.
    pub fn init(gpa: std.mem.Allocator) DBCreationError!Database {
        const collections = try std.ArrayList(Collection).initCapacity(gpa, initial_collection_capacity);
        return .{ .collections = collections };
    }

    /// Releases the database's collections and all the vectors they store.
    /// Must be called with the same allocator the database was created with.
    pub fn deinit(db: *Database, gpa: std.mem.Allocator) void {
        for (db.collections.items) |*collection| {
            collection.deinit(gpa);
        }
        db.collections.deinit(gpa);
    }

    /// Appends an empty collection whose dimensions are `elem_size` bytes
    /// wide (1..32), signed or unsigned, with `size` dimensions per vector,
    /// and returns a pointer to it.
    ///
    /// Throws `error.InvalidElementType` unless `1 <= elem_size <= 32`,
    /// `error.MaxCollectionsReached` if the database is full, and
    /// `error.OutOfMemory` if the allocator cannot provide the memory needed.
    /// The returned pointer stays valid until the next collection is added
    /// (the collections list may reallocate).
    pub fn add_collection(db: *Database, gpa: std.mem.Allocator, elem_size: u8, signed: bool, size: u11) CollectionError!*Collection {
        if (elem_size == 0 or elem_size > 32) return error.InvalidElementType;
        if (db.collections.items.len == max_collections) return error.MaxCollectionsReached;

        // Fallible part first: the bitset is created *before* the slot is
        // appended, so an OOM here can never leave a counted-but-empty
        // collection in the list. If the append fails, the bitset is
        // released and nothing is appended.
        var alive = try std.DynamicBitSetUnmanaged.initEmpty(gpa, 0);
        const collection = db.collections.addOne(gpa) catch {
            alive.deinit(gpa);
            return error.OutOfMemory;
        };
        collection.* = .{
            .elem_size = elem_size,
            .signed = signed,
            .size = size,
            .dims = .empty,
            .texts = .empty,
            .norms = .empty,
            .slot_offset = .empty,
            .slot_id = .empty,
            .vector_to_slot = .empty,
            .free_list = .empty,
            .alive = alive,
        };
        return collection;
    }
};

const testing = std.testing;

test "init reserves the initial collection capacity" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), db.collections.items.len);
    try testing.expectEqual(@as(usize, Database.initial_collection_capacity), db.collections.capacity);
}

test "init throws error.OutOfMemory if memory is not available" {
    var buffer: [16]u8 = undefined; // not enough room for the initial capacity
    var fba = std.heap.FixedBufferAllocator.init(&buffer);
    try testing.expectError(error.OutOfMemory, Database.init(fba.allocator()));
}

test "collections store and retrieve flat vectors" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    // u8 dimensions: 1 byte each, unsigned.
    const c = try db.add_collection(testing.allocator, 1, false, 4);
    _ = try c.add_vector(testing.allocator, &.{ 1, 2, 3, 4 });
    _ = try c.add_vector(testing.allocator, &.{ 5, 6, 7, 8 });

    try testing.expectEqual(@as(usize, 2), c.count());
    try testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, c.vector_bytes(0).?);
    try testing.expectEqual(@as(i256, 5), c.get(1, 0).?);
    try testing.expectEqual(@as(i256, 8), c.get(1, 3).?);
    try testing.expectEqual(@as(?i256, null), c.get(2, 0));
}

test "signed and wide dimensions round-trip through i256" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    // i24 dimensions: 3 bytes each, signed (neither aligned nor power of two).
    const c24 = try db.add_collection(testing.allocator, 3, true, 2);
    _ = try c24.add_vector(testing.allocator, &.{ -1, 8_388_607 });
    try testing.expectEqual(@as(i256, -1), c24.get(0, 0).?);
    try testing.expectEqual(@as(i256, 8_388_607), c24.get(0, 1).?);

    // i256 dimensions: 32 bytes each, signed, at the extremes.
    const c256 = try db.add_collection(testing.allocator, 32, true, 2);
    _ = try c256.add_vector(testing.allocator, &.{ std.math.minInt(i256), std.math.maxInt(i256) });
    try testing.expectEqual(std.math.minInt(i256), c256.get(0, 0).?);
    try testing.expectEqual(std.math.maxInt(i256), c256.get(0, 1).?);
}

test "out-of-range elements are rejected and nothing is stored" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const u8c = try db.add_collection(testing.allocator, 1, false, 1);
    try testing.expectError(error.ValueOutOfRange, u8c.add_vector(testing.allocator, &.{256}));
    try testing.expectError(error.ValueOutOfRange, u8c.add_vector(testing.allocator, &.{-1}));
    try testing.expectEqual(@as(usize, 0), u8c.count());

    const i8c = try db.add_collection(testing.allocator, 1, true, 1);
    try testing.expectError(error.ValueOutOfRange, i8c.add_vector(testing.allocator, &.{128}));
    try testing.expectEqual(@as(usize, 0), i8c.count());
}

test "push_vector rejects a dimension mismatch" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, false, 4);
    try testing.expectError(error.DimensionMismatch, c.add_vector(testing.allocator, &.{1}));
}

test "recycled slot reuses its byte span; ids stay monotonic" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, false, 2);
    const id0 = try c.add_vector(testing.allocator, &.{ 1, 2 });
    const id1 = try c.add_vector(testing.allocator, &.{ 3, 4 });
    const id2 = try c.add_vector(testing.allocator, &.{ 5, 6 });

    // Ids are assigned monotonically, starting at 0.
    try testing.expectEqual(@as(u64, 0), id0);
    try testing.expectEqual(@as(u64, 1), id1);
    try testing.expectEqual(@as(u64, 2), id2);

    // Delete the middle vector via the real API: its slot is tombstoned and
    // queued for reuse.
    const mid = for (c.slot_id.items, 0..) |sid, s| {
        if (sid == id1) break s;
    } else unreachable;
    try testing.expectEqual(id1, try c.delete_vector(testing.allocator, id1));
    const dims_len_before = c.dims.items.len;

    try testing.expectEqual(@as(usize, 2), c.count()); // dead slot not counted
    try testing.expectEqual(@as(?[]u8, null), c.vector_bytes(mid));
    try testing.expectError(error.DoesNotExist, c.delete_vector(testing.allocator, id1));

    const id3 = try c.add_vector(testing.allocator, &.{ 7, 8 });
    const mid2 = for (c.slot_id.items, 0..) |sid, s| {
        if (sid == id3) break s;
    } else unreachable;

    // Ids never reused: the recycled push gets a fresh id.
    try testing.expectEqual(@as(u64, 3), id3);
    try testing.expectEqual(@as(usize, 3), c.count());

    // The recycle did not grow the flat buffer, and the new vector landed
    // in the middle slot's old byte span.
    try testing.expectEqual(dims_len_before, c.dims.items.len);
    try testing.expectEqual(mid, mid2);
    try testing.expectEqualSlices(u8, &.{ 7, 8 }, c.vector_bytes(mid).?);
    try testing.expectEqual(@as(i256, 7), c.get(mid, 0).?);
    try testing.expectEqual(@as(i256, 8), c.get(mid, 1).?);

    // Neighbors untouched by the recycle.
    try testing.expectEqualSlices(u8, &.{ 1, 2 }, c.vector_bytes(0).?);
    try testing.expectEqualSlices(u8, &.{ 5, 6 }, c.vector_bytes(2).?);
    try testing.expectEqual(@as(i256, 1), c.get(0, 0).?);
    try testing.expectEqual(@as(i256, 5), c.get(2, 0).?);
}

test "delete throws error.DoesNotExist if vector does not exist" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 3, true, 2);

    try testing.expectError(error.DoesNotExist, c.delete_vector(testing.allocator, 1));

    const id0 = try c.add_vector(testing.allocator, &.{ 1, 2 });

    try testing.expectEqual(id0, try c.delete_vector(testing.allocator, id0));
    try testing.expectError(error.DoesNotExist, c.delete_vector(testing.allocator, id0));
}

test "text payloads round-trip, replace, and are freed on delete" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, false, 2);
    const id0 = try c.add_vector(testing.allocator, &.{ 1, 2 });
    const id1 = try c.add_vector(testing.allocator, &.{ 3, 4 });

    // No payload until one is set; payloads are per vector.
    try testing.expectEqual(@as(?[]const u8, null), c.get_text(id0));
    try c.set_text(testing.allocator, id0, "hello");
    try testing.expectEqualStrings("hello", c.get_text(id0).?);
    try testing.expectEqual(@as(?[]const u8, null), c.get_text(id1));

    // Replacing frees the old buffer (leak-checked by testing.allocator).
    try c.set_text(testing.allocator, id0, "hello, world");
    try testing.expectEqualStrings("hello, world", c.get_text(id0).?);

    // Empty text clears the payload.
    try c.set_text(testing.allocator, id0, "");
    try testing.expectEqual(@as(?[]const u8, null), c.get_text(id0));

    // Unknown ids are rejected.
    try testing.expectError(error.DoesNotExist, c.set_text(testing.allocator, 99, "x"));

    // Delete frees the payload; the dead id resolves to nothing.
    try c.set_text(testing.allocator, id0, "bye");
    _ = try c.delete_vector(testing.allocator, id0);
    try testing.expectEqual(@as(?[]const u8, null), c.get_text(id0));
    try testing.expectError(error.DoesNotExist, c.set_text(testing.allocator, id0, "late"));
}

test "recycled slots do not inherit the previous tenant's text" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, false, 2);
    const first = try c.add_vector(testing.allocator, &.{ 1, 2 });
    try c.set_text(testing.allocator, first, "old payload");
    _ = try c.delete_vector(testing.allocator, first);

    const second = try c.add_vector(testing.allocator, &.{ 3, 4 });
    try testing.expectEqual(@as(?[]const u8, null), c.get_text(second));
    try testing.expectEqual(@as(?[]const u8, null), c.get_text(first));

    // The fresh tenant can set its own payload.
    try c.set_text(testing.allocator, second, "new payload");
    try testing.expectEqualStrings("new payload", c.get_text(second).?);
}

test "search ranks live vectors by dot product, best first" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, false, 2);
    _ = try c.add_vector(testing.allocator, &.{ 1, 2 }); // id0: dot(q) = 17
    _ = try c.add_vector(testing.allocator, &.{ 5, 6 }); // id1: dot(q) = 61
    _ = try c.add_vector(testing.allocator, &.{ 10, 20 }); // id2: dot(q) = 170

    // k = 0: every live vector, best first (dot with query (5, 6)).
    const all = try c.search(testing.allocator, &.{ 5, 6 }, 0);
    defer testing.allocator.free(all);
    try testing.expectEqual(@as(usize, 3), all.len);
    try testing.expectEqual(@as(u64, 2), all[0].id);
    try testing.expectEqual(@as(u64, 1), all[1].id);
    try testing.expectEqual(@as(u64, 0), all[2].id);
    try testing.expectApproxEqAbs(@as(f64, 170), all[0].score, 0.001);
    try testing.expectApproxEqAbs(@as(f64, 61), all[1].score, 0.001);
    try testing.expectApproxEqAbs(@as(f64, 17), all[2].score, 0.001);

    // k = 1: only the best hit.
    const top = try c.search(testing.allocator, &.{ 5, 6 }, 1);
    defer testing.allocator.free(top);
    try testing.expectEqual(@as(usize, 1), top.len);
    try testing.expectEqual(@as(u64, 2), top[0].id);

    // Dimension mismatch rejected.
    try testing.expectError(error.DimensionMismatch, c.search(testing.allocator, &.{ 5, 6, 7 }, 0));

    // Tombstoned vectors produce no hits.
    try testing.expectEqual(@as(u64, 2), try c.delete_vector(testing.allocator, 2));
    const after = try c.search(testing.allocator, &.{ 5, 6 }, 0);
    defer testing.allocator.free(after);
    try testing.expectEqual(@as(usize, 2), after.len);
    try testing.expectEqual(@as(u64, 1), after[0].id);
}

test "pruned top-k matches the full scan" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 2, true, 3);
    _ = try c.add_vector(testing.allocator, &.{ 3, 4, 0 });
    _ = try c.add_vector(testing.allocator, &.{ 0, 10, 0 });
    _ = try c.add_vector(testing.allocator, &.{ -5, -5, 0 });
    _ = try c.add_vector(testing.allocator, &.{ 100, -100, 1 });
    _ = try c.add_vector(testing.allocator, &.{ -7, 2, 1 });

    // Distinct dots per query so ordering is unambiguous.
    const queries = [_][]const i256{
        &.{ 1, 1, 1 },
        &.{ 3, 4, 0 },
        &.{ -7, 2, 1 },
        &.{ 0, 1, 5 },
    };

    for (queries) |query| {
        const all = try c.search(testing.allocator, query, 0);
        defer testing.allocator.free(all);
        try testing.expectEqual(@as(usize, 5), all.len);

        for ([_]u16{ 1, 2, 3, 5 }) |k| {
            const top = try c.search(testing.allocator, query, k);
            defer testing.allocator.free(top);
            try testing.expectEqual(@as(usize, k), top.len);
            for (top, 0..) |hit, i| {
                try testing.expectEqual(all[i].id, hit.id);
                try testing.expectEqual(all[i].score, hit.score);
            }
        }
    }
}

test "typed fast path matches the generic scan" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const signed_vectors = [_][]const i256{
        &.{ -128, 127, 0, 1, -1, 64, -64, 32 },
        &.{ 5, -5, 10, -10, 15, -15, 20, -20 },
        &.{ 0, 0, 0, 0, 0, 0, 0, 1 },
        &.{ 100, -100, 50, -50, 25, -25, 12, -12 },
    };
    const unsigned_vectors = [_][]const i256{
        &.{ 255, 128, 0, 1, 2, 64, 32, 16 },
        &.{ 5, 250, 10, 240, 15, 225, 20, 200 },
        &.{ 0, 0, 0, 0, 0, 0, 0, 65535 },
        &.{ 100, 200, 50, 500, 25, 1000, 12, 2000 },
    };
    const queries = [_][]const i256{
        &.{ 1, 2, 3, 4, 5, 6, 7, 8 },
        &.{ 127, 100, 0, 1, 2, 64, 32, 16 },
        &.{ 127, 0, 0, 1, 2, 64, 32, 16 },
    };

    // 8-bit signed and 16-bit unsigned cover both lane widths and both
    // signedness dispatches, so both searches take the typed path.
    const i8c = try db.add_collection(testing.allocator, 1, true, 8);
    const u16c = try db.add_collection(testing.allocator, 2, false, 8);
    for (signed_vectors) |v| _ = try i8c.add_vector(testing.allocator, v);
    for (unsigned_vectors) |v| _ = try u16c.add_vector(testing.allocator, v);

    for (queries) |query| {
        var query_norm_sq: f64 = 0;
        for (query) |elem| {
            const f: f64 = @floatFromInt(elem);
            query_norm_sq += f * f;
        }
        const query_norm = @sqrt(query_norm_sq);

        for ([_]u16{ 0, 1, 3 }) |k| {
            const typed_i8 = try i8c.search(testing.allocator, query, k);
            defer testing.allocator.free(typed_i8);
            const generic_i8 = try i8c.searchGeneric(testing.allocator, query, query_norm, k);
            defer testing.allocator.free(generic_i8);

            try testing.expectEqual(generic_i8.len, typed_i8.len);
            for (typed_i8, generic_i8) |t, g| {
                try testing.expectEqual(g.id, t.id);
                try testing.expectEqual(g.score, t.score);
            }

            const typed_u16 = try u16c.search(testing.allocator, query, k);
            defer testing.allocator.free(typed_u16);
            const generic_u16 = try u16c.searchGeneric(testing.allocator, query, query_norm, k);
            defer testing.allocator.free(generic_u16);

            try testing.expectEqual(generic_u16.len, typed_u16.len);
            for (typed_u16, generic_u16) |t, g| {
                try testing.expectEqual(g.id, t.id);
                try testing.expectEqual(g.score, t.score);
            }
        }
    }

    // 32-bit signed and unsigned take the SIMD f64 fast path.
    const i32c = try db.add_collection(testing.allocator, 4, true, 9);
    const u32c = try db.add_collection(testing.allocator, 4, false, 9);
    const i32_vecs = [_][]const i256{
        &.{ -100000, 200000, 0, 1, -1, 42, -42, 123456, 7 },
        &.{ 50000, -50000, 10, -10, 15, -15, 20, -20, -3 },
        &.{ 0, 0, 0, 0, 0, 0, 0, 0, 999999 },
    };
    const u32_vecs = [_][]const i256{
        &.{ 100000, 200000, 0, 1, 2, 42, 84, 123456, 7 },
        &.{ 50000, 60000, 10, 20, 15, 25, 30, 40, 3 },
        &.{ 0, 0, 0, 0, 0, 0, 0, 0, 1000000 },
    };
    for (i32_vecs) |v| _ = try i32c.add_vector(testing.allocator, v);
    for (u32_vecs) |v| _ = try u32c.add_vector(testing.allocator, v);

    const q32 = [_]i256{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var q32_norm_sq: f64 = 0;
    for (q32) |elem| {
        const f: f64 = @floatFromInt(elem);
        q32_norm_sq += f * f;
    }
    const q32_norm = @sqrt(q32_norm_sq);

    for ([_]u16{ 0, 1, 2 }) |k| {
        const typed_i32 = try i32c.search(testing.allocator, &q32, k);
        defer testing.allocator.free(typed_i32);
        const generic_i32 = try i32c.searchGeneric(testing.allocator, &q32, q32_norm, k);
        defer testing.allocator.free(generic_i32);
        try testing.expectEqual(generic_i32.len, typed_i32.len);
        for (typed_i32, generic_i32) |t, g| {
            try testing.expectEqual(g.id, t.id);
            try testing.expectApproxEqRel(g.score, t.score, 1e-12);
        }

        const typed_u32 = try u32c.search(testing.allocator, &q32, k);
        defer testing.allocator.free(typed_u32);
        const generic_u32 = try u32c.searchGeneric(testing.allocator, &q32, q32_norm, k);
        defer testing.allocator.free(generic_u32);
        try testing.expectEqual(generic_u32.len, typed_u32.len);
        for (typed_u32, generic_u32) |t, g| {
            try testing.expectEqual(g.id, t.id);
            try testing.expectApproxEqRel(g.score, t.score, 1e-12);
        }
    }
}

test "out-of-range query components use the generic path" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    // One-byte signed storage, but the query contains values that do not fit
    // i8. Search must still work and produce the mathematically correct dot.
    const c = try db.add_collection(testing.allocator, 1, true, 2);
    _ = try c.add_vector(testing.allocator, &.{ 1, 2 });

    const hits = try c.search(testing.allocator, &.{ 300, 5 }, 1);
    defer testing.allocator.free(hits);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectEqual(@as(u64, 0), hits[0].id);
    try testing.expectEqual(@as(f64, 310), hits[0].score);
}

test "recycled slot refreshes its cached norm" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, false, 2);
    _ = try c.add_vector(testing.allocator, &.{ 1, 1 }); // slot 0: dot 200
    const small = try c.add_vector(testing.allocator, &.{ 0, 1 }); // slot 1: norm 1

    // Top-1 is the (1, 1) vector; slot 1 is pruned by its norm.
    const first = try c.search(testing.allocator, &.{ 100, 100 }, 1);
    defer testing.allocator.free(first);
    try testing.expectEqual(@as(u64, 0), first[0].id);

    // Recycle slot 1 with a much longer vector that beats the incumbent.
    // Its stale norm (1) would prune it: bound = 141, below the worst (200).
    _ = try c.delete_vector(testing.allocator, small);
    const big = try c.add_vector(testing.allocator, &.{ 100, 100 });
    try testing.expectEqual(@as(u64, 2), big);

    const top = try c.search(testing.allocator, &.{ 100, 100 }, 1);
    defer testing.allocator.free(top);
    try testing.expectEqual(@as(usize, 1), top.len);
    try testing.expectEqual(big, top[0].id);
    try testing.expectEqual(@as(f64, 20000), top[0].score);
}

test "IVF index reranks candidates exactly and tracks live updates" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, false, 2);
    _ = try c.add_vector(testing.allocator, &.{ 1, 2 });
    _ = try c.add_vector(testing.allocator, &.{ 2, 1 });
    _ = try c.add_vector(testing.allocator, &.{ 9, 9 });
    _ = try c.add_vector(testing.allocator, &.{ 10, 10 });

    const query = [_]i256{ 5, 5 };
    const exact_before = try c.search(testing.allocator, &query, 2);
    defer testing.allocator.free(exact_before);

    const built = try c.buildIvf(testing.allocator, 2, 2);
    try testing.expectEqual(@as(u32, 2), built.nlist);
    try testing.expectEqual(@as(u32, 2), built.nprobe);

    // With every list probed, ANN candidates are all live ids, so reranking
    // must reproduce exact search exactly.
    const exact_after = try c.search(testing.allocator, &query, 2);
    defer testing.allocator.free(exact_after);
    const ann = try c.searchAnn(testing.allocator, &query, 2);
    defer testing.allocator.free(ann);
    try testing.expectEqual(exact_before.len, ann.len);
    for (exact_before, ann) |e, a| {
        try testing.expectEqual(e.id, a.id);
        try testing.expectEqual(e.score, a.score);
    }

    // A query that does not fit the stored element type takes the generic
    // reranking path, which must still exact-score the candidate ids.
    const wide_query = [_]i256{ 1000, 1000 };
    const exact_wide = try c.search(testing.allocator, &wide_query, 2);
    defer testing.allocator.free(exact_wide);
    const ann_wide = try c.searchAnn(testing.allocator, &wide_query, 2);
    defer testing.allocator.free(ann_wide);
    try testing.expectEqual(exact_wide.len, ann_wide.len);
    for (exact_wide, ann_wide) |e, a| {
        try testing.expectEqual(e.id, a.id);
        try testing.expectEqual(e.score, a.score);
    }

    var status = c.ivfStatus();
    try testing.expectEqual(IvfState.ready, status.state);
    try testing.expectEqual(@as(usize, 4), status.indexed);

    // Incremental add and delete must keep the id lists live without changing
    // the exact SEARCH path.
    const new_id = try c.add_vector(testing.allocator, &.{ 7, 7 });
    status = c.ivfStatus();
    try testing.expectEqual(@as(usize, 5), status.indexed);
    const one = try c.search(testing.allocator, &query, 1);
    defer testing.allocator.free(one);
    try testing.expectEqual(@as(u64, 3), one[0].id);
    try testing.expect(c.has_vector(new_id));

    _ = try c.delete_vector(testing.allocator, new_id);
    status = c.ivfStatus();
    try testing.expectEqual(@as(usize, 4), status.indexed);
    const ann_after_delete = try c.searchAnn(testing.allocator, &query, 4);
    defer testing.allocator.free(ann_after_delete);
    for (ann_after_delete) |hit| try testing.expect(hit.id != new_id);

    // A dirty index falls back to exact search rather than serving stale data.
    c.ivf_index.?.dirty = true;
    const fallback = try c.searchAnn(testing.allocator, &query, 2);
    defer testing.allocator.free(fallback);
    try testing.expectEqual(exact_before.len, fallback.len);
    for (exact_before, fallback) |e, a| {
        try testing.expectEqual(e.id, a.id);
        try testing.expectEqual(e.score, a.score);
    }
}

test "IVF build on an empty collection is searchable and status is coherent" {
    var db = try Database.init(testing.allocator);
    defer db.deinit(testing.allocator);

    const c = try db.add_collection(testing.allocator, 1, true, 3);
    try testing.expectEqual(IvfState.none, c.ivfStatus().state);
    try testing.expect(c.setIvfNprobe(4) == null);

    const built = try c.buildIvf(testing.allocator, null, null);
    try testing.expectEqual(@as(u32, 1), built.nlist);
    try testing.expectEqual(@as(u32, 1), built.nprobe);
    const status = c.ivfStatus();
    try testing.expectEqual(IvfState.ready, status.state);
    try testing.expectEqual(@as(usize, 0), status.indexed);

    const hits = try c.searchAnn(testing.allocator, &.{ 1, 2, 3 }, 5);
    defer testing.allocator.free(hits);
    try testing.expectEqual(@as(usize, 0), hits.len);

    c.dropIvf(testing.allocator);
    try testing.expectEqual(IvfState.none, c.ivfStatus().state);
}
