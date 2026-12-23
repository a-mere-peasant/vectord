//! Inverted-file (IVF) index for the flat vector buffer.
//!
//! The index is deliberately data-type agnostic: it stores only centroids and
//! inverted lists of public vector ids. The collection owns the actual vectors
//! and performs exact reranking, so index candidates are always verified
//! against live ids before they can appear in a result.
//!
//! The coarse partition uses L2 k-means. That is a good fit for vectors whose
//! norms are similar; callers with very different norms should measure recall
//! and may later use a metric-aware partition. The index never decides a final
//! score: the collection exact-scores every candidate.

const std = @import("std");
const kernels = @import("kernels.zig");

/// Where an id currently lives in the inverted lists. Used for O(1) deletion.
const Location = struct {
    list: u32,
    pos: u32,
};

pub const ScoredList = struct {
    score: f32,
    list: u32,
};

fn scoreAsc(_: void, a: ScoredList, b: ScoredList) bool {
    return a.score < b.score;
}

/// One IVF index over a fixed dimensionality.
pub const Ivf = struct {
    dims: usize,
    nlist: u32,
    nprobe: u32,

    /// `nlist * dims` f32 values, row-major by list. Using f32 halves centroid
    /// memory footprint and doubles SIMD width for coarse search while keeping
    /// exact reranking in the collection untouched.
    centroids: std.ArrayList(f32) = .empty,

    /// One id list per centroid.
    lists: std.ArrayList(std.ArrayList(u64)) = .empty,

    /// Parallel to `lists`: cached internal collection slot for each id so
    /// candidate reranking avoids a hash-map lookup per candidate. Stale
    /// slots are still verified against `alive` and `slot_id`.
    slot_lists: std.ArrayList(std.ArrayList(u32)) = .empty,

    /// id -> list position, kept in sync with `lists` for eager deletes.
    locations: std.AutoHashMapUnmanaged(u64, Location) = .empty,

    /// Set when an incremental update fails; callers fall back to exact search
    /// until a successful rebuild clears it.
    dirty: bool = false,

    pub fn init(gpa: std.mem.Allocator, dims: usize, nlist: u32, nprobe: u32) !Ivf {
        std.debug.assert(dims > 0);
        std.debug.assert(nlist > 0);

        const centroids = try gpa.alloc(f32, @as(usize, nlist) * dims);
        errdefer gpa.free(centroids);
        @memset(centroids, 0);

        var lists = try std.ArrayList(std.ArrayList(u64)).initCapacity(gpa, nlist);
        errdefer lists.deinit(gpa);
        for (0..nlist) |_| lists.appendAssumeCapacity(.empty);

        var slot_lists = try std.ArrayList(std.ArrayList(u32)).initCapacity(gpa, nlist);
        errdefer slot_lists.deinit(gpa);
        for (0..nlist) |_| slot_lists.appendAssumeCapacity(.empty);

        return .{
            .dims = dims,
            .nlist = nlist,
            .nprobe = @max(1, @min(nprobe, nlist)),
            .centroids = .fromOwnedSlice(centroids),
            .lists = lists,
            .slot_lists = slot_lists,
        };
    }

    pub fn deinit(self: *Ivf, gpa: std.mem.Allocator) void {
        for (self.lists.items) |*list| list.deinit(gpa);
        self.lists.deinit(gpa);
        for (self.slot_lists.items) |*slist| slist.deinit(gpa);
        self.slot_lists.deinit(gpa);
        self.centroids.deinit(gpa);
        self.locations.deinit(gpa);
        self.* = .{
            .dims = self.dims,
            .nlist = self.nlist,
            .nprobe = self.nprobe,
        };
    }

    pub fn setNprobe(self: *Ivf, nprobe: u32) void {
        self.nprobe = @max(1, @min(nprobe, self.nlist));
    }

    pub fn indexedCount(self: *const Ivf) usize {
        return self.locations.count();
    }

    pub fn train(
        self: *Ivf,
        gpa: std.mem.Allocator,
        sample: []const f32,
        count: usize,
        iterations: usize,
    ) !void {
        std.debug.assert(sample.len == count * self.dims);
        if (count == 0) {
            @memset(self.centroids.items, 0);
            return;
        }

        // Deterministic spaced-out initialization. This is cheap and gives
        // Lloyd iterations a reasonable starting spread without an RNG.
        for (0..self.nlist) |i| {
            const src_idx = (i * count) / self.nlist;
            const src = sample[src_idx * self.dims ..][0..self.dims];
            @memcpy(self.centroids.items[i * self.dims ..][0..self.dims], src);
        }

        // Accumulate means in f64 to avoid precision loss on large integers.
        const sums = try gpa.alloc(f64, @as(usize, self.nlist) * self.dims);
        defer gpa.free(sums);
        const counts = try gpa.alloc(usize, self.nlist);
        defer gpa.free(counts);

        var iter: usize = 0;
        while (iter < iterations) : (iter += 1) {
            @memset(sums, 0);
            @memset(counts, 0);

            for (0..count) |p| {
                const point = sample[p * self.dims ..][0..self.dims];
                const list = self.nearest(point);
                const base = @as(usize, list) * self.dims;
                for (point, 0..) |v, d| sums[base + d] += v;
                counts[list] += 1;
            }

            for (0..self.nlist) |i| {
                if (counts[i] == 0) continue;
                const inv = 1.0 / @as(f64, @floatFromInt(counts[i]));
                const base = i * self.dims;
                for (0..self.dims) |d| {
                    self.centroids.items[base + d] = @floatCast(sums[base + d] * inv);
                }
            }
        }
    }

    /// Returns the centroid index closest to `point` under squared L2.
    pub fn nearest(self: *const Ivf, point: []const f32) u32 {
        std.debug.assert(point.len == self.dims);

        var best: u32 = 0;
        var best_dist: f32 = std.math.inf(f32);
        const dims = self.dims;
        for (0..self.nlist) |i| {
            const centroid = self.centroids.items[i * dims ..][0..dims];
            const dist = kernels.sqDistF32(point, centroid);
            if (dist < best_dist) {
                best_dist = dist;
                best = @intCast(i);
            }
        }
        return best;
    }

    /// Appends `id` (and its cached collection `slot`) to the selected list
    /// and records its location.
    pub fn addId(self: *Ivf, gpa: std.mem.Allocator, list_idx: u32, id: u64, slot: u32) !void {
        std.debug.assert(list_idx < self.nlist);
        const list = &self.lists.items[list_idx];
        const slist = &self.slot_lists.items[list_idx];
        const pos: u32 = @intCast(list.items.len);

        try list.append(gpa, id);
        errdefer _ = list.pop();
        try slist.append(gpa, slot);
        errdefer _ = slist.pop();
        try self.locations.put(gpa, id, .{ .list = list_idx, .pos = pos });
    }

    /// Removes `id` from its list. Returns false if it was not indexed.
    pub fn removeId(self: *Ivf, id: u64) bool {
        const loc = self.locations.get(id) orelse return false;
        const list = &self.lists.items[loc.list];
        const slist = &self.slot_lists.items[loc.list];
        _ = list.swapRemove(@intCast(loc.pos));
        _ = slist.swapRemove(@intCast(loc.pos));

        if (loc.pos < list.items.len) {
            const moved = list.items[loc.pos];
            if (self.locations.getPtr(moved)) |entry| {
                entry.* = .{ .list = loc.list, .pos = loc.pos };
            }
        }
        _ = self.locations.remove(id);
        return true;
    }

    /// Writes the `probe` nearest centroid indices into `out` (up to `nprobe`).
    /// Uses a bounded insertion scan when `probe` is much smaller than `nlist`
    /// to avoid sorting all centroids on every query.
    pub fn selectProbeLists(self: *const Ivf, query: []const f32, out: []u32) usize {
        std.debug.assert(query.len == self.dims);
        const probe = @min(@min(self.nprobe, self.nlist), @as(u32, @intCast(out.len)));
        if (probe == 0) return 0;

        const dims = self.dims;
        var scores: [64]f32 = undefined;
        if (probe <= scores.len) {
            var len: usize = 0;
            for (0..self.nlist) |i| {
                const dist = kernels.sqDistF32(query, self.centroids.items[i * dims ..][0..dims]);
                if (len < probe) {
                    var pos = len;
                    while (pos > 0 and scores[pos - 1] > dist) : (pos -= 1) {
                        scores[pos] = scores[pos - 1];
                        out[pos] = out[pos - 1];
                    }
                    scores[pos] = dist;
                    out[pos] = @intCast(i);
                    len += 1;
                } else if (dist < scores[len - 1]) {
                    var pos = len - 1;
                    while (pos > 0 and scores[pos - 1] > dist) : (pos -= 1) {
                        scores[pos] = scores[pos - 1];
                        out[pos] = out[pos - 1];
                    }
                    scores[pos] = dist;
                    out[pos] = @intCast(i);
                }
            }
            return len;
        }

        // Larger nprobe: caller should use `selectProbeListsAlloc`.
        unreachable;
    }

    /// Allocates and returns the `nprobe` nearest list indices. Used only when
    /// `nprobe > 64` (small probes use the zero-alloc `selectProbeLists`).
    pub fn selectProbeListsAlloc(self: *const Ivf, gpa: std.mem.Allocator, query: []const f32) ![]u32 {
        std.debug.assert(query.len == self.dims);
        const scored = try gpa.alloc(ScoredList, self.nlist);
        defer gpa.free(scored);

        const dims = self.dims;
        for (0..self.nlist) |i| {
            scored[i] = .{
                .score = kernels.sqDistF32(query, self.centroids.items[i * dims ..][0..dims]),
                .list = @intCast(i),
            };
        }
        std.mem.sort(ScoredList, scored, {}, scoreAsc);

        const probe = @min(self.nprobe, self.nlist);
        const out = try gpa.alloc(u32, probe);
        for (0..probe) |i| out[i] = scored[i].list;
        return out;
    }

    /// Appends the ids from the `nprobe` nearest lists. The caller exact-scores
    /// and filters these candidates, so stale/dead ids are harmless here.
    pub fn gatherCandidates(
        self: *const Ivf,
        gpa: std.mem.Allocator,
        query: []const f32,
        out: *std.ArrayList(u64),
    ) !void {
        var stack_lists: [64]u32 = undefined;
        const probe = @min(self.nprobe, self.nlist);
        const list_ids = if (probe <= stack_lists.len)
            stack_lists[0..self.selectProbeLists(query, &stack_lists)]
        else
            try self.selectProbeListsAlloc(gpa, query);
        defer if (probe > stack_lists.len) gpa.free(list_ids);

        for (list_ids) |list_idx| {
            try out.appendSlice(gpa, self.lists.items[list_idx].items);
        }
    }
};

const testing = std.testing;

test "IVF trains, assigns, probes, and removes ids" {
    const dims = 2;
    const points = [_]f32{
        0,  0,
        0,  1,
        1,  0,
        10, 10,
        10, 11,
        11, 10,
    };
    const count = points.len / dims;

    var index = try Ivf.init(testing.allocator, dims, 2, 1);
    defer index.deinit(testing.allocator);
    try index.train(testing.allocator, &points, count, 8);

    const near_zero = [_]f32{ 0.2, 0.2 };
    const near_ten = [_]f32{ 10.2, 10.2 };
    const zero_list = index.nearest(&near_zero);
    const ten_list = index.nearest(&near_ten);
    try testing.expect(zero_list != ten_list);

    for (0..count) |i| {
        try index.addId(testing.allocator, index.nearest(points[i * dims ..][0..dims]), i, @intCast(i));
    }

    var candidates: std.ArrayList(u64) = .empty;
    defer candidates.deinit(testing.allocator);

    try index.gatherCandidates(testing.allocator, &near_zero, &candidates);
    try testing.expect(candidates.items.len > 0);
    for (candidates.items) |id| try testing.expect(id < 3);

    candidates.clearRetainingCapacity();
    index.setNprobe(2);
    try index.gatherCandidates(testing.allocator, &near_ten, &candidates);
    try testing.expectEqual(@as(usize, count), candidates.items.len);

    try testing.expect(index.removeId(0));
    try testing.expect(!index.removeId(0));
    candidates.clearRetainingCapacity();
    try index.gatherCandidates(testing.allocator, &near_zero, &candidates);
    for (candidates.items) |id| try testing.expect(id != 0);
    try testing.expectEqual(@as(usize, count - 1), index.indexedCount());
}
