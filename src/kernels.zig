//! Typed dot-product kernels for the flat little-endian vector buffer.
//!
//! The storage format packs each dimension into `elem_size` little-endian
//! bytes. On little-endian hosts those bytes can be loaded directly as vectors
//! of the declared element type; the kernels here do that for the common
//! 1- and 2-byte widths (exact integer accumulation) and 4- and 8-byte widths
//! (conversion to `f64`, accumulated with SIMD FMA to match the generic path).
//! Other widths use the generic path in `db.zig`.
//!
//! All kernels take matching byte slices whose lengths are a multiple of the
//! element width. They are only used when the host is little-endian and each
//! query value fits the collection's declared type.

const std = @import("std");
const builtin = @import("builtin");

/// Whether the direct byte loads match the storage byte order.
pub const little_endian = builtin.cpu.arch.endian() == .little;

inline fn loadVector(comptime V: type, ptr: [*]const u8) V {
    // Slot offsets and the query buffer are not guaranteed to be aligned.
    return @as(*align(1) const V, @ptrCast(ptr)).*;
}

inline fn loadElement(comptime T: type, ptr: [*]const u8) T {
    return @as(*align(1) const T, @ptrCast(ptr)).*;
}

inline fn loadF32Vector(comptime V: type, ptr: [*]const f32) V {
    return @as(*align(1) const V, @ptrCast(ptr)).*;
}

const has_avx2 = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// Pairwise dot product of two 16-element `i16` vectors into an 8-element
/// `i32` vector. Uses `vpmaddwd` directly on AVX2 (100% exact for all i8/u8
/// inputs since `a0*b0 + a1*b1` fits in `i32` without saturation).
inline fn pairwiseDotI16ToI32(av: @Vector(16, i16), bv: @Vector(16, i16)) @Vector(8, i32) {
    if (comptime has_avx2) {
        return asm ("vpmaddwd %[b], %[a], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [a] "x" (av),
              [b] "x" (bv),
        );
    }
    const V8i32 = @Vector(8, i32);
    const even_mask = [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 };
    const odd_mask = [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 };
    const ae: V8i32 = @intCast(@shuffle(i16, av, undefined, even_mask));
    const be: V8i32 = @intCast(@shuffle(i16, bv, undefined, even_mask));
    const ao: V8i32 = @intCast(@shuffle(i16, av, undefined, odd_mask));
    const bo: V8i32 = @intCast(@shuffle(i16, bv, undefined, odd_mask));
    return ae * be + ao * bo;
}

/// Squared L2 distance between two matching `f32` slices using SIMD FMA.
/// Uses 8-lane vectors (matching AVX2 `vfmadd231ps` width) with four
/// independent accumulators; returns `f32` for the advisory IVF coarse
/// partition.
pub fn sqDistF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);

    const lanes = 8;
    const V = @Vector(lanes, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    var acc2: V = @splat(0);
    var acc3: V = @splat(0);
    var i: usize = 0;
    while (i + lanes * 4 <= a.len) : (i += lanes * 4) {
        const d0 = loadF32Vector(V, a.ptr + i) - loadF32Vector(V, b.ptr + i);
        const d1 = loadF32Vector(V, a.ptr + i + lanes) - loadF32Vector(V, b.ptr + i + lanes);
        const d2 = loadF32Vector(V, a.ptr + i + lanes * 2) - loadF32Vector(V, b.ptr + i + lanes * 2);
        const d3 = loadF32Vector(V, a.ptr + i + lanes * 3) - loadF32Vector(V, b.ptr + i + lanes * 3);
        acc0 = @mulAdd(V, d0, d0, acc0);
        acc1 = @mulAdd(V, d1, d1, acc1);
        acc2 = @mulAdd(V, d2, d2, acc2);
        acc3 = @mulAdd(V, d3, d3, acc3);
    }
    while (i + lanes <= a.len) : (i += lanes) {
        const d = loadF32Vector(V, a.ptr + i) - loadF32Vector(V, b.ptr + i);
        acc0 = @mulAdd(V, d, d, acc0);
    }
    var sum: f32 = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < a.len) : (i += 1) {
        const d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

/// Squared L2 distances from `q` to four equal-length vectors `c0..c3` in a
/// single pass over `q`. Cuts loads of `q` by 4x and exposes 4-way FMA ILP
/// during IVF training, assignment, and probing.
pub fn sqDistF32x4(
    q: []const f32,
    c0: []const f32,
    c1: []const f32,
    c2: []const f32,
    c3: []const f32,
) [4]f32 {
    const len = q.len;
    std.debug.assert(c0.len == len and c1.len == len and c2.len == len and c3.len == len);

    const lanes = 8;
    const V = @Vector(lanes, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    var acc2: V = @splat(0);
    var acc3: V = @splat(0);
    var i: usize = 0;
    while (i + lanes <= len) : (i += lanes) {
        const qv = loadF32Vector(V, q.ptr + i);
        const d0 = qv - loadF32Vector(V, c0.ptr + i);
        const d1 = qv - loadF32Vector(V, c1.ptr + i);
        const d2 = qv - loadF32Vector(V, c2.ptr + i);
        const d3 = qv - loadF32Vector(V, c3.ptr + i);
        acc0 = @mulAdd(V, d0, d0, acc0);
        acc1 = @mulAdd(V, d1, d1, acc1);
        acc2 = @mulAdd(V, d2, d2, acc2);
        acc3 = @mulAdd(V, d3, d3, acc3);
    }

    var s0: f32 = @reduce(.Add, acc0);
    var s1: f32 = @reduce(.Add, acc1);
    var s2: f32 = @reduce(.Add, acc2);
    var s3: f32 = @reduce(.Add, acc3);
    while (i < len) : (i += 1) {
        const qv = q[i];
        const d0 = qv - c0[i];
        const d1 = qv - c1[i];
        const d2 = qv - c2[i];
        const d3 = qv - c3[i];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    return .{ s0, s1, s2, s3 };
}

/// Dot product of `a.len` i8 elements. The total fits in i32 for the
/// collection's maximum of 2047 dimensions: 2047 * 128 * 128 < 2^31.
pub fn dotI8(a: []const u8, b: []const u8) i32 {
    std.debug.assert(a.len == b.len);
    std.debug.assert(a.len % @sizeOf(i8) == 0);

    const V16i8 = @Vector(16, i8);
    const V16i16 = @Vector(16, i16);
    const V8i32 = @Vector(8, i32);

    var acc0: V8i32 = @splat(0);
    var acc1: V8i32 = @splat(0);
    var acc2: V8i32 = @splat(0);
    var acc3: V8i32 = @splat(0);
    var i: usize = 0;
    while (i + 64 <= a.len) : (i += 64) {
        const av0: V16i16 = @intCast(loadVector(V16i8, a.ptr + i));
        const bv0: V16i16 = @intCast(loadVector(V16i8, b.ptr + i));
        const av1: V16i16 = @intCast(loadVector(V16i8, a.ptr + i + 16));
        const bv1: V16i16 = @intCast(loadVector(V16i8, b.ptr + i + 16));
        const av2: V16i16 = @intCast(loadVector(V16i8, a.ptr + i + 32));
        const bv2: V16i16 = @intCast(loadVector(V16i8, b.ptr + i + 32));
        const av3: V16i16 = @intCast(loadVector(V16i8, a.ptr + i + 48));
        const bv3: V16i16 = @intCast(loadVector(V16i8, b.ptr + i + 48));
        acc0 += pairwiseDotI16ToI32(av0, bv0);
        acc1 += pairwiseDotI16ToI32(av1, bv1);
        acc2 += pairwiseDotI16ToI32(av2, bv2);
        acc3 += pairwiseDotI16ToI32(av3, bv3);
    }
    while (i + 16 <= a.len) : (i += 16) {
        const av: V16i16 = @intCast(loadVector(V16i8, a.ptr + i));
        const bv: V16i16 = @intCast(loadVector(V16i8, b.ptr + i));
        acc0 += pairwiseDotI16ToI32(av, bv);
    }

    var sum: i32 = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < a.len) : (i += 1) {
        const x: i8 = @bitCast(a[i]);
        const y: i8 = @bitCast(b[i]);
        sum += @as(i32, x) * @as(i32, y);
    }
    return sum;
}

/// Dot product of `a.len` u8 elements. The total fits in u32 (and i32) for at
/// most 2047 dimensions: 2047 * 255 * 255 < 2^31.
pub fn dotU8(a: []const u8, b: []const u8) u32 {
    std.debug.assert(a.len == b.len);

    const V16u8 = @Vector(16, u8);
    const V16i16 = @Vector(16, i16);
    const V8i32 = @Vector(8, i32);

    var acc0: V8i32 = @splat(0);
    var acc1: V8i32 = @splat(0);
    var acc2: V8i32 = @splat(0);
    var acc3: V8i32 = @splat(0);
    var i: usize = 0;
    while (i + 64 <= a.len) : (i += 64) {
        const av0: V16i16 = @intCast(loadVector(V16u8, a.ptr + i));
        const bv0: V16i16 = @intCast(loadVector(V16u8, b.ptr + i));
        const av1: V16i16 = @intCast(loadVector(V16u8, a.ptr + i + 16));
        const bv1: V16i16 = @intCast(loadVector(V16u8, b.ptr + i + 16));
        const av2: V16i16 = @intCast(loadVector(V16u8, a.ptr + i + 32));
        const bv2: V16i16 = @intCast(loadVector(V16u8, b.ptr + i + 32));
        const av3: V16i16 = @intCast(loadVector(V16u8, a.ptr + i + 48));
        const bv3: V16i16 = @intCast(loadVector(V16u8, b.ptr + i + 48));
        acc0 += pairwiseDotI16ToI32(av0, bv0);
        acc1 += pairwiseDotI16ToI32(av1, bv1);
        acc2 += pairwiseDotI16ToI32(av2, bv2);
        acc3 += pairwiseDotI16ToI32(av3, bv3);
    }
    while (i + 16 <= a.len) : (i += 16) {
        const av: V16i16 = @intCast(loadVector(V16u8, a.ptr + i));
        const bv: V16i16 = @intCast(loadVector(V16u8, b.ptr + i));
        acc0 += pairwiseDotI16ToI32(av, bv);
    }

    var sum: u32 = @intCast(@reduce(.Add, (acc0 + acc1) + (acc2 + acc3)));
    while (i < a.len) : (i += 1) {
        sum += @as(u32, a[i]) * @as(u32, b[i]);
    }
    return sum;
}

/// Dot product of `a.len / 2` i16 elements. Widening 4 lanes directly to `i64`
/// lets AVX2 emit `vpmovsxwq` + `vpmuldq` + `vpaddq` without `vpmulld`; four
/// independent accumulators hide multiply latency. Maximum total is ~2.2e12 at
/// 2047 dims.
pub fn dotI16(a: []const u8, b: []const u8) i64 {
    std.debug.assert(a.len == b.len);
    std.debug.assert(a.len % @sizeOf(i16) == 0);

    const V4i16 = @Vector(4, i16);
    const V4i64 = @Vector(4, i64);
    const step = 4 * @sizeOf(i16); // 8 bytes per 4-lane vector

    var acc0: V4i64 = @splat(0);
    var acc1: V4i64 = @splat(0);
    var acc2: V4i64 = @splat(0);
    var acc3: V4i64 = @splat(0);
    var i: usize = 0;
    while (i + step * 4 <= a.len) : (i += step * 4) {
        const av0: V4i64 = @intCast(loadVector(V4i16, a.ptr + i));
        const bv0: V4i64 = @intCast(loadVector(V4i16, b.ptr + i));
        const av1: V4i64 = @intCast(loadVector(V4i16, a.ptr + i + step));
        const bv1: V4i64 = @intCast(loadVector(V4i16, b.ptr + i + step));
        const av2: V4i64 = @intCast(loadVector(V4i16, a.ptr + i + step * 2));
        const bv2: V4i64 = @intCast(loadVector(V4i16, b.ptr + i + step * 2));
        const av3: V4i64 = @intCast(loadVector(V4i16, a.ptr + i + step * 3));
        const bv3: V4i64 = @intCast(loadVector(V4i16, b.ptr + i + step * 3));
        acc0 += av0 * bv0;
        acc1 += av1 * bv1;
        acc2 += av2 * bv2;
        acc3 += av3 * bv3;
    }
    while (i + step <= a.len) : (i += step) {
        const av: V4i64 = @intCast(loadVector(V4i16, a.ptr + i));
        const bv: V4i64 = @intCast(loadVector(V4i16, b.ptr + i));
        acc0 += av * bv;
    }

    var sum: i64 = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < a.len) : (i += @sizeOf(i16)) {
        const x = loadElement(i16, a.ptr + i);
        const y = loadElement(i16, b.ptr + i);
        sum += @as(i64, x) * @as(i64, y);
    }
    return sum;
}

/// Dot product of `a.len / 2` u16 elements. Uses `vpmovzxwq` + `vpmuludq` +
/// `vpaddq` on AVX2 with four independent accumulators; maximum total is
/// ~8.8e12 at 2047 dims.
pub fn dotU16(a: []const u8, b: []const u8) u64 {
    std.debug.assert(a.len == b.len);
    std.debug.assert(a.len % @sizeOf(u16) == 0);

    const V4u16 = @Vector(4, u16);
    const V4u64 = @Vector(4, u64);
    const step = 4 * @sizeOf(u16);

    var acc0: V4u64 = @splat(0);
    var acc1: V4u64 = @splat(0);
    var acc2: V4u64 = @splat(0);
    var acc3: V4u64 = @splat(0);
    var i: usize = 0;
    while (i + step * 4 <= a.len) : (i += step * 4) {
        const av0: V4u64 = @intCast(loadVector(V4u16, a.ptr + i));
        const bv0: V4u64 = @intCast(loadVector(V4u16, b.ptr + i));
        const av1: V4u64 = @intCast(loadVector(V4u16, a.ptr + i + step));
        const bv1: V4u64 = @intCast(loadVector(V4u16, b.ptr + i + step));
        const av2: V4u64 = @intCast(loadVector(V4u16, a.ptr + i + step * 2));
        const bv2: V4u64 = @intCast(loadVector(V4u16, b.ptr + i + step * 2));
        const av3: V4u64 = @intCast(loadVector(V4u16, a.ptr + i + step * 3));
        const bv3: V4u64 = @intCast(loadVector(V4u16, b.ptr + i + step * 3));
        acc0 += av0 * bv0;
        acc1 += av1 * bv1;
        acc2 += av2 * bv2;
        acc3 += av3 * bv3;
    }
    while (i + step <= a.len) : (i += step) {
        const av: V4u64 = @intCast(loadVector(V4u16, a.ptr + i));
        const bv: V4u64 = @intCast(loadVector(V4u16, b.ptr + i));
        acc0 += av * bv;
    }

    var sum: u64 = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < a.len) : (i += @sizeOf(u16)) {
        const x = loadElement(u16, a.ptr + i);
        const y = loadElement(u16, b.ptr + i);
        sum += @as(u64, x) * @as(u64, y);
    }
    return sum;
}

fn dotIntF64(comptime T: type, a: []const u8, b: []const u8) f64 {
    std.debug.assert(a.len == b.len);
    std.debug.assert(a.len % @sizeOf(T) == 0);

    const lanes = 4;
    const lane_bytes = lanes * @sizeOf(T);
    const VI = @Vector(lanes, T);
    const VF = @Vector(lanes, f64);

    var acc0: VF = @splat(0);
    var acc1: VF = @splat(0);
    var acc2: VF = @splat(0);
    var acc3: VF = @splat(0);
    var i: usize = 0;
    while (i + lane_bytes * 4 <= a.len) : (i += lane_bytes * 4) {
        const av0: VF = @floatFromInt(loadVector(VI, a.ptr + i));
        const bv0: VF = @floatFromInt(loadVector(VI, b.ptr + i));
        const av1: VF = @floatFromInt(loadVector(VI, a.ptr + i + lane_bytes));
        const bv1: VF = @floatFromInt(loadVector(VI, b.ptr + i + lane_bytes));
        const av2: VF = @floatFromInt(loadVector(VI, a.ptr + i + lane_bytes * 2));
        const bv2: VF = @floatFromInt(loadVector(VI, b.ptr + i + lane_bytes * 2));
        const av3: VF = @floatFromInt(loadVector(VI, a.ptr + i + lane_bytes * 3));
        const bv3: VF = @floatFromInt(loadVector(VI, b.ptr + i + lane_bytes * 3));
        acc0 = @mulAdd(VF, av0, bv0, acc0);
        acc1 = @mulAdd(VF, av1, bv1, acc1);
        acc2 = @mulAdd(VF, av2, bv2, acc2);
        acc3 = @mulAdd(VF, av3, bv3, acc3);
    }
    while (i + lane_bytes <= a.len) : (i += lane_bytes) {
        const av: VF = @floatFromInt(loadVector(VI, a.ptr + i));
        const bv: VF = @floatFromInt(loadVector(VI, b.ptr + i));
        acc0 = @mulAdd(VF, av, bv, acc0);
    }

    var sum: f64 = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < a.len) : (i += @sizeOf(T)) {
        const x: f64 = @floatFromInt(loadElement(T, a.ptr + i));
        const y: f64 = @floatFromInt(loadElement(T, b.ptr + i));
        sum += x * y;
    }
    return sum;
}

/// Dot product of `a.len / 4` i32 elements accumulated in `f64` via SIMD FMA.
/// Every `i32` converts losslessly to `f64`; accumulation matches the generic
/// `f64` scoring path (exact below ~2^53, approximate beyond).
pub fn dotI32(a: []const u8, b: []const u8) f64 {
    return dotIntF64(i32, a, b);
}

/// Dot product of `a.len / 4` u32 elements accumulated in `f64` via SIMD FMA.
/// Every `u32` converts losslessly to `f64`; accumulation matches the generic
/// `f64` scoring path (exact below ~2^53, approximate beyond).
pub fn dotU32(a: []const u8, b: []const u8) f64 {
    return dotIntF64(u32, a, b);
}

/// Dot product of `a.len / 8` i64 elements accumulated in `f64` via SIMD FMA.
/// Matches the generic `f64` scoring path (exact below ~2^53, approximate beyond).
pub fn dotI64(a: []const u8, b: []const u8) f64 {
    return dotIntF64(i64, a, b);
}

/// Dot product of `a.len / 8` u64 elements accumulated in `f64` via SIMD FMA.
/// Matches the generic `f64` scoring path (exact below ~2^53, approximate beyond).
pub fn dotU64(a: []const u8, b: []const u8) f64 {
    return dotIntF64(u64, a, b);
}

/// Reference implementation used by the kernel tests.
fn scalarDot(comptime T: type, a: []const u8, b: []const u8) i64 {
    var sum: i64 = 0;
    var i: usize = 0;
    while (i < a.len) : (i += @sizeOf(T)) {
        const x = loadElement(T, a.ptr + i);
        const y = loadElement(T, b.ptr + i);
        sum += @as(i64, x) * @as(i64, y);
    }
    return sum;
}

fn scalarDotF64(comptime T: type, a: []const u8, b: []const u8) f64 {
    var sum: f64 = 0;
    var i: usize = 0;
    while (i < a.len) : (i += @sizeOf(T)) {
        const x: f64 = @floatFromInt(loadElement(T, a.ptr + i));
        const y: f64 = @floatFromInt(loadElement(T, b.ptr + i));
        sum += x * y;
    }
    return sum;
}

fn fillTestBytes(bytes: []u8, seed: u64) void {
    var state = seed;
    for (bytes) |*byte| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        byte.* = @truncate(state >> 33);
    }
}

test "typed 8-bit kernels match scalar arithmetic" {
    if (!little_endian) return;

    const lengths = [_]usize{ 1, 31, 32, 33, 383, 384, 2047 };
    var a: [2047]u8 = undefined;
    var b: [2047]u8 = undefined;

    for (lengths) |len| {
        fillTestBytes(a[0..len], 1);
        fillTestBytes(b[0..len], 2);
        try std.testing.expectEqual(
            @as(i32, @intCast(scalarDot(i8, a[0..len], b[0..len]))),
            dotI8(a[0..len], b[0..len]),
        );

        fillTestBytes(a[0..len], 3);
        fillTestBytes(b[0..len], 4);
        try std.testing.expectEqual(
            @as(u32, @intCast(scalarDot(u8, a[0..len], b[0..len]))),
            dotU8(a[0..len], b[0..len]),
        );
    }
}

test "typed 16-bit kernels match scalar arithmetic" {
    if (!little_endian) return;

    const lengths = [_]usize{ 1, 15, 16, 17, 383, 384, 2047 };
    var a: [4094]u8 = undefined;
    var b: [4094]u8 = undefined;

    for (lengths) |dims| {
        const bytes = dims * @sizeOf(i16);
        fillTestBytes(a[0..bytes], 5);
        fillTestBytes(b[0..bytes], 6);
        try std.testing.expectEqual(
            scalarDot(i16, a[0..bytes], b[0..bytes]),
            dotI16(a[0..bytes], b[0..bytes]),
        );

        fillTestBytes(a[0..bytes], 7);
        fillTestBytes(b[0..bytes], 8);
        try std.testing.expectEqual(
            @as(u64, @intCast(scalarDot(u16, a[0..bytes], b[0..bytes]))),
            dotU16(a[0..bytes], b[0..bytes]),
        );
    }
}

test "typed kernels handle extreme element values" {
    if (!little_endian) return;

    var i8_min: [64]u8 = undefined;
    var i8_max: [64]u8 = undefined;
    @memset(&i8_min, 0x80);
    @memset(&i8_max, 0x7f);
    try std.testing.expectEqual(@as(i32, 64 * 128 * 128), dotI8(&i8_min, &i8_min));
    try std.testing.expectEqual(@as(i32, 64 * 127 * 127), dotI8(&i8_max, &i8_max));

    var u8_max: [64]u8 = undefined;
    @memset(&u8_max, 0xff);
    try std.testing.expectEqual(@as(u32, 64 * 255 * 255), dotU8(&u8_max, &u8_max));

    var i16_min: [128]u8 = undefined;
    for (0..64) |i| {
        i16_min[i * 2] = 0x00;
        i16_min[i * 2 + 1] = 0x80;
    }
    try std.testing.expectEqual(@as(i64, 64 * 32768 * 32768), dotI16(&i16_min, &i16_min));

    var u16_max: [128]u8 = undefined;
    @memset(&u16_max, 0xff);
    try std.testing.expectEqual(@as(u64, 64 * 65535 * 65535), dotU16(&u16_max, &u16_max));
}

test "typed 32-bit kernels match scalar f64 arithmetic" {
    if (!little_endian) return;

    const lengths = [_]usize{ 1, 3, 4, 5, 7, 8, 9, 383, 384, 2047 };
    var a: [2047 * 4]u8 = undefined;
    var b: [2047 * 4]u8 = undefined;

    for (lengths) |dims| {
        const bytes = dims * @sizeOf(i32);
        fillTestBytes(a[0..bytes], 9);
        fillTestBytes(b[0..bytes], 10);
        try std.testing.expectApproxEqRel(
            scalarDotF64(i32, a[0..bytes], b[0..bytes]),
            dotI32(a[0..bytes], b[0..bytes]),
            1e-12,
        );

        fillTestBytes(a[0..bytes], 11);
        fillTestBytes(b[0..bytes], 12);
        try std.testing.expectApproxEqRel(
            scalarDotF64(u32, a[0..bytes], b[0..bytes]),
            dotU32(a[0..bytes], b[0..bytes]),
            1e-12,
        );
    }

    // Extreme values: i32 min and u32 max.
    var i32_min: [64 * 4]u8 = undefined;
    for (0..64) |i| {
        std.mem.writeInt(i32, i32_min[i * 4 ..][0..4], std.math.minInt(i32), .little);
    }
    const expected_i32_min: f64 = 64.0 * 2147483648.0 * 2147483648.0;
    try std.testing.expectApproxEqRel(expected_i32_min, dotI32(&i32_min, &i32_min), 1e-12);

    var u32_max: [64 * 4]u8 = undefined;
    @memset(&u32_max, 0xff);
    const expected_u32_max: f64 = 64.0 * 4294967295.0 * 4294967295.0;
    try std.testing.expectApproxEqRel(expected_u32_max, dotU32(&u32_max, &u32_max), 1e-12);
}

test "typed 64-bit kernels match scalar f64 arithmetic" {
    if (!little_endian) return;

    const lengths = [_]usize{ 1, 3, 4, 5, 15, 16, 17, 64, 384 };
    var a: [384 * 8]u8 = undefined;
    var b: [384 * 8]u8 = undefined;

    for (lengths) |dims| {
        const bytes = dims * @sizeOf(i64);
        fillTestBytes(a[0..bytes], 13);
        fillTestBytes(b[0..bytes], 14);
        try std.testing.expectApproxEqRel(
            scalarDotF64(i64, a[0..bytes], b[0..bytes]),
            dotI64(a[0..bytes], b[0..bytes]),
            1e-12,
        );

        fillTestBytes(a[0..bytes], 15);
        fillTestBytes(b[0..bytes], 16);
        try std.testing.expectApproxEqRel(
            scalarDotF64(u64, a[0..bytes], b[0..bytes]),
            dotU64(a[0..bytes], b[0..bytes]),
            1e-12,
        );
    }
}

test "sqDistF32 and sqDistF32x4 match scalar L2" {
    const lengths = [_]usize{ 1, 7, 8, 9, 31, 32, 33, 128, 384 };
    var q: [384]f32 = undefined;
    var c0: [384]f32 = undefined;
    var c1: [384]f32 = undefined;
    var c2: [384]f32 = undefined;
    var c3: [384]f32 = undefined;

    for (0..384) |i| {
        q[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.5;
        c0[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 31)) - 15)) * 0.5;
        c1[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 37)) - 18)) * 0.5;
        c2[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 41)) - 20)) * 0.5;
        c3[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 43)) - 21)) * 0.5;
    }

    for (lengths) |len| {
        const d0 = sqDistF32(q[0..len], c0[0..len]);
        const d1 = sqDistF32(q[0..len], c1[0..len]);
        const d2 = sqDistF32(q[0..len], c2[0..len]);
        const d3 = sqDistF32(q[0..len], c3[0..len]);
        const batch = sqDistF32x4(q[0..len], c0[0..len], c1[0..len], c2[0..len], c3[0..len]);

        try std.testing.expectApproxEqRel(d0, batch[0], 1e-5);
        try std.testing.expectApproxEqRel(d1, batch[1], 1e-5);
        try std.testing.expectApproxEqRel(d2, batch[2], 1e-5);
        try std.testing.expectApproxEqRel(d3, batch[3], 1e-5);
    }
}
