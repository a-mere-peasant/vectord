//! Typed dot-product kernels for the flat little-endian vector buffer.
//!
//! The storage format packs each dimension into `elem_size` little-endian
//! bytes. On little-endian hosts those bytes can be loaded directly as vectors
//! of the declared element type; the kernels here do that for the common
//! 1- and 2-byte widths. Everything wider uses the generic `Collection.get`
//! path in `db.zig`, because exact integer accumulation would need more than
//! 64 bits.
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
/// Uses 8-lane vectors (matching AVX2 `vfmadd231ps` width) with two independent
/// accumulators; returns `f32` for the advisory IVF coarse partition.
pub fn sqDistF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);

    const lanes = 8;
    const V = @Vector(lanes, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    var i: usize = 0;
    while (i + lanes * 2 <= a.len) : (i += lanes * 2) {
        const d0 = loadF32Vector(V, a.ptr + i) - loadF32Vector(V, b.ptr + i);
        const d1 = loadF32Vector(V, a.ptr + i + lanes) - loadF32Vector(V, b.ptr + i + lanes);
        acc0 = @mulAdd(V, d0, d0, acc0);
        acc1 = @mulAdd(V, d1, d1, acc1);
    }
    while (i + lanes <= a.len) : (i += lanes) {
        const d = loadF32Vector(V, a.ptr + i) - loadF32Vector(V, b.ptr + i);
        acc0 = @mulAdd(V, d, d, acc0);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) {
        const d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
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
    var i: usize = 0;
    while (i + 32 <= a.len) : (i += 32) {
        const av0: V16i16 = @intCast(loadVector(V16i8, a.ptr + i));
        const bv0: V16i16 = @intCast(loadVector(V16i8, b.ptr + i));
        const av1: V16i16 = @intCast(loadVector(V16i8, a.ptr + i + 16));
        const bv1: V16i16 = @intCast(loadVector(V16i8, b.ptr + i + 16));
        acc0 += pairwiseDotI16ToI32(av0, bv0);
        acc1 += pairwiseDotI16ToI32(av1, bv1);
    }
    while (i + 16 <= a.len) : (i += 16) {
        const av: V16i16 = @intCast(loadVector(V16i8, a.ptr + i));
        const bv: V16i16 = @intCast(loadVector(V16i8, b.ptr + i));
        acc0 += pairwiseDotI16ToI32(av, bv);
    }

    var sum: i32 = @reduce(.Add, acc0 + acc1);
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
    var i: usize = 0;
    while (i + 32 <= a.len) : (i += 32) {
        const av0: V16i16 = @intCast(loadVector(V16u8, a.ptr + i));
        const bv0: V16i16 = @intCast(loadVector(V16u8, b.ptr + i));
        const av1: V16i16 = @intCast(loadVector(V16u8, a.ptr + i + 16));
        const bv1: V16i16 = @intCast(loadVector(V16u8, b.ptr + i + 16));
        acc0 += pairwiseDotI16ToI32(av0, bv0);
        acc1 += pairwiseDotI16ToI32(av1, bv1);
    }
    while (i + 16 <= a.len) : (i += 16) {
        const av: V16i16 = @intCast(loadVector(V16u8, a.ptr + i));
        const bv: V16i16 = @intCast(loadVector(V16u8, b.ptr + i));
        acc0 += pairwiseDotI16ToI32(av, bv);
    }

    var sum: u32 = @intCast(@reduce(.Add, acc0 + acc1));
    while (i < a.len) : (i += 1) {
        sum += @as(u32, a[i]) * @as(u32, b[i]);
    }
    return sum;
}

/// Dot product of `a.len / 2` i16 elements. Products are computed in i32 and
/// accumulated in i64; the maximum total is about 2.2e12 at 2047 dims.
pub fn dotI16(a: []const u8, b: []const u8) i64 {
    std.debug.assert(a.len == b.len);
    std.debug.assert(a.len % @sizeOf(i16) == 0);

    const lanes = 16;
    const lane_bytes = lanes * @sizeOf(i16);
    const V16 = @Vector(lanes, i16);
    const V32 = @Vector(lanes, i32);
    const V64 = @Vector(lanes, i64);

    var acc: V64 = @splat(0);
    var i: usize = 0;
    while (i + lane_bytes <= a.len) : (i += lane_bytes) {
        const av = loadVector(V16, a.ptr + i);
        const bv = loadVector(V16, b.ptr + i);
        const prod: V32 = @as(V32, @intCast(av)) * @as(V32, @intCast(bv));
        acc += @as(V64, @intCast(prod));
    }

    var sum: i64 = @reduce(.Add, acc);
    while (i < a.len) : (i += @sizeOf(i16)) {
        const x = loadElement(i16, a.ptr + i);
        const y = loadElement(i16, b.ptr + i);
        sum += @as(i64, x) * @as(i64, y);
    }
    return sum;
}

/// Dot product of `a.len / 2` u16 elements. Products fit in u32; the maximum
/// total is about 8.8e12 at 2047 dims, so accumulation uses u64.
pub fn dotU16(a: []const u8, b: []const u8) u64 {
    std.debug.assert(a.len == b.len);
    std.debug.assert(a.len % @sizeOf(u16) == 0);

    const lanes = 16;
    const lane_bytes = lanes * @sizeOf(u16);
    const V16 = @Vector(lanes, u16);
    const V32 = @Vector(lanes, u32);
    const V64 = @Vector(lanes, u64);

    var acc: V64 = @splat(0);
    var i: usize = 0;
    while (i + lane_bytes <= a.len) : (i += lane_bytes) {
        const av = loadVector(V16, a.ptr + i);
        const bv = loadVector(V16, b.ptr + i);
        const prod: V32 = @as(V32, @intCast(av)) * @as(V32, @intCast(bv));
        acc += @as(V64, @intCast(prod));
    }

    var sum: u64 = @reduce(.Add, acc);
    while (i < a.len) : (i += @sizeOf(u16)) {
        const x = loadElement(u16, a.ptr + i);
        const y = loadElement(u16, b.ptr + i);
        sum += @as(u64, x) * @as(u64, y);
    }
    return sum;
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
