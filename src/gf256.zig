const std = @import("std");

// TODO: Zig's builtin shuffle still doesn't support a non-comptime mask, which
// prevents a core AVX2 technique -- using a "shuffle" as a lookup into a
// 16-element table. We'll use intrinsics instead.
//
// fn vpshufb(lookup_table, coordinates) -> looked_up_coordinates
extern fn @"llvm.x86.avx2.pshuf.b"(@Vector(32, u8), @Vector(32, u8)) @Vector(32, u8);
const vpshufb = @"llvm.x86.avx2.pshuf.b";

// (logically) branch-free russian-peasant multiplication over
// G256, modding out by 0x11d via high-bit poly order reduction
pub fn mul(a: u8, b: u8) u8 {
    var result: u8 = 0;
    var x: u8 = a;
    var y: u8 = b;

    // compiler might choose to branch here; let it figure out
    // what's best
    for (0..8) |_| {
        const mask = -%(y & 1);
        result ^= x & mask;

        const carry = x & 0x80;
        x <<= 1;

        const carry_mask = -%(carry >> 7);
        x ^= 0x1d & carry_mask;

        y >>= 1;
    }

    return result;
}

pub fn add(a: u8, b: u8) u8 {
    return a ^ b;
}

pub fn sub(a: u8, b: u8) u8 {
    return a ^ b;
}

pub fn eq_zero(a: u8) bool {
    return a == 0;
}

fn lut_lo(x: u8) @Vector(32, u8) {
    var result: [32]u8 = undefined;
    for (0..32) |i|
        result[i] = mul(i & 0xf, x);
    return result;
}

fn lut_hi(x: u8) @Vector(32, u8) {
    var result: [32]u8 = undefined;
    for (0..32) |i|
        result[i] = mul((i & 0xf) << 4, x);
    return result;
}

const LUT_LO = blk: {
    @setEvalBranchQuota(100_000);
    var result: [256]@Vector(32, u8) = undefined;
    for (0..256) |i|
        result[i] = lut_lo(@intCast(i));
    break :blk result;
};

const LUT_HI = blk: {
    @setEvalBranchQuota(100_000);
    var result: [256]@Vector(32, u8) = undefined;
    for (0..256) |i|
        result[i] = lut_hi(@intCast(i));
    break :blk result;
};

const LUT_INV = blk: {
    @setEvalBranchQuota(400_000);
    var result: [256]u8 = undefined;
    for (1..256) |i| {
        var success: bool = false;
        for (1..256) |j| {
            if (mul(i, j) == 1) {
                result[i] = j;
                success = true;
                break;
            }
        }
        std.debug.assert(success);
    }
    break :blk result;
};

pub const InvCheck = enum {
    ub_on_zero,
    err_on_zero,

    pub fn ReturnT(self: @This()) type {
        return switch (self) {
            .ub_on_zero => u8,
            .err_on_zero => error{DivisionByZero}!u8,
        };
    }
};

// 1 / x
pub fn inv(x: u8, comptime check: InvCheck) check.ReturnT() {
    switch (check) {
        .ub_on_zero => std.debug.assert(x != 0),
        .err_on_zero => if (x == 0) return error.DivisionByZero,
    }
    return LUT_INV[x];
}

// Multiplies
//   mat: (parity, message)
//   data: (message, 32 * n)
//   -> (parity, 32 * n)
//
// Structure is a sum of outer products, avoiding
// expensive horizontal additions. The actual
// GF256 multiplication is quite expensive, so
// this tiling exists to duplicate that work
// as much as possible -- computing the low and
// high nibbles as part of a scalar-vec broadcast
// multiplication to use once per parity bit
// later.
//
// This works best when:
//   1. AVX2 exists (required)
//   2. AVX2 is the highest vectorized instruction
//      set on the machine
//        a. AVX512 gives an easy 2x speedup just
//           from its width
//        b. AVX512 has other lookup table constructs
//           allowing you to save some instructions
//        c. IceLake+ has dedicated GF256 vectorized
//           multiplication routines
//   3. Message and parity counts are both small.
//      E.g., this was designed with a 17+3 Reed-
//      Solomon code in mind. If the left matrix
//      doesn't fit in L1 this will not work well.
//   4. Parity count isn't too small. At 1 (maybe 2),
//      you want a different tiling to cache the
//      LUT lookups instead of hi/lo nibbles.
//   5. Message count isn't too large. At a fairly
//      low cutoff (20-100?), you don't want to
//      inline that loop.
//   6. N isn't too large. This mostly doesn't matter
//      since it's a sequential read and we're CPU-
//      bound, but if your data can squeeze into L3
//      you'll probably be happier (8MB at a time).
//   7. Parity count isn't too large. At 4+, you have
//      other ways of factoring the matmul which can
//      shave off a small percentage of GF256
//      multiplications, and at (20-100?) you don't
//      want the inner loop inlined.
pub fn fixed_matmul_avx2(
    comptime parity_count: comptime_int,
    comptime message_count: comptime_int,
    n: usize,
    mat: *const [parity_count * message_count]u8,
    data: []const @Vector(32, u8),
    parity: []@Vector(32, u8),
) void {
    const V = @Vector(32, u8);
    @memset(parity, @splat(0));
    inline for (0..message_count) |j| {
        for (0..n) |k| {
            const v = data[j * n + k];
            const low_nibbles: V = v & @as(V, @splat(0xf));
            const high_nibbles: V = (v >> @as(V, @splat(4)));
            inline for (0..parity_count) |i| {
                const c = mat[i * message_count + j];
                parity[i * n + k] ^= vpshufb(LUT_LO[c], low_nibbles) ^ vpshufb(LUT_HI[c], high_nibbles);
            }
        }
    }
}

// Multiplies
//   mat: (parity, message)
//   data: (message, VN * n)
//   -> (parity, VN * n)
//
// Where VN is the native vector width for u8s
// on the target architecture
//
// Structure is a sum of outer products, avoiding
// expensive horizontal additions. The actual
// GF256 multiplication is quite expensive, so
// this tiling exists to duplicate that work
// as much as possible -- caching any broadcasts
// and register allocations for as many loops
// as possible.
//
// The GF256 multiplications are a naive
// vectorization of the scalar russian peasant
// routine at the top of the file.
//
// This works best when:
//   1. Vectorization exists
//   2. AVX2+ is not supported
//   3. Message and parity counts are both small.
//      E.g., this was designed with a 17+3 Reed-
//      Solomon code in mind. If the left matrix
//      doesn't fit in L1 this will not work well.
//   4. Message count isn't too large. At a fairly
//      low cutoff (20-100?), you don't want to
//      inline that loop.
//   5. N isn't too large. This mostly doesn't matter
//      since it's a sequential read and we're CPU-
//      bound, but if your data can squeeze into L3
//      you'll probably be happier (8MB at a time).
//   6. Parity count isn't too large. At 4+, you have
//      other ways of factoring the matmul which can
//      shave off a small percentage of GF256
//      multiplications, and at (20-100?) you don't
//      want the inner loop inlined.
pub const NativeNu8 = std.simd.suggestVectorLength(u8) orelse 1;
pub fn fixed_matmul_naive_vec(
    comptime parity_count: comptime_int,
    comptime message_count: comptime_int,
    n: usize,
    mat: *const [parity_count * message_count]u8,
    data: []const @Vector(NativeNu8, u8),
    parity: []@Vector(NativeNu8, u8),
) void {
    const V = @Vector(NativeNu8, u8);
    @memset(parity, @splat(0));

    const one: V = @splat(1);
    const seven: V = @splat(7);
    const hi_mask: V = @splat(0x80);
    const poly: V = @splat(0x1d);

    inline for (0..message_count) |j| {
        inline for (0..parity_count) |i| {
            const c: V = @splat(mat[i * message_count + j]);
            for (0..n) |k| {
                const v = data[j * n + k];
                var x: V = c;
                var y: V = v;
                var result = parity[i * n + k];
                for (0..8) |_| {
                    const mask: V = -%(y & one);
                    result ^= x & mask;

                    const carry = x & hi_mask;
                    x <<= one;

                    const carry_mask = -%(carry >> seven);
                    x ^= poly & carry_mask;

                    y >>= one;
                }
                parity[i * n + k] = result;
            }
        }
    }
}
