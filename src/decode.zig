const std = @import("std");
const reed_solomon = @import("reed-solomon.zig");
const gf256 = @import("gf256.zig");
const matrix = @import("matrix.zig");

// Lightly optimized AVX2 erasure decoding kernel:
// data is logically of shape (17, 32*n)
//   - row-major message, potentially with erasures
//     we need to handle
//   - intended output is correcting those erasures
//     by mutating data itself
//   - the 32 in that shape is subsumed by the
//     @Vector(32, u8) in the signature, so
//     data.len == 17 * n
//   - any bytes are allowed in the erased regions
// parity is logically of shape (3, 32*n)
//   - these are the 3 parity stripes provided by
//     the encode function, in order
//   - if any are missing, feel free to pass in
//     &.{} as an empty parity block, or the
//     corrupted block, or any other of your
//     favorite slices
//   - the 32 in that shape is subsumed by the
//     @Vector(32, u8) in the signature, so
//     parity[0].len == n for each non-empty
//     parity
// scratch is a temporary buffer we use internally
// and will not subsequently clear or clean up.
//   - scratch.len == 6 * n
// data_missing is a slice of all the missing
// (0-indexed, out of 17 total) message
// indices we intend to un-erase.
//   - we require it to be sorted and consist of
//     unique elements, checked when runtime
//     safety is enabled
//   - if the length is >3 the message is
//     definitely not decodable
// partiy_missing is a slice of all the missing
// parity indices (0-indexed, out of 3 total) we
// intend to use for un-erasing.
//   - we require it to consist of unique elements,
//     checked when runtime safety is enabled
//   - if the combined lengths of data_missing and
//     parity_missing is >3 then the message is
//     not decodable
//
// This really isn't an optimal decoding kernel:
//   - The API likely forces more data manipulation
//     and copies than you want
//   - We do more copies internally than you really
//     want
//   - Fixing broken parity blocks in this model
//     requires you to first fix the message and
//     then re-encode
//   - The backend storage of matrix inverses is
//     fairly wasteful (maybe ~5x too big), probably
//     blowing L1 cache
//   - Ater common events, like single-drive
//     failures, you're likely to want to do
//     something like batch-correct many messages
//     with a single erasure, which you can do
//     more efficiently than branching internally
//     when working on each independent stripe
//   - etc
//
// It's likely good enough though. For data-
// storage applications, erasures are much less
// common than encoding in the first place. The
// throughput of this is still on par with
// encoding speed (not benchmarked, should
// be faster for 1-2 missing stripes, slower for
// 2-3, and ~2x slower any time you need to
// also fix missing parity stripes), so for
// something that happens rarely I'm sure it's
// fine.
pub fn erasure_decode_3x17_avx2(
    n: usize,
    data: []@Vector(32, u8),
    parity: [3][]const @Vector(32, u8),
    scratch: []@Vector(32, u8),
    data_missing: []const usize,
    parity_missing: []const usize,
) !void {
    std.debug.assert(scratch.len >= 6 * n);

    const runtime_safety = switch (@import("builtin").mode) {
        .Debug, .ReleaseSafe => true,
        .ReleaseFast, .ReleaseSmall => false,
    };

    // uniqueness is required for our excessive corruption
    // check to work
    if (comptime runtime_safety) {
        for (0..parity_missing.len) |i| {
            for (i + 1..parity_missing.len) |j|
                std.debug.assert(parity_missing[i] != parity_missing[j]);
        }
    }

    // yayyy
    if (data_missing.len == 0)
        return;

    // oops...should have had more parity bits, or else stored
    // them with fewer covariate burst issues
    const missing = data_missing.len + parity_missing.len;
    if (missing > 3)
        return error.UncorrectablyCorrupted;

    // make future matmuls easy; we'll fix it later when
    // we uncorrupt the data -- guaranteed at this point
    for (data_missing) |i|
        @memset(data[i * n ..][0..n], @splat(0));

    // sorted existing parity blocks
    var parity_existing = std.BoundedArray(usize, 3){};
    for (0..3) |i| {
        var seen: bool = false;
        for (parity_missing) |j|
            seen = seen or (j == i);
        if (!seen)
            parity_existing.appendAssumeCapacity(i);
    }

    // check that the missing elements are sorted because
    // we were lazy with the lookup tables we're indexing into,
    // and they don't have entries for other permutations
    if (comptime runtime_safety) {
        for (0..data_missing.len - 1) |i|
            std.debug.assert(data_missing[i] < data_missing[i + 1]);
    }

    // first 3n of scratch belong to the parity matrix
    for (parity_existing.constSlice()[0..@min(parity_existing.len, data_missing.len)], 0..) |i, j|
        @memcpy(scratch[j * n ..][0..n], parity[i]);

    // next 3n belong to the parity-check matmul
    switch (data_missing.len) {
        inline 1 => {
            gf256.fixed_matmul_avx2(1, 17, n, (&reed_solomon.mat3x17)[parity_existing.get(0) * 17 ..][0..17], data, scratch[3 * n ..][0..n]);
        },
        inline 2 => {
            var mat: [2 * 17]u8 = undefined;
            for (parity_existing.constSlice()[0..2], 0..) |pe, i|
                @memcpy((&mat)[i * 17 ..][0..17], (&reed_solomon.mat3x17)[pe * 17 ..][0..17]);
            gf256.fixed_matmul_avx2(2, 17, n, &mat, data, scratch[3 * n ..][0 .. 2 * n]);
        },
        inline 3 => {
            var mat: [3 * 17]u8 = undefined;
            for (parity_existing.constSlice()[0..3], 0..) |pe, i|
                @memcpy((&mat)[i * 17 ..][0..17], (&reed_solomon.mat3x17)[pe * 17 ..][0..17]);
            gf256.fixed_matmul_avx2(3, 17, n, &mat, data, scratch[3 * n ..][0 .. 3 * n]);
        },
        else => unreachable,
    }

    // subtract the known results, leaving us with a small matrix
    // in scratch 0..3n
    for (0..data_missing.len) |i| {
        const target = scratch[i * n ..][0..n];
        const source = scratch[3 * n ..][i * n ..][0..n];
        for (target, source) |*a, *b|
            a.* ^= b.*;
    }

    // matrix inversion, correct the errors
    switch (data_missing.len) {
        inline 1 => {
            const first_existing_parity_bit = parity_existing.get(0);
            const missing_message_bit = data_missing[0];
            const result_idx = first_existing_parity_bit * 17 + missing_message_bit;
            const mat = unary_inversions_3x17[result_idx];
            gf256.fixed_matmul_avx2(1, 1, n, &mat, scratch[0..n], scratch[3 * n ..][0..n]);
        },
        inline 2 => {
            const missing_parity_bit = blk: {
                if (parity_missing.len == 0)
                    break :blk 2;
                break :blk parity_missing[0];
            };
            const m0 = data_missing[0];
            const m1 = data_missing[1];
            const result_idx = missing_parity_bit * 17 * 17 + m0 * 17 + m1;
            const mat = binary_inversions_3x17[result_idx];
            gf256.fixed_matmul_avx2(2, 2, n, &mat, scratch[0 .. 2 * n], scratch[3 * n ..][0 .. 2 * n]);
        },
        inline 3 => {
            const m0 = data_missing[0];
            const m1 = data_missing[1];
            const m2 = data_missing[2];
            const result_idx = m0 * 17 * 17 + m1 * 17 + m2;
            const mat = trinary_inversions_3x17[result_idx];
            gf256.fixed_matmul_avx2(3, 3, n, &mat, scratch[0 .. 3 * n], scratch[3 * n ..][0 .. 3 * n]);
        },
        else => unreachable,
    }

    // and patch the incoming data
    for (data_missing, 0..) |i, j|
        @memcpy(data[i * n ..][0..n], scratch[3 * n ..][j * n ..][0..n]);
}

const unary_inversions_3x17 = blk: {
    @setEvalBranchQuota(10_000);
    var result: [3 * 17][1]u8 = undefined;
    // _have_ this parity bit
    for (0..3) |i| {
        // _don't have_ this message bit
        for (0..17) |j| {
            const result_idx = i * 17 + j;
            var mat = [1]u8{reed_solomon.mat3x17[result_idx]};
            var inv_buf: [2]u8 = undefined;
            const inv = reed_solomon.Ops.invert(1, 1, &mat, &inv_buf) catch @panic("Magically not invertible");
            result[result_idx] = inv[0..1].*;
        }
    }
    break :blk result;
};

const binary_inversions_3x17 = blk: {
    @setEvalBranchQuota(100_000);
    var result: [17 * 17 * 3][4]u8 = undefined;
    // _don't have_ this parity bit
    for (0..3) |i| {
        // _don't have_ this message bit
        for (0..17) |j| {
            // or this one
            for (0..17) |k| {
                if (j >= k)
                    continue;
                const result_idx = i * 17 * 17 + j * 17 + k;
                const min_kept_parity: usize = @intFromBool(i == 0);
                const max_kept_parity: usize = 2 - @as(u2, @intFromBool(i == 2));
                var mat = [4]u8{
                    reed_solomon.mat3x17[min_kept_parity * 17 + j],
                    reed_solomon.mat3x17[min_kept_parity * 17 + k],
                    reed_solomon.mat3x17[max_kept_parity * 17 + j],
                    reed_solomon.mat3x17[max_kept_parity * 17 + k],
                };
                var inv_buf: [8]u8 = undefined;
                const inv = reed_solomon.Ops.invert(2, 2, &mat, &inv_buf) catch @panic("Magically not invertible");
                result[result_idx] = inv[0..4].*;
            }
        }
    }
    break :blk result;
};

const trinary_inversions_3x17 = blk: {
    @setEvalBranchQuota(1_000_000);
    var result: [17 * 17 * 17][9]u8 = undefined;
    // _don't have_ this message bit
    for (0..17) |i| {
        // or this one
        for (0..17) |j| {
            // or this one
            for (0..17) |k| {
                if (i >= j or j >= k)
                    continue;
                const result_idx = i * 17 * 17 + j * 17 + k;
                var mat = [9]u8{
                    reed_solomon.mat3x17[0 * 17 + i],
                    reed_solomon.mat3x17[0 * 17 + j],
                    reed_solomon.mat3x17[0 * 17 + k],
                    reed_solomon.mat3x17[1 * 17 + i],
                    reed_solomon.mat3x17[1 * 17 + j],
                    reed_solomon.mat3x17[1 * 17 + k],
                    reed_solomon.mat3x17[2 * 17 + i],
                    reed_solomon.mat3x17[2 * 17 + j],
                    reed_solomon.mat3x17[2 * 17 + k],
                };
                var inv_buf: [18]u8 = undefined;
                const inv = reed_solomon.Ops.invert(3, 3, &mat, &inv_buf) catch @panic("Magically not invertible");
                result[result_idx] = inv[0..9].*;
            }
        }
    }
    break :blk result;
};
