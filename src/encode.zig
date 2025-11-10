const std = @import("std");
const reed_solomon = @import("reed-solomon.zig");
const gf256 = @import("gf256.zig");

// data, logically as row-major u8s: (17, n * 32)
// parity, logically as row-major u8s: (3, n * 32)
//
// Buffers are aligned as vectors for easy AVX2 work. We
// unpack parity into the three parity stripes for some
// tiny amount of caller convenience.
pub fn encode_3x17_avx2(n: usize, data: []const @Vector(32, u8), parity: []@Vector(32, u8)) [3][]const @Vector(32, u8) {
    std.debug.assert(n * 17 == data.len);
    std.debug.assert(n * 3 == parity.len);
    gf256.fixed_matmul_avx2(3, 17, n, &reed_solomon.mat3x17, data, parity);
    return [_][]const @Vector(32, u8){
        parity[0..n],
        parity[n .. 2 * n],
        parity[2 * n ..],
    };
}
