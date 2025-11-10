const std = @import("std");

const matrix = @import("matrix.zig");
const gf256 = @import("gf256.zig");

fn inv(x: u8) u8 {
    return gf256.inv(x, .ub_on_zero);
}
fn id(x: usize) u8 {
    return @intCast(x);
}

pub const Ops = matrix.Ops(u8, 0, 1, inv, gf256.mul, gf256.add, gf256.sub, gf256.eq_zero);
pub const Init = matrix.Init(u8, 1, gf256.mul);

// Reed-Solomon transformation matrix. Rough structure is:
// 1. Construct normal vandermonde interpolation matrix.
// 2. Assume you'd prefer the message bytes to stay unchanged,
//    so invert the sub-block of size Message x Message, and
//    multiply the entire matrix by that inversion.
// 3. What remains is the tail of the original interpolation matrix,
//    since there's no need to physically compute matmul by the
//    identity. The tail computes parity bits.
//
// Returns row-major of shape (Parity, Message)
pub fn RSMat(comptime Parity: usize, comptime Message: usize) [Parity * Message]u8 {
    const N = Message + Parity;
    const K = Message;
    std.debug.assert(K > 0); // What's the point without a message to encode?
    std.debug.assert(K < N); // What's the point without some error correction?
    std.debug.assert(N <= 256); // Otherwise we need a bigger field than GF256

    var initial_data: [N * K]u8 = undefined;
    Init.vandermonde(N, K, &initial_data, id);

    var inverse_data: [K * K * 2]u8 = undefined;
    const inverse_mat = Ops.invert(K, K, (&initial_data)[0 .. K * K], &inverse_data) catch @panic("Huge programmer error somewhere; invertible matrix seemingly not invertible");

    var result: [Parity * K]u8 = undefined;
    Ops.matmul(N - K, K, K, (&initial_data)[K * K ..], inverse_mat, &result);

    var other_result: [Parity * K]u8 = undefined;
    Ops.matmul(N - K, K, K, &result, (&initial_data)[0 .. K * K], &other_result);
    return result;
}

// Direct output from reed_solomon.RSMat(3, 17) -- in-lining this
// in source rather than:
//   1. Comptime: Too many backward branches for matrix inversion
//   2. Build Shenanigans: Being readable for non-Zig programmers is a
//      priority
pub const mat3x17 = [_]u8{ 148, 148, 115, 115, 221, 221, 48, 48, 227, 227, 238, 238, 87, 87, 81, 81, 1, 215, 48, 215, 48, 104, 133, 104, 133, 116, 121, 116, 121, 236, 234, 236, 234, 1, 164, 67, 67, 164, 88, 181, 181, 88, 154, 151, 151, 154, 189, 187, 187, 189, 1 };
