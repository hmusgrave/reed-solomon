const std = @import("std");
pub const encode = @import("encode.zig");
pub const decode = @import("decode.zig");

test "erasure_decode_3x17_avx2 all permutations" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const n: usize = 5;
    const data = try allocator.alloc(@Vector(32, u8), n * 17);
    defer allocator.free(data);

    const parity = try allocator.alloc(@Vector(32, u8), n * 3);
    defer allocator.free(parity);

    const scratch = try allocator.alloc(@Vector(32, u8), 6 * n);
    defer allocator.free(scratch);

    const data_orig = try allocator.alloc(@Vector(32, u8), n * 17);
    defer allocator.free(data_orig);

    // Initialize with predictable data
    for (0..data_orig.len) |i| {
        var vec: @Vector(32, u8) = undefined;
        for (0..32) |j| {
            vec[j] = @intCast((i * 32 + j + 42) % 256);
        }
        data_orig[i] = vec;
    }

    // Test: 0 data missing
    @memcpy(data, data_orig);
    _ = encode.encode_3x17_avx2(n, data, parity);
    var parity_stripes = [3][]const @Vector(32, u8){
        parity[0..n],
        parity[n .. 2 * n],
        parity[2 * n ..],
    };
    try decode.erasure_decode_3x17_avx2(n, data, parity_stripes, scratch, &.{}, &.{});
    for (0..data.len) |i|
        try std.testing.expectEqual(data_orig[i], data[i]);

    // Test: 1 data missing, all 17 locations, all 7 parity combinations
    for (0..17) |d0| {
        for (0..7) |parity_mask| {
            @memcpy(data, data_orig);
            _ = encode.encode_3x17_avx2(n, data, parity);

            parity_stripes = [3][]const @Vector(32, u8){
                parity[0..n],
                parity[n .. 2 * n],
                parity[2 * n ..],
            };

            // Zero out missing data block
            for (0..n) |i| {
                data[d0 * n + i] = @splat(0);
            }

            // Determine which parity blocks are missing
            var parity_missing = std.ArrayList(usize).init(allocator);
            defer parity_missing.deinit();

            if (parity_mask & 1 == 0) try parity_missing.append(0);
            if (parity_mask & 2 == 0) try parity_missing.append(1);
            if (parity_mask & 4 == 0) try parity_missing.append(2);

            if (parity_missing.items.len == 3) continue; // Need at least one parity

            try decode.erasure_decode_3x17_avx2(n, data, parity_stripes, scratch, &.{d0}, parity_missing.items);

            for (0..data.len) |i|
                try std.testing.expectEqual(data_orig[i], data[i]);
        }
    }

    // Test: 2 data missing, all pairs, all 4 parity combinations
    for (0..17) |d0| {
        for (d0 + 1..17) |d1| {
            for (0..7) |parity_mask| {
                @memcpy(data, data_orig);
                _ = encode.encode_3x17_avx2(n, data, parity);

                parity_stripes = [3][]const @Vector(32, u8){
                    parity[0..n],
                    parity[n .. 2 * n],
                    parity[2 * n ..],
                };

                // Zero out missing data blocks
                for (0..n) |i| {
                    data[d0 * n + i] = @splat(0);
                    data[d1 * n + i] = @splat(0);
                }

                // Determine which parity blocks are missing
                var parity_missing = std.ArrayList(usize).init(allocator);
                defer parity_missing.deinit();

                if (parity_mask & 1 == 0) try parity_missing.append(0);
                if (parity_mask & 2 == 0) try parity_missing.append(1);
                if (parity_mask & 4 == 0) try parity_missing.append(2);

                if (parity_missing.items.len >= 2) continue; // Need at least two parity

                const data_missing = &[_]usize{ d0, d1 };
                try decode.erasure_decode_3x17_avx2(n, data, parity_stripes, scratch, data_missing, parity_missing.items);

                for (0..data.len) |i|
                    try std.testing.expectEqual(data_orig[i], data[i]);
            }
        }
    }

    // Test: 3 data missing, all triples, only 1 parity combination (all present)
    for (0..17) |d0| {
        for (d0 + 1..17) |d1| {
            for (d1 + 1..17) |d2| {
                @memcpy(data, data_orig);
                _ = encode.encode_3x17_avx2(n, data, parity);

                parity_stripes = [3][]const @Vector(32, u8){
                    parity[0..n],
                    parity[n .. 2 * n],
                    parity[2 * n ..],
                };

                // Zero out missing data blocks
                for (0..n) |i| {
                    data[d0 * n + i] = @splat(0);
                    data[d1 * n + i] = @splat(0);
                    data[d2 * n + i] = @splat(0);
                }

                const data_missing = &[_]usize{ d0, d1, d2 };
                try decode.erasure_decode_3x17_avx2(n, data, parity_stripes, scratch, data_missing, &.{});

                for (0..data.len) |i|
                    try std.testing.expectEqual(data_orig[i], data[i]);
            }
        }
    }
}
