# reed-solomon

Basic Zig RS(17, 3) encoding/decoding library

## Purpose

I've been wanting to understand Reed-Solomon encoding a bit more for awhile, so I wrote a lightly optimized AVX2 implementation. Encoding clocks in at 2.3GB/s on my (rather old) laptop.

Decoding seems less important. For a lot of purposes (like drive failures), you're likely to encode much more frequently than you decode, so I didn't do anything special to optimize it. However, under the hood it calls the same computational kernel as for encoding, so even with an inconvenient API and some extra internal memcopies you should expect (not benchmarked) decoding to be faster than encoding for 1-2 erasures and slower for 2-3. Erasures of parity stripes require an additional re-encode to fix, pushing overall throughput to ~2x worse.

## Installation

Install as you would for any other Zig project. I'm a bit short on time, so here's something of [an example](https://github.com/hmusgrave/zsmallnet?tab=readme-ov-file#installation).

## Examples

```zig
const reed_solomon = @import("reed_solomon"); // Or however you've configured your build.zig

// Or whatever else your data is, just so long as its length is a multiple
// of 32*17 and it's 32-byte aligned
const stripe_vec_count = 2;
var data = [_]@Vector(32, u8){@splat(1)} ** (17 * stripe_vec_count);
var parity_buffer: [3*stripe_vec_count]@Vector(32, u8) = undefined;

// This is just the parity_buffer (where we placed all parity bytes), split into
// 3 equal stripes
var parity_stripes = reed_solomon.encode.encode_3x17_avx2(stripe_vec_count, &data, &parity);

// Destroy some data just for fun -- here it's the 6th (out of 17), at
// index 5
@memset(data[stripe_vec_count*5..][0..stripe_vec_count], @splat(42));

// Let's destroy a parity stripe too
parity_stripes[2] = &.{};

// Now let's fix the message, allocating a temporary buffer the library
// uses under the hood for some copies and data movement
var scratch: [6*stripe_vec_count]@Vector(32, u8) = undefined;
reed_solomon.decode.decode_3x17_avx2(stripe_vec_count, &data, parity_stripes, &scratch, &.{5}, &.{2});

// Now that the data is fixed, let's fix that broken parity stripe
parity_stripes = reed_solomon.encode.encode_3x17_avx2(stripe_vec_count, &data, &parity);
```

## Status
Encoding and decoding work for RS(17, 3), and all permutations of missing data/parity stripes have been tested to correctly round-trip. I don't plan to do much with this project for awhile (maybe ever), so it'll stagnate at Zig 0.15 and probably never get proper IceLake galois field instructions ora nything fancy.
