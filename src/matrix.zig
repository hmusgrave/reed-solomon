const std = @import("std");

pub fn Ops(
    T: type,
    zero: T,
    one: T,
    inv: fn (T) T,
    mul: fn (T, T) T,
    add: fn (T, T) T,
    sub: fn (T, T) T,
    eq_zero: fn (T) bool,
) type {
    return struct {
        // Matrix inverse, uses large scratch space and returns
        // the first half of it as a row-major matrix
        //
        // data: (n, n)
        // out: (n, n*2)
        //   -> (n, n)
        pub fn invert(rows: usize, cols: usize, data: []const T, out: []T) ![]T {
            std.debug.assert(rows == cols);
            std.debug.assert(out.len == data.len * 2);
            std.debug.assert(rows * cols == data.len);

            // eye on the right
            @memset(out, zero);
            for (0..rows) |i|
                out[i * cols * 2 + cols + i] = one;

            // data on the left
            for (0..rows) |i| {
                for (0..cols) |j|
                    out[i * cols * 2 + j] = data[i * cols + j];
            }
            // eye on the left, inverse on the right
            try GaussJordan(T, inv, mul, sub, eq_zero).gauss_jordan(rows, cols * 2, out);

            // copy backwards, filling out first half of `out`, not overwriting
            // dangerously since we're writing less data than we're reading
            // and since we're processing in order
            for (0..rows) |i| {
                for (0..cols) |j| {
                    const is_left = (i & 1) == 0;
                    const row = i / 2;
                    const col_offset = if (is_left) 0 else cols;
                    out[row * cols * 2 + col_offset + j] = out[i * cols * 2 + cols + j];
                }
            }

            return out[0 .. rows * cols];
        }

        // naive, row-major matmul:
        //   out[i,j] = inner_product(left_row[i], right_col[j])
        pub fn matmul(out_rows: usize, join: usize, out_cols: usize, left: []const T, right: []const T, out: []T) void {
            std.debug.assert(left.len == out_rows * join);
            std.debug.assert(right.len == join * out_cols);
            std.debug.assert(out.len == out_rows * out_cols);
            for (0..out_rows) |i| {
                for (0..out_cols) |j| {
                    var total = zero;
                    for (0..join) |k|
                        total = add(total, mul(left[i * join + k], right[k * out_cols + j]));
                    out[i * out_cols + j] = total;
                }
            }
        }
    };
}

pub fn Init(
    T: type,
    one: T,
    mul: fn (T, T) T,
) type {
    return struct {
        pub fn vandermonde(rows: usize, cols: usize, data: []T, base_el: fn (usize) T) void {
            for (0..rows) |row_index| {
                const row = data[row_index * cols ..][0..cols];
                row[0] = one;
                for (1..cols) |col_index|
                    row[col_index] = mul(base_el(row_index), row[col_index - 1]);
            }
        }
    };
}

// Basic row-major gauss-jordan implementation over
// arbitrary fields
pub fn GaussJordan(
    T: type,
    inv: fn (T) T,
    mul: fn (T, T) T,
    sub: fn (T, T) T,
    eq_zero: fn (T) bool,
) type {
    return struct {
        // Mildly simplified gauss-jordan elimination, assuming the left part
        // of the matrix is invertible (and returning an error if not)
        pub fn gauss_jordan(rows: usize, cols: usize, data: []T) !void {
            for (0..rows) |i|
                try gauss_step(i, rows, cols, data);
        }

        // Searching all rows with at least `col` leading zeroes, find a row
        // with exactly `col` leading zeroes
        fn find_pivot(col: usize, rows: usize, cols: usize, data: []const T) !usize {
            for (col..rows) |row| {
                // NOTE: This is already a dumb scalar implementation I
                // only intend to run at comptime, but if you expand it
                // to floats or whatnot then you probably want to at least
                // choose the biggest pivot element for a little extra
                // numerical stability
                if (!eq_zero(data[index(row, col, cols)]))
                    return row;
            }
            return error.MissingPivot;
        }

        // Swap rows `row0` and `row1`
        fn swap_pivot(row0: usize, row1: usize, cols: usize, data: []T) void {
            for (row_at(row0, cols, data), row_at(row1, cols, data)) |*a, *b| {
                const tmp = a.*;
                a.* = b.*;
                b.* = tmp;
            }
        }

        // Divide pivot row by its leading non-zero value
        fn normalize_pivot(row: usize, cols: usize, data: []T) void {
            const pivot_row = row_at(row, cols, data);
            const pivot = pivot_row[row];
            const scalar = inv(pivot);
            for (pivot_row[row..]) |*x|
                x.* = mul(x.*, scalar);
        }

        // Given a normalized pivot at row/col `pivot` with exactly `pivot` leading
        // zeroes, use elementary row operations to zero out all elements at
        // (*, pivot), leaving those rows' leading zeroes and one intact.
        fn clear_pivot_col(pivot: usize, rows: usize, cols: usize, data: []T) void {
            for (0..pivot) |row|
                clear_pivot_row_col(pivot, row, cols, data);
            for (pivot + 1..rows) |row|
                clear_pivot_row_col(pivot, row, cols, data);
        }

        // Given a normalized pivot at row/col `pivot` with exactly `pivot` leading
        // zeroes, use elementary row operations to zero out the value at (row, pivot),
        // leaving that row's leading zeroes and one intact.
        fn clear_pivot_row_col(pivot: usize, row: usize, cols: usize, data: []T) void {
            std.debug.assert(pivot != row);
            const factor = data[index(row, pivot, cols)];
            for (pivot..cols) |col| {
                const prev = &row_at(row, cols, data)[col];
                prev.* = sub(prev.*, mul(factor, data[index(pivot, col, cols)]));
            }
        }

        // Process row/column `col`, assuming `col` rows have already been
        // processed, finding a pivot row and zeroing the rest of the
        // column using it
        fn gauss_step(col: usize, rows: usize, cols: usize, data: []T) !void {
            const pivot = try find_pivot(col, rows, cols, data);
            if (pivot != col)
                swap_pivot(col, pivot, cols, data);
            normalize_pivot(col, cols, data);
            clear_pivot_col(col, rows, cols, data);
        }

        // translate matrix row coord to row-major data slice
        fn row_at(row: usize, cols: usize, data: []T) []T {
            return data[row * cols ..][0..cols];
        }

        // translate matrix coords to row-major data coords
        fn index(row: usize, col: usize, cols: usize) usize {
            return row * cols + col;
        }
    };
}
