// What a direct solution will cost, to weigh against the iteration in its place: wall time in seconds, from
// counts alone, so that the choice is the same in every run and on every computer.
#pragma once
#include <cstddef>

namespace fs {

struct DirectRates { // wall time with 3 threads on a cloud machine with 4 cores; four parts of 16 to 66 Gflop, totals within 4 %
    double flops = 70e9;     // operations a second of the factorization in double
    double fill = 6.5e-9;    // seconds for an entry of L in the factorization, beside its operations
    double element = 24e-6;  // seconds for the pattern, the order and the matrices (stiffness and mass or stress) of a 10-node element
    double entry = 0.09e-9;  // seconds for an entry of L in the solves for one column
    double unknown = 45e-9;  // seconds for an unknown and a column in the rest of a Lanczos step (mass, orthogonalization)
    double order = 0;        // seconds for an unknown in the analysis, where it is a term of its own and not in `element`
};

// The modes of a loaded part with one factor of the unloaded stiffness: refined static steps, then block Davidson, whose
// products with the loaded stiffness and the mass go through the elements. Same machine and threads; three parts of 141,000 to
// 149,000 unknowns with 25, 26 and 122 Gflop, totals without the analysis within 10 % (0.72, 0.76 and 1.78 s). The columns
// count the static steps in.
inline DirectRates loaded_rates()
{
    DirectRates r;
    r.flops = 134e9;
    r.fill = 4.4e-9;
    r.element = 1.5e-6;
    r.entry = 0.08e-9;
    r.unknown = 38e-9;
    r.order = 0.9e-6; // graph, order and symbolic factorization
    return r;
}

// n unknowns, flops of the factorization, entries of L, 10-node elements, columns solved in all.
// Without the time of the analysis (`order`).
inline double direct_cost(int n, double flops, double nnz_L, int elements, double columns_solved, const DirectRates &r = {})
{
    return flops / r.flops + r.fill * nnz_L + r.element * elements + columns_solved * (r.entry * nnz_L + r.unknown * n);
}

// A lower bound that needs no analysis of the pattern: no operations, and 100 entries of L for an unknown (solids have 280 to 640)
inline double direct_floor(int n, int elements, double columns_solved, const DirectRates &r = {})
{
    return direct_cost(n, 0.0, 100.0 * n, elements, columns_solved, r);
}

} // namespace fs
