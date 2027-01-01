// Linear buckling (fastsolve/src/buckle.cpp) on an OpenCL GPU, and the geometric stiffness as a kernel of its own for whoever else has
// a preload (the frequencies of a loaded part: BlockOp of solve_pencil()). Runs on the context and the queue of ocl_modal.hpp.
#pragma once
#include "../src/buckle_dev.hpp"
#include <memory>

namespace fs {

// K_G(sigma) times blocks of vectors. Kernels: kernels/tet10_kg.cl. The elements are packed into clusters of 64 of its own, so it needs
// nothing but a mesh and the tensors. Throws BuckleDevError where the device fails.
class OclKg {
public:
    struct Mesh {
        int n_nodes = 0, n_elems = 0;
        int corners = 10;                         // nodes of an element: 10, or 4 for the coarse mesh
        const int *tets = nullptr;                // `corners` an element
        const double *X = nullptr;                // 3 a node; only the order of the elements in memory follows from it
        const double *M = nullptr;                // KgOp::M_elem (24 an element) or KgOp::Mbar (6 an element, always +K_G)
        const char *fixed = nullptr;              // 3 a node, or null: nothing is held
        const PressureTerm *pressure = nullptr;   // its stiffness is added; or null
    };
    // fast: calculates and writes in float32. K_G sees only differences, which are formed in the kind of number of the vectors, so with
    // float64 vectors about seven digits of the result are right. Otherwise all in float64.
    OclKg(const Mesh &mesh, bool fast);
    ~OclKg();
    int rows() const;     // 3 n_nodes
    size_t bytes() const; // on the device
    // Y(:, c0 .. c0 + nc) = factor * (K_G + pressure) V(:, c0 .. c0 + nc), and 0 in the held rows. V, Y: cl_mem, row by row,
    // V[i * ld + c]; one vector: ld = 1. Y holds float32 if fast; V holds float64, or float32 with v32 (fast only). Returns at once.
    void apply(void *V, bool v32, void *Y, int ld, int c0, int nc, double factor) const;
    // From and to the memory of the host; waits
    void apply_host(int nv, const Vec *X, Vec *Y, double factor = 1.0) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

} // namespace fs
