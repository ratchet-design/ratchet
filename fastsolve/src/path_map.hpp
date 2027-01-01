// Transfer of a solved path (displacements per increment, file format FSPATH01) from a coarse tet mesh to a finer one.
// Body by body, straight-sided search, the coarse element's own shape functions, nodes
// outside the coarse mesh take the clamped point of the best of the 48 elements with the nearest centroids.
// Needs only the C++17 standard library and OpenMP.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pathmap {

struct MeshView {              // nodes and elements count from 0; 4 or 10 nodes per element, ccx order
    const double* xyz = nullptr;
    int64_t n_nodes = 0;
    const int32_t* tets = nullptr;
    int64_t n_elems = 0;
    int npe = 10;
    const int* place = nullptr;  // place of a node in the deck: pairs the nodes without element of both meshes; null: as they are
};

void* raw_memory(size_t bytes);  // large blocks on huge pages where the system has them
void raw_free(void* p);

template <class T> struct Buf { // memory that is not written before the threads use it
    struct Free { void operator()(T* q) const { raw_free(q); } };
    std::unique_ptr<T[], Free> p;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t k) : p(static_cast<T*>(raw_memory(k * sizeof(T)))), n(k) {}
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
    T* data() { return p.get(); }
    const T* data() const { return p.get(); }
};

struct Weights {               // per fine node: coarse element and barycentric coordinates
    int64_t n_coarse = 0, n_elems = 0;
    int npe = 10;
    Buf<int32_t> elem;         // -1 - c: a node without element, takes the value of coarse node c
    Buf<double> lam;           // 4 per node
    int64_t n_fine() const { return int64_t(elem.n); }
};

struct Stats {                 // seconds and counts of one transfer
    double bodies = 0, grid = 0, corners = 0, mids = 0, outside = 0, read = 0, apply = 0;
    int64_t n_corners = 0, n_mids = 0, n_mid_first = 0, n_outside = 0;
};

struct Path {                  // u is stored node by node: u[node * stride + 3 * inc + dof], stride = 3 * n_inc rounded up to 4
    int32_t n_nodes = 0, n_steps = 0, has_contact = 0, has_plastic = 0;
    int64_t n_inc = 0;
    int stride = 0;
    std::vector<char> info;    // 84 bytes per increment, passed on unread
    Buf<double> u;
};

// threads = 0: all that OpenMP offers. Errors are thrown as std::runtime_error.
Weights build_weights(const MeshView& coarse, const MeshView& fine, int threads = 0, Stats* st = nullptr);

Path read_path(const std::string& file, int threads = 0);
// A path that is in memory already: per increment 84 bytes of info and the 3 displacements of every node.
Path pack_path(const std::vector<char>& info, const std::vector<const double*>& u, int64_t n_nodes, int threads = 0);
// Values at the fine nodes, increment by increment: out[(inc * n_fine + node) * 3 + dof]. held: n_fine * 3 flags, may be null.
void apply(const Weights& w, const MeshView& coarse, const Path& p, const uint8_t* held, double* out, int threads = 0);

}  // namespace pathmap
