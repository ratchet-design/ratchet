// fastmesh/native/fm_tet.cpp - tetrahedra for the inside of closed triangle surfaces (C++17, Windows + Linux).
//
// The given points keep their numbers and places and the given triangles stay as they are. Steps, one header each:
//   fm_tet_pred.h    exact signs (orientation, in-sphere)
//   fm_tet_mesh.h    the mesh, Delaunay insertion, neighbourhoods
//   fm_tet_bnd.h     the given edges and triangles come into the mesh, the outside goes
//   fm_tet_par.h     blocks of the mesh that are worked on at the same time
//   fm_tet_refine.h  points for the inside, by the wanted size
//   fm_tet_curve.h   tets with bent edges
//   fm_tet_opt.h     better tets by swaps, moved points, new points and merged points
// Own code. The papers and books it is written from are named at the head of each file.
// Build with -ffp-contract=off: the exact signs need every rounding where the code has it.

#include "fm_export.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <thread>
#include <vector>
#include "fm_simd.h"

#ifdef _WIN32
#define FM_API __declspec(dllexport)
#else
#define FM_API __attribute__((visibility("default")))
#endif

namespace {
#include "fm_tet_pred.h"
#include "fm_tet_mesh.h"
#include "fm_tet_par.h"
#include "fm_tet_bnd.h"
#include "fm_tet_refine.h"
#include "fm_tet_curve.h"
#include "fm_tet_opt.h"
#include "fm_tet_run.h"

struct Result {
    int code = 0;
    char msg[400] = "";
    double at[3] = {0, 0, 0};
    Buf<double> X;             // new points only
    Buf<int32_t> C, B;         // corners and body of every tet
    std::vector<int32_t> E;    // edges with a middle node that do not fit
};

// Mean length of the triangle sides at every point.
void side_lengths(int32_t n, const double* P, int32_t nt, const int32_t* T, double* h) {
    std::vector<int32_t> k(n, 0);
    std::fill(h, h + n, 0.0);
    for (int32_t t = 0; t < nt; ++t) for (int e = 0; e < 3; ++e) {
        const int32_t a = T[3 * t + e], b = T[3 * t + (e + 1) % 3];
        double l = 0;
        for (int d = 0; d < 3; ++d) l += (P[3 * a + d] - P[3 * b + d]) * (P[3 * a + d] - P[3 * b + d]);
        l = sqrt(l);
        h[a] += l; h[b] += l; ++k[a]; ++k[b];
    }
    for (int32_t a = 0; a < n; ++a) h[a] /= std::max(k[a], 1);
}

void mesh(Result& R, int32_t n, const double* P, int32_t nt, const int32_t* T, const int32_t* shell, const double* h, double hmax, const Field* field, int32_t ne, const int32_t* E, const double* M, int threads) {
    if (n < 4 || nt < 4) throw fail(F_INPUT, nullptr, "the surface has %d points and %d triangles", n, nt);
    for (int64_t i = 0; i < 3 * int64_t(n); ++i) if (!std::isfinite(P[i])) throw fail(F_INPUT, nullptr, "point %d has a coordinate that is not a number", int32_t(i / 3));
    Mesh m;
    Work w;
    Pool pool(threads);
    Buf<int32_t> same;
    std::vector<uint8_t> used(n, 0);
    std::vector<int32_t> tri(T, T + 3 * size_t(nt)), sh(nt, 0);
    for (int32_t v : tri) { if (v < 0 || v >= n) throw fail(F_INPUT, nullptr, "a triangle names point %d, but there are %d points", v, n); used[v] = 1; }
    if (shell) {  // the triangles of a shell go next to each other
        std::vector<int32_t> o(nt);
        std::iota(o.begin(), o.end(), 0);
        for (int32_t t = 0; t < nt; ++t) if (shell[t] < 0) throw fail(F_INPUT, nullptr, "triangle %d has the shell number %d", t, shell[t]);
        std::stable_sort(o.begin(), o.end(), [&](int32_t a, int32_t b) { return shell[a] < shell[b]; });
        for (int32_t t = 0; t < nt; ++t) { sh[t] = shell[o[t]]; memcpy(&tri[3 * size_t(t)], T + 3 * size_t(o[t]), 3 * sizeof(int32_t)); }
    }
    std::vector<double> side;
    if (!h) { side.resize(n); side_lengths(n, P, nt, T, side.data()); h = side.data(); }
    m.x.reserve(12 * size_t(n) + 16);
    m.x.resize(4 * size_t(n));
    m.vt.fill(n, -1);
    for (int32_t a = 0; a < n; ++a) { for (int d = 0; d < 3; ++d) m.x[4 * size_t(a) + d] = P[3 * size_t(a) + d]; m.x[4 * size_t(a) + 3] = h[a]; }
    const bool large = n >= 5000;
    delaunay(m, w, n, used.data(), same, nt, large ? tri.data() : nullptr);
    std::vector<int32_t> mapped(tri.size());  // tri with the points that coincide joined; tri itself keeps the given numbers for the retry
    Surface s;
    s.n = n; s.nt = nt; s.T = mapped.data(); s.shell = sh.data();
    auto index = [&] { for (size_t i = 0; i < tri.size(); ++i) mapped[i] = same[tri[i]]; index_surface(s, m, w); };
    index();
    std::unique_ptr<Recover> r(new Recover(m, w, s, pool));
    try { r->run(); } catch (const Fail&) {  // a free point can stand on a triangle when the wanted sizes do not go with the triangles
        if (!large) throw;
        delaunay(m, w, n, used.data(), same);
        index();
        r.reset(new Recover(m, w, s, pool));
        r->run();
    }
    Refine f(m, w);
    if (hmax > 0) f.hmax = hmax;
    f.field = field;
    Optimize o(m, w, n + 4);
    inside(f, o, pool);
    if (ne) {
        Bend b(s);
        b.open(ne, E, M, same, m);
        o.straighten(b, 8);
        // Edges that still leave a tet with a determinant that may not be positive become straight, until all are valid.
        for (bool any = true; any;) {
            any = false;
            for (size_t t = 0; t < m.t.n; ++t) {
                if (m.fl[t] & DEAD) continue;
                const int32_t* v = m.t[t].v;
                const double *D[4][4], *Q[4] = {m.pt(v[0]), m.pt(v[1]), m.pt(v[2]), m.pt(v[3])};
                if (b.on[v[0]] + b.on[v[1]] + b.on[v[2]] + b.on[v[3]] < 2 || !b.edges(v, D) || Bend::least(Q, D) > 0) continue;
                for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 4; ++j) if (D[i][j]) b.o[D[i][j] - b.o.p + 3] = -1;
                any = true;
            }
            for (size_t e = 3; e < b.o.n; e += 4) if (b.o[e] < 0) b.o[e] = 0, b.o[e - 1] = 1e300;
        }
        for (int32_t i = 0; i < ne; ++i) { const int32_t e = s.edge(same[E[2 * i]], same[E[2 * i + 1]]); if (e >= 0 && b.o[4 * size_t(e) + 2] == 1e300) R.E.push_back(i); }
    }
    if (sh[nt - 1] > 0) r->regions(); else r->body.fill(m.t.n, 0);
    // Given points keep their numbers, new ones follow.
    std::vector<int32_t> id(m.vt.n, -1);
    std::iota(id.begin(), id.begin() + n, 0);
    int32_t next = n;
    for (size_t v = n; v < m.vt.n; ++v) if (m.vt[v] >= 0) id[v] = next++;
    R.X.resize(3 * size_t(next - n));
    for (size_t v = n; v < m.vt.n; ++v) if (id[v] >= 0) for (int k = 0; k < 3; ++k) R.X[3 * size_t(id[v] - n) + k] = m.pt(int32_t(v))[k];
    std::vector<size_t> from(r->parts() + 1, 0);
    r->split([&](int c, int32_t a, int32_t e) { for (int32_t t = a; t < e; ++t) from[c + 1] += !(m.fl[t] & DEAD); });
    std::partial_sum(from.begin(), from.end(), from.begin());
    R.C.resize(4 * from.back());
    R.B.resize(from.back());
    r->split([&](int c, int32_t a, int32_t e) {
        size_t i = from[c];
        for (int32_t t = a; t < e; ++t) {
            if (m.fl[t] & DEAD) continue;
            for (int k = 0; k < 4; ++k) R.C[4 * i + k] = id[m.t[t].v[k]];
            R.B[i++] = r->body[t];
        }
    });
}
}  // namespace

extern "C" {

FM_LAST_ERROR_EXPORT
// Meshes the inside of the closed surface T (nt triangles, outward) over the n points P. Optional, null when absent: shell,
// a body number per triangle; h, the wanted size per point (else the mean side length there); field, sizes for the inside on
// a regular grid of gn points from glo with step gd, x fastest; ne edges E of the surface with the places M of their middle
// nodes. hmax caps the size inside when positive. The result is the same for every number of threads; 0 takes half of those
// that the PC has. Release the result with fm_tet_free. fm_tet_info fills {error code, number
// of new points, tets, edges whose middle node leaves a tet that may turn over} and the error text and its place.
FM_API void* fm_tet_run(int32_t n, const double* P, int32_t nt, const int32_t* T, const int32_t* shell, const double* h, double hmax,
                        const double* field, const double* glo, double gd, const int32_t* gn, int32_t ne, const int32_t* E, const double* M, int32_t threads) {
    FM_TRY
    Result* R = new Result;
    try {
        Field g;
        if (field) {
            if (!glo || !gn) throw fail(F_INPUT, nullptr, "the grid of sizes has no corner or no numbers of points");
            for (int k = 0; k < 3; ++k) if (gn[k] <= 0 || !std::isfinite(glo[k])) throw fail(F_INPUT, nullptr, "the grid of sizes has %d points from %g along axis %d", gn[k], glo[k], k);
            if (!(gd > 0) || !std::isfinite(gd)) throw fail(F_INPUT, nullptr, "the grid of sizes has the step %g", gd);
            g.v = field; g.d = gd; for (int k = 0; k < 3; ++k) { g.lo[k] = glo[k]; g.n[k] = gn[k]; }
        }
        mesh(*R, n, P, nt, T, shell, h, hmax, field ? &g : nullptr, ne, E, M, threads > 0 ? threads : std::max(1, int(std::thread::hardware_concurrency()) / 2));
    } catch (const Fail& f) {
        R->code = f.code;
        memcpy(R->msg, f.msg, sizeof R->msg);
        memcpy(R->at, f.at, sizeof R->at);
    } catch (const std::bad_alloc&) {
        R->code = F_INTERNAL;
        snprintf(R->msg, sizeof R->msg, "out of memory");
    }
    return R;
    FM_CATCH(nullptr)
}
FM_API const char* fm_tet_info(const void* r, int64_t* count, double* at) {
    FM_TRY
    const Result& R = *(const Result*)r;
    count[0] = R.code; count[1] = int64_t(R.X.n / 3); count[2] = int64_t(R.B.n); count[3] = int64_t(R.E.size());
    memcpy(at, R.at, sizeof R.at);
    return R.msg;
    FM_CATCH(nullptr)
}
FM_API void fm_tet_get(const void* r, double* X, int32_t* C, int32_t* body, int32_t* bad) {
    FM_TRY
    const Result& R = *(const Result*)r;
    std::copy(R.X.p, R.X.p + R.X.n, X);
    std::copy(R.C.p, R.C.p + R.C.n, C);
    std::copy(R.B.p, R.B.p + R.B.n, body);
    std::copy(R.E.begin(), R.E.end(), bad);
    FM_CATCH()
}
FM_API void fm_tet_free(void* r) { FM_TRY delete (Result*)r; FM_CATCH() }
}
