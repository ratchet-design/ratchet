// Gauss-point pieces of the 10-node tetrahedron that the contributors of the general solver share: gradients, strains,
// nodal forces, 3 x 3 stiffness blocks, and a threaded loop over a set of elements. Total Lagrangian: F = I + H,
// H = du/dX, second Piola-Kirchhoff stress S and Green strain E in the order xx yy zz xy yz zx (engineering shear
// strain). K. J. Bathe, "Finite Element Procedures", 2nd ed., 6.3.
#pragma once
#include "fastsolve.hpp"
#include "nonlinear.hpp"
#include "spin.hpp"
#include "tet10_kernel.h"

#include <algorithm>
#include <functional>
#include <omp.h>
#include <vector>

namespace fs {
namespace gp {

constexpr int VI[6] = {0, 1, 2, 0, 1, 2}, VJ[6] = {0, 1, 2, 1, 2, 0};
constexpr int UP[6][6] = {{0, 1, 2, 3, 4, 5}, {1, 6, 7, 8, 9, 10}, {2, 7, 11, 12, 13, 14}, // upper triangle, by rows
                          {3, 8, 12, 15, 16, 17}, {4, 9, 13, 16, 18, 19}, {5, 10, 14, 17, 19, 20}};

inline int mat_of(const Model &m, int e) { return m.single_material ? 0 : m.elem_mat[(size_t)e]; }

template <class T> inline void grads(const double *dN, const double *ji, T G[30])
{
    for (int a = 0; a < 10; a++)
        for (int i = 0; i < 3; i++)
            G[3 * a + i] = (T)(dN[3 * a] * ji[i] + dN[3 * a + 1] * ji[3 + i] + dN[3 * a + 2] * ji[6 + i]);
}

inline double det3(const double F[9])
{
    return F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) + F[2] * (F[3] * F[7] - F[4] * F[6]);
}

// H = du/dX of the nodal values x (stride values per node)
template <class T> inline void disp_grad(const T G[30], const int *c, const T *x, int stride, T H[9])
{
    for (int i = 0; i < 9; i++) H[i] = 0;
    for (int a = 0; a < 10; a++) {
        const T *u = x + (size_t)stride * (size_t)c[a];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) H[3 * i + j] += u[i] * G[3 * a + j];
    }
}

template <class T> inline void small_strain(const T H[9], T e[6])
{
    e[0] = H[0]; e[1] = H[4]; e[2] = H[8]; e[3] = H[1] + H[3]; e[4] = H[5] + H[7]; e[5] = H[2] + H[6];
}

// Change of the Green strain with dF = H: sym(F' H)
template <class T> inline void green_change(const T F[9], const T H[9], T e[6])
{
    T A[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) A[3 * i + j] = F[i] * H[j] + F[3 + i] * H[3 + j] + F[6 + i] * H[6 + j];
    small_strain(A, e);
}

template <class T> inline void mul_sym(const float *d, const T e[6], T s[6])
{
    for (int r = 0; r < 6; r++) {
        T v = 0;
        for (int c = 0; c < 6; c++) v += (T)d[UP[r][c]] * e[c];
        s[r] = v;
    }
}

// f += w B' s with the small-strain B
template <class T> inline void add_force(const T G[30], T w, const T s[6], T f[30])
{
    for (int a = 0; a < 10; a++) {
        const T gx = w * G[3 * a], gy = w * G[3 * a + 1], gz = w * G[3 * a + 2];
        f[3 * a] += s[0] * gx + s[3] * gy + s[5] * gz;
        f[3 * a + 1] += s[3] * gx + s[1] * gy + s[4] * gz;
        f[3 * a + 2] += s[5] * gx + s[4] * gy + s[2] * gz;
    }
}

// P += A S, S symmetric in Voigt order
template <class T> inline void add_AS(const T A[9], const T s[6], T P[9])
{
    for (int i = 0; i < 3; i++) {
        const T *a = A + 3 * i;
        P[3 * i] += a[0] * s[0] + a[1] * s[3] + a[2] * s[5];
        P[3 * i + 1] += a[0] * s[3] + a[1] * s[1] + a[2] * s[4];
        P[3 * i + 2] += a[0] * s[5] + a[1] * s[4] + a[2] * s[2];
    }
}

// f += w P grad N, P the first Piola-Kirchhoff stress
template <class T> inline void add_force_P(const T G[30], T w, const T P[9], T f[30])
{
    for (int a = 0; a < 10; a++)
        for (int i = 0; i < 3; i++) f[3 * a + i] += w * (P[3 * i] * G[3 * a] + P[3 * i + 1] * G[3 * a + 1] + P[3 * i + 2] * G[3 * a + 2]);
}

// K += w (Ba' D Bb + ga' S gb I) of two shape function gradients. F or s null: small strain.
inline void add_block3(const float *d, const double *F, const double *s, const double *ga, const double *gb, double w, double K[9])
{
    double Ba[3][6], Bb[3][6];
    auto B = [F](const double *g, double B[3][6]) {
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 6; k++) {
                const double p = F ? F[3 * i + VI[k]] : (double)(VI[k] == i), q = F ? F[3 * i + VJ[k]] : (double)(VJ[k] == i);
                B[i][k] = k < 3 ? p * g[k] : p * g[VJ[k]] + q * g[VI[k]];
            }
    };
    B(ga, Ba);
    B(gb, Bb);
    double geo = 0.0;
    if (s) geo = ga[0] * (s[0] * gb[0] + s[3] * gb[1] + s[5] * gb[2]) + ga[1] * (s[3] * gb[0] + s[1] * gb[1] + s[4] * gb[2]) +
                 ga[2] * (s[5] * gb[0] + s[4] * gb[1] + s[2] * gb[2]);
    for (int j = 0; j < 3; j++) {
        double t[6];
        mul_sym(d, Bb[j], t);
        for (int i = 0; i < 3; i++) {
            double v = i == j ? geo : 0.0;
            for (int k = 0; k < 6; k++) v += Ba[i][k] * t[k];
            K[3 * i + j] += w * v;
        }
    }
}

// ke += w (B' D B + G' S G I), the 30 x 30 element matrix by rows. F or s null: small strain.
inline void add_ke(const float *d, const double *F, const double *s, const double G[30], double w, double *ke)
{
    double B[6][30], DB[6][30];
    for (int k = 0; k < 6; k++)
        for (int i = 0; i < 3; i++) {
            const double p = F ? F[3 * i + VI[k]] : (double)(VI[k] == i), q = F ? F[3 * i + VJ[k]] : (double)(VJ[k] == i);
            for (int a = 0; a < 10; a++) B[k][3 * a + i] = k < 3 ? p * G[3 * a + k] : p * G[3 * a + VJ[k]] + q * G[3 * a + VI[k]];
        }
    for (int k = 0; k < 6; k++) {
        for (int c = 0; c < 30; c++) DB[k][c] = 0.0;
        for (int l = 0; l < 6; l++) {
            const double v = w * (double)d[UP[k][l]];
            for (int c = 0; c < 30; c++) DB[k][c] += v * B[l][c];
        }
    }
    for (int r = 0; r < 30; r++)
        for (int k = 0; k < 6; k++) {
            const double v = B[k][r];
            for (int c = 0; c < 30; c++) ke[30 * r + c] += v * DB[k][c];
        }
    if (!s) return;
    for (int a = 0; a < 10; a++) {
        const double *g = G + 3 * a;
        const double x = w * (s[0] * g[0] + s[3] * g[1] + s[5] * g[2]), y = w * (s[3] * g[0] + s[1] * g[1] + s[4] * g[2]),
                     z = w * (s[5] * g[0] + s[4] * g[1] + s[2] * g[2]);
        for (int b = 0; b < 10; b++) {
            const double v = x * G[3 * b] + y * G[3 * b + 1] + z * G[3 * b + 2];
            for (int i = 0; i < 3; i++) ke[30 * (3 * a + i) + 3 * b + i] += v;
        }
    }
}

// Corner gradients of the 4-node tetrahedron on the inverse Jacobian of a Gauss point
inline void grads4(const double *ji, double G[12])
{
    static const double DL[12] = {-1, -1, -1, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int a = 0; a < 4; a++)
        for (int k = 0; k < 3; k++) G[3 * a + k] = DL[3 * a] * ji[k] + DL[3 * a + 1] * ji[3 + k] + DL[3 * a + 2] * ji[6 + k];
}

// Adds the 16 blocks of a coarse element. A node of a rigid body moves with its reference and rotation node:
// u = u_ref + theta x r.
inline void add_coarse(const Model &mc, const int *c, const double K[16][9], const std::function<void(int, int, const double *)> &add_block)
{
    struct Part { int q; double A[9]; } P[4][2];
    int np[4];
    for (int a = 0; a < 4; a++) {
        const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        np[a] = 1;
        std::copy(I, I + 9, P[a][0].A);
        P[a][0].q = mc.qn[(size_t)c[a]];
        if (P[a][0].q >= 0) continue;
        const auto &s = mc.slaves[(size_t)mc.slave_of[(size_t)c[a]]];
        const double A[9] = {0, s.r[2], -s.r[1], -s.r[2], 0, s.r[0], s.r[1], -s.r[0], 0};
        np[a] = 2;
        P[a][0].q = s.ref_q;
        P[a][1].q = s.rot_q;
        std::copy(A, A + 9, P[a][1].A);
    }
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++)
            for (int x = 0; x < np[a]; x++)
                for (int y = 0; y < np[b]; y++) {
                    if (np[a] == 1 && np[b] == 1) { add_block(P[a][0].q, P[b][0].q, K[4 * a + b]); continue; }
                    double T[9], R[9];
                    const double *k = K[4 * a + b], *A = P[a][x].A, *B = P[b][y].A;
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) T[3 * i + j] = k[3 * i] * B[j] + k[3 * i + 1] * B[3 + j] + k[3 * i + 2] * B[6 + j];
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) R[3 * i + j] = A[i] * T[j] + A[3 + i] * T[3 + j] + A[6 + i] * T[6 + j];
                    add_block(P[a][x].q, P[b][y].q, R);
                }
}

// Threaded loop over the elements els: every thread owns a range of nodes and visits each element with a node in it.
struct ElemLoop {
    int nt = 1, n_nodes = 0;
    std::vector<int> lo;                   // node range of each thread
    std::vector<std::vector<int>> in, bd;  // indices into els: all nodes in the range, some nodes in it

    void build(const Model &m, const std::vector<int> &els)
    {
        n_nodes = m.n_nodes;
        nt = (els.size() < 512) ? 1 : std::max(1, fsspin::threads());
        std::vector<int> inc((size_t)m.n_nodes, 0);
        for (int e : els) for (int a = 0; a < 10; a++) inc[(size_t)m.tets[10 * (size_t)e + a]]++;
        lo.assign((size_t)nt + 1, m.n_nodes);
        lo[0] = 0;
        long long run = 0, total = 10LL * (long long)els.size();
        for (int k = 0, t = 1; k < m.n_nodes; k++) {
            run += inc[(size_t)k];
            while (t < nt && run >= total * t / nt) lo[(size_t)t++] = k + 1;
        }
        in.assign((size_t)nt, {});
        bd.assign((size_t)nt, {});
        for (size_t i = 0; i < els.size(); i++) {
            const int *c = &m.tets[10 * (size_t)els[i]];
            const int a = *std::min_element(c, c + 10), b = *std::max_element(c, c + 10);
            for (int t = 0; t < nt; t++) {
                if (a >= lo[(size_t)t] && b < lo[(size_t)t + 1]) in[(size_t)t].push_back((int)i);
                else if (std::any_of(c, c + 10, [&](int k) { return k >= lo[(size_t)t] && k < lo[(size_t)t + 1]; })) bd[(size_t)t].push_back((int)i);
            }
        }
    }
    // fn(i, a, b) for the elements els[i] of every thread; it may write only to nodes a..b-1
    template <class F> void each(const F &fn) const
    {
        auto part = [&](int t) {
            for (int i : in[(size_t)t]) fn(i, 0, n_nodes);
            for (int i : bd[(size_t)t]) fn(i, lo[(size_t)t], lo[(size_t)t + 1]);
        };
        fsspin::pfor(nt, part);
    }
};

template <class T> inline void scatter(const int *c, int lo, int hi, const T f[30], int stride, T *y)
{
    for (int a = 0; a < 10; a++)
        if (c[a] >= lo && c[a] < hi)
            for (int k = 0; k < 3; k++) y[(size_t)stride * (size_t)c[a] + (size_t)k] += f[3 * a + k];
}

// Gauss point values (nc per point, fn(e, v) fills 4 x nc and returns false for an element without any) carried to the
// corners linearly, to the edge nodes as the mean of their corners, and averaged over the elements at each node.
template <class F> inline void to_nodes(const Model &m, int nc, Vec &out, const F &fn)
{
    const double A = 0.5854101966249685, B = 0.1381966011250105;
    static const int EI[6] = {0, 1, 2, 0, 1, 2}, EJ[6] = {1, 2, 0, 3, 3, 3};
    out.assign((size_t)nc * (size_t)m.n_nodes, 0.0);
    std::vector<int> cnt((size_t)m.n_nodes, 0);
#pragma omp parallel
    {
        const int nt = omp_get_num_threads(), me = omp_get_thread_num();
        const int lo = (int)((long long)m.n_nodes * me / nt), hi = (int)((long long)m.n_nodes * (me + 1) / nt);
        std::vector<double> v(4 * (size_t)nc), nv(10 * (size_t)nc);
        for (int e = 0; e < m.n_elems; e++) {
            const int *c = &m.tets[10 * (size_t)e];
            if (std::none_of(c, c + 10, [&](int k) { return k >= lo && k < hi; }) || !fn(e, v.data())) continue;
            for (int k = 0; k < nc; k++) {
                const double sum = v[k] + v[nc + k] + v[2 * nc + k] + v[3 * nc + k];
                for (int i = 0; i < 4; i++) nv[nc * i + k] = (v[nc * i + k] - B * sum) / (A - B);
                for (int q = 0; q < 6; q++) nv[nc * (4 + q) + k] = 0.5 * (nv[nc * EI[q] + k] + nv[nc * EJ[q] + k]);
            }
            for (int a = 0; a < 10; a++) {
                if (c[a] < lo || c[a] >= hi) continue;
                for (int k = 0; k < nc; k++) out[(size_t)nc * (size_t)c[a] + (size_t)k] += nv[nc * a + k];
                cnt[(size_t)c[a]]++;
            }
        }
        for (int n = lo; n < hi; n++)
            for (int k = 0; k < nc && cnt[(size_t)n]; k++) out[(size_t)nc * (size_t)n + (size_t)k] /= cnt[(size_t)n];
    }
}

} // namespace gp

// Total strain at the nodes, 6 per node with tensor shear: the linear strain, or Green's with large deflection
void nodal_strain(const Model &m, const Vec &u, bool nlgeom, Vec &E);

} // namespace fs
