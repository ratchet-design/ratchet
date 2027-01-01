// The steps of the modal iteration (fastsolve/src/modal.cpp) on an OpenCL GPU. Host: ../ocl_modal.cpp.
// Blocks of vectors in float64 lie row by row: V[i * ld + c], i = 3 * node + direction, ld a multiple of 4.
// Every kernel runs with work-groups of 64; items past the end do nothing.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define WG __attribute__((reqd_work_group_size(64, 1, 1)))

#ifdef TREE
// ------------------------------------------------------------------------------------------------ the factor of the coarse mesh
// L L^T x = b with the factor of SpChol, sixteen vectors side by side. A front has its w columns and h rows, C and T a row for each of
// them; its columns are cut into panels, the triangle of a panel comes inverted (S: below the diagonal the inverse, above it its
// transpose). One work-group takes 64 rows or columns of a front or of a panel.
typedef float16 wv;
typedef struct { uint c, first, w, h, x, l0, a, k, s, pad0, pad1, pad2; } Panel; // c: its rows in C; x, l0: L; a, k: first column, columns; s: S

// x += A[0] B[0] + A[s] B[1] + ...: eight loads on their way at once, or each turn waits for its own
#define DOT8(x, A, s, B) { \
    const float a0 = (A)[0], a1 = (A)[s], a2 = (A)[2 * (s)], a3 = (A)[3 * (s)], a4 = (A)[4 * (s)], a5 = (A)[5 * (s)], a6 = (A)[6 * (s)], a7 = (A)[7 * (s)]; \
    const wv b0 = (B)[0], b1 = (B)[1], b2 = (B)[2], b3 = (B)[3], b4 = (B)[4], b5 = (B)[5], b6 = (B)[6], b7 = (B)[7]; \
    x += a0 * b0; x += a1 * b1; x += a2 * b2; x += a3 * b3; x += a4 * b4; x += a5 * b5; x += a6 * b6; x += a7 * b7; }

// Entry (0, j) of a front stored in slabs of SLAB columns
inline uint col_at(const uint j, const uint l0) { const uint h = j / SLAB * SLAB; return h * l0 - h * (h - SLAB) / 2 + (j - h) * (l0 - h) - h; }

// Lanes of two groups of a block of the coarse mesh; v: 8 or 4 numbers a row, 0: no such group
inline wv lanes_in(__global const float *restrict b, const uint r, const uint at0, const uint v0, const uint at1, const uint v1)
{
    wv x = 0.0f;
    if (v0 == 8) x.lo = vload8(r, b + at0); else x.lo.lo = vload4(r, b + at0);
    if (v1 == 8) x.hi = vload8(r, b + at1); else if (v1 == 4) x.hi.lo = vload4(r, b + at1);
    return x;
}

// b and what the fronts below have to add. perm: row of the coarse mesh, -1: held
WG __kernel void t_sum(__global const uint4 *restrict piece, __global const Panel *restrict F, __global const int *restrict gptr, __global const int *restrict gidx,
                       __global const int *restrict perm, __global const float *restrict b, __global wv *restrict C, const uint p0,
                       const uint at0, const uint v0, const uint at1, const uint v1)
{
    const uint4 pc = piece[p0 + get_group_id(0)];
    __global const Panel *f = F + pc.x;
    const uint i = pc.y + get_local_id(0);
    if (i >= f->h) return;
    const uint at = f->c + i;
    wv x = 0.0f;
    if (i < f->w) { const int r = perm[f->first + i]; if (r >= 0) x = lanes_in(b, r, at0, v0, at1, v1); }
    for (int q = gptr[at]; q < gptr[at + 1]; q++) x += C[gidx[q]];
    C[at] = x;
}

WG __kernel void t_inv(__global const uint4 *restrict piece, __global const Panel *restrict F, __global const float *restrict S, __global const wv *restrict C,
                       __global wv *restrict T, const uint p0)
{
    const uint4 pc = piece[p0 + get_group_id(0)];
    __global const Panel *f = F + pc.x;
    const uint i = pc.y + get_local_id(0), k = f->k;
    if (i >= k) return;
    S += f->s + i;
    C += f->c + f->a;
    wv x = 0.0f;
    uint j = 0;
    for (; j + 8 <= i + 1; j += 8) DOT8(x, S + j * k, k, C + j)
    for (; j <= i; j++) x += S[j * k] * C[j];
    T[f->c + f->a + i] = x;
}

WG __kernel void t_down(__global const uint4 *restrict piece, __global const Panel *restrict F, __global const float *restrict L, __global wv *restrict C,
                        __global const wv *restrict T, const uint p0)
{
    const uint4 pc = piece[p0 + get_group_id(0)];
    __global const Panel *f = F + pc.x;
    const uint i = pc.y + get_local_id(0), e = f->a + f->k;
    if (i >= f->h) return;
    L += f->x + i;
    T += f->c;
    wv x = 0.0f;
    for (uint j = f->a; j < e;) {
        const uint ld = f->l0 - j / SLAB * SLAB, e1 = min(e, (j / SLAB + 1) * SLAB);
        uint q = col_at(j, f->l0);
        for (; j + 8 <= e1; j += 8, q += 8 * ld) DOT8(x, L + q, ld, T + j)
        for (; j < e1; j++, q += ld) x += L[q] * T[j];
    }
    C[f->c + i] -= x;
}

// The solution in the rows below a front. up: their places in C
WG __kernel void t_get(__global const uint4 *restrict piece, __global const Panel *restrict F, __global const int *restrict up, __global wv *restrict C, const uint p0)
{
    const uint4 pc = piece[p0 + get_group_id(0)];
    __global const Panel *f = F + pc.x;
    const uint i = pc.y + get_local_id(0);
    if (i < f->w || i >= f->h) return;
    C[f->c + i] = C[up[f->c + i]];
}

// Rows pc.z on, up to ROWS of them, times 64 columns. A panel with more rows has several pieces, whose sums wait in U (pc.w: 1 + slot)
WG __kernel void t_up(__global const uint4 *restrict piece, __global const Panel *restrict F, __global const float *restrict L, __global const wv *restrict C,
                      __global wv *restrict T, __global wv *restrict U, const uint p0)
{
    const uint4 pc = piece[p0 + get_group_id(0)];
    __global const Panel *f = F + pc.x;
    const uint j = f->a + pc.y + get_local_id(0), h = min(f->h, pc.z + ROWS);
    if (j >= f->a + f->k) return;
    L += f->x + col_at(j, f->l0);
    C += f->c;
    wv x = 0.0f;
    uint i = pc.z;
    for (; i + 8 <= h; i += 8) DOT8(x, L + i, 1, C + i)
    for (; i < h; i++) x += L[i] * C[i];
    if (pc.w) U[(pc.w - 1) * 64 + get_local_id(0)] = x;
    else T[f->c + j] -= x;
}

// pc.w slots of U from pc.z on
WG __kernel void t_red(__global const uint4 *restrict piece, __global const Panel *restrict F, __global wv *restrict T, __global const wv *restrict U, const uint p0)
{
    const uint4 pc = piece[p0 + get_group_id(0)];
    __global const Panel *f = F + pc.x;
    const uint j = f->a + pc.y + get_local_id(0);
    if (j >= f->a + f->k) return;
    U += pc.z * 64 + get_local_id(0);
    wv x = 0.0f;
    for (uint q = 0; q < pc.w; q++) x += U[q * 64];
    T[f->c + j] -= x;
}

WG __kernel void t_inv_t(__global const uint4 *restrict piece, __global const Panel *restrict F, __global const float *restrict S, __global wv *restrict C,
                         __global const wv *restrict T, const uint p0)
{
    const uint4 pc = piece[p0 + get_group_id(0)];
    __global const Panel *f = F + pc.x;
    const uint j = pc.y + get_local_id(0), k = f->k;
    if (j >= k) return;
    S += f->s + j;
    T += f->c + f->a;
    wv x = 0.0f;
    uint i = j;
    for (; i + 8 <= k; i += 8) DOT8(x, S + i * k, k, T + i)
    for (; i < k; i++) x += S[i * k] * T[i];
    C[f->c + f->a + j] = x;
}

// at: place in C of a row of the coarse mesh, -1: held
WG __kernel void t_out(__global const int *restrict at, __global const wv *restrict C, __global float *restrict e, const uint nc,
                       const uint at0, const uint v0, const uint at1, const uint v1)
{
    const uint r = get_global_id(0);
    if (r >= nc) return;
    const int q = at[r];
    const wv x = q < 0 ? (wv)(0.0f) : C[q];
    if (v0 == 8) vstore8(x.lo, r, e + at0); else vstore4(x.lo.lo, r, e + at0);
    if (v1 == 8) vstore8(x.hi, r, e + at1); else if (v1 == 4) vstore4(x.hi.lo, r, e + at1);
}

// C -= A A^T while the factor is made, the lower triangle, 64 x 64 numbers of C a group, 8 x 8 an item. Q: place in C and leading
// dimension of the group, first row, first column, the columns from .. to that are its own. A lies in slivers of mr rows, column after
// column. m: rows of C
WG __kernel void c_syrk(__global const uint8 *restrict Q, __global const float *restrict A, __global float *restrict C, const uint q0, const uint m, const uint kw,
                        const uint mr, const uint a0)
{
    const uint x = get_local_id(0) % 8, y = get_local_id(0) / 8;
    const uint8 q = Q[q0 + get_group_id(0)];
    const uint r = q.s2 + 8 * x, c = q.s3 + 8 * y;
    if (r >= m || r < c || c >= q.s5 || c + 8 <= q.s4) return;
    A += a0;
    __global const float *a = A + (r / mr * mr) * kw + r % mr, *b = A + (c / mr * mr) * kw + c % mr;
    float8 s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (uint k = 0; k < kw; k++, a += mr, b += mr) {
        const float8 u = vload8(0, a), v = vload8(0, b);
        s0 = mad(u, v.s0, s0); s1 = mad(u, v.s1, s1); s2 = mad(u, v.s2, s2); s3 = mad(u, v.s3, s3);
        s4 = mad(u, v.s4, s4); s5 = mad(u, v.s5, s5); s6 = mad(u, v.s6, s6); s7 = mad(u, v.s7, s7);
    }
    const float8 s[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    const uint nr = min(8u, m - r);
    for (uint j = 0; j < 8; j++) {
        if (c + j < q.s4 || c + j >= q.s5) continue;
        __global float *o = C + (q.s0 + 8 * x + (8 * y + j) * q.s1); // the first column of the group may lie before the slab: the sum is right
        if (nr == 8 && r > c) vstore8(vload8(0, o) - s[j], 0, o);
        else {
            float t[8];
            vstore8(s[j], 0, t);
            for (uint i = r > c ? 0 : j; i < nr; i++) o[i] -= t[i];
        }
    }
}

#else

// ------------------------------------------------------------------------------------------------ K x and M x, 4 Gauss points
// One group = one cluster of up to 64 elements. The forces of its elements for one column wait in local memory; each node of the cluster
// then sums its own and writes one value to `part`. km_nodes adds up what the clusters hold of each node.
// REAL: the kind of number, float64 here and float32 for the fast steps further down
#define REAL double
#define NM1 ((REAL)0.07639320225002103036)
#define DMM ((REAL)0.24721359549995793928)
#define GB4 ((REAL)(4.0 * 0.1381966011250105))
#define CB4 ((REAL)(4.0 * 0.1381966011250105 - 1.0))
#define SS4 ((REAL)(4.0 * (0.5854101966249685 - 0.1381966011250105)))
#define F(a, b, c) fma((REAL)(a), (b), (c))

// the mass of one direction: rw = density * wdet at the four points
#define MASS(u, rw, fm) { \
    const REAL b = F(-0.1, u[0] + u[1] + u[2] + u[3], NM1 * (u[4] + u[5] + u[6] + u[7] + u[8] + u[9])); \
    const REAL p0 = (rw).x * F(DMM, u[4] + u[6] + u[7], F(0.2, u[0], b)); \
    const REAL p1 = (rw).y * F(DMM, u[4] + u[5] + u[8], F(0.2, u[1], b)); \
    const REAL p2 = (rw).z * F(DMM, u[5] + u[6] + u[9], F(0.2, u[2], b)); \
    const REAL p3 = (rw).w * F(DMM, u[7] + u[8] + u[9], F(0.2, u[3], b)); \
    const REAL p = p0 + p1 + p2 + p3, q = (REAL)-0.1 * p, s = NM1 * p; \
    fm[0] = F(0.2, p0, q); fm[1] = F(0.2, p1, q); fm[2] = F(0.2, p2, q); fm[3] = F(0.2, p3, q); \
    fm[4] = F(DMM, p0 + p1, s); fm[5] = F(DMM, p1 + p2, s); fm[6] = F(DMM, p2 + p0, s); \
    fm[7] = F(DMM, p0 + p3, s); fm[8] = F(DMM, p1 + p3, s); fm[9] = F(DMM, p2 + p3, s); }

// one Gauss point: ia, ib, ic, id its nodes; J the inverse Jacobian, lw = lambda * wdet, mw = mu * wdet
#define POINT(ia, ib, ic, id) { \
    REAL r[3][3], h[3][3], s0, s1, s2, s3, s4, s5; \
    for (int i = 0; i < 3; i++) { \
        r[i][0] = F(SS4, u[i][ib] - u[i][ia], rb[i][0]); \
        r[i][1] = F(SS4, u[i][ic] - u[i][ia], rb[i][1]); \
        r[i][2] = F(SS4, u[i][id] - u[i][ia], rb[i][2]); \
        for (int x = 0; x < 3; x++) h[i][x] = F(r[i][0], J[x], F(r[i][1], J[3 + x], r[i][2] * J[6 + x])); \
    } \
    const REAL tr = lw * (h[0][0] + h[1][1] + h[2][2]), m2 = (REAL)2 * mw; \
    s0 = F(m2, h[0][0], tr); s1 = F(m2, h[1][1], tr); s2 = F(m2, h[2][2], tr); \
    s3 = mw * (h[0][1] + h[1][0]); s4 = mw * (h[0][2] + h[2][0]); s5 = mw * (h[1][2] + h[2][1]); \
    for (int i = 0; i < 3; i++) { \
        const REAL a = i == 0 ? s0 : i == 1 ? s3 : s4, b = i == 0 ? s3 : i == 1 ? s1 : s5, c = i == 0 ? s4 : i == 1 ? s5 : s2; \
        const REAL p1 = F(a, J[0], F(b, J[1], c * J[2])), p2 = F(a, J[3], F(b, J[4], c * J[5])), p3 = F(a, J[6], F(b, J[7], c * J[8])); \
        ps[i][0] += p1; ps[i][1] += p2; ps[i][2] += p3; \
        fe[i][ia] = F(-SS4, p1 + p2 + p3, fe[i][ia]); \
        fe[i][ib] = F(SS4, p1, fe[i][ib]); fe[i][ic] = F(SS4, p2, fe[i][ic]); fe[i][id] = F(SS4, p3, fe[i][id]); \
    } }

// LOADED: the part carries a load. K is then the tangent of ../../src/preload_kernel.h at the displacements `ub` of the preload:
// P(h) = F dS + h S, F = I + A, A = grad ub, S = C : sym(A), dS = C : sym(F' h); less the spin softening, the mass times `soft` (a
// symmetric tensor an element, xx yy zz xy yz xz) where spins = 1. ub: 3 numbers a node, always float64: A comes from its differences.
#ifdef CURVED
#define JQ(q) Jq[q]
#else
#define JQ(q) Jq[0]
#endif
#ifdef LOADED
__constant int ND[4][4] = {{0, 4, 6, 7}, {4, 1, 5, 8}, {6, 5, 2, 9}, {7, 8, 9, 3}}; // the nodes of the four points
#define LOAD_ARGS(T) , __global const double *restrict ub, __global const T *restrict soft, const int spins
#define LOAD_AT(q) const REAL *A = Ab[q];
// A of the four points; NODE(a): the node of corner a
#define LOAD_STATE(NODE) \
    REAL Ab[4][9], Ts[6]; \
    for (int k = 0; k < 6; k++) Ts[k] = spins ? soft[(g * 6 + k) * 64 + l] : (REAL)0; \
    if (on) { \
        REAL v[3][10], rv[3][3]; \
        const size_t n0 = 3 * (size_t)NODE(0); \
        for (int i = 0; i < 3; i++) { \
            v[i][0] = 0; \
            for (int a = 1; a < 10; a++) v[i][a] = (REAL)(ub[3 * (size_t)NODE(a) + i] - ub[n0 + i]); \
            const REAL b0 = GB4 * (v[i][4] + v[i][6] + v[i][7]); \
            rv[i][0] = F(CB4, v[i][1], GB4 * (v[i][4] + v[i][5] + v[i][8])) - b0; \
            rv[i][1] = F(CB4, v[i][2], GB4 * (v[i][5] + v[i][6] + v[i][9])) - b0; \
            rv[i][2] = F(CB4, v[i][3], GB4 * (v[i][7] + v[i][8] + v[i][9])) - b0; \
        } \
        for (int q = 0; q < 4; q++) { \
            const REAL *J = JQ(q); \
            for (int i = 0; i < 3; i++) { \
                const REAL w = v[i][ND[q][0]]; \
                const REAL r0 = F(SS4, v[i][ND[q][1]] - w, rv[i][0]), r1 = F(SS4, v[i][ND[q][2]] - w, rv[i][1]), r2 = F(SS4, v[i][ND[q][3]] - w, rv[i][2]); \
                for (int x = 0; x < 3; x++) Ab[q][3 * i + x] = F(r0, J[x], F(r1, J[3 + x], r2 * J[6 + x])); \
            } \
        } \
    }
#undef POINT
#define POINT(ia, ib, ic, id) { \
    REAL h[3][3]; \
    for (int i = 0; i < 3; i++) { \
        const REAL r0 = F(SS4, u[i][ib] - u[i][ia], rb[i][0]), r1 = F(SS4, u[i][ic] - u[i][ia], rb[i][1]), r2 = F(SS4, u[i][id] - u[i][ia], rb[i][2]); \
        for (int x = 0; x < 3; x++) h[i][x] = F(r0, J[x], F(r1, J[3 + x], r2 * J[6 + x])); \
    } \
    const REAL m2 = (REAL)2 * mw, ts = lw * (A[0] + A[4] + A[8]); \
    const REAL S0 = F(m2, A[0], ts), S1 = F(m2, A[4], ts), S2 = F(m2, A[8], ts), S3 = mw * (A[1] + A[3]), S4 = mw * (A[2] + A[6]), S5 = mw * (A[5] + A[7]); \
    REAL e[6]; /* F' h: xx yy zz xy xz yz, the last three as sums of both */ \
    e[0] = h[0][0]; e[1] = h[1][1]; e[2] = h[2][2]; e[3] = h[0][1] + h[1][0]; e[4] = h[0][2] + h[2][0]; e[5] = h[1][2] + h[2][1]; \
    for (int k = 0; k < 3; k++) { \
        const REAL a0 = A[3 * k], a1 = A[3 * k + 1], a2 = A[3 * k + 2], h0 = h[k][0], h1 = h[k][1], h2 = h[k][2]; \
        e[0] = F(a0, h0, e[0]); e[1] = F(a1, h1, e[1]); e[2] = F(a2, h2, e[2]); \
        e[3] = F(a0, h1, F(a1, h0, e[3])); e[4] = F(a0, h2, F(a2, h0, e[4])); e[5] = F(a1, h2, F(a2, h1, e[5])); \
    } \
    const REAL tr = lw * (e[0] + e[1] + e[2]); \
    const REAL s0 = F(m2, e[0], tr), s1 = F(m2, e[1], tr), s2 = F(m2, e[2], tr), s3 = mw * e[3], s4 = mw * e[4], s5 = mw * e[5]; \
    for (int i = 0; i < 3; i++) { \
        const REAL a0 = A[3 * i], a1 = A[3 * i + 1], a2 = A[3 * i + 2], h0 = h[i][0], h1 = h[i][1], h2 = h[i][2]; \
        const REAL a = (i == 0 ? s0 : i == 1 ? s3 : s4) + F(a0, s0, F(a1, s3, F(a2, s4, F(h0, S0, F(h1, S3, h2 * S4))))); \
        const REAL b = (i == 0 ? s3 : i == 1 ? s1 : s5) + F(a0, s3, F(a1, s1, F(a2, s5, F(h0, S3, F(h1, S1, h2 * S5))))); \
        const REAL c = (i == 0 ? s4 : i == 1 ? s5 : s2) + F(a0, s4, F(a1, s5, F(a2, s2, F(h0, S4, F(h1, S5, h2 * S2))))); \
        const REAL p1 = F(a, J[0], F(b, J[1], c * J[2])), p2 = F(a, J[3], F(b, J[4], c * J[5])), p3 = F(a, J[6], F(b, J[7], c * J[8])); \
        ps[i][0] += p1; ps[i][1] += p2; ps[i][2] += p3; \
        fe[i][ia] = F(-SS4, p1 + p2 + p3, fe[i][ia]); \
        fe[i][ib] = F(SS4, p1, fe[i][ib]); fe[i][ic] = F(SS4, p2, fe[i][ic]); fe[i][id] = F(SS4, p3, fe[i][id]); \
    } }
// what the softening takes off the force of corner a along i; the mass forces wait in fl
#define SOFTENED(f, a, i) (spins ? (f) - (Ts[i == 0 ? 0 : i == 1 ? 3 : 5] * fl[(30 + 3 * (a)) * 64 + l] + Ts[i == 0 ? 3 : i == 1 ? 1 : 4] * fl[(31 + 3 * (a)) * 64 + l] \
                                          + Ts[i == 0 ? 5 : i == 1 ? 4 : 2] * fl[(32 + 3 * (a)) * 64 + l]) : (f))
#else
#define LOAD_ARGS(T)
#define LOAD_AT(q)
#define LOAD_STATE(NODE)
#define SOFTENED(f, a, i) (f)
#endif

// CURVED: 40 doubles an element (4 * (J[9], wdet)), else 10. lm: lambda, mu, density. conn: qpack::pack_conn16() of the clusters,
// corner after corner, 64 elements each: 324 ints a cluster; wdet = 0 where it has no element.
WG __kernel void km_elems(__global const double *restrict V, __global const int *restrict conn, __global const double *restrict geo,
                          __global const double *restrict lm, __global const int *restrict uptr, __global const int *restrict lptr,
                          __global const ushort *restrict list, __global double *restrict part, const uint first, const uint ld,
                          const uint c0, const uint nc, __local double *fl LOAD_ARGS(double))
{
    const uint l = get_local_id(0), g = first + get_group_id(0);
    int cn[10];
    __global const int *base = conn + (size_t)g * 324;
    if (base[0] >= 0) {
        __global const ushort *code = (__global const ushort *)(base + 4);
        for (int a = 0; a < 10; a++) { const uint v = code[a * 64 + l]; cn[a] = base[v >> 14] + (int)(v & 0x3fff); }
    } else for (int a = 0; a < 10; a++) cn[a] = conn[(size_t)-base[0] + a * 64 + l];
    const uint gg = g - first; // the geometry of straight and of curved clusters starts at 0
#ifdef CURVED
    double Jq[4][9];
#else
    double Jq[1][9];
#endif
    double wd[4];
    double lam = 0, mu = 0, rho = 0;
#ifdef CURVED
    const int on = geo[(gg * 40 + 9) * 64 + l] != 0.0;
#else
    const int on = geo[(gg * 10 + 9) * 64 + l] != 0.0;
#endif
    if (on) {
#ifdef CURVED
        for (int q = 0; q < 4; q++) {
            for (int k = 0; k < 9; k++) Jq[q][k] = geo[(gg * 40 + 10 * q + k) * 64 + l];
            wd[q] = geo[(gg * 40 + 10 * q + 9) * 64 + l];
        }
#else
        for (int k = 0; k < 9; k++) Jq[0][k] = geo[(gg * 10 + k) * 64 + l];
        wd[0] = wd[1] = wd[2] = wd[3] = geo[(gg * 10 + 9) * 64 + l];
#endif
        lam = lm[(g * 3) * 64 + l]; mu = lm[(g * 3 + 1) * 64 + l]; rho = lm[(g * 3 + 2) * 64 + l];
    }
    const int u0 = uptr[g], nu = uptr[g + 1] - u0;
#define NODE_D(a) cn[a]
    LOAD_STATE(NODE_D)
    for (uint c = 0; c < nc; c++) {
        if (on) {
            double u[3][10], fe[3][10], rb[3][3], ps[3][3];
            for (int a = 0; a < 10; a++)
                for (int i = 0; i < 3; i++) u[i][a] = V[(size_t)(3 * cn[a] + i) * ld + c0 + c];
            const double4 rw = (double4)(rho * wd[0], rho * wd[1], rho * wd[2], rho * wd[3]);
            for (int i = 0; i < 3; i++) {
                double fm[10];
                MASS(u[i], rw, fm);
                for (int a = 0; a < 10; a++) fl[(30 + 3 * a + i) * 64 + l] = fm[a];
                const double b0 = F(CB4, u[i][0], GB4 * (u[i][4] + u[i][6] + u[i][7]));
                rb[i][0] = F(CB4, u[i][1], GB4 * (u[i][4] + u[i][5] + u[i][8])) - b0;
                rb[i][1] = F(CB4, u[i][2], GB4 * (u[i][5] + u[i][6] + u[i][9])) - b0;
                rb[i][2] = F(CB4, u[i][3], GB4 * (u[i][7] + u[i][8] + u[i][9])) - b0;
                ps[i][0] = ps[i][1] = ps[i][2] = 0.0;
                for (int a = 0; a < 10; a++) fe[i][a] = 0.0;
            }
#ifdef CURVED
#define PT(q, a, b, c, d) { LOAD_AT(q) const REAL *J = Jq[q]; const REAL lw = lam * wd[q], mw = mu * wd[q]; POINT(a, b, c, d) }
#else
            const double *J = Jq[0];
            const double lw = lam * wd[0], mw = mu * wd[0];
#define PT(q, a, b, c, d) { LOAD_AT(q) POINT(a, b, c, d) }
#endif
            PT(0, 0, 4, 6, 7)
            PT(1, 4, 1, 5, 8)
            PT(2, 6, 5, 2, 9)
            PT(3, 7, 8, 9, 3)
            for (int i = 0; i < 3; i++) {
                const double p1 = ps[i][0], p2 = ps[i][1], p3 = ps[i][2], p0 = -(p1 + p2 + p3);
                fe[i][0] = F(CB4, p0, fe[i][0]); fe[i][1] = F(CB4, p1, fe[i][1]); fe[i][2] = F(CB4, p2, fe[i][2]); fe[i][3] = F(CB4, p3, fe[i][3]);
                const double t01 = GB4 * (p0 + p1), t12 = GB4 * (p1 + p2), t20 = GB4 * (p2 + p0);
                fe[i][4] += t01; fe[i][9] -= t01; fe[i][5] += t12; fe[i][7] -= t12; fe[i][6] += t20; fe[i][8] -= t20;
                for (int a = 0; a < 10; a++) fl[(3 * a + i) * 64 + l] = SOFTENED(fe[i][a], a, i);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int n = (int)l; n < nu; n += 64) {
            double k0 = 0, k1 = 0, k2 = 0, m0 = 0, m1 = 0, m2 = 0;
            const int e1 = lptr[u0 + n + 1];
            for (int q = lptr[u0 + n]; q < e1; q++) {
                const uint x = list[q], a = 3 * (x & 15), e = x >> 4;
                k0 += fl[a * 64 + e]; k1 += fl[(a + 1) * 64 + e]; k2 += fl[(a + 2) * 64 + e];
                m0 += fl[(a + 30) * 64 + e]; m1 += fl[(a + 31) * 64 + e]; m2 += fl[(a + 32) * 64 + e];
            }
            __global double *o = part + ((size_t)(u0 + n) * PNC + c) * 6;
            o[0] = k0; o[1] = k1; o[2] = k2; o[3] = m0; o[4] = m1; o[5] = m2;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

WG __kernel void km_nodes(__global const double *restrict part, __global const int *restrict cptr, __global const int *restrict copy,
                          __global const uchar *restrict held, __global double *restrict K, __global double *restrict M, const uint N, const uint ld,
                          const uint c0, const uint nc)
{
    const uint id = get_global_id(0), n = id / nc, c = id % nc;
    if (n >= N) return;
    double k[3] = {0, 0, 0}, m[3] = {0, 0, 0};
    for (int q = cptr[n]; q < cptr[n + 1]; q++) {
        __global const double *p = part + ((size_t)copy[q] * PNC + c) * 6;
        for (int i = 0; i < 3; i++) { k[i] += p[i]; m[i] += p[3 + i]; }
    }
    const int h = held[n];
    for (int i = 0; i < 3; i++) {
        const size_t at = (size_t)(3 * n + i) * ld + c0 + c;
        const int z = h >> i & 1;
        K[at] = z ? 0.0 : k[i];
        M[at] = z ? 0.0 : m[i];
    }
}

// ------------------------------------------------------------------------------------------------ products of blocks
// Tiles of 4 x 4 numbers of A' B, each over a strip of R rows; reduce() adds the strips up.
WG __kernel void gram(__global const double *restrict A, __global const double *restrict B, __global const int2 *restrict tile, __global double *restrict part,
                      const uint n, const uint ld, const uint R, const uint nt, const uint first, const uint total)
{
    const uint id = get_global_id(0);
    if (id >= total) return;
    const uint s = id / nt, t = id % nt;
    const uint i1 = min(n, (s + 1) * R);
    const int2 at = tile[first + t];
    double4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (uint i = s * R; i < i1; i++) {
        const double4 a = vload4(0, A + (size_t)i * ld + at.x), b = vload4(0, B + (size_t)i * ld + at.y);
        c0 = fma(a, (double4)(b.x), c0); c1 = fma(a, (double4)(b.y), c1); c2 = fma(a, (double4)(b.z), c2); c3 = fma(a, (double4)(b.w), c3);
    }
    __global double *o = part + (size_t)id * 16;
    vstore4(c0, 0, o); vstore4(c1, 1, o); vstore4(c2, 2, o); vstore4(c3, 3, o);
}

// out[at + k] = the sum of part[s * w + k] over the ns strips
WG __kernel void reduce(__global const double *restrict part, __global double *restrict out, const uint w, const uint ns, const uint at)
{
    const uint k = get_global_id(0);
    if (k >= w) return;
    double x = 0;
    for (uint s = 0; s < ns; s++) x += part[(size_t)s * w + k];
    out[at + k] = x;
}

// |K|^2, |M|^2, |K - lam M|^2 of each column
WG __kernel void norms(__global const double *restrict K, __global const double *restrict M, __global const double *restrict lam, __global double *restrict part,
                       const uint n, const uint ld, const uint R, const uint nc, const uint total)
{
    const uint id = get_global_id(0);
    if (id >= total) return;
    const uint s = id / nc, c = id % nc, i1 = min(n, (s + 1) * R);
    const double ev = lam[c];
    double a = 0, b = 0, d = 0;
    for (uint i = s * R; i < i1; i++) {
        const double k = K[(size_t)i * ld + c], m = M[(size_t)i * ld + c], r = fma(-ev, m, k);
        a = fma(k, k, a); b = fma(m, m, b); d = fma(r, r, d);
    }
    part[3 * id] = a; part[3 * id + 1] = b; part[3 * id + 2] = d;
}

WG __kernel void norm1(__global const double *restrict W, __global double *restrict part, const uint n, const uint ld, const uint R, const uint nc, const uint total)
{
    const uint id = get_global_id(0);
    if (id >= total) return;
    const uint s = id / nc, c = id % nc, i1 = min(n, (s + 1) * R);
    double a = 0;
    for (uint i = s * R; i < i1; i++) { const double w = W[(size_t)i * ld + c]; a = fma(w, w, a); }
    part[id] = a;
}

// O = add * O + A CA + B CB + C CC, four columns an item; the coefficients row by row, `lc` a row, one after the other in `co`
WG __kernel void lincomb(__global double *restrict O, __global const double *restrict A, __global const double *restrict B, __global const double *restrict C,
                         __global const double *restrict co, const uint n, const uint ld, const uint lc, const uint na, const uint nb, const uint nc, const int add)
{
    const uint id = get_global_id(0), nq = lc / 4, i = id / nq, q = 4 * (id % nq);
    if (i >= n) return;
    const size_t row = (size_t)i * ld;
    double4 x = 0;
    if (add) x = vload4(0, O + row + q);
    __global const double *k = co + q;
    for (uint j = 0; j < na; j++, k += lc) x = fma((double4)(A[row + j]), vload4(0, k), x);
    for (uint j = 0; j < nb; j++, k += lc) x = fma((double4)(B[row + j]), vload4(0, k), x);
    for (uint j = 0; j < nc; j++, k += lc) x = fma((double4)(C[row + j]), vload4(0, k), x);
    vstore4(x, 0, O + row + q);
}

// The new X: O = X CX + scale * Pn[from] where the mode has a new P, + W CW + P CP where it has none (from < 0)
WG __kernel void new_x(__global double *restrict O, __global const double *restrict X, __global const double *restrict Pn, __global const double *restrict W,
                       __global const double *restrict P, __global const double *restrict co, __global const int *restrict from, __global const double *restrict scale,
                       const uint n, const uint ld, const uint lc, const uint nx, const uint nw, const uint np)
{
    const uint id = get_global_id(0), nq = lc / 4, i = id / nq, q = 4 * (id % nq);
    if (i >= n) return;
    const size_t row = (size_t)i * ld;
    double4 x = 0;
    __global const double *k = co + q;
    for (uint j = 0; j < nx; j++, k += lc) x = fma((double4)(X[row + j]), vload4(0, k), x);
    const int4 f = vload4(0, from + q);
    if (any(f < 0)) { // the coefficients of the other modes are zero here
        for (uint j = 0; j < nw; j++, k += lc) x = fma((double4)(W[row + j]), vload4(0, k), x);
        for (uint j = 0; j < np; j++, k += lc) x = fma((double4)(P[row + j]), vload4(0, k), x);
    }
    const double4 s = vload4(0, scale + q);
    if (f.x >= 0) x.x = fma(s.x, Pn[row + f.x], x.x);
    if (f.y >= 0) x.y = fma(s.y, Pn[row + f.y], x.y);
    if (f.z >= 0) x.z = fma(s.z, Pn[row + f.z], x.z);
    if (f.w >= 0) x.w = fma(s.w, Pn[row + f.w], x.w);
    vstore4(x, 0, O + row + q);
}

// O[c] = A[src[c]] * scale[c]
WG __kernel void pick(__global double *restrict O, __global const double *restrict A, __global const int *restrict src, __global const double *restrict scale,
                      const uint n, const uint ld, const uint nc)
{
    const uint id = get_global_id(0), i = id / nc, c = id % nc;
    if (i >= n) return;
    O[(size_t)i * ld + c] = scale[c] * A[(size_t)i * ld + src[c]];
}

// eight columns of X and W side by side in float32, 24 a node; which: 0 X, 1 W, -1 zero
WG __kernel void lanes8(__global const double *restrict X, __global const double *restrict W, __global float *restrict o, const int8 which, const int8 col,
                        const uint n, const uint ld)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
    int w[8], c[8];
    vstore8(which, 0, w); vstore8(col, 0, c);
    const size_t row = (size_t)i * ld;
    for (int v = 0; v < 8; v++) o[8 * i + v] = w[v] < 0 ? 0.0f : (float)(w[v] ? W[row + c[v]] : X[row + c[v]]);
}

// ------------------------------------------------------------------------------------------------ the fast steps, in float32
// X stays in float64; next to it lies its value in float32 (Xh), and the products take what that leaves out as well. The forces of an
// element come from the differences between its nodes, which lose nothing that way: what float32 costs is seven digits of the forces, not of the motion.
// W, P, K and M are float32. Sums over the part gather in float64 every 32 rows. Many GPUs have 1/32 or 1/64 of their speed in float64.
#undef REAL
#define REAL float

WG __kernel void narrow(__global const double *restrict X, __global float *restrict H, const uint total)
{
    const uint i = get_global_id(0);
    if (i < total) H[i] = (float)X[i];
}
// Columns c0 to c0 + nc one after the other: an element then finds the numbers of its nodes in few pieces of memory
WG __kernel void columns(__global const float *restrict V, __global float *restrict O, const uint n, const uint ld, const uint c0, const uint nc)
{
    const uint id = get_global_id(0), i = id / nc, c = id % nc;
    if (i < n) O[(size_t)c * n + i] = V[(size_t)i * ld + c0 + c];
}
WG __kernel void columns_x(__global const double *restrict X, __global float *restrict O, __global float *restrict L, const uint n, const uint ld, const uint c0,
                           const uint nc)
{
    const uint id = get_global_id(0), i = id / nc, c = id % nc;
    if (i >= n) return;
    const double x = X[(size_t)i * ld + c0 + c];
    const float h = (float)x;
    O[(size_t)c * n + i] = h;
    L[(size_t)c * n + i] = (float)(x - (double)h);
}

// V: columns of n. two: V has a second part. Nu: the nodes of all clusters. un: the nodes of the cluster, lc: the places of an element's nodes among them
WG __kernel void km_elems_f(__global const float *restrict V, __global const float *restrict V2, const int two, __global const int *restrict un,
                            __global const ushort *restrict lc, __global const float *restrict geo, __global const float *restrict lm,
                            __global const int *restrict uptr, __global const int *restrict lptr, __global const ushort *restrict list,
                            __global float *restrict part, const uint first, const uint rows, const uint Nu, const uint nc, __local float *fl, __local float *lv LOAD_ARGS(float))
{
    const uint l = get_local_id(0), gg = get_group_id(0), g = first + gg;
    int cn[10];
    for (int a = 0; a < 10; a++) cn[a] = 6 * (int)lc[(g * 10 + a) * 64 + l];
    const int on = lc[g * 640 + l] != 0xffff;
#ifdef CURVED
    float Jq[4][9];
#else
    float Jq[1][9];
#endif
    float wd[4];
    const float lam = lm[(g * 3) * 64 + l], mu = lm[(g * 3 + 1) * 64 + l], rho = lm[(g * 3 + 2) * 64 + l];
#ifdef CURVED
    for (int q = 0; q < 4; q++) {
        for (int k = 0; k < 9; k++) Jq[q][k] = geo[(gg * 40 + 10 * q + k) * 64 + l];
        wd[q] = geo[(gg * 40 + 10 * q + 9) * 64 + l];
    }
#else
    for (int k = 0; k < 9; k++) Jq[0][k] = geo[(gg * 10 + k) * 64 + l];
    wd[0] = wd[1] = wd[2] = wd[3] = geo[(gg * 10 + 9) * 64 + l];
#endif
    const float4 rw = rho * (float4)(wd[0], wd[1], wd[2], wd[3]);
    const int u0 = uptr[g], nu = uptr[g + 1] - u0;
#define NODE_F(a) un[u0 + cn[a] / 6]
    LOAD_STATE(NODE_F)
    for (uint c = 0; c < nc; c++) {
        for (int n = (int)l; n < nu; n += 64) {
            const size_t at = (size_t)c * rows + (size_t)(3 * un[u0 + n]);
            for (int i = 0; i < 3; i++) { lv[6 * n + i] = V[at + i]; lv[6 * n + 3 + i] = two ? V2[at + i] : 0.0f; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (on) {
            float u[3][10], fe[3][10], rb[3][3], ps[3][3];
            for (int i = 0; i < 3; i++) {
                float fm[10];
                for (int a = 0; a < 10; a++) u[i][a] = lv[cn[a] + i];
                MASS(u[i], rw, fm);
                for (int a = 0; a < 10; a++) fl[(30 + 3 * a + i) * 64 + l] = fm[a];
                const float h0 = u[i][0], l0 = lv[cn[0] + 3 + i];
                for (int a = 1; a < 10; a++) u[i][a] = (u[i][a] - h0) + (lv[cn[a] + 3 + i] - l0);
                u[i][0] = 0.0f;
                const float b0 = GB4 * (u[i][4] + u[i][6] + u[i][7]);
                rb[i][0] = F(CB4, u[i][1], GB4 * (u[i][4] + u[i][5] + u[i][8])) - b0;
                rb[i][1] = F(CB4, u[i][2], GB4 * (u[i][5] + u[i][6] + u[i][9])) - b0;
                rb[i][2] = F(CB4, u[i][3], GB4 * (u[i][7] + u[i][8] + u[i][9])) - b0;
                ps[i][0] = ps[i][1] = ps[i][2] = 0.0f;
                for (int a = 0; a < 10; a++) fe[i][a] = 0.0f;
            }
#ifndef CURVED
            const float *J = Jq[0];
            const float lw = lam * wd[0], mw = mu * wd[0];
#endif
            PT(0, 0, 4, 6, 7)
            PT(1, 4, 1, 5, 8)
            PT(2, 6, 5, 2, 9)
            PT(3, 7, 8, 9, 3)
            for (int i = 0; i < 3; i++) {
                const float p1 = ps[i][0], p2 = ps[i][1], p3 = ps[i][2], p0 = -(p1 + p2 + p3);
                fe[i][0] = F(CB4, p0, fe[i][0]); fe[i][1] = F(CB4, p1, fe[i][1]); fe[i][2] = F(CB4, p2, fe[i][2]); fe[i][3] = F(CB4, p3, fe[i][3]);
                const float t01 = GB4 * (p0 + p1), t12 = GB4 * (p1 + p2), t20 = GB4 * (p2 + p0);
                fe[i][4] += t01; fe[i][9] -= t01; fe[i][5] += t12; fe[i][7] -= t12; fe[i][6] += t20; fe[i][8] -= t20;
                for (int a = 0; a < 10; a++) fl[(3 * a + i) * 64 + l] = SOFTENED(fe[i][a], a, i);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int n = (int)l; n < nu; n += 64) {
            float k0 = 0, k1 = 0, k2 = 0, m0 = 0, m1 = 0, m2 = 0;
            const int e1 = lptr[u0 + n + 1];
            for (int q = lptr[u0 + n]; q < e1; q++) {
                const uint x = list[q], a = 3 * (x & 15), e = x >> 4;
                k0 += fl[a * 64 + e]; k1 += fl[(a + 1) * 64 + e]; k2 += fl[(a + 2) * 64 + e];
                m0 += fl[(a + 30) * 64 + e]; m1 += fl[(a + 31) * 64 + e]; m2 += fl[(a + 32) * 64 + e];
            }
            __global float *o = part + ((size_t)c * Nu + (size_t)(u0 + n)) * 6;
            o[0] = k0; o[1] = k1; o[2] = k2; o[3] = m0; o[4] = m1; o[5] = m2;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

WG __kernel void km_nodes_f(__global const float *restrict part, __global const int *restrict cptr, __global const int *restrict copy,
                            __global const uchar *restrict held, __global float *restrict K, __global float *restrict M, const uint N, const uint ld,
                            const uint c0, const uint nc, const uint Nu)
{
    const uint id = get_global_id(0), n = id / nc, c = id % nc;
    if (n >= N) return;
    float k[3] = {0, 0, 0}, m[3] = {0, 0, 0};
    for (int q = cptr[n]; q < cptr[n + 1]; q++) {
        __global const float *p = part + ((size_t)c * Nu + (size_t)copy[q]) * 6;
        for (int i = 0; i < 3; i++) { k[i] += p[i]; m[i] += p[3 + i]; }
    }
    const int h = held[n];
    for (int i = 0; i < 3; i++) {
        const size_t at = (size_t)(3 * n + i) * ld + c0 + c;
        const int z = h >> i & 1;
        K[at] = z ? 0.0f : k[i];
        M[at] = z ? 0.0f : m[i];
    }
}

WG __kernel void gram_f(__global const float *restrict A, __global const float *restrict B, __global const int2 *restrict tile, __global double *restrict part,
                        const uint n, const uint ld, const uint strip, const uint nt, const uint first, const uint total)
{
    const uint id = get_global_id(0);
    if (id >= total) return;
    const uint s = id / nt, t = id % nt;
    const uint i1 = min(n, (s + 1) * strip);
    const int2 at = tile[first + t];
    double4 d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (uint i = s * strip; i < i1;) {
        float4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (const uint e = min(i1, i + 32); i < e; i++) {
            const float4 a = vload4(0, A + (size_t)i * ld + at.x), b = vload4(0, B + (size_t)i * ld + at.y);
            c0 = fma(a, (float4)(b.x), c0); c1 = fma(a, (float4)(b.y), c1); c2 = fma(a, (float4)(b.z), c2); c3 = fma(a, (float4)(b.w), c3);
        }
        d0 += convert_double4(c0); d1 += convert_double4(c1); d2 += convert_double4(c2); d3 += convert_double4(c3);
    }
    __global double *o = part + (size_t)id * 16;
    vstore4(d0, 0, o); vstore4(d1, 1, o); vstore4(d2, 2, o); vstore4(d3, 3, o);
}

WG __kernel void norms_f(__global const float *restrict K, __global const float *restrict M, __global const double *restrict lam, __global double *restrict part,
                         const uint n, const uint ld, const uint strip, const uint nc, const uint total)
{
    const uint id = get_global_id(0);
    if (id >= total) return;
    const uint s = id / nc, c = id % nc, i1 = min(n, (s + 1) * strip);
    const float ev = (float)lam[c];
    double a = 0, b = 0, d = 0;
    for (uint i = s * strip; i < i1;) {
        float a1 = 0, b1 = 0, d1 = 0;
        for (const uint e = min(i1, i + 32); i < e; i++) {
            const float k = K[(size_t)i * ld + c], m = M[(size_t)i * ld + c], r = fma(-ev, m, k);
            a1 = fma(k, k, a1); b1 = fma(m, m, b1); d1 = fma(r, r, d1);
        }
        a += a1; b += b1; d += d1;
    }
    part[3 * id] = a; part[3 * id + 1] = b; part[3 * id + 2] = d;
}

WG __kernel void norm1_f(__global const float *restrict W, __global double *restrict part, const uint n, const uint ld, const uint strip, const uint nc, const uint total)
{
    const uint id = get_global_id(0);
    if (id >= total) return;
    const uint s = id / nc, c = id % nc, i1 = min(n, (s + 1) * strip);
    double a = 0;
    for (uint i = s * strip; i < i1;) {
        float a1 = 0;
        for (const uint e = min(i1, i + 32); i < e; i++) { const float w = W[(size_t)i * ld + c]; a1 = fma(w, w, a1); }
        a += a1;
    }
    part[id] = a;
}

WG __kernel void lincomb_f(__global float *restrict O, __global const float *restrict A, __global const float *restrict B, __global const float *restrict C,
                           __global const float *restrict co, const uint n, const uint ld, const uint lc, const uint na, const uint nb, const uint nc, const int add)
{
    const uint id = get_global_id(0), nq = lc / 4, i = id / nq, q = 4 * (id % nq);
    if (i >= n) return;
    const size_t row = (size_t)i * ld;
    float4 x = 0;
    if (add) x = vload4(0, O + row + q);
    __global const float *k = co + q;
    for (uint j = 0; j < na; j++, k += lc) x = fma((float4)(A[row + j]), vload4(0, k), x);
    for (uint j = 0; j < nb; j++, k += lc) x = fma((float4)(B[row + j]), vload4(0, k), x);
    for (uint j = 0; j < nc; j++, k += lc) x = fma((float4)(C[row + j]), vload4(0, k), x);
    vstore4(x, 0, O + row + q);
}

// As new_x. X keeps its digits: only what comes in with a small weight is summed in float32. cf: the coefficients in float32
WG __kernel void new_x_f(__global double *restrict O, __global float *restrict Oh, __global const double *restrict X, __global const float *restrict Xh, __global const float *restrict Pn,
                         __global const float *restrict W, __global const float *restrict P, __global const double *restrict co, __global const float *restrict cf,
                         __global const int *restrict from, __global const float *restrict scale, const uint n, const uint ld, const uint lc,
                         const uint nx, const uint nw, const uint np)
{
    const uint id = get_global_id(0), nq = lc / 4, i = id / nq, q = 4 * (id % nq);
    if (i >= n) return;
    const size_t row = (size_t)i * ld;
    double4 x = 0;
    float4 y = 0;
    __global const float *k = cf + q;
    for (uint j = 0; j < nx; j++, k += lc) {
        const float4 f = vload4(0, k);
        if (any(fabs(f) >= 1e-2f)) x = fma((double4)(X[row + j]), vload4(0, co + j * lc + q), x);
        else y = fma((float4)(Xh[row + j]), f, y);
    }
    const int4 f = vload4(0, from + q);
    if (any(f < 0)) {
        for (uint j = 0; j < nw; j++, k += lc) y = fma((float4)(W[row + j]), vload4(0, k), y);
        for (uint j = 0; j < np; j++, k += lc) y = fma((float4)(P[row + j]), vload4(0, k), y);
    }
    const float4 s = vload4(0, scale + q);
    if (f.x >= 0) y.x = fma(s.x, Pn[row + f.x], y.x);
    if (f.y >= 0) y.y = fma(s.y, Pn[row + f.y], y.y);
    if (f.z >= 0) y.z = fma(s.z, Pn[row + f.z], y.z);
    if (f.w >= 0) y.w = fma(s.w, Pn[row + f.w], y.w);
    x += convert_double4(y);
    vstore4(x, 0, O + row + q);
    vstore4(convert_float4(x), 0, Oh + row + q);
}

WG __kernel void pick_f(__global float *restrict O, __global const float *restrict A, __global const int *restrict src, __global const double *restrict scale,
                        const uint n, const uint ld, const uint nc)
{
    const uint id = get_global_id(0), i = id / nc, c = id % nc;
    if (i >= n) return;
    O[(size_t)i * ld + c] = (float)scale[c] * A[(size_t)i * ld + src[c]];
}

WG __kernel void lanes8_f(__global const float *restrict X, __global const float *restrict W, __global float *restrict o, const int8 which, const int8 col,
                          const uint n, const uint ld)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
    int w[8], c[8];
    vstore8(which, 0, w); vstore8(col, 0, c);
    const size_t row = (size_t)i * ld;
    for (int v = 0; v < 8; v++) o[8 * i + v] = w[v] < 0 ? 0.0f : w[v] ? W[row + c[v]] : X[row + c[v]];
}

// ------------------------------------------------------------------------------------------------ preconditioner, NV vectors side by side
#if NV == 8
typedef float8 fv;
typedef double8 dv;
#define TO_FV convert_float8
#define TO_DV convert_double8
#else
typedef float4 fv;
typedef double4 dv;
#define TO_FV convert_float4
#define TO_DV convert_double4
#endif

// r = (K - lam M)[act]
WG __kernel void pack_r(__global const double *restrict K, __global const double *restrict M, __global fv *restrict r, __global const int *restrict act,
                        __global const double *restrict lam, const uint n, const uint ld, const uint at, const uint nc)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
    float o[NV];
    const size_t row = (size_t)i * ld;
    for (uint v = 0; v < NV; v++) {
        if (at + v < nc) { const uint c = act[at + v]; o[v] = (float)fma(-lam[at + v], M[row + c], K[row + c]); }
        else o[v] = 0.0f;
    }
#if NV == 8
    r[i] = vload8(0, o);
#else
    r[i] = vload4(0, o);
#endif
}

WG __kernel void pack_r_f(__global const float *restrict K, __global const float *restrict M, __global fv *restrict r, __global const int *restrict act,
                          __global const double *restrict lam, const uint n, const uint ld, const uint at, const uint nc)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
    float o[NV];
    const size_t row = (size_t)i * ld;
    for (uint v = 0; v < NV; v++) {
        if (at + v < nc) { const uint c = act[at + v]; o[v] = fma(-(float)lam[at + v], M[row + c], K[row + c]); }
        else o[v] = 0.0f;
    }
#if NV == 8
    r[i] = vload8(0, o);
#else
    r[i] = vload4(0, o);
#endif
}

// Symmetric Gauss-Seidel on the node blocks. The rows of one color stand together, 64 to a slice: ptr[2 s], len[2 s] the neighbours of
// earlier colors, 2 s + 1 of later ones. d: the inverse of the block on the diagonal (xx yy zz xy xz yz) and the unit of the row.
#define ROW(which) { \
    const uint n_ = len[2 * s + which], b_ = ptr[2 * s + which] + l; \
    for (uint j = 0; j < n_; j++) { \
        const uint q = b_ + 64 * j; \
        const size_t c = 3 * (size_t)col[q]; \
        const float8 a = convert_float8(A[q]); \
        const float a8 = (float)A8[q]; \
        const fv x = z[c], y = z[c + 1], w = z[c + 2]; \
        sx += x * a.s0 + y * a.s1 + w * a.s2; \
        sy += x * a.s3 + y * a.s4 + w * a.s5; \
        sz += x * a.s6 + y * a.s7 + w * a8; \
    } }
#define ROW_ARGS __global const int *restrict row, __global const uint *restrict ptr, __global const uint *restrict len, __global const int *restrict col, \
                 __global const short8 *restrict A, __global const short *restrict A8, __global const float8 *restrict d
#define SOLVE(rx, ry, rz) { \
    z[3 * i] = rx * D.s0 + ry * D.s3 + rz * D.s4; \
    z[3 * i + 1] = rx * D.s3 + ry * D.s1 + rz * D.s5; \
    z[3 * i + 2] = rx * D.s4 + ry * D.s5 + rz * D.s2; }

// The V-cycle sweeps forward before the coarse mesh and back after it, so it stays symmetric; a second sweep on each side cost more than
// the steps it saved. gs_fwd: z was zero before, so the later neighbours add nothing
WG __kernel void gs_fwd(ROW_ARGS, __global fv *restrict z, __global const fv *restrict r, const uint first)
{
    const uint p = first + get_global_id(0), s = p / 64, l = p % 64;
    const int i = row[p];
    if (i < 0) return;
    const float8 D = d[p];
    fv sx = 0, sy = 0, sz = 0;
    ROW(0)
    const fv a = r[3 * i] - sx * D.s6, b = r[3 * i + 1] - sy * D.s6, c = r[3 * i + 2] - sz * D.s6;
    SOLVE(a, b, c)
}

WG __kernel void gs_bwd(ROW_ARGS, __global fv *restrict z, __global const fv *restrict r, const uint first)
{
    const uint p = first + get_global_id(0), s = p / 64, l = p % 64;
    const int i = row[p];
    if (i < 0) return;
    const float8 D = d[p];
    fv sx = 0, sy = 0, sz = 0;
    ROW(0)
    ROW(1)
    const fv a = r[3 * i] - sx * D.s6, b = r[3 * i + 1] - sy * D.s6, c = r[3 * i + 2] - sz * D.s6;
    SOLVE(a, b, c)
}

// t = r - A z after gs_fwd: what the later neighbours, still zero then, have changed since
WG __kernel void gs_res(ROW_ARGS, __global const fv *restrict z, __global fv *restrict t)
{
    const uint p = get_global_id(0), s = p / 64, l = p % 64;
    const int i = row[p];
    if (i < 0) return;
    const float8 D = d[p];
    fv sx = 0, sy = 0, sz = 0;
    ROW(1)
    t[3 * i] = D.s0 == 0.0f ? (fv)(0.0f) : -sx * D.s6;
    t[3 * i + 1] = D.s1 == 0.0f ? (fv)(0.0f) : -sy * D.s6;
    t[3 * i + 2] = D.s2 == 0.0f ? (fv)(0.0f) : -sz * D.s6;
}

WG __kernel void restrict_c(__global const int *restrict rptr, __global const int *restrict rcol, __global const float *restrict rw, __global const fv *restrict t,
                            __global fv *restrict o, const uint nc, const uint at)
{
    const uint c = get_global_id(0);
    if (c >= nc) return;
    fv x = 0, y = 0, z = 0;
    for (int q = rptr[c]; q < rptr[c + 1]; q++) {
        const size_t i = 3 * (size_t)rcol[q];
        const float w = rw[q];
        x += w * t[i]; y += w * t[i + 1]; z += w * t[i + 2];
    }
    o += at;
    o[3 * c] = x; o[3 * c + 1] = y; o[3 * c + 2] = z;
}

WG __kernel void prolong(__global const int2 *restrict par, __global const uchar *restrict held, __global const fv *restrict e, __global fv *restrict z,
                         const uint N, const uint at)
{
    const uint i = get_global_id(0);
    if (i >= N) return;
    const int2 p = par[i];
    if (p.x < 0) return;
    const int b = p.y < 0 ? p.x : p.y, h = held[i];
    e += at;
    for (int k = 0; k < 3; k++)
        if (!(h >> k & 1)) z[3 * i + k] += 0.5f * (e[3 * p.x + k] + e[3 * b + k]);
}

WG __kernel void unpack_z(__global const fv *restrict z, __global double *restrict W, const uint n, const uint ld, const uint at, const uint nc)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
    float o[NV];
#if NV == 8
    vstore8(z[i], 0, o);
#else
    vstore4(z[i], 0, o);
#endif
    for (uint v = 0; v < NV && at + v < nc; v++) W[(size_t)i * ld + at + v] = (double)o[v];
}

WG __kernel void unpack_z_f(__global const fv *restrict z, __global float *restrict W, const uint n, const uint ld, const uint at, const uint nc)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
    float o[NV];
#if NV == 8
    vstore8(z[i], 0, o);
#else
    vstore4(z[i], 0, o);
#endif
    for (uint v = 0; v < NV && at + v < nc; v++) W[(size_t)i * ld + at + v] = o[v];
}

// ------------------------------------------------------------------------------------------------ the first block
// Nodes in the middle of an edge settle with the others held still and no load, one sweep forward and one back: NodeGs::settle()
WG __kernel void settle_fwd(ROW_ARGS, __global fv *restrict z, __global const int2 *restrict par, __global fv *restrict t, const uint first)
{
    const uint p = first + get_global_id(0), s = p / 64, l = p % 64;
    const int i = row[p];
    if (i < 0 || par[i].y < 0) return;
    const float8 D = d[p];
    fv sx = 0, sy = 0, sz = 0;
    ROW(0)
    const fv a = sx * D.s6, b = sy * D.s6, c = sz * D.s6;
    t[3 * i] = a; t[3 * i + 1] = b; t[3 * i + 2] = c;
    sx = 0; sy = 0; sz = 0;
    ROW(1)
    SOLVE((-a - sx * D.s6), (-b - sy * D.s6), (-c - sz * D.s6))
}

WG __kernel void settle_bwd(ROW_ARGS, __global fv *restrict z, __global const int2 *restrict par, __global const fv *restrict t, const uint first)
{
    const uint p = first + get_global_id(0), s = p / 64, l = p % 64;
    const int i = row[p];
    if (i < 0 || par[i].y < 0) return;
    const float8 D = d[p];
    fv sx = 0, sy = 0, sz = 0;
    ROW(1)
    SOLVE((-t[3 * i] - sx * D.s6), (-t[3 * i + 1] - sy * D.s6), (-t[3 * i + 2] - sz * D.s6))
}

WG __kernel void pack_x(__global const double *restrict X, __global fv *restrict z, const uint n, const uint ld, const uint at)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
#if NV == 8
    z[i] = convert_float8(vload8(0, X + (size_t)i * ld + at));
#else
    z[i] = convert_float4(vload4(0, X + (size_t)i * ld + at));
#endif
}

// Only the nodes that have settled, and not the columns marked in `still`
WG __kernel void unpack_mid(__global const fv *restrict z, __global double *restrict X, __global const int2 *restrict par, __global const int *restrict still,
                            const uint n, const uint ld, const uint at, const uint nc)
{
    const uint i = get_global_id(0);
    if (i >= n || par[i / 3].y < 0) return;
    float o[NV];
#if NV == 8
    vstore8(z[i], 0, o);
#else
    vstore4(z[i], 0, o);
#endif
    for (uint v = 0; v < NV && at + v < nc; v++) if (!still[at + v]) X[(size_t)i * ld + at + v] = (double)o[v];
}
#endif
