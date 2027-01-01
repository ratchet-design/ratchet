// The geometric stiffness K_G(sigma) of a preload times blocks of vectors, on tetrahedra with ten or four nodes. Host: OclKg in
// ../ocl_buckle.hpp.
//   (K_G)_{ab} = I3 * sum_g dN_a . M_g dN_b,   M_g = w_g J_g^-1 sigma_g J_g^-T  (symmetric: 00 11 22 01 12 02)
// so x, y and z go through the same scalar kernel, and neither the material nor the shape of an element shows: only M_g does.
// V[i * ld + c], i = 3 * node + direction. VIN: the numbers of V, VOUT: those of Y, REAL: what is calculated in.
// NPE 10: M at four Gauss points, 24 numbers an element; NPE 4: their sum, 6 numbers (the coarse mesh). Every kernel runs with
// work-groups of 64; items past the end do nothing.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define WG __attribute__((reqd_work_group_size(64, 1, 1)))
#if NPE == 10
#define NM 24
#else
#define NM 6
#endif

#define GB4 ((REAL)(4.0 * 0.1381966011250105))
#define CB4 ((REAL)(4.0 * 0.1381966011250105 - 1.0))
#define SS4 ((REAL)(4.0 * (0.5854101966249685 - 0.1381966011250105)))

// p = M r
#define TENSOR(m, r0, r1, r2, p1, p2, p3) \
    const REAL p1 = fma((m)[0], r0, fma((m)[3], r1, (m)[5] * r2)), \
               p2 = fma((m)[3], r0, fma((m)[1], r1, (m)[4] * r2)), \
               p3 = fma((m)[5], r0, fma((m)[4], r1, (m)[2] * r2));

// One Gauss point. The gradient of the shape functions at it is the same for all four (b) but for one node-to-node difference in each
// direction (ia..id)
#define POINT(q, ia, ib, ic, id) { \
    const REAL r0 = fma(SS4, u[ib] - u[ia], rb0), r1 = fma(SS4, u[ic] - u[ia], rb1), r2 = fma(SS4, u[id] - u[ia], rb2); \
    TENSOR(m + 6 * q, r0, r1, r2, p1, p2, p3) \
    s1 += p1; s2 += p2; s3 += p3; \
    f[ia] -= SS4 * (p1 + p2 + p3); f[ib] += SS4 * p1; f[ic] += SS4 * p2; f[id] += SS4 * p3; }

// The forces f of one element for one direction
inline void element(const REAL *m, const REAL *u, REAL *f)
{
#if NPE == 10
    const REAL b0 = fma(CB4, u[0], GB4 * (u[4] + u[6] + u[7]));
    const REAL rb0 = fma(CB4, u[1], GB4 * (u[4] + u[5] + u[8])) - b0;
    const REAL rb1 = fma(CB4, u[2], GB4 * (u[5] + u[6] + u[9])) - b0;
    const REAL rb2 = fma(CB4, u[3], GB4 * (u[7] + u[8] + u[9])) - b0;
    REAL s1 = 0, s2 = 0, s3 = 0;
    for (int a = 0; a < 10; a++) f[a] = 0;
    POINT(0, 0, 4, 6, 7)
    POINT(1, 4, 1, 5, 8)
    POINT(2, 6, 5, 2, 9)
    POINT(3, 7, 8, 9, 3)
    const REAL s0 = -(s1 + s2 + s3);
    const REAL t01 = GB4 * (s0 + s1), t12 = GB4 * (s1 + s2), t20 = GB4 * (s2 + s0);
    f[0] += CB4 * s0; f[1] += CB4 * s1; f[2] += CB4 * s2; f[3] += CB4 * s3;
    f[4] += t01; f[9] -= t01;
    f[5] += t12; f[7] -= t12;
    f[6] += t20; f[8] -= t20;
#else
    const REAL r0 = u[1] - u[0], r1 = u[2] - u[0], r2 = u[3] - u[0];
    TENSOR(m, r0, r1, r2, p1, p2, p3)
    f[0] = -(p1 + p2 + p3); f[1] = p1; f[2] = p2; f[3] = p3;
#endif
}

// One group = one cluster of up to 64 elements. Its tensors and places are read once and serve the nc vectors from column c0 on.
// K_G does not see a motion that is the same everywhere, so the values count from those of the first node of the cluster: what is left
// is small, and float32 keeps the digits that matter. Each node of the cluster sums its elements and writes three values to `part`.
// un: the nodes of the clusters, lc: the places of an element's nodes among them, list: 16 * element + corner
WG __kernel void kg_elems(__global const VIN *restrict V, __global const int *restrict un, __global const ushort *restrict lc,
                          __global const REAL *restrict Mg, __global const int *restrict uptr, __global const int *restrict lptr,
                          __global const ushort *restrict list, __global REAL *restrict part, const uint Nu, const uint ld, const uint c0,
                          const uint nc, __local REAL *restrict fl, __local REAL *restrict lv)
{
    const uint l = get_local_id(0), g = get_group_id(0);
    const uint u0 = uptr[g], nu = uptr[g + 1] - u0;
    const bool on = lc[(size_t)g * NPE * 64 + l] != 0xffff;
    uint cn[NPE];
    REAL m[NM];
    for (uint a = 0; a < NPE; a++) cn[a] = on ? 3 * (uint)lc[((size_t)g * NPE + a) * 64 + l] : 0;
    for (uint k = 0; k < NM; k++) m[k] = Mg[((size_t)g * NM + k) * 64 + l];
    const size_t first = 3 * (size_t)un[u0];
    for (uint c = 0; c < nc; c++) {
        __global const VIN *restrict v = V + c0 + c;
        const VIN o0 = v[first * ld], o1 = v[(first + 1) * ld], o2 = v[(first + 2) * ld];
        for (uint k = l; k < nu; k += 64) {
            const size_t r = 3 * (size_t)un[u0 + k];
            lv[3 * k] = (REAL)(v[r * ld] - o0);
            lv[3 * k + 1] = (REAL)(v[(r + 1) * ld] - o1);
            lv[3 * k + 2] = (REAL)(v[(r + 2) * ld] - o2);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (on)
            for (uint d = 0; d < 3; d++) {
                REAL u[NPE], f[NPE];
                for (uint a = 0; a < NPE; a++) u[a] = lv[cn[a] + d];
                element(m, u, f);
                for (uint a = 0; a < NPE; a++) fl[(d * NPE + a) * 64 + l] = f[a];
            }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = l; k < nu; k += 64) {
            REAL s0 = 0, s1 = 0, s2 = 0;
            for (int q = lptr[u0 + k]; q < lptr[u0 + k + 1]; q++) {
                const uint s = list[q], at = (s & 15) * 64 + (s >> 4);
                s0 += fl[at]; s1 += fl[NPE * 64 + at]; s2 += fl[2 * NPE * 64 + at];
            }
            const size_t to = 3 * ((size_t)c * Nu + u0 + k);
            part[to] = s0; part[to + 1] = s1; part[to + 2] = s2;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Y = alpha * what the clusters hold of each node; 0 where it is held (bit d of held: direction d)
WG __kernel void kg_nodes(__global const REAL *restrict part, __global const int *restrict cptr, __global const int *restrict copy,
                          __global const uchar *restrict held, __global VOUT *restrict Y, const uint N, const uint Nu, const uint ld,
                          const uint c0, const uint nc, const double alpha)
{
    const uint id = get_global_id(0), i = id / nc, c = id % nc;
    if (i >= N) return;
    REAL s0 = 0, s1 = 0, s2 = 0;
    for (int q = cptr[i]; q < cptr[i + 1]; q++) {
        const size_t p = 3 * ((size_t)c * Nu + copy[q]);
        s0 += part[p]; s1 += part[p + 1]; s2 += part[p + 2];
    }
    const uchar h = held[i];
    const size_t at = 3 * (size_t)i * ld + c0 + c;
    Y[at] = h & 1 ? (VOUT)0 : (VOUT)(alpha * s0);
    Y[at + ld] = h & 2 ? (VOUT)0 : (VOUT)(alpha * s1);
    Y[at + 2 * (size_t)ld] = h & 4 ? (VOUT)0 : (VOUT)(alpha * s2);
}

// Y += alpha * B V, B: 3 x 3 blocks (rows first) between a few nodes. The stiffness of pressures that turn with their faces.
// node: the nodes of the nr rows, ptr: where their blocks start, col: nodes
WG __kernel void blocks_add(__global const VIN *restrict V, __global const int *restrict node, __global const int *restrict ptr,
                            __global const int *restrict col, __global const REAL *restrict val, __global const uchar *restrict held,
                            __global VOUT *restrict Y, const uint nr, const uint ld, const uint c0, const uint nc, const double alpha)
{
    const uint id = get_global_id(0), r = id / nc, c = c0 + id % nc;
    if (r >= nr) return;
    REAL s0 = 0, s1 = 0, s2 = 0;
    for (int q = ptr[r]; q < ptr[r + 1]; q++) {
        const size_t j = 3 * (size_t)col[q] * ld + c;
        const REAL x = (REAL)V[j], y = (REAL)V[j + ld], z = (REAL)V[j + 2 * (size_t)ld];
        __global const REAL *b = val + 9 * (size_t)q;
        s0 += b[0] * x + b[1] * y + b[2] * z;
        s1 += b[3] * x + b[4] * y + b[5] * z;
        s2 += b[6] * x + b[7] * y + b[8] * z;
    }
    const uchar h = held[node[r]];
    const size_t at = 3 * (size_t)node[r] * ld + c;
    if (!(h & 1)) Y[at] += (VOUT)(alpha * s0);
    if (!(h & 2)) Y[at + ld] += (VOUT)(alpha * s1);
    if (!(h & 4)) Y[at + 2 * (size_t)ld] += (VOUT)(alpha * s2);
}

// The rows dof[0 .. nr) of V, one after the other, and back: V += D. The projection onto constraints that touch few rows
WG __kernel void rows_get(__global const VIN *restrict V, __global const int *restrict dof, __global double *restrict D, const uint nr,
                          const uint ld, const uint nc)
{
    const uint id = get_global_id(0), r = id / nc, c = id % nc;
    if (r < nr) D[(size_t)r * nc + c] = (double)V[(size_t)dof[r] * ld + c];
}
WG __kernel void rows_add(__global VIN *restrict V, __global const int *restrict dof, __global const double *restrict D, const uint nr,
                          const uint ld, const uint nc)
{
    const uint id = get_global_id(0), r = id / nc, c = id % nc;
    if (r < nr) V[(size_t)dof[r] * ld + c] += (VIN)D[(size_t)r * nc + c];
}
