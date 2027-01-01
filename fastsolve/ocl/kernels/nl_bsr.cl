// Kernels of NlGpuSolver (ocl_nl.cpp): the tangent element by element, 3 x 3 block matrices in sliced ELLPACK, the multigrid cycle in float32 and the
// Krylov vectors in R, float64 with -DKR64. Every kernel runs with a local size of 64 on a global size rounded up to it,
// so each work item checks its own bound.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#ifdef KR64
typedef double R;
#else
typedef float R;
#endif

// Slices of 32 block rows, rows of similar length side by side. slot -> node in perm (-1: none), its blocks in len.
// Block k of a slot: column (times 3) at 32 (sptr + k) + lane, entry c at 288 (sptr + k) + 32 c + lane.
#define SELL __global const int *restrict sptr, __global const int *restrict len, __global const int *restrict perm, \
             __global const int *restrict col, __global const float *restrict val
#define ROW(T, x)                                                                                     \
    T s0 = 0, s1 = 0, s2 = 0;                                                                         \
    {                                                                                                 \
        const int n_ = len[g], b_ = sptr[g >> 5], l_ = g & 31;                                        \
        int q_ = 32 * b_ + l_, v_ = 288 * b_ + l_;                                                    \
        for (int k_ = 0; k_ < n_; k_++, q_ += 32, v_ += 288) {                                        \
            const int c_ = col[q_];                                                                   \
            const T x0 = (T)x[c_], x1 = (T)x[c_ + 1], x2 = (T)x[c_ + 2];                              \
            s0 += (T)val[v_] * x0 + (T)val[v_ + 32] * x1 + (T)val[v_ + 64] * x2;                      \
            s1 += (T)val[v_ + 96] * x0 + (T)val[v_ + 128] * x1 + (T)val[v_ + 160] * x2;               \
            s2 += (T)val[v_ + 192] * x0 + (T)val[v_ + 224] * x1 + (T)val[v_ + 256] * x2;              \
        }                                                                                             \
    }
// The same in float16, which every device reads and writes without cl_khr_fp16: the numbers of a slot over the largest of them, in
// scale. Of the nine of a block, pairs side by side: pair m at 144 (sptr + k) + 32 m + lane, the ninth at 288 (sptr + k) + 256 + lane.
#define SELL_H __global const int *restrict sptr, __global const int *restrict len, __global const int *restrict perm, \
               __global const int *restrict col, __global const half *restrict val, __global const float *restrict scale
#define ROW_H(u)                                                                                      \
    float s0 = 0, s1 = 0, s2 = 0;                                                                     \
    {                                                                                                 \
        const int n_ = len[g], b_ = sptr[g >> 5], l_ = g & 31;                                        \
        int q_ = 32 * b_ + l_, v_ = 144 * b_ + l_, w_ = 288 * b_ + 256 + l_;                          \
        for (int k_ = 0; k_ < n_; k_++, q_ += 32, v_ += 144, w_ += 288) {                             \
            const int c_ = col[q_];                                                                   \
            const float x0 = u[c_], x1 = u[c_ + 1], x2 = u[c_ + 2];                                   \
            const float2 a_ = vload_half2(v_, val), d_ = vload_half2(v_ + 32, val);                   \
            const float2 e_ = vload_half2(v_ + 64, val), f_ = vload_half2(v_ + 96, val);              \
            s0 += a_.x * x0 + a_.y * x1 + d_.x * x2;                                                  \
            s1 += d_.y * x0 + e_.x * x1 + e_.y * x2;                                                  \
            s2 += f_.x * x0 + f_.y * x1 + vload_half(w_, val) * x2;                                   \
        }                                                                                             \
        const float t_ = scale[g];                                                                    \
        s0 *= t_; s1 *= t_; s2 *= t_;                                                                 \
    }
// d = D^-1 (a0, a1, a2) with the six numbers of a node
#define DINV(d, a0, a1, a2)                                                                           \
    const __global float *m_ = dinv + 6 * p;                                                          \
    const float d##0 = m_[0] * (a0) + m_[3] * (a1) + m_[5] * (a2);                                    \
    const float d##1 = m_[3] * (a0) + m_[1] * (a1) + m_[4] * (a2);                                    \
    const float d##2 = m_[5] * (a0) + m_[4] * (a1) + m_[2] * (a2);

// Values from the host's order. strips: the three rows of a node one after the other, else block by block
__kernel void fill(__global const int *restrict sptr, __global const int *restrict len, __global const int *restrict perm,
                   __global const int *restrict src, __global const float *restrict raw, __global float *restrict val, int slots, int strips)
{
    const int g = get_global_id(0);
    if (g >= slots || perm[g] < 0) return;
    const int n = len[g], b = sptr[g >> 5], l = g & 31;
    const __global float *from = raw + 9 * src[g];
    for (int k = 0; k < n; k++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                val[288 * (b + k) + 32 * (3 * i + j) + l] = strips ? from[3 * n * i + 3 * k + j] : from[9 * k + 3 * i + j];
}

__kernel void fill_h(__global const int *restrict sptr, __global const int *restrict len, __global const int *restrict perm,
                     __global const int *restrict src, __global const float *restrict raw, __global half *restrict val,
                     __global float *restrict scale, int slots)
{
    const int g = get_global_id(0);
    if (g >= slots || perm[g] < 0) return;
    const int n = len[g], b = sptr[g >> 5], l = g & 31;
    const __global float *from = raw + 9 * src[g];
    float top = 0.0f;
    for (int i = 0; i < 9 * n; i++) top = fmax(top, fabs(from[i]));
    const float by = top > 0.0f ? 1.0f / top : 0.0f;
    scale[g] = top;
    for (int k = 0; k < n; k++, from += 9) {
        for (int m = 0; m < 4; m++) vstore_half2(by * (float2)(from[2 * m], from[2 * m + 1]), 144 * (b + k) + 32 * m + l, val);
        vstore_half(by * from[8], 288 * (b + k) + 256 + l, val);
    }
}

__kernel void apply(SELL, __global const R *restrict x, __global R *restrict y, int slots)
{
    const int g = get_global_id(0);
    if (g >= slots) return;
    const int p = perm[g];
    if (p < 0) return;
    ROW(R, x)
    y[3 * p] = s0; y[3 * p + 1] = s1; y[3 * p + 2] = s2;
}

// t = r - A z
__kernel void residual_h(SELL_H, __global const float *restrict r, __global const float *restrict z, __global float *restrict t, int slots)
{
    const int g = get_global_id(0);
    if (g >= slots) return;
    const int p = perm[g];
    if (p < 0) return;
    ROW_H(z)
    t[3 * p] = r[3 * p] - s0; t[3 * p + 1] = r[3 * p + 1] - s1; t[3 * p + 2] = r[3 * p + 2] - s2;
}
__kernel void residual(SELL, __global const float *restrict r, __global const float *restrict z, __global float *restrict t, int slots)
{
    const int g = get_global_id(0);
    if (g >= slots) return;
    const int p = perm[g];
    if (p < 0) return;
    ROW(float, z)
    t[3 * p] = r[3 * p] - s0; t[3 * p + 1] = r[3 * p + 1] - s1; t[3 * p + 2] = r[3 * p + 2] - s2;
}

// out = z + w D^-1 (r - A z)
__kernel void smooth(SELL, __global const float *restrict dinv, __global const float *restrict r, __global const float *restrict z,
                     __global float *restrict out, float w, int slots)
{
    const int g = get_global_id(0);
    if (g >= slots) return;
    const int p = perm[g];
    if (p < 0) return;
    ROW(float, z)
    DINV(d, r[3 * p] - s0, r[3 * p + 1] - s1, r[3 * p + 2] - s2)
    out[3 * p] = z[3 * p] + w * d0; out[3 * p + 1] = z[3 * p + 1] + w * d1; out[3 * p + 2] = z[3 * p + 2] + w * d2;
}

// p = al D^-1 (r - A x) + be p, out = x + p
__kernel void cheb_h(SELL_H, __global const float *restrict dinv, __global const float *restrict r, __global const float *restrict x,
                   __global float *restrict pv, __global float *restrict out, float al, float be, int slots)
{
    const int g = get_global_id(0);
    if (g >= slots) return;
    const int p = perm[g];
    if (p < 0) return;
    ROW_H(x)
    DINV(d, r[3 * p] - s0, r[3 * p + 1] - s1, r[3 * p + 2] - s2)
    const float a = al * d0 + be * pv[3 * p], b = al * d1 + be * pv[3 * p + 1], c = al * d2 + be * pv[3 * p + 2];
    pv[3 * p] = a; pv[3 * p + 1] = b; pv[3 * p + 2] = c;
    out[3 * p] = x[3 * p] + a; out[3 * p + 1] = x[3 * p + 1] + b; out[3 * p + 2] = x[3 * p + 2] + c;
}

// out = w D^-1 r
__kernel void first(__global const float *restrict dinv, __global const float *restrict r, __global float *restrict out, float w, int nodes)
{
    const int p = get_global_id(0);
    if (p >= nodes) return;
    DINV(d, r[3 * p], r[3 * p + 1], r[3 * p + 2])
    out[3 * p] = w * d0; out[3 * p + 1] = w * d1; out[3 * p + 2] = w * d2;
}

// tet10 -> tet4: rc = P' t; mask: bit i of a node set where its dof i is fixed
__kernel void down(__global const int *restrict ptr, __global const int *restrict node, __global const float *restrict wt,
                   __global const uchar *restrict mask, __global const float *restrict t, __global float *restrict rc, int nodes)
{
    const int k = get_global_id(0);
    if (k >= nodes) return;
    float s0 = 0, s1 = 0, s2 = 0;
    for (int z = ptr[k]; z < ptr[k + 1]; z++) {
        const int p = 3 * node[z];
        const float w = wt[z];
        s0 += w * t[p]; s1 += w * t[p + 1]; s2 += w * t[p + 2];
    }
    const int m = mask[k];
    rc[3 * k] = m & 1 ? 0.0f : s0; rc[3 * k + 1] = m & 2 ? 0.0f : s1; rc[3 * k + 2] = m & 4 ? 0.0f : s2;
}

// tet4 -> tet10: z += P e. cmask masks e, mask the result
__kernel void up(__global const int *restrict c1, __global const int *restrict c2, __global const uchar *restrict mask,
                 __global const uchar *restrict cmask, __global const float *restrict e, __global float *restrict z, int nodes)
{
    const int p = get_global_id(0);
    if (p >= nodes) return;
    const int a = c1[p], m = mask[p];
    if (a < 0) return;
    const int b = c2[p] < 0 ? a : c2[p], ma = cmask[a], mb = cmask[b];
    for (int i = 0; i < 3; i++) {
        const float ea = (ma >> i) & 1 ? 0.0f : e[3 * a + i], eb = (mb >> i) & 1 ? 0.0f : e[3 * b + i];
        if (!((m >> i) & 1)) z[3 * p + i] += 0.5f * (ea + eb);
    }
}

// tet4 -> aggregates of k rows at base: f = P' t, first in pieces of a few nodes, as an aggregate may have hundreds
__kernel void agg_part(__global const int *restrict piece, __global const int *restrict tnode, __global const int *restrict tblk,
                       __global const float *restrict pv, __global const float *restrict t, __global float *restrict part, int k, int pieces)
{
    const int a = get_global_id(0);
    if (a >= pieces) return;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int w = piece[a]; w < piece[a + 1]; w++) {
        const __global float *v = pv + 3 * k * tblk[w];
        const int p = 3 * tnode[w];
        const float x0 = t[p], x1 = t[p + 1], x2 = t[p + 2];
        for (int c = 0; c < k; c++) s[c] += v[c] * x0 + v[k + c] * x1 + v[2 * k + c] * x2;
    }
    for (int c = 0; c < k; c++) part[k * a + c] = s[c];
}

__kernel void agg_down(__global const int *restrict of, __global const float *restrict part, __global const int *restrict base,
                       __global const int *restrict nk, __global float *restrict f, int k, int aggs)
{
    const int a = get_global_id(0);
    if (a >= aggs) return;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = of[a]; i < of[a + 1]; i++)
        for (int c = 0; c < k; c++) s[c] += part[k * i + c];
    for (int c = 0; c < nk[a]; c++) f[base[a] + c] = s[c];
}

// x += P u
__kernel void agg_up(__global const int *restrict ptr, __global const int *restrict agg, __global const int *restrict base,
                     __global const int *restrict nk, __global const float *restrict pv, __global const float *restrict u,
                     __global float *restrict x, int k, int nodes)
{
    const int p = get_global_id(0);
    if (p >= nodes) return;
    float s0 = 0, s1 = 0, s2 = 0;
    for (int e = ptr[p]; e < ptr[p + 1]; e++) {
        const __global float *v = pv + 3 * k * e;
        const int a = agg[e], b = base[a], n = nk[a];
        for (int c = 0; c < n; c++) { const float y = u[b + c]; s0 += v[c] * y; s1 += v[k + c] * y; s2 += v[2 * k + c] * y; }
    }
    x[3 * p] += s0; x[3 * p + 1] += s1; x[3 * p + 2] += s2;
}

// u = M f with a dense symmetric M, ld (a multiple of 64) numbers per row. A group takes four rows, 16 work items each
__kernel void dense(__global const float *restrict M, __global const float *restrict f, __global float *restrict u, int n, int ld)
{
    __local float part[64];
    const int me = get_local_id(0), i = 4 * (int)get_group_id(0) + (me >> 4);
    float s = 0;
    if (i < n) {
        const __global float *m = M + (size_t)ld * i;
        for (int j = 4 * (me & 15); j < n; j += 64) {
            if (j + 4 <= n) s += dot(vload4(0, m + j), vload4(0, f + j));
            else for (int c = j; c < n; c++) s += m[c] * f[c];
        }
    }
    part[me] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if ((me & 15) || i >= n) return;
    for (int j = 1; j < 16; j++) s += part[me + j];
    u[i] = s;
}

// ---------------------------------------------------------------- the tangent without a matrix
// Port of the float32 kernels of nl_kernel.h, one work item per lane of a block of eight; vector v of block b at
// 8 (ns b + v) + lane. to: place of each nodal force (three numbers) in F, where those of a node stand side by side. sm: one state for all four points, as the smoother of the host has it.
#define GB4 0.5527864045000420f
#define CB4 (GB4 - 1.0f)
#define S4 1.788854381999832f
__constant int NA[4] = {0, 4, 6, 7}, NB[4] = {4, 1, 5, 8}, NC[4] = {6, 5, 2, 9}, ND[4] = {7, 8, 9, 3};

// A group of 64 work items is a patch of eight blocks side by side. It takes the motion of its nodes to local memory, node[] of
// pp[patch] on, and leaves there the forces of its elements; what a node gets from the patch goes to its place in F. lc: the
// nodes of an element within the patch, -1: a lane without one. The forces of node k are those at le[] from ls[] to ls[] of k + 1
#define EL_IN                                                                                         \
    const int e = get_global_id(0), me = e & 63, patch = e >> 6;                                      \
    const int b = e >> 3, l = e & 7;                                                                  \
    const int n0 = pp[patch], nn = pp[patch + 1] - n0;                                                \
    __local float lf[1920];                                                                           \
    for (int k = me; k < nn; k += 64) {                                                               \
        const int c = node[n0 + k];                                                                   \
        lx[3 * k] = x[c]; lx[3 * k + 1] = x[c + 1]; lx[3 * k + 2] = x[c + 2];                         \
    }                                                                                                 \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                     \
    lc += 80 * b + l;                                                                                 \
    if (e < lanes && lc[0] != 0xffff) {                                                               \
    float3 u[10], f[10], ps[3];                                                                       \
    {   /* without the motion of the first node: that costs the strains no digits then */             \
        const int c0 = 3 * lc[0];                                                                     \
        const R o0 = lx[c0], o1 = lx[c0 + 1], o2 = lx[c0 + 2];                                        \
        u[0] = (float3)(0.0f);                                                                        \
        for (int a = 1; a < 10; a++) {                                                                \
            const int c = 3 * lc[8 * a];                                                              \
            u[a] = (float3)((float)(lx[c] - o0), (float)(lx[c + 1] - o1), (float)(lx[c + 2] - o2));   \
        }                                                                                             \
    }
#define EL_RB                                                                                         \
    const float3 b0 = GB4 * (u[4] + u[6] + u[7]) + CB4 * u[0];                                        \
    const float3 rb0 = CB4 * u[1] + GB4 * (u[4] + u[5] + u[8]) - b0;                                  \
    const float3 rb1 = CB4 * u[2] + GB4 * (u[5] + u[6] + u[9]) - b0;                                  \
    const float3 rb2 = CB4 * u[3] + GB4 * (u[7] + u[8] + u[9]) - b0;                                  \
    for (int a = 0; a < 10; a++) f[a] = (float3)(0.0f);                                               \
    ps[0] = ps[1] = ps[2] = (float3)(0.0f);
// Columns h0, h1, h2 of the gradient at point g, J by rows
#define GP_GRAD                                                                                       \
    const float3 r0 = rb0 + S4 * (u[NB[g]] - u[NA[g]]);                                               \
    const float3 r1 = rb1 + S4 * (u[NC[g]] - u[NA[g]]);                                               \
    const float3 r2 = rb2 + S4 * (u[ND[g]] - u[NA[g]]);                                               \
    const float3 h0 = r0 * J[0] + r1 * J[3] + r2 * J[6];                                              \
    const float3 h1 = r0 * J[1] + r1 * J[4] + r2 * J[7];                                              \
    const float3 h2 = r0 * J[2] + r1 * J[5] + r2 * J[8];
// The forces of the stress with columns t0, t1, t2
#define GP_PUSH                                                                                       \
    const float3 q1 = t0 * J[0] + t1 * J[1] + t2 * J[2];                                              \
    const float3 q2 = t0 * J[3] + t1 * J[4] + t2 * J[5];                                              \
    const float3 q3 = t0 * J[6] + t1 * J[7] + t2 * J[8];                                              \
    ps[0] += q1; ps[1] += q2; ps[2] += q3;                                                            \
    f[NA[g]] -= S4 * (q1 + q2 + q3); f[NB[g]] += S4 * q1; f[NC[g]] += S4 * q2; f[ND[g]] += S4 * q3;
#define EL_END                                                                                        \
    {                                                                                                 \
        const float3 q1 = ps[0], q2 = ps[1], q3 = ps[2], q0 = -(q1 + q2 + q3);                        \
        f[0] += CB4 * q0; f[1] += CB4 * q1; f[2] += CB4 * q2; f[3] += CB4 * q3;                       \
        const float3 t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0);             \
        f[4] += t01; f[9] -= t01; f[5] += t12; f[7] -= t12; f[6] += t20; f[8] -= t20;                 \
    }
#define EL_OUT                                                                                        \
        for (int a = 0; a < 10; a++) vstore3(f[a], 10 * me + a, lf);                                  \
    }                                                                                                 \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                     \
    ls += n0 + patch; le += 640 * patch;                                                              \
    for (int k = me; k < nn; k += 64) {                                                               \
        float3 s = (float3)(0.0f);                                                                    \
        for (int i = ls[k]; i < ls[k + 1]; i++) s += vload3(le[i], lf);                               \
        vstore3(s, to[n0 + k], F);                                                                    \
    }
#define V8(p, v) p[8 * (v) + l]
#define LOADJ(p, v) const float J[9] = {V8(p, v), V8(p, v + 1), V8(p, v + 2), V8(p, v + 3), V8(p, v + 4), V8(p, v + 5), V8(p, v + 6), V8(p, v + 7), V8(p, v + 8)};
#define EL_ARGS __global const int *restrict pp, __global const int *restrict node, __global const int *restrict to, __global const ushort *restrict lc, \
                __global const ushort *restrict ls, __global const ushort *restrict le, __local R *restrict lx, __global const R *restrict x, __global float *restrict F

// Isotropic, F = I. turn: with the mean F of the element around it, the smoother of large deflection
__kernel void el_lin(EL_ARGS, __global const float *restrict ji, __global const float *restrict wl, __global const float *restrict wm,
                     __global const float *restrict st, int curved, int turn, int lanes)
{
    EL_IN
    float3 F0 = (float3)(0.0f), F1 = F0, F2 = F0; // rows
    if (turn) {
        const __global float *s = st + 72 * b;
        F0 = (float3)(V8(s, 0), V8(s, 1), V8(s, 2)); F1 = (float3)(V8(s, 3), V8(s, 4), V8(s, 5)); F2 = (float3)(V8(s, 6), V8(s, 7), V8(s, 8));
        for (int a = 1; a < 10; a++) u[a] = F0 * u[a].x + F1 * u[a].y + F2 * u[a].z;
    }
    EL_RB
    const int nw = curved ? 4 : 1;
    for (int g = 0; g < 4; g++) {
        const int c = curved ? g : 0;
        const __global float *j = ji + 8 * 9 * (nw * b + c);
        LOADJ(j, 0)
        GP_GRAD
        const float la = V8(wl, nw * b + c), mu = V8(wm, nw * b + c), tr = la * (h0.x + h1.y + h2.z);
        const float s01 = mu * (h1.x + h0.y), s12 = mu * (h2.y + h1.z), s02 = mu * (h2.x + h0.z);
        const float3 t0 = (float3)(tr + 2.0f * mu * h0.x, s01, s02), t1 = (float3)(s01, tr + 2.0f * mu * h1.y, s12), t2 = (float3)(s02, s12, tr + 2.0f * mu * h2.z);
        GP_PUSH
    }
    EL_END
    if (turn) for (int a = 0; a < 10; a++) f[a] = (float3)(dot(F0, f[a]), dot(F1, f[a]), dot(F2, f[a]));
    EL_OUT
}

__kernel void el_svk(EL_ARGS, __global const float *restrict ji, __global const float *restrict wl, __global const float *restrict wm,
                     __global const float *restrict st, int curved, int lanes)
{
    EL_IN
    EL_RB
    const int nw = curved ? 4 : 1;
    for (int g = 0; g < 4; g++) {
        const int c = curved ? g : 0;
        const __global float *j = ji + 8 * 9 * (nw * b + c), *s = st + 8 * (60 * b + 15 * g);
        LOADJ(j, 0)
        GP_GRAD
        const float la = V8(wl, nw * b + c), mu = V8(wm, nw * b + c);
        const float3 F0 = (float3)(V8(s, 0), V8(s, 3), V8(s, 6)), F1 = (float3)(V8(s, 1), V8(s, 4), V8(s, 7)), F2 = (float3)(V8(s, 2), V8(s, 5), V8(s, 8)); // columns
        const float s00 = V8(s, 9), s11 = V8(s, 10), s22 = V8(s, 11), s01 = V8(s, 12), s12 = V8(s, 13), s02 = V8(s, 14);
        const float e00 = dot(F0, h0), e11 = dot(F1, h1), e22 = dot(F2, h2);
        const float tr = la * (e00 + e11 + e22);
        const float d00 = tr + 2.0f * mu * e00, d11 = tr + 2.0f * mu * e11, d22 = tr + 2.0f * mu * e22;
        const float d01 = mu * (dot(F0, h1) + dot(h0, F1)), d12 = mu * (dot(F1, h2) + dot(h1, F2)), d02 = mu * (dot(F0, h2) + dot(h0, F2));
        const float3 t0 = F0 * d00 + F1 * d01 + F2 * d02 + h0 * s00 + h1 * s01 + h2 * s02;
        const float3 t1 = F0 * d01 + F1 * d11 + F2 * d12 + h0 * s01 + h1 * s11 + h2 * s12;
        const float3 t2 = F0 * d02 + F1 * d12 + F2 * d22 + h0 * s02 + h1 * s12 + h2 * s22;
        GP_PUSH
    }
    EL_END
    EL_OUT
}
// The mean F of an element
__kernel void svk_mean(__global const float *restrict st, __global float *restrict st_sm, int lanes)
{
    const int e = get_global_id(0);
    if (e >= lanes) return;
    const int b = e >> 3, l = e & 7;
    const __global float *s = st + 8 * 60 * b;
    for (int k = 0; k < 9; k++) st_sm[8 * (9 * b + k) + l] = 0.25f * ((V8(s, k) + V8(s, 15 + k)) + (V8(s, 30 + k) + V8(s, 45 + k)));
}

// The spatial form of nl_kernel.h: b~ 9..14 as 00 11 22 01 12 02, c1 15, m3 16
#define SPATIAL(s)                                                                                    \
    const float b00 = V8(s, 9), b11 = V8(s, 10), b22 = V8(s, 11), b01 = V8(s, 12), b12 = V8(s, 13), b02 = V8(s, 14); \
    const float c1 = V8(s, 15), m3 = V8(s, 16);                                                       \
    const float s01 = h1.x + h0.y, s12 = h2.y + h1.z, s02 = h2.x + h0.z, tr = h0.x + h1.y + h2.z;     \
    const float ab = (-2.0f / 3.0f) * tr;                                                             \
    const float ai = c1 * tr + (-2.0f / 3.0f) * (b00 * h0.x + b11 * h1.y + b22 * h2.z + b01 * s01 + b12 * s12 + b02 * s02); \
    const float3 l0 = h0 + (float3)(ab, 0.0f, 0.0f), l1 = h1 + (float3)(0.0f, ab, 0.0f), l2 = h2 + (float3)(0.0f, 0.0f, ab); \
    float3 t0 = l0 * b00 + l1 * b01 + l2 * b02 + m3 * (float3)(h0.x, h1.x, h2.x);                     \
    float3 t1 = l0 * b01 + l1 * b11 + l2 * b12 + m3 * (float3)(h0.y, h1.y, h2.y);                     \
    float3 t2 = l0 * b02 + l1 * b12 + l2 * b22 + m3 * (float3)(h0.z, h1.z, h2.z);                     \
    t0.x += ai; t1.y += ai; t2.z += ai;

__kernel void el_nh(EL_ARGS, __global const float *restrict st, int sm, int lanes)
{
    EL_IN
    EL_RB
    for (int g = 0; g < 4; g++) {
        const __global float *s = st + 8 * 17 * (sm ? b : 4 * b + g);
        LOADJ(s, 0)
        GP_GRAD
        SPATIAL(s)
        GP_PUSH
    }
    EL_END
    EL_OUT
}

// m~ 17..22, n 23..28
// head: 17 vectors of each point and of the smoother, five sets per block. Blocks that yield (slot >= 0) have 12 more of each
__kernel void el_pl(EL_ARGS, __global const float *restrict head, __global const int *restrict slot, __global const float *restrict more, int sm, int lanes)
{
    EL_IN
    EL_RB
    const int k = slot[b];
    for (int g = 0; g < 4; g++) {
        const int c = sm ? 4 : g;
        const __global float *s = head + 8 * 17 * (5 * b + c);
        LOADJ(s, 0)
        GP_GRAD
        SPATIAL(s)
        if (k >= 0) {
            const __global float *m = more + 8 * 12 * (5 * k + c);
            const float ml = V8(m, 0) * h0.x + V8(m, 1) * h1.y + V8(m, 2) * h2.z + V8(m, 3) * s01 + V8(m, 4) * s12 + V8(m, 5) * s02;
            const float n00 = V8(m, 6), n11 = V8(m, 7), n22 = V8(m, 8), n01 = V8(m, 9), n12 = V8(m, 10), n02 = V8(m, 11);
            t0 += ml * (float3)(n00, n01, n02); t1 += ml * (float3)(n01, n11, n12); t2 += ml * (float3)(n02, n12, n22);
        }
        GP_PUSH
    }
    EL_END
    EL_OUT
}

// Small deflection, straight: J, then 9 numbers for the smoother and 9 per point. yields 0: J, lam, mu are all there is
// head: J, lambda, mu. Blocks that yield (slot >= 0) have lambda, mu, the factor and the direction, for the smoother and each point
__kernel void el_pls(EL_ARGS, __global const float *restrict head, __global const int *restrict slot, __global const float *restrict more, int sm, int lanes)
{
    EL_IN
    EL_RB
    const __global float *s = head + 8 * 11 * b;
    LOADJ(s, 0)
    const int k = slot[b];
    for (int g = 0; g < 4; g++) {
        GP_GRAD
        const __global float *m = k < 0 ? s + 8 * 9 : more + 8 * (45 * k + (sm ? 0 : 9 + 9 * g));
        const float la = V8(m, 0), mu = V8(m, 1), g01 = h1.x + h0.y, g12 = h2.y + h1.z, g02 = h2.x + h0.z;
        const float tr = la * (h0.x + h1.y + h2.z);
        float s00 = tr + 2.0f * mu * h0.x, s11 = tr + 2.0f * mu * h1.y, s22 = tr + 2.0f * mu * h2.z, s01 = mu * g01, s12 = mu * g12, s02 = mu * g02;
        if (k >= 0) {
            const float n0 = V8(m, 3), n1 = V8(m, 4), n2 = V8(m, 5), n3 = V8(m, 6), n4 = V8(m, 7), n5 = V8(m, 8);
            const float ne = V8(m, 2) * (n0 * h0.x + n1 * h1.y + n2 * h2.z + n3 * g01 + n4 * g12 + n5 * g02);
            s00 -= ne * n0; s11 -= ne * n1; s22 -= ne * n2; s01 -= ne * n3; s12 -= ne * n4; s02 -= ne * n5;
        }
        const float3 t0 = (float3)(s00, s01, s02), t1 = (float3)(s01, s11, s12), t2 = (float3)(s02, s12, s22);
        GP_PUSH
    }
    EL_END
    EL_OUT
}

// Contact points of twelve nodes (nonlinear.hpp, PackedTangent), number v of point p at 32 (32-block * numbers + v) + lane.
// By patches of 64 points as the elements above: lc 12 x 64 per patch, to: places in C, those of a node side by side
#define P32(a, v) a[32 * (v) + l]
#define V3(a, v) (float3)(P32(a, v), P32(a, v + 1), P32(a, v + 2))
__kernel void ct_points(__global const int *restrict pp, __global const int *restrict node, __global const int *restrict to, __global const ushort *restrict lc,
                        __global const ushort *restrict ls, __global const ushort *restrict le, __local R *restrict lx,
                        __global const float *restrict s, __global const float *restrict h, __global const R *restrict x, __global float *restrict C, int points)
{
    const int p = get_global_id(0), me = p & 63, patch = p >> 6;
    const int l = p & 31, b = 32 * (p >> 5);
    const int n0 = pp[patch], nn = pp[patch + 1] - n0;
    __local float lf[2304];
    for (int k = me; k < nn; k += 64) {
        const int c = 3 * node[n0 + k];
        lx[3 * k] = x[c]; lx[3 * k + 1] = x[c + 1]; lx[3 * k + 2] = x[c + 2];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (p < points) {
    lc += 768 * patch + me; s += 26 * b; h += 31 * b;
    const float xi = P32(s, 6), et = P32(s, 7), ze = 1.0f - xi - et;
    const float N[6] = {ze * (2.0f * ze - 1.0f), xi * (2.0f * xi - 1.0f), et * (2.0f * et - 1.0f), 4.0f * ze * xi, 4.0f * xi * et, 4.0f * et * ze};
    const float D0[6] = {1.0f - 4.0f * ze, 4.0f * xi - 1.0f, 0.0f, 4.0f * (ze - xi), 4.0f * et, -4.0f * et};
    const float D1[6] = {1.0f - 4.0f * ze, 0.0f, 4.0f * et - 1.0f, -4.0f * xi, 4.0f * xi, 4.0f * (ze - et)};
    const int flags = (int)P32(s, 25), first = lc[0] == 0xffff ? 0 : 3 * lc[0]; // the slave weights have the sum of N, D0 and D1 have none
    const R o0 = lx[first], o1 = lx[first + 1], o2 = lx[first + 2];
    float3 dv = (float3)(0.0f), d0 = dv, d1 = dv;
    for (int a = 0; a < 12; a++) {
        const int c = 3 * lc[64 * a];
        if (c == 3 * 0xffff) continue;
        const float3 u = (float3)((float)(lx[c] - o0), (float)(lx[c + 1] - o1), (float)(lx[c + 2] - o2));
        if (a < 6) dv += P32(s, a) * u;
        else { dv -= N[a - 6] * u; d0 += D0[a - 6] * u; d1 += D1[a - 6] * u; }
    }
    const float3 n = V3(s, 8), t0 = V3(s, 11), t1 = V3(s, 14);
    const float z0 = dot(dv, n);
    float3 f = P32(s, 17) * z0 * n, q0 = (float3)(0.0f), q1 = q0;
    float z1 = 0.0f, z2 = 0.0f, z3 = 0.0f, z4 = 0.0f;
    const float g = P32(s, 24);
    if (flags & 1) {
        const float m11 = P32(s, 18), m12 = P32(s, 19), m22 = P32(s, 20), m13 = P32(s, 21), m14 = P32(s, 22), m24 = P32(s, 23);
        z1 = dot(dv, t0); z2 = dot(dv, t1); z3 = dot(d0, n); z4 = dot(d1, n);
        const float h0 = m13 * z3 + m14 * z4, h1 = m14 * z3 + m24 * z4;
        f += (m11 * z1 + m12 * z2 + h0) * t0 + (m12 * z1 + m22 * z2 + h1) * t1;
        q0 = (m13 * z1 + m14 * z2 + g * h0) * n;
        q1 = (m14 * z1 + m24 * z2 + g * h1) * n;
    }
    if (flags & 2) {
        float dx = 0.0f, de = 0.0f;
        float3 dt = dv;
        if (flags & 1) {
            const float r0 = z1 + g * z3, r1 = z2 + g * z4;
            dx = P32(h, 0) * r0 + P32(h, 1) * r1;
            de = P32(h, 1) * r0 + P32(h, 2) * r1;
            dt -= V3(h, 22) * dx + V3(h, 25) * de;
        }
        dt = P32(h, 9) * (dt - dot(dt, n) * n);
        if (flags & 1) {
            const float c0 = z3 + P32(h, 6) * dx + P32(h, 7) * de, c1 = z4 + P32(h, 7) * dx + P32(h, 8) * de;
            const float3 dn = -(P32(h, 3) * c0 + P32(h, 4) * c1) * t0 - (P32(h, 4) * c0 + P32(h, 5) * c1) * t1;
            dt -= dot(V3(h, 19), dn) * n + P32(h, 12) * dn;
        }
        if (flags & 4) {
            const float3 off = V3(h, 28);
            dt = P32(h, 10) * (dt - dot(dt, off) * off) - P32(h, 11) * z0 * V3(h, 13);
        }
        f += dt;
        q0 -= dx * V3(h, 16);
        q1 -= de * V3(h, 16);
    }
    for (int a = 0; a < 12; a++) vstore3(a < 6 ? P32(s, a) * f : D0[a - 6] * q0 + D1[a - 6] * q1 - N[a - 6] * f, 12 * me + a, lf);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ls += n0 + patch; le += 768 * patch;
    for (int k = me; k < nn; k += 64) {
        float3 f = (float3)(0.0f);
        for (int i = ls[k]; i < ls[k + 1]; i++) f += vload3(le[i], lf);
        vstore3(f, to[n0 + k], C);
    }
}

// Their sum at each node goes to the last place of the node in F. clear: zero instead
__kernel void ct_nodes(__global const int *restrict ptr, __global const int *restrict last, __global const float *restrict C, __global float *restrict F,
                       int clear, int nodes)
{
    const int k = get_global_id(0);
    if (k >= nodes) return;
    float3 s = (float3)(0.0f);
    if (!clear) for (int i = ptr[k]; i < ptr[k + 1]; i++) s += vload3(i, C);
    vstore3(s, last[k], F);
}

__kernel void zero(__global float *restrict v, int n) { const int i = get_global_id(0); if (i < n) v[i] = 0.0f; }

// ---------------------------------------------------------------- springs and tied nodes
// The last place in F of the nodes that something below adds to, before the contact writes there
__kernel void nd_clear(__global const int *restrict last, __global float *restrict F, int n)
{
    const int k = get_global_id(0);
    if (k < n) vstore3((float3)(0.0f), last[k], F);
}

// PackedTangent::Spring, those of node[i] at ptr[i], ptr[i] + 1, ...; other: the other node and the shift
__kernel void sp_nodes(__global const int *restrict ptr, __global const int *restrict node, __global const int *restrict last, __global const int *restrict other,
                       __global const float *restrict K, __global const R *restrict x, __global float *restrict F, int n)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    const int p = 3 * node[i];
    float3 s = vload3(last[i], F);
    for (int z = ptr[i]; z < ptr[i + 1]; z++) {
        const int o = 3 * other[2 * z], h = other[2 * z + 1];
        float d[3];
        for (int c = 0; c < 3; c++) d[c] = (float)(o < 0 ? x[p + c] : x[p + c] - x[o + (c + h) % 3]);
        const float3 u = (float3)(d[0], d[1], d[2]);
        s += (float3)(dot(vload3(3 * z, K), u), dot(vload3(3 * z + 1, K), u), dot(vload3(3 * z + 2, K), u));
    }
    vstore3(s, last[i], F);
}

// Tied nodes: slave k = node[k] follows the nodes q[ptr[k]..] with the weights w, three per term, in the directions of on[k];
// none of those follows another one in that direction. Of the vector x into xt, else the same
__kernel void tie_fill(__global const int *restrict node, __global const uchar *restrict on, __global const int *restrict ptr, __global const int *restrict q,
                       __global const float *restrict w, __global const R *restrict x, __global R *restrict xt, int n)
{
    const int k = get_global_id(0);
    if (k >= n) return;
    R s[3] = {0, 0, 0};
    for (int z = ptr[k]; z < ptr[k + 1]; z++) for (int d = 0; d < 3; d++) s[d] += w[3 * z + d] * x[3 * q[z] + d];
    for (int d = 0; d < 3; d++) if ((on[k] >> d) & 1) xt[3 * node[k] + d] = s[d];
}
// Forces: those of the slaves aside, then to the nodes they follow, from[ptr[i]..] = the slaves of the node with the place to[i]
__kernel void tie_sum(__global const int *restrict node, __global const int *restrict places, __global const float *restrict F, __global float *restrict T, int n)
{
    const int k = get_global_id(0);
    if (k >= n) return;
    float3 s = (float3)(0.0f);
    for (int i = places[node[k]]; i < places[node[k] + 1]; i++) s += vload3(i, F);
    vstore3(s, k, T);
}
__kernel void tie_give(__global const int *restrict to, __global const int *restrict ptr, __global const int *restrict from, __global const float *restrict w,
                       __global const float *restrict T, __global float *restrict F, int n)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    float3 s = vload3(to[i], F);
    for (int z = ptr[i]; z < ptr[i + 1]; z++) s += vload3(z, w) * vload3(from[z], T);
    vstore3(s, to[i], F);
}
// The same between the levels, for tet4 nodes. mask of tie_down: fixed and tied dofs; of tie_up: fixed ones
__kernel void tie_take(__global const int *restrict node, __global const float *restrict rc, __global float *restrict T, int n)
{
    const int k = get_global_id(0);
    if (k < n) vstore3(vload3(node[k], rc), k, T);
}
__kernel void tie_down(__global const int *restrict to, __global const int *restrict ptr, __global const int *restrict from, __global const float *restrict w,
                       __global const uchar *restrict mask, __global const float *restrict T, __global float *restrict rc, int n)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    float3 s = vload3(to[i], rc);
    for (int z = ptr[i]; z < ptr[i + 1]; z++) s += vload3(z, w) * vload3(from[z], T);
    const int m = mask[to[i]];
    vstore3((float3)(m & 1 ? 0.0f : s.x, m & 2 ? 0.0f : s.y, m & 4 ? 0.0f : s.z), to[i], rc);
}
__kernel void tie_up(__global const int *restrict node, __global const uchar *restrict on, __global const int *restrict ptr, __global const int *restrict q,
                     __global const float *restrict w, __global const uchar *restrict mask, __global float *restrict e, int n)
{
    const int k = get_global_id(0);
    if (k >= n) return;
    float s[3] = {0, 0, 0};
    for (int z = ptr[k]; z < ptr[k + 1]; z++)
        for (int d = 0; d < 3; d++) if (!((mask[q[z]] >> d) & 1)) s[d] += w[3 * z + d] * e[3 * q[z] + d];
    for (int d = 0; d < 3; d++) if ((on[k] >> d) & 1) e[3 * node[k] + d] = s[d];
}

// The products from the forces of the elements; a fixed dof keeps md x
#define ND_SUM                                                                                        \
    const int p = get_global_id(0);                                                                   \
    if (p >= nodes) return;                                                                           \
    float3 s = (float3)(0.0f);                                                                        \
    for (int i = ptr[p]; i < ptr[p + 1]; i++) s += vload3(i, F);                                      \
    const int m = mask[p];
__kernel void nd_apply(__global const int *restrict ptr, __global const float *restrict F, __global const uchar *restrict mask, __global const R *restrict x,
                       __global R *restrict y, float md, int nodes)
{
    ND_SUM
    y[3 * p] = m & 1 ? md * x[3 * p] : (R)s.x;
    y[3 * p + 1] = m & 2 ? md * x[3 * p + 1] : (R)s.y;
    y[3 * p + 2] = m & 4 ? md * x[3 * p + 2] : (R)s.z;
}

__kernel void nd_residual(__global const int *restrict ptr, __global const float *restrict F, __global const uchar *restrict mask,
                          __global const float *restrict r, __global float *restrict t, int nodes)
{
    ND_SUM
    t[3 * p] = m & 1 ? 0.0f : r[3 * p] - s.x; t[3 * p + 1] = m & 2 ? 0.0f : r[3 * p + 1] - s.y; t[3 * p + 2] = m & 4 ? 0.0f : r[3 * p + 2] - s.z;
}

__kernel void nd_smooth(__global const int *restrict ptr, __global const float *restrict F, __global const uchar *restrict mask,
                        __global const float *restrict dinv, __global const float *restrict r, __global const float *restrict z,
                        __global float *restrict out, float w, int nodes)
{
    ND_SUM
    DINV(d, m & 1 ? 0.0f : r[3 * p] - s.x, m & 2 ? 0.0f : r[3 * p + 1] - s.y, m & 4 ? 0.0f : r[3 * p + 2] - s.z)
    out[3 * p] = m & 1 ? 0.0f : z[3 * p] + w * d0; out[3 * p + 1] = m & 2 ? 0.0f : z[3 * p + 1] + w * d1; out[3 * p + 2] = m & 4 ? 0.0f : z[3 * p + 2] + w * d2;
}

// ---------------------------------------------------------------- vectors
// Sums: 64 groups of 64 items, each item every 4096th entry; the 64 parts are added up by whoever reads them, so the
// device and the host see the same number.
#define EACH for (int i = get_global_id(0); i < n; i += 4096)
#define GROUP_SUM(var, at)                                                                            \
    loc[get_local_id(0)] = var;                                                                       \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                     \
    if (get_local_id(0) == 0) { double t_ = 0; for (int i_ = 0; i_ < 64; i_++) t_ += loc[i_]; S[(at) + get_group_id(0)] = t_; } \
    barrier(CLK_LOCAL_MEM_FENCE);
double parts(__global const double *S, int at) { double t = 0; for (int i = 0; i < 64; i++) t += S[at + i]; return t; }
// Places in S: z'q, d'q, d'r, r'r
#define ZQ 0
#define DQ 64
#define DR 128
#define RR 192
// 1 after a step that could not be taken: the ones already on their way after it leave x alone too
#define STOP 256

__kernel void cg_zq(__global const float *restrict z, __global const R *restrict q, __global double *restrict S, __local double *loc, int n)
{
    double s = 0;
    EACH s += (double)z[i] * (double)q[i];
    GROUP_SUM(s, ZQ)
}

__kernel void cg_dir(__global const float *restrict z, __global R *restrict d, __global double *restrict S, int start, int n)
{
    const R be = start ? (R)0 : (R)(-parts(S, ZQ) / parts(S, DQ));
    if (start && get_global_id(0) == 0) S[STOP] = 0;
    if (start) EACH d[i] = (R)z[i];
    else EACH d[i] = (R)z[i] + be * d[i];
}

__kernel void cg_dq(__global const R *restrict d, __global const R *restrict q, __global const R *restrict r, __global double *restrict S,
                    __local double *loc, int n)
{
    double a = 0, b = 0;
    EACH { const double di = (double)d[i]; a += di * (double)q[i]; b += di * (double)r[i]; }
    GROUP_SUM(a, DQ)
    GROUP_SUM(b, DR)
}

// x += a d, r -= a q, rf = r; no step where the direction is of no use
__kernel void cg_step(__global double *restrict x, __global R *restrict r, __global float *restrict rf, __global const R *restrict d,
                      __global const R *restrict q, __global double *restrict S, __local double *loc, int n)
{
    const double dq = parts(S, DQ), dr = parts(S, DR);
    const bool go = dq > 0 && dr > 0;
    const R a = go && S[STOP] == 0 ? (R)(dr / dq) : (R)0;
    if (!go && get_local_id(0) == 0) S[STOP] = 1; // the other groups take no step either way
    double s = 0;
    EACH {
        x[i] += (double)(a * d[i]);
        const R t = r[i] - a * q[i];
        r[i] = t;
        rf[i] = (float)t;
        s += (double)t * (double)t;
    }
    GROUP_SUM(s, RR)
}

// H[j] of the basis V (n numbers per vector) against w, and w'w behind them; first the parts in G
__kernel void gm_dot(__global const float *restrict V, __global const R *restrict w, __global double *restrict G, __local double *loc,
                     int nv, int n)
{
    const int l = get_local_id(0), grp = get_group_id(0);
    int j = 0;
    for (; j + 3 < nv; j += 4) {
        const __global float *v = V + (size_t)j * n;
        double a = 0, b = 0, c = 0, d = 0;
        EACH {
            const double wi = (double)w[i];
            a += (double)v[i] * wi; b += (double)v[(size_t)n + i] * wi; c += (double)v[2 * (size_t)n + i] * wi; d += (double)v[3 * (size_t)n + i] * wi;
        }
        loc[64 * j + l] = a; loc[64 * j + 64 + l] = b; loc[64 * j + 128 + l] = c; loc[64 * j + 192 + l] = d;
    }
    for (; j < nv; j++) {
        const __global float *v = V + (size_t)j * n;
        double a = 0;
        EACH a += (double)v[i] * (double)w[i];
        loc[64 * j + l] = a;
    }
    double s = 0;
    EACH s += (double)w[i] * (double)w[i];
    loc[64 * nv + l] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    // item l adds up column l of the parts
    if (l <= nv) { double t = 0; for (int i = 0; i < 64; i++) t += loc[64 * l + i]; G[64 * l + grp] = t; }
}

__kernel void gm_sum(__global const double *restrict G, __global double *restrict H, int nv)
{
    const int j = get_global_id(0);
    if (j < nv) H[j] = parts(G, 64 * j);
}

// w -= V H, its square sum in S
__kernel void gm_sub(__global const float *restrict V, __global const double *restrict H, __global R *restrict w, __global double *restrict S,
                     __local double *loc, int nv, int n)
{
    double s = 0;
    R h[32];
    for (int j = 0; j < nv; j++) h[j] = (R)H[j];
    EACH {
        R t = w[i];
        for (int j = 0; j < nv; j++) t -= h[j] * (R)V[(size_t)j * n + i];
        w[i] = t;
        s += (double)t * (double)t;
    }
    GROUP_SUM(s, RR)
}

// V[j] = s w, and the same in out for the cycle that follows
__kernel void gm_keep(__global const R *restrict w, __global float *restrict V, __global float *restrict out, double s, int j, int n)
{
    __global float *v = V + (size_t)j * n;
    EACH { const float t = (float)(s * (double)w[i]); v[i] = t; out[i] = t; }
}

// The same with 1 / |w| from the square sum in S
__kernel void gm_next(__global const R *restrict w, __global float *restrict V, __global float *restrict out, __global const double *restrict S, int j, int n)
{
    __global float *v = V + (size_t)j * n;
    const double s = 1.0 / sqrt(parts(S, RR));
    EACH { const float t = (float)(s * (double)w[i]); v[i] = t; out[i] = t; }
}

// x += y0 a + y1 b + y2 c + y3 d
__kernel void add4(__global double *restrict x, __global const float *restrict a, __global const float *restrict b, __global const float *restrict c,
                   __global const float *restrict d, float y0, float y1, float y2, float y3, int n)
{
    EACH x[i] += (double)(y0 * a[i] + y1 * b[i] + y2 * c[i] + y3 * d[i]);
}

__kernel void widen(__global const float *restrict from, __global double *restrict to, int n) { EACH to[i] = (double)from[i]; }
__kernel void narrow(__global const double *restrict from, __global float *restrict to, int n) { EACH to[i] = (float)from[i]; }

// r = rf = b - w, w = A x in double precision, and its square sum in S
__kernel void rest(__global const double *restrict b, __global const double *restrict w, __global R *restrict r, __global float *restrict rf,
                   __global double *restrict S, __local double *loc, int n)
{
    double s = 0;
    EACH { const double t = b[i] - w[i]; r[i] = (R)t; rf[i] = (float)t; s += t * t; }
    GROUP_SUM(s, RR)
}

// The start: x = 0, r = b, rf = b
__kernel void cg_start(__global const double *restrict b, __global double *restrict x, __global R *restrict r, __global float *restrict rf, int n)
{
    EACH { x[i] = 0; r[i] = (R)b[i]; rf[i] = (float)b[i]; }
}

#ifdef KR64
// ---------------------------------------------------------------- forces and tangent of the elements from the displacements
// The laws of nl_solid.cpp and nl_j2.hpp in float64: the residual decides when a step has converged. x: displacements of all
// nodes. el: element of a lane; gj: 9 numbers of J, gw: weights, then lambda and mu (curved: of each point). hist: 7 numbers
// of each point of an element, the plastic part of its deformation (large deflection: its inverse less 1) and strain.
#define GD 0.5527864045000421
#define CD (GD - 1.0)
#define SD 1.7888543819998317
#define SQ23 0.81649658092772603273
#define SQ32 1.22474487139158904910
#define YIELD_BAND 1e-9
#define HIST_EPS 6e-8
#define ON_SURFACE 1e-5
#define D3(p, v) (double3)(V8(p, v), V8(p, (v) + 1), V8(p, (v) + 2))
// Node k (640 numbers per patch of 64 lanes) of a PatchConn16, see quant_pack.hpp
inline int cn_node(__global const int *restrict conn, int patch, int k)
{
    const __global int *r = conn + 324 * patch;
    if (r[0] < 0) return conn[k - r[0]];
    const int h = ((const __global ushort *)(r + 4))[k];
    return r[h >> 14] + (h & 16383);
}
#define ED_ARGS __global const int *restrict conn, __global const int *restrict to, __global const double *restrict x, \
                __global const double *restrict gj, __global const double *restrict gw, __global int *restrict flag
#define EP_ARGS __global const int *restrict el, __global const int *restrict cur, __global const float *restrict hist, __global const double2 *restrict curve, __global const double *restrict from
#define ED_IN                                                                                         \
    const int e = get_global_id(0);                                                                   \
    if (e >= lanes) return;                                                                           \
    const int b = e >> 3, l = e & 7, at0 = 80 * b + l, nw = curved ? 4 : 1;                           \
    if (to[at0] < 0) return;                                                                          \
    double3 u[10];                                                                                    \
    const int pa = e >> 6, k0 = 80 * (b & 7) + l;                                                     \
    u[0] = vload3(cn_node(conn, pa, k0), x);                                                          \
    for (int a = 1; a < 10; a++) u[a] = vload3(cn_node(conn, pa, k0 + 8 * a), x) - u[0];              \
    u[0] = (double3)(0.0);                                                                            \
    const double3 b0 = GD * (u[4] + u[6] + u[7]);                                                     \
    const double3 rb0 = CD * u[1] + GD * (u[4] + u[5] + u[8]) - b0;                                   \
    const double3 rb1 = CD * u[2] + GD * (u[5] + u[6] + u[9]) - b0;                                   \
    const double3 rb2 = CD * u[3] + GD * (u[7] + u[8] + u[9]) - b0;                                   \
    const __global double *gm = gw + 8 * (nw + 2) * b;                                                \
    const double lam = V8(gm, nw), mu = V8(gm, nw + 1);
// Its displacements when the increment began, for the returns that follow the strain from there (path)
#define ED_FROM                                                                                       \
    double3 ub[10], vb[3];                                                                            \
    if (path) {                                                                                       \
        ub[0] = vload3(cn_node(conn, pa, k0), from);                                                  \
        for (int a = 1; a < 10; a++) ub[a] = vload3(cn_node(conn, pa, k0 + 8 * a), from) - ub[0];     \
        ub[0] = (double3)(0.0);                                                                       \
        const double3 c0 = GD * (ub[4] + ub[6] + ub[7]);                                              \
        vb[0] = CD * ub[1] + GD * (ub[4] + ub[5] + ub[8]) - c0;                                       \
        vb[1] = CD * ub[2] + GD * (ub[5] + ub[6] + ub[9]) - c0;                                       \
        vb[2] = CD * ub[3] + GD * (ub[7] + ub[8] + ub[9]) - c0;                                       \
    }
// J by rows and the gradient by columns at point g
#define ED_GRAD                                                                                       \
    const int c = curved ? g : 0;                                                                     \
    const __global double *gp = gj + 8 * 9 * (nw * b + c);                                            \
    const double3 J0 = D3(gp, 0), J1 = D3(gp, 3), J2 = D3(gp, 6);                                     \
    const double w = V8(gm, c);                                                                       \
    const double3 r0 = rb0 + SD * (u[NB[g]] - u[NA[g]]), r1 = rb1 + SD * (u[NC[g]] - u[NA[g]]), r2 = rb2 + SD * (u[ND[g]] - u[NA[g]]); \
    const double3 h0 = r0 * J0.x + r1 * J1.x + r2 * J2.x, h1 = r0 * J0.y + r1 * J1.y + r2 * J2.y, h2 = r0 * J0.z + r1 * J1.z + r2 * J2.z;
#define ED_PUSH                                                                                       \
    const double3 q1 = t0 * J0.x + t1 * J0.y + t2 * J0.z;                                             \
    const double3 q2 = t0 * J1.x + t1 * J1.y + t2 * J1.z;                                             \
    const double3 q3 = t0 * J2.x + t1 * J2.y + t2 * J2.z;                                             \
    p1 += q1; p2 += q2; p3 += q3;                                                                     \
    f[NA[g]] -= SD * (q1 + q2 + q3); f[NB[g]] += SD * q1; f[NC[g]] += SD * q2; f[ND[g]] += SD * q3;
#define ED_ZERO double3 f[10], p1 = (double3)(0.0), p2 = p1, p3 = p1; for (int a = 0; a < 10; a++) f[a] = (double3)(0.0);
#define ED_END                                                                                        \
    {                                                                                                 \
        const double3 q0 = -(p1 + p2 + p3);                                                           \
        f[0] += CD * q0; f[1] += CD * p1; f[2] += CD * p2; f[3] += CD * p3;                           \
        const double3 t01 = GD * (q0 + p1), t12 = GD * (p1 + p2), t20 = GD * (p2 + q0);               \
        f[4] += t01; f[9] -= t01; f[5] += t12; f[7] -= t12; f[6] += t20; f[8] -= t20;                 \
        for (int a = 0; a < 10; a++) vstore3(f[a], to[at0 + 8 * a], F);                               \
    }

double dot6(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + 2.0 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5]); }

// Hardening curve: n points (stress, plastic strain)
double hard_sy(__global const double2 *c, int n, double ep)
{
    if (n == 0) return 1e300;
    if (ep <= c[0].y) return c[0].x;
    for (int i = 1; i < n; i++)
        if (ep < c[i].y) {
            const double de = c[i].y - c[i - 1].y;
            return de > 0.0 ? c[i - 1].x + (c[i].x - c[i - 1].x) * ((ep - c[i - 1].y) / de) : c[i].x;
        }
    return c[n - 1].x;
}

// solve_j2_return: the piece of the curve that the return ends on
int j2_solve(__global const double2 *c, int n, double ep, double sn, double mb, double cJ, double *dg, double *sy, double *H)
{
    *dg = 0.0; *sy = 0.0; *H = 0.0;
    if (n == 0 || !(mb > 0.0)) return 0;
    if (ep < c[0].y && sn - 2.0 * mb * SQ32 * (c[0].y - ep) - SQ23 * cJ * c[0].x <= 0.0) {
        *sy = c[0].x;
        *dg = fmax((sn - SQ23 * cJ * *sy) / (2.0 * mb), 0.0);
        return isfinite(*dg);
    }
    for (int i = 1; i < n; i++) {
        const double s0 = c[i - 1].x, e0 = c[i - 1].y, s1 = c[i].x, e1 = c[i].y, de = e1 - e0;
        if (!(ep < e1) || !(de > 0.0) || !(sn - 2.0 * mb * SQ32 * (e1 - ep) - SQ23 * cJ * s1 <= 0.0)) continue;
        *H = (s1 - s0) / de;
        const double den = 2.0 * mb + (2.0 / 3.0) * cJ * *H, at = s0 + *H * (ep - e0);
        if (!(den > 1e-12 * mb)) return 0;
        *dg = fmax((sn - SQ23 * cJ * at) / den, 0.0);
        *sy = at + *H * SQ23 * *dg;
        return isfinite(*dg);
    }
    *sy = c[n - 1].x;
    *dg = fmax((sn - SQ23 * cJ * *sy) / (2.0 * mb), 0.0);
    return isfinite(*dg);
}

typedef struct { double Fi[9], b[6], n[6], J, jm, Ib, p, dg, beta, mub, dinv, Jsy; int on; } Finite; // b, n: 00 11 22 01 12 02
typedef struct { double S[6], n[6], dt[6], lam, mu, cn, dg; int on; } Small; // dt, dg: plastic strain of the increment

// Large deflection: h the gradient by columns, t and eq the history. loading: a point on its yield surface goes on yielding. 0: no such state
int finite_point(double3 h0, double3 h1, double3 h2, const double *t, double eq, double lam, double mu, __global const double2 *curve, int n, int loading, Finite *o)
{
    const double3 f0 = (double3)(1.0 + h0.x, h1.x, h2.x), f1 = (double3)(h0.y, 1.0 + h1.y, h2.y), f2 = (double3)(h0.z, h1.z, 1.0 + h2.z); // rows
    const double3 c0 = cross(f1, f2), c1 = cross(f2, f0), c2 = cross(f0, f1); // columns of the inverse, times J
    const double J = dot(f0, c0);
    if (!(J > 1e-12) || !isfinite(J)) return 0;
    const double iJ = 1.0 / J;
    o->J = J;
    o->Fi[0] = c0.x * iJ; o->Fi[1] = c1.x * iJ; o->Fi[2] = c2.x * iJ;
    o->Fi[3] = c0.y * iJ; o->Fi[4] = c1.y * iJ; o->Fi[5] = c2.y * iJ;
    o->Fi[6] = c0.z * iJ; o->Fi[7] = c1.z * iJ; o->Fi[8] = c2.z * iJ;
    const double3 k0 = (double3)(1.0 + t[0], t[3], t[5]), k1 = (double3)(t[3], 1.0 + t[1], t[4]), k2 = (double3)(t[5], t[4], 1.0 + t[2]);
    const double3 a0 = (double3)(dot(f0, k0), dot(f0, k1), dot(f0, k2)), a1 = (double3)(dot(f1, k0), dot(f1, k1), dot(f1, k2)),
                  a2 = (double3)(dot(f2, k0), dot(f2, k1), dot(f2, k2));
    double y = (double)pow((float)J, -1.0f / 3.0f);
    y *= (4.0 - J * y * y * y) / 3.0;
    y *= (4.0 - J * y * y * y) / 3.0;
    const double jm = y * y;
    o->jm = jm;
    double *b = o->b;
    b[0] = jm * dot(a0, f0); b[1] = jm * dot(a1, f1); b[2] = jm * dot(a2, f2);
    b[3] = jm * dot(a0, f1); b[4] = jm * dot(a1, f2); b[5] = jm * dot(a0, f2);
    const double Ib = b[0] + b[1] + b[2], K = lam + (2.0 / 3.0) * mu;
    o->Ib = Ib;
    o->p = 0.5 * K * (J * J - 1.0);
    double s[6];
    for (int k = 0; k < 6; k++) s[k] = mu * (b[k] - (k < 3 ? Ib / 3.0 : 0.0));
    const double sn = sqrt(dot6(s, s)), sy_n = hard_sy(curve, n, eq), ftr = sn - SQ23 * J * sy_n;
    o->mub = (mu / 3.0) * Ib;
    o->dg = 0.0; o->beta = 0.0; o->dinv = 0.0; o->Jsy = 0.0; o->on = 0;
    for (int k = 0; k < 6; k++) o->n[k] = 0.0;
    double sy, H;
    if (ftr <= YIELD_BAND * J * sy_n || !(sn > 0.0) || ftr <= HIST_EPS * (mu * jm * (dot(f0, f0) + dot(f1, f1) + dot(f2, f2)) * sqrt(dot6(t, t)) + J * sy_n)) {
        if (!loading || !(sn > 0.0) || !(ftr >= -ON_SURFACE * J * sy_n)) return 1;
        double dg;
        if (!j2_solve(curve, n, eq, fmax(sn, SQ23 * J * sy_n), o->mub, J, &dg, &sy, &H)) return 1;
        o->dinv = 1.0 / (2.0 * o->mub + (2.0 / 3.0) * J * H);
    } else {
        if (!j2_solve(curve, n, eq, sn, o->mub, J, &o->dg, &sy, &H)) return 0;
        const double den = 2.0 * o->mub + (2.0 / 3.0) * J * H;
        if (!(den > 1e-12 * o->mub)) return 0;
        o->dinv = 1.0 / den;
        o->beta = 2.0 * o->mub * o->dg / sn;
    }
    o->on = 1;
    o->Jsy = SQ23 * J * sy;
    for (int k = 0; k < 6; k++) o->n[k] = s[k] / sn;
    return 1;
}

// Small deflection, j2_return_small
int small_point(double3 h0, double3 h1, double3 h2, const double *t, double eq, double lam, double mu, __global const double2 *curve, int n, int loading, Small *o)
{
    double ee[6] = {h0.x - t[0], h1.y - t[1], h2.z - t[2], 0.5 * (h1.x + h0.y) - t[3], 0.5 * (h2.y + h1.z) - t[4], 0.5 * (h2.x + h0.z) - t[5]}, s[6];
    const double tr = ee[0] + ee[1] + ee[2], K = lam + (2.0 / 3.0) * mu, p = K * tr, m2 = 2.0 * mu;
    for (int k = 0; k < 6; k++) s[k] = m2 * (ee[k] - (k < 3 ? tr / 3.0 : 0.0));
    const double sn = sqrt(dot6(s, s)), sy_n = hard_sy(curve, n, eq), ftr = sn - SQ23 * sy_n;
    const int yields = ftr > YIELD_BAND * sy_n && sn > 0.0 && ftr > HIST_EPS * (m2 * sqrt(dot6(t, t)) + sy_n);
    const int at = !yields && loading && sn > 0.0 && ftr >= -ON_SURFACE * sy_n;
    double dg = 0.0, sy = 0.0, H = 0.0;
    o->on = 0;
    if (yields || at) {
        o->on = j2_solve(curve, n, eq, yields ? sn : fmax(sn, SQ23 * sy_n), mu, 1.0, &dg, &sy, &H);
        if (yields && !o->on) return 0;
        if (!yields) dg = 0.0;
    }
    const double beta = o->on ? m2 * dg / sn : 0.0, sf = 1.0 - beta;
    o->dg = o->on ? dg : 0.0;
    for (int k = 0; k < 6; k++) { o->n[k] = o->on ? s[k] / sn : 0.0; o->dt[k] = o->dg * o->n[k]; o->S[k] = (k < 3 ? p : 0.0) + sf * s[k]; }
    o->mu = mu * sf;
    o->lam = o->on ? K - (2.0 / 3.0) * o->mu : lam;
    o->cn = o->on ? m2 * (m2 / (m2 + (2.0 / 3.0) * H) - beta) : 0.0;
    return 1;
}
// j2_return_path: the strain goes from that of g to that of h in a straight line, the return follows it in pieces
#define J2_PIECES 10
int small_path(const double3 *h, const double3 *g, const double *t, double eq, double lam, double mu, __global const double2 *curve, int n, int loading, Small *o)
{
    if (!small_point(h[0], h[1], h[2], t, eq, lam, mu, curve, n, loading, o)) return 0;
    if (!(o->dg > 0.0)) return 1; // the way to a point inside the yield surface stays inside
    double ep[6], q = eq, yielding = 0.0;
    for (int k = 0; k < 6; k++) ep[k] = t[k];
    for (int i = 1; i <= J2_PIECES; i++) {
        double3 a[3];
        for (int k = 0; k < 3; k++) a[k] = i == J2_PIECES ? h[k] : g[k] + ((double)i / J2_PIECES) * (h[k] - g[k]);
        if (!small_point(a[0], a[1], a[2], ep, q, lam, mu, curve, n, loading, o)) return 0;
        if (o->dg > 0.0) yielding += 1.0 / J2_PIECES;
        for (int k = 0; k < 6; k++) ep[k] += o->dt[k];
        q += SQ23 * o->dg;
    }
    const double dg = (q - eq) / SQ23, p = (o->S[0] + o->S[1] + o->S[2]) / 3.0;
    double s[6];
    for (int k = 0; k < 6; k++) { s[k] = o->S[k] - (k < 3 ? p : 0.0); o->dt[k] = ep[k] - t[k]; }
    o->dg = dg;
    const double s2 = dot6(s, s);
    if (!(dg > 0.0) || !o->on || !(s2 > 0.0)) return 1;
    const double x = 2.0 * mu * dg / sqrt(s2), decay = exp(-x), part = fmin(1.0, yielding), along = 2.0 * o->mu - o->cn;
    const double across = fmax(mu * (part * (x > 1e-6 ? (1.0 - decay) / x : 1.0) + (1.0 - part) * decay), 0.5 * along);
    o->mu = across;
    o->lam = lam + (2.0 / 3.0) * (mu - across);
    o->cn = 2.0 * across - along;
    return 1;
}
// Small deflection at point g
#define SMALL_POINT(o, loading)                                                                       \
    {                                                                                                 \
        __global const double2 *cv = curve + cur[2 * e];                                              \
        const int cn = cur[2 * e + 1];                                                                \
        int fine;                                                                                     \
        if (path) {                                                                                   \
            const double3 h[3] = {h0, h1, h2};                                                        \
            const double3 v0 = vb[0] + SD * (ub[NB[g]] - ub[NA[g]]), v1 = vb[1] + SD * (ub[NC[g]] - ub[NA[g]]), v2 = vb[2] + SD * (ub[ND[g]] - ub[NA[g]]); \
            const double3 hf[3] = {v0 * J0.x + v1 * J1.x + v2 * J2.x, v0 * J0.y + v1 * J1.y + v2 * J2.y, v0 * J0.z + v1 * J1.z + v2 * J2.z}; \
            fine = small_path(h, hf, t, eq, lam, mu, cv, cn, loading, &o);                            \
        } else fine = small_point(h0, h1, h2, t, eq, lam, mu, cv, cn, loading, &o);                   \
        if (!fine) { flag[0] = 1; return; }                                                           \
    }
#define HISTORY                                                                                       \
    const __global float *hp = hist + 28 * el[e] + 7 * g;                                             \
    const double t[6] = {hp[0], hp[1], hp[2], hp[3], hp[4], hp[5]}, eq = hp[6];

__kernel void rs_pl(ED_ARGS, EP_ARGS, __global double *restrict F, int curved, int nlgeom, int path, int lanes)
{
    ED_IN
    ED_FROM
    ED_ZERO
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        HISTORY
        double3 t0, t1, t2;
        if (nlgeom) {
            Finite o;
            if (!finite_point(h0, h1, h2, t, eq, lam, mu, curve + cur[2 * e], cur[2 * e + 1], 0, &o)) { flag[0] = 1; return; }
            const double sf = w * (1.0 - o.beta) * mu, m = w * o.p - sf * o.Ib / 3.0;
            const double s00 = sf * o.b[0] + m, s11 = sf * o.b[1] + m, s22 = sf * o.b[2] + m, s01 = sf * o.b[3], s12 = sf * o.b[4], s02 = sf * o.b[5];
            const double3 c0 = (double3)(s00, s01, s02), c1 = (double3)(s01, s11, s12), c2 = (double3)(s02, s12, s22);
            t0 = c0 * o.Fi[0] + c1 * o.Fi[1] + c2 * o.Fi[2];
            t1 = c0 * o.Fi[3] + c1 * o.Fi[4] + c2 * o.Fi[5];
            t2 = c0 * o.Fi[6] + c1 * o.Fi[7] + c2 * o.Fi[8];
        } else {
            Small o;
            SMALL_POINT(o, 0)
            t0 = w * (double3)(o.S[0], o.S[3], o.S[5]); t1 = w * (double3)(o.S[3], o.S[1], o.S[4]); t2 = w * (double3)(o.S[5], o.S[4], o.S[2]);
        }
        ED_PUSH
    }
    ED_END
}

// The history at the displacements x in the place of the old one: at the points that have yielded
__kernel void hs_pl(ED_ARGS, __global const int *restrict el, __global const int *restrict cur, __global float *restrict hist, __global const double2 *restrict curve,
                    __global const double *restrict from, int curved, int nlgeom, int path, int lanes)
{
    ED_IN
    if (cur[2 * e + 1] == 0) return; // elastic
    ED_FROM
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        HISTORY
        double dt[6], dg;
        if (nlgeom) {
            Finite o;
            if (!finite_point(h0, h1, h2, t, eq, lam, mu, curve + cur[2 * e], cur[2 * e + 1], 0, &o)) { flag[0] = 1; return; }
            dg = o.dg;
            const double c = -(2.0 / 3.0) * dg * o.Ib / o.jm; // C_p^-1 loses c F^-1 n F^-T
            const double3 f0 = vload3(0, o.Fi), f1 = vload3(1, o.Fi), f2 = vload3(2, o.Fi);
            const double3 n0 = (double3)(o.n[0], o.n[3], o.n[5]), n1 = (double3)(o.n[3], o.n[1], o.n[4]), n2 = (double3)(o.n[5], o.n[4], o.n[2]);
            const double3 a0 = c * (n0 * f0.x + n1 * f0.y + n2 * f0.z), a1 = c * (n0 * f1.x + n1 * f1.y + n2 * f1.z), a2 = c * (n0 * f2.x + n1 * f2.y + n2 * f2.z);
            dt[0] = dot(a0, f0); dt[1] = dot(a1, f1); dt[2] = dot(a2, f2);
            dt[3] = dot(a0, f1); dt[4] = dot(a1, f2); dt[5] = dot(a0, f2);
        } else {
            Small o;
            SMALL_POINT(o, 0)
            dg = o.dg;
            for (int k = 0; k < 6; k++) dt[k] = o.dt[k];
        }
        if (!(dg > 0.0)) continue;
        __global float *to_h = hist + 28 * el[e] + 7 * g;
        for (int k = 0; k < 6; k++) to_h[k] = (float)(t[k] + dt[k]);
        to_h[6] = (float)(eq + SQ23 * dg);
    }
}

// Second Piola-Kirchhoff stress of the elastic law, 00 11 22 01 12 02
void elastic_stress(double3 h0, double3 h1, double3 h2, double lam, double mu, int nlgeom, double *S)
{
    const double q = nlgeom ? 1.0 : 0.0;
    const double e00 = h0.x + q * 0.5 * dot(h0, h0), e11 = h1.y + q * 0.5 * dot(h1, h1), e22 = h2.z + q * 0.5 * dot(h2, h2), tr = lam * (e00 + e11 + e22);
    S[0] = tr + 2.0 * mu * e00; S[1] = tr + 2.0 * mu * e11; S[2] = tr + 2.0 * mu * e22;
    S[3] = mu * (h1.x + h0.y + q * dot(h0, h1)); S[4] = mu * (h2.y + h1.z + q * dot(h1, h2)); S[5] = mu * (h2.x + h0.z + q * dot(h0, h2));
}

#define ED_F                                                                                          \
    const double3 F0 = h0 + (double3)(1.0, 0.0, 0.0), F1 = h1 + (double3)(0.0, 1.0, 0.0), F2 = h2 + (double3)(0.0, 0.0, 1.0); /* columns */ \
    const double J = dot(F0, cross(F1, F2));                                                          \
    if (!(J > 1e-12) || !isfinite(J)) { flag[0] = 1; return; }

__kernel void rs_el(ED_ARGS, __global double *restrict F, int curved, int nlgeom, int lanes)
{
    ED_IN
    ED_ZERO
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        double S[6];
        elastic_stress(h0, h1, h2, lam, mu, nlgeom, S);
        double3 t0 = w * (double3)(S[0], S[3], S[5]), t1 = w * (double3)(S[3], S[1], S[4]), t2 = w * (double3)(S[5], S[4], S[2]);
        if (nlgeom) {
            ED_F
            const double3 a0 = F0 * t0.x + F1 * t0.y + F2 * t0.z, a1 = F0 * t1.x + F1 * t1.y + F2 * t1.z, a2 = F0 * t2.x + F1 * t2.y + F2 * t2.z;
            t0 = a0; t1 = a1; t2 = a2;
        }
        ED_PUSH
    }
    ED_END
}

// Neo-Hooke: C10 and 1 / D1 stand in the places of lambda and mu. P = ci F + k3 F^-T, with ci = 2 C10 J^(-2/3)
#define NH_POINT                                                                                      \
    ED_F                                                                                              \
    const double3 i0 = cross(F1, F2) / J, i1 = cross(F2, F0) / J, i2 = cross(F0, F1) / J; /* rows of the inverse */ \
    double y = (double)pow((float)J, -1.0f / 3.0f);                                                   \
    y *= (4.0 - J * y * y * y) / 3.0;                                                                 \
    y *= (4.0 - J * y * y * y) / 3.0;                                                                 \
    const double ci = 2.0 * lam * y * y, k1 = (dot(F0, F0) + dot(F1, F1) + dot(F2, F2)) / 3.0, k3 = 2.0 * mu * J * (J - 1.0) - ci * k1;

__kernel void rs_nh(ED_ARGS, __global double *restrict F, int curved, int lanes)
{
    ED_IN
    ED_ZERO
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        NH_POINT
        const double3 t0 = w * (ci * F0 + k3 * i0), t1 = w * (ci * F1 + k3 * i1), t2 = w * (ci * F2 + k3 * i2);
        ED_PUSH
    }
    ED_END
}

// The sum at each node, without its last place, which is for the contact of the tangent
__kernel void nd_force(__global const int *restrict ptr, __global const double *restrict F, __global double *restrict y, int nodes)
{
    const int p = get_global_id(0);
    if (p >= nodes) return;
    double3 s = (double3)(0.0);
    for (int i = ptr[p]; i < ptr[p + 1] - 1; i++) s += vload3(i, F);
    vstore3(s, p, y);
}
__kernel void nd_diag(__global const int *restrict ptr, __global const float *restrict D, __global float *restrict y, int nodes)
{
    const int p = get_global_id(0);
    if (p >= nodes) return;
    float3 s = (float3)(0.0f), t = s;
    for (int i = ptr[p]; i < ptr[p + 1] - 1; i++) { s += vload3(2 * i, D); t += vload3(2 * i + 1, D); }
    vstore3(s, 2 * p, y);
    vstore3(t, 2 * p + 1, y);
}

// Derivatives of the shape function of node a at point g
__constant int EA[10] = {0, 1, 2, 3, 0, 1, 2, 0, 1, 2}, EB[10] = {0, 1, 2, 3, 1, 2, 0, 3, 3, 3};
__constant float DL[4][3] = {{-1.0f, -1.0f, -1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
float3 shape(int a, int g)
{
    const int i = EA[a], j = EB[a];
    const float li = i == g ? 0.5854101966249685f : 0.1381966011250105f, lj = j == g ? 0.5854101966249685f : 0.1381966011250105f;
    const float3 di = (float3)(DL[i][0], DL[i][1], DL[i][2]), dj = (float3)(DL[j][0], DL[j][1], DL[j][2]);
    return a < 4 ? (4.0f * li - 1.0f) * di : 4.0f * (li * dj + lj * di);
}
#define SYM(s, v) (float3)((s)[0] * (v).x + (s)[3] * (v).y + (s)[5] * (v).z, (s)[3] * (v).x + (s)[1] * (v).y + (s)[4] * (v).z, (s)[5] * (v).x + (s)[4] * (v).y + (s)[2] * (v).z)
#define DIAG_ADD(E00, E11, E22, E01, E12, E02) d0[a] += (float3)(E00, E11, E22); d1[a] += (float3)(E01, E12, E02);
#define DIAG_ZERO float3 d0[10], d1[10]; for (int a = 0; a < 10; a++) d0[a] = d1[a] = (float3)(0.0f);
#define DIAG_OUT for (int a = 0; a < 10; a++) { const int at = 2 * to[at0 + 8 * a]; vstore3(d0[a], at, D); vstore3(d1[a], at + 1, D); }

// el_pl reads what this writes: 17 numbers of each point and of the smoother, 12 more, used where a lane of the block yields
__kernel void tg_pl(ED_ARGS, EP_ARGS, __global float *restrict head, __global int *restrict slot, __global float *restrict more, __global float *restrict D,
                    int curved, int nlgeom, int path, int loading, int lanes)
{
    ED_IN
    ED_FROM
    DIAG_ZERO
    float mean[17], m[4][6], n[4][6];
    int on[4], first = -1;
    for (int k = 0; k < 17; k++) mean[k] = 0.0f;
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        HISTORY
        const double J[9] = {J0.x, J0.y, J0.z, J1.x, J1.y, J1.z, J2.x, J2.y, J2.z};
        double sp[17], mg[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (nlgeom) {
            Finite o;
            if (!finite_point(h0, h1, h2, t, eq, lam, mu, curve + cur[2 * e], cur[2 * e + 1], loading, &o)) { flag[0] = 1; return; }
            for (int r = 0; r < 3; r++)
                for (int q = 0; q < 3; q++) sp[3 * r + q] = J[3 * r] * o.Fi[q] + J[3 * r + 1] * o.Fi[3 + q] + J[3 * r + 2] * o.Fi[6 + q];
            const double K = lam + (2.0 / 3.0) * mu, wm = w * (1.0 - o.beta) * mu;
            for (int k = 0; k < 6; k++) sp[9 + k] = wm * o.b[k];
            sp[15] = w * K * o.J * o.J + (2.0 / 9.0) * wm * o.Ib;
            sp[16] = wm * o.Ib / 3.0 - w * o.p;
            if (o.on) {
                const double *a = o.n, *y = o.b;
                const double two = 2.0 * o.mub * o.dinv, cn = mu * (o.beta - two), cd = -(2.0 / 3.0) * mu * o.dg * (1.0 - two);
                const double A[6] = {2.0 * (a[0] * y[0] + a[3] * y[3] + a[5] * y[5]), 2.0 * (a[3] * y[3] + a[1] * y[1] + a[4] * y[4]), 2.0 * (a[5] * y[5] + a[4] * y[4] + a[2] * y[2]),
                                     a[0] * y[3] + a[3] * y[1] + a[5] * y[4] + y[0] * a[3] + y[3] * a[1] + y[5] * a[4],
                                     a[3] * y[5] + a[1] * y[4] + a[4] * y[2] + y[3] * a[5] + y[1] * a[4] + y[4] * a[2],
                                     a[0] * y[5] + a[3] * y[4] + a[5] * y[2] + y[0] * a[5] + y[3] * a[4] + y[5] * a[2]};
                const double ci = two * o.Jsy - (2.0 / 3.0) * (cn * 0.5 * (A[0] + A[1] + A[2]) + cd * o.Ib);
                for (int k = 0; k < 6; k++) mg[k] = w * (cn * A[k] + 2.0 * cd * y[k] + (k < 3 ? ci : 0.0));
            }
            for (int k = 0; k < 6; k++) n[g][k] = (float)o.n[k];
            on[g] = o.on;
        } else {
            Small o;
            SMALL_POINT(o, loading)
            for (int k = 0; k < 9; k++) sp[k] = J[k];
            for (int k = 0; k < 3; k++) { sp[9 + k] = w * o.mu; sp[12 + k] = 0.0; }
            sp[15] = w * (o.lam + (4.0 / 3.0) * o.mu);
            sp[16] = w * o.mu;
            for (int k = 0; k < 6; k++) { mg[k] = -w * o.cn * o.n[k]; n[g][k] = (float)o.n[k]; }
            on[g] = o.on;
        }
        if (on[g] && first < 0) first = g;
        __global float *s = head + 8 * 17 * (5 * b + g), *v = more + 8 * 12 * (5 * b + g);
        float f[17];
        for (int k = 0; k < 17; k++) { f[k] = (float)sp[k]; V8(s, k) = f[k]; mean[k] += 0.25f * f[k]; }
        for (int k = 0; k < 6; k++) { m[g][k] = (float)mg[k]; V8(v, k) = m[g][k]; V8(v, 6 + k) = n[g][k]; }
        for (int a = 0; a < 10; a++) {
            const float3 dn = shape(a, g);
            const float3 h = dn.x * (float3)(f[0], f[1], f[2]) + dn.y * (float3)(f[3], f[4], f[5]) + dn.z * (float3)(f[6], f[7], f[8]);
            const float3 bh = SYM(f + 9, h), nh = SYM(n[g], h), mh = SYM(m[g], h);
            const float c1 = f[15] + f[16], c2 = 2.0f / 3.0f, q = dot(h, bh);
            DIAG_ADD(c1 * h.x * h.x - 2.0f * c2 * bh.x * h.x + q + nh.x * mh.x, c1 * h.y * h.y - 2.0f * c2 * bh.y * h.y + q + nh.y * mh.y,
                     c1 * h.z * h.z - 2.0f * c2 * bh.z * h.z + q + nh.z * mh.z,
                     c1 * h.x * h.y - c2 * (bh.x * h.y + h.x * bh.y) + 0.5f * (nh.x * mh.y + mh.x * nh.y),
                     c1 * h.y * h.z - c2 * (bh.y * h.z + h.y * bh.z) + 0.5f * (nh.y * mh.z + mh.y * nh.z),
                     c1 * h.x * h.z - c2 * (bh.x * h.z + h.x * bh.z) + 0.5f * (nh.x * mh.z + mh.x * nh.z))
        }
    }
    // One direction for the smoother, with the part of each m along it
    float mb[6] = {0, 0, 0, 0, 0, 0}, nb[6] = {0, 0, 0, 0, 0, 0};
#define DOT6(a, b) ((a)[0] * (b)[0] + (a)[1] * (b)[1] + (a)[2] * (b)[2] + 2.0f * ((a)[3] * (b)[3] + (a)[4] * (b)[4] + (a)[5] * (b)[5]))
    if (first >= 0) {
        for (int g = first; g < 4; g++)
            if (on[g]) { const float sg = DOT6(n[g], n[first]) < 0.0f ? -1.0f : 1.0f; for (int k = 0; k < 6; k++) nb[k] += sg * n[g][k]; }
        const float len = sqrt(DOT6(nb, nb));
        for (int k = 0; k < 6; k++) nb[k] = len > 1e-6f ? nb[k] / len : 0.0f;
        for (int g = first; g < 4; g++)
            if (on[g]) { const float q = 0.25f * DOT6(n[g], nb); for (int k = 0; k < 6; k++) mb[k] += q * m[g][k]; }
        slot[b] = b;
    }
    __global float *s = head + 8 * 17 * (5 * b + 4), *v = more + 8 * 12 * (5 * b + 4);
    for (int k = 0; k < 17; k++) V8(s, k) = mean[k];
    for (int k = 0; k < 6; k++) { V8(v, k) = mb[k]; V8(v, 6 + k) = nb[k]; }
    DIAG_OUT
}

// The same for el_pls
__kernel void tg_pls(ED_ARGS, EP_ARGS, __global float *restrict head, __global int *restrict slot, __global float *restrict more, __global float *restrict D,
                     int curved, int nlgeom, int path, int loading, int lanes)
{
    ED_IN
    ED_FROM
    DIAG_ZERO
    float n[4][6], cw[4], ml = 0.0f, mm = 0.0f;
    int first = -1;
    __global float *s = head + 8 * 11 * b, *v = more + 8 * 45 * b;
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        HISTORY
        Small o;
        SMALL_POINT(o, loading)
        const float la = (float)(w * o.lam), mg = (float)(w * o.mu), cn = (float)(w * o.cn);
        if (o.on && first < 0) first = g;
        cw[g] = cn;
        ml += 0.25f * la; mm += 0.25f * mg;
        V8(v, 9 + 9 * g) = la; V8(v, 10 + 9 * g) = mg; V8(v, 11 + 9 * g) = cn;
        for (int k = 0; k < 6; k++) { n[g][k] = (float)o.n[k]; V8(v, 12 + 9 * g + k) = n[g][k]; }
        const float3 j0 = convert_float3(J0), j1 = convert_float3(J1), j2 = convert_float3(J2);
        if (g == 0) {
            V8(s, 0) = j0.x; V8(s, 1) = j0.y; V8(s, 2) = j0.z; V8(s, 3) = j1.x; V8(s, 4) = j1.y; V8(s, 5) = j1.z; V8(s, 6) = j2.x; V8(s, 7) = j2.y; V8(s, 8) = j2.z;
        }
        for (int a = 0; a < 10; a++) {
            const float3 dn = shape(a, g), h = dn.x * j0 + dn.y * j1 + dn.z * j2, nh = SYM(n[g], h);
            const float c1 = la + mg, q = mg * dot(h, h);
            DIAG_ADD(c1 * h.x * h.x + q - cn * nh.x * nh.x, c1 * h.y * h.y + q - cn * nh.y * nh.y, c1 * h.z * h.z + q - cn * nh.z * nh.z,
                     c1 * h.x * h.y - cn * nh.x * nh.y, c1 * h.y * h.z - cn * nh.y * nh.z, c1 * h.x * h.z - cn * nh.x * nh.z)
        }
    }
    float nb[6] = {0, 0, 0, 0, 0, 0}, cb = 0.0f;
    if (first >= 0) {
        for (int g = first; g < 4; g++) { const float sg = DOT6(n[g], n[first]) < 0.0f ? -1.0f : 1.0f; for (int k = 0; k < 6; k++) nb[k] += sg * n[g][k]; }
        const float len = sqrt(DOT6(nb, nb));
        for (int k = 0; k < 6; k++) nb[k] = len > 1e-6f ? nb[k] / len : 0.0f;
        for (int g = first; g < 4; g++) { const float q = DOT6(n[g], nb); cb += 0.25f * q * q * cw[g]; }
        slot[b] = b;
    }
    V8(s, 9) = ml; V8(s, 10) = mm;
    V8(v, 0) = ml; V8(v, 1) = mm; V8(v, 2) = cb;
    for (int k = 0; k < 6; k++) V8(v, 3 + k) = nb[k];
    DIAG_OUT
}

// el_svk reads the state: F by rows and w S of each point. Small deflection has none, only the diagonal
__kernel void tg_el(ED_ARGS, __global const float *restrict wl, __global const float *restrict wm, __global float *restrict st, __global float *restrict D,
                    int curved, int nlgeom, int lanes)
{
    ED_IN
    DIAG_ZERO
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        float3 f0 = (float3)(1.0f, 0.0f, 0.0f), f1 = (float3)(0.0f, 1.0f, 0.0f), f2 = (float3)(0.0f, 0.0f, 1.0f); // columns of F
        float wS[6] = {0, 0, 0, 0, 0, 0};
        if (nlgeom) {
            ED_F
            double S[6];
            elastic_stress(h0, h1, h2, lam, mu, 1, S);
            f0 = convert_float3(F0); f1 = convert_float3(F1); f2 = convert_float3(F2);
            __global float *s = st + 8 * (60 * b + 15 * g);
            V8(s, 0) = f0.x; V8(s, 1) = f1.x; V8(s, 2) = f2.x; V8(s, 3) = f0.y; V8(s, 4) = f1.y; V8(s, 5) = f2.y; V8(s, 6) = f0.z; V8(s, 7) = f1.z; V8(s, 8) = f2.z;
            for (int k = 0; k < 6; k++) { wS[k] = (float)(w * S[k]); V8(s, 9 + k) = wS[k]; }
        }
        const float la = V8(wl, nw * b + c), mg = V8(wm, nw * b + c);
        const float3 j0 = convert_float3(J0), j1 = convert_float3(J1), j2 = convert_float3(J2);
        const float3 r0f = (float3)(f0.x, f1.x, f2.x), r1f = (float3)(f0.y, f1.y, f2.y), r2f = (float3)(f0.z, f1.z, f2.z);
        const float B00 = dot(r0f, r0f), B11 = dot(r1f, r1f), B22 = dot(r2f, r2f), B01 = dot(r0f, r1f), B12 = dot(r1f, r2f), B02 = dot(r0f, r2f);
        for (int a = 0; a < 10; a++) {
            const float3 dn = shape(a, g), h = dn.x * j0 + dn.y * j1 + dn.z * j2, p = f0 * h.x + f1 * h.y + f2 * h.z, sh = SYM(wS, h);
            const float c1 = la + mg, gg = mg * dot(h, h), q = dot(h, sh);
            DIAG_ADD(c1 * p.x * p.x + gg * B00 + q, c1 * p.y * p.y + gg * B11 + q, c1 * p.z * p.z + gg * B22 + q,
                     c1 * p.x * p.y + gg * B01, c1 * p.y * p.z + gg * B12, c1 * p.x * p.z + gg * B02)
        }
    }
    DIAG_OUT
}

// el_nh reads what this writes: 17 numbers of each point, and their mean for the smoother
__kernel void tg_nh(ED_ARGS, __global float *restrict st, __global float *restrict sm, __global float *restrict D, int curved, int lanes)
{
    ED_IN
    DIAG_ZERO
    float mean[17];
    for (int k = 0; k < 17; k++) mean[k] = 0.0f;
    for (int g = 0; g < 4; g++) {
        ED_GRAD
        NH_POINT
        const double3 a0 = J0.x * i0 + J0.y * i1 + J0.z * i2, a1 = J1.x * i0 + J1.y * i1 + J1.z * i2, a2 = J2.x * i0 + J2.y * i1 + J2.z * i2;
        const double3 f0 = (double3)(F0.x, F1.x, F2.x), f1 = (double3)(F0.y, F1.y, F2.y), f2 = (double3)(F0.z, F1.z, F2.z); // rows of F
        const double wc = w * ci;
        const float f[17] = {(float)a0.x, (float)a0.y, (float)a0.z, (float)a1.x, (float)a1.y, (float)a1.z, (float)a2.x, (float)a2.y, (float)a2.z,
                             (float)(wc * dot(f0, f0)), (float)(wc * dot(f1, f1)), (float)(wc * dot(f2, f2)),
                             (float)(wc * dot(f0, f1)), (float)(wc * dot(f1, f2)), (float)(wc * dot(f0, f2)),
                             (float)((2.0 / 3.0) * wc * k1 + 2.0 * w * mu * J * (2.0 * J - 1.0)), (float)(-w * k3)};
        __global float *s = st + 8 * 17 * (4 * b + g);
        for (int k = 0; k < 17; k++) { V8(s, k) = f[k]; mean[k] += 0.25f * f[k]; }
        const float c1 = f[15] + f[16], c2 = 2.0f / 3.0f;
        for (int a = 0; a < 10; a++) {
            const float3 dn = shape(a, g);
            const float3 h = dn.x * (float3)(f[0], f[1], f[2]) + dn.y * (float3)(f[3], f[4], f[5]) + dn.z * (float3)(f[6], f[7], f[8]);
            const float3 bh = SYM(f + 9, h);
            const float q = dot(h, bh);
            DIAG_ADD(c1 * h.x * h.x - 2.0f * c2 * bh.x * h.x + q, c1 * h.y * h.y - 2.0f * c2 * bh.y * h.y + q, c1 * h.z * h.z - 2.0f * c2 * bh.z * h.z + q,
                     c1 * h.x * h.y - c2 * (bh.x * h.y + h.x * bh.y), c1 * h.y * h.z - c2 * (bh.y * h.z + h.y * bh.z), c1 * h.x * h.z - c2 * (bh.x * h.z + h.x * bh.z))
        }
    }
    __global float *s = sm + 8 * 17 * b;
    for (int k = 0; k < 17; k++) V8(s, k) = mean[k];
    DIAG_OUT
}

// ---------------------------------------------------------------- the tet4 matrix: ten blocks of an element, corner a <= corner b
#define CO_IN                                                                                         \
    const int e = get_global_id(0);                                                                   \
    if (e >= lanes) return;                                                                           \
    const int b = e >> 3, l = e & 7;                                                                  \
    if (to[80 * b + l] < 0) return;                                                                   \
    float K[90];                                                                                      \
    for (int k = 0; k < 90; k++) K[k] = 0.0f;
#define CO_OUT for (int k = 0; k < 90; k++) C[90 * (base + e) + k] = K[k];
#define CORNERS(p) const float3 h1_ = (float3)(V8(p, 0), V8(p, 1), V8(p, 2)), h2_ = (float3)(V8(p, 3), V8(p, 4), V8(p, 5)), h3_ = (float3)(V8(p, 6), V8(p, 7), V8(p, 8)); \
    const float3 h[4] = {-(h1_ + h2_ + h3_), h1_, h2_, h3_};
#define AT(v, i) ((i) == 0 ? (v).x : (i) == 1 ? (v).y : (v).z)

__kernel void co_pl(__global const int *restrict to, __global const float *restrict head, __global const int *restrict slot, __global const float *restrict more,
                    __global float *restrict C, int base, int lanes)
{
    CO_IN
    for (int g = 0; g < 4; g++) {
        const __global float *s = head + 8 * 17 * (5 * b + g), *v = more + 8 * 12 * (5 * b + g);
        CORNERS(s)
        float f[6], m[6], n[6];
        for (int k = 0; k < 6; k++) { f[k] = V8(s, 9 + k); m[k] = V8(v, k); n[k] = V8(v, 6 + k); }
        const float c1 = V8(s, 15), m3 = V8(s, 16), c2 = 2.0f / 3.0f;
        float3 bh[4], mh[4], nh[4];
        for (int a = 0; a < 4; a++) { bh[a] = SYM(f, h[a]); mh[a] = SYM(m, h[a]); nh[a] = SYM(n, h[a]); }
        for (int a = 0, q = 0; a < 4; a++)
            for (int d = a; d < 4; d++, q++) {
                const float3 r0 = c1 * h[d] - c2 * bh[d], r1 = m3 * h[a], r2 = -c2 * h[d];
                const float t = dot(h[a], bh[d]);
                for (int i = 0; i < 3; i++) {
                    float3 r = AT(h[a], i) * r0 + AT(h[d], i) * r1 + AT(bh[a], i) * r2 + 0.5f * (AT(nh[a], i) * mh[d] + AT(mh[a], i) * nh[d]);
                    K[9 * q + 3 * i] += r.x; K[9 * q + 3 * i + 1] += r.y; K[9 * q + 3 * i + 2] += r.z;
                    K[9 * q + 4 * i] += t;
                }
            }
    }
    CO_OUT
}

__kernel void co_nh(__global const int *restrict to, __global const float *restrict st, __global float *restrict C, int base, int lanes)
{
    CO_IN
    for (int g = 0; g < 4; g++) {
        const __global float *s = st + 8 * 17 * (4 * b + g);
        CORNERS(s)
        float f[6];
        for (int k = 0; k < 6; k++) f[k] = V8(s, 9 + k);
        const float c1 = V8(s, 15), m3 = V8(s, 16), c2 = 2.0f / 3.0f;
        float3 bh[4];
        for (int a = 0; a < 4; a++) bh[a] = SYM(f, h[a]);
        for (int a = 0, q = 0; a < 4; a++)
            for (int d = a; d < 4; d++, q++) {
                const float3 r0 = c1 * h[d] - c2 * bh[d], r1 = m3 * h[a], r2 = -c2 * h[d];
                const float t = dot(h[a], bh[d]);
                for (int i = 0; i < 3; i++) {
                    const float3 r = AT(h[a], i) * r0 + AT(h[d], i) * r1 + AT(bh[a], i) * r2;
                    K[9 * q + 3 * i] += r.x; K[9 * q + 3 * i + 1] += r.y; K[9 * q + 3 * i + 2] += r.z;
                    K[9 * q + 4 * i] += t;
                }
            }
    }
    CO_OUT
}

__kernel void co_pls(__global const int *restrict to, __global const float *restrict head, __global const int *restrict slot, __global const float *restrict more,
                     __global float *restrict C, int base, int lanes)
{
    CO_IN
    const __global float *s = head + 8 * 11 * b, *v = more + 8 * 45 * b;
    CORNERS(s)
    const float la = 4.0f * V8(v, 0), mu = 4.0f * V8(v, 1);
    for (int a = 0, q = 0; a < 4; a++)
        for (int d = a; d < 4; d++, q++) {
            const float t = mu * dot(h[a], h[d]);
            for (int i = 0; i < 3; i++) {
                const float3 r = la * AT(h[a], i) * h[d] + mu * AT(h[d], i) * h[a];
                K[9 * q + 3 * i] += r.x; K[9 * q + 3 * i + 1] += r.y; K[9 * q + 3 * i + 2] += r.z;
                K[9 * q + 4 * i] += t;
            }
        }
    if (slot[b] >= 0)
        for (int g = 0; g < 4; g++) {
            const float cn = V8(v, 11 + 9 * g);
            float n[6];
            for (int k = 0; k < 6; k++) n[k] = V8(v, 12 + 9 * g + k);
            float3 nh[4];
            for (int a = 0; a < 4; a++) nh[a] = SYM(n, h[a]);
            for (int a = 0, q = 0; a < 4; a++)
                for (int d = a; d < 4; d++, q++)
                    for (int i = 0; i < 3; i++) {
                        const float3 r = -cn * AT(nh[a], i) * nh[d];
                        K[9 * q + 3 * i] += r.x; K[9 * q + 3 * i + 1] += r.y; K[9 * q + 3 * i + 2] += r.z;
                    }
        }
    CO_OUT
}

__kernel void co_el(__global const int *restrict to, __global const float *restrict ji, __global const float *restrict wl, __global const float *restrict wm,
                    __global const float *restrict st, __global float *restrict C, int nlgeom, int base, int lanes)
{
    CO_IN
    const __global float *s = ji + 8 * 9 * b;
    CORNERS(s)
    const float la = 4.0f * V8(wl, b), mu = 4.0f * V8(wm, b);
    float F[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, wS[6] = {0, 0, 0, 0, 0, 0};
    if (nlgeom) {
        const __global float *v = st + 8 * 60 * b;
        for (int k = 0; k < 9; k++) F[k] = 0.25f * (V8(v, k) + V8(v, 15 + k) + V8(v, 30 + k) + V8(v, 45 + k));
        for (int k = 0; k < 6; k++) wS[k] = V8(v, 9 + k) + V8(v, 24 + k) + V8(v, 39 + k) + V8(v, 54 + k);
    }
    const float3 r0 = (float3)(F[0], F[1], F[2]), r1 = (float3)(F[3], F[4], F[5]), r2 = (float3)(F[6], F[7], F[8]);
    const float3 B[3] = {(float3)(dot(r0, r0), dot(r0, r1), dot(r0, r2)), (float3)(dot(r1, r0), dot(r1, r1), dot(r1, r2)), (float3)(dot(r2, r0), dot(r2, r1), dot(r2, r2))};
    float3 p[4], sh[4];
    for (int a = 0; a < 4; a++) { p[a] = (float3)(dot(r0, h[a]), dot(r1, h[a]), dot(r2, h[a])); sh[a] = SYM(wS, h[a]); }
    for (int a = 0, q = 0; a < 4; a++)
        for (int d = a; d < 4; d++, q++) {
            const float t = dot(sh[a], h[d]), gg = mu * dot(h[a], h[d]);
            for (int i = 0; i < 3; i++) {
                const float3 r = la * AT(p[a], i) * p[d] + mu * AT(p[d], i) * p[a] + gg * B[i];
                K[9 * q + 3 * i] += r.x; K[9 * q + 3 * i + 1] += r.y; K[9 * q + 3 * i + 2] += r.z;
                K[9 * q + 4 * i] += t;
            }
        }
    CO_OUT
}

// Block i of the matrix = the sum of those of the elements in from: 2 (10 lane + number), 1 more for the transposed one
__kernel void co_sum(__global const int *restrict ptr, __global const int *restrict from, __global const float *restrict C, __global float *restrict val, int blocks)
{
    const int g = get_global_id(0);
    if (g >= blocks) return;
    float s[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = ptr[g]; i < ptr[g + 1]; i++) {
        const int c = from[i];
        const __global float *k = C + 9 * (c >> 1);
        if (c & 1) { for (int r = 0; r < 3; r++) for (int q = 0; q < 3; q++) s[3 * r + q] += k[3 * q + r]; }
        else for (int r = 0; r < 9; r++) s[r] += k[r];
    }
    for (int r = 0; r < 9; r++) val[9 * g + r] = s[r];
}
#endif
