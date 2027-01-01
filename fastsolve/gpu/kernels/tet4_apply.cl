// Matrix-free stiffness apply y = K u for 4-node (affine) tetrahedra, linear elasticity, one isotropic material.
// Round 11 probe (probe_tet4mf.py): candidate for the level-1 operator of the V-cycle in place of the scalar CSR.
// OpenCL C 1.2. Build with -DUSE_DOUBLE for float64.
//   u, y   real[3*n]   node-major, n = corner nodes
//   t4     int [4*E]   corner node numbers (-1: no dof there, u = 0)
//   geo    real[10*E]  geo[10*e + 3*k + j] = d N_(k+1) / d x_j (k = 0..2; N_0 = -sum), geo[10*e + 9] = volume
//   fe     real[12*E]  element forces fe[12*e + 3*a + i]
//   ptr int[n+1], inc int[4*E]: node m owns inc[ptr[m] .. ptr[m+1]), each entry = 4*e + a.
#ifdef USE_DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real; typedef double3 real3;
#else
typedef float real; typedef float3 real3;
#endif

// Pass 1: element forces. Global size E.
__kernel void tet4_elem_force(const real lam, const real mu, __global const int *t4, __global const real *geo,
                              __global const real *u, __global real *fe)
{
    const int e = (int)get_global_id(0);
    real g[4][3], ue[4][3], H[3][3];
    for (int k = 0; k < 3; k++) for (int j = 0; j < 3; j++) g[k + 1][j] = geo[10 * e + 3 * k + j];
    for (int j = 0; j < 3; j++) g[0][j] = -(g[1][j] + g[2][j] + g[3][j]);
    const real V = geo[10 * e + 9];
    for (int a = 0; a < 4; a++) {
        const int m = t4[4 * e + a];
        if (m >= 0) { const real3 v = vload3(m, u); ue[a][0] = v.x; ue[a][1] = v.y; ue[a][2] = v.z; }
        else { ue[a][0] = 0; ue[a][1] = 0; ue[a][2] = 0; }
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        H[i][j] = ue[0][i] * g[0][j] + ue[1][i] * g[1][j] + ue[2][i] * g[2][j] + ue[3][i] * g[3][j];
    const real tr = lam * (H[0][0] + H[1][1] + H[2][2]) * V, m2 = mu * V;
    real s[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) s[i][j] = m2 * (H[i][j] + H[j][i]);
    s[0][0] += tr; s[1][1] += tr; s[2][2] += tr;
    for (int a = 0; a < 4; a++)
        vstore3((real3)(s[0][0] * g[a][0] + s[0][1] * g[a][1] + s[0][2] * g[a][2],
                        s[1][0] * g[a][0] + s[1][1] * g[a][1] + s[1][2] * g[a][2],
                        s[2][0] * g[a][0] + s[2][1] * g[a][1] + s[2][2] * g[a][2]), 4 * e + a, fe);
}

// Pass 2: every node adds its element forces. Global size n.
__kernel void node_gather4(__global const int *ptr, __global const int *inc, __global const real *fe, __global real *y)
{
    const int m = (int)get_global_id(0);
    real3 s0 = (real3)(0), s1 = (real3)(0);
    int p = ptr[m]; const int e = ptr[m + 1];
    for (; p + 1 < e; p += 2) { s0 += vload3(inc[p], fe); s1 += vload3(inc[p + 1], fe); }
    if (p < e) s0 += vload3(inc[p], fe);
    vstore3(s0 + s1, m, y);
}

// One pass: every node recomputes the forces of its elements (no fe buffer). Global size n.
__kernel void tet4_node_apply(const real lam, const real mu, __global const int *ptr, __global const int *inc,
                              __global const int *t4, __global const real *geo, __global const real *u, __global real *y)
{
    const int n = (int)get_global_id(0);
    real3 acc = (real3)(0);
    for (int p = ptr[n]; p < ptr[n + 1]; p++) {
        const int e = inc[p] >> 2, a = inc[p] & 3;
        const real3 g1 = vload3(0, geo + 10 * e), g2 = vload3(1, geo + 10 * e), g3 = vload3(2, geo + 10 * e);
        const real3 g0 = -(g1 + g2 + g3);
        const real V = geo[10 * e + 9];
        const int4 t = vload4(e, t4);
        const real3 u0 = t.x >= 0 ? vload3(t.x, u) : (real3)(0), u1 = t.y >= 0 ? vload3(t.y, u) : (real3)(0);
        const real3 u2 = t.z >= 0 ? vload3(t.z, u) : (real3)(0), u3 = t.w >= 0 ? vload3(t.w, u) : (real3)(0);
        // H[i][j] = sum_b u_b[i] g_b[j]; rows of H as vectors over j
        const real3 h0 = u0.x * g0 + u1.x * g1 + u2.x * g2 + u3.x * g3;
        const real3 h1 = u0.y * g0 + u1.y * g1 + u2.y * g2 + u3.y * g3;
        const real3 h2 = u0.z * g0 + u1.z * g1 + u2.z * g2 + u3.z * g3;
        const real3 ga = a == 0 ? g0 : a == 1 ? g1 : a == 2 ? g2 : g3;
        const real tr = lam * (h0.x + h1.y + h2.z);
        // f_i = V (tr ga_i + mu sum_j (H_ij + H_ji) ga_j)
        const real3 hg = (real3)(dot(h0, ga), dot(h1, ga), dot(h2, ga));
        const real3 htg = h0 * ga.x + h1 * ga.y + h2 * ga.z;
        acc += V * (tr * ga + mu * (hg + htg));
    }
    vstore3(acc, n, y);
}
