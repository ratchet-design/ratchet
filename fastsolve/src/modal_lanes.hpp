#pragma once
// Included by modal_parts.hpp after ModalFineOp. Vectors in groups of eight, side by side at each node: x of all eight, y of all eight,
// z of all eight (24 floats a node). An element then loads and stores whole registers, and its geometry and the trip through
// memory are shared by eight vectors.
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
#define FS_LANE_INLINE inline __attribute__((always_inline))
struct NodeLanes {
    struct Range {              // the elements of one thread, in one stream
        std::vector<int> el;
        NoInitVec<int> cn;      // 10 an element: 24 * node
        NoInitVec<float> geo;   // jinv[9], curved: [36]
        std::vector<char> kind; // 1: curved, 2: some nodes belong to other threads
        std::vector<unsigned char> n_done; // nodes that are complete after this element and that no other thread reads
        NoInitVec<int> done;    // these nodes, in that order
        std::vector<int> shared; // the thread's other nodes: complete when all threads are through
    };
    int N = 0, nt = 1;
    std::vector<Range> rg;
    std::vector<int> nlo;
    NoInitVec<float> share2;    // one over the square of the number of elements at a node
    std::vector<char> held;     // a node with a held direction: bits 1, 2, 4
    mutable std::vector<NoInitVec<float>> z, r;
    mutable NoInitVec<float> ec;
    bool ok = false;

    template <class F> void team(F &&fn) const
    {
        if (nt == 1) fn(0);
        else if (fsspin::threads() > 1) fsspin::pfor(nt, fn);
        else {
#pragma omp parallel for schedule(static, 1)
            for (int t = 0; t < nt; t++) fn(t);
        }
    }

    // Before the geometry of the model is given away
    void build(const ModalFineOp &fine)
    {
        const Model &m = fine.m;
        N = fine.N; nt = fine.nt; nlo = fine.nlo;
        rg.assign((size_t)nt, {});
        share2.resize((size_t)N);
        held.assign((size_t)N, 0);
        for (int i : fine.fix_dofs) held[(size_t)(i / 3)] |= (char)(1 << (i % 3));
        const double aff_tol = env_num("FS_KERN_AFFINE_TOL", 1e-7);
        team([&](int t) {
            Range &g = rg[(size_t)t];
            const int lo = nlo[(size_t)t], hi = nlo[(size_t)t + 1];
            const auto &ein = fine.el_in[(size_t)t], &ebd = fine.el_bd[(size_t)t];
            g.el.resize(ein.size() + ebd.size());
            std::merge(ein.begin(), ein.end(), ebd.begin(), ebd.end(), g.el.begin());
            const size_t ne = g.el.size();
            g.cn.resize(10 * ne);
            g.kind.assign(ne, 0);
            g.n_done.assign(ne, 0);
            std::vector<int> last((size_t)(hi - lo), -1), many((size_t)(hi - lo), 0);
            std::vector<char> seen_by_others((size_t)(hi - lo), 0);
            size_t ng = 0;
            for (size_t i = 0; i < ne; i++) {
                const int e = g.el[i];
                const int *c = &m.tets[10 * (size_t)e];
                const bool curved = !Tet10Spread(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e]).straight(aff_tol);
                bool cut = false;
                for (int a = 0; a < 10; a++) {
                    g.cn[10 * i + (size_t)a] = 24 * c[a];
                    cut |= c[a] < lo || c[a] >= hi;
                }
                for (int a = 0; a < 10; a++)
                    if (c[a] >= lo && c[a] < hi) {
                        last[(size_t)(c[a] - lo)] = (int)i;
                        many[(size_t)(c[a] - lo)]++;
                        if (cut) seen_by_others[(size_t)(c[a] - lo)] = 1;
                    }
                g.kind[i] = (char)((curved ? 1 : 0) | (cut ? 2 : 0));
                ng += curved ? 36 : 9;
            }
            g.geo.resize(ng);
            float *o = g.geo.data();
            for (size_t i = 0; i < ne; i++) {
                const int e = g.el[i], nj = g.kind[i] & 1 ? 36 : 9;
                const double *ji = &m.jinv[36 * (size_t)e];
                for (int k = 0; k < nj; k++) *o++ = (float)ji[k];
            }
            std::vector<int> start(ne + 1, 0);
            for (int k = 0; k < hi - lo; k++) {
                const int l = last[(size_t)k];
                if (l < 0 || seen_by_others[(size_t)k]) g.shared.push_back(lo + k);
                else { g.n_done[(size_t)l]++; start[(size_t)l + 1]++; }
            }
            for (size_t i = 0; i < ne; i++) start[i + 1] += start[i];
            g.done.resize((size_t)start[ne]);
            for (int k = 0; k < hi - lo; k++) {
                const int l = last[(size_t)k];
                if (l >= 0 && !seen_by_others[(size_t)k]) g.done[(size_t)start[(size_t)l]++] = lo + k;
            }
            for (int k = lo; k < hi; k++) {
                const float n = (float)many[(size_t)(k - lo)];
                share2[(size_t)k] = n > 0.0f ? 1.0f / (n * n) : 0.0f;
            }
        });
        ok = true;
    }

    // The same on the unknowns of a part with rigid bodies, tied faces or springs, for NodeGs only: the ranges hold the elements
    // whose nodes all stand for themselves, the others are left to NodeGs::link
    bool build_linked(const ModalFineOp &fine, const std::vector<char> &plain)
    {
        const Model &m = fine.m;
        if (!std::is_sorted(m.keep.begin(), m.keep.end())) return false; // the threads' shares follow the nodes of the mesh
        N = fine.Nq; nt = fine.nt;
        nlo.assign((size_t)nt + 1, N);
        for (int t = 0; t < nt; t++) nlo[(size_t)t] = (int)(std::lower_bound(m.keep.begin(), m.keep.end(), fine.nlo[(size_t)t]) - m.keep.begin());
        rg.assign((size_t)nt, {});
        held.assign((size_t)N, 0);
        for (int i = 0; i < 3 * N; i++) if (fine.fixed_eff[(size_t)i]) held[(size_t)(i / 3)] |= (char)(1 << (i % 3));
        const double aff_tol = env_num("FS_KERN_AFFINE_TOL", 1e-7);
        team([&](int t) {
            Range &g = rg[(size_t)t];
            for (const auto *l : {&fine.el_in[(size_t)t], &fine.el_bd[(size_t)t]}) for (int e : *l) if (plain[(size_t)e]) g.el.push_back(e);
            std::sort(g.el.begin(), g.el.end());
            const size_t ne = g.el.size();
            g.cn.resize(10 * ne);
            g.kind.assign(ne, 0);
            for (size_t i = 0; i < ne; i++) {
                const int e = g.el[i], *c = &m.tets[10 * (size_t)e];
                bool cut = false;
                for (int a = 0; a < 10; a++) {
                    const int q = m.qn[(size_t)c[a]];
                    g.cn[10 * i + (size_t)a] = 24 * q;
                    cut |= q < nlo[(size_t)t] || q >= nlo[(size_t)t + 1];
                }
                g.kind[i] = (char)((Tet10Spread(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e]).straight(aff_tol) ? 0 : 1) | (cut ? 2 : 0));
            }
        });
        ok = true;
        return true;
    }

    // Inverse of a symmetric 3x3 block (xx yy zz xy xz yz), 0 for the held directions fx
    static void invert(const double *b, int fx, float *o)
    {
        double a[6] = {b[0], b[1], b[2], b[3], b[4], b[5]};
        if (fx & 1) { a[0] = 1.0; a[3] = a[4] = 0.0; }
        if (fx & 2) { a[1] = 1.0; a[3] = a[5] = 0.0; }
        if (fx & 4) { a[2] = 1.0; a[4] = a[5] = 0.0; }
        const double c0 = a[1] * a[2] - a[5] * a[5], c1 = a[4] * a[5] - a[3] * a[2], c2 = a[3] * a[5] - a[4] * a[1];
        const double det = a[0] * c0 + a[3] * c1 + a[4] * c2;
        double v[6];
        if (det > 1e-10 * a[0] * a[1] * a[2]) {
            const double s = 1.0 / det;
            v[0] = s * c0; v[3] = s * c1; v[4] = s * c2;
            v[1] = s * (a[0] * a[2] - a[4] * a[4]); v[5] = s * (a[3] * a[4] - a[0] * a[5]); v[2] = s * (a[0] * a[1] - a[3] * a[3]);
        } else {
            for (int i = 0; i < 3; i++) v[i] = a[i] > 0.0 ? 1.0 / a[i] : 0.0;
            v[3] = v[4] = v[5] = 0.0;
        }
        if (fx & 1) v[0] = 0.0;
        if (fx & 2) v[1] = 0.0;
        if (fx & 4) v[2] = 0.0;
        for (int i = 0; i < 6; i++) o[i] = (float)v[i];
    }

    static FS_LANE_INLINE fs_v8f ld(const float *a) { return (fs_v8f)_mm256_loadu_ps(a); }
    static FS_LANE_INLINE void st(float *a, fs_v8f v) { _mm256_storeu_ps(a, (__m256)v); }
    static FS_LANE_INLINE fs_v8f all(float a) { return (fs_v8f)_mm256_set1_ps(a); }

    // The largest von Mises stress at the nodes of the eight vectors in u, by the rule of nodal_stress: linear in an element, the mean
    // of the elements at a node, a mid-side node the mean of its two corners. In units of the first element's shear modulus. Writes
    // over q and s.
    void stress_peaks(const Model &m, const float *u, float *q, float *s, double *top) const
    {
        std::vector<float> big(16 * (size_t)nt, 0.0f);
        double lam0, mu0;
        m.elem_lame(0, lam0, mu0);
        const double unit = 1.0 / mu0;
        team([&](int t) {
            const Range &g = rg[(size_t)t];
            const size_t a0 = 24 * (size_t)nlo[(size_t)t], a1 = 24 * (size_t)nlo[(size_t)t + 1];
            std::fill(q + a0, q + a1, 0.0f);
            std::fill(s + a0, s + a1, 0.0f);
            const float *geo = g.geo.data();
            const int *dn = g.done.data();
            fs_v8f best = all(0.0f);
            auto node = [&](int k) {
                const float *a = q + 24 * (size_t)k, *b = s + 24 * (size_t)k;
                const fs_v8f xx = ld(a), yy = ld(a + 8), zz = ld(a + 16), xy = ld(b), yz = ld(b + 8), zx = ld(b + 16);
                const fs_v8f d0 = xx - yy, d1 = yy - zz, d2 = zz - xx;
                const fs_v8f v = all(share2[(size_t)k]) * (all(0.5f) * (d0 * d0 + d1 * d1 + d2 * d2) + all(3.0f) * (xy * xy + yz * yz + zx * zx));
                best = (fs_v8f)_mm256_max_ps((__m256)best, (__m256)v);
            };
            for (size_t i = 0; i < g.kind.size(); i++) {
                const int *cn = &g.cn[10 * i];
                double lam, mu;
                m.elem_lame(g.el[i], lam, mu);
                fs_v8f sg[4][6];
                const bool curved = g.kind[i] & 1;
                if (curved) corner_stress<true>(cn, geo, u, (float)(lam * unit), (float)(mu * unit), sg);
                else corner_stress<false>(cn, geo, u, (float)(lam * unit), (float)(mu * unit), sg);
                geo += curved ? 36 : 9;
                static const int ea[6] = {0, 1, 2, 0, 1, 2}, eb[6] = {1, 2, 0, 3, 3, 3};
                const int lo = (int)a0, hi = (int)a1;
                for (int a = 0; a < 10; a++) {
                    if (cn[a] < lo || cn[a] >= hi) continue;
                    float *x = q + cn[a], *y = s + cn[a];
                    for (int c = 0; c < 3; c++) {
                        const fs_v8f n = a < 4 ? sg[a][c] : all(0.5f) * (sg[ea[a - 4]][c] + sg[eb[a - 4]][c]);
                        const fs_v8f w = a < 4 ? sg[a][3 + c] : all(0.5f) * (sg[ea[a - 4]][3 + c] + sg[eb[a - 4]][3 + c]);
                        st(x + 8 * c, ld(x + 8 * c) + n);
                        st(y + 8 * c, ld(y + 8 * c) + w);
                    }
                }
                for (int j = g.n_done[i]; j > 0; j--) node(*dn++);
            }
            for (int k : g.shared) node(k); // this thread has seen all elements of its own nodes
            st(&big[16 * (size_t)t], best);
        });
        for (int v = 0; v < 8; v++) {
            float x = 0.0f;
            for (int t = 0; t < nt; t++) x = std::max(x, big[16 * (size_t)t + (size_t)v]);
            top[v] = std::sqrt((double)x);
        }
    }

    // xx yy zz xy yz zx at the four corners. The derivatives along the edges from corner 0 are linear in the element; at corner a they
    // are 4 (M[a][j] - M[a][0]) - (u_j - u_0), M[a][j] the node between a and j, and a itself for j = a.
    template <bool CURVED> static FS_LANE_INLINE void corner_stress(const int *cn, const float *geo, const float *u, float lam, float mu, fs_v8f sg[4][6])
    {
        static const int mid[4][4] = {{0, 4, 6, 7}, {4, 1, 5, 8}, {6, 5, 2, 9}, {7, 8, 9, 3}};
        fs_v8f ue[10][3], D[4][3][3], G[9];
        for (int a = 0; a < 10; a++) for (int d = 0; d < 3; d++) ue[a][d] = ld(u + cn[a] + 8 * d);
        const fs_v8f four = all(4.0f);
        for (int j = 1; j < 4; j++)
            for (int d = 0; d < 3; d++) {
                const fs_v8f e = ue[j][d] - ue[0][d];
                for (int a = 0; a < 4; a++) D[a][j - 1][d] = four * (ue[mid[a][j]][d] - ue[mid[a][0]][d]) - e;
            }
        const float ga = 0.5854101966249685f, gb = 0.1381966011250105f;
        if constexpr (CURVED) // from the corners to the four points, where the geometry is known
            for (int j = 0; j < 3; j++)
                for (int d = 0; d < 3; d++) {
                    const fs_v8f sum = all(gb) * (D[0][j][d] + D[1][j][d] + D[2][j][d] + D[3][j][d]);
                    for (int a = 0; a < 4; a++) D[a][j][d] = sum + all(ga - gb) * D[a][j][d];
                }
        else for (int k = 0; k < 9; k++) G[k] = all(geo[k]);
        const fs_v8f la = all(lam), m1 = all(mu), m2 = all(2.0f * mu);
        for (int a = 0; a < 4; a++) {
            if constexpr (CURVED) for (int k = 0; k < 9; k++) G[k] = all(geo[9 * a + k]);
            fs_v8f h[3][3]; // h[r][x] = d u_r / d x
            for (int r = 0; r < 3; r++)
                for (int x = 0; x < 3; x++) h[r][x] = D[a][0][r] * G[x] + D[a][1][r] * G[3 + x] + D[a][2][r] * G[6 + x];
            const fs_v8f tr = la * (h[0][0] + h[1][1] + h[2][2]);
            for (int r = 0; r < 3; r++) {
                const int n = (r + 1) % 3;
                sg[a][r] = tr + m2 * h[r][r];
                sg[a][3 + r] = m1 * (h[r][n] + h[n][r]);
            }
        }
        if constexpr (CURVED) // and back to the corners
            for (int c = 0; c < 6; c++) {
                const fs_v8f sum = all(gb) * (sg[0][c] + sg[1][c] + sg[2][c] + sg[3][c]);
                for (int a = 0; a < 4; a++) sg[a][c] = all(1.0f / (ga - gb)) * (sg[a][c] - sum);
            }
    }

    // Four rows of eight columns of doubles, to and from lanes. a[c]: column c
    static FS_LANE_INLINE void put4(const __m256d *a, float *o)
    {
        for (int h = 0; h < 2; h++) {
            __m128 x0 = _mm256_cvtpd_ps(a[4 * h]), x1 = _mm256_cvtpd_ps(a[4 * h + 1]), x2 = _mm256_cvtpd_ps(a[4 * h + 2]), x3 = _mm256_cvtpd_ps(a[4 * h + 3]);
            _MM_TRANSPOSE4_PS(x0, x1, x2, x3);
            _mm_storeu_ps(o + 4 * h, x0); _mm_storeu_ps(o + 8 + 4 * h, x1); _mm_storeu_ps(o + 16 + 4 * h, x2); _mm_storeu_ps(o + 24 + 4 * h, x3);
        }
    }
    static FS_LANE_INLINE void get4(const float *o, __m256d *a)
    {
        for (int h = 0; h < 2; h++) {
            __m128 x0 = _mm_loadu_ps(o + 4 * h), x1 = _mm_loadu_ps(o + 8 + 4 * h), x2 = _mm_loadu_ps(o + 16 + 4 * h), x3 = _mm_loadu_ps(o + 24 + 4 * h);
            _MM_TRANSPOSE4_PS(x0, x1, x2, x3);
            a[4 * h] = _mm256_cvtps_pd(x0); a[4 * h + 1] = _mm256_cvtps_pd(x1); a[4 * h + 2] = _mm256_cvtps_pd(x2); a[4 * h + 3] = _mm256_cvtps_pd(x3);
        }
    }
};
#endif
