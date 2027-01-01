#pragma once
// Included by modal_parts.hpp after modal_lanes.hpp. K + sigma M put together once in blocks of 3 x 3, 16 bits an entry with one unit for
// each row (1/32767 of its largest entry; the diagonal takes up the rounding, so a translation still gives no force), and symmetric
// Gauss-Seidel on eight vectors side by side (the layout of NodeLanes: 24 floats a node). A sweep keeps the products with the
// earlier nodes, so the sweep back only needs the later ones (Eisenstat's remark: both sweeps cost one product).
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
struct NodeGs {
    struct Part {               // the rows of one thread, in the order they are worked on
        std::vector<int> row;   // node
        std::vector<int> lev;   // where each level starts
        std::vector<int> at;    // 2 a row: its earlier neighbours, its later ones
        std::vector<int> col;   // 24 * node
        NoInitVec<int16_t> a;   // 9 a neighbour, in units of the row
        NoInitVec<float> unit;
        NoInitVec<float> d;     // 6 a row: inverse of the block on the diagonal
    };
    int nt = 1, levels = 1;
    std::vector<Part> pt;
    mutable NoInitVec<float> t; // products with the earlier nodes
    bool ok = false;

    // One row of an element: the blocks of node a with the ten nodes, K[xy][b]
    static void row_blocks(const Model &m, int e, bool curved, int a, float lam, float mu, float K[9][16])
    {
        static const int ea[6] = {0, 1, 2, 0, 1, 2}, eb[6] = {1, 2, 0, 3, 3, 3};
        const float La = 0.5854101966249685f, Lb = 0.1381966011250105f;
        alignas(32) float T[9][16] = {};
        for (int q = 0; q < (curved ? 4 : 1); q++) {
            const double *J = &m.jinv[36 * (size_t)e + 9 * (size_t)q];
            const float wd = (float)m.wdet[4 * (size_t)e + (size_t)q];
            float g[4][3], v[4][3], vs[3];
            for (int d = 0; d < 3; d++) {
                g[1][d] = (float)J[d]; g[2][d] = (float)J[3 + d]; g[3][d] = (float)J[6 + d];
                g[0][d] = -(g[1][d] + g[2][d] + g[3][d]);
            }
            // v[k]: the integral of L_k grad N_a; the gradients are the same at the four points unless the element is curved
            auto S = [&](int k, int i) { return curved ? (k == q ? La : Lb) * (i == q ? La : Lb) : k == i ? 0.4f : 0.2f; };
            auto one = [&](int k) { return curved ? (k == q ? La : Lb) : 1.0f; };
            if (a < 4)
                for (int k = 0; k < 4; k++) {
                    const float s = wd * (4.0f * S(k, a) - one(k));
                    for (int d = 0; d < 3; d++) v[k][d] = s * g[a][d];
                }
            else {
                const int i = ea[a - 4], j = eb[a - 4];
                for (int k = 0; k < 4; k++) {
                    const float si = 4.0f * wd * S(k, i), sj = 4.0f * wd * S(k, j);
                    for (int d = 0; d < 3; d++) v[k][d] = si * g[j][d] + sj * g[i][d];
                }
            }
            for (int d = 0; d < 3; d++) vs[d] = v[0][d] + v[1][d] + v[2][d] + v[3][d];
            alignas(32) float u1[3][16] = {}, u2[3][16] = {}, g1[3][16] = {}, g2[3][16] = {};
            for (int d = 0; d < 3; d++) {
                for (int b = 0; b < 4; b++) { u1[d][b] = 4.0f * v[b][d] - vs[d]; g1[d][b] = g[b][d]; }
                for (int b = 0; b < 6; b++) {
                    u1[d][4 + b] = 4.0f * v[ea[b]][d]; g1[d][4 + b] = g[eb[b]][d];
                    u2[d][4 + b] = 4.0f * v[eb[b]][d]; g2[d][4 + b] = g[ea[b]][d];
                }
            }
            for (int x = 0; x < 3; x++)
                for (int y = 0; y < 3; y++) {
                    float *o = T[3 * x + y];
                    for (int b = 0; b < 16; b++) o[b] += u1[x][b] * g1[y][b] + u2[x][b] * g2[y][b];
                }
        }
        for (int x = 0; x < 3; x++)
            for (int y = 0; y < 3; y++) {
                const float *p = T[3 * x + y], *r = T[3 * y + x];
                for (int b = 0; b < 16; b++) K[3 * x + y][b] = lam * p[b] + mu * r[b];
            }
        for (int b = 0; b < 16; b++) {
            const float tr = mu * (T[0][b] + T[4][b] + T[8][b]);
            K[0][b] += tr; K[4][b] += tr; K[8][b] += tr;
        }
    }

    // 420 / V times the mass matrix of an element with straight edges; enough for a preconditioner
    static float mass_of(int a, int b)
    {
        static const int ea[6] = {0, 1, 2, 0, 1, 2}, eb[6] = {1, 2, 0, 3, 3, 3};
        if (a > b) std::swap(a, b);
        if (b < 4) return a == b ? 6.0f : 1.0f;
        const int i = ea[b - 4], j = eb[b - 4];
        if (a < 4) return a == i || a == j ? -4.0f : -6.0f;
        if (a == b) return 32.0f;
        const int k = ea[a - 4], l = eb[a - 4];
        return i == k || i == l || j == k || j == l ? 16.0f : 8.0f;
    }

    // What the elements at rigid bodies and tied faces and the springs give to the unknowns, a full matrix each
    struct Link {
        std::vector<int> q;     // nodes of the unknowns
        std::vector<float> k;   // 9 for each pair of them, row by row
    };
    std::vector<Link> links;

    // Fills links and marks the elements that need none of this
    void link(const ModalFineOp &fine, double sig, std::vector<char> &plain)
    {
        const Model &m = fine.m;
        struct Term { int q; double t[9]; }; // u of the node = sum t q
        std::vector<int> at((size_t)m.n_nodes, -1);
        std::vector<std::vector<Term>> list;
        auto terms = [&](int k) -> std::vector<Term> {
            if (at[(size_t)k] >= 0) return list[(size_t)at[(size_t)k]];
            return {{m.qn[(size_t)k], {1, 0, 0, 0, 1, 0, 0, 0, 1}}};
        };
        auto put = [](std::vector<Term> &l, int q, const double *t) {
            for (Term &x : l) if (x.q == q) { for (int i = 0; i < 9; i++) x.t[i] += t[i]; return; }
            l.push_back({q, {t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]}});
        };
        for (const auto &s : fine.rigid) {
            const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            double W[9];
            cross_mat(s.r, W);
            std::vector<Term> l;
            put(l, s.ref, I); put(l, s.rot, W);
            at[(size_t)s.k] = (int)list.size();
            list.push_back(std::move(l));
        }
        for (const auto &e : fine.tie.order) { // masters come first
            std::vector<Term> l;
            for (int a = 0; a < e.n_master; a++)
                for (const Term &x : terms(e.master[a])) {
                    double t[9];
                    for (int i = 0; i < 9; i++) t[i] = e.w[a] * x.t[i];
                    if (e.turned) for (int j = 0; j < 3; j++) TieElim::turn(e, t[j], t[3 + j], t[6 + j], false);
                    for (int i = 0; i < 9; i++) if (!e.dof_on[i / 3]) t[i] = 0.0;
                    put(l, x.q, t);
                }
            if (!(e.dof_on[0] && e.dof_on[1] && e.dof_on[2])) {
                const double own[9] = {e.dof_on[0] ? 0.0 : 1.0, 0, 0, 0, e.dof_on[1] ? 0.0 : 1.0, 0, 0, 0, e.dof_on[2] ? 0.0 : 1.0};
                put(l, m.qn[(size_t)e.slave], own);
            }
            at[(size_t)e.slave] = (int)list.size();
            list.push_back(std::move(l));
        }
        plain.assign((size_t)m.n_elems, 1);
        std::vector<int> el;
        for (int e = 0; e < m.n_elems; e++) {
            const int *c = &m.tets[10 * (size_t)e];
            for (int a = 0; a < 10; a++) if (at[(size_t)c[a]] >= 0) { plain[(size_t)e] = 0; el.push_back(e); break; }
        }
        const int ne = (int)el.size();
        links.assign((size_t)ne + fine.spr.items.size(), {});
        auto place = [](std::vector<int> &q, int k) { // where node k is in q
            for (size_t i = 0; i < q.size(); i++) if (q[i] == k) return i;
            q.push_back(k);
            return q.size() - 1;
        };
        auto one = [&](int i) {
            Link &o = links[(size_t)i];
            const int e = el[(size_t)i], *c = &m.tets[10 * (size_t)e];
            double ke[900], me[900], lam, mu;
            m.elem_lame(e, lam, mu);
            fs_tet10_ke(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, ke);
            if (sig > 0.0) {
                fs_tet10_me(&m.wdet[4 * (size_t)e], m.elem_rho(e), me);
                for (int j = 0; j < 900; j++) ke[j] += sig * me[j];
            }
            std::vector<Term> l[10];
            for (int a = 0; a < 10; a++) { l[a] = terms(c[a]); for (Term &x : l[a]) x.q = (int)place(o.q, x.q); }
            const size_t nq = o.q.size();
            std::vector<double> h(30 * 3 * nq, 0.0), k(9 * nq * nq, 0.0); // h = K T
            for (int b = 0; b < 10; b++)
                for (const Term &x : l[b])
                    for (int r = 0; r < 30; r++)
                        for (int y = 0; y < 3; y++)
                            h[3 * nq * (size_t)r + 3 * (size_t)x.q + (size_t)y] += ke[30 * r + 3 * b] * x.t[y] + ke[30 * r + 3 * b + 1] * x.t[3 + y] + ke[30 * r + 3 * b + 2] * x.t[6 + y];
            for (int a = 0; a < 10; a++)
                for (const Term &x : l[a])
                    for (int d = 0; d < 3; d++) {
                        const double *g = &h[3 * nq * (size_t)(3 * a + d)];
                        for (size_t q = 0; q < nq; q++)
                            for (int r = 0; r < 3; r++)
                                for (int y = 0; y < 3; y++) k[9 * (nq * (size_t)x.q + q) + (size_t)(3 * r + y)] += x.t[3 * d + r] * g[3 * q + (size_t)y];
                    }
            o.k.assign(k.begin(), k.end());
        };
        const int n = fine.nt;
        auto part = [&](int t) { for (int i = t; i < ne; i += n) one(i); };
        if (fsspin::threads() > 1) fsspin::pfor(n, part);
        else {
#pragma omp parallel for schedule(static, 1)
            for (int t = 0; t < n; t++) part(t);
        }
        for (size_t i = 0; i < fine.spr.items.size(); i++) { // k c c^T, c on the nodes of the mesh
            const auto &it = fine.spr.items[i];
            Link &o = links[(size_t)ne + i];
            std::vector<double> c;
            auto add = [&](int node, const double *v) {
                for (const Term &x : terms(node)) {
                    const size_t p = place(o.q, x.q);
                    c.resize(3 * o.q.size(), 0.0);
                    for (int y = 0; y < 3; y++) c[3 * p + (size_t)y] += v[0] * x.t[y] + v[1] * x.t[3 + y] + v[2] * x.t[6 + y];
                }
            };
            double a[3] = {}, b[3] = {};
            if (it.type == Deck::SpringType::Spring1 || it.type == Deck::SpringType::Spring2) {
                a[it.d1] = 1.0;
                add(it.n1, a);
                if (it.type == Deck::SpringType::Spring2) { b[it.d2] = -1.0; add(it.n2, b); }
            } else {
                for (int d = 0; d < 3; d++) { a[d] = -it.n0[d]; b[d] = it.n0[d]; }
                add(it.n1, a); add(it.n2, b);
            }
            const size_t nq = o.q.size();
            o.k.resize(9 * nq * nq);
            for (size_t p = 0; p < nq; p++)
                for (size_t q = 0; q < nq; q++)
                    for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) o.k[9 * (nq * p + q) + (size_t)(3 * x + y)] = (float)(it.k * c[3 * p + (size_t)x] * c[3 * q + (size_t)y]);
        }
    }

    // Before the geometry of the model is given away
    void build(const ModalFineOp &fine, const NodeLanes &ln, double sig)
    {
        const Model &m = fine.m;
        nt = ln.nt;
        const std::vector<int> &nlo = ln.nlo;
        // Nodes of two threads that share an element get different levels: the order is the same as with one thread working on them
        std::vector<short> lv((size_t)ln.N, 0);
        levels = 1;
        for (int t = 1; t < nt; t++) {
            auto after = [&](const int *c, int n, int unit) {
                int l = -1;
                for (int a = 0; a < n; a++) if (c[a] / unit < nlo[(size_t)t]) l = std::max(l, (int)lv[(size_t)(c[a] / unit)]);
                if (l < 0) return;
                for (int a = 0; a < n; a++) {
                    const int k = c[a] / unit;
                    if (k < nlo[(size_t)t] || k >= nlo[(size_t)t + 1]) continue;
                    lv[(size_t)k] = (short)std::max((int)lv[(size_t)k], l + 1);
                    levels = std::max(levels, l + 2);
                }
            };
            const NodeLanes::Range &g = ln.rg[(size_t)t];
            for (size_t i = 0; i < g.kind.size(); i++) if (g.kind[i] & 2) after(&g.cn[10 * i], 10, 24);
            for (const Link &o : links) after(o.q.data(), (int)o.q.size(), 1);
        }
        pt.assign((size_t)nt, {});
        t.resize(24 * (size_t)ln.N);
        float mass[10][10];
        for (int a = 0; a < 10; a++) for (int b = 0; b < 10; b++) mass[a][b] = mass_of(a, b) / 420.0f;
        ln.team([&](int th) {
            Part &p = pt[(size_t)th];
            const NodeLanes::Range &g = ln.rg[(size_t)th];
            const int lo = nlo[(size_t)th], hi = nlo[(size_t)th + 1], nr = hi - lo;
            std::fill(t.data() + 24 * (size_t)lo, t.data() + 24 * (size_t)hi, 0.0f);
            std::vector<int> ns((size_t)levels + 1, 0), es((size_t)nr + 1, 0), el;
            for (int i = lo; i < hi; i++) ns[(size_t)lv[(size_t)i] + 1]++;
            for (int l = 0; l < levels; l++) ns[(size_t)l + 1] += ns[(size_t)l];
            p.lev = ns;
            p.row.resize((size_t)nr);
            for (int i = lo; i < hi; i++) p.row[(size_t)ns[(size_t)lv[(size_t)i]]++] = i;
            // Elements of each node: 16 * its place in the thread's list + which of the ten the node is
            const size_t ne = g.el.size();
            for (size_t i = 0; i < ne; i++)
                for (int a = 0; a < 10; a++) { const int c = g.cn[10 * i + (size_t)a] / 24; if (c >= lo && c < hi) es[(size_t)(c - lo) + 1]++; }
            for (int i = 0; i < nr; i++) es[(size_t)i + 1] += es[(size_t)i];
            el.resize((size_t)es[(size_t)nr]);
            {
                std::vector<int> f(es.begin(), es.end() - 1);
                for (size_t i = 0; i < ne; i++)
                    for (int a = 0; a < 10; a++) { const int c = g.cn[10 * i + (size_t)a] / 24; if (c >= lo && c < hi) el[(size_t)f[(size_t)(c - lo)]++] = 16 * (int)i + a; }
            }
            std::vector<std::vector<std::pair<int, int>>> tied(links.empty() ? 0 : (size_t)nr); // links of a node, its place in them
            for (size_t i = 0; i < links.size(); i++)
                for (size_t a = 0; a < links[i].q.size(); a++) { const int c = links[i].q[a]; if (c >= lo && c < hi) tied[(size_t)(c - lo)].push_back({(int)i, (int)a}); }
            std::vector<int> mark((size_t)ln.N, -1), later;
            p.at.resize(2 * (size_t)nr + 1);
            p.at[0] = 0;
            p.col.reserve(30 * (size_t)nr);
            for (int r = 0; r < nr; r++) {
                const int i = p.row[(size_t)r];
                const short li = lv[(size_t)i];
                later.clear();
                mark[(size_t)i] = r;
                auto see = [&](int c) {
                    if (mark[(size_t)c] == r) return;
                    mark[(size_t)c] = r;
                    const short lc = lv[(size_t)c];
                    if (lc < li || (lc == li && c < i)) p.col.push_back(24 * c); else later.push_back(24 * c);
                };
                for (int q = es[(size_t)(i - lo)]; q < es[(size_t)(i - lo) + 1]; q++) {
                    const int *cn = &g.cn[10 * (size_t)(el[(size_t)q] >> 4)];
                    for (int b = 0; b < 10; b++) see(cn[b] / 24);
                }
                if (!links.empty()) for (const auto &l : tied[(size_t)(i - lo)]) for (int c : links[(size_t)l.first].q) see(c);
                p.at[2 * (size_t)r + 1] = (int)p.col.size();
                p.col.insert(p.col.end(), later.begin(), later.end());
                p.at[2 * (size_t)r + 2] = (int)p.col.size();
            }
            p.col.shrink_to_fit();
            p.a.resize(9 * p.col.size());
            p.unit.resize((size_t)nr);
            std::vector<float> A;
            p.d.resize(6 * (size_t)nr);
            alignas(32) float K[9][16];
            for (int r = 0; r < nr; r++) {
                const int i = p.row[(size_t)r], c0 = p.at[2 * (size_t)r], c1 = p.at[2 * (size_t)r + 2];
                for (int q = c0; q < c1; q++) mark[(size_t)(p.col[(size_t)q] / 24)] = q - c0;
                A.assign(9 * (size_t)(c1 - c0), 0.0f);
                float D[9] = {};
                for (int q = es[(size_t)(i - lo)]; q < es[(size_t)(i - lo) + 1]; q++) {
                    const size_t k = (size_t)(el[(size_t)q] >> 4);
                    const int a = el[(size_t)q] & 15, e = g.el[k];
                    const int *cn = &g.cn[10 * k];
                    double lam, mu;
                    m.elem_lame(e, lam, mu);
                    row_blocks(m, e, g.kind[k] & 1, a, (float)lam, (float)mu, K);
                    if (sig > 0.0) {
                        const double *wd = &m.wdet[4 * (size_t)e];
                        const float s = (float)(sig * m.elem_rho(e) * (wd[0] + wd[1] + wd[2] + wd[3]));
                        for (int b = 0; b < 10; b++) { const float x = s * mass[a][b]; K[0][b] += x; K[4][b] += x; K[8][b] += x; }
                    }
                    for (int b = 0; b < 10; b++) {
                        float *o = cn[b] / 24 == i ? D : A.data() + 9 * (size_t)mark[(size_t)(cn[b] / 24)]; // an element may list a node twice
                        for (int x = 0; x < 9; x++) o[x] += K[x][b];
                    }
                }
                if (!links.empty())
                    for (const auto &l : tied[(size_t)(i - lo)]) {
                        const Link &w = links[(size_t)l.first];
                        const size_t nq = w.q.size();
                        for (size_t b = 0; b < nq; b++) {
                            const float *k = &w.k[9 * (nq * (size_t)l.second + b)];
                            float *o = w.q[b] == i ? D : A.data() + 9 * (size_t)mark[(size_t)w.q[b]];
                            for (int x = 0; x < 9; x++) o[x] += k[x];
                        }
                    }
                float big = 0.0f;
                for (float x : A) big = std::max(big, std::fabs(x));
                const float unit = big > 0.0f ? big / 32767.0f : 1.0f, per = 1.0f / unit;
                p.unit[(size_t)r] = unit;
                int16_t *o = p.a.data() + 9 * (size_t)c0;
                for (size_t q = 0; q < A.size(); q++) {
                    const float x = std::nearbyint(A[q] * per);
                    o[q] = (int16_t)x;
                    D[q % 9] += A[q] - unit * x;
                }
                const double B[6] = {D[0], D[4], D[8], 0.5 * ((double)D[1] + D[3]), 0.5 * ((double)D[2] + D[6]), 0.5 * ((double)D[5] + D[7])};
                NodeLanes::invert(B, ln.held[(size_t)i], &p.d[6 * (size_t)r]);
            }
        });
        std::vector<Link>().swap(links);
        ok = true;
    }

    static FS_LANE_INLINE __m256 open8(const int16_t *a) { return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)a))); }

    // s = A x over the neighbours [q0, q1) of row r
    static FS_LANE_INLINE void add(const Part &p, int r, int q0, int q1, const float *x, fs_v8f *s)
    {
        const int16_t *e = p.a.data() + 9 * (size_t)q0;
        alignas(32) float a[24];
        const int *c = p.col.data();
        fs_v8f u0 = NodeLanes::all(0.0f), u1 = u0, u2 = u0, w0 = u0, w1 = u0, w2 = u0;
        int q = q0;
        for (; q + 2 <= q1; q += 2, e += 18) {
            _mm_prefetch((const char *)(e + 144), _MM_HINT_T0);
            _mm256_store_ps(a, open8(e)); _mm256_store_ps(a + 8, open8(e + 8)); a[16] = e[16]; a[17] = e[17];
            const float *y = x + c[q];
            fs_v8f v = NodeLanes::ld(y);
            u0 += NodeLanes::all(a[0]) * v; u1 += NodeLanes::all(a[3]) * v; u2 += NodeLanes::all(a[6]) * v;
            v = NodeLanes::ld(y + 8);
            u0 += NodeLanes::all(a[1]) * v; u1 += NodeLanes::all(a[4]) * v; u2 += NodeLanes::all(a[7]) * v;
            v = NodeLanes::ld(y + 16);
            u0 += NodeLanes::all(a[2]) * v; u1 += NodeLanes::all(a[5]) * v; u2 += NodeLanes::all(a[8]) * v;
            y = x + c[q + 1];
            v = NodeLanes::ld(y);
            w0 += NodeLanes::all(a[9]) * v; w1 += NodeLanes::all(a[12]) * v; w2 += NodeLanes::all(a[15]) * v;
            v = NodeLanes::ld(y + 8);
            w0 += NodeLanes::all(a[10]) * v; w1 += NodeLanes::all(a[13]) * v; w2 += NodeLanes::all(a[16]) * v;
            v = NodeLanes::ld(y + 16);
            w0 += NodeLanes::all(a[11]) * v; w1 += NodeLanes::all(a[14]) * v; w2 += NodeLanes::all(a[17]) * v;
        }
        if (q < q1) {
            const float *y = x + c[q];
            _mm256_store_ps(a, open8(e)); a[8] = e[8];
            for (int d = 0; d < 3; d++) {
                const fs_v8f v = NodeLanes::ld(y + 8 * d);
                u0 += NodeLanes::all(a[d]) * v; u1 += NodeLanes::all(a[3 + d]) * v; u2 += NodeLanes::all(a[6 + d]) * v;
            }
        }
        const fs_v8f unit = NodeLanes::all(p.unit[(size_t)r]);
        s[0] = unit * (u0 + w0); s[1] = unit * (u1 + w1); s[2] = unit * (u2 + w2);
    }

    FS_LANE_INLINE void solve(const Part &p, int r, const float *rhs, const fs_v8f *s, float *o) const
    {
        const float *d = &p.d[6 * (size_t)r];
        const fs_v8f a = NodeLanes::ld(rhs) - s[0], b = NodeLanes::ld(rhs + 8) - s[1], c = NodeLanes::ld(rhs + 16) - s[2];
        const fs_v8f xy = NodeLanes::all(d[3]), xz = NodeLanes::all(d[4]), yz = NodeLanes::all(d[5]);
        NodeLanes::st(o, NodeLanes::all(d[0]) * a + xy * b + xz * c);
        NodeLanes::st(o + 8, xy * a + NodeLanes::all(d[1]) * b + yz * c);
        NodeLanes::st(o + 16, xz * a + yz * b + NodeLanes::all(d[2]) * c);
    }

    // From the first node to the last. from_zero: z holds nothing yet
    void forward(const NodeLanes &ln, float *z, const float *rhs, bool from_zero) const
    {
        for (int l = 0; l < levels; l++)
            ln.team([&](int th) {
                const Part &p = pt[(size_t)th];
                for (int r = p.lev[(size_t)l]; r < p.lev[(size_t)l + 1]; r++) {
                    const size_t j = 24 * (size_t)p.row[(size_t)r];
                    fs_v8f s[3], w[3];
                    add(p, r, p.at[2 * (size_t)r], p.at[2 * (size_t)r + 1], z, s);
                    for (int d = 0; d < 3; d++) NodeLanes::st(t.data() + j + 8 * (size_t)d, s[d]);
                    if (!from_zero) {
                        add(p, r, p.at[2 * (size_t)r + 1], p.at[2 * (size_t)r + 2], z, w);
                        for (int d = 0; d < 3; d++) s[d] += w[d];
                    }
                    solve(p, r, rhs + j, s, z + j);
                }
            });
    }

    // From the last to the first; t holds the products with the earlier nodes unless !kept
    void backward(const NodeLanes &ln, float *z, const float *rhs, bool kept) const
    {
        for (int l = levels - 1; l >= 0; l--)
            ln.team([&](int th) {
                const Part &p = pt[(size_t)th];
                for (int r = p.lev[(size_t)l + 1] - 1; r >= p.lev[(size_t)l]; r--) {
                    const size_t j = 24 * (size_t)p.row[(size_t)r];
                    fs_v8f s[3], w[3];
                    add(p, r, p.at[2 * (size_t)r + 1], p.at[2 * (size_t)r + 2], z, s);
                    if (kept) for (int d = 0; d < 3; d++) w[d] = NodeLanes::ld(t.data() + j + 8 * (size_t)d);
                    else add(p, r, p.at[2 * (size_t)r], p.at[2 * (size_t)r + 1], z, w);
                    for (int d = 0; d < 3; d++) s[d] += w[d];
                    solve(p, r, rhs + j, s, z + j);
                }
            });
    }

    // The nodes with move[] >= 0 settle with the others held still and no load: from the first to the last and back
    void settle(const NodeLanes &ln, float *z, const int *move) const
    {
        alignas(32) static const float none[24] = {};
        for (int pass = 0; pass < 2; pass++)
            for (int i = 0; i < levels; i++) {
                const int l = pass ? levels - 1 - i : i;
                ln.team([&](int th) {
                    const Part &p = pt[(size_t)th];
                    const int a = p.lev[(size_t)l], b = p.lev[(size_t)l + 1];
                    for (int q = a; q < b; q++) {
                        const int r = pass ? a + b - 1 - q : q, k = p.row[(size_t)r];
                        if (move[k] < 0) continue;
                        const size_t j = 24 * (size_t)k;
                        fs_v8f s[3], w[3];
                        add(p, r, p.at[2 * (size_t)r + 1], p.at[2 * (size_t)r + 2], z, s);
                        if (pass) for (int d = 0; d < 3; d++) w[d] = NodeLanes::ld(t.data() + j + 8 * (size_t)d);
                        else {
                            add(p, r, p.at[2 * (size_t)r], p.at[2 * (size_t)r + 1], z, w);
                            for (int d = 0; d < 3; d++) NodeLanes::st(t.data() + j + 8 * (size_t)d, w[d]);
                        }
                        for (int d = 0; d < 3; d++) s[d] += w[d];
                        solve(p, r, none, s, z + j);
                    }
                });
            }
    }

    // The residual after a sweep needs one half of the matrix: after forward (both = false) minus the later neighbours, after
    // forward and backward the change of the products with the earlier ones. o may be t
    void residual(const NodeLanes &ln, const float *z, bool both, float *o) const
    {
        ln.team([&](int th) {
            const Part &p = pt[(size_t)th];
            const fs_v8f zero = NodeLanes::all(0.0f);
            for (int r = 0; r < (int)p.row.size(); r++) {
                const int i = p.row[(size_t)r], h = ln.held[(size_t)i];
                const size_t j = 24 * (size_t)i, k = 2 * (size_t)r + (both ? 0 : 1);
                fs_v8f s[3];
                add(p, r, p.at[k], p.at[k + 1], z, s);
                for (int d = 0; d < 3; d++) {
                    const fs_v8f x = (both ? NodeLanes::ld(t.data() + j + 8 * (size_t)d) : zero) - s[d];
                    NodeLanes::st(o + j + 8 * (size_t)d, h >> d & 1 ? zero : x);
                }
            }
        });
    }
};
#endif
