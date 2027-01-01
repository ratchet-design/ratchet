// fastmesh/native/fm_tet_par.h - the same steps on many blocks of the mesh at a time (a part of fm_tet.cpp).
//
// Own code. A round cuts the tets into blocks along a Hilbert curve, copies every block into a small mesh of its own,
// works on all of them at the same time and joins them again. The faces between two blocks are walls: they stay as they
// are for that round, and so do the points on them. The next round cuts elsewhere, so they get their turn as well.
// How many blocks there are and where they are cut depends on the mesh alone, never on the number of threads, and the
// blocks are joined in their order. So the result is the same for every number of threads.

struct Pool {
    int n;  // threads at most, the caller among them; they start when there is work for them
    explicit Pool(int n_) : n(std::max(n_, 1)) {}
    ~Pool() {
        { std::lock_guard<std::mutex> l(mu); quit = true; gen.fetch_add(1); }
        cv.notify_all();
        for (std::thread& t : th) t.join();
    }
    // f(i, thread) for all i below count. When some of them fail, the failure of the lowest i goes on to the caller.
    template <class F> void run(int count, const F& f) {
        if (n == 1 || count < 2) { for (int i = 0; i < count; ++i) f(i, 0); return; }
        call = [](const void* g, int i, int k) { (*(const F*)g)(i, k); };
        for (int i = int(th.size()) + 1; i < std::min(n, count); ++i) { const int g = gen.load(); th.emplace_back([this, i, g] { serve(i, g); }); }
        fn = &f; todo = count; bad = count; next.store(0); busy.store(int(th.size()));
        { std::lock_guard<std::mutex> l(mu); gen.fetch_add(1); }
        cv.notify_all();
        work(0);
        for (int k = 0; busy.load(std::memory_order_acquire); ++k) if (k < 4000) _mm_pause(); else std::this_thread::yield();
        if (bad < count) std::rethrow_exception(what);
    }
private:
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<int> gen{0}, next{0}, busy{0};
    void (*call)(const void*, int, int) = nullptr;
    const void* fn = nullptr;
    std::exception_ptr what;
    int todo = 0, bad = 0;
    bool quit = false;
    void work(int k) {
        for (int i; (i = next.fetch_add(1)) < todo;) {
            try { call(fn, i, k); } catch (...) { std::lock_guard<std::mutex> l(mu); if (i < bad) { bad = i; what = std::current_exception(); } }
        }
    }
    void serve(int k, int seen) {
        for (;;) {
            for (int i = 0; i < 20000 && gen.load(std::memory_order_acquire) == seen; ++i) _mm_pause();
            if (gen.load(std::memory_order_acquire) == seen) { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return gen.load() != seen; }); }
            ++seen;
            if (quit) return;
            work(k);
            busy.fetch_sub(1, std::memory_order_release);
        }
    }
};

struct Block {
    Mesh m;
    Buf<int32_t> id;        // the number of every point in the whole mesh
    Buf<uint8_t> fix;       // points that stay where they are: given ones and those on a wall
    Buf<uint8_t> mine;      // points whose tet in Mesh::vt is one of this block
    Buf<int32_t> own, far;  // the walls: 4 * tet + face in the whole mesh on this side and on the other one
    Buf<int32_t> to;        // the number of every tet in the whole mesh afterwards
    int32_t np = 0;         // points from the whole mesh
    size_t lo = 0, hi = 0;  // its tets in Blocks::list
    size_t t1 = 0, p1 = 0;  // where its tets and its new points go in the whole mesh
    int64_t note = 0;       // for the caller
    bool used = false;
};

// What n of a tet is at a wall: -2 - 2 * (index into own and far) - con, where con says that the wall is a face of the
// given surface as well. In the block all walls are marked like such faces.
static inline bool blocks(int32_t n) { return n < -1 && !(n & 1); }

struct Blocks {
    Mesh& m;
    Pool& pool;
    int32_t first;  // points before this one are never free
    int nb = 0;
    std::vector<std::unique_ptr<Block>> b;
    struct Scratch { Work w; Buf<int32_t> map; };
    std::vector<std::unique_ptr<Scratch>> s;
    struct At { int32_t b, i; };  // the block of a tet, -1 for a dead one, and its number there
    Buf<At> at;
    Buf<int32_t> bin, list, end;
    Buf<Tet> t2;
    Buf<uint8_t> fl2;
    Blocks(Mesh& m_, Pool& p, int32_t f) : m(m_), pool(p), first(f) { for (int i = 0; i < p.n; ++i) s.emplace_back(new Scratch); }

    // Cuts the mesh into nb blocks that weigh about the same. A tet goes with that one of its points that comes first on
    // the curve. weight(t) is 1 for tets that need no work. Blocks of such tets alone are not used.
    template <class W> void cut(int nb_, uint64_t turn, const W& weight) {
        nb = nb_;
        const int nt = int(m.t.n), np = int(m.vt.n), nc = std::max(1, std::min(64, nt / 4096)), ns = std::min(np, 64 * nb), fine = 8 * nb;
        while (int(b.size()) < nb) b.emplace_back(new Block);
        bin.resize(np); at.resize(nt);
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (int v = 0; v < np; ++v) if (m.vt[v] >= 0) for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], m.pt(v)[k]); hi[k] = std::max(hi[k], m.pt(v)[k]); }
        const double side = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2])), f = 1023.0 / (2 * side);
        for (int k = 0; k < 3; ++k) lo[k] -= side * double(mix64(3 * turn + k) >> 12) / double(1ull << 52);  // another place for the grid in every round
        auto key = [&](int v) { const double* x = m.pt(v); return uint32_t(HIL.key(uint32_t((x[0] - lo[0]) * f), uint32_t((x[1] - lo[1]) * f), uint32_t((x[2] - lo[2]) * f), 10)); };
        // bins: the curve cut at evenly spaced points of a sample; jump has the first bin for every 4096th of the curve
        std::vector<uint32_t> smp, till(fine);
        for (int i = 0; i < ns; ++i) { const int v = int(int64_t(np) * i / ns); if (m.vt[v] >= 0) smp.push_back(key(v)); }
        std::sort(smp.begin(), smp.end());
        for (int i = 1; i < fine; ++i) till[i - 1] = smp[smp.size() * i / fine];
        till[fine - 1] = ~0u;
        std::vector<int32_t> jump(4096);
        for (uint32_t c = 0, g = 0; c < 4096; ++c) { while (till[g] <= c << 18) ++g; jump[c] = int32_t(g); }
        std::vector<int64_t> cnt(size_t(nc) * fine, 0), wt(size_t(nc) * fine, 0);
        pool.run(nc, [&](int c, int) {
            for (int v = int(int64_t(np) * c / nc), e = int(int64_t(np) * (c + 1) / nc); v < e; ++v) {
                if (m.vt[v] < 0) continue;
                const uint32_t k = key(v);
                int32_t g = jump[k >> 18];
                while (till[g] <= k) ++g;
                bin[v] = g;
            }
        });
        pool.run(nc, [&](int c, int) {
            int64_t *cn = &cnt[size_t(c) * fine], *cw = &wt[size_t(c) * fine];
            for (int t = int(int64_t(nt) * c / nc), e = int(int64_t(nt) * (c + 1) / nc); t < e; ++t) {
                if (m.fl[t] & DEAD) { at[t].b = -1; continue; }
                const int32_t *v = m.t[t].v, g = std::min(std::min(bin[v[0]], bin[v[1]]), std::min(bin[v[2]], bin[v[3]]));
                at[t].b = g;
                ++cn[g];
                cw[g] += weight(t);
            }
        });
        std::vector<int64_t> sum(fine, 0);
        std::vector<int32_t> of(fine);
        int64_t all = 0, run = 0;
        size_t live = 0;
        for (int g = 0; g < fine; ++g) { for (int c = 0; c < nc; ++c) sum[g] += wt[size_t(c) * fine + g]; all += sum[g]; }
        for (int i = 0; i < nb; ++i) { b[i]->used = false; b[i]->lo = b[i]->hi = 0; }
        for (int g = 0, last = -1; g < fine; ++g) {
            const int i = int(std::min<int64_t>(nb - 1, (run + sum[g] / 2) * nb / std::max<int64_t>(all, 1)));
            run += sum[g];
            of[g] = i;
            Block& B = *b[i];
            if (i != last) B.lo = live;
            last = i;
            int64_t n = 0;
            for (int c = 0; c < nc; ++c) { int64_t& q = cnt[size_t(c) * fine + g]; const int64_t k = q; q = int64_t(live); live += size_t(k); n += k; }
            B.used |= sum[g] > n;
            B.hi = live;
        }
        list.resize(live);
        pool.run(nc, [&](int c, int) {
            int64_t* go = &cnt[size_t(c) * fine];
            for (int t = int(int64_t(nt) * c / nc), e = int(int64_t(nt) * (c + 1) / nc); t < e; ++t) {
                if (at[t].b < 0) continue;
                const int64_t p = go[at[t].b]++;
                const int32_t i = of[at[t].b];
                at[t] = {i, int32_t(p - int64_t(b[i]->lo))};
                list[p] = t;
            }
        });
    }
    // The mesh of a block.
    void take(int i, Scratch& S) {
        Block& B = *b[i];
        const int n = int(B.hi - B.lo);
        const int32_t* L = list.p + B.lo;
        for (size_t o = S.map.n; o < m.vt.n; o = m.vt.n) { S.map.resize(m.vt.n); for (size_t v = o; v < m.vt.n; ++v) S.map[v] = -1; }
        int32_t* map = S.map.p;
        Mesh& g = B.m;
        g.t.n = g.fl.n = g.x.n = g.vt.n = g.fre.n = B.own.n = B.far.n = B.id.n = B.fix.n = B.mine.n = 0;
        g.t.reserve(size_t(n) + n / 4 + 64); g.fl.reserve(size_t(n) + n / 4 + 64);
        g.t.resize(n); g.fl.resize(n);
        for (int k = 0; k < n; ++k) {
            const Tet& T = m.t[L[k]];
            Tet& U = g.t[k];
            uint8_t fl = m.fl[L[k]];
            for (int j = 0; j < 4; ++j) {
                const int32_t v = T.v[j];
                int32_t& q = map[v];
                if (q < 0) {
                    q = int32_t(B.id.n);
                    B.id.push(v); B.fix.push(v < first); B.mine.push(at[m.vt[v]].b == i);
                    g.vt.push(k);
                    g.x.resize(g.x.n + 4);
                    _mm256_store_pd(g.x.p + g.x.n - 4, _mm256_load_pd(m.pt(v)));
                }
                U.v[j] = q;
            }
            for (int f = 0; f < 4; ++f) {
                const int32_t u = T.n[f];
                if (u < 0) { U.n[f] = -1; continue; }
                const At a = at[u >> 2];
                if (a.b == i) { U.n[f] = 4 * a.i + (u & 3); continue; }
                U.n[f] = -2 - 2 * int32_t(B.own.n) - (fl >> f & 1);
                fl |= uint8_t(1 << f);
                B.own.push(4 * L[k] + f); B.far.push(u);
                for (int j = 0; j < 3; ++j) B.fix[U.v[FV[f][j]]] = 1;
            }
            g.fl[k] = fl;
        }
        B.np = int32_t(B.id.n);
        for (int32_t v = 0; v < B.np; ++v) map[B.id[v]] = -1;
        S.w.points(B.np);
        S.w.rnd = 12345;
    }
    // Everything back into the whole mesh, block after block, so that near tets are near in memory as well. No dead tets
    // are left.
    void join() {
        size_t nt = 0, np = m.vt.n;
        const size_t had = np;
        for (int i = 0; i < nb; ++i) {
            Block& B = *b[i];
            B.t1 = nt; B.p1 = np;
            nt += B.used ? B.m.t.n - B.m.fre.n : B.hi - B.lo;
            if (B.used) for (size_t k = B.np; k < B.m.vt.n; ++k) np += B.m.vt[k] >= 0;
        }
        end.resize(4 * m.t.n);
        t2.n = fl2.n = 0;
        t2.resize(nt); fl2.resize(nt); m.x.resize(4 * np); m.vt.resize(np);
        const int nc = std::max(1, std::min(64, int(had / 4096)));
        auto to = [&](int32_t t) { return int32_t(b[at[t].b]->t1) + at[t].i; };  // for tets of blocks that are not used
        pool.run(nc, [&](int c, int) { for (size_t v = had * c / nc, e = had * (c + 1) / nc; v < e; ++v) if (m.vt[v] >= 0 && !b[at[m.vt[v]].b]->used) m.vt[v] = to(m.vt[v]); });
        pool.run(nb, [&](int i, int) {
            Block& B = *b[i];
            if (!B.used) return;
            int32_t j = int32_t(B.t1), p = int32_t(B.p1);
            B.to.resize(B.m.t.n);
            for (size_t k = 0; k < B.m.t.n; ++k) {
                if (B.m.fl[k] & DEAD) continue;
                const Tet& T = B.m.t[k];
                for (int f = 0; f < 4; ++f) if (T.n[f] < -1) end[B.own[(-2 - T.n[f]) >> 1]] = 4 * j + f;
                B.to[k] = j++;
            }
            B.id.resize(B.m.vt.n);
            for (size_t k = B.np; k < B.m.vt.n; ++k) B.id[k] = B.m.vt[k] >= 0 ? p++ : -1;
            for (size_t k = 0; k < B.m.vt.n; ++k) {
                const int32_t v = B.id[k];
                const bool old = int32_t(k) < B.np;
                if (v < 0 || (old && !B.mine[k])) continue;
                m.vt[v] = B.m.vt[k] < 0 ? -1 : B.to[B.m.vt[k]];
                if (!old || !B.fix[k]) _mm256_store_pd(m.x.p + 4 * size_t(v), _mm256_load_pd(B.m.pt(int32_t(k))));
            }
        });
        pool.run(nb, [&](int i, int) {
            Block& B = *b[i];
            Tet* U = t2.p + B.t1;
            uint8_t* fl = fl2.p + B.t1;
            auto over = [&](int32_t o) { return b[at[o >> 2].b]->used ? end[o] : 4 * to(o >> 2) + (o & 3); };
            if (!B.used) {
                for (size_t k = B.lo; k < B.hi; ++k, ++U) {
                    *U = m.t[list[k]];
                    *fl++ = m.fl[list[k]];
                    for (int32_t& n : U->n) if (n >= 0) n = over(n);
                }
                return;
            }
            for (size_t k = 0; k < B.m.t.n; ++k) {
                uint8_t g = B.m.fl[k];
                if (g & DEAD) continue;
                const Tet& T = B.m.t[k];
                for (int f = 0; f < 4; ++f) {
                    const int32_t n = T.n[f];
                    U->v[f] = B.id[T.v[f]];
                    U->n[f] = n >= 0 ? 4 * B.to[n >> 2] + (n & 3) : n == -1 ? -1 : over(B.far[(-2 - n) >> 1]);
                    if (blocks(n)) g &= uint8_t(~(1 << f));
                }
                ++U;
                *fl++ = g;
            }
        });
        m.t.swap(t2); m.fl.swap(fl2);
        m.fre.n = 0;
    }
    // One round: op(block, scratch) for every block that has work.
    template <class W, class F> void round(int count, uint64_t turn, const W& weight, const F& op) {
        cut(count, turn, weight);
        pool.run(nb, [&](int i, int k) { if (b[i]->used) { take(i, *s[k]); op(*b[i], s[k]->w); } });
        join();
    }
};
