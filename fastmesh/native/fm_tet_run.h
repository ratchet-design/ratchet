// fastmesh/native/fm_tet_run.h - fills the bodies with good tets, in blocks when that pays (a part of fm_tet.cpp).

// Blocks for a mesh of n tets: 5000 tets in each, and more from 80 000 on, where copying them would cost too much.
static int blocks_for(int64_t n) { return int(std::min<int64_t>(std::max(std::min<int64_t>(n / 5000, 16), n / 15000), 256)); }

static void inside(Refine& f, Optimize& o, Pool& pool) {
    Mesh& m = f.m;
    int64_t sum = 0;
    for (size_t t = 0; t < m.t.n; ++t) if (!(m.fl[t] & DEAD)) sum += 1 + f.need(int32_t(t));
    int nb = blocks_for(sum);
    if (nb < 3) {
        f.run();
        o.open();
        o.room = int64_t(m.vt.n / 32);
        for (int k = 0; k < 3; ++k) o.pass();
        o.repairs(8);
        o.finish();
        return;
    }
    f.sow(2.5);
    Blocks b(m, pool, o.first);
    uint64_t turn = 0;
    // new points: a block leaves the tets at its walls for the next round, which has fewer blocks
    for (int64_t left = 1, k = nb; left; k = std::min(k, left / 5000)) {
        if (k < 3) { f.run(true); break; }
        const bool again = turn > 0;
        b.round(int(k), ++turn, [&](int t) { return again && !(m.fl[t] & WAIT) ? 1 : 2 + f.need(t); }, [&](Block& B, Work& w) {
            Refine r(B.m, w);
            r.hmax = f.hmax; r.field = f.field;
            B.note = r.run(again);
        });
        left = 0;
        for (int i = 0; i < b.nb; ++i) if (b.b[i]->used) left += b.b[i]->note;
    }
    nb = std::max(1, blocks_for(int64_t(m.t.n - m.fre.n)));
    for (int k = 0; k < 4; ++k) b.round(nb, ++turn, [](int) { return 2; }, [&](Block& B, Work& w) {
        Optimize p(B.m, w, 0);
        p.fix = &B.fix;
        p.open();
        p.pass();
        if (k < 2) return;
        p.room = B.np / 128;
        p.repairs(4);
    });
    // what is left are bad tets at the last walls
    o.open();
    o.when.fill(m.vt.n, -9);
    for (int i = 0; i < b.nb; ++i) for (size_t j = 0; j < b.b[i]->own.n; ++j) {
        const int32_t e = b.end[b.b[i]->own[j]];
        for (int k = 0; k < 3; ++k) o.when[m.t[e >> 2].v[FV[e & 3][k]]] = 0;
    }
    o.room = int64_t(m.vt.n / 64);
    o.repairs(8);
    o.finish();
}
