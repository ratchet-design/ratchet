// The preconditioner of the modal solver: one V-cycle between the fine and the coarse mesh, and the nodes a glued face hangs on.
#include "modal_parts.hpp"

namespace fs {
namespace modal_parts {

void FaceSolve::build(const ModalFineOp &fine, double sigma)
{
    on = false;
    const Model &m = fine.m;
    const TieElim &tie = fine.tie;
    const LinearSprings &spr = fine.spr;
    if (!tie.active || !m.slaves.empty() || m.has_transform) return;
    if (m.jinv.size() < 36 * (size_t)m.n_elems || m.wdet.size() < 4 * (size_t)m.n_elems) return;
    const int N = m.n_nodes;
    // What each direction of a glued node follows, down to nodes that are free (masters come first in tie.order)
    struct Term { int node; double w; };
    std::vector<std::array<std::vector<Term>, 3>> follow(tie.order.size());
    std::vector<int> row((size_t)N, -1), nodes;
    for (size_t i = 0; i < tie.order.size(); i++) {
        const auto &te = tie.order[i];
        for (int d = 0; d < 3; d++) {
            auto &f = follow[i][(size_t)d];
            if (!te.dof_on[d]) { f.push_back({te.slave, 1.0}); continue; }
            auto add = [&](int node, double w) {
                for (auto &t : f) if (t.node == node) { t.w += w; return; }
                f.push_back({node, w});
            };
            for (int a = 0; a < te.n_master; a++) {
                const int j = tie.node_entry[(size_t)te.master[a]];
                if (j < 0) add(te.master[a], te.w[a]);
                else for (const auto &t : follow[(size_t)j][(size_t)d]) add(t.node, te.w[a] * t.w);
            }
            for (const auto &t : f) if (row[(size_t)t.node] < 0) { row[(size_t)t.node] = (int)nodes.size(); nodes.push_back(t.node); }
        }
    }
    if (nodes.empty()) return;
    const int R = (int)nodes.size();
    // Worth it while it is small beside the V-cycle. That one does about 9000 operations an element, in single precision on all
    // threads; the two solves here do 4 for each entry of the factor of a sheet (36 R log2 R by nested dissection) and 4 for each
    // of the some 400 entries of a node's rows, about four times as slowly. Half a V-cycle is the limit.
    const double work = 4.0 * R * (36.0 * std::log2(R + 1.0) + 400.0);
    if (4.0 * work > 0.5 * 9000.0 * (double)m.n_elems) return;
    auto entry = [&](int node) { return tie.node_entry[(size_t)node]; };

    // The parts that reach these nodes: elements, and springs as parts of two nodes
    struct Part { int elem, spring; std::vector<int> nd; std::vector<double> k; };
    std::vector<Part> part;
    auto reaches = [&](int node) { return row[(size_t)node] >= 0 || entry(node) >= 0; };
    for (int e = 0; e < m.n_elems; e++) {
        const int *c = &m.tets[10 * (size_t)e];
        for (int a = 0; a < 10; a++) if (reaches(c[a])) { part.push_back({e, -1, {}, {}}); break; }
    }
    for (int i = 0; i < (int)spr.items.size(); i++) {
        const auto &it = spr.items[(size_t)i];
        if ((it.n1 >= 0 && reaches(it.n1)) || (it.n2 >= 0 && reaches(it.n2))) part.push_back({-1, i, {}, {}});
    }
    if (4 * part.size() > (size_t)m.n_elems + 1000) return; // their matrices are held for a moment
    auto fill = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        double ke[900], me[900];
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            Part &p = part[(size_t)i];
            int c[10], nn = 0;
            if (p.elem >= 0) {
                nn = 10;
                std::copy_n(&m.tets[10 * (size_t)p.elem], 10, c);
                double lam, mu;
                m.elem_lame(p.elem, lam, mu);
                fs_tet10_ke(&m.jinv[36 * (size_t)p.elem], &m.wdet[4 * (size_t)p.elem], lam, mu, ke);
                if (sigma > 0.0) {
                    fs_tet10_me(&m.wdet[4 * (size_t)p.elem], m.elem_rho(p.elem), me);
                    for (int q = 0; q < 900; q++) ke[q] += sigma * me[q];
                }
            } else {
                const auto &it = spr.items[(size_t)p.spring];
                double b[6] = {0, 0, 0, 0, 0, 0};
                c[nn++] = it.n1;
                if (it.type != Deck::SpringType::Spring1) c[nn++] = it.n2;
                if (it.type == Deck::SpringType::SpringA) for (int d = 0; d < 3; d++) { b[d] = -it.n0[d]; b[3 + d] = it.n0[d]; }
                else { b[it.d1] = 1.0; if (nn == 2) b[3 + it.d2] = -1.0; }
                for (int x = 0; x < 3 * nn; x++) for (int y = 0; y < 3 * nn; y++) ke[3 * nn * x + y] = it.k * b[x] * b[y];
            }
            if (std::none_of(c, c + nn, [&](int v) { return entry(v) >= 0; })) {
                p.nd.assign(c, c + nn);
                p.k.assign(ke, ke + (size_t)(9 * nn * nn));
                continue;
            }
            auto terms = [&](int a, int d, auto &&f) {
                const int j = entry(c[a]);
                if (j < 0) f(c[a], 1.0);
                else for (const auto &t : follow[(size_t)j][(size_t)d]) f(t.node, t.w);
            };
            for (int a = 0; a < nn; a++) for (int d = 0; d < 3; d++)
                terms(a, d, [&](int node, double) { if (std::find(p.nd.begin(), p.nd.end(), node) == p.nd.end()) p.nd.push_back(node); });
            const int k = 3 * (int)p.nd.size();
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> G = Eigen::MatrixXd::Zero(3 * nn, k);
            for (int a = 0; a < nn; a++) for (int d = 0; d < 3; d++)
                terms(a, d, [&](int node, double w) { G(3 * a + d, 3 * (int)(std::find(p.nd.begin(), p.nd.end(), node) - p.nd.begin()) + d) += w; });
            const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> S =
                G.transpose() * Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(ke, 3 * nn, 3 * nn) * G;
            p.k.assign(S.data(), S.data() + (size_t)k * (size_t)k);
        }
    };
    if (fsspin::threads() > 1 && part.size() > 256) fsspin::prange((std::ptrdiff_t)part.size(), fill);
    else fill(0, (std::ptrdiff_t)part.size());

    // Rows of 3x3 blocks
    std::vector<std::vector<int>> of((size_t)R), adj((size_t)R);
    for (int i = 0; i < (int)part.size(); i++) for (int nd : part[(size_t)i].nd) if (row[(size_t)nd] >= 0) of[(size_t)row[(size_t)nd]].push_back(i);
    std::vector<int> inner(3 * (size_t)R, -1); // direction of a row's node -> row
    dof.clear(); ptr.assign(1, 0); col.clear(); val.clear();
    for (int r = 0; r < R; r++) for (int d = 0; d < 3; d++) {
        const int u = 3 * m.qn[(size_t)nodes[(size_t)r]] + d;
        if (!fine.fixed_eff[(size_t)u]) { inner[3 * (size_t)r + (size_t)d] = (int)dof.size(); dof.push_back(u); }
    }
    if (dof.empty()) return;
    std::vector<int> at((size_t)N, -1);
    std::vector<double> blk;
    Csr A;
    A.n = (int)dof.size();
    A.ptr.assign(1, 0);
    std::vector<int> acol; std::vector<double> aval;
    std::vector<std::pair<int, double>> sorted;
    for (int r = 0; r < R; r++) {
        const int me_ = nodes[(size_t)r];
        auto &ad = adj[(size_t)r];
        for (int i : of[(size_t)r]) for (int nd : part[(size_t)i].nd) if (at[(size_t)nd] < 0) { at[(size_t)nd] = (int)ad.size(); ad.push_back(nd); }
        const size_t w = 3 * ad.size();
        blk.assign(3 * w, 0.0);
        for (int i : of[(size_t)r]) {
            const Part &p = part[(size_t)i];
            const size_t k = 3 * p.nd.size(), x = 3 * (size_t)(std::find(p.nd.begin(), p.nd.end(), me_) - p.nd.begin());
            for (size_t b = 0; b < p.nd.size(); b++) {
                const size_t y = 3 * (size_t)at[(size_t)p.nd[b]];
                for (size_t d = 0; d < 3; d++) for (size_t c = 0; c < 3; c++) blk[d * w + y + c] += p.k[(x + d) * k + 3 * b + c];
            }
        }
        for (int d = 0; d < 3; d++) {
            if (inner[3 * (size_t)r + (size_t)d] < 0) continue;
            sorted.clear();
            for (size_t b = 0; b < ad.size(); b++) for (int c = 0; c < 3; c++) {
                const int u = 3 * m.qn[(size_t)ad[b]] + c;
                const double v = blk[(size_t)d * w + 3 * b + (size_t)c];
                if (fine.fixed_eff[(size_t)u]) continue;
                col.push_back(u); val.push_back(v);
                const int rb = row[(size_t)ad[b]];
                if (rb >= 0) sorted.push_back({inner[3 * (size_t)rb + (size_t)c], v});
            }
            ptr.push_back((int)col.size());
            std::sort(sorted.begin(), sorted.end());
            for (const auto &t : sorted) { acol.push_back(t.first); aval.push_back(t.second); }
            A.ptr.push_back((int)acol.size());
        }
        for (int nd : ad) at[(size_t)nd] = -1;
    }
    A.col.resize(acol.size()); std::copy(acol.begin(), acol.end(), A.col.begin());
    A.val.resize(aval.size()); std::copy(aval.begin(), aval.end(), A.val.begin());
    on = chol.factor(A);
    if (env_num("FS_MODAL_PROF", 0.0) != 0.0) std::fprintf(stderr, "  glued face: %d nodes, %zu parts, %s\n", R, part.size(), on ? "solved exactly" : "no factor");
}

void FaceSolve::before(const Eigen::MatrixXd &G, Eigen::MatrixXd &Y, float *r) const
{
    chol.solve_block(G, Y);
    const int k = (int)G.cols();
    for (int i = 0; i < (int)dof.size(); i++) {
        float y[8] = {};
        for (int v = 0; v < k; v++) y[v] = (float)Y(i, v);
        for (int q = ptr[(size_t)i]; q < ptr[(size_t)i + 1]; q++) {
            float *o = r + 8 * (size_t)col[(size_t)q];
            const float a = (float)val[(size_t)q];
            for (int v = 0; v < 8; v++) o[v] -= a * y[v];
        }
    }
}

void FaceSolve::after(Eigen::MatrixXd &G, Eigen::MatrixXd &Y, float *z) const
{
    const int k = (int)G.cols(), g = (int)dof.size();
    auto add = [&] { for (int i = 0; i < g; i++) for (int v = 0; v < k; v++) z[8 * (size_t)dof[(size_t)i] + (size_t)v] += (float)Y(i, v); };
    add();
    for (int i = 0; i < g; i++) {
        double s[8] = {};
        for (int q = ptr[(size_t)i]; q < ptr[(size_t)i + 1]; q++) {
            const float *x = z + 8 * (size_t)col[(size_t)q];
            const double a = val[(size_t)q];
            for (int v = 0; v < 8; v++) s[v] += a * (double)x[v];
        }
        for (int v = 0; v < k; v++) G(i, v) -= s[v];
    }
    chol.solve_block(G, Y);
    add();
}

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
void ModalPrecond::coarse_solve(int k, int c0) const
{
    const int nc = cm.co.mc.nq();
    Ec_ws.resize(nc, Rc_ws.cols());
    if (use_chol && chol.ok) chol.solve_cols(k, Rc_ws.col(c0).data(), Ec_ws.col(c0).data());
    else if (amg && amg->ok()) {
        Vec a((size_t)nc), b((size_t)nc);
        for (int c = c0; c < c0 + k; c++) {
            std::memcpy(a.data(), Rc_ws.col(c).data(), (size_t)nc * sizeof(double));
            amg->apply(a, b);
            std::memcpy(Ec_ws.col(c).data(), b.data(), (size_t)nc * sizeof(double));
        }
    } else Ec_ws.middleCols(c0, k).setZero();
}

template <typename Mat>
void ModalPrecond::apply_lanes(const Mat &KX, const Mat &MX, const int *act, const double *lam, int k, Mat &Z, std::vector<double> *out_nrm2) const
{
    const int n = fine.n, nc_nodes = cm.co.mc.n_nodes, nc = cm.co.mc.nq(), ng = (k + 7) / 8, nt = ln.nt;
    Z.resize(n, k);
    Rc_ws.resize(nc, k);
    lane_block(2 * ng - 1);
    ln.ec.resize(24 * (size_t)nc_nodes);
    const int *rp = cm.co.rptr.data(), *rc = cm.co.rcol.data(), *p1 = cm.co.c1.data(), *p2 = cm.co.c2.data();
    const double *rw = cm.co.rw.data();
    const char *fc = linked ? none_c.data() : cm.fixed_c.data(); // of a node of the coarse mesh
    if (linked) node_ws.resize(3 * nc_nodes, 8);
    float *pp = gs.t.data();
    const fs_v8f zero = NodeLanes::all(0.0f);
    std::vector<Eigen::MatrixXd> face_g((size_t)ng), face_y((size_t)ng);
    auto lap = [&](double &t) { return prof && prof->on ? (t = now_s()) : 0.0; };
    double t0 = 0.0, t1 = 0.0;

    for (int g = 0; g < ng; g++) {
        float *z = ln.z[(size_t)g].data(), *r = ln.r[(size_t)g].data();
        const int bs = std::min(8, k - 8 * g);
        const double *kx[8], *mx[8];
        double ev[8];
        for (int v = 0; v < bs; v++) {
            const int c = act[8 * g + v];
            kx[v] = mat_col(KX, c); mx[v] = mat_col(MX, c); ev[v] = lam[c];
        }
        lap(t0);
        auto pack = [&](int t) {
            const int lo = ln.nlo[(size_t)t], hi = ln.nlo[(size_t)t + 1];
            for (int a = lo; a < hi; a += 64) {
                const int b = std::min(hi, a + 64);
                int i = 3 * a;
                for (; i + 4 <= 3 * b; i += 4) {
                    __m256d q[8];
                    for (int v = 0; v < 8; v++)
                        q[v] = v < bs ? _mm256_sub_pd(_mm256_loadu_pd(kx[v] + i), _mm256_mul_pd(_mm256_set1_pd(ev[v]), _mm256_loadu_pd(mx[v] + i))) : _mm256_setzero_pd();
                    NodeLanes::put4(q, r + 8 * (size_t)i);
                }
                for (; i < 3 * b; i++)
                    for (int v = 0; v < 8; v++) r[8 * (size_t)i + (size_t)v] = v < bs ? (float)(kx[v][i] - ev[v] * mx[v][i]) : 0.0f;
            }
        };
        ln.team(pack);
        if (face.on) {
            Eigen::MatrixXd &G = face_g[(size_t)g];
            G.resize((int)face.dof.size(), bs);
            for (int v = 0; v < bs; v++)
                for (int i = 0; i < (int)face.dof.size(); i++) { const int u = face.dof[(size_t)i]; G(i, v) = kx[v][u] - ev[v] * mx[v][u]; }
            face.before(G, face_y[(size_t)g], r);
        }
        gs.forward(ln, z, r, true);
        gs.backward(ln, z, r, true);
        lap(t1);
        if (prof && prof->on) prof->pre_smooth += t1 - t0;
        // The residual, in p: the smoothing after the correction starts with new directions
        gs.residual(ln, z, true, pp);
        lap(t0);
        if (prof && prof->on) prof->pre_res += t0 - t1;
        double *out[8];
        for (int v = 0; v < bs; v++) out[v] = linked ? node_ws.col(v).data() : Rc_ws.col(8 * g + v).data();
        ln.team([&](int t) {
            const int lo = (int)((long long)nc_nodes * t / nt), hi = (int)((long long)nc_nodes * (t + 1) / nt);
            for (int cn = lo; cn < hi; cn++) {
                fs_v8f s[3] = {zero, zero, zero};
                for (int q = rp[cn]; q < rp[cn + 1]; q++) {
                    const float *a = pp + 24 * (size_t)rc[q];
                    const fs_v8f w = NodeLanes::all((float)rw[q]);
                    for (int d = 0; d < 3; d++) s[d] += w * NodeLanes::ld(a + 8 * d);
                }
                for (int d = 0; d < 3; d++) {
                    const size_t i = 3 * (size_t)cn + (size_t)d;
                    float o[8];
                    NodeLanes::st(o, fc[i] ? zero : s[d]);
                    for (int v = 0; v < bs; v++) out[v][i] = (double)o[v];
                }
            }
        });
        if (linked) ln.team([&](int t) { for (int v = t; v < bs; v += nt) coarse_down(out[v], Rc_ws.col(8 * g + v).data()); });
        lap(t1);
        if (prof && prof->on) prof->pre_restrict += t1 - t0;
    }

    lap(t0);
    coarse_solve(k);
    if (linked) for (int c = 0; c < k; c++) for (int i = 0; i < nc; i++) if (cm.fixed_c[(size_t)i]) Ec_ws(i, c) = 0.0;
    lap(t1);
    if (prof && prof->on) prof->pre_coarse += t1 - t0;

    for (int g = 0; g < ng; g++) {
        float *z = ln.z[(size_t)g].data(), *r = ln.r[(size_t)g].data(), *ec = ln.ec.data();
        const int bs = std::min(8, k - 8 * g);
        lap(t0);
        const double *in[8];
        double *zo[8];
        if (linked) ln.team([&](int t) { for (int v = t; v < bs; v += nt) coarse_up(Ec_ws.col(8 * g + v).data(), node_ws.col(v).data()); });
        for (int v = 0; v < bs; v++) { in[v] = linked ? node_ws.col(v).data() : Ec_ws.col(8 * g + v).data(); zo[v] = mat_col(Z, 8 * g + v); }
        ln.team([&](int t) {
            const int lo = (int)((long long)nc_nodes * t / nt), hi = (int)((long long)nc_nodes * (t + 1) / nt);
            for (int i = 3 * lo; i < 3 * hi; i++)
                for (int v = 0; v < 8; v++) ec[8 * (size_t)i + (size_t)v] = v < bs && !fc[i] ? (float)in[v][i] : 0.0f;
        });
        const fs_v8f half = NodeLanes::all(0.5f);
        ln.team([&](int t) {
            for (int q = ln.nlo[(size_t)t]; q < ln.nlo[(size_t)t + 1]; q++) {
                if (p1[q] < 0) continue;
                float *o = z + 24 * (size_t)q;
                const float *a = ec + 24 * (size_t)p1[q], *b = p2[q] < 0 ? a : ec + 24 * (size_t)p2[q];
                const int h = ln.held[(size_t)q];
                for (int d = 0; d < 3; d++) {
                    const fs_v8f x = NodeLanes::ld(o + 8 * d) + half * (NodeLanes::ld(a + 8 * d) + NodeLanes::ld(b + 8 * d));
                    NodeLanes::st(o + 8 * d, h >> d & 1 ? zero : x);
                }
            }
        });
        lap(t1);
        if (prof && prof->on) prof->pre_prolong += t1 - t0;
        gs.forward(ln, z, r, false);
        gs.backward(ln, z, r, true);
        if (face.on) face.after(face_g[(size_t)g], face_y[(size_t)g], z);
        std::vector<double> nrm(8 * (size_t)nt, 0.0);
        ln.team([&](int t) {
            __m256d acc[8];
            double tail[8] = {0};
            for (auto &x : acc) x = _mm256_setzero_pd();
            int i = 3 * ln.nlo[(size_t)t];
            const int hi = 3 * ln.nlo[(size_t)t + 1];
            for (; i + 4 <= hi; i += 4) {
                __m256d a[8];
                NodeLanes::get4(z + 8 * (size_t)i, a);
                for (int v = 0; v < bs; v++) { _mm256_storeu_pd(zo[v] + i, a[v]); acc[v] = _mm256_add_pd(acc[v], _mm256_mul_pd(a[v], a[v])); }
            }
            for (; i < hi; i++)
                for (int v = 0; v < bs; v++) { const double x = z[8 * (size_t)i + (size_t)v]; zo[v][i] = x; tail[v] += x * x; }
            for (int v = 0; v < bs; v++) nrm[8 * (size_t)t + (size_t)v] = fs_hsum256_pd(acc[v]) + tail[v];
        });
        if (out_nrm2)
            for (int v = 0; v < bs; v++) {
                double s = 0.0;
                for (int t = 0; t < nt; t++) s += nrm[8 * (size_t)t + (size_t)v];
                (*out_nrm2)[(size_t)(8 * g + v)] = s;
            }
        lap(t0);
        if (prof && prof->on) prof->pre_smooth += t0 - t1;
    }
    if (prof && prof->on) prof->pre_cols += k;
}
#endif

void ModalPrecond::init_lanes(double sigma)
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (!fast_pmg || (face.on && !linked) || eq.active || env_num("FS_MODAL_LANES", 1.0) == 0.0) return;
    const double t = now_s();
    fs::mem::Scope ms("modal_lanes");
    if (linked) {
        std::vector<char> plain;
        gs.link(fine, sigma, plain);
        if (ln.build_linked(fine, plain)) gs.build(fine, ln, sigma);
        std::vector<NodeLanes::Range>().swap(ln.rg);
        if (prof && prof->on) std::fprintf(stderr, "  blocks: %d levels, %.1f ms\n", gs.levels, 1e3 * (now_s() - t));
        return;
    }
    ln.build(fine);
    const double t2 = now_s();
    if (prof && prof->on) std::fprintf(stderr, "  lanes: build %.1f ms\n", 1e3 * (t2 - t));
    ms.set("modal_blocks");
    gs.build(fine, ln, sigma);
    if (prof && prof->on) std::fprintf(stderr, "  blocks: %d levels, %.1f ms\n", gs.levels, 1e3 * (now_s() - t2));
#else
    (void)sigma;
#endif
}

void ModalPrecond::coarse_solve(const Eigen::MatrixXd &Rc, Eigen::MatrixXd &Ec) const
{
    const int nc = cm.co.mc.nq(), k = (int)Rc.cols();
    if (use_chol && chol.ok) {
        chol.solve_block(Rc, Ec);
    } else if (amg && amg->ok()) {
        Ec.resize(nc, k);
        Vec rvec((size_t)nc), zvec((size_t)nc);
        for (int col = 0; col < k; col++) {
            std::memcpy(rvec.data(), Rc.col(col).data(), (size_t)nc * sizeof(double));
            amg->apply(rvec, zvec);
            std::memcpy(Ec.col(col).data(), zvec.data(), (size_t)nc * sizeof(double));
        }
    } else {
        Ec.setZero(nc, k);
    }
}

void ModalPrecond::init_smoother(double sigma, bool lanes)
{
    const int n = fine.n, N = fine.Nq;
    dinv.assign((size_t)n, 0.0);
    for (int i = 0; i < n; i++) {
        if (fine.fixed_eff[i]) continue;
        const double d = fine.diag_k[i] + sigma * fine.diag_m[i];
        if (d > 0.0) dinv[i] = 1.0 / d;
    }
    if (env_num("FS_MODAL_FACE", 1.0) != 0.0) face.build(fine, sigma);
    linked = fine.linked && env_num("FS_MODAL_RIGID_FAST", 1.0) != 0.0;
    fast_pmg = (int)cm.co.c1.size() == N && ((fine.fast_direct && cm.is_direct_transfer()) || linked);
    if (linked) none_c.assign(3 * (size_t)cm.co.mc.n_nodes, 0);
    dinv4_exact_mask = false;
    if (fast_pmg) {
        dinv4.assign(4 * (size_t)N, 0.0f);
        dinv4_exact_mask = true;
        for (int k = 0; k < N; k++) {
            for (int c = 0; c < 3; c++) {
                const float dv = (float)dinv[3 * (size_t)k + (size_t)c];
                dinv4[4 * (size_t)k + (size_t)c] = dv;
                if ((dv > 0.0f) != (fine.fixed_eff[3 * (size_t)k + (size_t)c] == 0)) dinv4_exact_mask = false;
            }
        }
    }
    smooth_deg = std::max(1, (int)env_num("FS_MODAL_SMOOTH_DEG", 3));
    pre_deg = std::max(1, (int)env_num("FS_MODAL_PRE_DEG", smooth_deg));
    post_deg = std::max(1, (int)env_num("FS_MODAL_POST_DEG", smooth_deg));
    if (eq.active) pre_deg = post_deg = smooth_deg;
    if (lanes) init_lanes(sigma);
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (gs.ok) return; // Gauss-Seidel needs no bound of the spectrum
#endif
    // Estimate lambda_max(D^-1 (K + sigma M)) via 8 power/Lanczos steps in FP32
    const int lz = std::max(2, (int)env_num("FS_MODAL_LMAX_STEPS", 8));
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(lz, lz);
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (fast_pmg) {
        const size_t n4 = 4 * (size_t)N;
        NoInitVec<float> sdi4(n4), v4(n4), vp4(n4), z4(n4), w4(n4);
        const float *di4 = dinv4.data();
        const char *fx = fine.fixed_eff.data();
        const bool spin = fsspin::threads() > 1 && N >= 2048;
        const int nT = spin ? fsspin::threads() : 1;
        std::vector<double> tsum((size_t)nT, 0.0);

        auto run_p = [&](auto &&fn) {
            if (nT > 1) fsspin::pfor(nT, fn);
            else fn(0);
        };
        auto init_v = [&](int t) {
            const int a = (int)((long long)N * t / nT), b = (int)((long long)N * (t + 1) / nT);
            double s = 0.0;
            for (int k = a; k < b; k++) {
                const size_t k4 = 4 * (size_t)k, k3 = 3 * (size_t)k;
                for (int c = 0; c < 3; c++) {
                    const float dv = di4[k4 + (size_t)c];
                    sdi4[k4 + (size_t)c] = (dv > 0.0f) ? std::sqrt(dv) : 0.0f;
                    const uint32_t h = (uint32_t)(k3 + (size_t)c + 1) * 2654435761u;
                    const float vv = fx[k3 + (size_t)c] ? 0.0f : (float)((double)(h & 0xFFFFu) / 32768.0 - 1.0);
                    v4[k4 + (size_t)c] = vv;
                    vp4[k4 + (size_t)c] = 0.0f;
                    s += (double)vv * (double)vv;
                }
                sdi4[k4 + 3] = 0.0f; v4[k4 + 3] = 0.0f; vp4[k4 + 3] = 0.0f;
            }
            tsum[(size_t)t] = s;
        };
        run_p(init_v);
        double vn2 = 0.0;
        for (int t = 0; t < nT; t++) vn2 += tsum[(size_t)t];
        if (vn2 > 0.0) {
            const float inv_vn = (float)(1.0 / std::sqrt(vn2));
            const __m256 vsc = _mm256_set1_ps(inv_vn);
            auto sc_v = [&](int t) {
                const size_t j0 = 4 * (size_t)((long long)N * t / nT);
                const size_t j1 = 4 * (size_t)((long long)N * (t + 1) / nT);
                float *vp = v4.data();
                size_t j = j0;
                for (; j + 7 < j1; j += 8) _mm256_storeu_ps(vp + j, _mm256_mul_ps(_mm256_loadu_ps(vp + j), vsc));
                for (; j < j1; j++) vp[j] *= inv_vn;
            };
            run_p(sc_v);
        }
        const bool with_m = (fine.sigma > 0.0);
        const float *zptr = z4.data();
        float *wptr = w4.data();
        double beta = 0.0;
        for (int it = 0; it < lz; it++) {
            auto prep_z = [&](int t) {
                const size_t j0 = 4 * (size_t)((long long)N * t / nT);
                const size_t j1 = 4 * (size_t)((long long)N * (t + 1) / nT);
                const float *sd = sdi4.data(), *vv = v4.data();
                float *zz = z4.data();
                size_t j = j0;
                for (; j + 7 < j1; j += 8)
                    _mm256_storeu_ps(zz + j, _mm256_mul_ps(_mm256_loadu_ps(sd + j), _mm256_loadu_ps(vv + j)));
                for (; j < j1; j++) zz[j] = sd[j] * vv[j];
            };
            run_p(prep_z);
            fine.apply_f32_q4_block(1, &zptr, &wptr, with_m);
            const float betaf = (float)beta;
            const __m256 vbf = _mm256_set1_ps(betaf);
            auto step_a = [&](int t) {
                const size_t j0 = 4 * (size_t)((long long)N * t / nT);
                const size_t j1 = 4 * (size_t)((long long)N * (t + 1) / nT);
                const float *sd = sdi4.data(), *vv = v4.data(), *vp = vp4.data();
                float *ww = w4.data();
                __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
                size_t j = j0;
                for (; j + 7 < j1; j += 8) {
                    __m256 wv = _mm256_mul_ps(_mm256_loadu_ps(sd + j), _mm256_loadu_ps(ww + j));
                    if (it > 0) {
#ifdef __FMA__
                        wv = _mm256_fnmadd_ps(vbf, _mm256_loadu_ps(vp + j), wv);
#else
                        wv = _mm256_sub_ps(wv, _mm256_mul_ps(vbf, _mm256_loadu_ps(vp + j)));
#endif
                    }
                    _mm256_storeu_ps(ww + j, wv);
                    const __m256 v0 = _mm256_loadu_ps(vv + j);
                    const __m256d wlo = _mm256_cvtps_pd(_mm256_castps256_ps128(wv));
                    const __m256d whi = _mm256_cvtps_pd(_mm256_extractf128_ps(wv, 1));
                    const __m256d vlo = _mm256_cvtps_pd(_mm256_castps256_ps128(v0));
                    const __m256d vhi = _mm256_cvtps_pd(_mm256_extractf128_ps(v0, 1));
#ifdef __FMA__
                    acc0 = _mm256_fmadd_pd(vlo, wlo, acc0);
                    acc1 = _mm256_fmadd_pd(vhi, whi, acc1);
#else
                    acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(vlo, wlo));
                    acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(vhi, whi));
#endif
                }
                double s = fs_hsum256_pd(_mm256_add_pd(acc0, acc1));
                for (; j < j1; j++) {
                    float wv = sd[j] * ww[j];
                    if (it > 0) wv -= betaf * vp[j];
                    ww[j] = wv;
                    s += (double)vv[j] * (double)wv;
                }
                tsum[(size_t)t] = s;
            };
            run_p(step_a);
            double alpha = 0.0;
            for (int t = 0; t < nT; t++) alpha += tsum[(size_t)t];
            T(it, it) = alpha;
            if (it + 1 < lz) {
                const float alphaf = (float)alpha;
                const __m256 vaf = _mm256_set1_ps(alphaf);
                auto step_b = [&](int t) {
                    const size_t j0 = 4 * (size_t)((long long)N * t / nT);
                    const size_t j1 = 4 * (size_t)((long long)N * (t + 1) / nT);
                    const float *vv = v4.data();
                    float *ww = w4.data();
                    __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
                    size_t j = j0;
                    for (; j + 7 < j1; j += 8) {
#ifdef __FMA__
                        const __m256 wv = _mm256_fnmadd_ps(vaf, _mm256_loadu_ps(vv + j), _mm256_loadu_ps(ww + j));
#else
                        const __m256 wv = _mm256_sub_ps(_mm256_loadu_ps(ww + j), _mm256_mul_ps(vaf, _mm256_loadu_ps(vv + j)));
#endif
                        _mm256_storeu_ps(ww + j, wv);
                        const __m256d wlo = _mm256_cvtps_pd(_mm256_castps256_ps128(wv));
                        const __m256d whi = _mm256_cvtps_pd(_mm256_extractf128_ps(wv, 1));
#ifdef __FMA__
                        acc0 = _mm256_fmadd_pd(wlo, wlo, acc0);
                        acc1 = _mm256_fmadd_pd(whi, whi, acc1);
#else
                        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(wlo, wlo));
                        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(whi, whi));
#endif
                    }
                    double s = fs_hsum256_pd(_mm256_add_pd(acc0, acc1));
                    for (; j < j1; j++) {
                        const float wv = ww[j] - alphaf * vv[j];
                        ww[j] = wv;
                        s += (double)wv * (double)wv;
                    }
                    tsum[(size_t)t] = s;
                };
                run_p(step_b);
                double b2 = 0.0;
                for (int t = 0; t < nT; t++) b2 += tsum[(size_t)t];
                beta = std::sqrt(b2);
                if (beta < 1e-12) break;
                T(it, it + 1) = T(it + 1, it) = beta;
                const float inv_b = (float)(1.0 / beta);
                const __m256 vib = _mm256_set1_ps(inv_b);
                auto next_v = [&](int t) {
                    const size_t j0 = 4 * (size_t)((long long)N * t / nT);
                    const size_t j1 = 4 * (size_t)((long long)N * (t + 1) / nT);
                    const float *ww = w4.data();
                    float *vv = v4.data(), *vp = vp4.data();
                    size_t j = j0;
                    for (; j + 7 < j1; j += 8) {
                        _mm256_storeu_ps(vp + j, _mm256_loadu_ps(vv + j));
                        _mm256_storeu_ps(vv + j, _mm256_mul_ps(_mm256_loadu_ps(ww + j), vib));
                    }
                    for (; j < j1; j++) { vp[j] = vv[j]; vv[j] = ww[j] * inv_b; }
                };
                run_p(next_v);
            }
        }
    } else
#endif
    {
        Eigen::VectorXd v(n), w(n), vp = Eigen::VectorXd::Zero(n);
        for (int i = 0; i < n; i++) {
            // deterministic pseudo-random
            const uint32_t h = (uint32_t)(i + 1) * 2654435761u;
            v(i) = fine.fixed_eff[i] ? 0.0 : ((double)(h & 0xFFFFu) / 32768.0 - 1.0);
        }
        const double vn = v.norm();
        if (vn > 0.0) v /= vn;
        double beta = 0.0;
        Eigen::VectorXd z(n);
        for (int it = 0; it < lz; it++) {
            for (int i = 0; i < n; i++) z(i) = std::sqrt(dinv[i]) * v(i);
            const double *pin[1] = {z.data()};
            double *pout[1] = {w.data()};
            fine.apply_shifted_f32_block(1, pin, pout);
            for (int i = 0; i < n; i++) w(i) *= std::sqrt(dinv[i]);
            if (it > 0) w.noalias() -= beta * vp;
            const double alpha = v.dot(w);
            T(it, it) = alpha;
            w.noalias() -= alpha * v;
            beta = w.norm();
            if (it + 1 < lz) {
                if (beta < 1e-12) break;
                T(it, it + 1) = T(it + 1, it) = beta;
                vp = v;
                v = w / beta;
            }
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(T);
    lmax = (es.info() == Eigen::Success) ? std::max(1.2, env_num("FS_MODAL_LMAX_SAFE", 1.08) * es.eigenvalues().maxCoeff()) : 2.5;
    if (prof && prof->on) std::fprintf(stderr, "  smoother: lmax %.4f after %d steps\n", lmax, lz);
}

template <typename Mat>
void ModalPrecond::smooth_x0_midside(Mat &X, int ncols_use, int steps) const
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (!fast_pmg || steps <= 0 || ncols_use <= 0) return;
    const int N = fine.Nq, BS32 = fine.bs_f32;
    const int *p1 = cm.co.c1.data(), *p2 = cm.co.c2.data();
    if (gs.ok) {
        for (int g = 0; 8 * g < ncols_use; g++) {
            double *x[8] = {};
            const int bs = std::min(8, ncols_use - 8 * g);
            for (int v = 0; v < bs; v++) x[v] = mat_col(X, 8 * g + v);
            float *z = lane_block(0);
            to_lanes(x, z);
            gs.settle(ln, z, p2);
            ln.team([&](int t) {
                for (int k = ln.nlo[(size_t)t]; k < ln.nlo[(size_t)t + 1]; k++) {
                    if (p2[k] < 0) continue;
                    for (int d = 0; d < 3; d++)
                        for (int v = 0; v < bs; v++) x[v][3 * (size_t)k + (size_t)d] = z[24 * (size_t)k + 8 * (size_t)d + (size_t)v];
                }
            });
        }
        return;
    }
    const float *di4 = dinv4.data();
    const double hi = lmax, lo = hi / 6.0;
    const double c = 0.5 * (hi - lo), d = 0.5 * (hi + lo);
    const bool spin = fsspin::threads() > 1 && N >= 2048;
    fine.need_f32();

    if ((int)p4_pool.size() < BS32) {
        p4_pool.resize((size_t)BS32);
        for (int b = 0; b < BS32; b++) p4_pool[(size_t)b].resize(4 * (size_t)N);
    }

    for (int c0 = 0; c0 < ncols_use; c0 += BS32) {
        const int bs = std::min(BS32, ncols_use - c0);
        float *us_w[ModalFineOp::MAX_BS_F32];
        const float *us[ModalFineOp::MAX_BS_F32];
        float *fs[ModalFineOp::MAX_BS_F32];
        float *ps[ModalFineOp::MAX_BS_F32];
        double *xs[ModalFineOp::MAX_BS_F32];
        for (int v = 0; v < bs; v++) {
            us_w[v] = fine.uf_pool[v].data();
            us[v] = us_w[v];
            fs[v] = fine.ff_pool[v].data();
            ps[v] = p4_pool[v].data();
            xs[v] = mat_col(X, c0 + v);
        }
        // Load X into u4 (FP32)
        auto load_u = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
            for (int v = 0; v < bs; v++) {
                const double *src = xs[v];
                float *u4 = us_w[v];
                for (std::ptrdiff_t k = a; k < b; k++) {
                    u4[4 * (size_t)k + 0] = (float)src[3 * (size_t)k + 0];
                    u4[4 * (size_t)k + 1] = (float)src[3 * (size_t)k + 1];
                    u4[4 * (size_t)k + 2] = (float)src[3 * (size_t)k + 2];
                    u4[4 * (size_t)k + 3] = 0.0f;
                }
            }
        };
        if (spin) fsspin::prange(N, load_u); else load_u(0, N);
        for (int v = 0; v < bs; v++)
            for (int i : fine.fix_dofs) us_w[v][4 * (size_t)(i / 3) + (size_t)(i % 3)] = 0.0f;

        double al = 1.0 / d;
        for (int st = 0; st < steps; st++) {
            fine.apply_f32_q4_block(bs, us, fs, /*with_m=*/false);
            if (st == 0) {
                const float alf = (float)al;
                auto upd = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                    for (std::ptrdiff_t k = a; k < b; k++) {
                        if (p1[k] < 0 || p2[k] < 0) continue; // skip corners & rigid nodes
                        const size_t k4 = 4 * (size_t)k;
                        const float d0 = alf * di4[k4 + 0], d1 = alf * di4[k4 + 1], d2 = alf * di4[k4 + 2];
                        for (int v = 0; v < bs; v++) {
                            const float *f = fs[v] + k4;
                            float *u = us_w[v] + k4, *p = ps[v] + k4;
                            const float dp0 = -d0 * f[0], dp1 = -d1 * f[1], dp2 = -d2 * f[2];
                            p[0] = dp0; p[1] = dp1; p[2] = dp2;
                            u[0] += dp0; u[1] += dp1; u[2] += dp2;
                        }
                    }
                };
                if (spin) fsspin::prange(N, upd); else upd(0, N);
            } else {
                const double al_prev = al;
                al = (st == 1) ? (2.0 * d / (2.0 * d * d - c * c)) : (1.0 / (d - 0.25 * c * c * al_prev));
                const float alf = (float)al, bef = (float)(al * d - 1.0);
                auto upd = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                    for (std::ptrdiff_t k = a; k < b; k++) {
                        if (p1[k] < 0 || p2[k] < 0) continue;
                        const size_t k4 = 4 * (size_t)k;
                        const float d0 = alf * di4[k4 + 0], d1 = alf * di4[k4 + 1], d2 = alf * di4[k4 + 2];
                        for (int v = 0; v < bs; v++) {
                            const float *f = fs[v] + k4;
                            float *u = us_w[v] + k4, *p = ps[v] + k4;
                            const float dp0 = -d0 * f[0] + bef * p[0];
                            const float dp1 = -d1 * f[1] + bef * p[1];
                            const float dp2 = -d2 * f[2] + bef * p[2];
                            p[0] = dp0; p[1] = dp1; p[2] = dp2;
                            u[0] += dp0; u[1] += dp1; u[2] += dp2;
                        }
                    }
                };
                if (spin) fsspin::prange(N, upd); else upd(0, N);
            }
        }
        // Write ONLY updated mid-side nodes back to FP64 X (corners stay exact!)
        auto store_u = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
            for (std::ptrdiff_t k = a; k < b; k++) {
                if (p1[k] < 0 || p2[k] < 0) continue;
                const size_t k4 = 4 * (size_t)k, k3 = 3 * (size_t)k;
                for (int v = 0; v < bs; v++) {
                    const float *u = us_w[v] + k4;
                    double *dst = xs[v] + k3;
                    dst[0] = (double)u[0]; dst[1] = (double)u[1]; dst[2] = (double)u[2];
                }
            }
        };
        if (spin) fsspin::prange(N, store_u); else store_u(0, N);
    }
#else
    (void)X; (void)ncols_use; (void)steps;
#endif
}

void ModalPrecond::setup_eq_schur()
{
    exact_eq_schur = false;
    if (!eq.active) return;
    const int r = (int)eq.C.size();
    if (r == 0 || r > 16) return;
    Eigen::MatrixXd CT = Eigen::MatrixXd::Zero(fine.n, r);
    for (int i = 0; i < r; i++)
        for (const auto &t : eq.C[i]) CT(t.first, i) = t.second;
    apply_raw_block(CT, Zc_eq);
    Eigen::MatrixXd H(r, r);
    for (int i = 0; i < r; i++)
        for (int j = 0; j < r; j++) {
            double s = 0.0;
            for (const auto &t : eq.C[i]) s += t.second * Zc_eq(t.first, j);
            H(i, j) = s;
        }
    H = 0.5 * (H + H.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
    if (es.info() != Eigen::Success) return;
    const double emax = es.eigenvalues().maxCoeff();
    if (!(emax > 0.0)) return;
    Hc_inv = Eigen::MatrixXd::Zero(r, r);
    for (int i = 0; i < r; i++) {
        if (es.eigenvalues()(i) > 1e-12 * emax) {
            const auto v = es.eigenvectors().col(i);
            Hc_inv.noalias() += (1.0 / es.eigenvalues()(i)) * (v * v.transpose());
        }
    }
    exact_eq_schur = true;
}

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
template <bool FROM_RES, typename Mat>
void ModalPrecond::apply_fast_pmg_core(const NoDedT<Mat> *R_in, const NoDedT<Mat> *KX_in, const NoDedT<Mat> *MX_in,
                                       const int *act, const double *lam, int k, Mat &Z,
                                       std::vector<double> *out_nrm2) const
{
    const int n = fine.n, N = fine.Nq, nc_nodes = cm.co.mc.n_nodes, nc = cm.co.mc.nq();
    const int BS32 = fine.bs_f32;
    Z.resize(n, k);
    if (out_nrm2) out_nrm2->assign((size_t)k, 0.0);
    if (k == 0) return;

    const double hi = lmax, lo = hi / CHEB_RANGE;
    const double c = 0.5 * (hi - lo), d = 0.5 * (hi + lo);
    const double w1 = 1.0 / d;
    const bool spin = fsspin::threads() > 1 && N >= 2048;
    const bool spin_c = fsspin::threads() > 1 && nc_nodes >= 1024;
    const bool with_m = (fine.sigma > 0.0);
    const float *di4 = dinv4.data();
    const float w1f = (float)w1;
    static constexpr std::ptrdiff_t BLK_N = 512; // 512 nodes * 16B = 8KB -> di4 stays L1-hot across bs!

    if ((int)z4_pool.size() < k) {
        const int old = (int)z4_pool.size();
        z4_pool.resize((size_t)k);
        for (int i = old; i < k; i++) z4_pool[(size_t)i].resize(4 * (size_t)N);
    }
    if ((int)r4_pool.size() < k) {
        const int old = (int)r4_pool.size();
        r4_pool.resize((size_t)k);
        for (int i = old; i < k; i++) r4_pool[(size_t)i].resize(4 * (size_t)N);
    }
    if ((pre_deg >= 3 || post_deg >= 2) && (int)p4_pool.size() < BS32) {
        const int old = (int)p4_pool.size();
        p4_pool.resize((size_t)BS32);
        for (int b = old; b < BS32; b++) p4_pool[(size_t)b].resize(4 * (size_t)N);
    }
    Rc_ws.resize(nc, k);

    const int *rp = cm.co.rptr.data(), *rc = cm.co.rcol.data();
    const double *rw = cm.co.rw.data();
    const char *fc = cm.fixed_c.data();
    const char *fcn = linked ? none_c.data() : fc; // of a node of the coarse mesh
    const char *fx = fine.fixed_eff.data();
    if (linked) node_ws.resize(3 * nc_nodes, BS32);

    fine.need_f32();
    // One Chebyshev step after the first: p = alf D^-1 (r - f) + bef p, z += p
    auto cheb_step = [&](int bs, float *const *zs, float *const *ps, const float *const *r4s, float *const *fs, float alf, float bef) {
        const __m256 valf = _mm256_set1_ps(alf), vbef = _mm256_set1_ps(bef);
        auto upd = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
            for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                const size_t j0 = 4 * (size_t)i0, j1 = 4 * (size_t)std::min(b, i0 + BLK_N);
                for (int v = 0; v < bs; v++) {
                    const float *r = r4s[v], *f = fs[v];
                    float *z = zs[v], *p = ps[v];
                    size_t j = j0;
                    for (; j + 7 < j1; j += 8) {
                        const __m256 di = _mm256_mul_ps(valf, _mm256_loadu_ps(di4 + j));
                        const __m256 rf = _mm256_sub_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(f + j));
                        const __m256 pv = _mm256_mul_ps(vbef, _mm256_loadu_ps(p + j));
#ifdef __FMA__
                        const __m256 pn = _mm256_fmadd_ps(di, rf, pv);
#else
                        const __m256 pn = _mm256_add_ps(_mm256_mul_ps(di, rf), pv);
#endif
                        _mm256_storeu_ps(p + j, pn);
                        _mm256_storeu_ps(z + j, _mm256_add_ps(_mm256_loadu_ps(z + j), pn));
                    }
                    for (; j < j1; j++) {
                        const float pn = alf * di4[j] * (r[j] - f[j]) + bef * p[j];
                        p[j] = pn;
                        z[j] += pn;
                    }
                }
            }
        };
        if (spin) fsspin::prange(N, upd); else upd(0, N);
    };

    // Steps 1 + 2 + 3a: Pack/compute FP32 r4 -> Pre-smooth -> fine residual -> restrict into Rc_ws
    for (int c0 = 0; c0 < k; c0 += BS32) {
        const int bs = std::min(BS32, k - c0);
        float *zs[ModalFineOp::MAX_BS_F32];
        const float *zs_c[ModalFineOp::MAX_BS_F32];
        float *r4s[ModalFineOp::MAX_BS_F32];
        float *fs[ModalFineOp::MAX_BS_F32];
        double *rcs[ModalFineOp::MAX_BS_F32];
        const double *rs[ModalFineOp::MAX_BS_F32] = {nullptr};
        const double *kxs[ModalFineOp::MAX_BS_F32] = {nullptr}, *mxs[ModalFineOp::MAX_BS_F32] = {nullptr};
        double evs[ModalFineOp::MAX_BS_F32] = {0.0};
        for (int v = 0; v < bs; v++) {
            zs[v] = z4_pool[(size_t)(c0 + v)].data();
            zs_c[v] = zs[v];
            r4s[v] = r4_pool[(size_t)(c0 + v)].data();
            fs[v] = fine.ff_pool[v].data();
            rcs[v] = linked ? node_ws.col(v).data() : Rc_ws.col(c0 + v).data();
            if constexpr (FROM_RES) {
                const int col_idx = act[c0 + v];
                kxs[v] = mat_col(*KX_in, col_idx);
                mxs[v] = mat_col(*MX_in, col_idx);
                evs[v] = lam[col_idx];
            } else {
                rs[v] = mat_col(*R_in, c0 + v);
            }
        }

        // The residual of vector v: four nodes from entry j, or one entry
        auto load4 = [&](int v, size_t j, __m256 &r01, __m256 &r23) __attribute__((always_inline)) {
            if constexpr (FROM_RES) pack_4nodes_res_f64_to_f32(kxs[v] + j, mxs[v] + j, _mm256_set1_pd(evs[v]), r01, r23);
            else pack_4nodes_f64_to_f32(rs[v] + j, r01, r23);
        };
        auto load1 = [&](int v, size_t j) __attribute__((always_inline)) {
            if constexpr (FROM_RES) return (float)(kxs[v][j] - evs[v] * mxs[v][j]);
            else return (float)rs[v][j];
        };

        double tp = prof && prof->on ? now_s() : 0.0;
        // Pre-smooth from Z = 0, fused with vectorized 4-node packing of FP32 r4!
        // For pre_deg <= 2, p_0 == z_0 so p4_pool is completely eliminated (z_1 = (al*d)*z_0 + al*D^-1*(r - f))!
        if (pre_deg <= 2) {
            const __m256 vw1 = _mm256_set1_ps(w1f);
            auto init_rz2 = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                    const std::ptrdiff_t i1 = std::min(b, i0 + BLK_N);
                    for (int v = 0; v < bs; v++) {
                        float *z = zs[v], *r4 = r4s[v];
                        std::ptrdiff_t i = i0;
                        for (; i + 3 < i1; i += 4) {
                            const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                            __m256 r01, r23;
                            load4(v, i3, r01, r23);
                            _mm256_storeu_ps(r4 + i4 + 0, r01);
                            _mm256_storeu_ps(r4 + i4 + 8, r23);
                            _mm256_storeu_ps(z + i4 + 0, _mm256_mul_ps(_mm256_mul_ps(vw1, _mm256_loadu_ps(di4 + i4 + 0)), r01));
                            _mm256_storeu_ps(z + i4 + 8, _mm256_mul_ps(_mm256_mul_ps(vw1, _mm256_loadu_ps(di4 + i4 + 8)), r23));
                        }
                        for (; i < i1; i++) {
                            const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                            const float r0 = load1(v, i3 + 0), r1 = load1(v, i3 + 1), r2 = load1(v, i3 + 2);
                            r4[i4 + 0] = r0; r4[i4 + 1] = r1; r4[i4 + 2] = r2; r4[i4 + 3] = 0.0f;
                            z[i4 + 0] = w1f * di4[i4 + 0] * r0;
                            z[i4 + 1] = w1f * di4[i4 + 1] * r1;
                            z[i4 + 2] = w1f * di4[i4 + 2] * r2;
                            z[i4 + 3] = 0.0f;
                        }
                    }
                }
            };
            if (spin) fsspin::prange(N, init_rz2); else init_rz2(0, N);
            if (pre_deg == 2) {
                const double al1 = 2.0 * d / (2.0 * d * d - c * c);
                const float alf = (float)al1, gamf = (float)(al1 * d);
                fine.apply_f32_q4_block(bs, zs_c, fs, with_m);
                const __m256 valf = _mm256_set1_ps(alf), vgam = _mm256_set1_ps(gamf);
                auto upd2 = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                    for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                        const size_t j0 = 4 * (size_t)i0, j1 = 4 * (size_t)std::min(b, i0 + BLK_N);
                        for (int v = 0; v < bs; v++) {
                            const float *r = r4s[v], *f = fs[v];
                            float *z = zs[v];
                            size_t j = j0;
                            for (; j + 7 < j1; j += 8) {
                                const __m256 di = _mm256_mul_ps(valf, _mm256_loadu_ps(di4 + j));
                                const __m256 rf = _mm256_sub_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(f + j));
                                const __m256 zv = _mm256_mul_ps(vgam, _mm256_loadu_ps(z + j));
#ifdef __FMA__
                                _mm256_storeu_ps(z + j, _mm256_fmadd_ps(di, rf, zv));
#else
                                _mm256_storeu_ps(z + j, _mm256_add_ps(_mm256_mul_ps(di, rf), zv));
#endif
                            }
                            for (; j < j1; j++) z[j] = gamf * z[j] + alf * di4[j] * (r[j] - f[j]);
                        }
                    }
                };
                if (spin) fsspin::prange(N, upd2); else upd2(0, N);
            }
        } else {
            float *ps[ModalFineOp::MAX_BS_F32];
            for (int v = 0; v < bs; v++) ps[v] = p4_pool[v].data();
            double al = 1.0 / d;
            const float al0 = (float)al;
            const __m256 val0 = _mm256_set1_ps(al0);
            auto init_rzp = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                    const std::ptrdiff_t i1 = std::min(b, i0 + BLK_N);
                    for (int v = 0; v < bs; v++) {
                        float *z = zs[v], *p = ps[v], *r4 = r4s[v];
                        std::ptrdiff_t i = i0;
                        for (; i + 3 < i1; i += 4) {
                            const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                            __m256 r01, r23;
                            load4(v, i3, r01, r23);
                            const __m256 z01 = _mm256_mul_ps(_mm256_mul_ps(val0, _mm256_loadu_ps(di4 + i4 + 0)), r01);
                            const __m256 z23 = _mm256_mul_ps(_mm256_mul_ps(val0, _mm256_loadu_ps(di4 + i4 + 8)), r23);
                            _mm256_storeu_ps(r4 + i4 + 0, r01); _mm256_storeu_ps(r4 + i4 + 8, r23);
                            _mm256_storeu_ps(p + i4 + 0, z01);  _mm256_storeu_ps(p + i4 + 8, z23);
                            _mm256_storeu_ps(z + i4 + 0, z01);  _mm256_storeu_ps(z + i4 + 8, z23);
                        }
                        for (; i < i1; i++) {
                            const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                            const float r0 = load1(v, i3 + 0), r1 = load1(v, i3 + 1), r2 = load1(v, i3 + 2);
                            r4[i4 + 0] = r0; r4[i4 + 1] = r1; r4[i4 + 2] = r2; r4[i4 + 3] = 0.0f;
                            const float v0 = al0 * di4[i4 + 0] * r0;
                            const float v1 = al0 * di4[i4 + 1] * r1;
                            const float v2 = al0 * di4[i4 + 2] * r2;
                            p[i4 + 0] = v0; p[i4 + 1] = v1; p[i4 + 2] = v2; p[i4 + 3] = 0.0f;
                            z[i4 + 0] = v0; z[i4 + 1] = v1; z[i4 + 2] = v2; z[i4 + 3] = 0.0f;
                        }
                    }
                }
            };
            if (spin) fsspin::prange(N, init_rzp); else init_rzp(0, N);
            for (int step = 1; step < pre_deg; step++) {
                const double al_prev = al;
                al = (step == 1) ? (2.0 * d / (2.0 * d * d - c * c)) : (1.0 / (d - 0.25 * c * c * al_prev));
                const float alf = (float)al, bef = (float)(al * d - 1.0);
                fine.apply_f32_q4_block(bs, zs_c, fs, with_m);
                cheb_step(bs, zs, ps, r4s, fs, alf, bef);
            }
        }
        if (prof && prof->on) { prof->pre_smooth += now_s() - tp; tp = now_s(); }

        // Fine residual f4 = r4 - (K + sigma*M) * z4 (zero on fix_dofs, L1-blocked di4)
        fine.apply_f32_q4_block(bs, zs_c, fs, with_m);
        if (dinv4_exact_mask) {
            const __m256 vzero = _mm256_setzero_ps();
            auto mk_res = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                    const size_t j0 = 4 * (size_t)i0, j1 = 4 * (size_t)std::min(b, i0 + BLK_N);
                    for (int v = 0; v < bs; v++) {
                        const float *r = r4s[v];
                        float *f = fs[v];
                        size_t j = j0;
                        for (; j + 7 < j1; j += 8) {
                            const __m256 msk = _mm256_cmp_ps(_mm256_loadu_ps(di4 + j), vzero, _CMP_GT_OQ);
                            const __m256 df = _mm256_sub_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(f + j));
                            _mm256_storeu_ps(f + j, _mm256_and_ps(msk, df));
                        }
                        for (; j < j1; j++) f[j] = (di4[j] > 0.0f) ? (r[j] - f[j]) : 0.0f;
                    }
                }
            };
            if (spin) fsspin::prange(N, mk_res); else mk_res(0, N);
        } else {
            auto mk_res = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                for (int v = 0; v < bs; v++) {
                    const float *r = r4s[v];
                    float *f = fs[v];
                    for (std::ptrdiff_t i = a; i < b; i++) {
                        const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                        f[i4 + 0] = fx[i3 + 0] ? 0.0f : (r[i4 + 0] - f[i4 + 0]);
                        f[i4 + 1] = fx[i3 + 1] ? 0.0f : (r[i4 + 1] - f[i4 + 1]);
                        f[i4 + 2] = fx[i3 + 2] ? 0.0f : (r[i4 + 2] - f[i4 + 2]);
                    }
                }
            };
            if (spin) fsspin::prange(N, mk_res); else mk_res(0, N);
        }
        if (prof && prof->on) { prof->pre_res += now_s() - tp; tp = now_s(); }

        // Direct FP32 -> coarse Rc_ws restrict
        auto do_rest = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
            for (std::ptrdiff_t cn = a; cn < b; cn++) {
                double s0[ModalFineOp::MAX_BS_F32] = {0}, s1[ModalFineOp::MAX_BS_F32] = {0}, s2[ModalFineOp::MAX_BS_F32] = {0};
                for (int z = rp[cn]; z < rp[cn + 1]; z++) {
                    const size_t fp4 = 4 * (size_t)rc[z];
                    const double wz = rw[z];
                    for (int v = 0; v < bs; v++) {
                        const float *rf = fs[v] + fp4;
                        s0[v] += wz * (double)rf[0];
                        s1[v] += wz * (double)rf[1];
                        s2[v] += wz * (double)rf[2];
                    }
                }
                const size_t c3 = 3 * (size_t)cn;
                const bool f0 = fcn[c3 + 0] != 0, f1 = fcn[c3 + 1] != 0, f2 = fcn[c3 + 2] != 0;
                for (int v = 0; v < bs; v++) {
                    double *o = rcs[v] + c3;
                    o[0] = f0 ? 0.0 : s0[v];
                    o[1] = f1 ? 0.0 : s1[v];
                    o[2] = f2 ? 0.0 : s2[v];
                }
            }
        };
        if (spin_c) fsspin::prange(nc_nodes, do_rest); else do_rest(0, nc_nodes);
        if (linked)
            for (int v = 0; v < bs; v++) coarse_down(rcs[v], Rc_ws.col(c0 + v).data());
        if (prof && prof->on) { prof->pre_restrict += now_s() - tp; }
    }

    // Step 3b: Coarse solve Ac * Ec = Rc
    double tp = prof && prof->on ? now_s() : 0.0;
    coarse_solve(Rc_ws, Ec_ws);
    for (int col = 0; col < k; col++) {
        double *ec = Ec_ws.col(col).data();
        for (int i = 0; i < nc; i++) if (fc[i]) ec[i] = 0.0;
    }
    if (prof && prof->on) { prof->pre_coarse += now_s() - tp; }

    // Steps 3c + 4: Prolong_add Ec -> z4 + Post-smooth (reading FP32 r4!) -> FP64 Z
    const int *p1 = cm.co.c1.data(), *p2 = cm.co.c2.data();
    for (int c0 = 0; c0 < k; c0 += BS32) {
        const int bs = std::min(BS32, k - c0);
        float *zs[ModalFineOp::MAX_BS_F32];
        const float *zs_c[ModalFineOp::MAX_BS_F32];
        const float *r4s[ModalFineOp::MAX_BS_F32];
        float *fs[ModalFineOp::MAX_BS_F32];
        const double *ecs[ModalFineOp::MAX_BS_F32];
        double *zos[ModalFineOp::MAX_BS_F32];
        for (int v = 0; v < bs; v++) {
            zs[v] = z4_pool[(size_t)(c0 + v)].data();
            zs_c[v] = zs[v];
            r4s[v] = r4_pool[(size_t)(c0 + v)].data();
            fs[v] = fine.ff_pool[v].data();
            ecs[v] = Ec_ws.col(c0 + v).data();
            if (linked) { // from the unknowns to the nodes of the coarse mesh
                coarse_up(Ec_ws.col(c0 + v).data(), node_ws.col(v).data());
                ecs[v] = node_ws.col(v).data();
            }
            zos[v] = mat_col(Z, c0 + v);
        }

        tp = prof && prof->on ? now_s() : 0.0;
        auto do_prol = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
            for (std::ptrdiff_t p = a; p < b; p++) {
                const int i1 = p1[p], i2 = p2[p];
                if (i1 < 0) continue;
                const size_t p4 = 4 * (size_t)p, p3 = 3 * (size_t)p;
                const bool f0 = fx[p3 + 0] != 0, f1 = fx[p3 + 1] != 0, f2 = fx[p3 + 2] != 0;
                if (i2 < 0) {
                    const size_t q1 = 3 * (size_t)i1;
                    for (int v = 0; v < bs; v++) {
                        const double *ea = ecs[v] + q1;
                        float *z = zs[v] + p4;
                        z[0] = f0 ? 0.0f : (z[0] + (float)ea[0]);
                        z[1] = f1 ? 0.0f : (z[1] + (float)ea[1]);
                        z[2] = f2 ? 0.0f : (z[2] + (float)ea[2]);
                    }
                } else {
                    const size_t q1 = 3 * (size_t)i1, q2 = 3 * (size_t)i2;
                    for (int v = 0; v < bs; v++) {
                        const double *ea = ecs[v] + q1, *eb = ecs[v] + q2;
                        float *z = zs[v] + p4;
                        z[0] = f0 ? 0.0f : (z[0] + (float)(0.5 * (ea[0] + eb[0])));
                        z[1] = f1 ? 0.0f : (z[1] + (float)(0.5 * (ea[1] + eb[1])));
                        z[2] = f2 ? 0.0f : (z[2] + (float)(0.5 * (ea[2] + eb[2])));
                    }
                }
            }
        };
        if (spin) fsspin::prange(N, do_prol); else do_prol(0, N);
        if (prof && prof->on) { prof->pre_prolong += now_s() - tp; tp = now_s(); }

        auto with_norms = [&](const auto &f) { // f(a, b, sums) over all nodes; sums, the ||Z||^2 of its nodes, only when asked for
            if (spin && out_nrm2) {
                const int T = fsspin::threads();
                const int stride = ((bs + 7) & ~7);
                std::vector<double> tbuf((size_t)T * (size_t)stride, 0.0);
                auto fn = [&](int t) {
                    const std::ptrdiff_t a = (std::ptrdiff_t)N * t / T;
                    const std::ptrdiff_t b = (std::ptrdiff_t)N * (t + 1) / T;
                    if (b > a) f(a, b, &tbuf[(size_t)t * (size_t)stride]);
                };
                fsspin::pfor(T, fn);
                for (int t = 0; t < T; t++)
                    for (int v = 0; v < bs; v++) (*out_nrm2)[(size_t)(c0 + v)] += tbuf[(size_t)t * (size_t)stride + (size_t)v];
            } else if (spin) {
                auto fn = [&](std::ptrdiff_t a, std::ptrdiff_t b) { f(a, b, nullptr); };
                fsspin::prange(N, fn);
            } else {
                f(0, N, out_nrm2 ? (out_nrm2->data() + c0) : nullptr);
            }
        };
        // Post-smooth & vectorized 4-node store to FP64 Z (L1-blocked di4, optional in-register ||Z||^2)
        if (post_deg == 1) {
            fine.apply_f32_q4_block(bs, zs_c, fs, with_m);
            const __m256 vw1 = _mm256_set1_ps(w1f);
            auto post1 = [&](std::ptrdiff_t a, std::ptrdiff_t b, double *nrm_out) {
                double loc_sum[ModalFineOp::MAX_BS_F32] = {0.0};
                for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                    const std::ptrdiff_t i1 = std::min(b, i0 + BLK_N);
                    for (int v = 0; v < bs; v++) {
                        const float *r = r4s[v], *z = zs[v], *f = fs[v];
                        double *zo = zos[v];
                        __m256d acc = _mm256_setzero_pd();
                        double tail_s = 0.0;
                        std::ptrdiff_t i = i0;
                        for (; i + 3 < i1; i += 4) {
                            const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                            const __m256 di0 = _mm256_mul_ps(vw1, _mm256_loadu_ps(di4 + i4 + 0));
                            const __m256 rf0 = _mm256_sub_ps(_mm256_loadu_ps(r + i4 + 0), _mm256_loadu_ps(f + i4 + 0));
                            const __m256 di1 = _mm256_mul_ps(vw1, _mm256_loadu_ps(di4 + i4 + 8));
                            const __m256 rf1 = _mm256_sub_ps(_mm256_loadu_ps(r + i4 + 8), _mm256_loadu_ps(f + i4 + 8));
#ifdef __FMA__
                            const __m256 v01 = _mm256_fmadd_ps(di0, rf0, _mm256_loadu_ps(z + i4 + 0));
                            const __m256 v23 = _mm256_fmadd_ps(di1, rf1, _mm256_loadu_ps(z + i4 + 8));
#else
                            const __m256 v01 = _mm256_add_ps(_mm256_loadu_ps(z + i4 + 0), _mm256_mul_ps(di0, rf0));
                            const __m256 v23 = _mm256_add_ps(_mm256_loadu_ps(z + i4 + 8), _mm256_mul_ps(di1, rf1));
#endif
                            if (nrm_out) unpack_4nodes_f32_to_f64_nrm(v01, v23, zo + i3, acc);
                            else         unpack_4nodes_f32_to_f64(v01, v23, zo + i3);
                        }
                        for (; i < i1; i++) {
                            const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                            const double z0 = (double)(z[i4 + 0] + w1f * di4[i4 + 0] * (r[i4 + 0] - f[i4 + 0]));
                            const double z1 = (double)(z[i4 + 1] + w1f * di4[i4 + 1] * (r[i4 + 1] - f[i4 + 1]));
                            const double z2 = (double)(z[i4 + 2] + w1f * di4[i4 + 2] * (r[i4 + 2] - f[i4 + 2]));
                            zo[i3 + 0] = z0; zo[i3 + 1] = z1; zo[i3 + 2] = z2;
                            if (nrm_out) tail_s += z0 * z0 + z1 * z1 + z2 * z2;
                        }
                        if (nrm_out) loc_sum[v] += fs_hsum256_pd(acc) + tail_s;
                    }
                }
                if (nrm_out) { for (int v = 0; v < bs; v++) nrm_out[v] = loc_sum[v]; }
            };
            with_norms(post1);
        } else {
            float *ps[ModalFineOp::MAX_BS_F32];
            for (int v = 0; v < bs; v++) ps[v] = p4_pool[v].data();
            double al = 1.0 / d;
            for (int step = 0; step < post_deg; step++) {
                fine.apply_f32_q4_block(bs, zs_c, fs, with_m);
                if (step == 0) {
                    const float al0 = (float)al;
                    const __m256 val0 = _mm256_set1_ps(al0);
                    auto upd0 = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                        for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                            const size_t j0 = 4 * (size_t)i0, j1 = 4 * (size_t)std::min(b, i0 + BLK_N);
                            for (int v = 0; v < bs; v++) {
                                const float *r = r4s[v], *f = fs[v];
                                float *z = zs[v], *p = ps[v];
                                size_t j = j0;
                                for (; j + 7 < j1; j += 8) {
                                    const __m256 di = _mm256_mul_ps(val0, _mm256_loadu_ps(di4 + j));
                                    const __m256 rf = _mm256_sub_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(f + j));
                                    const __m256 pn = _mm256_mul_ps(di, rf);
                                    _mm256_storeu_ps(p + j, pn);
                                    _mm256_storeu_ps(z + j, _mm256_add_ps(_mm256_loadu_ps(z + j), pn));
                                }
                                for (; j < j1; j++) {
                                    const float pn = al0 * di4[j] * (r[j] - f[j]);
                                    p[j] = pn;
                                    z[j] += pn;
                                }
                            }
                        }
                    };
                    if (spin) fsspin::prange(N, upd0); else upd0(0, N);
                } else {
                    const double al_prev = al;
                    al = (step == 1) ? (2.0 * d / (2.0 * d * d - c * c)) : (1.0 / (d - 0.25 * c * c * al_prev));
                    const float alf = (float)al, bef = (float)(al * d - 1.0);
                    const bool last = (step + 1 == post_deg);
                    const __m256 valf = _mm256_set1_ps(alf), vbef = _mm256_set1_ps(bef);
                    if (!last) {
                        cheb_step(bs, zs, ps, r4s, fs, alf, bef);
                    } else {
                        auto upd_last = [&](std::ptrdiff_t a, std::ptrdiff_t b, double *nrm_out) {
                            double loc_sum[ModalFineOp::MAX_BS_F32] = {0.0};
                            for (std::ptrdiff_t i0 = a; i0 < b; i0 += BLK_N) {
                                const std::ptrdiff_t i1 = std::min(b, i0 + BLK_N);
                                for (int v = 0; v < bs; v++) {
                                    const float *r = r4s[v], *f = fs[v], *z = zs[v], *p = ps[v];
                                    double *zo = zos[v];
                                    __m256d acc = _mm256_setzero_pd();
                                    double tail_s = 0.0;
                                    std::ptrdiff_t i = i0;
                                    for (; i + 3 < i1; i += 4) {
                                        const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                                        const __m256 di0 = _mm256_mul_ps(valf, _mm256_loadu_ps(di4 + i4 + 0));
                                        const __m256 rf0 = _mm256_sub_ps(_mm256_loadu_ps(r + i4 + 0), _mm256_loadu_ps(f + i4 + 0));
                                        const __m256 di1 = _mm256_mul_ps(valf, _mm256_loadu_ps(di4 + i4 + 8));
                                        const __m256 rf1 = _mm256_sub_ps(_mm256_loadu_ps(r + i4 + 8), _mm256_loadu_ps(f + i4 + 8));
#ifdef __FMA__
                                        const __m256 zp0 = _mm256_fmadd_ps(vbef, _mm256_loadu_ps(p + i4 + 0), _mm256_loadu_ps(z + i4 + 0));
                                        const __m256 zp1 = _mm256_fmadd_ps(vbef, _mm256_loadu_ps(p + i4 + 8), _mm256_loadu_ps(z + i4 + 8));
                                        const __m256 v01 = _mm256_fmadd_ps(di0, rf0, zp0);
                                        const __m256 v23 = _mm256_fmadd_ps(di1, rf1, zp1);
#else
                                        const __m256 p0 = _mm256_add_ps(_mm256_mul_ps(di0, rf0), _mm256_mul_ps(vbef, _mm256_loadu_ps(p + i4 + 0)));
                                        const __m256 p1 = _mm256_add_ps(_mm256_mul_ps(di1, rf1), _mm256_mul_ps(vbef, _mm256_loadu_ps(p + i4 + 8)));
                                        const __m256 v01 = _mm256_add_ps(_mm256_loadu_ps(z + i4 + 0), p0);
                                        const __m256 v23 = _mm256_add_ps(_mm256_loadu_ps(z + i4 + 8), p1);
#endif
                                        if (nrm_out) unpack_4nodes_f32_to_f64_nrm(v01, v23, zo + i3, acc);
                                        else         unpack_4nodes_f32_to_f64(v01, v23, zo + i3);
                                    }
                                    for (; i < i1; i++) {
                                        const size_t i4 = 4 * (size_t)i, i3 = 3 * (size_t)i;
                                        const float p0 = alf * di4[i4 + 0] * (r[i4 + 0] - f[i4 + 0]) + bef * p[i4 + 0];
                                        const float p1 = alf * di4[i4 + 1] * (r[i4 + 1] - f[i4 + 1]) + bef * p[i4 + 1];
                                        const float p2 = alf * di4[i4 + 2] * (r[i4 + 2] - f[i4 + 2]) + bef * p[i4 + 2];
                                        const double z0 = (double)(z[i4 + 0] + p0);
                                        const double z1 = (double)(z[i4 + 1] + p1);
                                        const double z2 = (double)(z[i4 + 2] + p2);
                                        zo[i3 + 0] = z0; zo[i3 + 1] = z1; zo[i3 + 2] = z2;
                                        if (nrm_out) tail_s += z0 * z0 + z1 * z1 + z2 * z2;
                                    }
                                    if (nrm_out) loc_sum[v] += fs_hsum256_pd(acc) + tail_s;
                                }
                            }
                            if (nrm_out) { for (int v = 0; v < bs; v++) nrm_out[v] = loc_sum[v]; }
                        };
                        with_norms(upd_last);
                    }
                }
            }
        }
        if (prof && prof->on) { prof->pre_smooth += now_s() - tp; }
    }
    if (prof && prof->on) prof->pre_cols += k;
}
#endif

template <typename Mat>
void ModalPrecond::apply_raw_block(const Mat &R, Mat &Z) const
{
    if (!face.on) { apply_vcycle(R, Z); return; }
    const int n = fine.n, k = (int)R.cols();
    Eigen::MatrixXd Y;
    face.solve(&R, (const Mat *)nullptr, k, Y);
    Mat Rest(n, k);
    for (int c = 0; c < k; c++) {
        double *r = mat_col(Rest, c);
        std::memcpy(r, mat_col(R, c), (size_t)n * sizeof(double));
        for (int i = 0; i < (int)face.dof.size(); i++) {
            const double y = Y(i, c);
            for (int q = face.ptr[(size_t)i]; q < face.ptr[(size_t)i + 1]; q++) r[face.col[(size_t)q]] -= face.val[(size_t)q] * y;
        }
    }
    apply_vcycle(Rest, Z);
    auto add = [&] { for (int c = 0; c < k; c++) { double *z = mat_col(Z, c); for (int i = 0; i < (int)face.dof.size(); i++) z[face.dof[(size_t)i]] += Y(i, c); } };
    add();
    face.solve(&R, &Z, k, Y);
    add();
}

template <typename Mat>
void ModalPrecond::apply_vcycle(const Mat &R, Mat &Z) const
{
    const int n = fine.n, k = (int)R.cols();
    Z.resize(n, k);
    if (k == 0) return;

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (fast_pmg) {
        apply_fast_pmg_core<false>(&R, nullptr, nullptr, nullptr, nullptr, k, Z);
        return;
    }
#endif

    // Chebyshev-Jacobi parameters on [lmin, lmax] where lmin = lmax / 16 (high-freq tet10 modes)
    const double hi = lmax, lo = hi / CHEB_RANGE;
    const double c = 0.5 * (hi - lo), d = 0.5 * (hi + lo);

    Eigen::MatrixXd Res(n, k), Tmp(n, k);
    const double *di = dinv.data();
    const bool spin = fsspin::threads() > 1 && n >= 4096;
    const int bs64 = fine.bs_f64;

    // Chebyshev of degree smooth_deg; degree 1 is damped Jacobi with the best weight 1/d
    auto smooth_block = [&](const Mat &B, Mat &X, bool zero_start) {
        Eigen::MatrixXd P(n, k);
        double al = 1.0 / d, be = 0.0;
        for (int step = 0; step < smooth_deg; step++) {
            if (step == 0) {
                if (zero_start) {
                    for (int col = 0; col < k; col++) {
                        const double *bp = mat_col(B, col);
                        double *xp = mat_col(X, col), *pp = P.col(col).data();
                        auto f = [=](std::ptrdiff_t a, std::ptrdiff_t b) {
                            for (std::ptrdiff_t i = a; i < b; i++) { const double v = al * di[i] * bp[i]; pp[i] = v; xp[i] = v; }
                        };
                        if (spin) fsspin::prange(n, f); else f(0, n);
                    }
                } else {
                    for (int c0 = 0; c0 < k; c0 += bs64) {
                        const int bs = std::min(bs64, k - c0);
                        const double *pin[ModalFineOp::MAX_BS_F64];
                        double *pout[ModalFineOp::MAX_BS_F64];
                        for (int v = 0; v < bs; v++) { pin[v] = mat_col(X, c0 + v); pout[v] = Tmp.col(c0 + v).data(); }
                        fine.apply_shifted_f32_block(bs, pin, pout);
                    }
                    for (int col = 0; col < k; col++) {
                        const double *bp = mat_col(B, col), *tp = Tmp.col(col).data();
                        double *xp = mat_col(X, col), *pp = P.col(col).data();
                        auto f = [=](std::ptrdiff_t a, std::ptrdiff_t b) {
                            for (std::ptrdiff_t i = a; i < b; i++) { const double v = al * di[i] * (bp[i] - tp[i]); pp[i] = v; xp[i] += v; }
                        };
                        if (spin) fsspin::prange(n, f); else f(0, n);
                    }
                }
            } else {
                const double al_prev = al;
                al = (step == 1) ? (2.0 * d / (2.0 * d * d - c * c)) : (1.0 / (d - 0.25 * c * c * al_prev));
                be = al * d - 1.0;
                for (int c0 = 0; c0 < k; c0 += bs64) {
                    const int bs = std::min(bs64, k - c0);
                    const double *pin[ModalFineOp::MAX_BS_F64];
                    double *pout[ModalFineOp::MAX_BS_F64];
                    for (int v = 0; v < bs; v++) { pin[v] = mat_col(X, c0 + v); pout[v] = Tmp.col(c0 + v).data(); }
                    fine.apply_shifted_f32_block(bs, pin, pout);
                }
                for (int col = 0; col < k; col++) {
                    const double *bp = mat_col(B, col), *tp = Tmp.col(col).data();
                    double *xp = mat_col(X, col), *pp = P.col(col).data();
                    auto f = [=](std::ptrdiff_t a, std::ptrdiff_t b) {
                        for (std::ptrdiff_t i = a; i < b; i++) {
                            const double pnew = al * di[i] * (bp[i] - tp[i]) + be * pp[i];
                            pp[i] = pnew;
                            xp[i] += pnew;
                        }
                    };
                    if (spin) fsspin::prange(n, f); else f(0, n);
                }
            }
        }
    };

    // 1. Pre-smooth from Z = 0
    double tp = prof && prof->on ? now_s() : 0.0;
    smooth_block(R, Z, true);
    if (prof && prof->on) { prof->pre_smooth += now_s() - tp; tp = now_s(); }

    // 2. Fine residual Res = R - (K + sigma*M) * Z
    for (int c0 = 0; c0 < k; c0 += bs64) {
        const int bs = std::min(bs64, k - c0);
        const double *pin[ModalFineOp::MAX_BS_F64];
        double *pout[ModalFineOp::MAX_BS_F64];
        for (int v = 0; v < bs; v++) { pin[v] = mat_col(Z, c0 + v); pout[v] = Tmp.col(c0 + v).data(); }
        fine.apply_shifted_f32_block(bs, pin, pout);
    }
    for (int col = 0; col < k; col++) {
        const double *rp = mat_col(R, col), *tp_c = Tmp.col(col).data();
        double *op = Res.col(col).data();
        for (int i = 0; i < n; i++) op[i] = rp[i] - tp_c[i];
    }
    if (prof && prof->on) { prof->pre_res += now_s() - tp; tp = now_s(); }

    // 3. Restrict to coarse tet4, solve Ac * Ec = Rc, prolong & add
    Eigen::MatrixXd Rc, Ec;
    cm.restrict_block(Res, Rc);
    if (prof && prof->on) { prof->pre_restrict += now_s() - tp; tp = now_s(); }
    coarse_solve(Rc, Ec);
    for (int col = 0; col < k; col++)
        for (int i = 0; i < Ec.rows(); i++) if (cm.fixed_c[i]) Ec(i, col) = 0.0;
    if (prof && prof->on) { prof->pre_coarse += now_s() - tp; tp = now_s(); }

    Eigen::MatrixXd Ef;
    cm.prolong_block(Ec, fine.fix_dofs, Ef);
    for (int col = 0; col < k; col++) {
        double *zp = mat_col(Z, col);
        const double *ep = Ef.col(col).data();
        for (int i = 0; i < n; i++) zp[i] += ep[i];
    }
    if (prof && prof->on) { prof->pre_prolong += now_s() - tp; tp = now_s(); }

    // 4. Post-smooth
    smooth_block(R, Z, false);
    for (int col = 0; col < k; col++) {
        double *zp = mat_col(Z, col);
        for (int i : fine.fix_dofs) zp[i] = 0.0;
    }
    if (prof && prof->on) { prof->pre_smooth += now_s() - tp; prof->pre_cols += k; }
}

template <typename Mat>
void ModalPrecond::apply_block(const Mat &R, Mat &Z) const
{
    if (!eq.active) {
        apply_raw_block(R, Z);
        return;
    }
    Mat Rp = R;
    eq.project_block(Rp);
    apply_raw_block(Rp, Z);
    if (exact_eq_schur) {
        // Exact constrained preconditioner: Z <- Z - Zc * Hc^-1 * (C * Z)
        const int r = (int)eq.C.size(), k = (int)Z.cols();
        Eigen::MatrixXd CZ(r, k);
        for (int c = 0; c < k; c++) {
            const double *zc = mat_col(Z, c);
            for (int i = 0; i < r; i++) {
                double s = 0.0;
                for (const auto &t : eq.C[i]) s += t.second * zc[t.first];
                CZ(i, c) = s;
            }
        }
        Eigen::MatrixXd Gc = Hc_inv * CZ;
        gemm_nn_raw(fine.n, k, r, -1.0, Zc_eq.data(), (int)Zc_eq.outerStride(),
                    Gc.data(), (int)Gc.outerStride(), 1.0, Z.data(), (int)Z.outerStride());
    } else {
        eq.project_block(Z);
    }
}

template <typename Mat>
bool ModalPrecond::apply_block_from_res(const Mat &KX, const Mat &MX, const int *act, const double *lam, int k, Mat &Z,
                                        std::vector<double> *out_nrm2) const
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (ln.ok) {
        if (out_nrm2) out_nrm2->assign((size_t)k, 0.0);
        if (k) apply_lanes(KX, MX, act, lam, k, Z, out_nrm2); else Z.resize(fine.n, 0);
        return true;
    }
    if (!eq.active && fast_pmg && !face.on) {
        apply_fast_pmg_core<true>((const Mat *)nullptr, &KX, &MX, act, lam, k, Z, out_nrm2);
        return true;
    }
#else
    (void)KX; (void)MX; (void)act; (void)lam; (void)k; (void)Z; (void)out_nrm2;
#endif
    return false;
}

template void ModalPrecond::smooth_x0_midside(AlignedMat &, int, int) const;
template void ModalPrecond::apply_block(const AlignedMat &, AlignedMat &) const;
template bool ModalPrecond::apply_block_from_res(const AlignedMat &, const AlignedMat &, const int *, const double *, int, AlignedMat &, std::vector<double> *) const;

} // namespace modal_parts
} // namespace fs
