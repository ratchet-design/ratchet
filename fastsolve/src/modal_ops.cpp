// The operators of the modal solver: ties, springs and equations, K and M of the fine mesh without a matrix, K and M of the coarse mesh.
#include "modal_parts.hpp"

namespace fs {
namespace modal_parts {

void TieElim::build(const Model &m, const std::vector<char> &step_fixed)
{
    const int N = m.n_nodes, nq = m.nq();
    node_entry.assign((size_t)N, -1);
    q_dof_elim.assign((size_t)nq, 0);
    if (m.ties.empty()) return;

    // Deduplicate by slave node and drop ties where slave is a rigid-body slave or fully fixed
    std::vector<int> raw_idx((size_t)N, -1);
    std::vector<Entry> raw;
    raw.reserve(m.ties.size());
    for (const auto &tp : m.ties) {
        if (tp.slave < 0 || tp.slave >= N) continue;
        if (raw_idx[tp.slave] >= 0) continue;
        const int qs = m.qn[tp.slave];
        if (qs < 0) continue; // rigid-body slave takes precedence
        Entry e;
        e.slave = tp.slave;
        const uint8_t dirs = tie_directions(m, tp, step_fixed);
        if (!dirs) continue;
        for (int d = 0; d < 3; d++) e.dof_on[d] = dirs >> d & 1;
        if (m.has_transform && dirs != 7) {
            const Eigen::Map<const Eigen::Matrix3d> Q(&m.node_Q[9 * (size_t)qs]);
            if (!Q.isIdentity(1e-14)) { // the held axes stay at 0, the tied directions follow the master
                Eigen::Matrix3d B, S = Eigen::Matrix3d::Zero();
                int r = 0;
                for (int d = 0; d < 3; d++) {
                    if (step_fixed[3 * (size_t)qs + (size_t)d]) B.row(r++) = Q.col(d).transpose();
                    else if (tp.eq >> d & 1) refuse("*EQUATION on a tied node cannot be used with *FREQUENCY: take the node out of the *TIE or out of the *EQUATION");
                }
                for (int d = 0; d < 3; d++) if (dirs >> d & 1) { B.row(r) = Eigen::RowVector3d::Unit(d); S(r++, d) = 1.0; }
                Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(e.A) = B.inverse() * S;
                e.turned = true;
                e.dof_on[0] = e.dof_on[1] = e.dof_on[2] = 1;
            }
        }
        int nm = 0;
        for (int a = 0; a < 6; a++) {
            if (tp.master[a] >= 0 && tp.master[a] != tp.slave && std::fabs(tp.w[a]) > 1e-15) {
                e.master[nm] = tp.master[a];
                e.w[nm] = tp.w[a];
                nm++;
            }
        }
        if (nm == 0) continue;
        e.n_master = nm;
        raw_idx[tp.slave] = (int)raw.size();
        raw.push_back(e);
    }
    if (raw.empty()) return;

    // Topological sort via DFS (master visited before slave; cycles broken by dropping back-edge slave)
    const int nr = (int)raw.size();
    std::vector<char> state((size_t)nr, 0); // 0 unvisited, 1 visiting, 2 done, 3 dropped
    std::vector<int> topo;
    topo.reserve((size_t)nr);
    auto dfs = [&](auto &&self, int idx) -> void {
        if (state[idx] >= 2) return;
        if (state[idx] == 1) { state[idx] = 3; return; } // cycle
        state[idx] = 1;
        const Entry &e = raw[idx];
        for (int a = 0; a < e.n_master; a++) {
            const int mi = raw_idx[e.master[a]];
            if (mi >= 0)
                self(self, mi); // a master dropped because of a cycle becomes independent
        }
        if (state[idx] == 1) {
            state[idx] = 2;
            topo.push_back(idx);
        }
    };
    for (int i = 0; i < nr; i++) if (state[i] == 0) dfs(dfs, i);

    order.reserve(topo.size());
    for (int idx : topo) {
        const Entry &e = raw[idx];
        node_entry[e.slave] = (int)order.size();
        const int qs = m.qn[e.slave];
        for (int d = 0; d < 3; d++) if (e.dof_on[d]) q_dof_elim[3 * (size_t)qs + (size_t)d] = 1;
        order.push_back(e);
    }
    active = !order.empty();
    for (const auto &row : m.C)
        for (const auto &t : row)
            if (q_dof_elim[(size_t)t.first]) refuse("*EQUATION on a tied node cannot be used with *FREQUENCY: take the node out of the *TIE or out of the *EQUATION");
}

void LinearSprings::build(const Model &m)
{
    if (m.springs.empty()) return;
    items.reserve(m.springs.size());
    for (const auto &sp : m.springs) {
        Item it;
        it.type = sp.type;
        it.n1 = sp.n1; it.n2 = sp.n2;
        it.d1 = sp.d1; it.d2 = sp.d2;
        it.k = sp.k;
        it.n0[0] = it.n0[1] = it.n0[2] = 0.0;
        if (sp.kept()) {
            std::copy(sp.along, sp.along + 3, it.n0);
        } else if (sp.type == Deck::SpringType::SpringA) {
            const double *x1 = &m.X[3 * (size_t)sp.n1], *x2 = &m.X[3 * (size_t)sp.n2];
            const double dx = x2[0] - x1[0], dy = x2[1] - x1[1], dz = x2[2] - x1[2];
            const double L = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(L > 1e-15)) fail("the two ends of a SPRINGA element are at the same point, so it has no direction: move them apart");
            it.n0[0] = dx / L; it.n0[1] = dy / L; it.n0[2] = dz / L;
        }
        items.push_back(it);
    }
    active = !items.empty();
}

void EqProj::build(const Model &m, const std::vector<char> &fixed_eff)
{
    C.clear();
    active = false;
    rank = 0;
    if (m.C.empty()) return;
    for (const auto &row : m.C) {
        std::vector<std::pair<int, double>> r;
        r.reserve(row.size());
        double n2 = 0.0;
        for (const auto &t : row) {
            if (!fixed_eff[t.first] && t.second != 0.0) {
                r.push_back(t);
                n2 += t.second * t.second;
            }
        }
        if (n2 > 0.0) {
            const double inv = 1.0 / std::sqrt(n2);
            for (auto &t : r) t.second *= inv;
            C.push_back(std::move(r));
        }
    }
    if (C.empty()) return;
    const int r = (int)C.size();
    const int n = m.nq();
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(r, r);
    Vec scratch((size_t)n, 0.0);
    for (int i = 0; i < r; i++) {
        for (const auto &t : C[i]) scratch[t.first] = t.second;
        for (int j = i; j < r; j++) {
            double s = 0.0;
            for (const auto &t : C[j]) s += t.second * scratch[t.first];
            G(i, j) = G(j, i) = s;
        }
        for (const auto &t : C[i]) scratch[t.first] = 0.0;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
    if (es.info() != Eigen::Success) fail("*EQUATION: the equations cannot be solved: check that every factor is a normal number");
    const auto &ev = es.eigenvalues();
    const double emax = ev.maxCoeff();
    if (!(emax > 0.0)) return;
    Ginv = Eigen::MatrixXd::Zero(r, r);
    for (int i = 0; i < r; i++) {
        if (ev(i) > 1e-12 * emax) {
            rank++;
            const auto v = es.eigenvectors().col(i);
            Ginv.noalias() += (1.0 / ev(i)) * (v * v.transpose());
        }
    }
    active = (rank > 0);
}

bool CoarseChol::factor(const Csr &A)
{
    n = A.n;
    ok = is_f32 = too_big = false;
    L32 = SpChol<float>();
    L64 = SpChol<double>();
    if (n <= 0) return false;
    if ((int)env_num("FS_MODAL_CHOL_F32", 1) != 0) {
        std::unique_ptr<CholHelp> help = helper ? helper() : nullptr;
        if (help) {
            L32.helper(help.get());
            try { ok = is_f32 = factor_typed(L32, A); }
            catch (const CholHelpError &e) { // the CPU alone, from the start
                if (env_num("FS_MODAL_PROF", 0.0) != 0.0) std::fprintf(stderr, "  modal: the coarse factor stays on the CPU: %s\n", e.what());
                help.reset();
                L32 = SpChol<float>();
            }
            L32.helper(nullptr);
        }
        if (!help) ok = is_f32 = factor_typed(L32, A);
        if (ok) return true;
        L32 = SpChol<float>();
        if (too_big) return false;
    }
    return ok = factor_typed(L64, A);
}

void CoarseChol::solve_block(const Eigen::MatrixXd &B, Eigen::MatrixXd &X) const
{
    X.resize(n, B.cols());
    solve_cols((int)B.cols(), B.data(), X.data());
}

void CoarseChol::solve_cols(int k, const double *B, double *X) const
{
    if (k == 0) return;
    const size_t lb = is_f32 ? L32.nnz() * sizeof(float) : L64.nnz() * sizeof(double);
    const int want = (int)env_num("FS_MODAL_CHOL_PAR", 0);
    if (want == 0 && lb > (8u << 20)) {
        if (is_f32) L32.solve(k, B, n, X, n, w32[0], team(), threads());
        else L64.solve(k, B, n, X, n, w64[0], team(), threads());
        return;
    }
    int nslots = k >= 2 && n >= 1024 ? (want > 0 ? want : (k + 3) / 4) : 1; // 4 columns share a pass over L
    nslots = std::min({nslots, MAX_SLOTS, k});
    auto work = [&](int s) {
        const int c0 = (k * s) / nslots, c1 = (k * (s + 1)) / nslots;
        const double *b = B + (size_t)c0 * (size_t)n;
        double *x = X + (size_t)c0 * (size_t)n;
        if (is_f32) L32.solve(c1 - c0, b, n, x, n, w32[s]);
        else L64.solve(c1 - c0, b, n, x, n, w64[s]);
    };
    if (nslots > 1 && nslots <= fsspin::threads()) fsspin::pfor(nslots, work);
    else for (int s = 0; s < nslots; s++) work(s);
}

ModalFineOp::ModalFineOp(const Model &m_, const std::vector<char> &sfix_, const TieElim &tie_,
                         const LinearSprings &spr_, const EqProj &eq_)
    : m(m_), step_fixed(sfix_), tie(tie_), spr(spr_), eq(eq_),
      n(m_.nq()), N(m_.n_nodes), E(m_.n_elems)
{
    fs_tet10_ref_grads4(dN4);
    fixed_eff = step_fixed;
    if (tie.active) {
        for (int i = 0; i < n; i++) if (tie.q_dof_elim[i]) fixed_eff[i] = 1;
    }

    // Partition nodes across threads (same SFC partition as MfOp)
    nt = std::max(1, fsspin::threads() ? fsspin::threads() : omp_get_max_threads());
    if (E < 256) nt = 1;
    split_elements(m.tets, 10, N, E, nt, nlo, el_in, el_bd);

    // Fast direct flag: q == u with identity mapping
    fast_direct = m.slaves.empty() && !m.has_transform && !tie.active && !spr.active && (m.nq() == 3 * N);
    if (fast_direct) {
        for (int k = 0; k < N && fast_direct; k++) fast_direct = (m.qn[k] == k);
    }
    Nq = m.nq_nodes;
    linked = (!m.slaves.empty() || tie.active || spr.active) && !m.has_transform && (int)m.keep.size() == Nq;
    if (linked)
        for (int k = 0; k < N; k++)
            if (m.qn[k] < 0) {
                const auto &s = m.slaves[(size_t)m.slave_of[k]];
                rigid.push_back({k, s.ref_q, s.rot_q, {s.r[0], s.r[1], s.r[2]}});
            }

    // Single-pass fine diagonals (K and M) + AVX2 batch packing
    double C60[60];
    fs_tet10_diag_cmat(dN4, C60);
    Vec diag_ku(3 * (size_t)N, 0.0), diag_mu(3 * (size_t)N, 0.0);
#ifdef FS_HAVE_BATCH4
    cat4.resize(4 * (size_t)nt);
#ifdef __AVX__
    cat8.resize(4 * (size_t)nt);
#endif
    const double aff_tol = env_num("FS_KERN_AFFINE_TOL", 1e-7);
#endif
#pragma omp parallel for schedule(static, 1)
    for (int r = 0; r < nt; r++) {
        const int lo = nlo[r], hi = nlo[r + 1];
        double de[30], dm10[10];
        for (int side = 0; side < 2; side++) {
            const bool check_bd = (side == 1);
            const auto &el = check_bd ? el_bd[r] : el_in[r];
#ifdef FS_HAVE_BATCH4
            std::vector<int> aff, gen;
            aff.reserve(el.size());
            gen.reserve(el.size() / 4 + 8);
#endif
            for (int e : el) {
                const int *c = &m.tets[10 * (size_t)e];
                const double *ji = &m.jinv[36 * (size_t)e], *wd = &m.wdet[4 * (size_t)e];
                double elam, emu;
                m.elem_lame(e, elam, emu);
                const double erho = m.elem_rho(e);
                const Tet10Spread spread(ji, wd);
                const bool is_aff = spread.straight(1e-6);
                if (is_aff) fs_tet10_diag_aff(C60, ji, wd[0], elam, emu, de);
                else fs_tet10_diag_t(dN4, ji, wd, elam, emu, de);
                fs_tet10_mass_diag10(wd, erho, dm10);
                for (int a = 0; a < 10; a++) {
                    const int nd = c[a];
                    if (check_bd && (nd < lo || nd >= hi)) continue;
                    const size_t p = 3 * (size_t)nd;
                    diag_ku[p] += de[3 * a]; diag_ku[p + 1] += de[3 * a + 1]; diag_ku[p + 2] += de[3 * a + 2];
                    diag_mu[p] += dm10[a];   diag_mu[p + 1] += dm10[a];       diag_mu[p + 2] += dm10[a];
                }
#ifdef FS_HAVE_BATCH4
                (spread.straight(aff_tol) ? aff : gen).push_back(e);
#endif
            }
#ifdef FS_HAVE_BATCH4
            pack_cat4(aff, true,  cat4[4 * (size_t)r + 2 * side]);
            pack_cat4(gen, false, cat4[4 * (size_t)r + 2 * side + 1]);
#ifdef __AVX__
            pack_cat8(aff, true,  cat8[4 * (size_t)r + 2 * side]);
            pack_cat8(gen, false, cat8[4 * (size_t)r + 2 * side + 1]);
#endif
#endif
        }
    }
    spr.add_diag_u(diag_ku.data());

    // Map nodal diagonal to q (including rigid body ref/rot, ties, and transforms)
    diag_k.assign((size_t)n, 0.0);
    diag_m.assign((size_t)n, 0.0);
    // For tied nodes, add slave diagonal weighted by w^2 to master nodes, then what two nodes of one element give together
    if (tie.active) {
        for (size_t i = tie.order.size(); i-- > 0;) {
            const auto &te = tie.order[i];
            for (int d = 0; d < 3; d++) {
                if (!te.dof_on[d]) continue;
                const double dk = diag_ku[3 * (size_t)te.slave + (size_t)d];
                const double dm = diag_mu[3 * (size_t)te.slave + (size_t)d];
                for (int a = 0; a < te.n_master; a++) {
                    const double w2 = te.w[a] * te.w[a];
                    diag_ku[3 * (size_t)te.master[a] + (size_t)d] += w2 * dk;
                    diag_mu[3 * (size_t)te.master[a] + (size_t)d] += w2 * dm;
                }
            }
        }
        if (env_num("FS_MODAL_TIE_DIAG", 1.0) != 0.0) add_tie_cross(diag_ku, diag_mu);
    }
    for (int k = 0; k < N; k++) {
        const int qk = m.qn[k];
        if (qk >= 0) {
            if (m.has_transform) {
                const double *Q = &m.node_Q[9 * (size_t)qk];
                // diag(Q^T diag(d) Q)_j = sum_i Q(i,j)^2 * d_i
                for (int j = 0; j < 3; j++) {
                    double sk = 0.0, sm = 0.0;
                    for (int i = 0; i < 3; i++) {
                        const double q2 = Q[3 * j + i] * Q[3 * j + i];
                        sk += q2 * diag_ku[3 * (size_t)k + (size_t)i];
                        sm += q2 * diag_mu[3 * (size_t)k + (size_t)i];
                    }
                    diag_k[3 * (size_t)qk + (size_t)j] += sk;
                    diag_m[3 * (size_t)qk + (size_t)j] += sm;
                }
            } else {
                for (int i = 0; i < 3; i++) {
                    diag_k[3 * (size_t)qk + (size_t)i] += diag_ku[3 * (size_t)k + (size_t)i];
                    diag_m[3 * (size_t)qk + (size_t)i] += diag_mu[3 * (size_t)k + (size_t)i];
                }
            }
        } else {
            const auto &sl = m.slaves[m.slave_of[k]];
            const double *dk = &diag_ku[3 * (size_t)k], *dm = &diag_mu[3 * (size_t)k];
            const double rx = sl.r[0], ry = sl.r[1], rz = sl.r[2];
            // Approximate diagonal for rigid body ref/rot (over-estimate ensures stable damped Jacobi)
            for (int i = 0; i < 3; i++) {
                diag_k[3 * (size_t)sl.ref_q + (size_t)i] += dk[i];
                diag_m[3 * (size_t)sl.ref_q + (size_t)i] += dm[i];
            }
            diag_k[3 * (size_t)sl.rot_q + 0] += rz * rz * dk[1] + ry * ry * dk[2];
            diag_k[3 * (size_t)sl.rot_q + 1] += rz * rz * dk[0] + rx * rx * dk[2];
            diag_k[3 * (size_t)sl.rot_q + 2] += ry * ry * dk[0] + rx * rx * dk[1];
            diag_m[3 * (size_t)sl.rot_q + 0] += rz * rz * dm[1] + ry * ry * dm[2];
            diag_m[3 * (size_t)sl.rot_q + 1] += rz * rz * dm[0] + rx * rx * dm[2];
            diag_m[3 * (size_t)sl.rot_q + 2] += ry * ry * dm[0] + rx * rx * dm[1];
        }
    }
    // Exact rigid-body diagonal correction for K & M when slaves exist
    if (!m.slaves.empty()) {
        compute_rb_exact_diag();
    }

    double sk = 0.0, sm = 0.0;
    int nfree = 0;
    for (int i = 0; i < n; i++) {
        if (!fixed_eff[i] && (diag_k[i] > 0.0 || diag_m[i] > 0.0)) {
            sk += diag_k[i];
            sm += diag_m[i];
            nfree++;
        } else {
            fixed_eff[i] = 1;
        }
    }
    k_mean = (nfree > 0 && sk > 0.0) ? (sk / nfree) : 1.0;
    m_mean = (nfree > 0 && sm > 0.0) ? (sm / nfree) : 1.0;
    fix_dofs.clear();
    for (int i = 0; i < n; i++) {
        if (fixed_eff[i]) {
            fix_dofs.push_back(i);
            diag_k[i] = k_mean;
            diag_m[i] = 0.0;
        }
    }

    const int def_bs64 = (N <= 25000) ? 4 : 2;
    bs_f64 = std::max(1, std::min(MAX_BS_F64, (int)env_num("FS_MODAL_BS_F64", def_bs64)));
    const int def_bs32 = (N <= 25000) ? 8 : 4;
    bs_f32 = std::max(1, std::min(MAX_BS_F32, (int)env_num("FS_MODAL_BS_F32", def_bs32)));

    u_pool.resize((size_t)bs_f64);
    for (int b = 0; b < bs_f64; b++) {
        u_pool[b].resize(3 * (size_t)N + 1);
        u_pool[b][3 * (size_t)N] = 0.0;
    }
    if (!fast_direct) {
        fk_pool.resize((size_t)bs_f64);
        fm_pool.resize((size_t)bs_f64);
        for (int b = 0; b < bs_f64; b++) {
            fk_pool[b].resize(3 * (size_t)N);
            fm_pool[b].resize(3 * (size_t)N);
        }
    }
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    n_f32 = std::max(bs_f64, bs_f32);
}

void ModalFineOp::need_f32() const
{
    if (!uf_pool.empty()) return;
    fs::mem::Scope ms("modal_fine");
    uf_pool.resize((size_t)n_f32);
    ff_pool.resize((size_t)n_f32);
    for (int b = 0; b < n_f32; b++) {
        uf_pool[b].resize(4 * (size_t)N);
        ff_pool[b].resize(4 * (size_t)N);
    }
    if (linked) {
        un_pool.resize((size_t)n_f32);
        fn_pool.resize((size_t)n_f32);
        for (int b = 0; b < n_f32; b++) {
            un_pool[b].resize(4 * (size_t)N);
            fn_pool[b].resize(4 * (size_t)N);
        }
    }
#endif
}

void ModalFineOp::add_tie_cross(Vec &diag_ku, Vec &diag_mu) const
{
    double ke[900], me[900];
    struct Part { int node, a; double w; };
    std::vector<Part> part;
    for (int e = 0; e < E; e++) {
        const int *c = &m.tets[10 * (size_t)e];
        bool any = false;
        for (int a = 0; a < 10; a++) any = any || tie.node_entry[(size_t)c[a]] >= 0;
        if (!any) continue;
        double elam, emu;
        m.elem_lame(e, elam, emu);
        fs_tet10_ke(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], elam, emu, ke);
        fs_tet10_me(&m.wdet[4 * (size_t)e], m.elem_rho(e), me);
        for (int d = 0; d < 3; d++) {
            part.clear();
            for (int a = 0; a < 10; a++) {
                const int i = tie.node_entry[(size_t)c[a]];
                if (i < 0 || !tie.order[(size_t)i].dof_on[d]) { part.push_back({c[a], a, 1.0}); continue; }
                const auto &te = tie.order[(size_t)i];
                for (int k = 0; k < te.n_master; k++) part.push_back({te.master[k], a, te.w[k]});
            }
            for (size_t i = 0; i < part.size(); i++)
                for (size_t j = 0; j < i; j++) {
                    const Part &x = part[i], &y = part[j];
                    if (x.node != y.node || x.a == y.a) continue;
                    const size_t q = (size_t)(30 * (3 * x.a + d) + 3 * y.a + d);
                    diag_ku[3 * (size_t)x.node + (size_t)d] += 2.0 * x.w * y.w * ke[q];
                    diag_mu[3 * (size_t)x.node + (size_t)d] += 2.0 * x.w * y.w * me[q];
                }
        }
    }
}

void ModalFineOp::compute_rb_exact_diag()
{
    std::vector<char> is_rb((size_t)m.nq_nodes, 0);
    std::vector<int> rb_nodes;
    std::vector<int> q2sl((size_t)m.nq_nodes, -1);
    for (const auto &s : m.slaves) {
        if (!is_rb[s.ref_q]) { is_rb[s.ref_q] = 1; q2sl[s.ref_q] = (int)rb_nodes.size(); rb_nodes.push_back(s.ref_q); }
        if (!is_rb[s.rot_q]) { is_rb[s.rot_q] = 1; q2sl[s.rot_q] = (int)rb_nodes.size(); rb_nodes.push_back(s.rot_q); }
    }
    for (int qn : rb_nodes) {
        for (int i = 0; i < 3; i++) { diag_k[3 * (size_t)qn + i] = 0.0; diag_m[3 * (size_t)qn + i] = 0.0; }
    }
    double ke[900], me[900];
    for (int e = 0; e < E; e++) {
        const int *c = &m.tets[10 * (size_t)e];
        bool hit = false;
        for (int a = 0; a < 10; a++) {
            const int qn = m.qn[c[a]];
            if (qn < 0 || is_rb[qn]) { hit = true; break; }
        }
        if (!hit) continue;
        double elam, emu;
        m.elem_lame(e, elam, emu);
        const double erho = m.elem_rho(e);
        fs_tet10_ke(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], elam, emu, ke);
        fs_tet10_me(&m.wdet[4 * (size_t)e], erho, me);
        // For each rb_node touched, compute e_j^T T^T K_e T e_j and M_e
        for (int qn : rb_nodes) {
            for (int comp = 0; comp < 3; comp++) {
                double ue[30] = {0};
                bool any = false;
                for (int a = 0; a < 10; a++) {
                    const int nd = c[a], qna = m.qn[nd];
                    const auto *sl = qna < 0 ? &m.slaves[m.slave_of[nd]] : nullptr;
                    if (qna == qn || (sl && sl->ref_q == qn)) {
                        if (m.has_transform) {
                            const double *Q = &m.node_Q[9 * (size_t)qn];
                            ue[3 * a + 0] = Q[3 * comp + 0];
                            ue[3 * a + 1] = Q[3 * comp + 1];
                            ue[3 * a + 2] = Q[3 * comp + 2];
                        } else {
                            ue[3 * a + comp] = 1.0;
                        }
                        any = true;
                    } else if (sl && sl->rot_q == qn) {
                    double th[3] = {0, 0, 0};
                    if (m.has_transform) {
                        const double *Q = &m.node_Q[9 * (size_t)qn];
                        th[0] = Q[3 * comp + 0]; th[1] = Q[3 * comp + 1]; th[2] = Q[3 * comp + 2];
                    } else {
                        th[comp] = 1.0;
                    }
                    ue[3 * a + 0] = th[1] * sl->r[2] - th[2] * sl->r[1];
                    ue[3 * a + 1] = th[2] * sl->r[0] - th[0] * sl->r[2];
                    ue[3 * a + 2] = th[0] * sl->r[1] - th[1] * sl->r[0];
                    any = true;
                    }
                }
                if (!any) continue;
                double sk = 0.0, sm = 0.0;
                for (int i = 0; i < 30; i++) {
                    if (ue[i] == 0.0) continue;
                    double rk = 0.0, rm = 0.0;
                    for (int j = 0; j < 30; j++) { rk += ke[30 * i + j] * ue[j]; rm += me[30 * i + j] * ue[j]; }
                    sk += ue[i] * rk;
                    sm += ue[i] * rm;
                }
                diag_k[3 * (size_t)qn + (size_t)comp] += sk;
                diag_m[3 * (size_t)qn + (size_t)comp] += sm;
            }
        }
    }
}

#if defined(FS_HAVE_BATCH4)
void ModalFineOp::pack_cat4(const std::vector<int> &el, bool affine, Cat4 &c) const
{
    const int nj = affine ? 9 : 36, nw = affine ? 1 : 4;
    const int G = 4 * (nj + 3 * nw);
    c.n = (int)el.size();
    c.nb = (c.n + 3) / 4;
    c.cn.resize(40 * (size_t)c.nb);
    c.geo.resize((size_t)G * (size_t)c.nb);
    for (int b = 0; b < c.nb; b++) {
        double *g = &c.geo[(size_t)G * (size_t)b];
        for (int l = 0; l < 4; l++) {
            const int e = el[std::min(4 * b + l, c.n - 1)];
            double elam, emu;
            m.elem_lame(e, elam, emu);
            const double erho = m.elem_rho(e);
            for (int a = 0; a < 10; a++) c.cn[40 * (size_t)b + 4 * a + l] = 3 * m.tets[10 * (size_t)e + a];
            for (int k = 0; k < nj; k++) g[4 * k + l] = m.jinv[36 * (size_t)e + k];
            for (int k = 0; k < nw; k++) {
                const double wd = m.wdet[4 * (size_t)e + k];
                g[4 * (nj + k) + l] = elam * wd;
                g[4 * (nj + nw + k) + l] = emu * wd;
                g[4 * (nj + 2 * nw + k) + l] = erho * wd;
            }
        }
    }
}
#endif

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
void ModalFineOp::pack_cat8(const std::vector<int> &el, bool affine, Cat8 &c) const
{
    const int nj = affine ? 9 : 36, nw = affine ? 1 : 4;
    const int G = 8 * (nj + 3 * nw);
    c.n = (int)el.size();
    c.nb = (c.n + 7) / 8;
    c.cn.resize(80 * (size_t)c.nb);
    c.geo.resize((size_t)G * (size_t)c.nb);
    for (int b = 0; b < c.nb; b++) {
        float *g = &c.geo[(size_t)G * (size_t)b];
        for (int l = 0; l < 8; l++) {
            const int e = el[std::min(8 * b + l, c.n - 1)];
            double elam, emu;
            m.elem_lame(e, elam, emu);
            const double erho = m.elem_rho(e);
            for (int a = 0; a < 10; a++) c.cn[80 * (size_t)b + 8 * a + l] = 4 * m.tets[10 * (size_t)e + a];
            for (int k = 0; k < nj; k++) g[8 * k + l] = (float)m.jinv[36 * (size_t)e + k];
            for (int k = 0; k < nw; k++) {
                const double wd = m.wdet[4 * (size_t)e + k];
                g[8 * (nj + k) + l] = (float)(elam * wd);
                g[8 * (nj + nw + k) + l] = (float)(emu * wd);
                g[8 * (nj + 2 * nw + k) + l] = (float)(erho * wd); // scaled by sigma in set_sigma()
            }
        }
    }
}
#endif

void ModalFineOp::add_preload(const Vec &u, std::vector<double> soft)
{
    pre_u = u;
    pre_u.resize(3 * (size_t)N + 1); // the kernels read four numbers a node
    pre_soft = std::move(soft);
    preloaded = true;
#ifdef FS_HAVE_BATCH4
    if (pre_soft.empty()) return;
    const double aff_tol = env_num("FS_KERN_AFFINE_TOL", 1e-7);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < 2 * nt; q++) { // the elements in the order of cat4
        std::vector<int> kind[2];
        for (int e : (q % 2 ? el_bd : el_in)[(size_t)(q / 2)]) {
            kind[!Tet10Spread(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e]).straight(aff_tol)].push_back(e);
        }
        for (int z = 0; z < 2; z++) pack_soft(kind[z], cat4[2 * (size_t)q + (size_t)z]);
    }
#endif
}

#if defined(FS_HAVE_BATCH4)
void ModalFineOp::pack_soft(const std::vector<int> &el, Cat4 &c) const
{
    c.soft.resize(24 * (size_t)c.nb);
    for (int b = 0; b < c.nb; b++)
        for (int l = 0; l < 4; l++) {
            const int e = el[(size_t)std::min(4 * b + l, c.n - 1)];
            const double rho = m.elem_rho(e);
            for (int k = 0; k < 6; k++) c.soft[24 * (size_t)b + (size_t)(4 * k + l)] = rho > 0.0 ? pre_soft[6 * (size_t)e + (size_t)k] / rho : 0.0;
        }
}
#endif

void ModalFineOp::set_sigma(double sig)
{
    sigma = sig;
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    // Scales the packed rhow of cat8 in place, so it may run only once
    const float sf = (float)sig;
    for (int r = 0; r < nt; r++) {
        for (int q = 0; q < 4; q++) {
            Cat8 &c = cat8[4 * (size_t)r + (size_t)q];
            const bool affine = (q % 2 == 0);
            const int nj = affine ? 9 : 36, nw = affine ? 1 : 4;
            const int G = 8 * (nj + 3 * nw);
            for (int b = 0; b < c.nb; b++) {
                float *g = &c.geo[(size_t)G * (size_t)b];
                for (int k = 0; k < 8 * nw; k++) g[8 * (nj + 2 * nw) + k] *= sf;
            }
        }
    }
#endif
}

void ModalFineOp::expand_one(const double *q, double *u, bool team) const
{
    if (fast_direct) {
        std::memcpy(u, q, (size_t)n * sizeof(double));
        for (int i : fix_dofs) u[i] = 0.0;
        return;
    }
    if (linked) {
        const int *kp = m.keep.data();
        const char *fq = fixed_eff.data();
        auto cp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t p = lo; p < hi; p++)
                for (int d = 0; d < 3; d++) u[3 * (size_t)kp[p] + (size_t)d] = fq[3 * (size_t)p + (size_t)d] ? 0.0 : q[3 * (size_t)p + (size_t)d];
        };
        if (team && fsspin::threads() > 1 && Nq >= 2048) fsspin::prange(Nq, cp); else cp(0, Nq);
        for (const auto &s : rigid) {
            const double *a = u + 3 * (size_t)kp[s.ref], *t = u + 3 * (size_t)kp[s.rot];
            double *o = u + 3 * (size_t)s.k;
            o[0] = a[0] + t[1] * s.r[2] - t[2] * s.r[1];
            o[1] = a[1] + t[2] * s.r[0] - t[0] * s.r[2];
            o[2] = a[2] + t[0] * s.r[1] - t[1] * s.r[0];
        }
        tie.apply_expand<3>(u);
        return;
    }
    const int *qnp = m.qn.data(), *slof = m.slave_of.data();
    const auto *slp = m.slaves.data();
    const auto Qp = m.has_transform ? m.node_Q.data() : nullptr;
    const char *fx = fixed_eff.data();
    for (int k = 0; k < N; k++) {
        const int qk = qnp[k];
        if (qk >= 0) {
            const size_t p = 3 * (size_t)qk;
            const double ql[3] = {fx[p] ? 0.0 : q[p], fx[p + 1] ? 0.0 : q[p + 1], fx[p + 2] ? 0.0 : q[p + 2]};
            if (Qp) q_to_u(Qp + 9 * (size_t)qk, ql, u + 3 * (size_t)k);
            else { u[3 * (size_t)k] = ql[0]; u[3 * (size_t)k + 1] = ql[1]; u[3 * (size_t)k + 2] = ql[2]; }
        } else {
            const auto &s = slp[slof[k]];
            const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
            double a[3] = {fx[pa] ? 0.0 : q[pa], fx[pa + 1] ? 0.0 : q[pa + 1], fx[pa + 2] ? 0.0 : q[pa + 2]};
            double t[3] = {fx[pt] ? 0.0 : q[pt], fx[pt + 1] ? 0.0 : q[pt + 1], fx[pt + 2] ? 0.0 : q[pt + 2]};
            if (Qp) {
                double ag[3], tg[3];
                q_to_u(Qp + 9 * (size_t)s.ref_q, a, ag);
                q_to_u(Qp + 9 * (size_t)s.rot_q, t, tg);
                a[0] = ag[0]; a[1] = ag[1]; a[2] = ag[2];
                t[0] = tg[0]; t[1] = tg[1]; t[2] = tg[2];
            }
            u[3 * (size_t)k + 0] = a[0] + t[1] * s.r[2] - t[2] * s.r[1];
            u[3 * (size_t)k + 1] = a[1] + t[2] * s.r[0] - t[0] * s.r[2];
            u[3 * (size_t)k + 2] = a[2] + t[0] * s.r[1] - t[1] * s.r[0];
        }
    }
    tie.apply_expand<3>(u);
}

void ModalFineOp::restrict_one(double *f, double *y) const
{
    if (fast_direct) {
        std::memcpy(y, f, (size_t)n * sizeof(double));
        for (int i : fix_dofs) y[i] = 0.0;
        return;
    }
    if (linked) {
        tie.apply_restrict<3>(f);
        const int *kp = m.keep.data();
        auto cp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t p = lo; p < hi; p++)
                for (int d = 0; d < 3; d++) y[3 * (size_t)p + (size_t)d] = f[3 * (size_t)kp[p] + (size_t)d];
        };
        if (fsspin::threads() > 1 && Nq >= 2048) fsspin::prange(Nq, cp); else cp(0, Nq);
        for (const auto &s : rigid) {
            const double *fk = f + 3 * (size_t)s.k;
            double *a = y + 3 * (size_t)s.ref, *t = y + 3 * (size_t)s.rot;
            a[0] += fk[0]; a[1] += fk[1]; a[2] += fk[2];
            t[0] += s.r[1] * fk[2] - s.r[2] * fk[1];
            t[1] += s.r[2] * fk[0] - s.r[0] * fk[2];
            t[2] += s.r[0] * fk[1] - s.r[1] * fk[0];
        }
        for (int i : fix_dofs) y[i] = 0.0;
        return;
    }
    tie.apply_restrict<3>(f);
    const int *qnp = m.qn.data(), *slof = m.slave_of.data();
    const auto *slp = m.slaves.data();
    for (int k = 0; k < N; k++) {
        const int qk = qnp[k];
        if (qk >= 0) {
            y[3 * (size_t)qk + 0] = f[3 * (size_t)k + 0];
            y[3 * (size_t)qk + 1] = f[3 * (size_t)k + 1];
            y[3 * (size_t)qk + 2] = f[3 * (size_t)k + 2];
        }
    }
    if (!m.slaves.empty()) {
        for (int k = 0; k < N; k++) {
            if (qnp[k] >= 0) continue;
            const auto &s = slp[slof[k]];
            const double *fk = f + 3 * (size_t)k;
            double *a = y + 3 * (size_t)s.ref_q, *t = y + 3 * (size_t)s.rot_q;
            a[0] += fk[0]; a[1] += fk[1]; a[2] += fk[2];
            t[0] += s.r[1] * fk[2] - s.r[2] * fk[1];
            t[1] += s.r[2] * fk[0] - s.r[0] * fk[2];
            t[2] += s.r[0] * fk[1] - s.r[1] * fk[0];
        }
    }
    if (m.has_transform) {
        const auto Qp = m.node_Q.data();
        for (int p = 0; p < m.nq_nodes; p++) {
            double tmp[3];
            u_to_q(Qp + 9 * (size_t)p, y + 3 * (size_t)p, tmp);
            y[3 * (size_t)p + 0] = tmp[0]; y[3 * (size_t)p + 1] = tmp[1]; y[3 * (size_t)p + 2] = tmp[2];
        }
    }
    for (int i : fix_dofs) y[i] = 0.0;
}

#if defined(FS_HAVE_BATCH4)
template <bool AFF, bool BD, bool DO_K, bool DO_M>
void ModalFineOp::run_cat4_block(const Cat4 &c, int lo3, int hi3, int bs,
                                 const double *const *us, double *const *fks, double *const *fms)
{
    constexpr int nj = AFF ? 9 : 36, nw = AFF ? 1 : 4, G = 4 * (nj + 3 * nw);
    fs_v4 ue[30], fe[30];
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[40 * (size_t)b];
        const fs_v4 *geo = (const fs_v4 *)&c.geo[(size_t)G * (size_t)b];
        const fs_v4 *lw = geo + nj, *mw = lw + nw, *rhow = mw + nw;
        const int nv = std::min(4, c.n - 4 * b);
        for (int v = 0; v < bs; v++) {
            gath_b4(us[v], cn, ue);
            if constexpr (DO_K) {
                if constexpr (AFF) fs_tet10_k_b4_pre_aff(geo, lw, mw, ue, fe);
                else               fs_tet10_k_b4_pre_curv(geo, lw, mw, ue, fe);
                scat_b4<BD>(fe, cn, nv, lo3, hi3, fks[v]);
            }
            if constexpr (DO_M) {
                if constexpr (AFF) fs_tet10_mass_apply_b4_aff(rhow, ue, fe);
                else               fs_tet10_mass_apply_b4_curv(rhow, ue, fe);
                scat_b4<BD>(fe, cn, nv, lo3, hi3, fms[v]);
            }
        }
    }
}
#endif

#if defined(FS_HAVE_BATCH4)
template <bool AFF, bool BD, bool DO_M>
void ModalFineOp::run_pre_block(const Cat4 &c, const double *u_pre, int lo3, int hi3, int bs, bool soft, const double *const *us, double *const *fks, double *const *fms)
{
    constexpr int nj = AFF ? 9 : 36, nw = AFF ? 1 : 4, G = 4 * (nj + 3 * nw);
    fs_v4 ue[30], fe[30], um[30], A[36], Sw[24];
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[40 * (size_t)b];
        const fs_v4 *geo = (const fs_v4 *)&c.geo[(size_t)G * (size_t)b];
        const fs_v4 *lw = geo + nj, *mw = lw + nw, *rhow = mw + nw;
        const fs_v4 *T = soft ? (const fs_v4 *)&c.soft[24 * (size_t)b] : nullptr;
        const int nv = std::min(4, c.n - 4 * b);
        // The state of the preload costs a quarter of one product; kept in memory it was four times the geometry
        gath_b4(u_pre, cn, ue);
        fs_pre_state_b4(!AFF, geo, lw, mw, ue, A, Sw);
        for (int v = 0; v < bs; v++) {
            gath_b4(us[v], cn, ue);
            if constexpr (AFF) fs_tet10_kt_b4_aff(geo, lw, mw, A, Sw, ue, fe);
            else               fs_tet10_kt_b4_curv(geo, lw, mw, A, Sw, ue, fe);
            if (DO_M || soft) { // both are the mass matrix, one times a tensor of the element
                if constexpr (AFF) fs_tet10_mass_apply_b4_aff(rhow, ue, um);
                else               fs_tet10_mass_apply_b4_curv(rhow, ue, um);
            }
            if (soft)
                for (int a = 0; a < 10; a++) {
                    const fs_v4 x = um[3 * a], y = um[3 * a + 1], z = um[3 * a + 2];
                    fe[3 * a]     -= T[0] * x + T[3] * y + T[5] * z;
                    fe[3 * a + 1] -= T[3] * x + T[1] * y + T[4] * z;
                    fe[3 * a + 2] -= T[5] * x + T[4] * y + T[2] * z;
                }
            scat_b4<BD>(fe, cn, nv, lo3, hi3, fks[v]);
            if constexpr (DO_M) scat_b4<BD>(um, cn, nv, lo3, hi3, fms[v]);
        }
    }
}
#endif

template <bool DO_K, bool DO_M, typename Mat>
void ModalFineOp::apply_block_impl(const Mat &X, NoDedT<Mat> *YK, NoDedT<Mat> *YM, bool bc_clean) const
{
    const int ncols = (int)X.cols();
    if (DO_K && YK) YK->resize(n, ncols);
    if (DO_M && YM) YM->resize(n, ncols);
    if (ncols == 0) return;

    // If *EQUATION is active, project input copy first
    Mat Xp;
    const Mat *Xin = &X;
    if (eq.active) {
        Xp = X;
        eq.project_block(Xp);
        Xin = &Xp;
        bc_clean = false;
    }

    const bool spin = fsspin::threads() > 1 && nt > 1;
    const bool direct_nocopy = fast_direct && bc_clean && std::is_same<Mat, AlignedMat>::value;
    for (int c0 = 0; c0 < ncols; c0 += bs_f64) {
        const int bs = std::min(bs_f64, ncols - c0);
        const double *us[MAX_BS_F64];
        double *fks[MAX_BS_F64] = {nullptr}, *fms[MAX_BS_F64] = {nullptr};

        if (direct_nocopy) {
            for (int v = 0; v < bs; v++) {
                us[v] = mat_col(*Xin, c0 + v);
                if (DO_K) fks[v] = mat_col(*YK, c0 + v);
                if (DO_M) fms[v] = mat_col(*YM, c0 + v);
            }
        } else if (fast_direct) {
            const double *srcs[MAX_BS_F64];
            double *ups[MAX_BS_F64];
            for (int v = 0; v < bs; v++) {
                ups[v] = u_pool[v].data();
                srcs[v] = mat_col(*Xin, c0 + v);
                us[v] = ups[v];
                if (DO_K) fks[v] = mat_col(*YK, c0 + v);
                if (DO_M) fms[v] = mat_col(*YM, c0 + v);
            }
            auto cp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                const size_t bytes = (size_t)(hi - lo) * sizeof(double);
                for (int v = 0; v < bs; v++) std::memcpy(ups[v] + lo, srcs[v] + lo, bytes);
            };
            if (spin && n >= 4096) fsspin::prange(n, cp);
            else cp(0, n);
            for (int v = 0; v < bs; v++)
                for (int i : fix_dofs) ups[v][i] = 0.0;
        } else {
            for (int v = 0; v < bs; v++) {
                expand_one(mat_col(*Xin, c0 + v), u_pool[v].data());
                us[v] = u_pool[v].data();
                if (DO_K) fks[v] = fk_pool[v].data();
                if (DO_M) fms[v] = fm_pool[v].data();
            }
        }

        auto elem_rg = [&](int rg) {
            const int lo = nlo[rg], hi = nlo[rg + 1];
            const int lo3 = 3 * lo, hi3 = 3 * hi;
            for (int v = 0; v < bs; v++) {
                if constexpr (DO_K) std::fill(fks[v] + lo3, fks[v] + hi3, 0.0);
                if constexpr (DO_M) std::fill(fms[v] + lo3, fms[v] + hi3, 0.0);
            }
#ifdef FS_HAVE_BATCH4
            if constexpr (DO_K)
                if (preloaded) {
                    const Cat4 *c = &cat4[4 * (size_t)rg];
                    const bool soft = !pre_soft.empty();
                    run_pre_block<true,  false, DO_M>(c[0], pre_u.data(), lo3, hi3, bs, soft, us, fks, fms);
                    run_pre_block<false, false, DO_M>(c[1], pre_u.data(), lo3, hi3, bs, soft, us, fks, fms);
                    run_pre_block<true,  true,  DO_M>(c[2], pre_u.data(), lo3, hi3, bs, soft, us, fks, fms);
                    run_pre_block<false, true,  DO_M>(c[3], pre_u.data(), lo3, hi3, bs, soft, us, fks, fms);
                    return;
                }
            if (cat4[4 * (size_t)rg + 0].nb) run_cat4_block<true,  false, DO_K, DO_M>(cat4[4 * (size_t)rg + 0], lo3, hi3, bs, us, fks, fms);
            if (cat4[4 * (size_t)rg + 1].nb) run_cat4_block<false, false, DO_K, DO_M>(cat4[4 * (size_t)rg + 1], lo3, hi3, bs, us, fks, fms);
            if (cat4[4 * (size_t)rg + 2].nb) run_cat4_block<true,  true,  DO_K, DO_M>(cat4[4 * (size_t)rg + 2], lo3, hi3, bs, us, fks, fms);
            if (cat4[4 * (size_t)rg + 3].nb) run_cat4_block<false, true,  DO_K, DO_M>(cat4[4 * (size_t)rg + 3], lo3, hi3, bs, us, fks, fms);
#else
            double ue[30], fe[30];
            for (int side = 0; side < 2; side++) {
                const auto &el = side ? el_bd[rg] : el_in[rg];
                for (int e : el) {
                    const int *c = &m.tets[10 * (size_t)e];
                    double elam, emu;
                    m.elem_lame(e, elam, emu);
                    const double erho = m.elem_rho(e);
                    for (int v = 0; v < bs; v++) {
                        const double *ud = us[v];
                        for (int a = 0; a < 10; a++) {
                            const double *p = ud + 3 * (size_t)c[a];
                            ue[3 * a] = p[0]; ue[3 * a + 1] = p[1]; ue[3 * a + 2] = p[2];
                        }
                        if constexpr (DO_K) {
                            fs_tet10_apply_t(dN4, &m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], elam, emu, ue, fe);
                            if (preloaded) {
                                double ub[30];
                                const double *T = preload_of(e, ub);
                                fs_tet10_pre_add_apply(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], elam, emu, ub, T, ue, fe);
                            }
                            double *fd = fks[v];
                            for (int a = 0; a < 10; a++) {
                                const int p = 3 * c[a];
                                if (side && (p < lo3 || p >= hi3)) continue;
                                fd[p] += fe[3 * a]; fd[p + 1] += fe[3 * a + 1]; fd[p + 2] += fe[3 * a + 2];
                            }
                        }
                        if constexpr (DO_M) {
                            fs_tet10_mass_apply(&m.wdet[4 * (size_t)e], erho, ue, fe);
                            double *fd = fms[v];
                            for (int a = 0; a < 10; a++) {
                                const int p = 3 * c[a];
                                if (side && (p < lo3 || p >= hi3)) continue;
                                fd[p] += fe[3 * a]; fd[p + 1] += fe[3 * a + 1]; fd[p + 2] += fe[3 * a + 2];
                            }
                        }
                    }
                }
            }
#endif
        };
        if (spin) fsspin::pfor(nt, elem_rg);
        else if (nt > 1) {
#pragma omp parallel for schedule(static, 1)
            for (int rg = 0; rg < nt; rg++) elem_rg(rg);
        } else {
            elem_rg(0);
        }

        if (fast_direct) {
            for (int v = 0; v < bs; v++) {
                if constexpr (DO_K) for (int i : fix_dofs) fks[v][i] = 0.0;
                if constexpr (DO_M) for (int i : fix_dofs) fms[v][i] = 0.0;
            }
        } else {
            for (int v = 0; v < bs; v++) {
                if constexpr (DO_K) {
                    spr.apply<3>(us[v], fks[v]);
                    restrict_one(fks[v], mat_col(*YK, c0 + v));
                }
                if constexpr (DO_M) {
                    restrict_one(fms[v], mat_col(*YM, c0 + v));
                }
            }
        }
    }
    if (eq.active) {
        if constexpr (DO_K) eq.project_block(*YK);
        if constexpr (DO_M) eq.project_block(*YM);
    }
}

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
template <bool AFF, bool BD, bool WITH_M>
void ModalFineOp::run_cat8_block(const Cat8 &c, int lo4, int hi4, int bs,
                                 const float *const *us, float *const *fs)
{
    constexpr int nj = AFF ? 9 : 36, nw = AFF ? 1 : 4, G = 8 * (nj + 3 * nw);
    fs_v8f ue[30], fe[30];
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[80 * (size_t)b];
        const fs_v8f *geo = (const fs_v8f *)&c.geo[(size_t)G * (size_t)b];
        const fs_v8f *lw = geo + nj, *mw = lw + nw, *srhow = mw + nw;
        const int nv = std::min(8, c.n - 8 * b);
        for (int v = 0; v < bs; v++) {
            const float *ud = us[v];
            for (int a = 0; a < 10; a++) gath_f8(ud, cn + 8 * a, ue[3 * a], ue[3 * a + 1], ue[3 * a + 2]);
            if constexpr (WITH_M) {
                if constexpr (AFF) fs_tet10_km_b8f_pre_aff(geo, lw, mw, srhow, ue, fe);
                else               fs_tet10_km_b8f_pre_curv(geo, lw, mw, srhow, ue, fe);
            } else {
                if constexpr (AFF) fs_tet10_k_b8f_pre_aff(geo, lw, mw, ue, fe);
                else               fs_tet10_k_b8f_pre_curv(geo, lw, mw, ue, fe);
            }
            scat_f8<BD>(fe, cn, nv, lo4, hi4, fs[v]);
        }
    }
}
#endif

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
void ModalFineOp::apply_f32_u4_block(int bs, const float *const *us, float *const *fs, bool with_m) const
{
    const bool spin = fsspin::threads() > 1 && nt > 1;
    auto elem_rg = [&](int rg) {
        const int lo4 = 4 * nlo[rg], hi4 = 4 * nlo[rg + 1];
        for (int v = 0; v < bs; v++) std::fill(fs[v] + lo4, fs[v] + hi4, 0.0f);
        if (with_m) {
            if (cat8[4 * (size_t)rg + 0].nb) run_cat8_block<true,  false, true>(cat8[4 * (size_t)rg + 0], lo4, hi4, bs, us, fs);
            if (cat8[4 * (size_t)rg + 1].nb) run_cat8_block<false, false, true>(cat8[4 * (size_t)rg + 1], lo4, hi4, bs, us, fs);
            if (cat8[4 * (size_t)rg + 2].nb) run_cat8_block<true,  true,  true>(cat8[4 * (size_t)rg + 2], lo4, hi4, bs, us, fs);
            if (cat8[4 * (size_t)rg + 3].nb) run_cat8_block<false, true,  true>(cat8[4 * (size_t)rg + 3], lo4, hi4, bs, us, fs);
        } else {
            if (cat8[4 * (size_t)rg + 0].nb) run_cat8_block<true,  false, false>(cat8[4 * (size_t)rg + 0], lo4, hi4, bs, us, fs);
            if (cat8[4 * (size_t)rg + 1].nb) run_cat8_block<false, false, false>(cat8[4 * (size_t)rg + 1], lo4, hi4, bs, us, fs);
            if (cat8[4 * (size_t)rg + 2].nb) run_cat8_block<true,  true,  false>(cat8[4 * (size_t)rg + 2], lo4, hi4, bs, us, fs);
            if (cat8[4 * (size_t)rg + 3].nb) run_cat8_block<false, true,  false>(cat8[4 * (size_t)rg + 3], lo4, hi4, bs, us, fs);
        }
    };
    if (spin) fsspin::pfor(nt, elem_rg);
    else if (nt > 1) {
#pragma omp parallel for schedule(static, 1)
        for (int rg = 0; rg < nt; rg++) elem_rg(rg);
    } else {
        elem_rg(0);
    }
}
#endif

void ModalFineOp::apply_f32_q4_block(int bs, const float *const *qs, float *const *ys, bool with_m) const
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (!linked) { apply_f32_u4_block(bs, qs, ys, with_m); return; }
    const bool spin = fsspin::threads() > 1 && Nq >= 2048;
    const int *kp = m.keep.data();
    const float *us[MAX_BS_F32];
    float *fs[MAX_BS_F32];
    need_f32();
    for (int v = 0; v < bs; v++) { us[v] = un_pool[v].data(); fs[v] = fn_pool[v].data(); }
    auto to_u = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (int v = 0; v < bs; v++) {
            const float *q = qs[v];
            float *u = un_pool[v].data();
            for (std::ptrdiff_t p = lo; p < hi; p++) _mm_storeu_ps(u + 4 * (size_t)kp[p], _mm_loadu_ps(q + 4 * (size_t)p));
        }
    };
    if (spin) fsspin::prange(Nq, to_u); else to_u(0, Nq);
    for (int v = 0; v < bs; v++) {
        const float *q = qs[v];
        float *u = un_pool[v].data();
        for (const auto &s : rigid) {
            const float *a = q + 4 * (size_t)s.ref, *t = q + 4 * (size_t)s.rot;
            float *o = u + 4 * (size_t)s.k;
            o[0] = (float)(a[0] + t[1] * s.r[2] - t[2] * s.r[1]);
            o[1] = (float)(a[1] + t[2] * s.r[0] - t[0] * s.r[2]);
            o[2] = (float)(a[2] + t[0] * s.r[1] - t[1] * s.r[0]);
            o[3] = 0.0f;
        }
        tie.apply_expand<4>(u);
    }
    apply_f32_u4_block(bs, us, fs, with_m);
    for (int v = 0; v < bs; v++) {
        spr.apply<4>(us[v], fs[v]);
        tie.apply_restrict<4>(fs[v]);
    }
    auto to_q = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (int v = 0; v < bs; v++) {
            const float *f = fs[v];
            float *y = ys[v];
            for (std::ptrdiff_t p = lo; p < hi; p++) _mm_storeu_ps(y + 4 * (size_t)p, _mm_loadu_ps(f + 4 * (size_t)kp[p]));
        }
    };
    if (spin) fsspin::prange(Nq, to_q); else to_q(0, Nq);
    // The forces of a body are summed in double: thousands of them go into one number
    for (int v = 0; v < bs; v++) {
        const float *f = fs[v];
        float *y = ys[v];
        for (size_t i = 0; i < rigid.size();) {
            const int ref = rigid[i].ref, rot = rigid[i].rot;
            double a[3] = {0, 0, 0}, t[3] = {0, 0, 0};
            for (; i < rigid.size() && rigid[i].ref == ref && rigid[i].rot == rot; i++) {
                const auto &s = rigid[i];
                const float *fk = f + 4 * (size_t)s.k;
                for (int d = 0; d < 3; d++) a[d] += fk[d];
                t[0] += s.r[1] * fk[2] - s.r[2] * fk[1];
                t[1] += s.r[2] * fk[0] - s.r[0] * fk[2];
                t[2] += s.r[0] * fk[1] - s.r[1] * fk[0];
            }
            for (int d = 0; d < 3; d++) {
                y[4 * (size_t)ref + (size_t)d] += (float)a[d];
                y[4 * (size_t)rot + (size_t)d] += (float)t[d];
            }
        }
    }
#else
    (void)bs; (void)qs; (void)ys; (void)with_m;
#endif
}

void ModalFineOp::apply_shifted_f32_block(int bs, const double *const *qin, double *const *yout) const
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    const bool spin = fsspin::threads() > 1 && nt > 1;
    const float *us[MAX_BS_F32];
    float *fs[MAX_BS_F32];
    need_f32();
    for (int v = 0; v < bs; v++) {
        us[v] = uf_pool[v].data();
        fs[v] = ff_pool[v].data();
    }
    if (fast_direct) {
        auto cvt = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (int v = 0; v < bs; v++) {
                float *u4 = uf_pool[v].data();
                const double *q = qin[v];
                for (std::ptrdiff_t k = lo; k < hi; k++) {
                    u4[4 * (size_t)k + 0] = (float)q[3 * (size_t)k + 0];
                    u4[4 * (size_t)k + 1] = (float)q[3 * (size_t)k + 1];
                    u4[4 * (size_t)k + 2] = (float)q[3 * (size_t)k + 2];
                    u4[4 * (size_t)k + 3] = 0.0f;
                }
            }
        };
        if (spin && N >= 2048) fsspin::prange(N, cvt);
        else cvt(0, N);
        for (int v = 0; v < bs; v++) {
            float *u4 = uf_pool[v].data();
            for (int i : fix_dofs) u4[4 * (size_t)(i / 3) + (size_t)(i % 3)] = 0.0f;
        }
    } else {
        for (int v = 0; v < bs; v++) {
            float *u4 = uf_pool[v].data();
            expand_one(qin[v], u_pool[v].data());
            const double *ud = u_pool[v].data();
            for (int k = 0; k < N; k++) {
                u4[4 * (size_t)k + 0] = (float)ud[3 * (size_t)k + 0];
                u4[4 * (size_t)k + 1] = (float)ud[3 * (size_t)k + 1];
                u4[4 * (size_t)k + 2] = (float)ud[3 * (size_t)k + 2];
                u4[4 * (size_t)k + 3] = 0.0f;
            }
        }
    }
    apply_f32_u4_block(bs, us, fs, sigma > 0.0);
    if (fast_direct) {
        auto cvt = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (int v = 0; v < bs; v++) {
                const float *f4 = fs[v];
                double *y = yout[v];
                for (std::ptrdiff_t k = lo; k < hi; k++) {
                    y[3 * (size_t)k + 0] = (double)f4[4 * (size_t)k + 0];
                    y[3 * (size_t)k + 1] = (double)f4[4 * (size_t)k + 1];
                    y[3 * (size_t)k + 2] = (double)f4[4 * (size_t)k + 2];
                }
            }
        };
        if (spin && N >= 2048) fsspin::prange(N, cvt);
        else cvt(0, N);
        for (int v = 0; v < bs; v++)
            for (int i : fix_dofs) yout[v][i] = 0.0;
    } else {
        for (int v = 0; v < bs; v++) {
            float *f4 = fs[v];
            spr.apply<4>(us[v], f4);
            double *fd = fk_pool[v].data();
            for (int k = 0; k < N; k++) {
                fd[3 * (size_t)k + 0] = (double)f4[4 * (size_t)k + 0];
                fd[3 * (size_t)k + 1] = (double)f4[4 * (size_t)k + 1];
                fd[3 * (size_t)k + 2] = (double)f4[4 * (size_t)k + 2];
            }
            restrict_one(fd, yout[v]);
        }
    }
#else
    Eigen::MatrixXd X(n, bs), YK(n, bs), YM(n, bs);
    for (int v = 0; v < bs; v++) std::memcpy(X.col(v).data(), qin[v], (size_t)n * sizeof(double));
    if (sigma > 0.0) {
        apply_KM_block(X, YK, YM);
        for (int v = 0; v < bs; v++)
            for (int i = 0; i < n; i++) yout[v][i] = YK(i, v) + sigma * YM(i, v);
    } else {
        apply_K_block(X, YK);
        for (int v = 0; v < bs; v++) std::memcpy(yout[v], YK.col(v).data(), (size_t)n * sizeof(double));
    }
#endif
}

template void ModalFineOp::apply_block_impl<true, false, AlignedMat>(const AlignedMat &, AlignedMat *, AlignedMat *, bool) const;
template void ModalFineOp::apply_block_impl<false, true, AlignedMat>(const AlignedMat &, AlignedMat *, AlignedMat *, bool) const;
template void ModalFineOp::apply_block_impl<true, true, AlignedMat>(const AlignedMat &, AlignedMat *, AlignedMat *, bool) const;
template void ModalFineOp::apply_block_impl<true, false, Eigen::MatrixXd>(const Eigen::MatrixXd &, Eigen::MatrixXd *, Eigen::MatrixXd *, bool) const;
template void ModalFineOp::apply_block_impl<false, true, Eigen::MatrixXd>(const Eigen::MatrixXd &, Eigen::MatrixXd *, Eigen::MatrixXd *, bool) const;
template void ModalFineOp::apply_block_impl<true, true, Eigen::MatrixXd>(const Eigen::MatrixXd &, Eigen::MatrixXd *, Eigen::MatrixXd *, bool) const;

void CoarseModalData::build(const Model &m, const std::vector<char> &step_fixed, const TieElim &tie, const LinearSprings &spr)
{
    co = build_coarse(m);
    Model &mc = co.mc;
    const int nc = mc.n_nodes, nqn = mc.nq_nodes, E = m.n_elems, N = m.n_nodes;

    // Apply step BCs to coarse model
    // Map fine node -> coarse node (corners and rigid ref/rot)
    std::vector<int> f2c((size_t)N, -1);
    for (int p = 0; p < m.nq_nodes; p++) {
        if (co.c1[p] >= 0 && co.c2[p] < 0) f2c[m.keep[p]] = co.c1[p];
    }
    // Also corners that are rigid body slaves: from m.tets and mc.tets
    for (int e = 0; e < E; e++)
        for (int a = 0; a < 4; a++) f2c[m.tets[10 * (size_t)e + a]] = mc.tets[4 * (size_t)e + a];

    mc.fixed.assign((size_t)mc.nq(), 0);
    for (int k = 0; k < N; k++) {
        const int cn = f2c[k];
        if (cn < 0) continue;
        const int qf = m.qn[k], qc = mc.qn[cn];
        if (qf >= 0 && qc >= 0) {
            for (int d = 0; d < 3; d++)
                if (step_fixed[3 * (size_t)qf + (size_t)d]) mc.fixed[3 * (size_t)qc + (size_t)d] = 1;
        }
    }
    fixed_c = mc.fixed;

    // Build coarse terms for each fine node (incorporating rigid bodies and topological *TIE!)
    // First: non-tied fine node -> coarse node weights (1 term for corner, 2 terms 0.5/0.5 for midside)
    auto add_merged = [](std::vector<CTerm> &dst, const CTerm &t) {
        if (std::fabs(t.w) < 1e-15) return;
        for (auto &x : dst) {
            if (x.q == t.q && x.rot == t.rot && x.sl == t.sl && x.dirs == t.dirs) { x.w += t.w; return; }
        }
        dst.push_back(t);
    };
    auto cnode_terms = [&](int cn, double w, std::vector<CTerm> &dst) {
        if (cn < 0) return;
        const int qc = mc.qn[cn];
        if (qc >= 0) {
            add_merged(dst, {qc, w, false, -1});
        } else {
            const int sl = mc.slave_of[cn];
            const auto &s = mc.slaves[sl];
            add_merged(dst, {s.ref_q, w, false, -1});
            add_merged(dst, {s.rot_q, w, true, sl});
        }
    };

    // Map coarse corner -> fine node
    std::vector<int> c2f((size_t)nc, -1);
    for (int k = 0; k < N; k++) if (f2c[k] >= 0) c2f[f2c[k]] = k;

    const bool need_general_terms = tie.active || spr.active || !mc.slaves.empty() || mc.has_transform;
    if (need_general_terms) {
        fine_to_cq.resize((size_t)N);
        // Initialize non-tied nodes
        for (int k = 0; k < N; k++) {
            if (f2c[k] >= 0) {
                cnode_terms(f2c[k], 1.0, fine_to_cq[k]);
            } else {
                const int qf = m.qn[k];
                if (qf >= 0 && co.c1[qf] >= 0) {
                    if (co.c2[qf] < 0) cnode_terms(co.c1[qf], 1.0, fine_to_cq[k]);
                    else {
                        cnode_terms(co.c1[qf], 0.5, fine_to_cq[k]);
                        cnode_terms(co.c2[qf], 0.5, fine_to_cq[k]);
                    }
                } else if (qf < 0) {
                    // midside rigid-body slave: map directly via its corner rigid body in mc
                    // (unused in tet4 corners anyway, only needed if a tie master is a rigid slave)
                    const auto &sf = m.slaves[m.slave_of[k]];
                    const int ref_c = f2c[m.keep[sf.ref_q]];
                    if (ref_c >= 0 && mc.qn[ref_c] >= 0) add_merged(fine_to_cq[k], {mc.qn[ref_c], 1.0, false, -1});
                }
            }
        }
        // Resolve *TIE in topological order so slave coarse nodes depend ONLY on free master coarse nodes!
        if (tie.active) {
            for (const auto &te : tie.order) {
                const uint8_t on = (uint8_t)(te.dof_on[0] | te.dof_on[1] << 1 | te.dof_on[2] << 2);
                if (on != 7 && mc.has_transform) continue; // some directions of a turned node: left out of the coarse mesh
                std::vector<CTerm> merged;
                if (on != 7) // its other directions stay its own
                    for (CTerm t : fine_to_cq[te.slave]) { t.dirs &= (uint8_t)~on; if (t.dirs) add_merged(merged, t); }
                const size_t own = merged.size();
                for (int a = 0; a < te.n_master; a++)
                    for (CTerm t : fine_to_cq[te.master[a]]) { t.w *= te.w[a]; t.dirs &= on; if (t.dirs) add_merged(merged, t); }
                if (merged.size() == own) continue;
                fine_to_cq[te.slave] = std::move(merged);
                const int cn = f2c[te.slave];
                if (cn < 0 || mc.qn[cn] < 0) continue;
                for (int d = 0; d < 3; d++) {
                    if (!te.dof_on[d]) continue;
                    const int row = 3 * mc.qn[cn] + d;
                    fixed_c[(size_t)row] = 1;
                    if (mc.has_transform) continue;
                    if (tie_ptr.empty()) tie_ptr.push_back(0);
                    tie_dof.push_back(row);
                    for (const auto &t : fine_to_cq[te.slave]) {
                        if (!(t.dirs >> d & 1)) continue;
                        if (!t.rot) { tie_col.push_back(3 * t.q + d); tie_w.push_back(t.w); continue; }
                        double W[9];
                        cross_mat(mc.slaves[t.sl].r, W);
                        for (int i = 0; i < 3; i++) if (W[3 * d + i] != 0.0) { tie_col.push_back(3 * t.q + i); tie_w.push_back(t.w * W[3 * d + i]); }
                    }
                    tie_ptr.push_back((int)tie_col.size());
                }
            }
        }
    }

    // Between two meshes that do not match, the middle nodes of a glued face follow the other side, not the ends of their own
    // edges. The linear shapes of the coarse mesh know nothing of that bend, which is dear where the glued side is the stiff
    // one: those elements bring the exact product P' K P of all ten nodes.
    std::vector<int> bent((size_t)E, -1);
    int n_bent = 0;
    if (tie.active) {
        for (int k = 0; k < N; k++) { // the middle of an edge with a tied end: half of what the end follows
            const int qf = m.qn[k];
            if (f2c[k] >= 0 || tie.node_entry[(size_t)k] >= 0 || qf < 0 || co.c1[qf] < 0 || co.c2[qf] < 0) continue;
            const int a = c2f[co.c1[qf]], b = c2f[co.c2[qf]];
            if (a < 0 || b < 0 || (tie.node_entry[(size_t)a] < 0 && tie.node_entry[(size_t)b] < 0)) continue;
            std::vector<CTerm> merged;
            for (int c : {a, b}) for (CTerm t : fine_to_cq[(size_t)c]) { t.w *= 0.5; add_merged(merged, t); }
            fine_to_cq[(size_t)k] = std::move(merged);
        }
        for (int e = 0; e < E; e++)
            for (int a = 4; a < 10; a++)
                if (tie.node_entry[(size_t)m.tets[10 * (size_t)e + a]] >= 0) { bent[(size_t)e] = n_bent++; break; }
    }

    // A middle node that is held while an end of its edge is free: the fine mesh cannot follow the linear shape there. A coarse
    // stiffness that does not know it is far too soft for that shape and sends it back thousands of times too large.
    std::vector<char> held_mid; // of a fine q-node: its held directions
    for (int q = 0; q < m.nq_nodes; q++) {
        if (co.c1[q] < 0 || co.c2[q] < 0 || (tie.active && tie.node_entry[(size_t)m.keep[q]] >= 0)) continue;
        const int a = mc.qn[co.c1[q]], b = mc.qn[co.c2[q]];
        char on = 0, open = 0;
        for (int d = 0; d < 3; d++) {
            if (!step_fixed[3 * (size_t)q + (size_t)d]) continue;
            on |= (char)(1 << d);
            if (a < 0 || b < 0 || !mc.fixed[3 * (size_t)a + (size_t)d] || !mc.fixed[3 * (size_t)b + (size_t)d]) open = 1;
        }
        if (!open) continue;
        if (held_mid.empty()) held_mid.assign((size_t)m.nq_nodes, 0);
        held_mid[(size_t)q] = on;
    }
    if (!held_mid.empty())
        for (int e = 0; e < E; e++)
            for (int a = 4; a < 10 && bent[(size_t)e] < 0; a++) {
                const int q = m.qn[m.tets[10 * (size_t)e + a]];
                if (q >= 0 && held_mid[(size_t)q]) bent[(size_t)e] = n_bent++;
            }

    // Build per-element unique coarse q-node list & adjacency
    std::vector<int> eptr((size_t)E + 1, 0);
    std::vector<int> elist;
    const bool fast_c = !need_general_terms;
    if (fast_c) {
        elist.resize(4 * (size_t)E);
        for (int e = 0; e < E; e++) {
            eptr[e + 1] = 4 * (e + 1);
            for (int a = 0; a < 4; a++) elist[4 * (size_t)e + a] = mc.qn[mc.tets[4 * (size_t)e + a]];
        }
    } else {
        std::vector<int> qs;
        for (int e = 0; e < E; e++) {
            qs.clear();
            for (int a = 0; a < (bent[(size_t)e] >= 0 ? 10 : 4); a++)
                for (const auto &t : fine_to_cq[m.tets[10 * (size_t)e + a]])
                    if (std::find(qs.begin(), qs.end(), t.q) == qs.end()) qs.push_back(t.q);
            elist.insert(elist.end(), qs.begin(), qs.end());
            eptr[e + 1] = (int)elist.size();
        }
    }
    std::vector<std::vector<float>> bent_k((size_t)n_bent); // the stiffness of those elements on the nodes in elist
    if (n_bent > 0) {
#pragma omp parallel for schedule(dynamic, 256)
        for (int e = 0; e < E; e++) {
            if (bent[(size_t)e] < 0) continue;
            const int k = 3 * (eptr[e + 1] - eptr[e]), *q = &elist[(size_t)eptr[e]];
            Eigen::Matrix<double, 30, Eigen::Dynamic, Eigen::RowMajor> G = Eigen::Matrix<double, 30, Eigen::Dynamic, Eigen::RowMajor>::Zero(30, k);
            if (fast_c)
                for (int a = 0; a < 10; a++) {
                    const int qf = m.qn[m.tets[10 * (size_t)e + a]];
                    for (int b = 0; b < 4; b++) {
                        const int cb = mc.tets[4 * (size_t)e + b];
                        const double w = a < 4 ? (a == b ? 1.0 : 0.0) : (co.c1[qf] == cb || co.c2[qf] == cb) ? 0.5 : 0.0;
                        for (int d = 0; d < 3; d++) G(3 * a + d, 3 * b + d) = w;
                    }
                }
            else for (int a = 0; a < 10; a++)
                for (const auto &t : fine_to_cq[m.tets[10 * (size_t)e + a]]) {
                    Eigen::Matrix<double, 3, 3, Eigen::RowMajor> D = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>::Identity();
                    if (t.rot) cross_mat(mc.slaves[t.sl].r, D.data());
                    for (int d = 0; d < 3; d++) D.row(d) *= (t.dirs >> d & 1) ? t.w : 0.0;
                    if (mc.has_transform) D = (D * Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(&mc.node_Q[9 * (size_t)t.q]).transpose()).eval();
                    G.block<3, 3>(3 * a, 3 * (int)(std::find(q, q + k / 3, t.q) - q)) += D;
                }
            if (!held_mid.empty())
                for (int a = 4; a < 10; a++) {
                    const int qf = m.qn[m.tets[10 * (size_t)e + a]];
                    const int on = qf >= 0 ? held_mid[(size_t)qf] : 0;
                    if (!on) continue;
                    Eigen::Matrix3d H = Eigen::Matrix3d::Zero(); // what is left of a movement of this node
                    for (int d = 0; d < 3; d++) H(d, d) = (on >> d & 1) ? 0.0 : 1.0;
                    if (m.has_transform) {
                        const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> Q(&m.node_Q[9 * (size_t)qf]);
                        H = (Q.transpose() * H * Q).eval();
                    }
                    G.middleRows<3>(3 * a) = (H * G.middleRows<3>(3 * a)).eval();
                }
            double ke[900], lam, mu;
            m.elem_lame(e, lam, mu);
            fs_tet10_ke(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, ke);
            const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> S = G.transpose() * Eigen::Map<const Eigen::Matrix<double, 30, 30, Eigen::RowMajor>>(ke) * G;
            bent_k[(size_t)bent[(size_t)e]].assign(S.data(), S.data() + (size_t)k * (size_t)k);
        }
    }

    // Extra spring pairs on coarse level
    std::vector<std::vector<int>> spr_adj;
    if (spr.active) {
        spr_adj.resize((size_t)nqn);
        for (const auto &sp : spr.items) {
            std::vector<int> qs;
            for (const auto &t : fine_to_cq[sp.n1]) qs.push_back(t.q);
            if (sp.n2 >= 0) for (const auto &t : fine_to_cq[sp.n2]) qs.push_back(t.q);
            for (int a : qs) for (int b : qs) spr_adj[a].push_back(b);
        }
    }

    // Build q-node -> incident elements CSR
    std::vector<int> iptr((size_t)nqn + 1, 0);
    for (int v : elist) iptr[(size_t)v + 1]++;
    for (int p = 0; p < nqn; p++) iptr[(size_t)p + 1] += iptr[p];
    std::vector<int> ielem(elist.size()), fill(iptr.begin(), iptr.end() - 1);
    for (int e = 0; e < E; e++)
        for (int k = eptr[e]; k < eptr[e + 1]; k++) ielem[fill[elist[k]]++] = e;

    // Coarse gradients from m.jinv / m.wdet: the exact Galerkin K_c and M_c, on curved elements too
    std::vector<char> elem_aff((size_t)E, 0);
    std::vector<double> grad_aff(13 * (size_t)E, 0.0);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++) {
        const double *ji = &m.jinv[36 * (size_t)e], *wd = &m.wdet[4 * (size_t)e];
        if (Tet10Spread(ji, wd).straight(1e-6)) {
            elem_aff[e] = 1;
            double *g = &grad_aff[13 * (size_t)e];
            g[0] = -(ji[0] + ji[3] + ji[6]); g[1] = -(ji[1] + ji[4] + ji[7]); g[2] = -(ji[2] + ji[5] + ji[8]);
            for (int k = 0; k < 9; k++) g[3 + k] = ji[k];
            g[12] = 4.0 * wd[0]; // total volume V
        }
    }

    // Pass 1: count block neighbors per coarse q-node
    std::vector<long long> nptr((size_t)nqn + 1, 0);
#pragma omp parallel
    {
        std::vector<int> stamp((size_t)nqn, -1);
#pragma omp for schedule(dynamic, 256)
        for (int p = 0; p < nqn; p++) {
            int cnt = 1;
            stamp[p] = p;
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                for (int z = eptr[e]; z < eptr[e + 1]; z++) {
                    const int q = elist[z];
                    if (stamp[q] != p) { stamp[q] = p; cnt++; }
                }
            }
            if (!spr_adj.empty()) {
                for (int q : spr_adj[p]) if (stamp[q] != p) { stamp[q] = p; cnt++; }
            }
            nptr[(size_t)p + 1] = cnt;
        }
    }
    for (int p = 0; p < nqn; p++) nptr[(size_t)p + 1] += nptr[p];
    const long long nz = 9 * nptr[nqn];
    if (nz > 2000000000LL) fail("the model is too large for natural frequencies: use a coarser mesh");

    Kc.n = Mc.n = 3 * nqn;
    Kc.ptr.resize((size_t)Kc.n + 1);
    Kc.col.resize((size_t)nz);
    Kc.val.resize((size_t)nz);
    Kc.ptr[Kc.n] = (int)nz;
    Mc.ptr.resize((size_t)Mc.n + 1);
    Mc.col.resize((size_t)nz);
    Mc.val.resize((size_t)nz);
    Mc.ptr[Mc.n] = (int)nz;

    Vec dg_k((size_t)Kc.n, 0.0), dg_m((size_t)Mc.n, 0.0);

    // Pass 2: assemble BOTH Kc and Mc simultaneously!

#pragma omp parallel
    {
        std::vector<int> slot((size_t)nqn, -1), row;
        row.reserve(64);
        double ke12[144], me12[144], blk[9], m4[16];
#pragma omp for schedule(dynamic, 256)
        for (int p = 0; p < nqn; p++) {
            row.clear();
            row.push_back(p);
            slot[p] = 0;
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                for (int z = eptr[e]; z < eptr[e + 1]; z++) {
                    const int q = elist[z];
                    if (slot[q] < 0) { slot[q] = 0; row.push_back(q); }
                }
            }
            if (!spr_adj.empty()) {
                for (int q : spr_adj[p]) if (slot[q] < 0) { slot[q] = 0; row.push_back(q); }
            }
            std::sort(row.begin(), row.end());
            const int len = (int)row.size();
            const long long base0 = 9 * nptr[p];
            for (int k = 0; k < len; k++) slot[row[k]] = k;
            for (int i = 0; i < 3; i++) {
                const int base = (int)base0 + i * 3 * len;
                Kc.ptr[3 * p + i] = Mc.ptr[3 * p + i] = base;
                int *ck = &Kc.col[(size_t)base], *cm = &Mc.col[(size_t)base];
                for (int k = 0; k < len; k++) {
                    const int c3 = 3 * row[k];
                    ck[3 * k] = cm[3 * k] = c3;
                    ck[3 * k + 1] = cm[3 * k + 1] = c3 + 1;
                    ck[3 * k + 2] = cm[3 * k + 2] = c3 + 2;
                }
            }
            double *k0 = &Kc.val[(size_t)base0], *k1 = k0 + 3 * len, *k2 = k1 + 3 * len;
            double *m0 = &Mc.val[(size_t)base0], *m1 = m0 + 3 * len, *m2 = m1 + 3 * len;
            std::fill(k0, k0 + 9 * len, 0.0);
            std::fill(m0, m0 + 9 * len, 0.0);

            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                double elam, emu;
                m.elem_lame(e, elam, emu);
                const double erho = m.elem_rho(e);
                const double *wd = &m.wdet[4 * (size_t)e];
                fs_tet4_me4(wd, erho, m4);

                if (fast_c) {
                    const int *t = &mc.tets[4 * (size_t)e];
                    int a = 0;
                    for (; a < 4; a++) if (mc.qn[t[a]] == p) break;
                    if (a >= 4) continue;
                    int kbs[4];
                    for (int b = 0; b < 4; b++) kbs[b] = 3 * slot[mc.qn[t[b]]];
                    // Mass
                    for (int b = 0; b < 4; b++) {
                        const int kb = kbs[b];
                        const double mv = m4[4 * a + b];
                        m0[kb] += mv; m1[kb + 1] += mv; m2[kb + 2] += mv;
                    }
                    // Stiffness
                    if (bent[(size_t)e] >= 0) {
                        const float *S = bent_k[(size_t)bent[(size_t)e]].data() + 36 * (size_t)a;
                        for (int b = 0; b < 4; b++)
                            for (int j = 0; j < 3; j++) {
                                k0[kbs[b] + j] += S[3 * b + j]; k1[kbs[b] + j] += S[12 + 3 * b + j]; k2[kbs[b] + j] += S[24 + 3 * b + j];
                            }
                    } else {
                        const double *ji_e = &m.jinv[36 * (size_t)e];
                        for (int gp = 0, ngp = elem_aff[e] ? 1 : 4; gp < ngp; gp++) {
                            double gq[12], vol = wd[gp];
                            const double *g = gq;
                            if (elem_aff[e]) {
                                g = &grad_aff[13 * (size_t)e];
                                vol = g[12];
                            } else {
                                const double *jg = ji_e + 9 * gp;
                                gq[0] = -(jg[0] + jg[3] + jg[6]); gq[1] = -(jg[1] + jg[4] + jg[7]); gq[2] = -(jg[2] + jg[5] + jg[8]);
                                for (int z = 0; z < 9; z++) gq[3 + z] = jg[z];
                            }
                            const double *ga = g + 3 * a;
                            for (int b = 0; b < 4; b++) tet4_add_ke(ga, g + 3 * b, elam, emu, vol, kbs[b], k0, k1, k2);
                        }
                    }
                } else {
                    std::memset(ke12, 0, sizeof ke12);
                    std::memset(me12, 0, sizeof me12);
                    for (int a = 0; a < 4; a++)
                        for (int b = 0; b < 4; b++) {
                            const double mv = m4[4 * a + b];
                            me12[12 * (3 * a + 0) + 3 * b + 0] = mv;
                            me12[12 * (3 * a + 1) + 3 * b + 1] = mv;
                            me12[12 * (3 * a + 2) + 3 * b + 2] = mv;
                        }
                    const int ngp = elem_aff[e] ? 1 : 4;
                    const double *ji_e = &m.jinv[36 * (size_t)e];
                    for (int gp = 0; gp < ngp; gp++) {
                        double g[12], vol;
                        if (elem_aff[e]) {
                            std::memcpy(g, &grad_aff[13 * (size_t)e], 12 * sizeof(double));
                            vol = grad_aff[13 * (size_t)e + 12];
                        } else {
                            const double *jg = ji_e + 9 * gp;
                            g[0] = -(jg[0] + jg[3] + jg[6]); g[1] = -(jg[1] + jg[4] + jg[7]); g[2] = -(jg[2] + jg[5] + jg[8]);
                            for (int z = 0; z < 9; z++) g[3 + z] = jg[z];
                            vol = wd[gp];
                        }
                        for (int a = 0; a < 4; a++) {
                            const double *ga = g + 3 * a;
                            for (int b = 0; b < 4; b++) {
                                const double *gb = g + 3 * b;
                                const double dd = emu * (ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]);
                                for (int i = 0; i < 3; i++)
                                    for (int j = 0; j < 3; j++) {
                                        double v = elam * ga[i] * gb[j] + emu * ga[j] * gb[i];
                                        if (i == j) v += dd;
                                        ke12[12 * (3 * a + i) + 3 * b + j] += vol * v;
                                    }
                            }
                        }
                    }
                    if (bent[(size_t)e] >= 0) {
                        const int cnt = eptr[e + 1] - eptr[e], *q = &elist[(size_t)eptr[e]];
                        const float *S = bent_k[(size_t)bent[(size_t)e]].data() + (size_t)(std::find(q, q + cnt, p) - q) * 9 * (size_t)cnt;
                        for (int b = 0; b < cnt; b++)
                            for (int j = 0; j < 3; j++) {
                                const int at = 3 * slot[q[b]] + j;
                                k0[at] += S[3 * b + j]; k1[at] += S[3 * cnt + 3 * b + j]; k2[at] += S[6 * cnt + 3 * b + j];
                            }
                    }
                    const int *t10 = &m.tets[10 * (size_t)e];
                    for (int a = 0; a < 4; a++) {
                        const auto &ta_list = fine_to_cq[t10[a]];
                        for (const auto &ta : ta_list) {
                            if (ta.q != p) continue;
                            for (int b = 0; b < 4; b++) {
                                const auto &tb_list = fine_to_cq[t10[b]];
                                for (const auto &tb : tb_list) {
                                    const int kb = 3 * slot[tb.q];
                                    if (bent[(size_t)e] >= 0) std::fill(blk, blk + 9, 0.0);
                                    else term_block(ke12, a, ta, b, tb, blk);
                                    k0[kb] += blk[0]; k0[kb + 1] += blk[1]; k0[kb + 2] += blk[2];
                                    k1[kb] += blk[3]; k1[kb + 1] += blk[4]; k1[kb + 2] += blk[5];
                                    k2[kb] += blk[6]; k2[kb + 1] += blk[7]; k2[kb + 2] += blk[8];
                                    term_block(me12, a, ta, b, tb, blk);
                                    m0[kb] += blk[0]; m0[kb + 1] += blk[1]; m0[kb + 2] += blk[2];
                                    m1[kb] += blk[3]; m1[kb + 1] += blk[4]; m1[kb + 2] += blk[5];
                                    m2[kb] += blk[6]; m2[kb + 1] += blk[7]; m2[kb + 2] += blk[8];
                                }
                            }
                        }
                    }
                }
            }
            const int dk = 3 * slot[p];
            dg_k[3 * p] = k0[dk]; dg_k[3 * p + 1] = k1[dk + 1]; dg_k[3 * p + 2] = k2[dk + 2];
            dg_m[3 * p] = m0[dk]; dg_m[3 * p + 1] = m1[dk + 1]; dg_m[3 * p + 2] = m2[dk + 2];
            for (int q : row) slot[q] = -1;
        }
    }

    // Add linear springs into Kc (serial; few springs)
    if (spr.active) {
        auto add_3x3 = [&](int qa, int qb, const double blk[9]) {
            for (int i = 0; i < 3; i++) {
                const int r = 3 * qa + i;
                const int p0 = Kc.ptr[r], p1 = Kc.ptr[r + 1];
                const int c0 = 3 * qb;
                const int *it = std::lower_bound(&Kc.col[p0], &Kc.col[p1], c0);
                if (it != &Kc.col[p1] && *it == c0) {
                    const int pos = (int)(it - Kc.col.data());
                    Kc.val[pos + 0] += blk[3 * i + 0];
                    Kc.val[pos + 1] += blk[3 * i + 1];
                    Kc.val[pos + 2] += blk[3 * i + 2];
                    if (qa == qb) dg_k[r] += blk[3 * i + i];
                }
            }
        };
        for (const auto &sp : spr.items) {
            double ks[144] = {0}; // the 6x6 block for (n1, n2), with the row length 12 of term_block
            if (sp.type == Deck::SpringType::Spring1) {
                ks[12 * sp.d1 + sp.d1] = sp.k;
            } else if (sp.type == Deck::SpringType::Spring2) {
                ks[12 * sp.d1 + sp.d1] += sp.k;
                ks[12 * sp.d1 + (3 + sp.d2)] -= sp.k;
                ks[12 * (3 + sp.d2) + sp.d1] -= sp.k;
                ks[12 * (3 + sp.d2) + (3 + sp.d2)] += sp.k;
            } else {
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        const double v = sp.k * sp.n0[i] * sp.n0[j];
                        ks[12 * i + j] += v;
                        ks[12 * i + (3 + j)] -= v;
                        ks[12 * (3 + i) + j] -= v;
                        ks[12 * (3 + i) + (3 + j)] += v;
                    }
            }
            const int nend = (sp.type == Deck::SpringType::Spring1) ? 1 : 2;
            const int end_nd[2] = {sp.n1, sp.n2};
            double blk[9];
            for (int a = 0; a < nend; a++) {
                for (const auto &ta : fine_to_cq[end_nd[a]]) {
                    for (int b = 0; b < nend; b++) {
                        for (const auto &tb : fine_to_cq[end_nd[b]]) {
                            term_block(ks, a, ta, b, tb, blk);
                            add_3x3(ta.q, tb.q, blk);
                        }
                    }
                }
            }
        }
    }

    // Apply fixed/tie/zero-diag rows on Kc (scaled identity) and Mc (zero)
    double mean = 0.0;
    int nfree = 0;
    for (int r = 0; r < Kc.n; r++) {
        if (!fixed_c[r] && (dg_k[r] > 0.0 || dg_m[r] > 0.0)) { mean += dg_k[r]; nfree++; }
        else fixed_c[r] = 1;
    }
    kc_mean = (nfree > 0 && mean > 0.0) ? (mean / nfree) : 1.0;
    mc.fixed = fixed_c;
#pragma omp parallel for schedule(static) if (Kc.n > FS_PAR_MIN)
    for (int r = 0; r < Kc.n; r++) {
        if (fixed_c[r]) {
            for (int k = Kc.ptr[r]; k < Kc.ptr[r + 1]; k++) {
                Kc.val[k] = (Kc.col[k] == r) ? kc_mean : 0.0;
                Mc.val[k] = 0.0;
            }
        } else {
            for (int k = Kc.ptr[r]; k < Kc.ptr[r + 1]; k++) {
                if (fixed_c[Kc.col[k]]) { Kc.val[k] = 0.0; Mc.val[k] = 0.0; }
            }
        }
    }
}

void CoarseModalData::term_block(const double *ke12, int a, const CTerm &ta, int b, const CTerm &tb, double blk[9]) const
{
    const Model &mc = co.mc;
    const double w = ta.w * tb.w;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) blk[3 * i + j] = (ta.dirs >> i & tb.dirs >> j & 1) ? w * ke12[12 * (3 * a + i) + 3 * b + j] : 0.0;
    double W[9], tmp[9];
    if (ta.rot) {
        cross_mat(mc.slaves[ta.sl].r, W);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) tmp[3 * i + j] = W[i] * blk[j] + W[3 + i] * blk[3 + j] + W[6 + i] * blk[6 + j];
        std::memcpy(blk, tmp, 9 * sizeof(double));
    }
    if (tb.rot) {
        cross_mat(mc.slaves[tb.sl].r, W);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) tmp[3 * i + j] = blk[3 * i] * W[j] + blk[3 * i + 1] * W[3 + j] + blk[3 * i + 2] * W[6 + j];
        std::memcpy(blk, tmp, 9 * sizeof(double));
    }
    if (mc.has_transform) {
        // Q_a^T * blk * Q_b
        const double *Qa = &mc.node_Q[9 * (size_t)ta.q];
        const double *Qb = &mc.node_Q[9 * (size_t)tb.q];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                tmp[3 * i + j] = Qa[3 * i + 0] * blk[0 + j] + Qa[3 * i + 1] * blk[3 + j] + Qa[3 * i + 2] * blk[6 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                blk[3 * i + j] = tmp[3 * i + 0] * Qb[3 * j + 0] + tmp[3 * i + 1] * Qb[3 * j + 1] + tmp[3 * i + 2] * Qb[3 * j + 2];
    }
}

void CoarseModalData::add_preload(const ModalFineOp &fine)
{
    const Model &m = fine.m, &mc = co.mc;
    const int nqn = mc.nq_nodes, nt = std::max(1, omp_get_max_threads());
#pragma omp parallel for schedule(static, 1)
    for (int t = 0; t < nt; t++) { // each thread fills its own rows
        const int lo = (int)((long long)nqn * t / nt), hi = (int)((long long)nqn * (t + 1) / nt);
        std::vector<CTerm> own[4];
        const std::vector<CTerm> *at[4];
        double K[144], ub[30], blk[9];
        for (int e = 0; e < m.n_elems; e++) {
            bool mine = false;
            for (int a = 0; a < 4; a++) {
                if (fine_to_cq.empty()) {
                    own[a].assign(1, CTerm{mc.qn[mc.tets[4 * (size_t)e + (size_t)a]], 1.0, false, -1});
                    at[a] = &own[a];
                } else {
                    at[a] = &fine_to_cq[(size_t)m.tets[10 * (size_t)e + (size_t)a]];
                }
                for (const CTerm &x : *at[a]) mine = mine || (x.q >= lo && x.q < hi);
            }
            if (!mine) continue;
            double lam, mu;
            m.elem_lame(e, lam, mu);
            const double *T = fine.preload_of(e, ub);
            std::fill(K, K + 144, 0.0);
            fs_tet4_pre_add_ke(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, ub, T, K);
            for (int a = 0; a < 4; a++)
                for (const CTerm &ta : *at[a]) {
                    if (ta.q < lo || ta.q >= hi) continue;
                    for (int b = 0; b < 4; b++)
                        for (const CTerm &tb : *at[b]) {
                            term_block(K, a, ta, b, tb, blk);
                            for (int i = 0; i < 3; i++) {
                                const int r = 3 * ta.q + i, p1 = Kc.ptr[r + 1];
                                if (fixed_c[(size_t)r]) continue;
                                const int k = (int)(std::lower_bound(Kc.col.begin() + Kc.ptr[r], Kc.col.begin() + p1, 3 * tb.q) - Kc.col.begin());
                                for (int j = 0; j < 3; j++)
                                    if (!fixed_c[(size_t)(3 * tb.q + j)]) Kc.val[(size_t)(k + j)] += blk[3 * i + j];
                            }
                        }
                }
        }
    }
}

void CoarseModalData::csr_apply_block(const Csr &A, const Eigen::MatrixXd &B, Eigen::MatrixXd &Y)
{
    const int n = A.n, k = (int)B.cols();
    Y.resize(n, k);
    if (k == 0) return;
    const int *ptr = A.ptr.data(), *col = A.col.data();
    const double *val = A.val.data();
    const bool spin = fsspin::threads() > 1 && n >= 2048;
    auto work = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (int c0 = 0; c0 < k; c0 += 8) {
            const int bs = std::min(8, k - c0);
            const double *xs[8];
            double *ys[8];
            for (int v = 0; v < bs; v++) { xs[v] = B.col(c0 + v).data(); ys[v] = Y.col(c0 + v).data(); }
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int j = ptr[i]; j < ptr[i + 1]; j++) {
                    const int cj = col[j];
                    const double aij = val[j];
                    for (int v = 0; v < bs; v++) s[v] += aij * xs[v][cj];
                }
                for (int v = 0; v < bs; v++) ys[v][i] = s[v];
            }
        }
    };
    if (spin) fsspin::prange(n, work);
    else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN / 4)
        for (int i = 0; i < n; i++) work(i, i + 1);
    }
}

template <typename MatOut>
void CoarseModalData::prolong_block(const Eigen::MatrixXd &Xc_in, const std::vector<int> &fix_fine, MatOut &Xf) const
{
    Eigen::MatrixXd filled;
    if (!tie_dof.empty()) { filled = Xc_in; for (int c = 0; c < (int)filled.cols(); c++) fill_tied(filled.col(c).data()); }
    const Eigen::MatrixXd &Xc = tie_dof.empty() ? Xc_in : filled;
    const int nf_nodes = (int)co.c1.size(), nf = 3 * nf_nodes, k = (int)Xc.cols();
    Xf.resize(nf, k);
    if (k == 0) return;
    if (is_direct_transfer()) {
        const int *p1 = co.c1.data(), *p2 = co.c2.data();
        const bool spin = fsspin::threads() > 1 && nf_nodes >= 2048;
        auto work = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (int c0 = 0; c0 < k; c0 += 8) {
                const int bs = std::min(8, k - c0);
                const double *cs[8];
                double *fs[8];
                for (int v = 0; v < bs; v++) { cs[v] = Xc.col(c0 + v).data(); fs[v] = mat_col(Xf, c0 + v); }
                for (std::ptrdiff_t p = lo; p < hi; p++) {
                    const int i1 = p1[p], i2 = p2[p];
                    if (i1 < 0) {
                        for (int v = 0; v < bs; v++) {
                            double *o = fs[v] + 3 * (size_t)p;
                            o[0] = o[1] = o[2] = 0.0;
                        }
                    } else if (i2 < 0) {
                        for (int v = 0; v < bs; v++) {
                            const double *a = cs[v] + 3 * (size_t)i1;
                            double *o = fs[v] + 3 * (size_t)p;
                            o[0] = a[0]; o[1] = a[1]; o[2] = a[2];
                        }
                    } else {
                        for (int v = 0; v < bs; v++) {
                            const double *a = cs[v] + 3 * (size_t)i1;
                            const double *b = cs[v] + 3 * (size_t)i2;
                            double *o = fs[v] + 3 * (size_t)p;
                            o[0] = 0.5 * (a[0] + b[0]);
                            o[1] = 0.5 * (a[1] + b[1]);
                            o[2] = 0.5 * (a[2] + b[2]);
                        }
                    }
                }
            }
        };
        if (spin) fsspin::prange(nf_nodes, work);
        else work(0, nf_nodes);
        for (int c = 0; c < k; c++) {
            double *fp = mat_col(Xf, c);
            for (int i : fix_fine) fp[i] = 0.0;
        }
        return;
    }
    Vec vc((size_t)Xc.rows()), vf((size_t)nf);
    for (int c = 0; c < k; c++) {
        std::memcpy(vc.data(), Xc.col(c).data(), (size_t)Xc.rows() * sizeof(double));
        co.prolong(vc, vf);
        for (int i : fix_fine) vf[i] = 0.0;
        std::memcpy(mat_col(Xf, c), vf.data(), (size_t)nf * sizeof(double));
    }
}

void CoarseModalData::restrict_block(const Eigen::MatrixXd &Rf, Eigen::MatrixXd &Rc) const
{
    const int nc_nodes = co.mc.n_nodes, nc = co.mc.nq(), k = (int)Rf.cols();
    Rc.resize(nc, k);
    if (k == 0) return;
    if (is_direct_transfer()) {
        const int *rp = co.rptr.data(), *rc = co.rcol.data();
        const double *w = co.rw.data();
        const char *fc = fixed_c.data();
        const bool tied = !tie_dof.empty(); // what is held is zeroed after the tied corners have handed on their share
        const bool spin = fsspin::threads() > 1 && nc_nodes >= 1024;
        auto work = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (int c0 = 0; c0 < k; c0 += 8) {
                const int bs = std::min(8, k - c0);
                const double *rfs[8];
                double *rcs[8];
                for (int v = 0; v < bs; v++) { rfs[v] = Rf.col(c0 + v).data(); rcs[v] = Rc.col(c0 + v).data(); }
                for (std::ptrdiff_t cn = lo; cn < hi; cn++) {
                    double s0[8] = {0}, s1[8] = {0}, s2[8] = {0};
                    for (int z = rp[cn]; z < rp[cn + 1]; z++) {
                        const size_t fp3 = 3 * (size_t)rc[z];
                        const double wz = w[z];
                        for (int v = 0; v < bs; v++) {
                            const double *r = rfs[v] + fp3;
                            s0[v] += wz * r[0]; s1[v] += wz * r[1]; s2[v] += wz * r[2];
                        }
                    }
                    const size_t c3 = 3 * (size_t)cn;
                    const bool f0 = !tied && fc[c3 + 0] != 0, f1 = !tied && fc[c3 + 1] != 0, f2 = !tied && fc[c3 + 2] != 0;
                    for (int v = 0; v < bs; v++) {
                        double *o = rcs[v] + c3;
                        o[0] = f0 ? 0.0 : s0[v];
                        o[1] = f1 ? 0.0 : s1[v];
                        o[2] = f2 ? 0.0 : s2[v];
                    }
                }
            }
        };
        if (spin) fsspin::prange(nc_nodes, work);
        else work(0, nc_nodes);
        if (tied) fold_tied(Rc);
        return;
    }
    Vec vf((size_t)Rf.rows()), vc((size_t)nc);
    for (int c = 0; c < k; c++) {
        std::memcpy(vf.data(), Rf.col(c).data(), (size_t)Rf.rows() * sizeof(double));
        co.restrict_to(vf, vc);
        if (tie_dof.empty()) for (int i = 0; i < nc; i++) if (fixed_c[i]) vc[i] = 0.0;
        std::memcpy(Rc.col(c).data(), vc.data(), (size_t)nc * sizeof(double));
    }
    if (!tie_dof.empty()) fold_tied(Rc);
}

template void CoarseModalData::prolong_block(const Eigen::MatrixXd &, const std::vector<int> &, AlignedMat &) const;
template void CoarseModalData::prolong_block(const Eigen::MatrixXd &, const std::vector<int> &, Eigen::MatrixXd &) const;

} // namespace modal_parts
} // namespace fs
