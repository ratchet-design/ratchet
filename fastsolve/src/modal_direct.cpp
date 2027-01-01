// The modal solver without its iteration: first shapes from the coarse mesh, dense and factored ways, parts under a load, sums at the end.
#include "modal_parts.hpp"

namespace fs {
namespace modal_parts {

// ---------------------------------------------------------------- Products of the coarse matrices with a block of vectors
// The block is stored row by row while a matrix works on it: one entry of the matrix then meets whole registers.
typedef double fs_c4 __attribute__((vector_size(32)));
static inline fs_c4 c4_load(const double *p) { fs_c4 v; std::memcpy(&v, p, 32); return v; }
static inline void c4_store(double *p, fs_c4 v) { std::memcpy(p, &v, 32); }

template <class F> static void coarse_slabs(int n, F f) // f(part, lo, hi)
{
    const int nt = fsspin::threads() > 1 && n >= 2048 ? fsspin::threads() : 1;
    auto part = [&](int t) { f(t, (int)((long long)n * t / nt), (int)((long long)n * (t + 1) / nt)); };
    if (nt > 1) fsspin::pfor(nt, part);
    else part(0);
}

// R = [A B] row by row, the row filled up with zeros to a multiple of 8; returns its length
static int coarse_rows(const Eigen::MatrixXd &A, const Eigen::MatrixXd *B, NoInitVec<double> &R)
{
    const int n = (int)A.rows(), ka = (int)A.cols(), k = ka + (B ? (int)B->cols() : 0), kp = (k + 7) & ~7;
    R.resize((size_t)n * (size_t)kp);
    coarse_slabs(n, [&](int, int lo, int hi) {
        for (int i0 = lo; i0 < hi; i0 += 64) {
            const int i1 = std::min(hi, i0 + 64);
            for (int c = 0; c < kp; c++) {
                const double *x = c < ka ? A.col(c).data() : c < k ? B->col(c - ka).data() : nullptr;
                double *r = R.data() + c;
                for (int i = i0; i < i1; i++) r[(size_t)i * (size_t)kp] = x ? x[i] : 0.0;
            }
        }
    });
    return kp;
}

// y = row i of A times X (kp values)
static inline void coarse_row(const Csr &A, int i, const double *X, int kp, double *y)
{
    const int *col = A.col.data(), p0 = A.ptr[(size_t)i], p1 = A.ptr[(size_t)i + 1];
    const double *val = A.val.data();
    int c = 0;
    for (; c + 16 <= kp; c += 16) {
        fs_c4 a = {}, b = {}, d = {}, e = {};
        for (int j = p0; j < p1; j++) {
            const double *x = X + (size_t)col[j] * (size_t)kp + c;
            const double v = val[j];
            a += v * c4_load(x); b += v * c4_load(x + 4); d += v * c4_load(x + 8); e += v * c4_load(x + 12);
        }
        c4_store(y + c, a); c4_store(y + c + 4, b); c4_store(y + c + 8, d); c4_store(y + c + 12, e);
    }
    for (; c < kp; c += 8) {
        fs_c4 a = {}, b = {};
        for (int j = p0; j < p1; j++) {
            const double *x = X + (size_t)col[j] * (size_t)kp + c;
            const double v = val[j];
            a += v * c4_load(x); b += v * c4_load(x + 4);
        }
        c4_store(y + c, a); c4_store(y + c + 4, b);
    }
}

// Y = A X
static void coarse_mul(const Csr &A, const Eigen::MatrixXd &X, Eigen::MatrixXd &Y)
{
    const int n = A.n, k = (int)X.cols();
    NoInitVec<double> R;
    const int kp = coarse_rows(X, nullptr, R);
    Y.resize(n, k);
    double *y = Y.data();
    coarse_slabs(n, [&](int, int lo, int hi) {
        std::vector<double> buf(64 * (size_t)kp);
        for (int i0 = lo; i0 < hi; i0 += 64) {
            const int i1 = std::min(hi, i0 + 64);
            for (int i = i0; i < i1; i++) coarse_row(A, i, R.data(), kp, &buf[(size_t)(i - i0) * (size_t)kp]);
            for (int c = 0; c < k; c++)
                for (int i = i0; i < i1; i++) y[(size_t)c * (size_t)n + (size_t)i] = buf[(size_t)(i - i0) * (size_t)kp + (size_t)c];
        }
    });
}

// GK = S'KS and GM = S'MS with S = [A B], in one pass and without storing K S or M S
static void coarse_gram(const Csr &K, const Csr &M, const Eigen::MatrixXd &A, const Eigen::MatrixXd &B, Eigen::MatrixXd &GK, Eigen::MatrixXd &GM)
{
    const int n = K.n, k = (int)(A.cols() + B.cols());
    NoInitVec<double> R;
    const int kp = coarse_rows(A, &B, R);
    const size_t g = (size_t)kp * (size_t)kp;
    std::vector<std::vector<double>> sum((size_t)std::max(1, fsspin::threads()));
    coarse_slabs(n, [&](int t, int lo, int hi) {
        std::vector<double> G(2 * g, 0.0), y(8 * (size_t)kp);
        for (int i0 = lo; i0 < hi; i0 += 4) { // four rows share a pass over the small matrices
            const int m = std::min(4, hi - i0);
            if (m < 4) std::fill(y.begin(), y.end(), 0.0);
            for (int i = 0; i < m; i++) {
                coarse_row(K, i0 + i, R.data(), kp, &y[(size_t)(i * kp)]);
                coarse_row(M, i0 + i, R.data(), kp, &y[(size_t)((4 + i) * kp)]);
            }
            const double *s = R.data() + (size_t)i0 * (size_t)kp;
            for (int h = 0; h < 2; h++) {
                const double *z = &y[(size_t)(4 * h * kp)];
                double *Gh = G.data() + (size_t)h * g;
                for (int a = 0; a < k; a++) {
                    double f[4] = {0, 0, 0, 0};
                    for (int i = 0; i < m; i++) f[i] = s[i * kp + a];
                    double *q = Gh + (size_t)a * (size_t)kp;
                    for (int c = 0; c < kp; c += 4)
                        c4_store(q + c, c4_load(q + c) + f[0] * c4_load(z + c) + f[1] * c4_load(z + kp + c) + f[2] * c4_load(z + 2 * kp + c) + f[3] * c4_load(z + 3 * kp + c));
                }
            }
        }
        sum[(size_t)t].swap(G);
    });
    Eigen::MatrixXd *out[2] = {&GK, &GM};
    for (int h = 0; h < 2; h++) {
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(k, k);
        for (const auto &v : sum)
            if (!v.empty())
                for (int a = 0; a < k; a++)
                    for (int c = 0; c < k; c++) G(a, c) += v[(size_t)h * g + (size_t)a * (size_t)kp + (size_t)c];
        *out[h] = 0.5 * (G + G.transpose());
    }
}

// ---------------------------------------------------------------- Coarse-grid eigen-init
// Solves coarse (Kc, Mc) for the lowest nb_init modes using sparse Cholesky multi-RHS shift-invert
// Block Krylov (when the factor is available) or coarse AMG-preconditioned LOBPCG.
bool coarse_eigen_init(const CoarseModalData &cm, const CoarseChol *chol,
                       const OrderedAmg *amg, double sigma_c, int nb_want,
                       Eigen::MatrixXd &Xc_out, std::vector<double> &lam_c_out, int more,
                       const std::function<bool(const Eigen::MatrixXd &, Eigen::MatrixXd &)> &elsewhere)
{
    const int nc = cm.Kc.n;
    int nfree_c = 0;
    for (int i = 0; i < nc; i++) if (!cm.fixed_c[i]) nfree_c++;
    if (nfree_c <= 0) return false;
    const int nb = std::min(nb_want, nfree_c);

    // Deterministic seeded initial block
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(nc, nb);
    for (int col = 0; col < nb; col++) {
        for (int i = 0; i < nc; i++) {
            if (cm.fixed_c[i]) continue;
            uint32_t h = (uint32_t)(i + 1) * 2654435761u ^ (uint32_t)(col + 1) * 2246822519u;
            h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
            Q(i, col) = ((double)(h & 0xFFFFu) / 32768.0) - 1.0;
        }
    }
    // Seed first 6 columns with coarse rigid-body modes for instant rigid/low-mode capture!
    if (nb >= 6) {
        Vec B = cm.co.mc.rigid_modes();
        for (int col = 0; col < 6; col++) {
            for (int i = 0; i < nc; i++) Q(i, col) = cm.fixed_c[i] ? 0.0 : B[6 * (size_t)i + (size_t)col];
        }
    }

    if (chol && chol->ok) {
        const bool laps = std::getenv("FS_MODAL_PROF") != nullptr;
        double t_solve = 0, t_m = 0, t_orth = 0, t_rr = 0, tl = now_s();
        auto lap = [&](double &to) { const double x = now_s(); to += x - tl; tl = x; };
        // Block Krylov space of (Kc + sigma Mc)^-1 Mc with two blocks. Only the first block is made orthonormal: the small
        // eigenproblem below takes the second one as it is. more: again so often, from the modes so far and one more solve of each.
        const int b = std::min(nfree_c, std::max(nb, 8));
        Eigen::MatrixXd W1(nc, b), W2, MW, C;
        W1.leftCols(nb) = Q;
        for (int col = nb; col < b; col++)
            for (int i = 0; i < nc; i++) {
                uint32_t h = (uint32_t)(i + 17) * 2654435761u ^ (uint32_t)(col + 31) * 2246822519u;
                W1(i, col) = cm.fixed_c[i] ? 0.0 : ((double)(h & 0xFFFFu) / 32768.0) - 1.0;
            }
        auto clean = [&](Eigen::MatrixXd &W) {
            for (int col = 0; col < (int)W.cols(); col++) {
                double *w = W.col(col).data();
                for (int i = 0; i < nc; i++) if (cm.fixed_c[i]) w[i] = 0.0;
            }
        };
        int solves = 0, away = 0;
        auto solve = [&](const Eigen::MatrixXd &B, Eigen::MatrixXd &W) {
            solves++;
            if (elsewhere && elsewhere(B, W)) { away++; return; }
            chol->solve_block(B, W);
            clean(W);
        };
        int kept = 0, ns = 0;
        for (int round = 0; round <= more; round++) {
            int k1 = 0;
            if (round > 0) W1 = Xc_out;
            coarse_mul(cm.Mc, W1, MW);
            lap(t_m);
            if (round > 0) k1 = (int)W1.cols(); // orthonormal as they are
            else {
                // Near a singular Kc the solve lifts the rigid parts by 1 / sigma: take them out of the other columns first
                if (sigma_c > 0.0 && svqb_m_ortho(W1, MW, nullptr) == 0) return false;
                lap(t_orth);
                solve(MW, W1);
                lap(t_solve);
                coarse_mul(cm.Mc, W1, MW);
                lap(t_m);
                k1 = svqb_m_ortho(W1, MW, nullptr);
                if (k1 == 0) return false;
                lap(t_orth);
            }
            solve(MW, W2);
            lap(t_solve);
            gemm_tn(MW, W2, C);
            gemm_nn(W1, C, W2, -1.0, 1.0);
            lap(t_orth);

            Eigen::MatrixXd GK, GM;
            coarse_gram(cm.Kc, cm.Mc, W1, W2, GK, GM);
            ns = (int)GM.cols();
            Eigen::VectorXd d(ns);
            for (int i = 0; i < ns; i++) d(i) = GM(i, i) > 0.0 ? 1.0 / std::sqrt(GM(i, i)) : 0.0;
            const Eigen::MatrixXd unit = d.asDiagonal() * GM * d.asDiagonal();
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> em(unit);
            if (em.info() != Eigen::Success) return round > 0;
            int drop = 0; // directions that the second block does not add
            while (drop < ns && em.eigenvalues()(drop) < 1e-9 * em.eigenvalues()(ns - 1)) drop++;
            kept = ns - drop;
            if (kept <= 0) return round > 0;
            const Eigen::MatrixXd T = d.asDiagonal() * em.eigenvectors().rightCols(kept) * em.eigenvalues().tail(kept).cwiseSqrt().cwiseInverse().asDiagonal();
            const Eigen::MatrixXd H = T.transpose() * GK * T;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Eigen::MatrixXd(0.5 * (H + H.transpose())));
            if (es.info() != Eigen::Success) return round > 0;

            const int nout = std::min(nb, kept);
            const Eigen::MatrixXd Y = T * es.eigenvectors().leftCols(nout);
            gemm_nn(W1, Eigen::MatrixXd(Y.topRows(k1)), Xc_out, 1.0, 0.0);
            gemm_nn(W2, Eigen::MatrixXd(Y.bottomRows(ns - k1)), Xc_out, 1.0, 1.0);
            lam_c_out.resize((size_t)nout);
            for (int i = 0; i < nout; i++) lam_c_out[(size_t)i] = es.eigenvalues()(i);
            lap(t_rr);
        }
        if (laps) std::fprintf(stderr, "  coarse modes: %d of %d directions, L %.1f M entries, %d of %d solves on the GPU, solve %.1f ms, M %.1f, orthogonal %.1f, Rayleigh-Ritz %.1f\n", kept, ns,
                               1e-6 * (double)(chol->is_f32 ? chol->L32.nnz() : chol->L64.nnz()), away, solves, 1e3 * t_solve, 1e3 * t_m, 1e3 * t_orth, 1e3 * t_rr);
        return true;
    }

    // Fallback: coarse AMG-preconditioned LOBPCG (for very large meshes where the factor is skipped)
    if (!amg || !amg->ok()) return false;
    Eigen::MatrixXd X = Q, KX, MX;
    CoarseModalData::csr_apply_block(cm.Kc, X, KX);
    CoarseModalData::csr_apply_block(cm.Mc, X, MX);
    int cur_nb = svqb_m_ortho(X, MX, &KX);
    if (cur_nb == 0) return false;
    {
        Eigen::MatrixXd H, Xn, KXn, MXn;
        gemm_tn(X, KX, H);
        H = 0.5 * (H + H.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
        Eigen::MatrixXd Ev = es.eigenvectors();
        gemm_nn(X, Ev, Xn, 1.0, 0.0); X.swap(Xn);
        gemm_nn(KX, Ev, KXn, 1.0, 0.0); KX.swap(KXn);
        gemm_nn(MX, Ev, MXn, 1.0, 0.0); MX.swap(MXn);
    }
    Eigen::MatrixXd P(nc, 0), KP(nc, 0), MP(nc, 0);
    Vec rv((size_t)nc), zv((size_t)nc);
    const int max_it = 18;
    for (int it = 0; it < max_it; it++) {
        Eigen::VectorXd lam = (X.array() * KX.array()).colwise().sum();
        Eigen::MatrixXd R = KX - MX * lam.asDiagonal();
        Eigen::MatrixXd W(nc, cur_nb);
        for (int c = 0; c < cur_nb; c++) {
            std::memcpy(rv.data(), R.col(c).data(), (size_t)nc * sizeof(double));
            amg->apply(rv, zv);
            for (int i = 0; i < nc; i++) if (cm.fixed_c[i]) zv[i] = 0.0;
            std::memcpy(W.col(c).data(), zv.data(), (size_t)nc * sizeof(double));
        }
        Eigen::MatrixXd KW, MW;
        int kw = 0;
        if (preproject_W_against_X(W, X, MX) > 0) {
            CoarseModalData::csr_apply_block(cm.Kc, W, KW);
            CoarseModalData::csr_apply_block(cm.Mc, W, MW);
            kw = svqb_m_ortho(W, MW, &KW, &X, &MX, &KX, 1e-8, 1e-8);
        }
        int kp = 0;
        if (P.cols() > 0) {
            kp = svqb_m_ortho(P, MP, &KP, &X, &MX, &KX, 1e-4, 1e-4,
                              kw > 0 ? &W : nullptr, kw > 0 ? &MW : nullptr, kw > 0 ? &KW : nullptr);
        }
        const int ns = cur_nb + kw + kp;
        if (kw == 0 && kp == 0) break;
        Eigen::MatrixXd S(nc, ns), KS(nc, ns), MS(nc, ns), H;
        S.leftCols(cur_nb) = X;   KS.leftCols(cur_nb) = KX;   MS.leftCols(cur_nb) = MX;
        if (kw > 0) { S.middleCols(cur_nb, kw) = W; KS.middleCols(cur_nb, kw) = KW; MS.middleCols(cur_nb, kw) = MW; }
        if (kp > 0) { S.rightCols(kp) = P;          KS.rightCols(kp) = KP;          MS.rightCols(kp) = MP; }
        gemm_tn(S, KS, H);
        H = 0.5 * (H + H.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
        if (es.info() != Eigen::Success) break;
        const Eigen::MatrixXd CX = es.eigenvectors().leftCols(cur_nb);
        gemm_nn(S, CX, X, 1.0, 0.0);
        gemm_nn(KS, CX, KX, 1.0, 0.0);
        gemm_nn(MS, CX, MX, 1.0, 0.0);
        if (kw + kp > 0) {
            Eigen::MatrixXd Cwp = CX.bottomRows(kw + kp);
            int pkeep = 0;
            for (int c = 0; c < cur_nb; c++) {
                const double cn = Cwp.col(c).norm();
                if (cn > 1e-10) {
                    if (pkeep != c) Cwp.col(pkeep) = Cwp.col(c);
                    Cwp.col(pkeep) *= (1.0 / cn);
                    pkeep++;
                }
            }
            if (pkeep > 0) {
                Cwp.conservativeResize(kw + kp, pkeep);
                Eigen::MatrixXd Sr = S.rightCols(kw + kp), KSr = KS.rightCols(kw + kp), MSr = MS.rightCols(kw + kp);
                gemm_nn(Sr, Cwp, P, 1.0, 0.0);
                gemm_nn(KSr, Cwp, KP, 1.0, 0.0);
                gemm_nn(MSr, Cwp, MP, 1.0, 0.0);
            } else {
                P.resize(nc, 0); KP.resize(nc, 0); MP.resize(nc, 0);
            }
        } else {
            P.resize(nc, 0); KP.resize(nc, 0); MP.resize(nc, 0);
        }
        // Quick coarse convergence check (1e-3 is plenty for initial guess)
        double max_r = 0.0;
        const double lhi = std::max(std::fabs(es.eigenvalues()(cur_nb - 1)), 1e-30);
        for (int c = 0; c < std::min(cur_nb, nb_want); c++) {
            const double evc = es.eigenvalues()(c);
            const double rn = (KX.col(c) - evc * MX.col(c)).norm();
            const double dn = std::max(KX.col(c).norm(), std::max(std::fabs(evc), 1e-4 * lhi) * MX.col(c).norm());
            if (dn > 0.0) max_r = std::max(max_r, rn / dn);
        }
        if (max_r < 2e-3) break;
    }
    Xc_out = X;
    lam_c_out.resize((size_t)cur_nb);
    for (int i = 0; i < cur_nb; i++) lam_c_out[(size_t)i] = X.col(i).dot(KX.col(i));
    return true;
}

// ---------------------------------------------------------------- Exact dense fallback for tiny models
bool solve_modal_dense(const ModalFineOp &fine, int nev_want,
                       std::vector<double> &evals, Eigen::MatrixXd &X_out)
{
    const int n = fine.n;
    std::vector<int> free_idx;
    free_idx.reserve((size_t)n);
    for (int i = 0; i < n; i++) if (!fine.fixed_eff[i]) free_idx.push_back(i);
    const int nf = (int)free_idx.size();
    if (nf == 0) return false;

    // Build basis Q_sub (n x nr) for free subspace intersected with ker(C)
    Eigen::MatrixXd Basis = Eigen::MatrixXd::Zero(n, nf);
    for (int j = 0; j < nf; j++) Basis(free_idx[j], j) = 1.0;
    if (fine.eq.active) {
        fine.eq.project_block(Basis);
        // Orthonormalize columns via SVD to get exact basis of ker(C)
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(Basis, Eigen::ComputeThinU);
        const auto &sv = svd.singularValues();
        int r = 0;
        for (int i = 0; i < sv.size(); i++) if (sv(i) > 1e-10 * sv(0)) r++;
        if (r == 0) return false;
        Basis = svd.matrixU().leftCols(r);
    }
    const int nr = (int)Basis.cols();
    Eigen::MatrixXd KB, MB;
    fine.apply_KM_block(Basis, KB, MB);
    Eigen::MatrixXd Ks = Basis.transpose() * KB;
    Eigen::MatrixXd Ms = Basis.transpose() * MB;
    Ks = 0.5 * (Ks + Ks.transpose());
    Ms = 0.5 * (Ms + Ms.transpose());

    // Shift-invert dense generalized eigensolve via A = Ks + shift*Ms (SPD even when Ks and/or Ms are singular,
    // e.g. free-free models or 1-tet 4-GP rank-deficient consistent mass — exact Schur condensation of ker(Ms)).
    const double trK = Ks.trace();
    const double trM = Ms.trace();
    if (!(trM > 0.0)) return false;
    const double shift = (trK > 0.0) ? (1e-3 * trK / trM) : 1.0;
    Eigen::MatrixXd As = Ks + shift * Ms;
    As = 0.5 * (As + As.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esA(As);
    if (esA.info() != Eigen::Success) return false;
    const auto &ea = esA.eigenvalues();
    const double amax = ea.maxCoeff();
    if (!(amax > 0.0)) return false;
    int ra = 0;
    for (int i = 0; i < nr; i++) if (ea(i) > 1e-13 * amax) ra++;
    if (ra == 0) return false;

    Eigen::MatrixXd W(nr, ra);
    int col = 0;
    for (int i = 0; i < nr; i++) {
        if (ea(i) > 1e-13 * amax) W.col(col++) = esA.eigenvectors().col(i) / std::sqrt(ea(i));
    }
    // Solve B y = mu y, B = A^{-1/2} Ms A^{-1/2}; largest mu > 0 give smallest finite lam = 1/mu - shift
    Eigen::MatrixXd B = W.transpose() * Ms * W;
    B = 0.5 * (B + B.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esB(B);
    if (esB.info() != Eigen::Success) return false;
    const auto &eb = esB.eigenvalues();
    const double bmax = eb.maxCoeff();
    if (!(bmax > 0.0)) return false;

    std::vector<int> pos_idx;
    pos_idx.reserve((size_t)ra);
    for (int i = ra - 1; i >= 0; i--) {
        if (eb(i) > 1e-12 * bmax) pos_idx.push_back(i);
    }
    if (pos_idx.empty()) return false;

    const int nout = std::min(nev_want, (int)pos_idx.size());
    Eigen::MatrixXd Y(nr, nout);
    evals.resize((size_t)nout);
    for (int k = 0; k < nout; k++) {
        const int idx = pos_idx[(size_t)k];
        Eigen::VectorXd x = W * esB.eigenvectors().col(idx);
        const double xm = x.dot(Ms * x);
        if (xm > 0.0) x /= std::sqrt(xm);
        Y.col(k) = x;
        // Direct Rayleigh quotient eliminates cancellation in 1/mu - shift (exact 0 for rigid-body modes)
        evals[(size_t)k] = x.dot(Ks * x);
    }
    X_out = Basis * Y;
    return true;
}

void TetSystem::build()
{
    const ModalFineOp *const f = &fine; // for the element matrices, which outlive this function
    const Model &m = fine.m;
    const int nq = fine.n, N = fine.N, E = fine.E;
    at.resize((size_t)N);
    n = nq;
    auto turned = [&](int q_node) {
        return m.has_transform && !Eigen::Map<const Eigen::Matrix3d>(&m.node_Q[9 * (size_t)q_node]).isIdentity(1e-14);
    };
    for (int k = 0; k < N; k++) {
        const int qk = m.qn[(size_t)k];
        const bool plain = qk >= 0 && !turned(qk) && !(fine.tie.active && fine.tie.node_entry[(size_t)k] >= 0);
        at[(size_t)k] = plain ? 3 * qk : n;
        if (!plain) n += 3;
    }
    c = thin::Conditions(n);
    auto along = [&](int q_node, int d, double a, thin::Row &r) { // a times the displacement d of a node of q
        if (!turned(q_node)) { r.push_back({3 * q_node + d, a}); return; }
        for (int i = 0; i < 3; i++) r.push_back({3 * q_node + i, a * m.node_Q[9 * (size_t)q_node + 3 * (size_t)i + (size_t)d]});
    };
    auto own = [&](int k, int d) { // as Model::expand
        thin::Row r;
        if (m.qn[(size_t)k] >= 0) { along(m.qn[(size_t)k], d, 1.0, r); return r; }
        const Model::Slave &s = m.slaves[(size_t)m.slave_of[(size_t)k]];
        const int i = (d + 1) % 3, j = (d + 2) % 3;
        along(s.ref_q, d, 1.0, r);
        along(s.rot_q, i, s.r[j], r);
        along(s.rot_q, j, -s.r[i], r);
        return r;
    };
    double zero = 0.0;
    for (int k = 0; k < N; k++)
        if (at[(size_t)k] >= nq && !(fine.tie.active && fine.tie.node_entry[(size_t)k] >= 0))
            for (int d = 0; d < 3; d++) c.define(at[(size_t)k] + d, own(k, d));
    if (fine.tie.active)
        for (const auto &t : fine.tie.order)
            for (int d = 0; d < 3; d++) {
                thin::Row r;
                if (!t.dof_on[d]) r = own(t.slave, d);
                else
                    for (int a = 0; a < t.n_master; a++)
                        for (int i = 0; i < 3; i++) {
                            const double v = t.turned ? t.A[3 * d + i] : i == d ? 1.0 : 0.0;
                            if (v != 0.0) r.push_back({at[(size_t)t.master[a]] + i, v * t.w[a]});
                        }
                c.define(at[(size_t)t.slave] + d, c.reduce(r, zero));
            }
    for (int i : fine.fix_dofs) c.add({{i, 1.0}}, 0.0, i, "");
    for (const auto &r : fine.eq.C) c.add(r, 0.0, -1, "");
    c.finish();

    for (int e = 0; e < E; e++) {
        int d[30];
        for (int a = 0; a < 30; a++) d[a] = at[(size_t)m.tets[10 * (size_t)e + (size_t)(a / 3)]] + a % 3;
        el.add(d, 30);
    }
    for (const auto &s : fine.spr.items) {
        if (s.type == Deck::SpringType::Spring1) {
            const int d = at[(size_t)s.n1] + s.d1;
            el.add(&d, 1);
        } else if (s.type == Deck::SpringType::Spring2) {
            const int d[2] = {at[(size_t)s.n1] + s.d1, at[(size_t)s.n2] + s.d2};
            el.add(d, 2);
        } else {
            int d[6];
            for (int i = 0; i < 6; i++) d[i] = at[(size_t)(i < 3 ? s.n1 : s.n2)] + i % 3;
            el.add(d, 6);
        }
    }
    auto geometry = [f](int e, double *jinv, double *wdet) { // Model::jinv may be gone by now
        double x[30];
        for (int a = 0; a < 30; a++) x[a] = f->m.X[3 * (size_t)f->m.tets[10 * (size_t)e + (size_t)(a / 3)] + (size_t)(a % 3)];
        fs_tet10_geom_t(f->dN4, x, jinv, wdet);
    };
    stiffness = [f, geometry](int e, double *K) {
        const int E = f->E;
        if (e < E) {
            double ji[36], wd[4], lam, mu;
            geometry(e, ji, wd);
            f->m.elem_lame(e, lam, mu);
            fs_tet10_ke(ji, wd, lam, mu, K);
            if (f->preloaded) {
                double ub[30];
                const double *T = f->preload_of(e, ub);
                fs_tet10_pre_add_ke(ji, wd, lam, mu, ub, T, K);
            }
            return;
        }
        const auto &s = f->spr.items[(size_t)(e - E)];
        const int nd = s.type == Deck::SpringType::Spring1 ? 1 : s.type == Deck::SpringType::Spring2 ? 2 : 6;
        double g[6] = {1.0, -1.0};
        if (s.type == Deck::SpringType::SpringA)
            for (int i = 0; i < 3; i++) { g[i] = -s.n0[i]; g[3 + i] = s.n0[i]; }
        for (int i = 0; i < nd; i++)
            for (int j = 0; j < nd; j++) K[nd * i + j] = s.k * g[i] * g[j];
    };
    mass = [f, geometry](int e, double *M) { // M is zero before
        if (e >= f->E) return;
        double ji[36], wd[4];
        geometry(e, ji, wd);
        fs_tet10_me(wd, f->m.elem_rho(e), M);
    };
}

bool TetSystem::pattern(bool verbose, bool unloaded)
{
    if (K.n && (unloaded || (!nodal && !chol.single))) return fits();
    const double t0 = omp_get_wtime();
    const Model &m = fine.m;
    bool plain = unloaded && !fine.tie.active && fine.spr.items.empty() && fine.eq.C.empty();
    if (plain && m.has_transform)
        for (int q = 0; q < m.nq_nodes && plain; q++) plain = Eigen::Map<const Eigen::Matrix3d>(&m.node_Q[9 * (size_t)q]).isIdentity(1e-14);
    K = thin::Sym();
    chol = thin::Direct();
    nodes = NodeMat();
    nodal = plain;
    if (nodal) {
        nodes.pattern(m, CholTeam::omp, omp_get_max_threads(), fine.fixed_eff.data());
        K.n = fine.n;
        K.first.swap(nodes.first);
        K.bp = nodes.bp;
        K.bc.assign(nodes.bc.begin(), nodes.bc.end());
        K.ptr.resize((size_t)K.n + 1);
        for (int b = 0, at_ = 0; b < nodes.nb; b++)
            for (int i = 0; i < 3; i++) {
                K.ptr[3 * (size_t)b + (size_t)i] = at_;
                at_ += 3 * (K.bp[(size_t)b + 1] - K.bp[(size_t)b]);
                K.ptr[3 * (size_t)b + (size_t)i + 1] = at_;
            }
    } else {
        build();
        thin::reduced_pattern(el, c, K);
    }
    const double t1 = omp_get_wtime();
    chol.single = unloaded && env_num("FS_MODAL_SINGLE", 1.0) != 0.0;
    chol.analyze(K);
    flops = chol.flops();
    entries = (double)chol.entries();
    gb = entries * 8e-9;
    t_pattern = t1 - t0;
    t_order = omp_get_wtime() - t1;
    if (verbose) std::fprintf(stderr, "  modal direct: %d unknowns, factor %.2f GB (limit %.2f), %.0f Gflop\n", unknowns(), gb, env_num("FS_MODAL_DIRECT_GB", 3.0), 1e-9 * flops);
    return fits();
}

void TetSystem::unloaded_values()
{
    if (!nodal) { thin::reduced_values(el, c, stiffness, K, K.val); return; }
    nodes.values(fine.m, CholTeam::omp, omp_get_max_threads(), fine.fixed_eff.data());
    K.val.swap(nodes.val);
    nodes = NodeMat();
}

bool TetSystem::unloaded_factor()
{
    if (nodal) { // held at once the values would take a sixth of the memory of the factor
        nodes.first = K.first;
        const NodeMat::Rows of(nodes, fine.m, CholTeam::omp, omp_get_max_threads(), fine.fixed_eff.data());
        const double one = fine.m.mu > 0.0 ? fine.m.mu : 1.0; // the rows of held unknowns stand alone, any value will do
        return chol.factor(K, [&](int b, double *v, int *place) { of.row(b, v, place, one); });
    }
    unloaded_values();
    const bool ok = chol.factor(K, K.val);
    NoInitVec<double>().swap(K.val);
    return ok;
}

void TetSystem::masses()
{
    M.n = K.n;
    M.ptr = K.ptr;
    M.col = K.col; // empty when K is in blocks
    M.first = K.first;
    M.bp = K.bp;
    M.bc = K.bc;
    thin::reduced_values(el, c, mass, K, M.val);
}

double lanczos_columns(int nev) { return 32.0 + 5.0 * nev; }
// Seconds for the modes by shift-invert, once pattern() has been asked
double lanczos_cost(const TetSystem &sys, int elements, int nev)
{
    return sys.fits() ? direct_cost(sys.unknowns(), sys.flops, sys.entries, elements, lanczos_columns(nev)) : 1e300;
}

// The six motions of a rigid body (turning about x0, null = the origin) on the unknowns, zero in what is held
static void rigid_shapes(const Model &m, const std::vector<char> &fixed_eff, const double *x0, AlignedMat &R, bool spin)
{
    auto fill_R = [&](std::ptrdiff_t a, std::ptrdiff_t b) {
        double *rp[6];
        for (int c = 0; c < 6; c++) rp[c] = R.col_ptr(c);
        const char *fx = fixed_eff.data();
        for (std::ptrdiff_t p = a; p < b; p++) {
            double bg[18] = {0};
            if (m.is_rot[(size_t)p]) {
                bg[0 + 3] = 1.0; bg[6 + 4] = 1.0; bg[12 + 5] = 1.0;
            } else {
                const double *y = &m.X[3 * (size_t)m.keep[(size_t)p]];
                const double x[3] = {y[0] - (x0 ? x0[0] : 0.0), y[1] - (x0 ? x0[1] : 0.0), y[2] - (x0 ? x0[2] : 0.0)};
                bg[0 + 0] = 1.0; bg[6 + 1] = 1.0; bg[12 + 2] = 1.0;
                bg[6 + 3]  = -x[2]; bg[12 + 3] =  x[1];
                bg[0 + 4]  =  x[2]; bg[12 + 4] = -x[0];
                bg[0 + 5]  = -x[1]; bg[6 + 5]  =  x[0];
            }
            const size_t p3 = 3 * (size_t)p;
            if (m.has_transform) {
                const double *Qp = &m.node_Q[9 * (size_t)p];
                for (int c = 0; c < 6; c++) {
                    const double g[3] = {bg[0 + c], bg[6 + c], bg[12 + c]};
                    double ql[3];
                    u_to_q(Qp, g, ql);
                    rp[c][p3 + 0] = fx[p3 + 0] ? 0.0 : ql[0];
                    rp[c][p3 + 1] = fx[p3 + 1] ? 0.0 : ql[1];
                    rp[c][p3 + 2] = fx[p3 + 2] ? 0.0 : ql[2];
                }
            } else {
                for (int c = 0; c < 6; c++) {
                    rp[c][p3 + 0] = fx[p3 + 0] ? 0.0 : bg[0 + c];
                    rp[c][p3 + 1] = fx[p3 + 1] ? 0.0 : bg[6 + c];
                    rp[c][p3 + 2] = fx[p3 + 2] ? 0.0 : bg[12 + c];
                }
            }
        }
    };
    if (spin && m.nq_nodes >= 2048) fsspin::prange(m.nq_nodes, fill_R);
    else fill_R(0, m.nq_nodes);
}

// The motions that cost a loose part no energy are known exactly. In the start block they have been through the smoother in float,
// and what that leaves gives them a frequency that is small and not zero. Here they take the place of the columns that hold them.
// Returns how many there are; each has a value below RIGID_SHARE of the shift.
int seed_rigid_modes(const Model &m, const ModalFineOp &fine, const EqProj &eq, double sigma, AlignedMat &X, bool verbose, std::vector<int> *put_in)
{
    const int n = fine.n, nb = (int)X.cols();
    if (nb < 1 || n < 7) return 0;
    double x0[3] = {0, 0, 0};
    for (int p = 0; p < m.nq_nodes; p++) if (!m.is_rot[(size_t)p]) for (int d = 0; d < 3; d++) x0[d] += m.X[3 * (size_t)m.keep[(size_t)p] + d] / m.nq_nodes;
    AlignedMat R(n, 6), KR, MR;
    rigid_shapes(m, fine.fixed_eff, x0, R, fsspin::threads() > 1);
    if (eq.active) eq.project_block(R);
    fine.apply_KM_block(R, KR, MR, false);
    // Sums over pieces of rows that fit the cache, on all threads
    const int nt = n >= 6144 ? std::max(1, fsspin::threads()) : 1, piece = 768;
    auto rows = [&](auto &&fn) {
        auto run = [&](int t) {
            const int hi = (int)((long long)n * (t + 1) / nt);
            for (int a = (int)((long long)n * t / nt); a < hi; a += piece) fn(t, a, std::min(piece, hi - a));
        };
        if (nt > 1) fsspin::pfor(nt, run); else run(0);
    };
    using Part = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
    auto part = [](AlignedMat &A, int a, int len) {
        return Part(A.col_ptr(0) + a, len, A.cols(), Eigen::OuterStride<>(A.cols() > 1 ? A.col_ptr(1) - A.col_ptr(0) : len));
    };
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(6, 6), H = G;
    {
        std::vector<Eigen::MatrixXd> g((size_t)nt, G), h((size_t)nt, G);
        rows([&](int t, int a, int len) {
            const auto x = part(R, a, len);
            g[(size_t)t].noalias() += x.transpose() * part(MR, a, len);
            h[(size_t)t].noalias() += x.transpose() * part(KR, a, len);
        });
        for (int t = 0; t < nt; t++) { G += g[(size_t)t]; H += h[(size_t)t]; }
    }
    Eigen::Matrix<double, 6, 1> s;
    for (int i = 0; i < 6; i++) s(i) = G(i, i) > 0.0 ? 1.0 / std::sqrt(G(i, i)) : 0.0;
    G = s.asDiagonal() * (0.5 * (G + G.transpose())).eval() * s.asDiagonal();
    H = s.asDiagonal() * (0.5 * (H + H.transpose())).eval() * s.asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eg(G);
    int k = 0;
    Eigen::MatrixXd T(6, 6);
    for (int i = 0; i < 6; i++) if (eg.eigenvalues()(i) > 1e-8) T.col(k++) = s.asDiagonal() * eg.eigenvectors().col(i) / std::sqrt(eg.eigenvalues()(i));
    if (k == 0) return 0;
    const Eigen::VectorXd is = s.unaryExpr([](double v) { return v > 0.0 ? 1.0 / v : 0.0; });
    const Eigen::MatrixXd S = is.asDiagonal() * T.leftCols(k), Hk = S.transpose() * H * S;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eh(Hk);
    int nz = 0;
    while (nz < k && eh.eigenvalues()(nz) < RIGID_SHARE * sigma) nz++; // against sigma, which is small beside the first real mode
    nz = std::min(nz, nb); // fewer modes may be wanted than the loose part has such motions
    if (nz == 0) return 0;
    const Eigen::MatrixXd C = T.leftCols(k) * eh.eigenvectors().leftCols(nz);
    // What a column keeps without them
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(6, nb);
    std::vector<Eigen::MatrixXd> at((size_t)nt, A);
    std::vector<Eigen::VectorXd> was((size_t)nt, Eigen::VectorXd::Zero(nb)), is_((size_t)nt, Eigen::VectorXd::Zero(nb));
    rows([&](int t, int a, int len) {
        const auto x = part(X, a, len);
        at[(size_t)t].noalias() += part(MR, a, len).transpose() * x;
        was[(size_t)t] += x.colwise().squaredNorm().transpose();
    });
    for (int t = 0; t < nt; t++) A += at[(size_t)t];
    A = (C * (C.transpose() * A)).eval();
    rows([&](int t, int a, int len) {
        auto x = part(X, a, len);
        x.noalias() -= part(R, a, len) * A;
        is_[(size_t)t] += x.colwise().squaredNorm().transpose();
    });
    for (int t = 1; t < nt; t++) { was[0] += was[(size_t)t]; is_[0] += is_[(size_t)t]; }
    std::vector<std::pair<double, int>> left;
    for (int c = 0; c < nb; c++) left.push_back({was[0](c) > 0.0 ? std::sqrt(is_[0](c) / was[0](c)) : 0.0, c});
    std::sort(left.begin(), left.end());
    rows([&](int, int a, int len) {
        const auto y = part(R, a, len);
        auto x = part(X, a, len);
        for (int i = 0; i < nz; i++) x.col(left[(size_t)i].second).noalias() = y * C.col(i);
    });
    if (verbose) std::fprintf(stderr, "  modal: %d motions of a rigid body put in exactly (energy %.1e of the shift, columns kept %.1e of themselves)\n", nz, eh.eigenvalues()(nz - 1) / sigma, left[(size_t)nz - 1].first);
    if (put_in) for (int i = 0; i < nz; i++) put_in->push_back(left[(size_t)i].second);
    return nz;
}

// ---------------------------------------------------------------- Post-processing: participation & effective mass
void compute_modal_postproc(const Model &m, const ModalFineOp &fine, ModalOut &out)
{
    const int n = fine.n, N = m.n_nodes;
    const int nm = (int)out.modes_q.size();
    const bool spin = fsspin::threads() > 1 && N >= 2048;

    // Expand all mode shapes to global nodal displacements (parallel over modes, single-copy when fast_direct!)
    out.modes_u.resize((size_t)nm);
    auto do_expand_k = [&](int k) {
        if (fine.fast_direct && m.pilot_eq.empty()) {
            out.modes_u[k].assign(out.modes_q[k].begin(), out.modes_q[k].end());
            for (int i : fine.fix_dofs) out.modes_u[k][(size_t)i] = 0.0;
            return;
        }
        out.modes_u[k].resize(3 * (size_t)N);
        fine.expand_one(out.modes_q[k].data(), out.modes_u[k].data(), false);
        // Recover pilot_eq if present
        if (!m.pilot_eq.empty()) {
            Vec qtmp = out.modes_q[k];
            for (size_t i = m.pilot_eq.size(); i-- > 0;) {
                const auto &pe = m.pilot_eq[i];
                double v = 0.0;
                for (const auto &t : pe.terms) v += t.second * qtmp[(size_t)t.first];
                qtmp[(size_t)pe.q_dof] = v;
            }
            for (const auto &pe : m.pilot_eq) {
                const int qn = pe.q_dof / 3, nd = m.keep[qn];
                if (m.has_transform) {
                    q_to_u(&m.node_Q[9 * (size_t)qn], &qtmp[3 * (size_t)qn], &out.modes_u[k][3 * (size_t)nd]);
                } else {
                    out.modes_u[k][3 * (size_t)nd + (size_t)(pe.q_dof % 3)] = qtmp[(size_t)pe.q_dof];
                }
            }
        }
    };
    if (spin && nm >= 2) {
        const int nT = std::min(fsspin::threads(), nm);
        auto wk = [&](int t) { for (int k = t; k < nm; k += nT) do_expand_k(k); };
        fsspin::pfor(nT, wk);
    } else {
        for (int k = 0; k < nm; k++) do_expand_k(k);
    }

    // Build 6 rigid-body excitation vectors R (n x 6) on q in AlignedMat (parallelized, zeroed on fixed_eff)
    AlignedMat R(n, 6), MR(n, 6);
    rigid_shapes(m, fine.fixed_eff, nullptr, R, spin);

    // Apply unprojected physical mass M to R (bc_clean=true skips u_pool memcpy when fast_direct!)
    if (!fine.eq.active) {
        fine.apply_M_block(R, MR, /*bc_clean=*/true);
    } else {
        Vec ur(3 * (size_t)N), fr(3 * (size_t)N), yr((size_t)n);
        for (int c = 0; c < 6; c++) {
            fine.expand_one(R.col_ptr(c), ur.data());
            std::fill(fr.begin(), fr.end(), 0.0);
            double ue[30], fe[30];
            for (int e = 0; e < m.n_elems; e++) {
                const int *conn = &m.tets[10 * (size_t)e];
                const double erho = m.elem_rho(e);
                for (int a = 0; a < 10; a++) {
                    const double *px = &ur[3 * (size_t)conn[a]];
                    ue[3 * a] = px[0]; ue[3 * a + 1] = px[1]; ue[3 * a + 2] = px[2];
                }
                fs_tet10_mass_apply(&m.wdet[4 * (size_t)e], erho, ue, fe);
                for (int a = 0; a < 10; a++) {
                    double *pf = &fr[3 * (size_t)conn[a]];
                    pf[0] += fe[3 * a]; pf[1] += fe[3 * a + 1]; pf[2] += fe[3 * a + 2];
                }
            }
            fine.restrict_one(fr.data(), yr.data());
            std::memcpy(MR.col_ptr(c), yr.data(), (size_t)n * sizeof(double));
        }
    }

    out.participation_factors.resize((size_t)nm);
    out.effective_mass.resize((size_t)nm);
#ifdef __AVX__
    {
        std::vector<const double *> aptrs((size_t)nm);
        for (int k = 0; k < nm; k++) aptrs[(size_t)k] = out.modes_q[k].data();
        const double *r_ptrs[6], *mr_ptrs[6];
        for (int j = 0; j < 6; j++) { r_ptrs[j] = R.col_ptr(j); mr_ptrs[j] = MR.col_ptr(j); }
        const size_t spf = (size_t)nm * 6, stot = spf + 6;
        auto do_slab = [&](int lo, int hi, double *buf) {
            double *pf = buf, *tm = buf + spf;
            const int BLK = 128;
            for (int r0 = lo; r0 < hi; r0 += BLK) {
                const int r1 = std::min(hi, r0 + BLK);
                if (nm > 0) slab_tn_ptrs_accum<false>(aptrs.data(), nm, mr_ptrs, 6, r0, r1, pf, nm);
                for (int j = 0; j < 6; j++) {
                    const double *rp = r_ptrs[j], *mp = mr_ptrs[j];
                    __m256d sv = _mm256_setzero_pd();
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
#ifdef __FMA__
                        sv = _mm256_fmadd_pd(_mm256_loadu_pd(rp + r), _mm256_loadu_pd(mp + r), sv);
#else
                        sv = _mm256_add_pd(sv, _mm256_mul_pd(_mm256_loadu_pd(rp + r), _mm256_loadu_pd(mp + r)));
#endif
                    }
                    double s = fs_hsum256_pd(sv);
                    for (; r < r1; r++) s += rp[r] * mp[r];
                    tm[j] += s;
                }
            }
        };
        std::vector<double> acc;
        const int Tspin = fsspin::threads();
        if (Tspin > 1 && n >= 2048) {
            const int nT = std::min(Tspin, std::max(1, n / 512));
            acc.assign((size_t)nT * stot, 0.0);
            auto wk = [&](int t) {
                int lo, hi;
                split_range_al8(n, t, nT, lo, hi);
                if (hi > lo) do_slab(lo, hi, acc.data() + (size_t)t * stot);
            };
            fsspin::pfor(nT, wk);
            for (int t = 1; t < nT; t++) {
                const double *src = acc.data() + (size_t)t * stot;
                for (size_t i = 0; i < stot; i++) acc[i] += src[i];
            }
        } else {
            acc.assign(stot, 0.0);
            do_slab(0, n, acc.data());
        }
        for (int j = 0; j < 6; j++) out.total_effective_mass[j] = acc[spf + (size_t)j];
        for (int k = 0; k < nm; k++) {
            for (int j = 0; j < 6; j++) {
                const double pf = acc[(size_t)j * (size_t)nm + (size_t)k];
                out.participation_factors[k][j] = pf;
                out.effective_mass[k][j] = pf * pf;
            }
        }
    }
#else
    for (int j = 0; j < 6; j++) {
        double s = 0.0;
        const double *rp = R.col_ptr(j), *mp = MR.col_ptr(j);
        for (int i = 0; i < n; i++) s += rp[i] * mp[i];
        out.total_effective_mass[j] = s;
    }
    for (int k = 0; k < nm; k++) {
        const double *phi = out.modes_q[k].data();
        for (int j = 0; j < 6; j++) {
            const double *mp = MR.col_ptr(j);
            double pf = 0.0;
            for (int i = 0; i < n; i++) pf += phi[i] * mp[i];
            out.participation_factors[k][j] = pf;
            out.effective_mass[k][j] = pf * pf;
        }
    }
#endif
}

// Conjugate gradients on K x = b with the preconditioner of the modes, from x. Returns the iterations,
// -1: did not settle, -2: other_wins, asked with the iterations it will take in all, says that another way is faster.
static int solve_static(const ModalFineOp &fine, const ModalPrecond &pre, const AlignedMat &b, AlignedMat &x, double tol, int maxiter, const std::function<bool(double)> &other_wins)
{
    const int n = fine.n;
    AlignedMat r(n, 1), z(n, 1), p(n, 1), Ap(n, 1);
    auto dot = [&](const AlignedMat &a, const AlignedMat &c) {
        const double *u = a.col_ptr(0), *v = c.col_ptr(0);
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        int i = 0;
        for (; i + 3 < n; i += 4)
            for (int k = 0; k < 4; k++) s[k] += u[i + k] * v[i + k];
        for (; i < n; i++) s[0] += u[i] * v[i];
        return s[0] + s[1] + s[2] + s[3];
    };
    const double goal = tol * std::sqrt(dot(b, b));
    fine.apply_K_block(x, Ap);
    for (int i = 0; i < n; i++) r.col_ptr(0)[i] = b.col_ptr(0)[i] - Ap.col_ptr(0)[i];
    double rz = 0.0;
    const double start = std::sqrt(dot(r, r));
    for (int it = 0; it <= maxiter; it++) {
        const double size = std::sqrt(dot(r, r));
        if (size <= goal) return it;
        if (other_wins && it >= 10 && it % 10 == 0) {
            const double all = it * std::log(start / goal) / std::max(std::log(start / size), 1e-3);
            if (other_wins(all)) return -2;
        }
        pre.apply_block(r, z);
        // the smoother works in float32: beta takes out what the last step left (Polak-Ribiere)
        const double now = dot(z, r), beta = it ? (now - dot(z, Ap)) / rz : 0.0; // Ap holds the residual of the step before
        for (int i = 0; i < n; i++) p.col_ptr(0)[i] = z.col_ptr(0)[i] + (it ? beta * p.col_ptr(0)[i] : 0.0);
        rz = now;
        fine.apply_K_block(p, Ap);
        const double pAp = dot(p, Ap);
        if (!(pAp > 0.0) || !(now > 0.0)) return -1;
        const double alpha = now / pAp;
        for (int i = 0; i < n; i++) {
            const double old = r.col_ptr(0)[i];
            x.col_ptr(0)[i] += alpha * p.col_ptr(0)[i];
            r.col_ptr(0)[i] = old - alpha * Ap.col_ptr(0)[i];
            Ap.col_ptr(0)[i] = old;
        }
    }
    return -1;
}

// Dense blocks of long vectors, shared out to the threads in slabs of rows
template <class TA> static Eigen::MatrixXd slab_tn(int n, const TA *A, int ka, const double *B, int kb)
{
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(ka, kb);
    std::vector<Eigen::MatrixXd> parts((size_t)omp_get_max_threads()); // added in the order of the threads: the same sum in every run
    using Slab = Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
    using SlabA = Eigen::Map<const Eigen::Matrix<TA, Eigen::Dynamic, Eigen::Dynamic>, 0, Eigen::OuterStride<>>;
#pragma omp parallel
    {
        Eigen::MatrixXd &T = parts[(size_t)omp_get_thread_num()];
        T = Eigen::MatrixXd::Zero(ka, kb);
#pragma omp for schedule(static) nowait
        for (int r = 0; r < n; r += 1024) {
            const int h = std::min(1024, n - r);
            T.noalias() += SlabA(A + r, h, ka, Eigen::OuterStride<>(n)).template cast<double>().transpose() * Slab(B + r, h, kb, Eigen::OuterStride<>(n));
        }
    }
    for (const Eigen::MatrixXd &T : parts)
        if (T.size() > 0) C += T;
    return C;
}
// Y = A C + beta Y; Y may be A when beta = 0
template <class TA, class TY> static void slab_nn(int n, const TA *A, int ka, const Eigen::MatrixXd &C, double beta, TY *Y)
{
    const int ky = (int)C.cols();
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n; r += 1024) {
        const int h = std::min(1024, n - r);
        const Eigen::MatrixXd T = Eigen::Map<const Eigen::Matrix<TA, Eigen::Dynamic, Eigen::Dynamic>, 0, Eigen::OuterStride<>>(A + r, h, ka, Eigen::OuterStride<>(n)).template cast<double>() * C;
        Eigen::Map<Eigen::Matrix<TY, Eigen::Dynamic, Eigen::Dynamic>, 0, Eigen::OuterStride<>> y(Y + r, h, ky, Eigen::OuterStride<>(n));
        if (beta == 0.0) y = T.template cast<TY>();
        else y = (T + beta * y.template cast<double>()).template cast<TY>();
    }
}

struct RitzPairs {
    std::vector<double> theta, res; // M x = theta K x, theta falls
    Eigen::MatrixXd X;              // x' K x = 1
    int steps = 0;
    bool stable = true, complete = false; // stable: K is positive on all that was searched
};

// Block Davidson: the largest theta of M x = theta K x, with a factor of a matrix near K as preconditioner. The whole space is
// kept, and Rayleigh-Ritz uses the true K, so what the factor leaves out costs steps, not accuracy.
//   Y. Saad, Numerical Methods for Large Eigenvalue Problems, SIAM 2011, ch. 8; A. Stathopoulos, K. Wu, thick restart, 1998.
// start: the first block, fields u, or with `solved` what the factor makes of M u; products(X, KX, MX, k), KX may be null;
// precond(B, X, k) overwrites X
static RitzPairs davidson(int n, const std::function<void(const double *, double *, double *, int)> &products, const std::function<void(const double *, double *, int)> &precond,
                          Eigen::MatrixXd start, int nev, double tol, int max_steps, bool verbose, bool solved = false)
{
    const size_t N = (size_t)n;
    RitzPairs out;
    // The space V in double precision and K V in single: rounding there is small beside each vector of K V, while in V it would be a
    // field from node to node, of much energy. M V is not held: M times the Ritz vectors costs little. Fewer vectors mean more
    // restarts, and below 4 blocks there is no search.
    const int b = (int)start.cols();
    const double fit = env_num("FS_MODAL_DIRECT_GB", 3.0) * 1e9 / ((sizeof(double) + sizeof(float)) * (double)n * b);
    if (fit < 4.0) return out;
    const int cap = (int)std::min(fit, env_num("FS_MODAL_SPACE", 12.0)) * b;
    int room = std::min(cap, 5 * b); // most searches end within; the space of a longer one is moved once
    NoInitVec<double> V(N * (size_t)room);
    NoInitVec<float> KV(N * (size_t)room);
    // At the block at hand: K U, then the Ritz vectors; the residuals, then M U
    NoInitVec<double> first(N * (size_t)b), second(N * (size_t)b);
    double *const KU = first.data(), *const MU = second.data();
    Eigen::Map<Eigen::MatrixXd> R(second.data(), n, b);
    Eigen::MatrixXd S(0, 0), H(0, 0), Y;
    Eigen::VectorXd theta;
    double tp[5] = {0, 0, 0, 0, 0}, tl = now_s(); // solves, products, orthogonalization, Ritz, residuals
    auto lap = [&](int k) { const double t = now_s(); tp[k] += t - tl; tl = t; };
    if (!solved) {
        products(start.data(), nullptr, R.data(), b);
        start.resize(0, 0);
    }
    lap(1);
    int m = 0, nu = b;
    std::vector<double> before;
    std::vector<char> closed((size_t)b, 0);
    bool enough = false; // the block at hand ends the search
    for (int step = 0; step < max_steps; step++) {
        if (m + nu > room) {
            room = cap;
            auto grow = [&](auto &A) {
                std::decay_t<decltype(A)> more(N * (size_t)room);
                std::copy(A.data(), A.data() + N * (size_t)m, more.data());
                A.swap(more);
            };
            grow(V);
            grow(KV);
        }
        double *U = V.data() + N * (size_t)m;
        if (step == 0 && solved) {
            std::copy(start.data(), start.data() + N * (size_t)b, U);
            start.resize(0, 0);
        } else precond(R.data(), U, nu);
        lap(0);
        if (step > 0) { // res of the last Ritz vectors, from r' K^-1 r
            out.res.assign((size_t)nu, 0.0);
            int open = 0;
            double worst = 0.0, next = 0.0;
            for (int j = 0; j < nu; j++) {
                const double e = std::sqrt(std::fabs(R.col(j).dot(Eigen::Map<const Eigen::VectorXd>(U + N * (size_t)j, n)))) / std::max(theta(j), 1e-300);
                out.res[(size_t)j] = std::isfinite(e) ? e : 1e30;
                // round-off sets a floor under the error of a soft motion in a stiff mesh: there it stops falling
                const bool floor = e < 3e-4 && (size_t)j < before.size() && e > 0.7 * before[(size_t)j];
                closed[(size_t)j] = e <= tol || floor;
                if (j < nev) { open += !closed[(size_t)j]; worst = std::max(worst, out.res[(size_t)j]); }
                // The solved residual is also the next direction, and an error falls faster from step to step
                const double fall = (size_t)j < before.size() ? std::min(1.0, e / before[(size_t)j]) : 1.0;
                if (j < nev && !closed[(size_t)j]) next = std::max(next, out.res[(size_t)j] * fall);
            }
            // A third step at the earliest: a motion that the start lacked shows only once the block has turned to it. One more solve
            // would only confirm the forecast, so the search ends with this block, without the motions beyond those asked for.
            enough = step >= 3 && nu >= nev && next <= 3.0 * tol;
            before = out.res;
            if (verbose) std::fprintf(stderr, "  modes: step %2d, %d vectors, %d of %d open, error %.1e\n", step, m, open, nev, worst);
            if (!open || m >= n) { out.complete = !open; break; }
            if (step >= 10 && worst > 1.0) break; // the preload rules the stiffness, and the factor knows nothing of it
            int left = 0; // what is known well enough gives no new direction, only noise
            for (int j = 0; j < nu; j++) {
                if (closed[(size_t)j] || (enough && j >= nev)) continue;
                if (left != j) std::copy(U + N * (size_t)j, U + N * (size_t)(j + 1), U + N * (size_t)left);
                left++;
            }
            nu = left;
        }
        products(U, KU, MU, nu);
        lap(1);
        // The block K-orthonormal in itself; its overlap with the space goes into the dense problem, a large one is taken out first
        Eigen::MatrixXd C(m, 0), E = Eigen::MatrixXd::Zero(m, nu); // MU is M (U - V E)
        double least = 1.0; // what was left of a column, squared
        int k = nu;
        // again: the columns had the length 1 before the space was taken out; what is left of some is only noise
        auto orth = [&](bool again) {
            Eigen::MatrixXd G = slab_tn(n, U, k, KU, k);
            if (again) {
                if (G.diagonal().minCoeff() < -1e-4) return false;
                int left = 0;
                for (int j = 0; j < k; j++) {
                    if (!(G(j, j) > 1e-8)) continue;
                    least = std::min(least, G(j, j));
                    if (left != j) {
                        E.col(left) = E.col(j).eval();
                        std::copy(U + N * (size_t)j, U + N * (size_t)(j + 1), U + N * (size_t)left);
                        std::copy(KU + N * (size_t)j, KU + N * (size_t)(j + 1), KU + N * (size_t)left);
                        std::copy(MU + N * (size_t)j, MU + N * (size_t)(j + 1), MU + N * (size_t)left);
                    }
                    left++;
                }
                if (left < k) G = slab_tn(n, U, left, KU, left);
                k = left;
                if (!k) return true;
            }
            const Eigen::VectorXd d = G.diagonal();
            if (!(d.minCoeff() > 0.0)) return false;
            const Eigen::VectorXd e = d.cwiseSqrt().cwiseInverse();
            G = (e.asDiagonal() * (0.5 * (G + G.transpose())) * e.asDiagonal()).eval();
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
            const auto &w = es.eigenvalues();
            if (w(0) < -1e-9 * w(k - 1)) return false;
            int drop = 0;
            while (drop < k && !(w(drop) > 1e-12 * w(k - 1))) drop++;
            const Eigen::MatrixXd Z = e.asDiagonal() * es.eigenvectors().rightCols(k - drop) * w.tail(k - drop).cwiseSqrt().cwiseInverse().asDiagonal();
            slab_nn(n, U, k, Z, 0.0, U);
            slab_nn(n, KU, k, Z, 0.0, KU);
            slab_nn(n, MU, k, Z, 0.0, MU);
            E = (E.leftCols(k) * Z).eval();
            k -= drop;
            return true;
        };
        if (!(out.stable = orth(false))) break;
        for (int tries = 0; m > 0 && k > 0; tries++) {
            C = slab_tn(n, KV.data(), m, U, k);
            if (C.norm() < 0.3 || tries == 4) break;
            const Eigen::MatrixXd W = -S.llt().solve(C); // the space itself is only nearly K-orthonormal
            slab_nn(n, V.data(), m, W, 1.0, U);
            slab_nn(n, KV.data(), m, W, 1.0, KU);
            E += W;
            if (!(out.stable = orth(true))) break;
        }
        if (!out.stable || k == 0) break;
        if (least < 1e-4) { // little was left: what the space took with it left rounding in K U
            products(U, KU, MU, k);
            E.setZero();
            C = slab_tn(n, KV.data(), m, U, k);
        }
        Eigen::MatrixXd B = slab_tn(n, V.data(), m + k, MU, k);
        if (m > 0) {
            B.topRows(m) += H * E;
            B.bottomRows(k) += B.topRows(m).transpose() * E;
        }
#pragma omp parallel for schedule(static)
        for (int j = 0; j < k; j++) std::copy(KU + N * (size_t)j, KU + N * (size_t)(j + 1), KV.data() + N * (size_t)(m + j));
        Eigen::MatrixXd S2 = Eigen::MatrixXd::Identity(m + k, m + k), H2 = Eigen::MatrixXd::Zero(m + k, m + k);
        S2.topLeftCorner(m, m) = S;
        H2.topLeftCorner(m, m) = H;
        if (m > 0) {
            S2.topRightCorner(m, k) = C;
            S2.bottomLeftCorner(k, m) = C.transpose();
            H2.topRightCorner(m, k) = B.topRows(m);
            H2.bottomLeftCorner(k, m) = B.topRows(m).transpose();
        }
        H2.bottomRightCorner(k, k) = 0.5 * (B.bottomRows(k) + B.bottomRows(k).transpose());
        S = std::move(S2);
        H = std::move(H2);
        m += k;
        lap(2);

        const Eigen::LLT<Eigen::MatrixXd> llt(S);
        if (llt.info() != Eigen::Success) { out.stable = false; break; }
        Eigen::MatrixXd A = llt.matrixL().solve(H);
        A = llt.matrixL().solve(A.transpose()).eval();
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (A + A.transpose()));
        const int keep = std::min(m, 2 * b);
        theta = es.eigenvalues().tail(keep).reverse();
        Y = es.eigenvectors().rightCols(keep).rowwise().reverse();
        llt.matrixU().solveInPlace(Y);
        lap(3);
        if (m + b > cap) { // thick restart
            slab_nn(n, V.data(), m, Y, 0.0, V.data());
            slab_nn(n, KV.data(), m, Y, 0.0, KV.data());
            m = keep;
            S = Eigen::MatrixXd::Identity(m, m);
            H = theta.asDiagonal();
            Y = Eigen::MatrixXd::Identity(m, m);
        }
        if (enough) {
            out.steps = step + 1;
            out.complete = true;
            break;
        }
        nu = std::min(b, m);
        slab_nn(n, V.data(), m, Y.leftCols(nu), 0.0, KU);
        products(KU, nullptr, R.data(), nu);
        slab_nn(n, KV.data(), m, -Y.leftCols(nu) * theta.head(nu).asDiagonal(), 1.0, R.data());
        out.steps = step + 1;
        lap(4);
    }
    if (out.stable && m > 0) {
        const int k = std::min(nev, (int)Y.cols());
        for (auto *done : {&first, &second}) NoInitVec<double>().swap(*done);
        NoInitVec<float>().swap(KV);
        out.X.resize(n, k);
        slab_nn(n, V.data(), m, Y.leftCols(k), 0.0, out.X.data());
        out.theta.assign(theta.data(), theta.data() + k);
        out.res.resize((size_t)k, 1e30);
    }
    if (verbose)
        std::fprintf(stderr, "  modes: %d steps, solves %.2f s, products %.2f, orthogonalization %.2f, dense %.2f, residuals %.2f\n", out.steps, tp[0], tp[1], tp[2], tp[3], tp[4]);
    return out;
}

// Fields of the fine operator <-> unknowns of the factor
struct FactorFields {
    const ModalFineOp &fine;
    const TetSystem &sys;

    void widen(const double *q, AlignedMat &x) const
    {
        const size_t nq = (size_t)sys.unknowns(), nf = (size_t)fine.n;
#pragma omp parallel for schedule(static, 1)
        for (int j = 0; j < x.cols(); j++) {
            if (sys.nodal) { std::copy(q + nq * (size_t)j, q + nq * (size_t)(j + 1), x.col_ptr(j)); continue; }
            Vec f((size_t)sys.n);
            sys.c.expand(q + nq * (size_t)j, f.data(), false);
            std::copy(f.begin(), f.begin() + (std::ptrdiff_t)nf, x.col_ptr(j));
        }
    }
    void narrow(const AlignedMat &x, double *q) const
    {
        const size_t nq = (size_t)sys.unknowns(), nf = (size_t)fine.n;
#pragma omp parallel for schedule(static, 1)
        for (int j = 0; j < x.cols(); j++) {
            if (sys.nodal) {
                const double *from = x.col_ptr(j);
                double *to = q + nq * (size_t)j;
                for (size_t i = 0; i < nf; i++) to[i] = fine.fixed_eff[i] ? 0.0 : from[i];
                continue;
            }
            Vec f((size_t)sys.n, 0.0);
            std::copy(x.col_ptr(j), x.col_ptr(j) + nf, f.begin());
            sys.c.gather(f.data(), q + nq * (size_t)j);
        }
    }
    // unknown -> 3 node + direction, -1: held, or no displacement of a node
    std::vector<int> places() const
    {
        const Model &m = fine.m;
        std::vector<int> own((size_t)(sys.nodal ? fine.n : sys.n), -1);
        for (int k = 0; k < fine.N; k++) {
            const int at = !sys.nodal ? sys.at[(size_t)k] : m.qn[(size_t)k] >= 0 ? 3 * m.qn[(size_t)k] : -1;
            for (int d = 0; d < 3 && at >= 0; d++) own[(size_t)(at + d)] = 3 * k + d;
        }
        std::vector<int> of((size_t)sys.unknowns());
        for (size_t i = 0; i < of.size(); i++) of[i] = !sys.nodal ? own[(size_t)sys.c.free_of[i]] : fine.fixed_eff[i] ? -1 : own[i];
        return of;
    }
    static int polynomials(int b) { return std::min(b, (int)env_num("FS_MODAL_START", 6.0)); }
    // b smooth fields: polynomials of the place in each direction, then random ones. In a symmetric part the polynomials lack
    // whole classes of motions, and of several modes of one frequency a search finds only as many as its start tells apart.
    Eigen::MatrixXd smooth(int b, int polynomials) const
    {
        const Model &m = fine.m;
        const std::vector<int> own = places();
        double lo[3], len = 0.0;
        for (int i = 0; i < 3; i++) {
            double a = m.X[(size_t)i], z = a;
            for (int k = 0; k < fine.N; k++) { a = std::min(a, m.X[3 * (size_t)k + (size_t)i]); z = std::max(z, m.X[3 * (size_t)k + (size_t)i]); }
            lo[i] = 0.5 * (a + z);
            len = std::max(len, 0.5 * (z - a));
        }
        const int unknowns = sys.unknowns();
        Eigen::MatrixXd start(unknowns, b);
#pragma omp parallel for schedule(dynamic, 1)
        for (int j = 0; j < b; j++) {
            std::vector<std::array<int, 3>> powers;
            for (int deg = 0; (int)powers.size() <= j / 3; deg++)
                for (int px = deg; px >= 0; px--)
                    for (int py = deg - px; py >= 0; py--) powers.push_back({px, py, deg - px - py});
            const auto &pw = powers[(size_t)(j / 3)];
            for (int i = 0; i < unknowns; i++) {
                if (sys.nodal && fine.fixed_eff[(size_t)i]) { start(i, j) = 0.0; continue; }
                const int w = own[(size_t)i];
                double v = 0.0;
                if (j >= polynomials || w < 0) v = (double)(((uint32_t)(i + 7 * j + 1) * 2654435761u) >> 16) / 32768.0 - 1.0;
                else if (w % 3 == j % 3) {
                    v = 1.0;
                    for (int d = 0; d < 3; d++)
                        for (int e = 0; e < pw[(size_t)d]; e++) v *= (m.X[3 * (size_t)(w / 3) + (size_t)d] - lo[d]) / len;
                }
                start(i, j) = v;
            }
        }
        return start;
    }
};

// false: the factor would need more memory than FS_MODAL_DIRECT_GB or the solution more time than `budget`; nothing in `out` has
// changed then, and `plan` keeps the analysis for a later call. `trust`: error of one solve up to which the factor serves Lanczos,
// above it Davidson; 0 is always Davidson.
bool solve_modal_direct(const ModalFineOp &fine, bool supported, double lam_first, int nev, double fmin, double fmax, bool verbose, ModalOut &out,
                        double budget, double asked, std::unique_ptr<TetSystem> &plan, const std::function<void(bool)> &openmp, double trust)
{
    if (!plan) plan = std::make_unique<TetSystem>(fine);
    TetSystem &sys = *plan;
    sys.pattern(verbose);
    const int n = sys.n, nq = fine.n;
    thin::Sym &K = sys.K, &M = sys.M;
    thin::Direct &chol = sys.chol;
    const thin::Conditions &c = sys.c;
    const double cost = lanczos_cost(sys, fine.E, nev);
    if (verbose) std::fprintf(stderr, "  modal direct: would take %.4g s, the iteration %.4g s\n", cost, budget);
    if (cost >= std::min(budget, 1e300)) return false;
    const double t2 = omp_get_wtime();
    thin::reduced_values(sys.el, c, sys.stiffness, K, K.val);
    sys.masses();

    // A part that can move freely gets a shift of the size of its first elastic eigenvalue
    const double t3 = omp_get_wtime();
    double shift = supported ? 0.0 : lam_first;
    NoInitVec<double> val;
    for (int round = 0;; round++) {
        val = K.val;
        if (shift > 0.0)
            for (size_t i = 0; i < val.size(); i++) val[i] += shift * M.val[i];
        if (chol.factor(K, val) && chol.weakest() > 1e-14) break;
        // up to 1e6 (held) or 1e8 (free) times lam_first, as before, but in steps of 10: an eigenvalue comes as 1/theta - shift,
        // so each tenfold of the shift past lam_first costs the lowest ones a digit
        if (round == (supported ? 7 : 8)) fail("*FREQUENCY: a piece of the model has neither stiffness nor mass: give its material *ELASTIC and *DENSITY values above zero, or remove the piece");
        shift = shift > 0.0 ? 10.0 * shift : lam_first;
    }
    if (verbose && shift > 10.0 * lam_first)
        std::fprintf(stderr, "  modal direct: shift %.3g times the first eigenvalue: the lowest frequencies are good to about %.0e\n", shift / lam_first, 0.5e-8 * shift / lam_first);
    const double t4 = omp_get_wtime();

    thin::Pencil p;
    p.n = c.nq;
    p.G = [&](const double *x, double *y, int k) { M.apply(x, y, k); };
    p.solve_A = [&](const double *b, double *x, int k) { chol.solve_quick(b, x, k); };
    p.block = (int)env_num("FS_MODAL_LZ_BLOCK", 0.0);
    // The error of a shape; that of an eigenvalue goes with its square. The quick solves are good to 2e-8: enough for the last step too
    const double tol = env_num("FS_MODAL_LZ_TOL", asked < 1e-6 ? 10.0 * asked : 1e-4);
    int polish = 0;
    double noise = 0.0;
    out.shift = shift;
    out.iters = 0;
    Vec u((size_t)n);
    // The entries of K carry rounding of the size of its stiffest motions, and a long thin part has motions 1e13 times softer: a
    // factor then knows them to 1e-3 only, however well its solves are refined with the same K. Strains made element by element
    // from the displacements lose only the root of that. So the products of the fine operator say what the factor is worth. Good to
    // 1e-6, it serves the search by Lanczos, which takes its solves as exact; else it is the preconditioner of block Davidson.
    const FactorFields fields{fine, sys};
    auto products = [&](const double *X, double *AX, double *MX, int k) {
        AlignedMat x, Kx, Mx;
        const size_t N = (size_t)c.nq;
        for (int j = 0; j < k; j += fine.bs_f64) {
            const size_t at = N * (size_t)j;
            x.resize(fine.n, std::min(k - j, fine.bs_f64));
            fields.widen(X + at, x);
            openmp(false);
            if (AX) fine.apply_KM_block(x, Kx, Mx);
            else fine.apply_M_block(x, Mx);
            openmp(true);
            fields.narrow(Mx, MX + at);
            if (!AX) continue;
            fields.narrow(Kx, AX + at);
            if (shift > 0.0)
                for (size_t i = at; i < at + N * (size_t)x.cols(); i++) AX[i] += shift * MX[i];
        }
    };
    auto back = [&](const double *b, double *x, int k) { chol.solve_rough(b, x, k); };
    double worth = 0.0;
    bool careful = !(trust > 0.0);
    if (!careful) {
        const size_t N = (size_t)c.nq;
        Vec b(N), y(N), Ay(N), My(N), z(N);
        for (size_t i = 0; i < N; i++) z[i] = 1.0 + 1e-3 * (double)(i % 7);
        M.apply(z.data(), b.data(), 1);
        back(b.data(), y.data(), 1);
        products(y.data(), Ay.data(), My.data(), 1);
        double all = 0.0, left = 0.0;
        for (size_t i = 0; i < N; i++) { all += y[i] * b[i]; Ay[i] = b[i] - Ay[i]; }
        back(Ay.data(), z.data(), 1);
        for (size_t i = 0; i < N; i++) left += z[i] * Ay[i];
        worth = all > 0.0 ? std::sqrt(std::fabs(left) / all) : 1.0;
        careful = !(worth <= trust);
    }
    // How many eigenvalues of (K, M) lie under s, by Sylvester's law of inertia. The factor exists for definite matrices only, so
    // K - s M gets springs on some nodes E that make it definite: A = K - s M + g E E'. K - s M then has as many negative
    // eigenvalues as the small matrix 1 / g - E' A^-1 E. -1: the springs did not suffice. The factor is A's afterwards.
    double counting = 0.0;
    bool counted = false; // the factor is that of a count
    auto again = [&] {
        if (!counted) return true;
        counted = false;
        val = K.val;
        if (shift > 0.0)
            for (size_t i = 0; i < val.size(); i++) val[i] += shift * M.val[i];
        return chol.factor(K, val);
    };
    auto below = [&](double s, int nodes) {
        const double t = omp_get_wtime();
        const Model &m = fine.m;
        const size_t N = (size_t)c.nq;
        const std::vector<int> own = fields.places();
        std::vector<int> unknown(3 * (size_t)fine.N, -1), some; // some: nodes with an unknown
        Vec one(N, 0.0), M1(N);
        for (size_t i = 0; i < N; i++) {
            if (own[i] < 0) continue;
            unknown[(size_t)own[i]] = (int)i;
            if (own[i] % 3 == 0) one[i] = 1.0;
        }
        for (int k = 0; k < fine.N; k++) if (unknown[3 * (size_t)k] >= 0 || unknown[3 * (size_t)k + 1] >= 0 || unknown[3 * (size_t)k + 2] >= 0) some.push_back(k);
        if (some.empty()) return -1;
        counted = true;
        M.apply(one.data(), M1.data(), 1);
        double mass = 0.0;
        for (size_t i = 0; i < N; i++) mass += one[i] * M1[i];
        // Nodes far from each other: always the one farthest from those before it
        std::vector<double> far(some.size(), 1e300);
        std::vector<int> pins;
        int count = -1;
        for (int round = 0, last = some[0]; round < 3 && count < 0; round++, nodes *= 2) {
            for (int j = (int)pins.size() ? nodes / 2 : 0; j < nodes; j++) {
                size_t next = 0;
                for (size_t i = 0; i < some.size(); i++) {
                    double d = 0.0;
                    for (int e = 0; e < 3; e++) { const double v = m.X[3 * (size_t)some[i] + (size_t)e] - m.X[3 * (size_t)last + (size_t)e]; d += v * v; }
                    far[i] = std::min(far[i], d);
                    if (far[i] > far[next]) next = i;
                }
                if (!(far[next] > 0.0)) break;
                last = some[next];
                for (int d = 0; d < 3; d++) if (unknown[3 * (size_t)last + (size_t)d] >= 0) pins.push_back(unknown[3 * (size_t)last + (size_t)d]);
            }
            const int q = (int)pins.size();
            const double g = 30.0 * s * mass / std::max(1, q / 3); // all of them hold the part 30 times as firmly as its motion at s needs
            for (size_t i = 0; i < val.size(); i++) val[i] = K.val[i] - s * M.val[i];
            for (int i : pins) { // the diagonal entry of a row, whose columns may be kept in blocks
                if (K.first.empty()) {
                    for (int at = K.ptr[(size_t)i]; at < K.ptr[(size_t)i + 1]; at++) if (K.col[(size_t)at] == i) val[(size_t)at] += g;
                    continue;
                }
                const int b = K.block[(size_t)i];
                for (int at = K.bp[(size_t)b]; at < K.bp[(size_t)b + 1]; at++) if (K.bc[(size_t)at] == b) val[(size_t)(K.ptr[(size_t)i] + K.bo[(size_t)at] + i - K.first[(size_t)b])] += g;
            }
            if (!chol.factor(K, val)) continue;
            Eigen::MatrixXd E, Z(c.nq, 8), W(q, q); // eight solves at a time
            for (int at = 0; at < q; at += 8) {
                const int k = std::min(8, q - at);
                E.setZero(c.nq, k);
                for (int j = 0; j < k; j++) E(pins[(size_t)(at + j)], j) = 1.0;
                back(E.data(), Z.data(), k);
                for (int j = 0; j < k; j++) for (int i = 0; i < q; i++) W(i, at + j) = (i == at + j ? 1.0 : 0.0) - g * Z(pins[(size_t)i], j);
            }
            const Eigen::VectorXd w = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(0.5 * (W + W.transpose()), Eigen::EigenvaluesOnly).eigenvalues();
            count = (int)(w.array() < 0.0).count();
            if (verbose) std::fprintf(stderr, "  modal direct: %d modes under %.6g Hz, counted with %d springs, %.2f s\n", count, std::sqrt(s) / FS_TWO_PI, q, omp_get_wtime() - t);
        }
        counting += omp_get_wtime() - t;
        return count;
    };
    const char *way = "Lanczos";
    auto pairs = [&](int want) {
        if (!again()) fail("*FREQUENCY: the stiffness could not be factored a second time"); // it could once
        if (careful) {
            const int b = std::min(c.nq, (want + 7) / 8 * 8); // whole passes over the factor
            Eigen::MatrixXd start = fields.smooth(b, fields.polynomials(b));
            // Below 1e-5 the single precision of K V shows, and an eigenvalue is good to the square of it
            const double end = std::min(1e-4, std::max(1e-5, 100.0 * asked));
            for (int round = 0; round < 4; round++) {
                RitzPairs rp = davidson(c.nq, products, back, std::move(start), want, end, 100, verbose);
                if (!rp.stable || !rp.complete) break;
                thin::Pairs pr;
                pr.steps = rp.steps;
                pr.complete = true;
                // A mode of the same frequency as another can stay unseen, with every residual small. So they are counted: up to a
                // little under the last one, between two of those found.
                double s = 0.0;
                int found = 0;
                if (!rp.theta.empty() && env_num("FS_MODAL_COUNT", 1.0) != 0.0) {
                    s = (1.0 - 1e-3) / rp.theta.back();
                    for (size_t k = rp.theta.size(); k-- > 0;) if (std::fabs(s * rp.theta[k] - 1.0) < 1e-4) s = (1.0 - 2e-4) / rp.theta[k];
                    for (double t : rp.theta) found += s * t > 1.0;
                }
                const int there = found && s > 1.01 * shift ? below(s - shift, 2 * want) : found;
                if (there > found && round < 3) { // on, from those found and new random fields
                    if (!again()) break;
                    out.iters += rp.steps;
                    const int k = (int)rp.X.cols(), all = std::min(c.nq, (k + (there - found) + 8 + 7) / 8 * 8);
                    start = fields.smooth(all + round, 0).rightCols(all);
                    start.leftCols(k) = rp.X;
                    continue;
                }
                if (there > found) fail("*FREQUENCY: " + std::to_string(there) + " modes lie under " + std::to_string(std::sqrt(s - shift) / FS_TWO_PI) + " Hz, but only " + std::to_string(found) + " of them were found; ask for a few more modes");
                way = "Davidson";
                pr.theta = std::move(rp.theta);
                pr.res = std::move(rp.res);
                for (int j = 0; j < (int)rp.X.cols(); j++) pr.x.emplace_back(rp.X.col(j).data(), rp.X.col(j).data() + c.nq);
                return pr;
            }
            careful = false; // no memory for its space, or no end: the other one may do
        }
        way = "Lanczos";
        return thin::largest_pairs(p, want, false, tol, std::max(200, 6 * want));
    };
    for (int want = std::min(c.nq, nev);; want = std::min(c.nq, 2 * want)) {
        const thin::Pairs pr = pairs(want);
        out.iters += pr.steps;
        polish += pr.polish;
        noise = pr.noise;
        out.eigenvalues.clear();
        out.freq_rad.clear();
        out.freq_hz.clear();
        out.rel_res.clear();
        out.modes_q.clear();
        bool past = !pr.complete; // no more to find
        for (size_t k = 0; k < pr.theta.size() && (int)out.eigenvalues.size() < nev; k++) {
            if (!(pr.theta[k] > 1e-14 * pr.theta[0])) { past = true; break; } // a motion without mass
            const double w2 = 1.0 / pr.theta[k] - shift, w = std::sqrt(std::max(w2, 0.0)), hz = w / FS_TWO_PI;
            if (fmin > 0.0 && hz < fmin) continue;
            if (fmax > 0.0 && hz > fmax) { past = true; break; }
            out.eigenvalues.push_back(w2);
            out.freq_rad.push_back(w);
            out.freq_hz.push_back(hz);
            out.rel_res.push_back(pr.res[k]);
            c.expand(pr.x[k].data(), u.data(), false);
            Vec q(u.begin(), u.begin() + nq);
            for (double &v : q) v /= std::sqrt(pr.theta[k]); // x' (K + shift M) x = 1 turned into x' M x = 1
            out.modes_q.push_back(std::move(q));
        }
        if ((int)out.eigenvalues.size() >= nev || past || want >= c.nq) break;
    }
    out.n_converged = (int)out.eigenvalues.size();
    if (verbose)
        std::fprintf(stderr, "  modal direct: pattern %.2f s, order %.2f, matrices %.2f, factor %.2f, %s %.2f (%d steps, count %.2f s, %d more, noise %.1e, solve error %.1e, factor good to %.1e)\n", sys.t_pattern, sys.t_order, t3 - t2, t4 - t3, way,
                     omp_get_wtime() - t4, out.iters, counting, polish, noise, chol.last_error, worth);
    return true;
}

// The preload and the modes of the loaded part with one factor of the unloaded stiffness K0
Preloaded solve_preload_direct(ModalFineOp &fine, TetSystem &sys, PreloadSteps &steps, const std::function<void(bool)> &openmp, double tol, int nev, double fmin, double fmax, bool verbose, ModalOut &out)
{
    auto no = [&](const char *why) { out.fallback = why; return Preloaded::No; };
    auto iterate = [&](const char *why) { steps.pl.iterate = true; return no(why); };
    if (tol < 1e-12) return no("the tolerance is below the round-off of a factor"); // round-off ends the search below: whoever asks for more must hear when it is not reached
    const thin::Conditions &c = sys.c;
    const int unknowns = sys.unknowns();
    const size_t nq = (size_t)unknowns, nf = (size_t)fine.n;
    const FactorFields fields{fine, sys};
    // Once through the factor each time: the static steps are refined below, and the search for the modes uses the true stiffness
    auto back = [&](const double *b, double *x, int k) { sys.chol.solve_rough(b, x, k); };
    double softest = -1.0; // shown by a vector that goes along with the first static solve
    double left = 0.0;
    auto stiff = [&](const AlignedMat &x, AlignedMat &y) {
        openmp(false);
        fine.apply_K_block(x, y);
        openmp(true);
    };
    // Refined with the fine operator: the reactions of a soft part of stiff elements show what one solve leaves.
    // A motion almost without stress hardly shows in the residual, so the last correction must also be small:
    // there are always two solves
    auto refined = [&](const AlignedMat &b, AlignedMat &x) {
        AlignedMat dx(fine.n, 1), Ax(fine.n, 1);
        std::fill(x.col_ptr(0), x.col_ptr(0) + nf, 0.0);
        Vec bq(nq), fq, xq(nq);
        fields.narrow(b, bq.data());
        fq = bq;
        double size = 0.0, last = 1e300, moved = 1.0;
        for (double v : bq) size += v * v;
        for (int pass = 0; pass < 6; pass++) {
            sys.chol.solve_rough(fq.data(), xq.data(), 1, softest < 0.0 ? &softest : nullptr);
            if (!(softest > 1e-14)) return false;
            fields.widen(xq.data(), dx);
            double step = 0.0, all = 0.0;
            for (size_t i = 0; i < nf; i++) {
                const double d = dx.col_ptr(0)[i], v = x.col_ptr(0)[i] += d;
                step += d * d;
                all += v * v;
            }
            moved = step > 0.0 ? std::sqrt(step / all) : 0.0;
            stiff(x, Ax);
            fields.narrow(Ax, fq.data());
            double e = 0.0;
            for (size_t i = 0; i < nq; i++) { fq[i] = bq[i] - fq[i]; e += fq[i] * fq[i]; }
            left = size > 0.0 ? std::sqrt(e / size) : 0.0;
            if (verbose) std::fprintf(stderr, "  preload: residual %.1e, last correction %.1e, after %d solves\n", left, moved, pass + 1);
            if (pass > 0 && (left < 1e-9 || !(left < 0.3 * last))) break;
            last = left;
        }
        return left < 1e-6 && moved < 1e-3;
    };
    auto products = [&](const double *X, double *KX, double *MX, int k) {
        AlignedMat x, Kx, Mx;
        for (int j = 0; j < k; j += fine.bs_f64) { // as many at once as the operator takes in one pass over the elements
            const size_t at = nq * (size_t)j;
            x.resize(fine.n, std::min(k - j, fine.bs_f64));
            fields.widen(X + at, x);
            openmp(false);
            if (KX) fine.apply_KM_block(x, Kx, Mx, sys.nodal);
            else fine.apply_M_block(x, Mx, sys.nodal);
            openmp(true);
            if (KX) fields.narrow(Kx, KX + at);
            fields.narrow(Mx, MX + at);
        }
    };
    // A factor in single precision is off in the softest shapes: of a stiffness of 1e-7 of the largest one only the last digits
    // are left. Those are few, and the first block of the search, the answers to smooth loads, holds them: in its space W the
    // true stiffness corrects them, for the static steps (conjugate gradients on what W leaves) and in the search itself.
    // When those steps do not settle within the time of a factor in double, that one takes over.
    const int b0 = std::min(sys.nodal ? fine.n - (int)fine.fix_dofs.size() : c.nq, (nev + 7) / 8 * 8);
    Eigen::MatrixXd W, KW, solved;
    double off = 0.0;
    auto low = [&]() {
        if (!sys.unloaded_factor()) return false;
        W = fields.smooth(b0, fields.polynomials(b0));
        Eigen::MatrixXd MF(unknowns, b0);
        products(W.data(), nullptr, MF.data(), b0);
        back(MF.data(), W.data(), b0);
        KW.resize(unknowns, b0);
        Eigen::MatrixXd B = slab_tn(unknowns, W.data(), b0, MF.data(), b0);
        products(W.data(), KW.data(), MF.data(), b0);
        Eigen::MatrixXd H = slab_tn(unknowns, W.data(), b0, MF.data(), b0);
        MF.resize(0, 0);
        Eigen::MatrixXd G = slab_tn(unknowns, W.data(), b0, KW.data(), b0);
        if (!G.allFinite() || !(G.diagonal().minCoeff() > 0.0)) return false;
        // The digits lost make a motion without stiffness look held, and W has it only as well as those digits allow. One more
        // step (the best of the softest shape x of W and the factor's answer d to K x) tells it: what is held keeps its stiffness,
        // a motion without one loses most of the little that is left. The factor in double then says that the part is not held
        {
            const Eigen::VectorXd dm = H.diagonal().cwiseSqrt().cwiseInverse();
            H = (dm.asDiagonal() * (0.5 * (H + H.transpose())) * dm.asDiagonal()).eval();
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> em(H);
            int drop = 0;
            while (drop < b0 && !(em.eigenvalues()(drop) > 1e-10 * em.eigenvalues()(b0 - 1))) drop++;
            if (em.info() != Eigen::Success || drop == b0) return false;
            const Eigen::MatrixXd Q = dm.asDiagonal() * em.eigenvectors().rightCols(b0 - drop) * em.eigenvalues().tail(b0 - drop).cwiseSqrt().cwiseInverse().asDiagonal();
            H = Q.transpose() * G * Q;
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ek(0.5 * (H + H.transpose()));
            const Eigen::MatrixXd y = Q * ek.eigenvectors().col(0);
            Vec x(nq), Kx(nq);
            slab_nn(unknowns, W.data(), b0, y, 0.0, x.data());
            slab_nn(unknowns, KW.data(), b0, y, 0.0, Kx.data());
            Vec d(nq), Kd(nq), Md(nq);
            back(Kx.data(), d.data(), 1);
            products(d.data(), Kd.data(), Md.data(), 1);
            double xKx = 0.0, xKd = 0.0, dKd = 0.0, xMd = 0.0, dMd = 0.0; // x' M x = 1
            for (size_t i = 0; i < nq; i++) {
                xKx += x[i] * Kx[i];
                xKd += x[i] * Kd[i];
                dKd += d[i] * Kd[i];
                xMd += x[i] * Md[i];
                dMd += d[i] * Md[i];
            }
            const double m = dMd - xMd * xMd;
            double least = xKx;
            if (m > 1e-12 * dMd) {
                const double b = (xKd - xMd * xKx) / std::sqrt(m), c = (dKd - 2.0 * xMd * xKd + xMd * xMd * xKx) / m;
                least = 2.0 * (xKx * c - b * b) / (xKx + c + std::hypot(xKx - c, 2.0 * b)); // the smaller eigenvalue
            }
            if (verbose) std::fprintf(stderr, "  preload: one more step leaves %.1e of the stiffness of the softest shape\n", least / xKx);
            if (!(least > 0.1 * xKx)) return false;
        }
        const Eigen::VectorXd d = G.diagonal().cwiseSqrt().cwiseInverse();
        G = (d.asDiagonal() * (0.5 * (G + G.transpose())) * d.asDiagonal()).eval();
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
        const auto &w = es.eigenvalues();
        auto beyond = [&](double least) { // K-orthonormal combinations of the answers
            int drop = 0;
            while (drop < b0 && !(w(drop) > least * w(b0 - 1))) drop++;
            return Eigen::MatrixXd(d.asDiagonal() * es.eigenvectors().rightCols(b0 - drop) * w.tail(b0 - drop).cwiseSqrt().cwiseInverse().asDiagonal());
        };
        // Where the answers nearly cancel each other their rounding is left, and says nothing of the factor
        Eigen::MatrixXd Z = beyond(1e-2);
        B = (Z.transpose() * (0.5 * (B + B.transpose())) * Z).eval(); // the identity, if the factor is exact
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eb(B, Eigen::EigenvaluesOnly);
        if (eb.info() != Eigen::Success || !(eb.eigenvalues()(0) > 0.0)) return false;
        off = std::max(eb.eigenvalues()(B.cols() - 1), 1.0 / eb.eigenvalues()(0)) - 1.0;
        if (verbose) std::fprintf(stderr, "  preload: factor in single precision, off by up to %.1e in %d soft shapes\n", off, (int)B.cols());
        solved = W;
        Z = beyond(1e-10);
        slab_nn(unknowns, W.data(), b0, Z, 0.0, W.data());
        slab_nn(unknowns, KW.data(), b0, Z, 0.0, KW.data());
        W.conservativeResize(Eigen::NoChange, Z.cols());
        KW.conservativeResize(Eigen::NoChange, Z.cols());
        return true;
    };
    auto high = [&]() {
        if (verbose) std::fprintf(stderr, "  preload: factor in double precision\n");
        for (auto *A : {&W, &KW, &solved}) A->resize(0, 0);
        sys.chol = thin::Direct();
        return sys.unloaded_factor();
    };
    // Conjugate gradients (Polak-Ribiere: the factor rounds) on what is K-orthogonal to W. r' z is the error in the norm of the
    // energy, squared, and so what the stresses are off by.
    //   R. A. Nicolaides, Deflation of conjugate gradients with applications to boundary value problems, SIAM J. Numer. Anal. 24 (1987)
    auto gradients = [&](const AlignedMat &b, AlignedMat &x) {
        const int k = (int)W.cols();
        AlignedMat px(fine.n, 1), Kpx(fine.n, 1);
        Vec sum(nq, 0.0), r(nq), z(nq), p(nq, 0.0), Kp(nq);
        fields.narrow(b, r.data());
        const auto dot = [&](const Vec &u, const Vec &v) {
            double s = 0.0;
            for (size_t i = 0; i < nq; i++) s += u[i] * v[i];
            return s;
        };
        const Eigen::MatrixXd first = slab_tn(unknowns, W.data(), k, r.data(), 1);
        slab_nn(unknowns, W.data(), k, first, 1.0, sum.data());
        const double energy0 = first.squaredNorm();
        slab_nn(unknowns, KW.data(), k, -first, 1.0, r.data());
        double energy = energy0, rz_old = 0.0, al = 0.0;
        bool done = false;
        std::string log;
        for (int it = 0; it < 20; it++) { // the time of a factor in double
            back(r.data(), z.data(), 1);
            const double rz = dot(r, z);
            if (!std::isfinite(rz)) break;
            left = std::fabs(rz) > 0.0 ? std::sqrt(std::fabs(rz) / std::max(energy, std::fabs(rz))) : 0.0;
            char t[24];
            std::snprintf(t, sizeof t, " %.1e", left);
            log += t;
            if (it == 7 && left > 1e-4) break; // at the pace so far the rest takes longer than the other factor
            const double be = rz_old > 0.0 ? -al * dot(Kp, z) / rz_old : 0.0;
            slab_nn(unknowns, W.data(), k, -slab_tn(unknowns, KW.data(), k, z.data(), 1), 1.0, z.data());
            if (left < 1e-5) { // z is the rest but for the error of the factor
                for (size_t i = 0; i < nq; i++) sum[i] += z[i];
                done = true;
                break;
            }
            if (!(rz > 0.0)) break;
            for (size_t i = 0; i < nq; i++) p[i] = z[i] + be * p[i];
            fields.widen(p.data(), px);
            stiff(px, Kpx);
            fields.narrow(Kpx, Kp.data());
            const double pKp = dot(p, Kp);
            if (!(pKp > 0.0)) break;
            al = rz / pKp;
            rz_old = rz;
            energy += al * rz;
            for (size_t i = 0; i < nq; i++) { sum[i] += al * p[i]; r[i] -= al * Kp[i]; }
        }
        if (verbose) std::fprintf(stderr, "  preload: error%s\n", log.c_str());
        if (done) fields.widen(sum.data(), x);
        return done;
    };
    const double t0 = now_s();
    if (!(sys.chol.single && low()) && !(sys.chol.single ? high() : sys.unloaded_factor())) return iterate("the part is not held: no factor of its stiffness");
    const double t2 = now_s();
    fs::pool::pool().tidy(); // the room of the update matrices
    fs::mem::mark("modal: factor");
    auto solve = [&](const AlignedMat &b, AlignedMat &x) {
        if (sys.chol.single && gradients(b, x)) return true;
        return !(sys.chol.single && !high()) && refined(b, x);
    };
    if (!steps.run(solve, [](bool) {})) return iterate("the preload did not settle with a factor");
    for (auto *A : {&W, &KW}) A->resize(0, 0);
    if (!sys.chol.single && softest < 0.0 && !(sys.chol.weakest() > 1e-14)) return iterate("the part is not held: a pivot of its factor is zero"); // no static step
    sys.drop_matrix();
    const double t3 = now_s();
    fine.add_preload(steps.u, std::move(steps.pl.soft));
    const double t4 = now_s();
    fs::pool::pool().tidy();
    fs::mem::mark("modal: loaded");

    out.iters = 0;
    out.shift = 0.0;
    Vec u((size_t)sys.n);
    const int free = sys.nodal ? fine.n - (int)fine.fix_dofs.size() : c.nq;
    for (int want = std::min(free, nev);; want = std::min(free, 2 * want)) {
        const int b = std::min(free, (want + 7) / 8 * 8); // whole passes over the factor
        // The error of a shape, 1e-4 at the usual tolerance
        const bool again = solved.cols() != b;
        const RitzPairs rp = davidson(unknowns, products, back, again ? fields.smooth(b, fields.polynomials(b)) : std::move(solved), want, std::min(1e-4, 100.0 * tol), 100, verbose, !again);
        solved.resize(0, 0);
        if (!rp.stable || !rp.complete) return no(rp.stable ? "the modes did not settle with a factor" : "the part is not stable under the preload");
        out.iters += rp.steps;
        for (auto *v : {&out.eigenvalues, &out.freq_rad, &out.freq_hz, &out.rel_res}) v->clear();
        out.modes_q.clear();
        bool past = false;
        for (size_t k = 0; k < rp.theta.size() && (int)out.eigenvalues.size() < nev; k++) {
            if (!(rp.theta[k] > 1e-14 * rp.theta[0])) { past = true; break; } // a motion without mass
            const double w = std::sqrt(1.0 / rp.theta[k]), hz = w / FS_TWO_PI;
            if (fmin > 0.0 && hz < fmin) continue;
            if (fmax > 0.0 && hz > fmax) { past = true; break; }
            out.eigenvalues.push_back(1.0 / rp.theta[k]);
            out.freq_rad.push_back(w);
            out.freq_hz.push_back(hz);
            out.rel_res.push_back(rp.res[k] * rp.res[k]); // the error of the eigenvalue
            const double *x = rp.X.col((Eigen::Index)k).data();
            if (!sys.nodal) { c.expand(x, u.data(), false); x = u.data(); }
            Vec q(x, x + fine.n);
            for (double &v : q) v *= w; // x' K x = 1 turned into x' M x = 1
            out.modes_q.push_back(std::move(q));
        }
        if ((int)out.eigenvalues.size() >= nev || past || want >= free) break;
    }
    out.n_converged = (int)out.eigenvalues.size();
    fs::mem::mark("modal: search");
    if (verbose)
        std::fprintf(stderr, "  preload direct: pattern %.2f s, order %.2f, matrix and factor %.2f (%s %.1e), static %.2f, loaded operator %.2f, modes %.2f\n",
                     sys.t_pattern, sys.t_order, t2 - t0, sys.chol.single ? "single, off by" : "softest", sys.chol.single ? off : softest, t3 - t2, t4 - t3, now_s() - t4);
    return Preloaded::WithModes;
}

// Seconds by counts (direct_cost.hpp) of the three ways to the modes of a loaded part. The factor, once its pattern is known:
static double loaded_columns(int nev) { return 16.0 + 5.0 * nev; }
double loaded_cost(const TetSystem &sys, int elements, int nev)
{
    return sys.fits() ? direct_cost(sys.unknowns(), sys.flops, sys.entries, elements, loaded_columns(nev), loaded_rates()) : 1e300;
}
// and before: at least this, with the time to find the pattern and the order
static double loaded_bound(int n, int elements, int nev)
{
    return direct_floor(n, elements, loaded_columns(nev), loaded_rates()) + loaded_rates().order * n;
}
// The iteration, if the static step takes `its`. The modes have the same preconditioner: 8 steps after 16 iterations, 15 after 33,
// each on a block of vectors that shrinks to about 0.6 of its first width.
static double loaded_iteration(int n, double its, int nev) { return 55e-9 * n * (its + std::max(6.0, 0.45 * its) * 0.6 * (nev + 4)); }
// An element of next to no height makes its diagonal so large that the smoother of the iteration does nothing there. One of 27,000
// below a twentieth of its longest edge takes the modes from 7 steps to 28, five to 457. The static iterations foretell little of it.
struct ElementShape {
    double edge = 0.0, area = 0.0, six_v = 0.0; // squares of the longest edge and of twice the largest face; six times the volume
};
static ElementShape shape_of(const Model &m, int e)
{
    Eigen::Vector3d x[4];
    for (int a = 0; a < 4; a++) x[a] = Eigen::Map<const Eigen::Vector3d>(&m.X[3 * (size_t)m.tets[10 * (size_t)e + (size_t)a]]);
    ElementShape s;
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < a; b++) s.edge = std::max(s.edge, (x[a] - x[b]).squaredNorm());
        const Eigen::Vector3d &o = x[(a + 2) % 4];
        s.area = std::max(s.area, (x[(a + 1) % 4] - o).cross(x[(a + 3) % 4] - o).squaredNorm());
    }
    s.six_v = std::fabs((x[1] - x[0]).cross(x[2] - x[0]).dot(x[3] - x[0]));
    return s;
}
int count_slivers(const Model &m, double least)
{
    int found = 0;
#pragma omp parallel for schedule(static) reduction(+ : found)
    for (int e = 0; e < m.n_elems; e++) {
        const ElementShape s = shape_of(m, e);
        found += s.six_v * s.six_v < least * least * s.area * s.edge;
    }
    return found;
}
// The steps an iteration will take by the shape of the elements. A flat tet4 is too stiff in bending by about the square of
// longest edge over height (1 = regular), and the preconditioner stands on tet4s. With the mean of that square over the volume
// plates took 15 to 19 steps at 5, 60 to 85 at 18, about 400 at 100: four times the mean. A few slivers have no volume and do
// not show here.
double steps_by_shape(const Model &m)
{
    double sum = 0.0, vol = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum, vol)
    for (int e = 0; e < m.n_elems; e++) {
        const ElementShape s = shape_of(m, e);
        vol += s.six_v;
        sum += std::min(s.edge * s.area / (1.5 * std::max(s.six_v, 1e-300)), 2500.0 * s.six_v);
    }
    return 4.0 * sum / std::max(vol, 1e-300);
}
// The least an iteration has taken with slivers, one or many: 13 to 21 us for an unknown with 4 and 6 modes
double loaded_slivers(int n, int nev) { return loaded_iteration(n, 70.0, nev); }
// The general solver, on parts of 140,000 to 420,000 unknowns 30 to 145 us for each
double loaded_general(int n) { return 40e-6 * n; }

// The static steps before the modes, then their stress in the fine operator and the coarse matrix
// The levels of the iteration go when the factor takes over
Preloaded solve_preload(ModalFineOp &fine, std::unique_ptr<CoarseModalData> &cm_, std::unique_ptr<ModalPrecond> &pre_, ModalPreload &pl, std::unique_ptr<TetSystem> &sys, int threads, double tol, int nev, double fmin, double fmax, bool verbose, ModalOut &out)
{
    CoarseModalData &cm = *cm_;
    ModalPrecond &pre = *pre_;
    const bool team = fsspin::threads() > 1;
    // the team of the iteration sleeps while OpenMP has the threads
    auto openmp = [&](bool on) { if (team) { fsspin::park(on); omp_set_num_threads(on ? threads : 1); } };
    const double t0 = now_s();
    const int direct = pl.iterate ? 0 : (int)env_num("FS_MODAL_DIRECT", 1.0); // 0 = never, 1 = when it is faster, 2 = at once
    double expected = -1.0;
    const double general = loaded_general(fine.n);
    auto rival = [&]() {
        if (expected >= 0.0) return expected;
        openmp(true);
        if (!sys) sys = std::make_unique<TetSystem>(fine);
        sys->pattern(verbose, true);
        expected = loaded_cost(*sys, fine.E, nev);
        openmp(false);
        if (verbose) std::fprintf(stderr, "  preload: %.4g s expected with a factor, %.2f s with the general solver\n", expected, general);
        return expected;
    };
    auto wins = [&](double all) { // all: iterations of the static step
        const double here = loaded_iteration(fine.n, all, nev);
        return here > 2.0 * loaded_bound(fine.n, fine.E, nev) && // the question alone costs a tenth of the way with a factor
                here > std::min(rival(), general);
    };
    PreloadSteps steps(fine, pl);
    pre.init_smoother(0.0);
    pre.setup_eq_schur();
    int its = 0, last = 0;
    const std::function<bool(double)> ask = direct == 1 ? std::function<bool(double)>(wins) : nullptr;
    const bool done = !(direct == 2 && rival() < 1e30) && steps.run([&](const AlignedMat &b, AlignedMat &x) {
        last = solve_static(fine, pre, b, x, std::min(1e-8, tol), 1000, ask);
        its += std::max(last, 0);
        return last >= 0;
    }, openmp);
    if (!done) {
        if (last == -1 && direct > 0) rival();
        if (verbose) std::fprintf(stderr, "  preload: iterations given up after %.3f s (%d)\n", now_s() - t0, last);
        if (!sys || !sys->fits() || (direct != 2 && expected > general)) {
            out.fallback = last == -1 ? "the iteration of the preload did not settle" : "by its counts the general solver is faster";
            return Preloaded::No;
        }
        pre_.reset();
        cm_.reset();
        openmp(true);
        const Preloaded got = solve_preload_direct(fine, *sys, steps, openmp, tol, nev, fmin, fmax, verbose, out);
        openmp(false);
        pl.u_base = std::move(steps.u);
        return got;
    }
    const double t1 = now_s();
    openmp(true);
    fs::pool::pool().tidy(); // the blocks of the static step
    fine.add_preload(steps.u, std::move(pl.soft));
    cm.add_preload(fine);
    // Kc is the stiffness of the loaded part in a smaller space. Without a factor the part has buckled there and so also in the full space
    const bool stable = !pre.use_chol || pre.chol.factor(cm.Kc);
    fs::pool::pool().tidy();
    openmp(false);
    pl.u_base = std::move(steps.u);
    if (verbose) std::fprintf(stderr, "  preload: %d iterations %.3f s, stress stiffness %.3f s%s\n", its, t1 - t0, now_s() - t1, stable ? "" : ", not stable");
    if (!stable) out.fallback = "the part is not stable under the preload";
    return stable ? Preloaded::Yes : Preloaded::No;
}

} // namespace modal_parts
} // namespace fs
