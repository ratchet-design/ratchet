// Native matrix-free Modal (*FREQUENCY) solver:
// - Exact CalculiX 4-GP C3D10 consistent mass & stiffness (single & multi-material, affine & curved)
// - Full constraints: *BOUNDARY (incl. step BCs), *RIGID BODY, *EQUATION, *TRANSFORM, *SPRING, exact *TIE elimination
// - Coarse tet4 eigen-initialization (sparse Cholesky multi-RHS shift-invert or coarse AMG LOBPCG)
// - Block-batched AVX2 FP64 K*V & M*V + FP32 p-MG V-cycle preconditioner + SVQB Block LOBPCG
#include "modal_dev.hpp"
#include "gpu_size.hpp"

namespace fs {
using namespace modal_parts;

// rn(c) = |K x - ev(c) M x| for the columns c of cols (null: the first nc), on the T threads of the team.
static void residual_norms(const AlignedMat &KX, const AlignedMat &MX, const Eigen::VectorXd &ev, const int *cols, int nc, int T, Eigen::VectorXd &rn)
{
    const int n = (int)KX.rows();
    std::vector<double> acc((size_t)T * (size_t)nc, 0.0);
    auto part = [&](int t) {
        int lo, hi;
        split_range_al8(n, t, T, lo, hi);
        if (hi <= lo) return;
        double *at = &acc[(size_t)t * (size_t)nc];
        for (int j = 0; j < nc; j++) {
            const int c = cols ? cols[j] : j;
            const double e = ev(c);
            const double *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
            double dr = 0.0;
            for (int i = lo; i < hi; i++) { const double r = kp[i] - e * mp[i]; dr += r * r; }
            at[j] = dr;
        }
    };
    fsspin::pfor(T, part);
    for (int j = 0; j < nc; j++) {
        double dr = 0.0;
        for (int t = 0; t < T; t++) dr += acc[(size_t)t * (size_t)nc + (size_t)j];
        rn(cols ? cols[j] : j) = std::sqrt(dr);
    }
}

ModesCheck check_modes(const ModalOut &out, double shift, const std::function<void(const Eigen::MatrixXd &, Eigen::MatrixXd &, Eigen::MatrixXd &)> &products,
                       const std::function<double(const Eigen::MatrixXd &)> &energy)
{
    ModesCheck c;
    const int k = (int)out.modes_q.size();
    if (k == 0) return c;
    const int n = (int)out.modes_q[0].size();
    double top = shift, low = 0.0;
    for (double v : out.eigenvalues) { top = std::max(top, std::fabs(v)); low = std::min(low, v); }
    if (!(top > 0.0)) top = 1.0;
    // With s for the rigid modes, x solves (K + s M) x = size^2 M x. The sums: x / size and x size, a weight of its own for each mode
    const double s = std::max({shift, 1e-6 * top, -2.0 * low});
    Eigen::MatrixXd V(n, 2), KV, MV;
    Eigen::VectorXd weight(k), size(k);
    for (int j = 0; j < k; j++) {
        weight(j) = (j * 5 % 7 & 1 ? -1.0 : 1.0) * (1.0 + 0.618 * j - std::floor(0.618 * j));
        size(j) = std::sqrt(out.eigenvalues[(size_t)j] + s);
    }
    const bool team = fsspin::threads() > 1;
    const int T = n < 4096 ? 1 : team ? fsspin::threads() : std::max(1, omp_get_max_threads());
    auto rows = [&](auto &&fn) { // fn(thread, first row, rows) on pieces that fit the cache
        auto run = [&](int t) {
            const int hi = (int)((long long)n * (t + 1) / T);
            for (int a = (int)((long long)n * t / T); a < hi; a += 512) fn(t, a, std::min(512, hi - a));
        };
        if (T == 1) run(0);
        else if (team) fsspin::pfor(T, run);
        else {
#pragma omp parallel for schedule(static, 1) num_threads(T)
            for (int t = 0; t < T; t++) run(t);
        }
    };
    using Col = Eigen::Map<const Eigen::VectorXd>;
    rows([&](int, int a, int len) {
        auto v = V.middleRows(a, len);
        v.setZero();
        for (int j = 0; j < k; j++) {
            const Col x(out.modes_q[(size_t)j].data() + a, len);
            v.col(0) += (weight(j) / size(j)) * x;
            v.col(1) += (weight(j) * size(j)) * x;
        }
    });
    products(V, KV, MV);
    std::vector<Eigen::MatrixXd> part((size_t)T, Eigen::MatrixXd::Zero(k, 3));
    Eigen::MatrixXd R(n, 1);
    rows([&](int t, int a, int len) {
        for (int j = 0; j < k; j++) {
            const Col x(out.modes_q[(size_t)j].data() + a, len);
            part[(size_t)t](j, 0) += x.dot(MV.col(0).segment(a, len));
            part[(size_t)t](j, 1) += x.dot(MV.col(1).segment(a, len));
            part[(size_t)t](j, 2) += x.dot(KV.col(0).segment(a, len));
        }
        R.col(0).segment(a, len) = KV.col(0).segment(a, len) + s * MV.col(0).segment(a, len) - MV.col(1).segment(a, len);
    });
    for (int t = 1; t < T; t++) part[0] += part[(size_t)t];
    auto larger = [](double &a, double b) { if (!(b <= a)) a = b; }; // keeps a NaN
    for (int j = 0; j < k; j++) {
        // the first sum makes round-off against the lower modes large, the second that against the higher ones
        const double below = std::fabs(part[0](j, 0) * size(j) - weight(j)), above = std::fabs(part[0](j, 1) / size(j) - weight(j));
        larger(c.mass, below < above ? below : above);
        larger(c.value, std::fabs(part[0](j, 2) / size(j) - weight(j) * out.eigenvalues[(size_t)j] / (size(j) * size(j))));
    }
    c.rest = std::sqrt(energy(R) / weight.squaredNorm());
    return c;
}

ModalDevMaker modal_parts::modal_dev_maker = nullptr;
bool (*modal_parts::modal_dev_open)() = nullptr;
void (*modal_parts::modal_dev_warm)() = nullptr;
std::unique_ptr<CholHelp> (*modal_parts::modal_dev_chol)() = nullptr;

// use_dev: the steps may run on the GPU. Throws ModalDevError when that fails; the CPU then starts anew
// The first *FREQUENCY step, -1 without one
static int frequency_step(const Model &m)
{
    for (size_t s = 0; s < m.step_data.size(); s++)
        if (m.step_data[s].is_frequency) return (int)s;
    return -1;
}

// What the *FREQUENCY step asks for
static int modes_wanted(const Model &m, int s_freq)
{
    return s_freq >= 0 ? m.step_data[(size_t)s_freq].freq_nev : 1;
}

static ModalOut solve_modal_once(const Model &m, const ModalOpts &opts, ModalPreload *pl, bool use_dev = false)
{
    const double t0 = now_s();
    if (m.has_contact) refuse("natural frequencies with contact need a preload: put a *STATIC step before the *FREQUENCY step and write *STEP, PERTURBATION there, or connect the parts with *TIE");

    const int s_freq = frequency_step(m);
    const int nev_req = modes_wanted(m, s_freq);
    const double fmin = s_freq >= 0 ? m.step_data[(size_t)s_freq].freq_fmin : 0.0;
    const double fmax = s_freq >= 0 ? m.step_data[(size_t)s_freq].freq_fmax : 0.0;
    if (nev_req < 1) fail("*FREQUENCY: ask for at least one natural frequency");

    const std::vector<char> &step_fixed = (s_freq >= 0 && m.step_data[(size_t)s_freq].has_step_bc)
                                          ? m.step_data[(size_t)s_freq].fixed : m.fixed;

    ModalOut out;
    out.nev_requested = nev_req;

    ModalProf prof;
    prof.on = (std::getenv("FS_MODAL_PROF") && std::atoi(std::getenv("FS_MODAL_PROF")) != 0);

    // 1. Build constraints (exact *TIE elimination, linear *SPRING, *EQUATION projector) & fine operator
    double t_lap = now_s();
    fs::mem::Scope ms("modal_fine");
    TieElim tie;
    tie.build(m, step_fixed);
    LinearSprings spr;
    spr.build(m);
    EqProj eq;
    // Build fine operator first so fixed_eff includes tie-eliminated and zero-diag DOFs
    ModalFineOp fine(m, step_fixed, tie, spr, eq);
    eq.build(m, fine.fixed_eff);
    prof.fine_build = now_s() - t_lap;

    int n_free_eff = 0;
    for (int i = 0; i < fine.n; i++) if (!fine.fixed_eff[i]) n_free_eff++;
    n_free_eff = std::max(0, n_free_eff - eq.rank);
    out.n_dof = n_free_eff;
    if (n_free_eff == 0) fail("*FREQUENCY: every node of the part is held, so nothing can vibrate: remove some of the supports");

    // Tiny model fast path: exact dense generalized eigensolve (exact even when M is rank-deficient on 1-tet meshes!)
    const int dense_max = (int)env_num("FS_MODAL_DENSE_MAX", 60);
    if (n_free_eff <= std::max(dense_max, 2 * nev_req + 6)) {
        if (pl) return out;
        std::vector<double> evals;
        Eigen::MatrixXd Xd;
        const int want = (fmin > 0.0 || fmax > 0.0) ? n_free_eff : std::min(nev_req, n_free_eff);
        if (!solve_modal_dense(fine, want, evals, Xd)) fail("the natural frequencies could not be computed: check the material values, their units and the loads, then mesh the part again without very thin or flat elements");
        out.t_setup = now_s() - t0;
        const double tp0 = now_s();
        const double lmin_cut = (fmin > 0.0) ? (FS_TWO_PI * fmin) * (FS_TWO_PI * fmin) : -1e300;
        const double lmax_cut = (fmax > 0.0) ? (FS_TWO_PI * fmax) * (FS_TWO_PI * fmax) : 1e300;
        Eigen::MatrixXd KX, MX;
        fine.apply_KM_block(Xd, KX, MX);
        const double lhi = !evals.empty() ? std::max(std::fabs(evals.back()), 1e-30) : 1.0;
        for (size_t k = 0; k < evals.size() && (int)out.eigenvalues.size() < nev_req; k++) {
            const double lam = evals[k];
            if (lam < lmin_cut || lam > lmax_cut) continue;
            const double rad = lam > 0.0 ? std::sqrt(lam) : 0.0;
            const double hz = rad / FS_TWO_PI;
            const double rn = (KX.col((Eigen::Index)k) - lam * MX.col((Eigen::Index)k)).norm();
            const double dn = std::max(KX.col((Eigen::Index)k).norm(), std::max(std::fabs(lam), 1e-4 * lhi) * MX.col((Eigen::Index)k).norm());
            out.eigenvalues.push_back(lam);
            out.freq_rad.push_back(rad);
            out.freq_hz.push_back(hz);
            out.rel_res.push_back(dn > 0.0 ? rn / dn : 0.0);
            Vec mq((size_t)fine.n);
            std::memcpy(mq.data(), Xd.col((Eigen::Index)k).data(), (size_t)fine.n * sizeof(double));
            out.modes_q.push_back(std::move(mq));
        }
        out.n_converged = (int)out.eigenvalues.size();
        out.iters = 1;
        compute_modal_postproc(m, fine, out);
        out.t_post = now_s() - tp0;
        out.way = "dense";
        out.info = "dense exact eigensolve (" + std::to_string(n_free_eff) + " free DOFs)\n";
        return out;
    }

    std::unique_ptr<TetSystem> plan; // one factor for the preload and the modes
    // Before the modes leave: their residual in the energy of the diagonal and of the coarse mesh, both below what it is worth in truth
    // times a small number, so that a good shape is never refused
    std::unique_ptr<CoarseModalData> cm_own; // the levels of the iteration; solve_preload() may end them
    std::unique_ptr<ModalPrecond> pre_own;
    auto good = [&](double shift) {
        const double t = now_s();
        const ModesCheck c = check_modes(out, shift, [&](const Eigen::MatrixXd &V, Eigen::MatrixXd &KV, Eigen::MatrixXd &MV) { fine.apply_KM_block(V, KV, MV); },
            [&](const Eigen::MatrixXd &r) {
                double e = 0.0;
                const double *v = r.data(), *d = fine.diag_k.data();
                for (int i = 0; i < fine.n; i++)
                    if (d[i] > 0.0 && !fine.fixed_eff[(size_t)i]) e += v[i] * v[i] / d[i];
                if (pre_own && pre_own->use_chol && pre_own->chol.ok) {
                    Eigen::MatrixXd rc, ec;
                    cm_own->restrict_block(r, rc);
                    pre_own->chol.solve_block(rc, ec);
                    e += rc.col(0).dot(ec.col(0));
                }
                return e;
            });
        const double most = 3e-3 * std::max(1.0, std::sqrt(opts.tol / 1e-6));
        if (opts.verbose) std::fprintf(stderr, "  check of the modes: mass %.1e, values %.1e, rest %.1e of %.1e, %.2f ms\n", c.mass, c.value, c.rest, most, 1e3 * (now_s() - t));
        return c.ok(most);
    };
    auto by_factor = [&]() {
        const double tp0 = now_s();
        out.way = "factor";
        if (!good(0.0)) {
            pl->done = false;
            out.fallback = "the modes with a factor failed their check";
            return;
        }
        out.t_setup = 0.0;
        out.t_solve = tp0 - t0;
        compute_modal_postproc(m, fine, out);
        out.t_post = now_s() - tp0;
        out.info = "One factor of the unloaded stiffness, block Davidson for the loaded part\n";
    };
    // The choice comes before the pattern and the order of a factor, which take longer than the iteration needs in all: a mesh with
    // slivers takes the factor, any other starts the iteration, and its first static iterations tell what the modes will take.
    if (pl && !pl->iterate && env_num("FS_MODAL_DIRECT", 1.0) == 1.0 && count_slivers(m, 0.05) > 0) {
        const int threads = omp_get_max_threads();
        const bool team = fsspin::threads() > 1;
        plan = std::make_unique<TetSystem>(fine);
        plan->pattern(opts.verbose, true);
        const double expected = loaded_cost(*plan, fine.E, nev_req);
        if (expected < std::min(loaded_slivers(fine.n, nev_req), loaded_general(fine.n))) {
            if (opts.verbose) std::fprintf(stderr, "  preload: slivers, %.2f s expected with a factor\n", expected);
            auto openmp = [&](bool on) { if (team) { fsspin::park(on); omp_set_num_threads(on ? threads : 1); } };
            openmp(true);
            PreloadSteps steps(fine, *pl);
            const Preloaded got = solve_preload_direct(fine, *plan, steps, openmp, opts.tol, nev_req, fmin, fmax, opts.verbose, out);
            openmp(false);
            omp_set_num_threads(threads);
            pl->u_base = std::move(steps.u);
            if (got == Preloaded::WithModes) {
                pl->done = true;
                by_factor();
            }
            return out;
        }
    }

    // How many modes to compute. fmin may ask for more once the coarse modes are known
    int nev_work = std::min(nev_req, n_free_eff);
    const int n_extra_def = std::min(std::max(3, nev_work / 8), 4);
    const int n_extra = std::max(1, (int)env_num("FS_MODAL_EXTRA", n_extra_def));
    // The GPU gets ready beside the coarse mesh and its factor
    bool dev_fast = opts.tol >= env_num("FS_MODAL_F32_TOL", 5e-7);
    std::unique_ptr<ModalDev> dev;
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (use_dev && !tie.active && !spr.active && !eq.active && !m.has_transform && !m.has_aniso && !m.has_law && fine.fast_direct && !fine.linked &&
        env_num("FS_MODAL_PREPROJ_W", 0.0) == 0.0)
        dev = modal_dev_maker(fine, std::min(n_free_eff, nev_work + n_extra), dev_fast, opts.verbose);
#endif

    // While the driver opens it compiles on the same cores, and both slow each other: OpenMP keeps two threads more than there are cores
    // until then. 0: all of them
    struct Hold {
        int all = omp_get_max_threads();
        bool on = false;
        void take(int most) { if (most > 0 && most < all) { on = true; omp_set_num_threads(most); } }
        void look(bool end) { if (on && (end || modal_dev_open())) { on = false; omp_set_num_threads(all); } }
        ~Hold() { look(true); }
    } hold;
    if (dev && modal_dev_open && !modal_dev_open()) hold.take((int)env_num("FS_MODAL_OCL_THREADS", hold.all / 2 + 2));

    // 2. Assemble coarse tet4 Kc & Mc
    t_lap = now_s();
    fs::mem::mark("modal: fine");
    ms.set("modal_coarse");
    cm_own = std::make_unique<CoarseModalData>();
    CoarseModalData &cm = *cm_own;
    cm.build(m, step_fixed, tie, spr);
    prof.coarse_build = now_s() - t_lap;

    const int nc = cm.Kc.n;
    const int chol_max = (int)env_num("FS_MODAL_CHOL_MAX", 100000);
    const std::string csolve_env = std::getenv("FS_MODAL_COARSE_SOLVE") ? std::getenv("FS_MODAL_COARSE_SOLVE") : "auto";
    const bool force_amg = (opts.method == "amg" && csolve_env == "auto") || (csolve_env == "amg");
    // Above chol_max the operations decide, which the analysis of the pattern counts. The multigrid needs about 34 us for an unknown
    // to find the coarse modes alone (5.3 s for 157,000); there the factor takes 0.5 s and the coarse modes with it 0.25 s.
    const double chol_ops = env_num("FS_MODAL_CHOL_OPS", 4e6) * nc;
    const bool allow_chol = !force_amg && (csolve_env == "chol" || (csolve_env == "auto" && (nc <= chol_max || chol_ops > 0.0)));

    int n_fixed_c = 0;
    for (char f : cm.fixed_c) if (f) n_fixed_c++;
    const bool likely_constrained = (n_fixed_c >= 6);

    ms.set("modal_chol");
    hold.look(false);
    pre_own = std::make_unique<ModalPrecond>(fine, cm, eq);
    ModalPrecond &pre = *pre_own;
    pre.prof = &prof;
    if (dev) pre.chol.helper = modal_dev_chol;
    double sigma = 0.0;
    const double lam_scale = (fine.m_mean > 0.0) ? (fine.k_mean / fine.m_mean) : 1.0;

    // Try factoring unshifted Kc if constrained and a factor is allowed; otherwise use SPD shift sigma > 0
    t_lap = now_s();
    if (allow_chol) {
        if (csolve_env == "auto" && nc > chol_max) pre.chol.most = chol_ops;
        if (likely_constrained && pre.chol.factor(cm.Kc)) {
            sigma = 0.0;
            pre.use_chol = true;
        } else if (!pre.chol.too_big) {
            sigma = std::max(1e-6 * lam_scale, 1e-12);
            Csr Ac = cm.make_shifted(sigma);
            if (pre.chol.factor(Ac)) {
                pre.use_chol = true;
            } else if (!pre.chol.too_big) {
                sigma = std::max(1e-4 * lam_scale, 1e-10);
                Ac = cm.make_shifted(sigma);
                pre.use_chol = pre.chol.factor(Ac);
            }
        }
    }

    if (!pre.use_chol) {
        // Large mesh or AMG forced: use SPD shift if unconstrained, build OrderedAmg on Ac
        if (opts.verbose && pre.chol.too_big) std::fprintf(stderr, "  modal: a factor of the coarse mesh is too much work, multigrid takes it\n");
        if (!likely_constrained) sigma = std::max(1e-5 * lam_scale, 1e-12);
        Csr Ac = cm.make_shifted(sigma);
        pre.amg.reset(new OrderedAmg(Ac, cm.co.mc, /*singular=*/false));
    }
    prof.factor = now_s() - t_lap;
    hold.look(true);
    if (dev && !pl && pre.use_chol) dev->factor(cm, &pre.chol); // a preload makes the factor anew
    fs::mem::mark("modal: coarse");
    ms.set("modal");
    if (pl && sigma > 0.0) {
        out.fallback = "the part is not held";
        return out;
    }

    // Enable low-latency spinning thread team for modal (even when --threads N was passed on CLI!)
    // Started right AFTER coarse factor/AMG build so OpenMP setup has zero spin contention.
    const char *sp_env = std::getenv("FS_SPIN");
    const bool allow_spin = !(sp_env && std::atoi(sp_env) == 0);
    if (allow_spin && fsspin::threads() == 0 && fine.nt > 1 && m.n_elems >= 256) {
        fsspin::start(fine.nt);
    }

    // Silence OpenMP inside spin loop so MinGW libgomp never conflicts with fsspin
    struct SpinGuard {
        int saved;
        SpinGuard() : saved(omp_get_max_threads()) { if (fsspin::threads() > 1) omp_set_num_threads(1); }
        ~SpinGuard() { if (fsspin::threads() > 1) omp_set_num_threads(saved); }
    } spin_guard;
    // the team of the iteration sleeps while OpenMP has its threads
    const bool team = fsspin::threads() > 1;
    auto openmp = [&](bool on) { if (team) { fsspin::park(on); omp_set_num_threads(on ? spin_guard.saved : 1); } };

    if (pl) {
        const Preloaded got = solve_preload(fine, cm_own, pre_own, *pl, plan, spin_guard.saved, opts.tol, nev_req, fmin, fmax, opts.verbose, out);
        if (got == Preloaded::No) return out;
        pl->done = true;
        if (got == Preloaded::WithModes) {
            by_factor();
            return out;
        }
        if (dev && pre.use_chol) dev->factor(cm, &pre.chol);
    }

    int nb_init = std::min(n_free_eff, nev_work + n_extra);

    // 3. Coarse-grid eigen-initialization
    const double tc0 = now_s();
    Eigen::MatrixXd Xc;
    std::vector<double> lam_c;
    // With the GPU the factor is on its way there meanwhile: better start modes cost little and save an iteration or two
    const int on_dev_solves = (int)env_num("FS_MODAL_COARSE_OCL", 1.0);
    std::function<bool(const Eigen::MatrixXd &, Eigen::MatrixXd &)> elsewhere;
    if (dev && on_dev_solves) elsewhere = [&](const Eigen::MatrixXd &B, Eigen::MatrixXd &E) { return dev->coarse_solve(cm, B, E, on_dev_solves > 1); };
    const int more = dev ? std::max(0, (int)env_num("FS_MODAL_COARSE_MORE", 1.0)) : 0;
    const bool got_coarse = coarse_eigen_init(cm, pre.use_chol ? &pre.chol : nullptr,
                                              pre.amg.get(), sigma, nb_init, Xc, lam_c, more, elsewhere);
    out.t_coarse_init = now_s() - tc0;
    prof.coarse_init = out.t_coarse_init;

    // If fmin > 0, check how many coarse modes are below fmin and widen nev_work if needed
    if (fmin > 0.0 && got_coarse) {
        const double lmin_cut = (FS_TWO_PI * fmin) * (FS_TWO_PI * fmin);
        int below = 0;
        for (double lc : lam_c) if (lc < 0.95 * lmin_cut) below++;
        if (below > 0) {
            nev_work = std::min(n_free_eff, nev_req + below + 2);
            nb_init = std::min(n_free_eff, nev_work + n_extra);
            if ((int)Xc.cols() < nb_init) {
                coarse_eigen_init(cm, pre.use_chol ? &pre.chol : nullptr, pre.amg.get(), sigma, nb_init, Xc, lam_c, more, elsewhere);
            }
        }
    }

    // Refine shift sigma if model is singular/free-free and sigma >> first elastic eigenvalue
    if (sigma > 0.0 && got_coarse && !lam_c.empty()) {
        const double lhi = std::max(std::fabs(lam_c.back()), 1e-30);
        double lam_el = 0.0;
        for (double lc : lam_c) {
            if (lc > 1e-6 * lhi) { lam_el = lc; break; }
        }
        if (lam_el > 0.0 && (sigma > 2.0 * lam_el || sigma < 1e-7 * lam_el)) {
            const double new_sig = std::max(0.25 * lam_el, 1e-10 * lam_scale);
            Csr Ac = cm.make_shifted(new_sig);
            if (pre.use_chol) {
                if (dev) dev->factor(cm, nullptr);
                if (pre.chol.factor(Ac)) sigma = new_sig;
                if (dev) dev->factor(cm, &pre.chol);
            } else {
                if (fsspin::threads() > 1) omp_set_num_threads(spin_guard.saved);
                pre.amg.reset(new OrderedAmg(Ac, cm.co.mc, /*singular=*/false));
                if (fsspin::threads() > 1) omp_set_num_threads(1);
                sigma = new_sig;
            }
            }
    }

    // K times a step in float32 is off by 1e-7 of the stiffness of single elements. In a slender part, held or not, the first modes lie
    // far below that, and where stretched elements make the steps small too, the error of the shapes never settles: float64 then.
    // Measured on 30 parts: no loss up to 7e8, steps lost from 9e8, no end from 7e9
    if (dev && dev_fast && got_coarse && !lam_c.empty()) {
        double first = std::max(std::fabs(lam_c.back()), 1e-300);
        for (double lc : lam_c) if (lc > 1e-6 * first) { first = lc; break; }
        const double hard = lam_scale / first * steps_by_shape(m), most = env_num("FS_MODAL_F32_HARD", 5e8);
        if (opts.verbose) std::fprintf(stderr, "  modal: stiffness of the elements over the first mode, times the steps by their shape: %.1e, float32 up to %.1e\n", hard, most);
        if (hard > most) {
            dev_fast = false;
            dev.reset(); // its memory first
            dev = modal_dev_maker(fine, std::min(n_free_eff, nev_work + n_extra), dev_fast, opts.verbose);
            if (dev && pre.use_chol) dev->factor(cm, &pre.chol);
        }
    }

    // Finalize fine operator shift & p-MG smoother
    t_lap = now_s();
    fine.set_sigma(sigma);
    pre.init_smoother(sigma, !pl || dev); // the node blocks know K only: with a preload the error falls by 0.33 a step instead of 0.25. The device has no other smoother
    pre.setup_eq_schur();
    // The coarse matrices went into the factor, the diagonals into the smoother
    cm.Kc = Csr();
    cm.Mc = Csr();
    if (pre.drop_scalar()) {
        Vec().swap(fine.diag_m); // diag_k is for the check of the modes
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
        fine.cat8.clear();
        fine.cat8.shrink_to_fit();
#endif
    }
    prof.smooth_init = now_s() - t_lap;
    out.shift = sigma;
    if (dev) try {
        const int cols = std::min(n_free_eff, nev_work + n_extra);
        if (pre.linked || pre.face.on || !pre.lanes_on() || !cm.is_direct_transfer()) dev.reset();
        else {
            if (dev->room() < cols) {
                dev.reset(); // its memory first
                dev = modal_dev_maker(fine, cols, dev_fast, opts.verbose);
                if (pre.use_chol) dev->factor(cm, &pre.chol);
            }
            dev->prepare(cm, pre);
            dev->ready(); // steps of the CPU meanwhile do not pay: they slow the driver by more than they save
            if (pl && !dev->attach_preload(fine.pre_u, fine.pre_soft)) dev.reset(); // the queue is free now
        }
    } catch (const ModalDevError &e) {
        if (!pl) throw;
        std::fprintf(stderr, "modal: the CPU goes on: %s\n", e.what()); // from here: the steps of the preload are not taken twice
        dev.reset();
    }
#ifdef FS_HAVE_BATCH4
    // The packed fine operator and the coarse space hold their own geometry: nothing reads m.jinv after this point
    if (opts.free_geometry && !dev) const_cast<Model &>(m).jinv.release();
#endif
    out.t_setup = now_s() - t0;

    // The blocks to come are larger than the holes that the build left behind
    fs::pool::pool().tidy(true);
    fs::mem::mark("modal: smoother");
    // 4. Build initial fine subspace X0 (prolonged coarse modes + harmonic mid-side condensation)
    const double ts0 = now_s();
    const int n = fine.n;
    const int nb = std::min(n_free_eff, nev_work + n_extra);
    // With no loose motions to put in and a start vector for each column, the GPU does all of it; otherwise it still settles the mid-side nodes
    const int x0_sm = (int)env_num("FS_MODAL_X0_SMOOTH", 3);
    const bool seeds = sigma > 0.0 && env_num("FS_MODAL_RIGID_SEED", 1.0) != 0.0;
    const bool x0_dev = dev && !seeds && got_coarse && (int)Xc.cols() >= nb;
    AlignedMat X;
    if (!x0_dev) X.resize(n, nb);
    std::vector<double> face_took; // twice the energy that the exact solve on the glued face took out of each start vector
    int filled = 0;
    if (x0_dev) filled = nb;
    else if (got_coarse && Xc.cols() > 0) {
        const int nc_use = std::min((int)Xc.cols(), nb);
        if (nc_use == nb) {
            cm.prolong_block(Xc.leftCols(nc_use), fine.fix_dofs, X);
        } else {
            AlignedMat Xp;
            cm.prolong_block(Xc.leftCols(nc_use), fine.fix_dofs, Xp);
            for (int c = 0; c < nc_use; c++) std::memcpy(X.col_ptr(c), Xp.col_ptr(c), (size_t)n * sizeof(double));
        }
        filled = nc_use;
        if (x0_sm > 0 && !dev) pre.smooth_x0_midside(X, filled, x0_sm);
        if (pre.face.on && sigma == 0.0) {
            Eigen::MatrixXd Y;
            pre.face.solve((const AlignedMat *)nullptr, &X, filled, Y, &face_took);
            for (int c = 0; c < filled; c++) for (int i = 0; i < (int)pre.face.dof.size(); i++) X.col_ptr(c)[pre.face.dof[(size_t)i]] += Y(i, c);
        }
    }
    for (int col = filled; col < nb; col++) {
        double *xc = X.col_ptr(col);
        for (int i = 0; i < n; i++) {
            if (fine.fixed_eff[i]) { xc[i] = 0.0; continue; }
            uint32_t h = (uint32_t)(i + 13) * 2654435761u ^ (uint32_t)(col + 7) * 2246822519u;
            h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
            xc[i] = ((double)(h & 0xFFFFu) / 32768.0) - 1.0;
        }
    }
    if (eq.active) eq.project_block(X);
    int n_rigid = 0; // motions of a loose part, put in exactly: the lowest modes of the block
    std::vector<int> still; // the columns that do not settle: these motions, and those that come from no coarse mode
    if (seeds) n_rigid = seed_rigid_modes(m, fine, eq, sigma, X, opts.verbose, &still);

    // Initial K*X, M*X and fused SVQB + initial Rayleigh-Ritz
    SvqbWsT<AlignedMat> svqb_ws;
    AlignedMat KX, MX;
    Eigen::VectorXd lam_rr;
    // On the GPU: makes X orthonormal, K X and M X with it, and gives the values. Where the short way loses digits the CPU does it
    auto dev_ortho = [&](Eigen::VectorXd &val) {
        int k = dev->svqb_rr(val);
        if (k >= 0) return k;
        dev->get(ModalDev::X, X); dev->get(ModalDev::K, KX); dev->get(ModalDev::M, MX);
        k = svqb_rr_fused(X, MX, KX, val, svqb_ws);
        svqb_ws.Vn.release(); svqb_ws.KVn.release(); svqb_ws.MVn.release();
        X.conservativeResizeCols(k); KX.conservativeResizeCols(k); MX.conservativeResizeCols(k);
        dev->put(ModalDev::X, X); dev->put(ModalDev::K, KX); dev->put(ModalDev::M, MX);
        X.release(); KX.release(); MX.release();
        return k;
    };
    int cur_nb = 0;
    if (dev) {
        if (x0_dev) dev->start(Xc.leftCols(nb), x0_sm > 0);
        else {
            dev->put(ModalDev::X, X);
            for (int c = filled; c < nb; c++) still.push_back(c);
            if (x0_sm > 0 && filled > 0) dev->settle(still);
        }
        X.release();
        dev->apply_km(ModalDev::X);
        cur_nb = dev_ortho(lam_rr);
    } else {
        fine.apply_KM_block(X, KX, MX, /*bc_clean=*/!eq.active);
        cur_nb = svqb_rr_fused(X, MX, KX, lam_rr, svqb_ws);
    }
    if (cur_nb == 0) fail("*FREQUENCY: nothing that can move has mass: give every material a *DENSITY above zero");
    // The SVQB scratch is dead now: free it so iteration 0 (no P yet, not in place) holds 1 spare block, not 3
    svqb_ws.KVn.release(); svqb_ws.MVn.release();
    prof.x0_init = now_s() - ts0;
    fs::mem::mark("modal: start");
    fs::pool::pool().tidy(true); // the pieces of the coarse build are too small for the blocks of the steps

    // 5. p-MG Preconditioned Block LOBPCG with Soft Locking & Stability Guards
    // Only X and P go from step to step. K X and M X are made anew in each, in the blocks that then take K W and M W: that costs no
    // more than updating them and the same of P. The products of P come from its coefficients: X, W and P went through one
    // orthonormal basis, in it the new X is CX and the new P is p_in_basis. So X' M X = 1 and X' K X = lam_rr are taken for granted;
    // where W lies in the space of X a step loses digits of both, nothing would bring them back, and what is lost puts the next W into
    // the space of X again. From the first such step on both are measured.
    AlignedMat P(n, 0);
    bool mx_ok = true;             // KX and MX belong to X
    bool lossy = false;            // W has lain in the space of X: from then on every step is measured
    Eigen::MatrixXd XMP, PMP;      // X^T M P and P^T M P, all columns of P
    Eigen::MatrixXd XKP, PKP;      // the same with K; X^T K X holds the values lam_rr
    std::vector<int> p_col_of_mode; // maps mode index c -> column in P, or -1 if invalid
    Eigen::VectorXd lam(cur_nb), res_arr(cur_nb);
    const double tol = opts.tol;
    const int maxiter = std::max(1, opts.maxiter);
    int it_done = 0;
    int n_check = std::min(nev_work, cur_nb);
    double prev_rmax = 1e300;
    int last_refresh_it = -100;
    size_t widest = 0; // columns that the last step worked on
    const bool spin_n = fsspin::threads() > 1 && n >= 4096;

    AlignedMat Ract, W, KW, MW, Pact;
    // M1: rotate dead LOBPCG blocks into the next outputs instead of keeping spares
    auto do_exact_refresh = [&](double &t_ref) {
        double tr0 = prof.on ? now_s() : 0.0;
        if (dev) {
            dev->apply_km(ModalDev::X);
            cur_nb = dev_ortho(lam_rr);
            dev->set_cols(ModalDev::P, 0);
        } else fine.apply_KM_block(X, KX, MX, /*bc_clean=*/!eq.active);
        mx_ok = true;
        // W/KW contents are dead here: lend their storage to the SVQB scratch (KVn/MVn) and take it back after
        const bool lend = !dev && svqb_ws.KVn.data() == nullptr && svqb_ws.MVn.data() == nullptr;
        const bool lend_v = lend && svqb_ws.Vn.data() == nullptr;
        if (lend) { svqb_ws.KVn.swap(W); svqb_ws.MVn.swap(KW); }
        if (lend_v) svqb_ws.Vn.swap(MW);
        if (!dev) cur_nb = svqb_rr_fused(X, MX, KX, lam_rr, svqb_ws);
        if (lend) { W.swap(svqb_ws.KVn); KW.swap(svqb_ws.MVn); svqb_ws.KVn.release(); svqb_ws.MVn.release(); }
        if (lend_v) { MW.swap(svqb_ws.Vn); svqb_ws.Vn.release(); }
        if (cur_nb == 0) return false;
        n_check = std::min(nev_work, cur_nb);
        lam.resize(cur_nb);
        res_arr.resize(cur_nb);
        P.resize(n, 0);
        p_col_of_mode.clear();
        if (prof.on) t_ref += now_s() - tr0;
        return true;
    };

    std::vector<double> w_nrm2;
    // The error of a mode, relative to it, in the norm of its energy: of a residual r and a preconditioner B near K, sqrt(r' B^-1 r / lam).
    // An eigenvalue is off by the square of that. |r| / |K x| says less: it is large for errors that live between neighbouring
    // nodes and carry next to no energy. B may be much stiffer than K (flat elements); the speed of the iteration tells how much:
    // it falls by rho = (s - 1) / (s + 1) a step, s^2 = the largest ratio of the two.
    // The peak of the stress of a mode is off by up to four times that: 2.5e-4 keeps it within 0.1 %. Where the error sits in a few
    // elements it is more (a heavy mass on a soft part: 2 % at 2.7e-4); the stress itself is asked below.
    // Who asks for more than the default 1e-6 wants the shapes better too, in proportion to what is asked for and not to its root.
    const double much = tol < 1e-6 ? std::min(1.0, 100.0 * std::sqrt(tol)) : 1.0;
    const double tol_e = env_num("FS_MODAL_TOL_E", 0.25) * std::sqrt(tol) * much;
    std::vector<std::vector<double>> e_hist;  // of each mode, one entry for each iteration it took part in
    std::vector<double> lock;                 // the eigenvalue a mode had when it was good enough, < 0 = it is not yet
    std::vector<double> e_est;                // the present estimate
    // The peak of the stress may sit in a few elements that hold next to nothing of the energy. So a mode is good when the correction
    // of this step, taken as a shape, has a peak stress under 0.04 % of that of the mode. What is left after the step was at most 1.2
    // times the correction where the error falls to a third or less a step, and f (1 + f) / (1 - f) times or less where it falls slowly.
    const double tol_s = opts.shapes ? env_num("FS_MODAL_TOL_S", 0.4) * std::sqrt(tol) * much : 0.0;
    std::vector<Vec> s_shapes;                // correction and shape of each mode asked for, in turn
    ModalStress s_of(m, s_shapes);
    bool e_done = false;
    bool ritz = false;                        // X and lam_rr come straight from the last Rayleigh-Ritz step
    const bool by_energy = tol_e > 0.0;
    auto fall_of = [&](const std::vector<double> &h) {
        // An error that has doubled belongs to another mode, one that has only now come into the block: its history starts there
        size_t k = h.size();
        const double *e = h.data();
        for (size_t i = h.size() - 1; i > 0 && i + 2 >= h.size(); i--) if (h[i] > 2.0 * h[i - 1]) { e += i; k -= i; break; }
        const double f = k >= 3 ? std::sqrt(e[k - 1] / e[k - 3]) : k == 2 ? e[1] / e[0] : 0.9;
        return std::min(0.99, std::max(0.1, f));
    };
    // With the GPU the check of the stress runs beside it: the modes asked for, how fast they fall and their lanes, until hear_stress()
    // has the answer: true when all are good, else e_done falls. It is due before the next step chooses its columns
    std::vector<int> asked;
    std::vector<double> asked_f;
    std::vector<fs::NoInitVec<float>> asked_z;
    struct Landed { ModalDev *dev; ~Landed() { try { if (dev) dev->lanes_there(); } catch (...) {} } } landed{dev.get()}; // the GPU writes into asked_z
    auto hear_stress = [&]() {
        if (asked.empty()) return true;
        bool all = true;
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
        const double t_ask = now_s();
        double top = 0.0;
        std::vector<double> tops(2 * asked.size() + 8, 0.0);
        dev->lanes_there();
        for (size_t q = 0; q < asked.size(); q += 4) pre.ln.stress_peaks(m, asked_z[q / 4].data(), pre.gs.t.data(), pre.lane_block(1), &tops[2 * q]);
        for (size_t q = 0; q < asked.size(); q++) {
            const double f = asked_f[q], left = tops[2 * q] / std::max(tops[2 * q + 1], 1e-300) * std::max(1.0, f * (1.0 + f) / (1.0 - f));
            top = std::max(top, left);
            if (!(left <= tol_s)) { lock[(size_t)asked[q]] = -1.0; e_done = all = false; }
        }
        if (opts.verbose) std::fprintf(stderr, "    stress error after step %d: %.2e in %zu modes, %.1f ms beside the GPU\n", it_done, top, asked.size(), 1e3 * (now_s() - t_ask));
#endif
        asked.clear();
        asked_f.clear();
        return all;
    };
    const int direct = (int)env_num("FS_MODAL_DIRECT", 1.0); // 0 = never, 1 = when the iteration stands still, 2 = at once
    // How small that error must be for mode c. Two modes of the block mix by about e_i e_j / gap, gap = the distance of their
    // eigenvalues relative to them: what is wrong in one couples to what is wrong in the other. Closer than 1e-5 they are one
    // group, in which any mixture is as good. The wanted modes share the demand equally, so that one that has stopped does not
    // leave it all to its neighbour; one behind them has no demand of its own, there its present error counts. A mode outside the
    // block cannot be seen; the spare modes of the block lie between it and the last wanted one.
    const double mix = opts.shapes ? env_num("FS_MODAL_MIX", 3e-4) : 0.0;
    auto e_limit = [&](int c) {
        double lim = tol_e;
        if (!(mix > 0.0)) return lim;
        auto size = [&](int j) { return std::max(std::fabs(lam(j) + sigma), 1e-300); };
        auto near_ = [&](int a, int b) { return std::fabs(lam(b) - lam(a)) <= 1e-5 * std::min(size(a), size(b)); };
        int lo = c, hi = c;
        while (lo > 0 && near_(lo - 1, lo)) lo--;
        while (hi + 1 < cur_nb && near_(hi, hi + 1)) hi++;
        for (int j = 0; j < cur_nb; j++) {
            if (j >= lo && j <= hi) continue;
            const double gap = std::fabs(lam(j) - lam(c)) / std::max(size(c), size(j));
            if (j < n_check) lim = std::min(lim, std::sqrt(mix * gap));
            else if (e_est[(size_t)j] < 1e300) lim = std::min(lim, mix * gap / std::max(e_est[(size_t)j], 1e-300));
        }
        return lim;
    };
    // Where the preconditioner does not fit the part the iteration creeps, and a direct solution is faster. Which way is chosen by
    // counts that stand before the first step (direct_cost.hpp), so it is the same on every processor; nothing measured on the way
    // enters. If the shape of the elements foretells more steps than the direct solution is worth, that takes over after four
    // steps, which a free part needs for its shift. Any other part gets the steps the direct solution is worth: a few slivers, say,
    // spoil the preconditioner and are not foretold. The first count is a lower bound; the analysis of the pattern gives the last.
    // A step, on a block that shrinks to about 0.6 of its first width (loaded_iteration):
    const double step_s = 33e-9 * (double)n * (double)cur_nb;
    auto steps_worth = [&](double cost) { return (int)std::ceil(std::min(1e9, std::max(4.0, cost / step_s))); };
    const double foretold = direct == 1 ? steps_by_shape(m) : 0.0;
    int worth = steps_worth(plan && plan->K.n ? lanczos_cost(*plan, fine.E, nev_req) : direct_floor(n, fine.E, lanczos_columns(nev_req)));
    int switch_it = (int)env_num("FS_MODAL_SWITCH_IT", 0);
    const bool flat = foretold > worth;
    if (switch_it <= 0) switch_it = flat ? 4 : worth;
    if (opts.verbose && direct == 1) std::fprintf(stderr, "  modal: about %.0f steps by the shape of the elements, a direct solution is worth %d or more\n", foretold, worth);
    bool went_direct = false;
    const bool may_direct = direct > 0;
    for (int it = 0; it <= maxiter; it++) {
        double ti = prof.on ? now_s() : 0.0;
        hear_stress();
        if (!mx_ok) {
            if (dev) dev->apply_km(ModalDev::X);
            else {
                if (MX.data()) MW.release();
                else MX.swap(MW);
                if (KX.data()) KW.release();
                else KX.swap(KW);
                fine.apply_KM_block(X, KX, MX, /*bc_clean=*/!eq.active);
            }
            mx_ok = true;
            if (prof.on) { prof.km += now_s() - ti; prof.km_cols += cur_nb; ti = now_s(); }
            if (lossy && (int)lam_rr.size() == cur_nb) {
                const Eigen::VectorXd was = lam_rr;
                const int had = cur_nb;
                cur_nb = dev ? dev_ortho(lam_rr) : svqb_rr_fused(X, MX, KX, lam_rr, svqb_ws);
                svqb_ws.Vn.release(); svqb_ws.KVn.release(); svqb_ws.MVn.release();
                if (cur_nb == 0) break;
                if (cur_nb < had) {
                    n_check = std::min(nev_work, cur_nb);
                    lam.resize(cur_nb);
                    res_arr.resize(cur_nb);
                    P.resize(n, 0);
                    if (dev) dev->set_cols(ModalDev::P, 0);
                    p_col_of_mode.clear();
                } else {
                    if (dev && dev->cols(ModalDev::P) > 0) {
                        dev->gram(ModalDev::M, ModalDev::P, XMP);
                        dev->gram(ModalDev::K, ModalDev::P, XKP);
                    } else if (P.cols() > 0) {
                        gemm_tn(MX, P, XMP);
                        gemm_tn(KX, P, XKP);
                    }
                    if (opts.verbose) std::fprintf(stderr, "    measured again: the values move by %.1e\n", ((lam_rr - was).cwiseAbs().array() / was.cwiseAbs().array().max(1e-300)).maxCoeff());
                }
                if (prof.on) { prof.rr_gram += now_s() - ti; ti = now_s(); }
            }
        }
        // Single-pass AVX2 Rayleigh quotients & exact residual norms (skips reading X when lam_rr is valid!)
        Eigen::VectorXd sk_arr(cur_nb), sm_arr(cur_nb), r2_arr(cur_nb);
        const bool have_est = ((int)lam_rr.size() == cur_nb);
        if (dev) {
            lam = lam_rr;
            dev->norms(lam, sk_arr.data(), sm_arr.data(), r2_arr.data());
            sk_arr = sk_arr.cwiseSqrt(); sm_arr = sm_arr.cwiseSqrt(); r2_arr = r2_arr.cwiseSqrt();
        } else if (spin_n && cur_nb <= 64) {
            const int T = fsspin::threads();
            if (have_est) {
                std::vector<double> acc((size_t)T * (size_t)cur_nb * 3, 0.0);
                auto p1 = [&](int t) {
                    int lo, hi;
                    split_range_al8(n, t, T, lo, hi);
                    if (hi <= lo) return;
                    double *at = &acc[(size_t)t * (size_t)cur_nb * 3];
                    for (int c = 0; c < cur_nb; c++) {
                        const double ev = lam_rr(c);
                        const double *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
                        double dk = 0.0, dm = 0.0, dr = 0.0;
                        int i = lo;
#ifdef __AVX__
                        const __m256d vev = _mm256_set1_pd(ev);
                        __m256d vk = _mm256_setzero_pd(), vm = _mm256_setzero_pd(), vr = _mm256_setzero_pd();
                        for (; i + 3 < hi; i += 4) {
                            const __m256d kpi = _mm256_loadu_pd(kp + i);
                            const __m256d mpi = _mm256_loadu_pd(mp + i);
#ifdef __FMA__
                            vk = _mm256_fmadd_pd(kpi, kpi, vk);
                            vm = _mm256_fmadd_pd(mpi, mpi, vm);
                            const __m256d ri = _mm256_fnmadd_pd(vev, mpi, kpi);
                            vr = _mm256_fmadd_pd(ri, ri, vr);
#else
                            vk = _mm256_add_pd(vk, _mm256_mul_pd(kpi, kpi));
                            vm = _mm256_add_pd(vm, _mm256_mul_pd(mpi, mpi));
                            const __m256d ri = _mm256_sub_pd(kpi, _mm256_mul_pd(vev, mpi));
                            vr = _mm256_add_pd(vr, _mm256_mul_pd(ri, ri));
#endif
                        }
                        dk = fs_hsum256_pd(vk); dm = fs_hsum256_pd(vm); dr = fs_hsum256_pd(vr);
#endif
                        for (; i < hi; i++) {
                            const double kpi = kp[i], mpi = mp[i], ri = kpi - ev * mpi;
                            dk += kpi * kpi; dm += mpi * mpi; dr += ri * ri;
                        }
                        at[3 * c + 0] = dk; at[3 * c + 1] = dm; at[3 * c + 2] = dr;
                    }
                };
                fsspin::pfor(T, p1);
                for (int c = 0; c < cur_nb; c++) {
                    double dk = 0.0, dm = 0.0, dr = 0.0;
                    for (int t = 0; t < T; t++) {
                        const double *at = &acc[(size_t)t * (size_t)cur_nb * 3];
                        dk += at[3 * c + 0]; dm += at[3 * c + 1]; dr += at[3 * c + 2];
                    }
                    lam(c) = lam_rr(c);
                    sk_arr(c) = std::sqrt(dk);
                    sm_arr(c) = std::sqrt(dm);
                    r2_arr(c) = std::sqrt(dr);
                }
            } else {
                std::vector<double> acc((size_t)T * (size_t)cur_nb * 3, 0.0);
                auto p1 = [&](int t) {
                    int lo, hi;
                    split_range_al8(n, t, T, lo, hi);
                    if (hi <= lo) return;
                    double *at = &acc[(size_t)t * (size_t)cur_nb * 3];
                    for (int c = 0; c < cur_nb; c++) {
                        const double *xp = X.col_ptr(c), *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
                        double dl = 0.0, dk = 0.0, dm = 0.0;
                        for (int i = lo; i < hi; i++) {
                            const double kpi = kp[i], mpi = mp[i];
                            dl += xp[i] * kpi; dk += kpi * kpi; dm += mpi * mpi;
                        }
                        at[3 * c + 0] = dl; at[3 * c + 1] = dk; at[3 * c + 2] = dm;
                    }
                };
                fsspin::pfor(T, p1);
                for (int c = 0; c < cur_nb; c++) {
                    double dl = 0.0, dk = 0.0, dm = 0.0;
                    for (int t = 0; t < T; t++) {
                        const double *at = &acc[(size_t)t * (size_t)cur_nb * 3];
                        dl += at[3 * c + 0]; dk += at[3 * c + 1]; dm += at[3 * c + 2];
                    }
                    lam(c) = dl; sk_arr(c) = std::sqrt(dk); sm_arr(c) = std::sqrt(dm);
                }
                residual_norms(KX, MX, lam, nullptr, cur_nb, T, r2_arr);
            }
        } else {
            for (int c = 0; c < cur_nb; c++) {
                const double *xp = X.col_ptr(c), *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
                double dl = 0.0, dk = 0.0, dm = 0.0, dr = 0.0;
                if (have_est) {
                    const double ev = lam_rr(c);
                    for (int i = 0; i < n; i++) {
                        const double kpi = kp[i], mpi = mp[i], ri = kpi - ev * mpi;
                        dk += kpi * kpi; dm += mpi * mpi; dr += ri * ri;
                    }
                    lam(c) = ev; sk_arr(c) = std::sqrt(dk); sm_arr(c) = std::sqrt(dm); r2_arr(c) = std::sqrt(dr);
                } else {
                    for (int i = 0; i < n; i++) { dl += xp[i] * kp[i]; dk += kp[i] * kp[i]; dm += mp[i] * mp[i]; }
                    lam(c) = dl; sk_arr(c) = std::sqrt(dk); sm_arr(c) = std::sqrt(dm);
                    for (int i = 0; i < n; i++) { const double ri = kp[i] - dl * mp[i]; dr += ri * ri; }
                    r2_arr(c) = std::sqrt(dr);
                }
            }
        }
        const double lhi = std::max(std::fabs(lam(n_check - 1)), std::max(std::fabs(lam(cur_nb - 1)), 1e-30));
        // Below this an eigenvalue is nothing but rounding: the motions of a part that is not held stand at 1e-15 to 1e-18 of the last
        // wanted one. A heavy mass on a soft part is slow too, but has stress like any other mode. The spare modes of the block are no
        // measure: they may be a thousand times faster. The shift stands in where only such motions are wanted.
        const double still = env_num("FS_MODAL_FREE", sigma > 0.0 ? 1e-10 : 1e-14) * std::max(std::fabs(lam(n_check - 1)), sigma);

        // Of the motions that were put in the kind is known: how far rounding lifts their values depends on the number of threads
        auto loose = [&](int c) { return std::fabs(lam(c)) <= (c < n_rigid ? std::max(still, RIGID_SHARE * sigma) : still); };

        std::vector<int> act;
        act.reserve((size_t)cur_nb);
        int n_conv = 0;
        double rmax = 0.0;
        for (int c = 0; c < cur_nb; c++) {
            const double ev = lam(c);
            const double dn = std::max(sk_arr(c), std::max(std::fabs(ev), 1e-4 * lhi) * sm_arr(c));
            const double rr = (dn > 0.0) ? (r2_arr(c) / dn) : 0.0;
            res_arr(c) = rr;
            if (c < n_check) {
                rmax = std::max(rmax, rr);
                bool ok = rr <= tol;
                if (ok && opts.verbose && tol_s > 0.0 && !loose(c) && !((int)lock.size() == cur_nb && lock[(size_t)c] >= 0.0))
                    std::fprintf(stderr, "    mode %d ends by its residual %.1e, its stress was not asked\n", c + 1, rr);
                if (!ok && (int)lock.size() == cur_nb && lock[(size_t)c] >= 0.0)
                    ok = loose(c) || std::fabs(std::fabs(ev) - lock[(size_t)c]) <= 1e-4 * std::fabs(ev) + still;
                if (ok) n_conv++;
                else act.push_back(c);
            }
        }
        // Include guard vectors while modes are still converging (improves convergence on clustered/low-nev modes!)
        if (!act.empty()) {
            const int n_guard = std::max(0, (int)env_num("FS_MODAL_GUARD", 2));
            const int guard_end = std::min(cur_nb, n_check + std::min(n_guard, cur_nb - n_check));
            const double gtol_mult = env_num("FS_MODAL_GUARD_TOL", (n_check <= 4) ? 1.0 : 10.0);
            const double guard_tol = gtol_mult * tol;
            for (int c = n_check; c < guard_end; c++) {
                if (res_arr(c) > guard_tol) act.push_back(c);
            }
        }

        if (opts.verbose) {
            std::fprintf(stderr, "  modal it %3d: conv %d/%d, active %zu, max_rel_res %.3e, f1=%.6g Hz\n",
                         it, n_conv, n_check, act.size(), rmax, (lam(0) > 0.0 ? std::sqrt(lam(0)) / FS_TWO_PI : 0.0));
        }

        it_done = it;
        if (n_conv >= n_check || it == maxiter) { if (prof.on) prof.res += now_s() - ti; break; }

        if (may_direct && (it >= switch_it || direct == 2)) {
            const double budget = direct == 2 ? 1e300 : 1.0001 * step_s * std::max((double)it, foretold);
            double first = lhi;
            for (int c = n_check - 1; c >= 0; c--) if (lam(c) > 1e-6 * lhi) first = lam(c);
            openmp(true);
            // On flat held parts Davidson, which counts its modes, is the faster one from a smaller error of the factor on (MODAL.md)
            went_direct = solve_modal_direct(fine, sigma == 0.0, first, nev_req, fmin, fmax, opts.verbose, out, budget, tol, plan, openmp,
                                             env_num("FS_MODAL_FACTOR_WORTH", flat && sigma == 0.0 ? 3e-8 : 1e-6));
            openmp(false);
            if (went_direct) { it_done = it; break; }
            switch_it = std::max(it + 1, steps_worth(lanczos_cost(*plan, fine.E, nev_req)));
        }

        // Emergency exact K*X/M*X refresh if residual jumped unexpectedly (prevents any recursive drift blowup)
        if (it > 0 && it - last_refresh_it >= 2 && rmax > 5.0 * prev_rmax && rmax > 10.0 * tol) {
            if (prof.on) prof.res += now_s() - ti;
            if (!do_exact_refresh(prof.refresh)) break;
            last_refresh_it = it;
            prev_rmax = 1e300;
            continue;
        }
        prev_rmax = std::min(prev_rmax, rmax);

        // Apply p-MG preconditioner: fast path fuses Ract directly into FP32 r4_pool (zero FP64 Ract!)
        static const bool do_preproj_w = (env_num("FS_MODAL_PREPROJ_W", 0.0) != 0.0);
        const int nact = (int)act.size();
        e_done = false;
        if (prof.on) prof.res += now_s() - ti;
        bool got_w_nrm2 = false;
        if (dev) {
            dev->precond(act.data(), lam.data(), nact, w_nrm2);
            got_w_nrm2 = true;
        } else if (!pre.apply_block_from_res(KX, MX, act.data(), lam.data(), nact, W, do_preproj_w ? nullptr : &w_nrm2)) {
            if (prof.on) ti = now_s();
            Ract.resize(n, nact);
            if (spin_n) {
                auto mk_ract = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (int j = 0; j < nact; j++) {
                        const int c = act[j];
                        const double ev = lam(c);
                        const double *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
                        double *rp = Ract.col_ptr(j);
                        for (std::ptrdiff_t i = lo; i < hi; i++) rp[i] = kp[i] - ev * mp[i];
                    }
                };
                fsspin::prange(n, mk_ract);
            } else {
                for (int j = 0; j < nact; j++) {
                    const int c = act[j];
                    const double ev = lam(c);
                    const double *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
                    double *rp = Ract.col_ptr(j);
                    for (int i = 0; i < n; i++) rp[i] = kp[i] - ev * mp[i];
                }
            }
            if (prof.on) prof.res += now_s() - ti;
            pre.apply_block(Ract, W);
        } else {
            got_w_nrm2 = !do_preproj_w;
        }

        // Optional pre-projection of X out of W (skipped by default: implicit SVQB handles C1_w = X^T MW directly!)
        if (prof.on) ti = now_s();
        int nw0 = 0;
        bool did_preproj = false;
        if (do_preproj_w) {
            const int n_preproj = preproject_W_against_X(W, X, MX, &w_nrm2);
            did_preproj = true;
            nw0 = (n_preproj > 0) ? (int)W.cols() : 0;
        } else {
            const int kw_in = dev ? dev->cols(ModalDev::W) : (int)W.cols();
            if (!got_w_nrm2) {
                w_nrm2.assign((size_t)kw_in, 0.0);
                if (kw_in > 0) {
                    if (spin_n) {
                        const int T = fsspin::threads();
                        const int stride = ((kw_in + 7) & ~7);
                        std::vector<double> tbuf((size_t)T * (size_t)stride, 0.0);
                        auto fn_nrm = [&](int t) {
                            int lo, hi;
                            split_range_al8(n, t, T, lo, hi);
                            if (hi <= lo) return;
                            double *dst = &tbuf[(size_t)t * (size_t)stride];
                            for (int c = 0; c < kw_in; c++) {
                                const double *wp = W.col_ptr(c);
                                double s = 0.0;
                                for (int i = lo; i < hi; i++) s += wp[i] * wp[i];
                                dst[c] = s;
                            }
                        };
                        fsspin::pfor(T, fn_nrm);
                        for (int t = 0; t < T; t++)
                            for (int c = 0; c < kw_in; c++) w_nrm2[(size_t)c] += tbuf[(size_t)t * (size_t)stride + (size_t)c];
                    } else {
                        for (int c = 0; c < kw_in; c++) {
                            const double *wp = W.col_ptr(c);
                            double s = 0.0;
                            for (int i = 0; i < n; i++) s += wp[i] * wp[i];
                            w_nrm2[(size_t)c] = s;
                        }
                    }
                }
            }
            bool all_clean = true;
            for (int j = 0; j < kw_in; j++) {
                const double nr2 = w_nrm2[(size_t)j];
                if (!(nr2 > 1e-60) || nr2 < 1e-200 || nr2 > 1e200) { all_clean = false; break; }
            }
            if (all_clean) {
                nw0 = kw_in;
            } else {
                std::vector<int> src_col;
                std::vector<double> scale_col, new_nrm2;
                src_col.reserve((size_t)kw_in);
                scale_col.reserve((size_t)kw_in);
                new_nrm2.reserve((size_t)kw_in);
                bool need_touch = false;
                for (int j = 0; j < kw_in; j++) {
                    const double nr = std::sqrt(std::max(0.0, w_nrm2[(size_t)j]));
                    if (nr > 1e-30) {
                        const int dst_c = (int)src_col.size();
                        src_col.push_back(j);
                        if (nr < 1e-100 || nr > 1e100) {
                            scale_col.push_back(1.0 / nr);
                            new_nrm2.push_back(1.0);
                            need_touch = true;
                        } else {
                            scale_col.push_back(0.0);
                            new_nrm2.push_back(w_nrm2[(size_t)j]);
                            if (dst_c != j) need_touch = true;
                        }
                    }
                }
                nw0 = (int)src_col.size();
                if (dev) {
                    if (nw0 > 0 && need_touch) dev->compact_w(src_col, scale_col);
                    dev->set_cols(ModalDev::W, nw0);
                } else if (nw0 > 0 && need_touch) compact_cols(W, src_col, scale_col);
                if (!dev && nw0 < kw_in) W.conservativeResizeCols(nw0);
                w_nrm2.swap(new_nrm2);
            }
        }
        if (prof.on) { prof.svqb_w_pre += now_s() - ti; ti = now_s(); }
        if (nw0 > 0) {
            MW.swap(MX); KW.swap(KX); // K X and M X have done their work
            MX.release(); KX.release();
            mx_ok = false;
            // Apply K and M simultaneously to W (fused block-batched AVX2, zero u_pool memcpy when !eq.active!)
            if (dev) dev->apply_km(ModalDev::W);
            else fine.apply_KM_block(W, KW, MW, /*bc_clean=*/!eq.active);
            if (prof.on) { prof.km += now_s() - ti; prof.km_cols += nw0; ti = now_s(); }
        }

        // Gather active P column indices for this iteration
        std::vector<int> pcols;
        const int p_all = dev ? dev->cols(ModalDev::P) : (int)P.cols();
        if (p_all > 0) {
            if ((int)p_col_of_mode.size() == cur_nb) {
                pcols.reserve((size_t)nact);
                for (int j = 0; j < nact; j++) {
                    const int pc = p_col_of_mode[(size_t)act[j]];
                    if (pc >= 0) pcols.push_back(pc);
                }
            } else {
                pcols.resize((size_t)p_all);
                std::iota(pcols.begin(), pcols.end(), 0);
            }
        }
        const int np0 = (int)pcols.size();
        if (nw0 == 0 && np0 == 0) break;

        // Implicit [W_orth, P_orth] + Single-Pass Fused M+K Gram!
        int kw = 0, kp = 0;
        bool used_implicit = false;
        bool use_Sw = false;
        Eigen::MatrixXd Sw, Tw, Tp, Q_xp, Q_wp, H_raw;
        {
            static const bool disable_imp = (std::getenv("FS_MODAL_NO_IMP") && std::atoi(std::getenv("FS_MODAL_NO_IMP")) != 0);
            // Where W lies nearly in the space of X the short way loses digits. Then X goes out of W in place, with the coefficients at
            // hand, K W and M W are made anew where they stood, and the short way is asked again. The long way below needs the
            // products of X and P and a copy of each block, more than twice the memory of the step: it is the last resort.
            for (int again = 0; !disable_imp; again++) {
                bool w_bad = false;
                kw = kp = 0;
                use_Sw = false;
                Eigen::MatrixXd H_u, C1_w, G_w, C1_p, C2_raw, G_p;
                {
                    Eigen::MatrixXd A, C;
                    if (dev) dev->w_gram(pcols.data(), np0, A, C, G_w);
                    else fused_w_gram(X, W, KW, MW, P, pcols.data(), np0, A, C, G_w);
                    const int po = cur_nb + nw0;
                    H_u.setZero(po + np0, po + np0);
                    H_u.topLeftCorner(cur_nb, cur_nb) = lam_rr.head(cur_nb).asDiagonal();
                    if (nw0 > 0) {
                        H_u.block(0, cur_nb, cur_nb, nw0) = A.topLeftCorner(cur_nb, nw0);
                        H_u.block(cur_nb, 0, nw0, cur_nb) = A.topLeftCorner(cur_nb, nw0).transpose();
                        H_u.block(cur_nb, cur_nb, nw0, nw0) = C;
                        H_u.block(po, cur_nb, np0, nw0) = A.bottomLeftCorner(np0, nw0);
                        H_u.block(cur_nb, po, nw0, np0) = A.bottomLeftCorner(np0, nw0).transpose();
                    }
                    for (int j = 0; j < np0; j++) {
                        const int pj = pcols[(size_t)j];
                        H_u.block(0, po + j, cur_nb, 1) = XKP.col(pj);
                        H_u.block(po + j, 0, 1, cur_nb) = XKP.col(pj).transpose();
                        for (int i = 0; i < np0; i++) H_u(po + i, po + j) = PKP(pcols[(size_t)i], pj);
                    }
                    C1_w = A.topRightCorner(cur_nb, nw0);
                    C2_raw = A.bottomRightCorner(np0, nw0).transpose();
                }
                C1_p.resize(cur_nb, np0);
                G_p.resize(np0, np0);
                for (int j = 0; j < np0; j++) {
                    C1_p.col(j) = XMP.col(pcols[(size_t)j]);
                    for (int i = 0; i < np0; i++) G_p(i, j) = PMP(pcols[(size_t)i], pcols[(size_t)j]);
                }
                bool imp_ok = true;
                if (again == 0 && by_energy && !did_preproj && nw0 == nact) {
                    if ((int)e_hist.size() != cur_nb) {
                        e_hist.assign((size_t)cur_nb, {});
                        lock.assign((size_t)cur_nb, -1.0);
                        e_est.assign((size_t)cur_nb, 1e300);
                    }
                    e_done = !act.empty();
                    double worst = 0.0, slow = 0.0;
                    for (int j = 0; j < nw0; j++) {
                        const int c = act[(size_t)j];
                        const double eta2 = std::fabs(H_u(cur_nb + j, c) - lam(c) * C1_w(c, j));
                        auto &h = e_hist[(size_t)c];
                        h.push_back(std::max(1e-300, std::sqrt(eta2 / std::max(std::fabs(lam(c) + sigma), still))));
                        const double f = fall_of(h);
                        const double e = e_est[(size_t)c] = h.back() * (1.0 + f) / (1.0 - f);
                        if (c >= n_check) continue;
                        worst = std::max(worst, e * f);
                        slow = std::max(slow, f);
                    }
                    std::vector<int> good; // columns of W whose mode passes by energy
                    for (int j = 0; j < nw0; j++) {
                        const int c = act[(size_t)j];
                        if (c >= n_check) continue;
                        const double e = e_est[(size_t)c], lim = e_limit(c);
                        lock[(size_t)c] = e <= lim ? std::fabs(lam(c)) : -1.0;
                        if (!(e * fall_of(e_hist[(size_t)c]) <= lim)) e_done = false; // the fall: this step still counts
                        else good.push_back(j);
                    }
                    if (tol_s > 0.0) {
                        // A pass over the elements takes four modes; it is worth less than the columns it would spare as long as fewer are ready,
                        // and until the last step it takes one pass, not a second one for one more mode.
                        // The motions of a free part have no stress to compare with.
                        std::vector<int> ask;
                        for (int j : good) if (!loose(act[(size_t)j])) ask.push_back(j);
                        const bool now = e_done || ask.size() >= 4;
                        const double t_ask = now_s();
                        if (now && !e_done)
                            while (ask.size() > 4) { lock[(size_t)act[(size_t)ask.back()]] = -1.0; ask.pop_back(); }
                        std::vector<double> tops;
                        if (now && pre.lanes_on() && !pre.linked) {
                            tops.assign(2 * ask.size() + 8, 0.0);
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
                            for (size_t q = 0; dev && q < ask.size(); q += 4) {
                                if (q && q % 8 == 0) hear_stress(); // no more than two passes wait, for the memory
                                ModalDev::Block of[8];
                                int col[8];
                                for (size_t v = 0; v < 8; v++) {
                                    const size_t k = q + v / 2;
                                    of[v] = v % 2 ? ModalDev::X : ModalDev::W;
                                    col[v] = k >= ask.size() ? -1 : v % 2 ? act[(size_t)ask[k]] : ask[k];
                                }
                                if (asked_z.size() <= q / 4 % 2) { asked_z.emplace_back(); asked_z.back().resize(8 * (size_t)n); }
                                dev->lanes(of, col, asked_z[q / 4 % 2].data());
                                for (size_t k = q; k < std::min(q + 4, ask.size()); k++) { asked.push_back(act[(size_t)ask[k]]); asked_f.push_back(fall_of(e_hist[(size_t)asked.back()])); }
                            }
                            for (size_t q = 0; !dev && q < ask.size(); q += 4) {
                                const double *x[8] = {};
                                for (size_t k = q; k < std::min(q + 4, ask.size()); k++) { x[2 * (k - q)] = W.col_ptr(ask[k]); x[2 * (k - q) + 1] = X.col_ptr(act[(size_t)ask[k]]); }
                                pre.stress_peaks(m, x, &tops[2 * q]);
                            }
#endif
                        } else if (now) {
                            // K W and M W have done their work (the fallback below makes them anew): their memory serves the stress in the meantime
                            KW.release(); MW.release();
                            tops.assign(2 * ask.size(), 0.0);
                            for (size_t q0 = 0; q0 < ask.size(); q0 += 4) { // four modes, eight shapes: one pass over the elements
                                const size_t nq = std::min((size_t)4, ask.size() - q0);
                                s_shapes.resize(2 * nq);
                                for (size_t q = 0; q < nq; q++)
                                    for (int z = 0; z < 2; z++) {
                                        Vec &u = s_shapes[2 * q + (size_t)z];
                                        u.resize(3 * (size_t)m.n_nodes);
                                        fine.expand_one(z ? X.col_ptr(act[(size_t)ask[q0 + q]]) : W.col_ptr(ask[q0 + q]), u.data());
                                    }
                                s_of.renew();
                                for (size_t q = 0; q < 2 * nq; q++) tops[2 * q0 + q] = s_of.peak(q);
                            }
                            s_of.drop();
                            std::vector<Vec>().swap(s_shapes);
                        }
                        double top = 0.0;
                        std::string each;
                        for (size_t q = 0; q < ask.size() && asked.empty(); q++) {
                            const int c = act[(size_t)ask[q]];
                            if (!now) { lock[(size_t)c] = -1.0; continue; }
                            const double f = fall_of(e_hist[(size_t)c]), sw = tops[2 * q], sx = tops[2 * q + 1];
                            const double left = sw / std::max(sx, 1e-300) * std::max(1.0, f * (1.0 + f) / (1.0 - f));
                            top = std::max(top, left);
                            if (opts.verbose) each += " " + std::to_string(c + 1) + ":" + std::to_string(1e6 * left).substr(0, 6);
                            if (!(left <= tol_s)) { lock[(size_t)c] = -1.0; e_done = false; }
                        }
                        if (opts.verbose && now && asked.empty()) std::fprintf(stderr, "    stress error after this step %.2e in %zu modes, %.1f ms; each in 1e-6:%s\n", top, ask.size(), 1e3 * (now_s() - t_ask), each.c_str());
                    }
                    if (pre.face.on && it == 0 && !face_took.empty()) {
                        // Does the glued face hold back the iteration? It does where the exact solve took a good part of the error out of the start.
                        double part = 0.0;
                        for (int j = 0; j < nw0; j++) {
                            const int c = act[(size_t)j];
                            if (c < n_check && c < (int)face_took.size())
                                part = std::max(part, std::sqrt(std::max(0.0, face_took[(size_t)c]) / std::max(std::fabs(lam(c) + sigma), still)) / e_hist[(size_t)c].back());
                        }
                        pre.face.on = part >= env_num("FS_MODAL_FACE_PART", 0.3);
                        if (prof.on) std::fprintf(stderr, "  glued face: %.2f of the error, %s\n", part, pre.face.on ? "kept" : "dropped");
                    }
                    if (opts.verbose) std::fprintf(stderr, "    energy error after this step %.2e, falls by %.2f a step\n", worst, slow);
                }
                // Step 1a: implicit SVQB of W against X
                if (nw0 > 0) {
                    const double drop_tol_w = 1e-8, proj_tol_w = 1e-8;
                    G_w = 0.5 * (G_w + G_w.transpose());
                    Eigen::VectorXd d0_w(nw0);
                    double c_rel_w = 0.0;
                    for (int j = 0; j < nw0; j++) {
                        d0_w(j) = std::max(0.0, G_w(j, j));
                        if (d0_w(j) > 0.0)
                            c_rel_w = std::max(c_rel_w, C1_w.col(j).cwiseAbs().maxCoeff() / std::sqrt(d0_w(j)));
                    }
                    use_Sw = (c_rel_w >= 1e-11);
                    Eigen::MatrixXd Gp_w = G_w;
                    if (use_Sw) {
                        Gp_w.noalias() -= C1_w.transpose() * C1_w;
                        Gp_w = 0.5 * (Gp_w + Gp_w.transpose());
                    }
                    double dmax_w = 0.0;
                    for (int i = 0; i < nw0; i++) {
                        const double gn = (w_nrm2[(size_t)i] > 0.0) ? (Gp_w(i, i) / w_nrm2[(size_t)i]) : Gp_w(i, i);
                        dmax_w = std::max(dmax_w, gn);
                    }
                    if (!(dmax_w > 0.0)) {
                        kw = 0; use_Sw = false;
                    } else {
                        static const double w_proj_min = env_num("FS_MODAL_W_PROJ_MIN", 1e-5);
                        std::vector<int> alive_w;
                        alive_w.reserve((size_t)nw0);
                        bool tw_w = false;
                        for (int i = 0; i < nw0; i++) {
                            const double gn = (w_nrm2[(size_t)i] > 0.0) ? (Gp_w(i, i) / w_nrm2[(size_t)i]) : Gp_w(i, i);
                            if (!(d0_w(i) > 0.0 && Gp_w(i, i) > 0.0 && gn > drop_tol_w * dmax_w)) continue;
                            if (!use_Sw || Gp_w(i, i) >= w_proj_min * d0_w(i)) alive_w.push_back(i);
                            else if (Gp_w(i, i) > proj_tol_w * d0_w(i)) tw_w = true;
                        }
                        if (tw_w) {
                            imp_ok = false;
                            w_bad = true;
                        } else if (alive_w.empty()) {
                            kw = 0; use_Sw = false;
                        } else {
                            const int ma = (int)alive_w.size();
                            Eigen::VectorXd inv_s;
                            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_w(scaled_gram(Gp_w, alive_w, inv_s));
                            if (es_w.info() != Eigen::Success) {
                                imp_ok = false;
                            } else {
                                const auto &ev = es_w.eigenvalues();
                                const double emax = ev.maxCoeff();
                                int keep = 0;
                                // The Gram matrix is good to about 1e-15 of emax: a direction of 1e-6 comes out orthonormal to 1e-9.
                                // What lies below is a combination that the other directions nearly hold; the next step sees its rest.
                                const double ev_min = 1e-6 * emax;
                                for (int i = 0; i < ma; i++)
                                    if (ev(i) >= ev_min) keep++;
                                if (!(emax > 0.0) || keep == 0) {
                                    imp_ok = false;
                                } else {
                                    kw = keep;
                                    Tw = gram_basis(es_w, alive_w, inv_s, nw0, kw);
                                    if (use_Sw) {
                                        static const double sw_max = env_num("FS_MODAL_SW_MAX", 500.0);
                                        Sw.noalias() = -(C1_w * Tw);
                                        if (Sw.cwiseAbs().maxCoeff() > sw_max) { imp_ok = false; w_bad = true; }
                                    }
                                }
                            }
                        }
                    }
                }
                // Step 1b: implicit SVQB of P_sub against [X, W_orth]
                if (imp_ok && np0 > 0) {
                    const double drop_tol_p = 1e-4, fp_proj_min = 0.02, fp_ev_min = 1e-4;
                    G_p = 0.5 * (G_p + G_p.transpose());
                    Eigen::VectorXd d0_p(np0);
                    for (int j = 0; j < np0; j++) d0_p(j) = std::max(0.0, G_p(j, j));
                    Eigen::MatrixXd C2_p;
                    if (kw > 0) {
                        C2_p.noalias() = Tw.transpose() * C2_raw;
                        if (use_Sw) C2_p.noalias() += Sw.transpose() * C1_p;
                    }
                    Eigen::MatrixXd Gp_p = G_p;
                    Gp_p.noalias() -= C1_p.transpose() * C1_p;
                    if (kw > 0) Gp_p.noalias() -= C2_p.transpose() * C2_p;
                    Gp_p = 0.5 * (Gp_p + Gp_p.transpose());
                    double dmax_p = 0.0;
                    for (int i = 0; i < np0; i++) dmax_p = std::max(dmax_p, Gp_p(i, i));
                    if (!(dmax_p > 0.0)) {
                        kp = 0;
                    } else {
                        std::vector<int> alive_p;
                        alive_p.reserve((size_t)np0);
                        for (int i = 0; i < np0; i++) {
                            if (d0_p(i) > 0.0 && Gp_p(i, i) > 0.0 && Gp_p(i, i) > drop_tol_p * dmax_p &&
                                Gp_p(i, i) >= fp_proj_min * d0_p(i))
                                alive_p.push_back(i);
                        }
                        if (alive_p.empty()) {
                            kp = 0;
                        } else {
                            const int ma = (int)alive_p.size();
                            Eigen::VectorXd inv_s;
                            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_p(scaled_gram(Gp_p, alive_p, inv_s));
                            if (es_p.info() != Eigen::Success) {
                                imp_ok = false;
                            } else {
                                const auto &ev = es_p.eigenvalues();
                                const double emax = ev.maxCoeff();
                                int keep = 0;
                                for (int i = 0; i < ma; i++) if (ev(i) >= fp_ev_min * emax) keep++;
                                if (!(emax > 0.0) || keep == 0) {
                                    imp_ok = false;
                                } else {
                                    kp = keep;
                                    Tp = gram_basis(es_p, alive_p, inv_s, np0, kp);
                                    Eigen::MatrixXd S1p, S2p;
                                    S1p.noalias() = -(C1_p * Tp);
                                    if (kw > 0) S2p.noalias() = -(C2_p * Tp);
                                    if (S1p.cwiseAbs().maxCoeff() > 200.0 || (kw > 0 && S2p.cwiseAbs().maxCoeff() > 200.0)) {
                                        imp_ok = false;
                                    } else {
                                        Q_xp = S1p;
                                        if (kw > 0 && use_Sw) Q_xp.noalias() += Sw * S2p;
                                        if (kw > 0) Q_wp.noalias() = Tw * S2p;
                                    }
                                }
                            }
                        }
                    }
                }
                if (imp_ok) {
                    used_implicit = true;
                    if (kw > 0 || kp > 0) {
                        const int ntot = cur_nb + nw0 + np0;
                        const int ns_imp = cur_nb + kw + kp;
                        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(ntot, ns_imp);
                        Q.topLeftCorner(cur_nb, cur_nb).setIdentity();
                        if (kw > 0) {
                            if (use_Sw) Q.block(0, cur_nb, cur_nb, kw) = Sw;
                            Q.block(cur_nb, cur_nb, nw0, kw) = Tw;
                        }
                        if (kp > 0) {
                            Q.block(0, cur_nb + kw, cur_nb, kp) = Q_xp;
                            if (kw > 0) Q.block(cur_nb, cur_nb + kw, nw0, kp) = Q_wp;
                            Q.block(cur_nb + nw0, cur_nb + kw, np0, kp) = Tp;
                        }
                        H_raw.noalias() = Q.transpose() * (H_u * Q);
                        if (use_Sw && !did_preproj && kw > 0) {
                            const int nxw_c = cur_nb + kw;
                            const double xw_sc = std::max(lhi, H_raw.topLeftCorner(nxw_c, nxw_c).cwiseAbs().maxCoeff());
                            const double xw_as = (H_raw.topLeftCorner(nxw_c, nxw_c) - H_raw.topLeftCorner(nxw_c, nxw_c).transpose()).cwiseAbs().maxCoeff();
                            if (xw_as > 1e-4 * xw_sc) { used_implicit = false; w_bad = true; }
                        }
                    }
                    if (used_implicit && prof.on) prof.n_imp_gram++;
                }
                if (opts.verbose && !used_implicit)
                    std::fprintf(stderr, "    it %d: the short way refuses, %s, try %d\n", it, w_bad ? "W lies in X" : "P", again + 1);
                if (used_implicit || !w_bad || again == 2) break;
                lossy = true;
                if (prof.on) ti = now_s();
                const Eigen::MatrixXd Cn = -C1_w;
                if (dev) dev->w_add_x(Cn, w_nrm2);
                else fused_nn_add_and_nrm2(X, Cn, W, w_nrm2);
                if (prof.on) { prof.svqb_w_pre += now_s() - ti; ti = now_s(); }
                if (dev) dev->apply_km(ModalDev::W);
                else fine.apply_KM_block(W, KW, MW, /*bc_clean=*/!eq.active);
                if (prof.on) { prof.km += now_s() - ti; prof.km_cols += nw0; ti = now_s(); }
            }
        }

        if (!used_implicit) {
            hear_stress();
            if (prof.on) { prof.n_imp_fb++; ti = now_s(); }
            kw = 0; kp = 0;
            AlignedMat KP, MP, MPact;
            if (dev) { // the long way is the CPU's, on copies; X and P go back below
                dev->get(ModalDev::X, X); dev->get(ModalDev::W, W); dev->get(ModalDev::P, P);
                mx_ok = false;
            }
            if (!mx_ok) { fine.apply_KM_block(X, KX, MX, /*bc_clean=*/!eq.active); mx_ok = true; }
            if (np0 > 0) fine.apply_KM_block(P, KP, MP, /*bc_clean=*/!eq.active);
            if (!did_preproj && nw0 > 0) {
                const int n_preproj = preproject_W_against_X(W, X, MX, &w_nrm2);
                if (prof.on) { prof.svqb_w_pre += now_s() - ti; ti = now_s(); }
                nw0 = (n_preproj > 0) ? (int)W.cols() : 0;
                if (nw0 > 0) {
                    fine.apply_KM_block(W, KW, MW, /*bc_clean=*/!eq.active);
                    if (prof.on) { prof.km += now_s() - ti; prof.km_cols += nw0; ti = now_s(); }
                }
            }
            if (nw0 > 0) {
                kw = svqb_m_ortho(W, MW, &KW, &X, &MX, &KX, 1e-8, 1e-8, nullptr, nullptr, nullptr, &svqb_ws,
                                  nullptr, -1, nullptr, nullptr, nullptr, w_nrm2.data());
                if (prof.on) { prof.svqb_w_orth += now_s() - ti; ti = now_s(); }
            }
            int svqb_p_path = 0;
            Pact.resize(n, 0);
            AlignedMat KPact(n, 0);
            if (np0 > 0) {
                bool identity_all = (np0 == P.cols());
                for (int j = 0; j < np0 && identity_all; j++) identity_all = (pcols[(size_t)j] == j);
                kp = svqb_m_ortho(P, MP, &KP, &X, &MX, &KX, 1e-4, 1e-4,
                                  kw > 0 ? &W : nullptr, kw > 0 ? &MW : nullptr, kw > 0 ? &KW : nullptr, &svqb_ws,
                                  identity_all ? nullptr : pcols.data(), np0, &Pact, &MPact, &KPact, nullptr, &svqb_p_path);
            }
            if (prof.on) {
                const double dtp = now_s() - ti;
                if (svqb_p_path == 3) { prof.svqb_p_cgs += dtp; prof.n_svqb_p_cgs++; }
                else if (svqb_p_path > 0) { prof.svqb_p_fpb += dtp; prof.n_svqb_p_fpb++; }
                ti = now_s();
            }
            if (kw == 0 && kp == 0) break;
            fused_rr_gram(X, KX, kw > 0 ? &W : nullptr, kw > 0 ? &KW : nullptr,
                          kp > 0 ? &Pact : nullptr, kp > 0 ? &KPact : nullptr, H_raw);
        } else {
            if (kw == 0 && kp == 0) break;
        }

        int ns = cur_nb + kw + kp;

        double p_asym = 0.0, h_p_scale = lhi;
        if (kp > 0) {
            const int po = cur_nb + kw;
            p_asym = std::max(p_asym, (H_raw.block(0, po, cur_nb, kp) - H_raw.block(po, 0, kp, cur_nb).transpose()).cwiseAbs().maxCoeff());
            if (kw > 0)
                p_asym = std::max(p_asym, (H_raw.block(cur_nb, po, kw, kp) - H_raw.block(po, cur_nb, kp, kw).transpose()).cwiseAbs().maxCoeff());
            h_p_scale = std::max(h_p_scale, H_raw.block(po, po, kp, kp).cwiseAbs().maxCoeff());
        }

        // Check X-W symmetry as well
        const int nxw = cur_nb + kw;
        const double xw_scale = std::max(lhi, H_raw.topLeftCorner(nxw, nxw).cwiseAbs().maxCoeff());
        const double xw_asym = (H_raw.topLeftCorner(nxw, nxw) - H_raw.topLeftCorner(nxw, nxw).transpose()).cwiseAbs().maxCoeff();

        bool drop_p = (kp > 0 && p_asym > 1e-3 * std::max(xw_scale, h_p_scale));
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
        bool rr_ok = false;
        if (!drop_p) {
            Eigen::MatrixXd H = 0.5 * (H_raw + H_raw.transpose());
            es.compute(H);
            rr_ok = (es.info() == Eigen::Success);
            if (rr_ok && kp > 0 && es.eigenvalues()(0) < -1e-4 * lhi) {
                // Spurious negative Ritz value induced by P -> reject Pact!
                drop_p = true;
            }
        }
        if (drop_p) {
            if (opts.verbose)
                std::fprintf(stderr, "    [guard] drop_p at it %d (kp=%d p_asym=%.2e scale=%.2e)\n", it, kp, p_asym, std::max(xw_scale, h_p_scale));
            kp = 0;
            ns = cur_nb + kw;
            if (kw == 0) {
                P.resize(n, 0); p_col_of_mode.clear();
                if (dev) { X.release(); W.release(); KX.release(); MX.release(); KW.release(); MW.release(); }
                if (prof.on) prof.rr_gram += now_s() - ti;
                if (!do_exact_refresh(prof.refresh)) break;
                last_refresh_it = it;
                continue;
            }
            Eigen::MatrixXd Hxw = 0.5 * (H_raw.topLeftCorner(ns, ns) + H_raw.topLeftCorner(ns, ns).transpose());
            es.compute(Hxw);
            rr_ok = (es.info() == Eigen::Success);
        }
        if (!rr_ok) break;
        if (prof.on) { prof.rr_gram += now_s() - ti; ti = now_s(); }

        // If even [X, W] shows negative spurious eigenvalue or asymmetry, refresh X immediately
        const bool need_x_refresh = (xw_asym > 1e-3 * xw_scale) || (es.eigenvalues()(0) < -1e-4 * lhi);
        lam_rr = es.eigenvalues().head(cur_nb);
        const bool ends = e_done && !need_x_refresh && !drop_p;  // if the stress asked for is good as well
        const bool last = ends && asked.empty();                 // only X is needed

        const Eigen::MatrixXd CX = es.eigenvectors().leftCols(cur_nb);
        const Eigen::MatrixXd CX_x = CX.topRows(cur_nb);
        const Eigen::MatrixXd CX_w = (kw > 0) ? Eigen::MatrixXd(CX.middleRows(cur_nb, kw)) : Eigen::MatrixXd();
        const Eigen::MatrixXd CX_p = (kp > 0) ? Eigen::MatrixXd(CX.bottomRows(kp)) : Eigen::MatrixXd();

        // Prepare conjugate direction coefficients Cw, Cp (prune converged & non-guard P cols!)
        static const bool prune_inact_p = (env_num("FS_MODAL_PRUNE_P", 1.0) != 0.0);
        int n_valid_p = 0;
        Eigen::MatrixXd Cw_p, Cp_p, p_in_basis;
        std::vector<double> p_scale((size_t)cur_nb, 0.0);
        if (!last && !drop_p && (kw + kp > 0)) {
            std::vector<char> is_act((size_t)cur_nb, 0);
            for (int c : act) is_act[(size_t)c] = 1;
            Eigen::MatrixXd Cwp = CX.bottomRows(kw + kp);
            p_col_of_mode.assign((size_t)cur_nb, -1);
            for (int c = 0; c < cur_nb; c++) {
                if (prune_inact_p && !is_act[(size_t)c]) continue;
                const double cn = Cwp.col(c).norm();
                const double min_cn = is_act[(size_t)c] ? 1e-10 : 1e-4;
                if (cn > min_cn) {
                    if (n_valid_p != c) Cwp.col(n_valid_p) = Cwp.col(c);
                    Cwp.col(n_valid_p) *= (1.0 / cn);
                    p_col_of_mode[(size_t)c] = n_valid_p;
                    p_scale[(size_t)c] = cn;
                    n_valid_p++;
                }
            }
            if (n_valid_p > 0) {
                Cwp.conservativeResize(kw + kp, n_valid_p);
                if (kw > 0) Cw_p = Cwp.topRows(kw);
                if (kp > 0) Cp_p = Cwp.bottomRows(kp);
                p_in_basis = Eigen::MatrixXd::Zero(ns, n_valid_p);
                p_in_basis.bottomRows(kw + kp) = Cwp;
            } else {
                p_col_of_mode.clear();
            }
        } else {
            p_col_of_mode.clear();
        }

        // Only X is needed after the last step, and it takes a second block
        if (last) { KX.release(); MX.release(); KW.release(); MW.release(); }

        // Fused L1-packed updates of (X, P)
        static const bool nt_xn = (env_num("FS_MODAL_NT_XN", 1.0) != 0.0);
        static const bool nt_pn = (env_num("FS_MODAL_NT_PN", 1.0) != 0.0);
        static const double drop_cxp_tol = env_num("FS_MODAL_DROP_CXP", 1.0);
        const int *pcol_ptr = (n_valid_p > 0) ? p_col_of_mode.data() : nullptr;
        const double *pscale_ptr = (n_valid_p > 0) ? p_scale.data() : nullptr;
        if (used_implicit) {
            // Map Ritz coefficients from orthonormal [X, W_orth, P_orth] back to raw [X, W, P_sub]
            Eigen::MatrixXd CX_x_raw = CX_x;
            Eigen::MatrixXd CX_w_raw, CX_p_raw, Cx_p_raw, Cw_p_raw, Cp_p_raw;
            const bool have_w_raw = (kw > 0);
            const bool have_p_raw = (kp > 0);
            if (have_w_raw) {
                CX_w_raw.noalias() = Tw * CX_w;
                if (have_p_raw) CX_w_raw.noalias() += Q_wp * CX_p;
            }
            if (have_p_raw) CX_p_raw.noalias() = Tp * CX_p;
            for (int c = 0; c < cur_nb; c++) {
                if (n_valid_p == 0 || p_col_of_mode[(size_t)c] < 0) {
                    if (have_w_raw && use_Sw) CX_x_raw.col(c).noalias() += Sw * CX_w.col(c);
                    if (have_p_raw) CX_x_raw.col(c).noalias() += Q_xp * CX_p.col(c);
                }
            }
            bool have_cx_p = false;
            if (n_valid_p > 0) {
                if ((have_w_raw && use_Sw) || have_p_raw) {
                    Cx_p_raw = Eigen::MatrixXd::Zero(cur_nb, n_valid_p);
                    if (have_w_raw && use_Sw) Cx_p_raw.noalias() += Sw * Cw_p;
                    if (have_p_raw) Cx_p_raw.noalias() += Q_xp * Cp_p;
                    if (drop_cxp_tol > 0.0 && Cx_p_raw.colwise().norm().maxCoeff() <= drop_cxp_tol) {
                        for (int c = 0; c < cur_nb; c++) {
                            const int pc = p_col_of_mode[(size_t)c];
                            if (pc >= 0) CX_x_raw.col(c).noalias() += p_scale[(size_t)c] * Cx_p_raw.col(pc);
                        }
                        p_in_basis.topRows(cur_nb) = -Cx_p_raw; // P goes without its part along X
                    } else {
                        have_cx_p = true;
                    }
                }
                if (have_w_raw) {
                    Cw_p_raw.noalias() = Tw * Cw_p;
                    if (have_p_raw) Cw_p_raw.noalias() += Q_wp * Cp_p;
                }
                if (have_p_raw) Cp_p_raw.noalias() = Tp * Cp_p;
            }
            const int *pin = have_p_raw ? pcols.data() : nullptr;
            const int npin = have_p_raw ? np0 : 0;
            const Eigen::MatrixXd *cxp_ptr = have_cx_p ? &Cx_p_raw : nullptr;
            if (dev)
                dev->update(CX_x_raw, have_w_raw ? &CX_w_raw : nullptr, (have_w_raw && n_valid_p > 0) ? &Cw_p_raw : nullptr,
                            have_p_raw ? &CX_p_raw : nullptr, (have_p_raw && n_valid_p > 0) ? &Cp_p_raw : nullptr, cxp_ptr, pin, npin, n_valid_p, pcol_ptr, pscale_ptr);
#ifdef __AVX__
            // In place (Xn = X, Pn = P): safe only on the L1 wp_tile path with one X k-tile, where every output row
            // is written after all inputs of that row are packed (see fused_rr_update_pair)
            bool inpl = !dev && have_p_raw && n_valid_p > 0 && cur_nb <= NN_K_TILE && (kw + np0) > 0;
            if (inpl) {
                int m_wp = n_valid_p;
                for (int c = 0; c < cur_nb; c++) if (p_col_of_mode[(size_t)c] < 0) m_wp++;
                const size_t ld = (size_t)X.outerStride();
                inpl = (m_wp <= 32) && (int)X.cols() == cur_nb && (int)CX_x_raw.cols() == cur_nb &&
                       P.outerStride() == X.outerStride() && P.capacity() >= ld * (size_t)n_valid_p;
            }
#else
            const bool inpl = false;
#endif
            // The first step has no P yet: the new one takes the place of W
            const bool first = !dev && !inpl && have_w_raw && !have_p_raw && n_valid_p > 0 && cur_nb <= NN_K_TILE && (int)W.cols() >= n_valid_p && cur_nb <= 32 &&
                               (int)X.cols() == cur_nb && (int)CX_x_raw.cols() == cur_nb;
            if (first) {
                fused_rr_update_pair(X, CX_x_raw, &W, &CX_w_raw, &Cw_p_raw, (const AlignedMat *)nullptr, nullptr, nullptr,
                                     X, &W, n_valid_p, pcol_ptr, pscale_ptr, nullptr, 0, cxp_ptr, nt_xn, nt_pn);
                P.swap(W);
            } else if (inpl) {
                fused_rr_update_pair(X, CX_x_raw,
                                     have_w_raw ? &W : nullptr, have_w_raw ? &CX_w_raw : nullptr, have_w_raw ? &Cw_p_raw : nullptr,
                                     &P, &CX_p_raw, &Cp_p_raw, X, &P, n_valid_p, pcol_ptr, pscale_ptr, pin, npin, cxp_ptr, nt_xn, nt_pn);
            } else if (!dev) {
                if (!svqb_ws.Vn.data()) svqb_ws.Vn.swap(KW); // K W has done its work
                fused_rr_update_pair(X, CX_x_raw,
                                     have_w_raw ? &W : nullptr, have_w_raw ? &CX_w_raw : nullptr, (have_w_raw && n_valid_p > 0) ? &Cw_p_raw : nullptr,
                                     have_p_raw ? &P : nullptr, have_p_raw ? &CX_p_raw : nullptr, (have_p_raw && n_valid_p > 0) ? &Cp_p_raw : nullptr,
                                     svqb_ws.Vn, n_valid_p > 0 ? &Pact : nullptr, n_valid_p, pcol_ptr, pscale_ptr, pin, npin, cxp_ptr, nt_xn, nt_pn);
                X.swap(svqb_ws.Vn);
                if (!KW.data()) KW.swap(svqb_ws.Vn);
                if (n_valid_p > 0) P.swap(Pact); else P.resize(n, 0);
            }
        } else {
            fused_rr_update_pair(X, CX_x,
                                 kw > 0 ? &W : nullptr, kw > 0 ? &CX_w : nullptr, (kw > 0 && n_valid_p > 0) ? &Cw_p : nullptr,
                                 kp > 0 ? &Pact : nullptr, kp > 0 ? &CX_p : nullptr, (kp > 0 && n_valid_p > 0) ? &Cp_p : nullptr,
                                 svqb_ws.Vn, n_valid_p > 0 ? &P : nullptr, n_valid_p, pcol_ptr, pscale_ptr, nullptr, -1, nullptr, nt_xn, nt_pn);
            X.swap(svqb_ws.Vn);
            if (n_valid_p == 0) P.resize(n, 0);
            if (dev) {
                P.conservativeResizeCols(n_valid_p);
                dev->put(ModalDev::X, X); dev->put(ModalDev::P, P); dev->set_cols(ModalDev::W, 0);
                X.release(); P.release(); W.release(); KX.release(); MX.release(); KW.release(); MW.release();
            }
        }
        svqb_ws.Vn.release(); svqb_ws.KVn.release(); svqb_ws.MVn.release(); Pact.release();
        if (act.size() < widest) fs::pool::pool().tidy(); // smaller blocks from here on
        widest = act.size();
        if (last) { ritz = true; it_done = it + 1; if (prof.on) prof.rr_upd += now_s() - ti; break; }
        if (ends) {
            const bool soon = sigma == 0.0 && (int)lam_rr.size() >= n_check; // the polish leaves this X as it is
            if (soon) dev->get_soon(true);
            if (hear_stress()) { ritz = true; it_done = it + 1; if (prof.on) prof.rr_upd += now_s() - ti; break; }
            if (soon) dev->get_soon(false);
        }
        mx_ok = false;
        if (n_valid_p > 0) {
            XMP.noalias() = CX.transpose() * p_in_basis;
            PMP.noalias() = p_in_basis.transpose() * p_in_basis;
            const Eigen::MatrixXd Hp = 0.5 * (H_raw.topLeftCorner(ns, ns) + H_raw.topLeftCorner(ns, ns).transpose()) * p_in_basis;
            XKP.noalias() = CX.transpose() * Hp;
            PKP.noalias() = p_in_basis.transpose() * Hp;
            PKP = 0.5 * (PKP + PKP.transpose()).eval();
        }
        if (prof.on) prof.rr_upd += now_s() - ti;

        e_done = false;
        // Periodic (every 25 iters) or drift-triggered exact K*X, M*X refresh + RR
        if (need_x_refresh || (it + 1) % 25 == 0) {
            if (!do_exact_refresh(prof.refresh)) break;
            last_refresh_it = it;
        }
        if (dev && !mx_ok && !lossy) { // the next step begins with this: the GPU does it while the CPU looks at the stress
            dev->apply_km(ModalDev::X);
            mx_ok = true;
        }
        hear_stress();
    }
    hear_stress();
    landed.dev = nullptr;
    std::vector<fs::NoInitVec<float>>().swap(asked_z);

    fs::mem::mark("modal: steps");
    // Final exact verification & fused Rayleigh-Ritz polish on converged modes (reuses X/KX/MX, parallel norms!)
    if (!went_direct) {
        double tp = prof.on ? now_s() : 0.0;
        // The loop is done: free its work blocks before the polish K*X, M*X and SVQB scratch are allocated
        P.release(); Ract.release(); W.release(); KW.release(); MW.release();
        Pact.release();
        fs::pool::pool().tidy();
        if (dev) dev->set_cols(ModalDev::X, n_check);
        else X.conservativeResizeCols(n_check);
        // The last step was a Rayleigh-Ritz step on exact products: its shapes are orthonormal and its values right, a second
        // one changes nothing. Rigid motions want it: their value, zero, is the difference of numbers of the size of the shift.
        const bool as_is = ritz && sigma == 0.0 && (int)lam_rr.size() >= n_check;
        Eigen::VectorXd lam_f;
        int nk = n_check;
        if (as_is) lam_f = lam_rr.head(n_check);
        else if (dev) {
            dev->apply_km(ModalDev::X);
            nk = dev_ortho(lam_f);
        } else {
            fine.apply_KM_block(X, KX, MX, /*bc_clean=*/!eq.active);
            nk = svqb_rr_fused(X, MX, KX, lam_f, svqb_ws);
        }
        if (dev) dev->get(ModalDev::X, X);
        Eigen::VectorXd ev_f(nk), sk_f(nk), sm_f(nk), rn_f(nk);
        if (as_is) {
            ev_f = lam_f; sk_f = lam_f.cwiseAbs(); sm_f.setOnes(); // rel_res: the error of the value, the square of that of the shape
            for (int c = 0; c < nk; c++) rn_f(c) = (int)e_est.size() > c ? std::fabs(lam_f(c)) * std::min(1.0, e_est[(size_t)c] * e_est[(size_t)c]) : 0.0;
        } else if (dev) {
            ev_f = lam_f;
            if (nk > 0) dev->norms(lam_f, sk_f.data(), sm_f.data(), rn_f.data());
            sk_f = sk_f.cwiseSqrt(); sm_f = sm_f.cwiseSqrt(); rn_f = rn_f.cwiseSqrt();
        } else if (nk > 0) {
            if (spin_n && nk <= 64) {
                const int T = fsspin::threads();
                const bool have_lf = ((int)lam_f.size() == nk);
                std::vector<double> acc((size_t)T * (size_t)nk * 4, 0.0);
                auto fp1 = [&](int t) {
                    int lo, hi;
                    split_range_al8(n, t, T, lo, hi);
                    if (hi <= lo) return;
                    double *at = &acc[(size_t)t * (size_t)nk * 4];
                    for (int c = 0; c < nk; c++) {
                        const double ev_est = have_lf ? lam_f(c) : 0.0;
                        const double *xp = X.col_ptr(c), *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
                        double dl = 0.0, dk = 0.0, dm = 0.0, dr = 0.0;
                        for (int i = lo; i < hi; i++) {
                            const double kpi = kp[i], mpi = mp[i], ri = kpi - ev_est * mpi;
                            dl += xp[i] * kpi; dk += kpi * kpi; dm += mpi * mpi; dr += ri * ri;
                        }
                        at[4 * c + 0] = dl; at[4 * c + 1] = dk; at[4 * c + 2] = dm; at[4 * c + 3] = dr;
                    }
                };
                fsspin::pfor(T, fp1);
                std::vector<int> need_r;
                for (int c = 0; c < nk; c++) {
                    double dl = 0.0, dk = 0.0, dm = 0.0, dr = 0.0;
                    for (int t = 0; t < T; t++) {
                        const double *at = &acc[(size_t)t * (size_t)nk * 4];
                        dl += at[4 * c + 0]; dk += at[4 * c + 1]; dm += at[4 * c + 2]; dr += at[4 * c + 3];
                    }
                    ev_f(c) = dl; sk_f(c) = std::sqrt(dk); sm_f(c) = std::sqrt(dm);
                    if (have_lf && std::fabs(dl - lam_f(c)) * sm_f(c) <= 1e-10 * std::max(sk_f(c), std::fabs(dl) * sm_f(c)))
                        rn_f(c) = std::sqrt(dr);
                    else need_r.push_back(c);
                }
                if (!need_r.empty()) residual_norms(KX, MX, ev_f, need_r.data(), (int)need_r.size(), T, rn_f);
            } else {
                for (int c = 0; c < nk; c++) {
                    const double *xp = X.col_ptr(c), *kp = KX.col_ptr(c), *mp = MX.col_ptr(c);
                    double dl = 0.0, dk = 0.0, dm = 0.0, dr = 0.0;
                    for (int i = 0; i < n; i++) { dl += xp[i] * kp[i]; dk += kp[i] * kp[i]; dm += mp[i] * mp[i]; }
                    for (int i = 0; i < n; i++) { const double r = kp[i] - dl * mp[i]; dr += r * r; }
                    ev_f(c) = dl; sk_f(c) = std::sqrt(dk); sm_f(c) = std::sqrt(dm); rn_f(c) = std::sqrt(dr);
                }
            }
        }
        // Only X is read from here on: free the other LOBPCG blocks before the mode copies are made
        KX.release(); MX.release(); svqb_ws.Vn.release(); svqb_ws.KVn.release(); svqb_ws.MVn.release();
        const double lmin_cut = (fmin > 0.0) ? (FS_TWO_PI * fmin) * (FS_TWO_PI * fmin) : -1e300;
        const double lmax_cut = (fmax > 0.0) ? (FS_TWO_PI * fmax) * (FS_TWO_PI * fmax) : 1e300;
        const double lhi = nk > 0 ? std::max(std::fabs(ev_f(nk - 1)), 1e-30) : 1.0;

        int n_conv_final = 0;
        std::vector<int> taken;
        for (int c = 0; c < nk && (int)out.eigenvalues.size() < nev_req; c++) {
            const double ev = ev_f(c);
            if (ev < lmin_cut || ev > lmax_cut) continue;
            const double dn = std::max(sk_f(c), std::max(std::fabs(ev), 1e-4 * lhi) * sm_f(c));
            const double rr = (dn > 0.0) ? (rn_f(c) / dn) : 0.0;
            if (e_done || rr <= 10.0 * tol || ((int)lock.size() > c && lock[(size_t)c] >= 0.0)) n_conv_final++;
            const double rad = ev > 0.0 ? std::sqrt(ev) : 0.0;
            out.eigenvalues.push_back(ev);
            out.freq_rad.push_back(rad);
            out.freq_hz.push_back(rad / FS_TWO_PI);
            out.rel_res.push_back(rr);
            taken.push_back(c);
        }
        out.modes_q.resize(taken.size());
        auto copy = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (; lo < hi; lo++) { const double *x = X.col_ptr(taken[(size_t)lo]); out.modes_q[(size_t)lo] = Vec(x, x + n); }
        };
        fsspin::prange((long long)taken.size(), copy);
        out.n_converged = n_conv_final;
        if (prof.on) prof.polish = now_s() - tp;
    }

    out.iters += it_done;
    out.t_solve = now_s() - ts0;
    prof.dump(n, nc, it_done);
    std::string on_dev;
    if (dev) {
        on_dev = ", steps on " + dev->name();
        dev.reset();
#ifdef FS_HAVE_BATCH4
        if (opts.free_geometry) const_cast<Model &>(m).jinv.release();
#endif
    }

    // Fresh products say whether these are modes. If not, the other way has its turn, and what fails twice does not leave as a result
    if (went_direct) out.way = "factor";
    if (!good(sigma)) {
        if (pl) {
            pl->done = false;
            out.fallback = "the modes of the iteration failed their check";
            return out;
        }
        bool again = false;
        // after the iteration the factor, after that the factor as a preconditioner only
        for (int turn = went_direct ? 1 : 0; turn < 2 && direct > 0 && !again; turn++) {
            const char *why = turn ? "the modes of the factor failed their check" : "the modes of the iteration failed their check";
            if (opts.verbose) std::fprintf(stderr, "  %s: solved %s\n", why, turn ? "with exact products" : "directly");
            double first = 0.0;
            for (double v : out.eigenvalues) if (v > 1e-6 * std::fabs(out.eigenvalues.back()) && first == 0.0) first = v;
            ModalOut anew;
            anew.nev_requested = out.nev_requested; anew.n_dof = out.n_dof; anew.iters = out.iters;
            anew.t_setup = out.t_setup; anew.t_coarse_init = out.t_coarse_init; anew.t_solve = out.t_solve;
            std::swap(out, anew);
            openmp(true);
            went_direct = solve_modal_direct(fine, sigma == 0.0, first > 0.0 ? first : lam_scale, nev_req, fmin, fmax, opts.verbose, out, 1e300, tol, plan, openmp,
                                             turn > 0 ? 0.0 : env_num("FS_MODAL_FACTOR_WORTH", 1e-6));
            openmp(false);
            out.way = "factor";
            out.fallback = why;
            if (!went_direct) break;
            again = good(sigma);
        }
        if (!again) refuse("the natural frequencies failed the check of their accuracy: mesh the part again without very thin or flat elements");
    }

    // 6. Post-processing (expand mode shapes, participation factors, effective mass)
    const double tp0 = now_s();
    compute_modal_postproc(m, fine, out);
    out.t_post = now_s() - tp0;

    std::ostringstream ss;
    ss << "Modal p-MG LOBPCG: coarse=" << (pre.use_chol ? "sparse Cholesky" : "OrderedAmg")
       << " (" << nc << " dofs), sigma=" << sigma
       << ", lmax=" << pre.lmax << ", smooth_deg=" << pre.smooth_deg
       << ", coarse_init=" << (1e3 * out.t_coarse_init) << " ms" << on_dev << "\n";
    if (went_direct) ss << "The iteration stood still after " << it_done << " steps (flat elements): solved with a factor, shift " << out.shift << "\n";
    out.info = ss.str();
    return out;
}

ModalOut solve_modal(const Model &m, const ModalOpts &opts, ModalPreload *pl)
{
    if (modal_dev_maker) {
        if (gpu_size::modal(m.nq(), modes_wanted(m, frequency_step(m)), opts.device)) {
            if (modal_dev_warm) modal_dev_warm();
            try { return solve_modal_once(m, opts, pl, true); }
            catch (const ModalDevError &e) {
                std::fprintf(stderr, "modal: the CPU goes on: %s\n", e.what());
                if (pl && !pl->u_base.empty()) { // its steps are behind it and are not taken twice: the general solver has the state
                    pl->done = false;
                    ModalOut out;
                    out.fallback = "the GPU failed during the modes";
                    return out;
                }
            }
            fs::pool::pool().tidy();
        }
    }
    ModalOut out = solve_modal_once(m, opts, pl);
    // A part that turns freely until its load holds it (hinged and spinning) has no factor without the load. The iteration may still
    // find its state. The factor and all that belongs to it are gone by now, and the preload goes on with the step that is open
    if (pl && pl->iterate && !pl->done) {
        if (opts.verbose) std::fprintf(stderr, "  preload: the iteration takes over: %s\n", out.fallback.c_str());
        fs::pool::pool().tidy();
        out = solve_modal_once(m, opts, pl);
    }
    return out;
}

void write_modal_dat(const std::string &path, const ModalOut &out)
{
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) fail("cannot write " + path);
    const size_t nm = out.eigenvalues.size();
    std::fprintf(f, "\n                        S T E P       1\n\n\n");
    std::fprintf(f, "     E I G E N V A L U E   O U T P U T\n\n");
    std::fprintf(f, " MODE NO    EIGENVALUE                       FREQUENCY   \n");
    std::fprintf(f, "                                     REAL PART            IMAGINARY PART\n");
    std::fprintf(f, "                           (RAD/TIME)      (CYCLES/TIME     (RAD/TIME)\n\n");
    for (size_t k = 0; k < nm; k++) {
        const double eig = out.eigenvalues[k];
        const double rad = out.freq_rad[k];
        const double hz = out.freq_hz[k];
        const double imag = (eig < 0.0) ? std::sqrt(-eig) : 0.0;
        std::fprintf(f, "%7zu%16.7E%16.7E%16.7E%16.7E\n", k + 1, eig, rad, hz, imag);
    }

    std::fprintf(f, "\n     P A R T I C I P A T I O N   F A C T O R S\n\n");
    std::fprintf(f, "MODE NO.   X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION\n\n");
    for (size_t k = 0; k < nm; k++) {
        const auto &p = out.participation_factors[k];
        std::fprintf(f, "%7zu%16.7E%16.7E%16.7E%16.7E%16.7E%16.7E\n",
                     k + 1, p[0], p[1], p[2], p[3], p[4], p[5]);
    }

    std::fprintf(f, "\n     E F F E C T I V E   M O D A L   M A S S\n\n");
    std::fprintf(f, "MODE NO.   X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION\n\n");
    std::array<double, 6> tot_m = {0, 0, 0, 0, 0, 0};
    for (size_t k = 0; k < nm; k++) {
        const auto &em = out.effective_mass[k];
        for (int j = 0; j < 6; j++) tot_m[j] += em[j];
        std::fprintf(f, "%7zu%16.7E%16.7E%16.7E%16.7E%16.7E%16.7E\n",
                     k + 1, em[0], em[1], em[2], em[3], em[4], em[5]);
    }
    std::fprintf(f, "TOTAL  %16.7E%16.7E%16.7E%16.7E%16.7E%16.7E\n",
                 tot_m[0], tot_m[1], tot_m[2], tot_m[3], tot_m[4], tot_m[5]);

    std::fprintf(f, "\n     T O T A L   E F F E C T I V E   M A S S\n\n");
    std::fprintf(f, "           X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION\n\n");
    const auto &tm = out.total_effective_mass;
    std::fprintf(f, "       %16.7E%16.7E%16.7E%16.7E%16.7E%16.7E\n\n",
                 tm[0], tm[1], tm[2], tm[3], tm[4], tm[5]);

    std::fprintf(f, "\n     F R A C T I O N   O F   T O T A L S\n\n");
    std::fprintf(f, "           X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION\n\n");
    std::array<double, 6> frac = {0, 0, 0, 0, 0, 0};
    for (int j = 0; j < 6; j++) frac[j] = (tm[j] > 0.0) ? (tot_m[j] / tm[j]) : 0.0;
    std::fprintf(f, "       %16.7E%16.7E%16.7E%16.7E%16.7E%16.7E\n\n",
                 frac[0], frac[1], frac[2], frac[3], frac[4], frac[5]);

    std::fclose(f);
}

// ---------------------------------------------------------------- stress of the modes
// The rule of nodal_stress (model.cpp), for eight modes in one pass over the elements: the geometry of an element is worked out once,
// and the gradients of its shape functions are carried to the corners before the displacements come in. About a loaded state the
// stress is a product of two gradients, so there it is the stress of the integration points that is carried to the corners.
ModalStress::ModalStress(const Model &m_, const std::vector<Vec> &u_, const Vec *base_) : m(m_), u(u_), base(base_ && !base_->empty() ? base_ : nullptr) {}

template <class F> void ModalStress::team(F &&f) const // f(t) on every thread; the spinning team when there is one
{
    if (fsspin::threads() > 1) { fsspin::pfor(fsspin::threads(), f); return; }
    const int T = (int)mine.size();
#pragma omp parallel for schedule(static, 1) num_threads(T)
    for (int t = 0; t < T; t++) f(t);
}

void ModalStress::batch(size_t k0)
{
    const int E = m.n_elems, N = m.n_nodes;
    constexpr int V = 8;
    if (mine.empty()) {
        const int T = fsspin::threads() > 1 ? fsspin::threads() : std::max(1, omp_get_max_threads());
        mine.resize((size_t)T);
        share.assign((size_t)N, 0.0);
        auto split = [&](int t) {
            const int lo = (int)((long long)N * t / T), hi = (int)((long long)N * (t + 1) / T);
            for (int e = 0; e < E; e++) {
                const int *c = &m.tets[10 * (size_t)e];
                bool in = false;
                for (int a = 0; a < 10; a++)
                    if (c[a] >= lo && c[a] < hi) { in = true; share[(size_t)c[a]] += 1.0; }
                if (in) mine[(size_t)t].push_back(e);
            }
            for (int k = lo; k < hi; k++) if (share[(size_t)k] > 0.0) share[(size_t)k] = 1.0 / share[(size_t)k];
        };
        team(split);
    }
    if (!sum) sum.reset(new float[6 * (size_t)V * (size_t)N]);
    first = k0;
    tops.clear();
    count = std::min((size_t)V, u.size() - k0);
    const double *up[V];
    for (int v = 0; v < V; v++) up[v] = u[k0 + std::min((size_t)v, count - 1)].data();
    const bool has_ji = !m.jinv.empty();
    double dN4[120];
    if (!has_ji) fs_tet10_ref_grads4(dN4);
    static const int I[6] = {0, 1, 2, 0, 1, 2}, J[6] = {1, 2, 0, 3, 3, 3};
    const double GA = 0.5854101966249685, GB = 0.1381966011250105;
    const int T = (int)mine.size();
    auto work = [&](int t) {
        const int lo = (int)((long long)N * t / T), hi = (int)((long long)N * (t + 1) / T);
        std::fill(sum.get() + 6 * (size_t)V * (size_t)lo, sum.get() + 6 * (size_t)V * (size_t)hi, 0.0f);
        alignas(64) double U[30][V], nv[10][6][V], h[9][V];
        double xe[30], jo[36], wd[4], G[4][30];
        for (int e : mine[(size_t)t]) {
            const int *c = &m.tets[10 * (size_t)e];
            const double *ji = has_ji ? &m.jinv[36 * (size_t)e] : jo;
            if (!has_ji) {
                for (int a = 0; a < 10; a++)
                    for (int i = 0; i < 3; i++) xe[3 * a + i] = m.X[3 * (size_t)c[a] + i];
                fs_tet10_geom_t(dN4, xe, jo, wd);
            }
            for (int g = 0; g < 4; g++) fs_tet10_phys_grads(g, ji + 9 * g, G[g]);
            for (int z = 0; z < 30 && !base; z++) {
                const double all = GB * (G[0][z] + G[1][z] + G[2][z] + G[3][z]);
                for (int g = 0; g < 4; g++) G[g][z] = (G[g][z] - all) / (GA - GB);
            }
            for (int a = 0; a < 10; a++)
                for (int v = 0; v < V; v++)
                    for (int i = 0; i < 3; i++) U[3 * a + i][v] = up[v][3 * (size_t)c[a] + i];
            double lam, mu;
            m.elem_lame(e, lam, mu);
            for (int g = 0; g < 4; g++) {
                for (int r = 0; r < 3; r++) { // h[3 r + s] = d u_r / d x_s
                    __m256d s[6];
                    for (auto &x : s) x = _mm256_setzero_pd();
                    for (int a = 0; a < 10; a++) {
                        const __m256d u0 = _mm256_load_pd(U[3 * a + r]), u1 = _mm256_load_pd(U[3 * a + r] + 4);
                        for (int i = 0; i < 3; i++) {
                            const __m256d gi = _mm256_set1_pd(G[g][3 * a + i]);
                            s[2 * i] = _mm256_add_pd(s[2 * i], _mm256_mul_pd(u0, gi));
                            s[2 * i + 1] = _mm256_add_pd(s[2 * i + 1], _mm256_mul_pd(u1, gi));
                        }
                    }
                    for (int i = 0; i < 3; i++) { _mm256_store_pd(h[3 * r + i], s[2 * i]); _mm256_store_pd(h[3 * r + i] + 4, s[2 * i + 1]); }
                }
                if (base) { // dE = (F' H + H' F) / 2 with F = 1 + the gradient of the base
                    double F[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                    for (int a = 0; a < 10; a++)
                        for (int r = 0; r < 3; r++)
                            for (int i = 0; i < 3; i++) F[3 * r + i] += (*base)[3 * (size_t)c[a] + (size_t)r] * G[g][3 * a + i];
                    for (int v = 0; v < V; v++) {
                        auto fh = [&](int p, int q) { return F[p] * h[q][v] + F[3 + p] * h[3 + q][v] + F[6 + p] * h[6 + q][v]; };
                        const double e0 = fh(0, 0), e1 = fh(1, 1), e2 = fh(2, 2), tr = lam * (e0 + e1 + e2);
                        nv[g][0][v] = tr + 2.0 * mu * e0;
                        nv[g][1][v] = tr + 2.0 * mu * e1;
                        nv[g][2][v] = tr + 2.0 * mu * e2;
                        nv[g][3][v] = mu * (fh(0, 1) + fh(1, 0));
                        nv[g][4][v] = mu * (fh(1, 2) + fh(2, 1));
                        nv[g][5][v] = mu * (fh(0, 2) + fh(2, 0));
                    }
                    continue;
                }
                for (int v = 0; v < V; v++) {
                    const double tr = lam * (h[0][v] + h[4][v] + h[8][v]);
                    nv[g][0][v] = tr + 2.0 * mu * h[0][v];
                    nv[g][1][v] = tr + 2.0 * mu * h[4][v];
                    nv[g][2][v] = tr + 2.0 * mu * h[8][v];
                    nv[g][3][v] = mu * (h[1][v] + h[3][v]);
                    nv[g][4][v] = mu * (h[5][v] + h[7][v]);
                    nv[g][5][v] = mu * (h[6][v] + h[2][v]);
                }
            }
            for (int k = 0; k < 6 && base; k++)
                for (int v = 0; v < V; v++) {
                    const double all = GB * (nv[0][k][v] + nv[1][k][v] + nv[2][k][v] + nv[3][k][v]);
                    for (int g = 0; g < 4; g++) nv[g][k][v] = (nv[g][k][v] - all) / (GA - GB);
                }
            for (int q = 0; q < 6; q++)
                for (int k = 0; k < 6; k++)
                    for (int v = 0; v < V; v++) nv[4 + q][k][v] = 0.5 * (nv[I[q]][k][v] + nv[J[q]][k][v]);
            for (int a = 0; a < 10; a++) {
                if (c[a] < lo || c[a] >= hi) continue;
                float *out = sum.get() + 6 * (size_t)V * (size_t)c[a];
                const double *in = &nv[a][0][0];
                for (int k = 0; k < 6 * V; k += 4) _mm_storeu_ps(out + k, _mm_add_ps(_mm_loadu_ps(out + k), _mm256_cvtpd_ps(_mm256_load_pd(in + k))));
            }
        }
    };
    team(work);
}

void ModalStress::get(size_t k, Vec &S)
{
    if (count == 0 || k < first || k >= first + count) batch(k);
    S.resize(6 * (size_t)m.n_nodes);
    const size_t v = k - first;
    const long long N = m.n_nodes, T = (long long)mine.size();
    auto out = [&](int t) {
        for (long long i = N * t / T; i < N * (t + 1) / T; i++)
            for (size_t c = 0; c < 6; c++) S[6 * (size_t)i + c] = share[(size_t)i] * (double)sum[8 * (6 * (size_t)i + c) + v];
    };
    team(out);
}

double ModalStress::peak(size_t k)
{
    if (count == 0 || k < first || k >= first + count) batch(k);
    if (tops.empty()) { // all modes of the pass in one sweep over the nodes
        const long long N = m.n_nodes, T = (long long)mine.size();
        std::vector<double> top(8 * (size_t)T, 0.0);
        auto find = [&](int t) {
            __m256d big[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()};
            const __m256d half = _mm256_set1_pd(0.5), three = _mm256_set1_pd(3.0);
            auto sq = [](__m256d x) { return _mm256_mul_pd(x, x); };
            for (long long i = N * t / T; i < N * (t + 1) / T; i++) {
                const __m256d w = _mm256_set1_pd(share[(size_t)i] * share[(size_t)i]);
                for (int h = 0; h < 2; h++) {
                    __m256d s[6];
                    for (size_t c = 0; c < 6; c++) s[c] = _mm256_cvtps_pd(_mm_loadu_ps(&sum[8 * (6 * (size_t)i + c) + 4 * (size_t)h]));
                    const __m256d n = _mm256_add_pd(_mm256_add_pd(sq(_mm256_sub_pd(s[0], s[1])), sq(_mm256_sub_pd(s[1], s[2]))), sq(_mm256_sub_pd(s[2], s[0])));
                    const __m256d q = _mm256_add_pd(_mm256_add_pd(sq(s[3]), sq(s[4])), sq(s[5]));
                    big[h] = _mm256_max_pd(big[h], _mm256_mul_pd(w, _mm256_add_pd(_mm256_mul_pd(half, n), _mm256_mul_pd(three, q))));
                }
            }
            _mm256_storeu_pd(&top[8 * (size_t)t], big[0]);
            _mm256_storeu_pd(&top[8 * (size_t)t + 4], big[1]);
        };
        team(find);
        tops.assign(8, 0.0);
        for (size_t t = 0; t < (size_t)T; t++)
            for (size_t v = 0; v < 8; v++) tops[v] = std::max(tops[v], top[8 * t + v]);
        for (double &x : tops) x = std::sqrt(x);
    }
    return tops[k - first];
}

void write_modal_frd(const std::string &path, const Model &m, const ModalOut &out)
{
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) fail("cannot write " + path);
    const int N = m.n_nodes;
    // Map deck position -> solver node index so output is in deck node order
    std::vector<int> deck_to_solver((size_t)N, 0);
    for (int k = 0; k < N; k++) deck_to_solver[(size_t)m.deck_pos[k]] = k;

    std::fprintf(f, "    1Cfastsolve\n");
    char f0[13], f1[13], f2[13], fh[13];
    for (size_t mi = 0; mi < out.modes_u.size(); mi++) {
        const double hz = out.freq_hz[mi];
        fmt_frd_e12(hz, fh);
        std::fprintf(f, "  100CL  %3zu %s%12d                     0    1           1\n", mi + 101, fh, N);
        std::fprintf(f, " -4  DISP        4    1\n");
        std::fprintf(f, " -5  D1          1    2    1    0\n");
        std::fprintf(f, " -5  D2          1    2    2    0\n");
        std::fprintf(f, " -5  D3          1    2    3    0\n");
        std::fprintf(f, " -5  ALL         1    2    0    0    1ALL\n");
        const Vec &u = out.modes_u[mi];
        for (int dp = 0; dp < N; dp++) {
            const int k = deck_to_solver[(size_t)dp];
            const long long id = (long long)m.nid[k];
            fmt_frd_e12(u[3 * (size_t)k + 0], f0);
            fmt_frd_e12(u[3 * (size_t)k + 1], f1);
            fmt_frd_e12(u[3 * (size_t)k + 2], f2);
            // Exact 50-byte line: " -1" (3) + "%10lld" (10) + 3 * 12 (36) + "\n" (1) = 50
            std::fprintf(f, " -1%10lld%s%s%s\n", id, f0, f1, f2);
        }
        std::fprintf(f, " -3\n");
    }
    std::fprintf(f, " 9999\n");
    std::fclose(f);
}

} // namespace fs
