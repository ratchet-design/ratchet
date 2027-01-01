// Modes of a preloaded part. Method: K. J. Bathe, "Finite Element Procedures", 2nd ed., 9.3 and 11 (generalised eigenproblem, mode
// superposition) and R. D. Cook et al., "Concepts and Applications of Finite Element Analysis", 4th ed., 18.4 (stress stiffness in
// vibration). The iteration is the K-orthonormal LOBPCG of buckle.cpp on M phi = theta K_T phi, theta = 1 / omega^2: the largest theta
// are the lowest frequencies, and M may be singular (bolt and rigid-body reference dofs carry no mass).
#include "dynamics.hpp"
#include "buckle.hpp"
#include "buckle_kernel.h"
#include "krylov.hpp"
#include "modal_kernel.h"
#include "nl_elem.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <omp.h>

namespace fs {

namespace {
const double TWO_PI = 6.283185307179586;

double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int frequency_step(const Model &m)
{
    for (size_t s = 0; s < m.step_data.size(); s++)
        if (m.step_data[s].is_frequency) return (int)s;
    return -1;
}

// The six rigid motions (along x, y, z, about x, y, z through the origin) on the free q dofs.
std::vector<Vec> rigid_motions(const Model &m, const std::vector<char> &fixed)
{
    std::vector<Vec> R(6, Vec((size_t)m.nq(), 0.0));
    for (int p = 0; p < m.nq_nodes; p++) {
        const double *x = &m.X[3 * (size_t)m.keep[(size_t)p]];
        for (int c = 0; c < 6; c++) {
            double g[3] = {0.0, 0.0, 0.0};
            if (m.is_rot[(size_t)p]) {
                if (c >= 3) g[c - 3] = 1.0;
            } else if (c < 3) {
                g[c] = 1.0;
            } else { // e_c x r
                const int a = c - 3, b = (a + 1) % 3, d = (a + 2) % 3;
                g[b] = -x[d];
                g[d] = x[b];
            }
            for (int i = 0; i < 3; i++) {
                const size_t k = 3 * (size_t)p + (size_t)i;
                if (fixed[k]) continue;
                const double *ax = m.has_transform ? &m.node_Q[9 * (size_t)p + 3 * (size_t)i] : nullptr;
                R[(size_t)c][k] = ax ? ax[0] * g[0] + ax[1] * g[1] + ax[2] * g[2] : g[i];
            }
        }
    }
    return R;
}

// Spin softening: a point that moves by u in a part turning with omega feels omega^2 rho u more centrifugal force across the axis, so
// the stiffness loses omega^2 M (1 - d d') (Cook et al., 18.4). The density tensors of that mass; empty without *DLOAD, CENTRIF.
std::vector<double> spin_density(const Model &m, const std::vector<Model::GravLoad> &loads)
{
    std::vector<double> T;
    for (const auto &g : loads) {
        if (g.rot < 0) continue;
        if (T.empty()) T.assign(6 * (size_t)m.n_elems, 0.0);
        const double *d = m.rot_axes[(size_t)g.rot].dir;
        double *t = &T[6 * (size_t)g.elem];
        for (int i = 0; i < 3; i++) {
            t[i] += g.b[0] * (1.0 - d[i] * d[i]);
            t[3 + i] -= g.b[0] * d[i] * d[(i + 1) % 3];
        }
    }
    return T;
}

struct Softened : LinOp { // K - S
    const LinOp &K;
    const MassOp &S;
    mutable Vec s;
    Softened(const LinOp &k, const MassOp &m) : K(k), S(m) {}
    int size() const override { return K.size(); }
    void apply(const Vec &x, Vec &y) const override
    {
        K.apply(x, y);
        S.apply_block(1, &x, &s);
        for (size_t i = 0; i < y.size(); i++) y[i] -= s[i];
    }
};

// The preload is a row of linear static steps on tetrahedra of isotropic elastic material: solve_modal takes it along in its own operator.
bool plain_preload(const NlSolidProblem &prob, int step)
{
    const Model &m = prob.model();
    if (!has_modal_preload(m) || !m.C.empty() || !m.pilot_eq.empty()) return false;
    if (m.has_aniso || m.has_law || m.has_plastic || m.has_hyperelastic || m.has_contact || m.has_model_change || m.has_temperature || m.has_eigenstrain ||
        m.has_dynamic || m.has_nonzero_bc || m.has_spin_large)
        return false;
    for (const auto &sp : m.springs)
        if (sp.nonlinear || (sp.type == Deck::SpringType::SpringA && !sp.kept())) return false; // its line turns with the load
    auto fixed = [&](int s) -> const std::vector<char> & {
        const auto &sd = m.step_data[(size_t)s];
        if (sd.has_step_bc) return sd.fixed.get();
        return m.fixed;
    };
    for (int s = 0; s <= step; s++) {
        const auto &sd = m.step_data[(size_t)s];
        if (sd.nlgeom || !sd.u_bc.empty() || !sd.face_loads.empty() || !sd.elem_eigen.empty() || !sd.lock.empty()) return false;
        if (s < step && (sd.perturbation || !prob.is_linear_step(s) || fixed(s) != fixed(step))) return false;
    }
    return true;
}
} // namespace

MassOp::MassOp(const Model &m, const std::vector<char> &fixed, std::vector<double> density) : m_(m), fixed_(fixed), density_(std::move(density))
{
    const int nt = std::max(1, std::min(omp_get_max_threads(), 1 + m.n_elems / 500));
    lo_.resize((size_t)nt + 1);
    for (int t = 0; t <= nt; t++) lo_[(size_t)t] = (int)((long long)m.n_nodes * t / nt);
    elems_.resize((size_t)nt);
    for (int e = 0; e < m.n_elems; e++) {
        const int *c = &m.tets[10 * (size_t)e];
        for (int a = 0; a < 10; a++) {
            const int t = (int)(std::upper_bound(lo_.begin(), lo_.end(), c[a]) - lo_.begin()) - 1;
            auto &l = elems_[(size_t)t];
            if (l.empty() || l.back() != e) l.push_back(e);
        }
    }
}

void MassOp::apply_block(int nv, const Vec *X, Vec *Y) const
{
    const int n = m_.nq(), nt = (int)elems_.size();
    q_.resize((size_t)n);
    f_.resize(3 * (size_t)m_.n_nodes);
    for (int v = 0; v < nv; v++) {
        for (int i = 0; i < n; i++) q_[(size_t)i] = fixed_[(size_t)i] ? 0.0 : X[v][(size_t)i];
        m_.expand(q_, u_);
        auto range = [&](int t) {
            const int lo = lo_[(size_t)t], hi = lo_[(size_t)t + 1];
            std::fill(f_.begin() + 3 * (std::ptrdiff_t)lo, f_.begin() + 3 * (std::ptrdiff_t)hi, 0.0);
            double ue[30], fe[30];
            for (int e : elems_[(size_t)t]) {
                const int *c = &m_.tets[10 * (size_t)e];
                for (int a = 0; a < 10; a++)
                    for (int i = 0; i < 3; i++) ue[3 * a + i] = u_[3 * (size_t)c[a] + (size_t)i];
                if (!density_.empty()) {
                    const double *d = &density_[6 * (size_t)e];
                    for (int a = 0; a < 10; a++) {
                        const double x = ue[3 * a], y = ue[3 * a + 1], z = ue[3 * a + 2];
                        ue[3 * a] = d[0] * x + d[3] * y + d[5] * z;
                        ue[3 * a + 1] = d[3] * x + d[1] * y + d[4] * z;
                        ue[3 * a + 2] = d[5] * x + d[4] * y + d[2] * z;
                    }
                }
                fs_tet10_mass_apply(&m_.wdet[4 * (size_t)e], density_.empty() ? m_.elem_rho(e) : 1.0, ue, fe);
                for (int a = 0; a < 10; a++) {
                    if (c[a] < lo || c[a] >= hi) continue;
                    for (int i = 0; i < 3; i++) f_[3 * (size_t)c[a] + (size_t)i] += fe[3 * a + i];
                }
            }
        };
#pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
        for (int t = 0; t < nt; t++) range(t);
        m_.restrict(f_, Y[v]);
        for (int i = 0; i < n; i++)
            if (fixed_[(size_t)i]) Y[v][(size_t)i] = 0.0;
    }
}

bool has_modal_preload(const Model &m)
{
    const int f = frequency_step(m);
    if (f < 0 || !m.step_data[(size_t)f].perturbation) return false;
    for (int s = 0; s < f; s++)
        if (!m.step_data[(size_t)s].perturbation) return true;
    return false;
}

ModalOut solve_modal_preloaded(NlSolidProblem &prob, const ModalOpts &opts, const std::function<void(int, const Vec &)> &on_step)
{
    const double t0 = now_s();
    const Model &m = prob.model();
    const int step = frequency_step(m), n = m.nq();
    if (step < 0) fail("solve_modal_preloaded called on a model with no *FREQUENCY step");
    if (m.has_model_change) refuse("natural frequencies after a preload cannot be used with *MODEL CHANGE: leave the removed parts out of the model instead");
    const auto &sd = m.step_data[(size_t)step];

    ModalOut out;
    out.nev_requested = std::max(1, sd.freq_nev);

    const double tol = std::min(opts.tol, 1e-6);
    int told = 0; // steps that on_step has seen
    if (plain_preload(prob, step)) {
        ModalOpts mo = opts;
        mo.tol = tol;
        mo.free_geometry = false; // the stresses need it
        ModalPreload pl;
        Vec f_int((size_t)n), f_ext((size_t)n);
        struct Unsettled {};
        pl.next = [&](const Vec *q, Vec &load) {
            if (q) {
                prob.eval_residual(*q, 1.0, f_int, f_ext);
                load.resize((size_t)n);
                for (size_t i = 0; i < (size_t)n; i++) load[i] = f_ext[i] - f_int[i];
                if (pl.settled && !pl.settled(load)) throw Unsettled();
                prob.commit_state();
                prob.set_step_end_q(told, *q);
                prob.end_step(told);
                if (on_step) on_step(told, *q);
                told++;
            }
            prob.begin_step(told);
            if (told == step) {
                pl.soft = spin_density(m, prob.base_body_loads());
                return false;
            }
            const Vec rest((size_t)n, 0.0);
            prob.eval_residual(rest, 1.0, f_int, f_ext);
            load.resize((size_t)n);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i++) load[(size_t)i] = f_ext[(size_t)i] - f_int[(size_t)i];
            return true;
        };
        ModalOut fast;
        try {
            fast = solve_modal(m, mo, &pl);
        } catch (const Unsettled &) {
            fsspin::park(false);
            pl.done = false;
            fast.fallback = "a step of the preload failed the check of its forces";
        }
        const bool stable = pl.done && std::none_of(fast.eigenvalues.begin(), fast.eigenvalues.end(), [](double w2) { return w2 < 0.0; });
        if (stable && !fast.eigenvalues.empty() && fast.n_converged >= (int)fast.eigenvalues.size()) {
            fast.u_base = std::move(pl.u_base);
            return fast;
        }
        // free parts, loads near buckling
        out.fallback = !fast.fallback.empty() ? fast.fallback : pl.done ? "the modes about the preload did not settle" : "the part is not held, or not stable under the preload";
        if (opts.verbose) std::fprintf(stderr, "  preload: the general solver takes over: %s\n", out.fallback.c_str());
    }
    // Without a preload the part may be free: K + s M is positive definite, has the same modes and omega^2 + s
    double s = 0.0, soft = 0.0; // soft: a small part of the lowest elastic omega^2, except of a very slender part
    {
        double EV = 0.0, RV = 0.0, L2 = 0.0;
        for (int e = 0; e < m.n_elems; e++) {
            const double *w = &m.wdet[4 * (size_t)e], V = w[0] + w[1] + w[2] + w[3];
            EV += m.materials[(size_t)gp::mat_of(m, e)].E * V;
            RV += m.elem_rho(e) * V;
        }
        for (size_t i = 0; i < 3; i++) {
            double lo = m.X[i], hi = lo;
            for (size_t k = i; k < 3 * (size_t)m.n_nodes; k += 3) { lo = std::min(lo, m.X[k]); hi = std::max(hi, m.X[k]); }
            L2 += (hi - lo) * (hi - lo);
        }
        soft = 1e-3 * EV / (RV * L2);
    }
    if (!has_modal_preload(m)) prob.add_mass(s = soft);
    // With a preload the frequency step alone gets it, and only where the part is free and the load hardly turns it
    std::vector<Vec> rigid;
    auto amend = [&](const NlBuckleContext &ctx) {
        if (!has_modal_preload(m)) return false;
        const MassOp M(m, ctx.fixed());
        const MassOp S(m, ctx.fixed(), spin_density(m, prob.base_body_loads()));
        const Softened Ks(ctx.K(), S);
        const bool spins = !spin_density(m, prob.base_body_loads()).empty();
        rigid = rigid_motions(m, ctx.fixed());
        bool slight = false;
        if (!free_motions(m, step, ctx, spins ? (const LinOp &)Ks : ctx.K(), [&](int nv, const Vec *X, Vec *Y) { M.apply_block(nv, X, Y); }, rigid, soft, slight)) {
            rigid.clear();
            return false;
        }
        if (slight) prob.add_mass(s = soft, true);
        return slight;
    };
    NlBucklePreloadOut pre;
    try {
        pre = solve_buckle_preload_general(prob, step, tol, 1000, opts.verbose, [&](int k, const Vec &q) { if (k >= told && on_step) on_step(k, q); }, amend);
    } catch (const Refusal &) {
        throw;
    } catch (const std::runtime_error &e) { // another solver may still find the state
        refuse(std::string("the preload before the natural frequencies did not settle: lower the preload, or check the supports and contacts (") + e.what() + ")");
    }
    const std::vector<char> &fixed = pre.ctx.fixed();
    out.t_setup = now_s() - t0;

    double t1 = now_s();
    MassOp M(m, fixed);
    std::vector<double> spin = spin_density(m, prob.base_body_loads());
    const bool spins = !spin.empty();
    const MassOp S(m, fixed, std::move(spin));
    const Softened Ks(pre.ctx.K(), S);
    const PencilModes pm = solve_pencil(m, step, pre.ctx, spins ? Ks : pre.ctx.K(), [&](int nv, const Vec *X, Vec *Y) { M.apply_block(nv, X, Y); },
                                        out.nev_requested, tol, std::max(opts.maxiter, 80), opts.verbose, rigid, rigid.empty() ? 0.0 : soft, s);
    // Modes that come no closer but are as close as the count of the accurate ones below asks for are good (check_modes still looks at them)
    if (pm.stalled && std::any_of(pm.res.begin(), pm.res.end(), [&](double r) { return r > 10.0 * tol; }))
        refuse("the natural frequencies did not settle: no mode came closer to its end in the last 60 of " + std::to_string(pm.iters) + " iterations; lower the preload, or mesh the part again without very thin or flat elements");
    s += pm.shift;
    const char *unstable = "the preload is above the buckling load of the part (or its critical speed): its stiffness is no longer positive, so it has no natural frequencies; lower the preload or the speed, or support the part better";
    if (pm.indefinite) fail(unstable);
    out.iters = pm.iters;

    const double fmin = sd.freq_fmin, fmax = sd.freq_fmax;
    for (size_t k = 0; k < pm.theta.size(); k++) {
        if (!(pm.theta[k] > 0.0)) continue; // a motion without mass
        double w2 = 1.0 / pm.theta[k] - s;
        if (rigid.empty()) w2 = std::max(0.0, w2);
        // the turning of a part that nothing holds is no swing, whatever the load makes of it: it counts as 0 below
        else if (w2 < -1e-6 * s && !(k < pm.rigid.size() && pm.rigid[k] > 0.5)) fail(unstable);
        const double w = std::sqrt(std::max(0.0, w2)), hz = w / TWO_PI;
        if ((fmin > 0.0 && hz < fmin) || (fmax > 0.0 && hz > fmax)) continue;
        Vec q = pm.q[k];
        q.resize((size_t)n);
        for (double &v : q) v /= std::sqrt(pm.theta[k]); // phi' (K + s M) phi = 1 turned into phi' M phi = 1
        out.eigenvalues.push_back(w2);
        out.freq_rad.push_back(w);
        out.freq_hz.push_back(hz);
        out.rel_res.push_back(pm.res[k]);
        out.modes_q.push_back(std::move(q));
    }
    out.way = "general";
    {
        const ModesCheck c = check_modes(out, s, [&](const Eigen::MatrixXd &V, Eigen::MatrixXd &KV, Eigen::MatrixXd &MV) {
            const int k = (int)V.cols();
            KV.resize(n, k);
            MV.resize(n, k);
            const LinOp &K = spins ? (const LinOp &)Ks : pre.ctx.K();
            std::vector<Vec> x((size_t)k), y((size_t)k);
            for (int j = 0; j < k; j++) x[(size_t)j].assign(V.col(j).data(), V.col(j).data() + n);
            M.apply_block(k, x.data(), y.data());
            for (int j = 0; j < k; j++) {
                MV.col(j) = Eigen::Map<const Eigen::VectorXd>(y[(size_t)j].data(), n);
                K.apply(x[(size_t)j], y[(size_t)j]);
                KV.col(j) = Eigen::Map<const Eigen::VectorXd>(y[(size_t)j].data(), n) - (s - pm.shift) * MV.col(j); // K has the mass of a free part, not the shift
            }
        }, [&](const Eigen::MatrixXd &r) { return pm.energy(Vec(r.data(), r.data() + n)); });
        if (opts.verbose) std::fprintf(stderr, "  check of the modes: mass %.1e, values %.1e, rest %.1e\n", c.mass, c.value, c.rest);
        if (!c.ok(3e-3)) refuse("the natural frequencies after this preload failed the check of their accuracy: lower the preload, or mesh the part again without very thin or flat elements");
    }
    for (double &w2 : out.eigenvalues) w2 = std::max(0.0, w2);
    if (has_modal_preload(m)) m.expand(pre.q_base.empty() ? pre.q_preload : pre.q_base, out.u_base);
    out.n_converged = (int)std::count_if(out.rel_res.begin(), out.rel_res.end(), [&](double r) { return r <= 10.0 * tol; });
    if (out.n_converged < (int)out.rel_res.size())
        refuse("the natural frequencies after this preload did not settle: only " + std::to_string(out.n_converged) + " of " + std::to_string(out.rel_res.size()) + " are accurate; ask for fewer, or lower the preload");
    out.t_solve = now_s() - t1;

    t1 = now_s();
    for (int i = 0; i < n; i++) out.n_dof += !fixed[(size_t)i];
    const std::vector<Vec> R = rigid_motions(m, fixed);
    std::vector<Vec> MR(6);
    M.apply_block(6, R.data(), MR.data());
    for (size_t c = 0; c < 6; c++) out.total_effective_mass[c] = blas::dot(R[c], MR[c]);
    for (const Vec &q : out.modes_q) {
        std::array<double, 6> pf, em;
        for (size_t c = 0; c < 6; c++) { pf[c] = blas::dot(q, MR[c]); em[c] = pf[c] * pf[c]; }
        out.participation_factors.push_back(pf);
        out.effective_mass.push_back(em);
        Vec u;
        m.expand(q, u);
        out.modes_u.push_back(std::move(u));
    }
    out.t_post = now_s() - t1;
    return out;
}

void swing_stress(const NlSolidProblem &prob, const Vec &u_base, const Vec &u, Vec &S)
{
    const Model &m = prob.model();
    const Vec rest(u_base.empty() ? u.size() : 0, 0.0), &ub = u_base.empty() ? rest : u_base;
    prob.start_load_stress(ub.data(), u.data());
    nodal_stress(m, [&](int e, const double *ji, double *gp) {
        const auto &mp = m.materials[(size_t)gp::mat_of(m, e)];
        if (!mp.elastic.empty() || mp.is_hyperelastic) return prob.load_stress(e, ub.data(), u.data(), gp);
        double ue[30], ube[30], lam, mu;
        for (int a = 0; a < 10; a++)
            for (int i = 0; i < 3; i++) {
                const size_t k = 3 * (size_t)m.tets[10 * (size_t)e + (size_t)a] + (size_t)i;
                ue[3 * a + i] = u[k];
                ube[3 * a + i] = ub[k];
            }
        m.elem_lame(e, lam, mu);
        fs_tet10_gp_stress_tl(ji, lam, mu, ube, ue, gp);
    }, S);
}

} // namespace fs
