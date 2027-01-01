// Conjugate gradient and the solve driver: operator and preconditioner by method, equations by projection or,
// when they hold exactly the rigid body modes the stiffness leaves free, by a consistent singular solve.
#include "fastsolve.hpp"
#include "buckle.hpp"
#include "memtrack.hpp"
#include "loose.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include "spin.hpp"
#include "helper.hpp"
// B3 (round 21): with the spinning team on, the CG runs its OpenMP loops on one thread (no region starts); the fine
// apply's element ranges go to the team. The setup before it keeps the OpenMP threads of the rule in main.
namespace {
struct SpinCg {
    int k;
    SpinCg() : k(omp_get_max_threads()) { if (fsspin::threads()) omp_set_num_threads(1); }
    ~SpinCg() { if (fsspin::threads()) omp_set_num_threads(k); }
};
// Process-wide settings put back at the end of the scope, also when it is left by an exception (--serve and --batch go on after one)
struct CompactMfop {
    explicit CompactMfop(bool on) { fs::set_mfop_compact(on); }
    ~CompactMfop() { fs::set_mfop_compact(false); }
    CompactMfop(const CompactMfop &) = delete;
    CompactMfop &operator=(const CompactMfop &) = delete;
};
}
#include <exception>
#include <functional>
#include <future>

#include <Eigen/Dense>

namespace fs {

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

CgResult pcg(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter)
{
    const size_t n = b.size();
    CgResult res;
    SpinCg spin_cg_;
    x.assign(n, 0.0);
    const double bn = blas::norm(b);
    if (bn == 0) { res.converged = true; return res; }
    Vec r = b, z(n), p(n), Ap(n);
    const MfOp *mf_a = dynamic_cast<const MfOp *>(&A);
    const Pmg *pmg_m = dynamic_cast<const Pmg *>(&M);
    double rz = 0;
    if (pmg_m) rz = pmg_m->apply_dot(r, z);
    else { M.apply(r, z); rz = blas::dot(r, z); }
    p = z;
    for (int it = 1; it <= maxiter; it++) {
        const double pAp = mf_a ? mf_a->apply_dot(p, Ap) : (A.apply(p, Ap), blas::dot(p, Ap));
        if (!(pAp > 0)) fail("conjugate gradient: the operator or the preconditioner is not positive definite (p'Ap = " + std::to_string(pAp) + ")");
        const double al = rz / pAp;
        blas::axpy(al, p, x);
        blas::axpy(-al, Ap, r);
        res.iters = it;
        res.rel_res = blas::norm(r) / bn;
        if (res.rel_res <= tol) { res.converged = true; break; }
        double rz2 = 0;
        if (pmg_m) rz2 = pmg_m->apply_dot(r, z);
        else { M.apply(r, z); rz2 = blas::dot(r, z); }
        if (rz == 0.0 || !std::isfinite(rz) || !std::isfinite(rz2)) break; // a degenerate preconditioner: no next direction, x stays as it is, not converged
        blas::xpay(z, rz2 / rz, p);
        rz = rz2;
    }
    return res;
}

namespace {

// The solved steps of one operator, and what they give a later one. A load that is a sum of solved loads (the second case of a
// fatigue pair, a combination 1.2 D + 1.5 L) has the same sum of their solutions, with no iteration. Any other load starts from
// the best solution in their span: the A-orthogonal projection, for which x_i'A x_j = x_i'b_j needs no operator.
struct Solved {
    enum { MAX = 12 }; // the newest steps
    enum Start { NONE, NEAR, SUM };
    std::vector<const Vec *> x, b;
    Eigen::MatrixXd xb = Eigen::MatrixXd::Zero(MAX, MAX), bb = Eigen::MatrixXd::Zero(MAX, MAX); // x_i'b_j, b_i'b_j
    std::vector<double> rel, size; // the relative residual each was accepted at; the energy its error was measured against, square root
    int next = 0;

    // The energy the stop rule of pcg_err measures the error of x against: that of x, or of the whole field where supports move
    static double energy(const Model::Lift *lift, const Vec &x, double xb)
    {
        if (lift) xb = std::min(xb, lift->jj + (lift->f.empty() ? 0.0 : 2.0 * blas::dot(lift->f, x)) - xb);
        return std::max(0.0, xb);
    }
    // out[i] = v[i]'w
    static void dots(const std::vector<const Vec *> &v, const Vec &w, double *out)
    {
        const long long n = (long long)w.size(), B = 4096, nb = (n + B - 1) / B;
        const int k = (int)v.size();
        for (int i = 0; i < k; i++) out[i] = 0;
#pragma omp parallel for reduction(+ : out[:k]) schedule(static) if (n > FS_PAR_MIN)
        for (long long c = 0; c < nb; c++)
            for (int i = 0; i < k; i++) {
                const double *p = v[i]->data(), *q = w.data();
                const long long hi = std::min(n, (c + 1) * B);
                double t = 0;
                for (long long l = c * B; l < hi; l++) t += p[l] * q[l];
                out[i] += t;
            }
    }
    // y += sum a_i v[i]; returns |y|^2
    static double add(const std::vector<const Vec *> &v, const Eigen::VectorXd &a, Vec &y)
    {
        const long long n = (long long)y.size(), B = 4096, nb = (n + B - 1) / B;
        const int k = (int)v.size();
        double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n > FS_PAR_MIN)
        for (long long c = 0; c < nb; c++) {
            double *q = y.data();
            const long long lo = c * B, hi = std::min(n, lo + B);
            for (int i = 0; i < k; i++) {
                const double *p = v[i]->data(), f = a[i];
                for (long long l = lo; l < hi; l++) q[l] += f * p[l];
            }
            for (long long l = lo; l < hi; l++) s += q[l] * q[l];
        }
        return s;
    }
    // G c = g with G scaled to a unit diagonal; directions that depend on the others get no share
    static Eigen::VectorXd coef(const Eigen::MatrixXd &G, const Eigen::VectorXd &g)
    {
        const Eigen::VectorXd d = G.diagonal().cwiseMax(1e-300).cwiseSqrt().cwiseInverse();
        const Eigen::MatrixXd H = d.asDiagonal() * (0.5 * (G + G.transpose())) * d.asDiagonal();
        Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> qr;
        qr.setThreshold(1e-10);
        qr.compute(H);
        return d.asDiagonal() * qr.solve(d.asDiagonal() * g);
    }
    Start start(const Vec &w, const Model::Lift *lift, Vec &y, double &rel_res) const
    {
        const int k = (int)x.size();
        if (!k) return NONE;
        const double w2 = blas::dot(w, w);
        if (!(w2 > 0)) return NONE;
        Eigen::VectorXd gx(k), gb(k);
        dots(x, w, gx.data());
        dots(b, w, gb.data());
        const Eigen::VectorXd c = coef(bb.topLeftCorner(k, k), gb);
        if (std::fabs(w2 - c.dot(gb)) <= 1e-10 * w2) {
            Vec d = w;
            // The loads themselves, not a residual of the solutions: a small bending load beside a large stiff one moves the
            // part far more than its share of the residual says
            if (add(b, -c, d) <= 1e-14 * w2) {
                y.assign(w.size(), 0.0);
                add(x, c, y);
                double e = 0, r = 0;
                for (int i = 0; i < k; i++) {
                    e += std::fabs(c[i]) * size[i];
                    r += std::fabs(c[i]) * std::sqrt(bb(i, i)) * rel[i];
                }
                rel_res = r / std::sqrt(w2);
                // large terms that cancel would carry their errors into a small sum
                if (e <= 3.0 * std::sqrt(energy(lift, y, c.dot(gx)))) return SUM;
            }
        }
        y.assign(w.size(), 0.0);
        add(x, coef(xb.topLeftCorner(k, k), gx), y);
        return NEAR;
    }
    void put(const Vec &q, const Vec &w, const Model::Lift *lift, double rr)
    {
        const int i = next;
        next = (next + 1) % MAX;
        if (i == (int)x.size()) { x.push_back(&q); b.push_back(&w); rel.push_back(rr); size.push_back(0); }
        else { x[i] = &q; b[i] = &w; rel[i] = rr; }
        const int k = (int)x.size();
        double t[MAX];
        dots(b, q, t);
        for (int j = 0; j < k; j++) xb(i, j) = t[j];
        dots(x, w, t);
        for (int j = 0; j < k; j++) xb(j, i) = t[j];
        dots(b, w, t);
        for (int j = 0; j < k; j++) bb(i, j) = bb(j, i) = t[j];
        size[i] = std::sqrt(energy(lift, q, xb(i, i)));
    }
};

// Takes the rigid part out of the residual of a CG solve: at every fourth step while the residual is far above it (a pass over the
// dofs costs about 4 % of a step on a small part), at every step below 1e-4 of the load.
struct RigidOut {
    const std::function<void(Vec &)> &remove;
    int steps = 0;
    void operator()(Vec &r, double rel_res)
    {
        if (remove && (rel_res < 1e-4 || steps % 4 == 0)) remove(r);
        steps++;
    }
};

// The lowest residual so far, iteration by iteration. If the steps of CG go on shrinking as the residual did over the last d of
// them, by f, their terms g_j shrink by f^2 in the same time: what is still missing is then f^2 / (1 - f^2) of the last d terms.
// The energy stop counts with the larger of the two. Where a residual falls well (f < 0.7) that changes nothing; where it stands
// still, f = 1, the small terms prove nothing: the residual of an averaged support stood at 0.1 for 40 iterations, with an
// estimate of 2e-5, before the part began to bend. How long to look back, from the course of CG itself, is the subject of
//   G. Meurant, J. Papez, P. Tichy, Accurate error estimation in CG, Numer. Algorithms 88 (2021)
struct Fall {
    std::vector<double> low;
    int half_at = 0; // since when the residual has not halved
    double half = 0;
    explicit Fall(double start) : low{start}, half(start) {}
    void add(double res)
    {
        low.push_back(std::min(low.back(), res));
        if (res <= 0.5 * half) { half = res; half_at = (int)low.size() - 1; }
    }
    void again(double res) { std::fill(low.begin(), low.end(), res); } // the residual was replaced
    double over(int d) const { return low.back() / low[low.size() - 1 - (size_t)std::min<size_t>((size_t)d, low.size() - 1)]; }
    double energy(int d) const { const double f = over(d), q = f * f; return q < 1 ? std::max(1.0, q / (1 - q)) : 1e300; }
    double steps(int d) const { const double f = over(d); return f < 1 ? std::max(1.0, f / (1 - f)) : 1e300; } // the same for lengths of steps
    bool stands(int n) const { return (int)low.size() - 1 - half_at >= n; }
};

// CG with an error-based stop, from zero or from the Galerkin start in x (started).
// no_rigid: takes the rigid body motions out of a residual, for a stiffness that leaves them free (parts held by equations only).
// The products leave a rigid part of about 1e-10 of the load in the residual, and it stays while the rest falls. At a residual near
// it the directions became rigid motion alone, with next to no stiffness, and the answer drowned in it: tol 1e-11 ended with a
// small residual and a stress 32 % off. E. F. Kaasschieter, Preconditioned conjugate gradients for solving singular systems,
// J. Comput. Appl. Math. 24 (1988)
// Stop rule (Hestenes-Stiefel / Strakos-Tichy): with g_j = alpha_j r_j'z_j, |x - x_k|_A^2 = sum_{j>=k} g_j, so the sum of the
// last d terms is a lower bound of the energy error d iterations back, and |x|_A^2 = |x0|_A^2 + sum of all g_j when x0 is a
// Galerkin start (or zero). Stop when that bound is <= etol^2 |x|_A^2; the residual tolerance stays as the other way out.
// The bound says nothing about the steps to come, so `Fall` above looks at how the residual came down over those steps.
// still > 0: a solve whose residual has not halved in that many iterations is left (quit), with x as far as it got.
CgResult pcg_err(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter, double etol, int delay, bool started, bool verbose, const Model::Lift *lift = nullptr, const std::function<void(Vec &)> &no_rigid = nullptr, int still = 0)
{
    const size_t n = b.size();
    CgResult res;
    SpinCg spin_cg_;
    if (!started) x.assign(n, 0.0);
    const double bn = blas::norm(b);
    if (bn == 0) { x.assign(n, 0.0); res.converged = true; return res; }
    // Ap shares z's storage: Ap = A p is dead once r is updated (the residual replacement reuses it before z = M r),
    // and z is dead once p = z + beta p is formed, before the next A p
    Vec r = b, z(n), p(n);
    Vec &Ap = z;
    double norm2 = 0; // |x_k|_A^2 so far
    if (lift && lift->jj < 0) lift = nullptr;
    auto energy = [&] { return lift ? std::max(0.0, lift->jj + (lift->f.empty() ? 0.0 : 2.0 * blas::dot(lift->f, x)) - norm2) : norm2; };
    std::vector<double> g;
    double rmin = 1e300; // lowest relative residual of the earlier iterations
    if (started) {
        A.apply(x, Ap);
        blas::axpy(-1.0, Ap, r);
        norm2 = std::max(0.0, blas::dot(x, b));
        res.rel_res = blas::norm(r) / bn;
        if (verbose) std::fprintf(stderr, "  start from the solved steps: relative residual %.3e\n", res.rel_res);
        if (res.rel_res <= tol) { res.converged = res.exact = true; return res; }
    }
    const MfOp *mf_a = dynamic_cast<const MfOp *>(&A);
    const Pmg *pmg_m = dynamic_cast<const Pmg *>(&M);
    Fall fall(started ? res.rel_res : 1.0);
    double rz = 0;
    RigidOut rigid_out{no_rigid};
    rigid_out(r, started ? res.rel_res : 1.0);
    if (pmg_m) rz = pmg_m->apply_dot(r, z);
    else { M.apply(r, z); rz = blas::dot(r, z); }
    p = z;
    // The energy stop counts only at a new lowest residual. The estimate is a lower bound from the last `delay` steps, and
    // those steps are small while a soft mode is still coming in: the residual then stalls or rises (plate-hole/1m: 9.1e-6 at
    // iteration 15, 2.5e-5 at 19, the estimate under 3e-5 at 16 with a displacement error of 2.5e-3). FS_CG_RMIN=0: off.
    const char *rmv = std::getenv("FS_CG_RMIN");
    const bool rmin_rule = !(rmv && std::atoi(rmv) == 0);
    // Single precision operator with reliable updates (Sleijpen and van der Vorst, Computing 56, 1996; Clark et al., Comput. Phys.
    // Commun. 181, 2010): the rounding of a step is a fixed share of that step, so what the large first steps left in the residual is
    // taken out by one double b - A x as soon as the error has come down 20 times, and again after every further 20 times. It is then small
    // against the residual and CG goes on without a restart. Where it is not small (thin parts), CG restarts and goes on in double.
    // FS_CPU_F32_SWITCH=0: double from the start.
    const char *swv = std::getenv("FS_CPU_F32_SWITCH");
    bool in_f32 = n >= 50000 && tol >= 1e-8 && mf_a && etol > 0 && !(swv && std::atof(swv) == 0);
    double err_top = 0;    // the largest error estimate since the residual was last exact
    double rounding = -1;  // what the last exact residual differed by, relative to |b| (< 0: none computed yet)
    double shrink = 1;     // the error estimate then over the one that rounding came from
    struct LowPrecGuard { ~LowPrecGuard() { set_mfop_lowprec(false); } } lpg_;
    bool fresh = !in_f32;
    // The residual replaced after single precision steps differs from the carried one by their rounding (static, 150k dofs: enough
    // that tol 1e-6 with an error stop of 1e-5 took 507 iterations): the old direction is not conjugate to it, so CG starts again there.
    bool restart = false;
    int it_rs = 0; // the iteration of the last restart; the error estimate looks at the steps after it only
    for (int it = 1; it <= maxiter; it++) {
        double pAp = 0;
        if (in_f32) { set_mfop_lowprec(true); pAp = mf_a->apply_dot(p, Ap); set_mfop_lowprec(false); fresh = false; }
        else if (mf_a) pAp = mf_a->apply_dot(p, Ap);
        else { A.apply(p, Ap); pAp = blas::dot(p, Ap); }
        if (!(pAp > 0)) fail("conjugate gradient: the operator or the preconditioner is not positive definite (p'Ap = " + std::to_string(pAp) + ")");
        const double al = rz / pAp;
        // x += al p, r -= al Ap and |r| in one pass
        const double *pp = p.data(), *ap = Ap.data(); double *xx = x.data(), *rp = r.data();
        double rr = 0;
        if (fsspin::threads() > 1 && (std::ptrdiff_t)n >= 8192) {
            rr = fsspin::preduce_sum((long long)n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                double s = 0;
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    xx[i] += al * pp[i];
                    const double v = rp[i] - al * ap[i];
                    rp[i] = v;
                    s += v * v;
                }
                return s;
            });
        } else {
#pragma omp parallel for reduction(+ : rr) schedule(static) if (n > FS_PAR_MIN)
            for (long long i = 0; i < (long long)n; i++) {
                xx[i] += al * pp[i];
                const double v = rp[i] - al * ap[i];
                rp[i] = v;
                rr += v * v;
            }
        }
        res.iters = it;
        res.rel_res = std::sqrt(rr) / bn;
        g.push_back(al * rz);
        norm2 += al * rz;
        double est2 = -1;
        if (etol > 0 && it > delay && (it_rs == 0 || it - it_rs >= delay)) {
            est2 = 0;
            for (int j = it - delay; j < it; j++) est2 += g[j];
        }
        if (verbose) std::fprintf(stderr, "  it %d: rel res %.3e, energy err est (it-%d) %.3e\n", it, res.rel_res, delay, est2 >= 0 ? std::sqrt(est2 / norm2) : -1.0);
        auto replace_resid = [&]() -> double {
            A.apply(x, Ap);
            const double *bp = b.data(), *ap = Ap.data(); double *rp = r.data();
            double rr = 0, dd = 0;
            if (fsspin::threads() > 1 && (std::ptrdiff_t)n >= 8192) {
                double s2[2];
                fsspin::preduce_sum_k<2>((long long)n, s2, [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *s) {
                    double u = 0, w = 0;
                    for (std::ptrdiff_t i = lo; i < hi; i++) { const double v = bp[i] - ap[i], d = v - rp[i]; rp[i] = v; u += v * v; w += d * d; }
                    s[0] = u; s[1] = w;
                });
                rr = s2[0]; dd = s2[1];
            } else {
#pragma omp parallel for reduction(+ : rr, dd) schedule(static) if (n > FS_PAR_MIN)
                for (long long i = 0; i < (long long)n; i++) { const double v = bp[i] - ap[i], d = v - rp[i]; rp[i] = v; rr += v * v; dd += d * d; }
            }
            fresh = true;
            rounding = std::sqrt(dd) / bn;
            return std::sqrt(rr) / bn;
        };
        const double err = est2 >= 0 ? std::sqrt(est2 / norm2) : 0;
        if (in_f32 && est2 >= 0) {
            err_top = std::max(err_top, err);
            if (err <= 0.05 * err_top) {
                res.rel_res = replace_resid();
                shrink = err / err_top;
                err_top = err;
                if (verbose) std::fprintf(stderr, "  it %d: exact residual %.3e, rounding %.1e of it\n", it, res.rel_res, rounding / res.rel_res);
                if (rounding > 0.1 * res.rel_res) {
                    in_f32 = false;
                    rmin = res.rel_res;
                    fall.again(rmin);
                    restart = true;
                }
            }
        }
        fall.add(res.rel_res);
        const double left = est2 >= 0 ? est2 * fall.energy(delay) : 0;
        bool want_stop = (res.rel_res <= tol) || (est2 >= 0 && left <= etol * etol * norm2 && (!rmin_rule || res.rel_res < rmin) && (!lift || left <= etol * etol * energy()));
        if (want_stop && !fresh && in_f32 && rounding >= 0 && rounding * shrink <= 0.1 * res.rel_res) fresh = true; // the steps since then left less
        if (want_stop && !fresh) {
            in_f32 = false;
            const double rt = replace_resid();
            if (rt <= std::max(tol, 2.0 * res.rel_res)) { res.rel_res = rt; res.converged = res.exact = true; break; }
            res.rel_res = rt;
            rmin = rt;
            fall.again(rt);
            want_stop = false;
            restart = true;
        }
        if (want_stop) { res.converged = true; break; }
        if (still > 0 && fall.stands(still)) { res.quit = true; break; }
        rmin = std::min(rmin, res.rel_res);
        double rz2 = 0;
        rigid_out(r, res.rel_res);
        if (pmg_m) rz2 = pmg_m->apply_dot(r, z);
        else { M.apply(r, z); rz2 = blas::dot(r, z); }
        blas::xpay(z, restart ? 0.0 : rz2 / rz, p);
        if (restart) it_rs = it;
        restart = false;
        rz = rz2;
    }
    return res;
}

} // namespace

namespace {

static void rigid_sub_by(const Model &m, const double y[6], double *q)
{
    const int np = m.nq_nodes;
    const double y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3], y4 = y[4], y5 = y[5];
    std::vector<double> held(3 * m.slip.size()); // slip nodes move in their free directions only: q - P (B y), written after the loop
    for (size_t i = 0; i < m.slip.size(); i++) {
        const size_t p = (size_t)m.slip[i].q;
        const double *x = &m.X[3 * (size_t)m.keep[p]];
        double v[3] = {y0 + y4 * x[2] - y5 * x[1], y1 + y5 * x[0] - y3 * x[2], y2 + y3 * x[1] - y4 * x[0]};
        m.slip[i].project(v);
        for (size_t c = 0; c < 3; c++) held[3 * i + c] = q[3 * p + c] - v[c];
    }
#pragma omp parallel for schedule(static) if (np > FS_PAR_MIN / 3)
    for (int p = 0; p < np; p++) {
        const size_t d = 3 * (size_t)p;
        if (m.is_rot[p]) {
            if (!m.fixed[d])     q[d]     -= y3;
            if (!m.fixed[d + 1]) q[d + 1] -= y4;
            if (!m.fixed[d + 2]) q[d + 2] -= y5;
        } else {
            const double *x = &m.X[3 * (size_t)m.keep[p]];
            if (!m.fixed[d])     q[d]     -= y0 + y4 * x[2] - y5 * x[1];
            if (!m.fixed[d + 1]) q[d + 1] -= y1 + y5 * x[0] - y3 * x[2];
            if (!m.fixed[d + 2]) q[d + 2] -= y2 + y3 * x[1] - y4 * x[0];
        }
    }
    for (size_t i = 0; i < m.slip.size(); i++)
        for (size_t c = 0; c < 3; c++) q[3 * (size_t)m.slip[i].q + c] = held[3 * i + c];
}

struct RigidGram {
    const Model *m = nullptr;
    Eigen::Matrix<double, 6, 6> Msi = Eigen::Matrix<double, 6, 6>::Zero();
    double sc[6] = {1, 1, 1, 1, 1, 1};
    bool ok = false;
    void init(const Model &mod) {
        m = &mod;
        const int np = mod.nq_nodes;
        double g[36] = {0};
#pragma omp parallel if (np > FS_PAR_MIN / 3)
        {
            double loc[36] = {0};
#pragma omp for schedule(static) nowait
            for (int p = 0; p < np; p++) {
                const size_t d = 3 * (size_t)p;
                if (mod.is_rot[p]) {
                    if (!mod.fixed[d])     loc[21] += 1.0;
                    if (!mod.fixed[d + 1]) loc[28] += 1.0;
                    if (!mod.fixed[d + 2]) loc[35] += 1.0;
                } else {
                    const double *x = &mod.X[3 * (size_t)mod.keep[p]];
                    const double x0 = x[0], x1 = x[1], x2 = x[2];
                    if (!mod.fixed[d]) {
                        loc[0] += 1.0; loc[4] += x2; loc[5] -= x1;
                        loc[28] += x2 * x2; loc[29] -= x2 * x1; loc[35] += x1 * x1;
                    }
                    if (!mod.fixed[d + 1]) {
                        loc[7] += 1.0; loc[9] -= x2; loc[11] += x0;
                        loc[21] += x2 * x2; loc[23] -= x2 * x0; loc[35] += x0 * x0;
                    }
                    if (!mod.fixed[d + 2]) {
                        loc[14] += 1.0; loc[15] += x1; loc[16] -= x0;
                        loc[21] += x1 * x1; loc[22] -= x1 * x0; loc[28] += x0 * x0;
                    }
                }
            }
#pragma omp critical
            for (int k = 0; k < 36; k++) g[k] += loc[k];
        }
        Eigen::Matrix<double, 6, 6> M;
        for (int r = 0; r < 6; r++)
            for (int c = r; c < 6; c++) { M(r, c) = g[6 * r + c]; M(c, r) = g[6 * r + c]; }
        for (int c = 0; c < 6; c++) sc[c] = M(c, c) > 0 ? 1.0 / std::sqrt(M(c, c)) : 1.0;
        Eigen::Matrix<double, 6, 6> Ms;
        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 6; c++) Ms(r, c) = M(r, c) * sc[r] * sc[c];
        Eigen::FullPivLU<Eigen::Matrix<double, 6, 6>> lu(Ms);
        if (lu.isInvertible()) { Msi = lu.inverse(); ok = true; }
    }
    void remove(Vec &v) const // v - B (B'B)^-1 B'v
    {
        double w[6];
        rigid_bt(*m, v.data(), w);
        Eigen::Matrix<double, 6, 1> c;
        for (int k = 0; k < 6; k++) c[k] = w[k] * sc[k];
        const Eigen::Matrix<double, 6, 1> y = Msi * c;
        for (int k = 0; k < 6; k++) w[k] = y[k] * sc[k];
        rigid_sub_by(*m, w, v.data());
    }
};

} // namespace

std::unique_ptr<LinOp> without_rigid(const LinOp &A, const Model &m, Vec &b)
{
    struct Op : LinOp {
        const LinOp &A;
        RigidGram g;
        explicit Op(const LinOp &A_) : A(A_) {}
        int size() const override { return A.size(); }
        void apply(const Vec &x, Vec &y) const override { A.apply(x, y); g.remove(y); }
    };
    auto op = std::make_unique<Op>(A);
    op->g.init(m);
    if (!op->g.ok) return nullptr;
    op->g.remove(b);
    return op;
}

namespace {

// x -> x - C' (C C')^-1 C x: the part of x that satisfies the equations
struct Proj {
    const Rows &C;
    Eigen::MatrixXd L;
    explicit Proj(const Rows &C_, int n) : C(C_)
    {
        const Eigen::Index m = (Eigen::Index)C.size();
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(m, m);
        Vec row(n, 0.0);
        for (Eigen::Index i = 0; i < m; i++) {
            for (const auto &t : C[i]) row[t.first] = t.second;
            for (Eigen::Index j = 0; j < m; j++) {
                double s = 0;
                for (const auto &t : C[j]) s += t.second * row[t.first];
                G(i, j) = s;
            }
            for (const auto &t : C[i]) row[t.first] = 0;
        }
        Eigen::FullPivLU<Eigen::MatrixXd> lu(G);
        if (!lu.isInvertible()) fail("*EQUATION: the equations are linearly dependent (or act only on fixed dofs)");
        L = lu.inverse();
    }
    void operator()(Vec &x) const
    {
        Eigen::VectorXd y;
        rows_apply(C, x.data(), y);
        y = L * y;
        rows_add_t(C, y, -1.0, x.data());
    }
};

struct ProjOp : LinOp { // P A P
    const LinOp &A;
    const Proj &P;
    mutable Vec t;
    ProjOp(const LinOp &A_, const Proj &P_) : A(A_), P(P_) {}
    int size() const override { return A.size(); }
    void apply(const Vec &x, Vec &y) const override
    {
        t = x;
        P(t);
        A.apply(t, y);
        P(y);
    }
};

// The rigid motions that the held dofs leave to the part, as orthonormal vectors over the free dofs: the equations alone hold them. The
// stiffness is singular on them, and what its preconditioner makes of them is rounding. None if a spring or a second body gets in the way.
static std::vector<Vec> free_motions(const Model &m, const LinOp &A)
{
    std::vector<Vec> Z;
    const int n = A.size();
    if (!m.slip.empty()) return Z;
    typedef Eigen::Matrix<double, 6, 6> M6;
    const auto used = [&](int i) { return m.unused_q.empty() || !m.unused_q[(size_t)(i / 3)]; };
    double mid[3] = {0, 0, 0}; // about the middle of the part, where turns and shifts are far from parallel
    int np = 0;
    for (int p = 0; p < m.nq_nodes; p++)
        if (!m.is_rot[p] && used(3 * p)) { np++; for (int a = 0; a < 3; a++) mid[a] += m.X[3 * (size_t)m.keep[p] + (size_t)a]; }
    for (double &v : mid) v /= std::max(np, 1);
    const auto motion = [&](int i, double *r) { // row i of the six motions, held dofs too
        for (int c = 0; c < 6; c++) r[c] = 0;
        const int p = i / 3, a = i % 3, j = (a + 1) % 3, k = (a + 2) % 3;
        if (m.is_rot[p]) { r[3 + a] = 1; return; }
        const double *x = &m.X[3 * (size_t)m.keep[p]];
        r[a] = 1;
        r[3 + j] = x[k] - mid[k];
        r[3 + k] = mid[j] - x[j];
    };
    M6 F = M6::Zero(), H = M6::Zero();
    for (int i = 0; i < n; i++) {
        if (!used(i)) continue;
        Eigen::Matrix<double, 6, 1> r;
        motion(i, r.data());
        (m.fixed[(size_t)i] ? H : F).noalias() += r * r.transpose();
    }
    Eigen::Matrix<double, 6, 1> sc; // every motion of length 1
    for (int c = 0; c < 6; c++) { const double d = F(c, c) + H(c, c); sc[c] = d > 0 ? 1.0 / std::sqrt(d) : 0.0; }
    F = sc.asDiagonal() * F * sc.asDiagonal();
    H = sc.asDiagonal() * H * sc.asDiagonal();
    Eigen::SelfAdjointEigenSolver<M6> e(H);
    int k = 0;
    while (k < 6 && e.eigenvalues()[k] < 1e-14 * std::max(1.0, e.eigenvalues()[5])) k++;
    if (!k) return Z;
    const Eigen::MatrixXd N = e.eigenvectors().leftCols(k);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> f(N.transpose() * F * N);
    if (!(f.eigenvalues()[0] > 1e-12 * f.eigenvalues()[k - 1])) return Z;
    const Eigen::MatrixXd W = sc.asDiagonal() * N * f.eigenvectors() * f.eigenvalues().cwiseSqrt().cwiseInverse().asDiagonal();
    Z.assign((size_t)k, Vec((size_t)n, 0.0));
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (int i = 0; i < n; i++) {
        if (m.fixed[(size_t)i] || !used(i)) continue;
        double r[6];
        motion(i, r);
        for (int c = 0; c < k; c++)
            for (int j = 0; j < 6; j++) Z[(size_t)c][(size_t)i] += r[j] * W(j, c);
    }
    // One product with an uneven sum of them, against the same product with every second sign turned (which no stiffness lets pass)
    Vec x((size_t)n, 0.0), y((size_t)n), z((size_t)n);
    for (int c = 0; c < k; c++) blas::axpy(1.0 - 0.13 * c, Z[(size_t)c], x);
    A.apply(x, y);
    for (int i = 1; i < n; i += 2) x[(size_t)i] = -x[(size_t)i];
    A.apply(x, z);
    double a = 0, b = 0;
    for (int i = 0; i < n; i++) if (!m.fixed[(size_t)i]) { a = std::max(a, std::fabs(y[(size_t)i])); b = std::max(b, std::fabs(z[(size_t)i])); }
    if (!(a <= 1e-7 * b)) Z.clear();
    return Z;
}

// The preconditioner M with the equations C x = 0 built in: M - M C'(C M C')^-1 C M, the inverse of the stiffness on the space the
// equations leave when M is its inverse. P M P in its place forgets that a face held in its mean must bend to follow a correction: on
// such a support the residual stands still for dozens of iterations. Costs one application of M per equation, and up to `kept`
// equations as many vectors in single precision; above that a second application of M per iteration in their place.
//   C. Keller, N. Gould, A. Wathen, Constraint preconditioning for indefinite linear systems, SIAM J. Matrix Anal. Appl. 21 (2000)
// The free rigid motions Z are taken apart: M works on what is left (Q M Q, Q = I - Z Z') and Z gets a soft spring of its own, which the
// equations take out again.
struct RowPrecond : LinOp {
    const LinOp &M;
    const std::vector<Vec> &Z;
    double soft = 0; // Z Z' times this
    Rows C;
    std::vector<float> MC; // M C' (without the soft part), the equations side by side at every dof; empty above `kept`
    static constexpr Eigen::Index kept = 12;       // 48 bytes per dof, about a tenth of what the solve holds
    Eigen::MatrixXd CZ;
    Eigen::LDLT<Eigen::MatrixXd> S;
    RowPrecond(const LinOp &M_, const Rows &rows, const std::vector<char> &fixed, const std::vector<Vec> &Z_) : M(M_), Z(Z_)
    {
        for (const auto &r : rows) { // of length 1 at the free dofs, or rows in mm and in radians would not compare
            std::vector<std::pair<int, double>> f;
            double c2 = 0;
            for (const auto &t : r)
                if (!fixed[(size_t)t.first]) { f.push_back(t); c2 += t.second * t.second; }
            if (!(c2 > 0)) continue;
            for (auto &t : f) t.second /= std::sqrt(c2);
            C.push_back(std::move(f));
        }
        independent();
        const Eigen::Index k = (Eigen::Index)C.size();
        Eigen::MatrixXd A(k, k);
        const int n = M.size();
        Vec b((size_t)n, 0.0), x((size_t)n);
        if (k <= kept) MC.resize((size_t)k * (size_t)n);
        for (Eigen::Index j = 0; j < k; j++) {
            for (const auto &t : C[(size_t)j]) b[(size_t)t.first] += t.second;
            std::fill(x.begin(), x.end(), 0.0);
            base(b, x);
            for (const auto &t : C[(size_t)j]) b[(size_t)t.first] = 0;
            for (Eigen::Index i = 0; i < k; i++) A(i, j) = row(i, x);
            if (MC.empty()) continue;
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
            for (int i = 0; i < n; i++) MC[(size_t)i * (size_t)k + (size_t)j] = (float)x[(size_t)i];
        }
        if (k && !Z.empty()) { // a hundred times as soft as the part itself at the equations
            CZ.resize(k, (Eigen::Index)Z.size());
            for (Eigen::Index i = 0; i < k; i++)
                for (Eigen::Index c = 0; c < CZ.cols(); c++) CZ(i, c) = row(i, Z[(size_t)c]);
            soft = CZ.squaredNorm() > 0 ? 100 * A.trace() / CZ.squaredNorm() : 0;
            A += soft * CZ * CZ.transpose();
        }
        if (k) S.compute(0.5 * (A + A.transpose()));
        if (k && (S.info() != Eigen::Success || !S.isPositive() || !(S.rcond() > 1e-12))) { C.clear(); MC.clear(); } // P M P stays
    }
    void base(const Vec &r, Vec &z) const // Q M Q + soft Z Z'
    {
        if (Z.empty()) { M.apply(r, z); return; }
        double a[6];
        Vec &q = work;
        q = r;
        for (size_t c = 0; c < Z.size(); c++) { a[c] = blas::dot(Z[c], q); blas::axpy(-a[c], Z[c], q); }
        M.apply(q, z);
        for (size_t c = 0; c < Z.size(); c++) blas::axpy(soft * a[c] - blas::dot(Z[c], z), Z[c], z);
    }
    mutable Vec work, push, back;
    // Leaves out rows that are sums of others (two supports on one face), or C M C' would be singular: Cholesky of C C' with pivots.
    void independent()
    {
        const size_t k = C.size();
        std::vector<double> x((size_t)M.size(), 0.0), L(k * k, 0.0), d(k, 1.0);
        std::vector<size_t> keep;
        std::vector<char> used(k, 0);
        for (size_t s = 0; s < k; s++) {
            size_t p = k;
            for (size_t i = 0; i < k; i++) if (!used[i] && (p == k || d[i] > d[p])) p = i;
            if (!(d[p] > 1e-10)) break;
            used[p] = 1;
            const double lp = std::sqrt(d[p]);
            for (const auto &t : C[p]) x[(size_t)t.first] += t.second;
            for (size_t i = 0; i < k; i++) {
                if (used[i]) continue;
                double v = row((Eigen::Index)i, x);
                for (size_t c = 0; c < s; c++) v -= L[i * k + c] * L[p * k + c];
                L[i * k + s] = v / lp;
                d[i] -= L[i * k + s] * L[i * k + s];
            }
            for (const auto &t : C[p]) x[(size_t)t.first] = 0;
            keep.push_back(p);
        }
        std::sort(keep.begin(), keep.end());
        Rows r;
        for (size_t p : keep) r.push_back(std::move(C[p]));
        C.swap(r);
    }
    double row(Eigen::Index i, const Vec &x) const
    {
        double s = 0;
        for (const auto &t : C[(size_t)i]) s += t.second * x[(size_t)t.first];
        return s;
    }
    int size() const override { return M.size(); }
    void apply(const Vec &r, Vec &z) const override
    {
        if (C.empty()) { M.apply(r, z); return; }
        base(r, z);
        Eigen::VectorXd y((Eigen::Index)C.size());
        for (Eigen::Index i = 0; i < y.size(); i++) y[i] = row(i, z);
        y = S.solve(y).eval();
        const int n = M.size();
        const std::ptrdiff_t k = y.size();
        if (MC.empty()) {
            push.assign((size_t)n, 0.0);
            back.resize((size_t)n);
            for (std::ptrdiff_t i = 0; i < k; i++)
                for (const auto &t : C[(size_t)i]) push[(size_t)t.first] += y[i] * t.second;
            base(push, back);
            blas::axpy(-1.0, back, z);
            return;
        }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
        for (int i = 0; i < n; i++) {
            const float *a = &MC[(size_t)i * (size_t)k];
            double t = 0;
            for (std::ptrdiff_t j = 0; j < k; j++) t += (double)a[j] * y[j];
            z[(size_t)i] -= t;
        }
        if (!Z.empty()) {
            const Eigen::VectorXd g = CZ.transpose() * y;
            for (size_t c = 0; c < Z.size(); c++) blas::axpy(-soft * g[(Eigen::Index)c], Z[c], z);
        }
    }
};

// The preconditioner of a projected solve: P M P, with the equations in M as long as they are few
struct WithRows {
    const Model &m;
    const Proj &P;
    bool few;
    std::vector<Vec> motions;
    std::unique_ptr<RowPrecond> R;
    std::unique_ptr<ProjOp> op;
    WithRows(const Model &m_, const LinOp &A, const Proj &P_) : m(m_), P(P_)
    {
        const char *ev = std::getenv("FS_CG_ROWS"); // up to so many equations: each costs one application of M
        few = m.C.size() <= (size_t)(ev ? std::atoi(ev) : 100);
        if (few) motions = free_motions(m, A);
    }
    const LinOp *of(const LinOp &M)
    {
        R.reset(few ? new RowPrecond(M, m.C, m.fixed, motions) : nullptr);
        op.reset(new ProjOp(R ? (const LinOp &)*R : M, P));
        return op.get();
    }
};

// What the iteration leaves over at the free dofs is missing in the support forces: a residual of 1e-6 at every dof adds up to 0.1 % of
// the load on a fine mesh. One Galerkin step in the space of the six rigid body motions of the free dofs (the coarse space of a deflated CG,
// Nicolaides, SIAM J. Numer. Anal. 24, 1987) takes out its net force and moment and can only lower the energy error. Six operator applies.
static void balance(const Model &m, const LinOp &A, const Proj *P, std::vector<Vec> &q)
{
    const size_t n = m.fixed.size(), ns = q.size();
    Eigen::MatrixXd G(6, 6), R(6, (Eigen::Index)ns);
    Vec b(n), w(n);
    for (int c = 0; c < 6; c++) {
        double e[6] = {0, 0, 0, 0, 0, 0}, g[6];
        e[c] = -1;
        b.assign(n, 0.0);
        rigid_sub_by(m, e, b.data());
        if (P) (*P)(b);
        A.apply(b, w);
        rigid_bt(m, w.data(), g);
        for (int k = 0; k < 6; k++) G(k, c) = g[k];
        for (size_t s = 0; s < ns; s++) R(c, (Eigen::Index)s) = blas::dot(b, m.F[s]) - blas::dot(w, q[s]);
    }
    const double top = G.diagonal().maxCoeff();
    if (!(top > 0)) return;
    Eigen::VectorXd d(6);
    for (int c = 0; c < 6; c++) d[c] = G(c, c) > 1e-14 * top ? 1 / std::sqrt(G(c, c)) : 0.0;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(d.asDiagonal() * (0.5 * (G + G.transpose())) * d.asDiagonal());
    Eigen::VectorXd l = es.eigenvalues();
    for (int c = 0; c < 6; c++) l[c] = l[c] > 1e-10 ? 1 / l[c] : 0.0; // a motion that nothing resists stays as it is
    for (size_t s = 0; s < ns; s++) {
        const Eigen::VectorXd y = -(d.asDiagonal() * (es.eigenvectors() * (l.asDiagonal() * (es.eigenvectors().transpose() * (d.asDiagonal() * R.col((Eigen::Index)s))))));
        rigid_sub_by(m, y.data(), q[s].data());
        if (P) (*P)(q[s]);
        for (size_t i = 0; i < n; i++)
            if (m.fixed[i]) q[s][i] = 0;
    }
}

} // namespace

namespace {

// The last word on a solution: does the q that is handed on keep the balance of forces and its equations? CG stops by the residual it
// carries along, and that one can fall while the answer does not get better. One apply per solve; none where CG has just computed it.
struct EndCheck {
    const Model &m;
    const LinOp &A;
    const Proj *P;            // projected equations
    const Eigen::MatrixXd *G; // equations reached by rigid body motion, else null
    const double tol;
    double res = 0, limit = 0;
    bool rows_ok = true;
    Vec r;
    EndCheck(const Model &m_, const LinOp &A_, const Proj *P_, const Eigen::MatrixXd *G_, double tol_) : m(m_), A(A_), P(P_), G(G_), tol(tol_) {}
    void finish(Vec &q) const // onto the equations and the supports
    {
        if (G) { // q <- q - B G C q
            Eigen::VectorXd y;
            rows_apply(m.C, q.data(), y);
            y = *G * y;
            rigid_sub_by(m, y.data(), q.data());
        } else if (P)
            (*P)(q);
        for (size_t i = 0; i < q.size(); i++)
            if (m.fixed[i]) q[i] = 0;
    }
    bool rows(const Vec &q) const // C q = 0 against the size of the rows and the largest motion
    {
        if (!G && !P) return true;
        double top = 0;
        for (double v : q) top = std::max(top, std::fabs(v));
        for (const auto &row : m.C) {
            double g = 0, c = 0;
            for (const auto &t : row) { g += t.second * q[t.first]; c += t.second * t.second; }
            if (!(std::fabs(g) <= 1e-8 * std::sqrt(c) * top)) return false;
        }
        return true;
    }
    bool holds(const Vec &b, Vec &q, const CgResult &cr, bool measure)
    {
        res = cr.rel_res;
        const double bn = blas::norm(b);
        if (!(bn > 0)) { res = 0; return true; }
        rows_ok = rows(q);
        if (!rows_ok) { finish(q); rows_ok = rows(q); }
        const double most = std::max(2.0 * std::max(cr.rel_res, tol), 1e-8); // see below
        if (!G && !P && cr.seen >= 0 && cr.seen <= most) { res = cr.seen; return true; } // the device has just looked
        if (G || P || !cr.exact) {
            r.resize(q.size());
            A.apply(q, r);
            blas::xpay(b, -1.0, r);
            res = blas::norm(r) / bn;
        }
        // A sound solve at tol 1e-11 leaves up to 3e-10, answers that were off left 4e-8 and more
        limit = most;
        if (!(res <= limit)) { // no better than rounding lets it be (thin parts): how far two products of the same q lie apart
            Vec p = q, d(q.size());
            for (double &v : p) v /= 3.0;
            A.apply(p, d);
            for (size_t i = 0; i < d.size(); i++) d[i] = b[i] - 3.0 * d[i] - r[i];
            const double off = 10.0 * blas::norm(d) / bn;
            if (off > limit) limit = off;
        }
        return rows_ok && res <= limit;
    }
};

// Every way a CG solve can end leads through here: the solution holds, or CG goes on once from it with the residual it really has, or
// the factor of the stiffness takes over, or the run ends with an error.
template <class Again, class Factor>
void settle(EndCheck &end, const Vec &b, Vec &q, CgResult &cr, size_t step, bool measure, bool verbose, Again again, Factor to_factor)
{
    end.finish(q);
    for (int go = 0; !end.holds(b, q, cr, measure); go++) {
        const std::string at = "step " + std::to_string(step + 1) + ": ";
        char what[160];
        std::snprintf(what, sizeof what, "%s (relative residual %.1e, allowed %.1e)", end.rows_ok ? "the balance of forces is off" : "the equations of the supports are not met", end.res, end.limit);
        if (verbose) std::fprintf(stderr, "  %s%s\n", at.c_str(), what);
        if (go == 2 || (go == 1 && !to_factor()))
            fail(at + "no usable solution was found: " + what + ". Check how the part is held, or mesh it again without very thin or flat elements");
        const int before = cr.iters;
        cr = again();
        cr.iters += before;
        if (!cr.converged) cr.rel_res = 0; // the next look decides by the tolerance alone
        end.finish(q);
    }
}

} // namespace

struct SingleUse { // pmg_single_use() for the life of the object, also when the Pmg constructor throws
    explicit SingleUse(bool on) { set_pmg_single_use(on); }
    ~SingleUse() { set_pmg_single_use(false); }
    SingleUse(const SingleUse &) = delete;
    SingleUse &operator=(const SingleUse &) = delete;
};

// A model whose supports leave it a rigid motion is refused before the solve: the solve can end on an answer of no use.
static void refuse_loose(const Model &m, const LinOp &K, bool trace, bool left_free)
{
    if (!left_free) return;
    LooseAsk ask;
    ask.trace = trace;
    std::unique_ptr<Proj> P;
    if (!m.C.empty()) { P.reset(new Proj(m.C, m.nq())); ask.project = [&](Vec &v) { (*P)(v); }; }
    for (const bool any : {false, true}) // first a step whose load pushes it
        for (size_t s = 0; s < m.F.size(); s++) {
            ask.any = any;
            const std::string why = loose_part(m, m.fixed, K, m.F[s], ask);
            if (!why.empty()) fail("step " + std::to_string(s + 1) + ": " + why);
        }
}

SolveOut solve(const Model &m, const SolveOpts &o, WarmKeep *keep)
{
    SolveOut out;
    const int n = m.nq();
    fs::mem::Scope mem_scope("operator"); // big buffers are booked to operator, then precond, then solve (memtrack.hpp)
    double t0 = now();

    // operator and preconditioner
    std::unique_ptr<LinOp> A, M;
    Csr *Kq = nullptr;
    MfOp *Mf = nullptr;
    const std::string method = o.method == "amg" && !m.slip.empty() ? "pmg" : o.method; // the assembled matrix knows no slip nodes
    if (method == "amg") {
        Kq = new Csr(assemble_tet10(m));
        A.reset(Kq);
    } else if (method == "pmg") {
        if (!m.single_material && !mfop_skip_pack()) fail("the matrix-free operator of the CPU knows one material only");
        {
            CompactMfop guard(o.free_geometry);
            Mf = new MfOp(m);
        }
        if (o.free_geometry && mfop_release_geometry(*Mf)) { // the operator and the stress compute it from the coordinates, the Pmg reads none
            Model &mw = const_cast<Model &>(m);
            mw.jinv.release();
            NoInitVec<double>().swap(mw.wdet);
        }
        A.reset(Mf);
    } else
        fail("unknown method '" + o.method + "' (pmg or amg)");
    out.t_operator = now() - t0;
    fs::mem::mark("operator");
    mem_scope.set("precond");
    t0 = now();
    // For a GPU solve the preconditioner is built while the supports are checked: with 10M dofs that takes one thread 110 ms
    const bool ahead = method == "pmg" && mfop_skip_pack();
    std::packaged_task<bool()> free_task([&m] { return supports_leave_free(m); });
    std::future<bool> left_free = free_task.get_future();
    fs::HelperScope free_th; // joins when an exception leaves this function
    if (ahead) free_th.h = fs::Helper([&free_task] { free_task(); });
    else free_task();
    auto check_held = [&] { if (left_free.valid()) refuse_loose(m, *A, o.verbose, left_free.get()); };
    if (!ahead) check_held();
    if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: supports %.2f ms\n", 1e3 * (now() - t0));

    // Do the equations hold exactly the rigid body modes that the stiffness leaves free (a part carried by
    // averaged supports only)? Then K u = Q'f is consistent, plain CG solves it, and the answer reaches the
    // equations by adding rigid body motion, which costs no energy: q = u - B (C B)^-1 C u.
    const int ne = (int)m.C.size();
    bool rigid_mode = false;
    Eigen::MatrixXd G;
    const bool prof = std::getenv("FS_PROF") != nullptr;
    // The check is one apply on a fixed combination of the six modes (K is semi-definite: the combination is a null vector
    // only if every mode is, short of an exact cancellation between K b_c that the uneven weights do not produce).
    if (ne == 6 && m.slip.empty()) { // supports with slip nodes hold every rigid motion
        bool ok_null = false;
        if (no_used_fixed(m)) {
            // No fixed dofs on any used node: rigid-body motions lie identically in ker(T' K T)
            ok_null = true;
        } else if (!(Mf && mfop_skip_pack())) {
            static const double wt[6] = {1.0, -0.83, 0.71, 0.93, -0.77, 0.61};
            double kmax = 0, bmax = 0, rmax = 0;
            Vec b(n), kb;
#pragma omp parallel for reduction(max : bmax) schedule(static) if (n > FS_PAR_MIN)
            for (int i = 0; i < n; i++) {
                double bi[6];
                rigid_row(m, i, bi);
                double sum = 0;
                for (int c = 0; c < 6; c++) { sum += wt[c] * bi[c]; bmax = std::max(bmax, std::fabs(bi[c])); }
                b[i] = sum;
            }
            A->apply(b, kb);
#pragma omp parallel for reduction(max : rmax) schedule(static) if (n > FS_PAR_MIN)
            for (int i = 0; i < n; i++)
                if (!m.fixed[i]) rmax = std::max(rmax, std::fabs(kb[i]));
            if (Kq) for (double v : Kq->val) kmax = std::max(kmax, std::fabs(v));
            else for (double v : Mf->diag) kmax = std::max(kmax, std::fabs(v));
            ok_null = (kmax > 0 && rmax <= 1e-7 * kmax * bmax);
        }
        if (ok_null) {
            Eigen::MatrixXd CB = rigid_cb(m, m.C);
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(CB);
            const auto &sv = svd.singularValues();
            if (sv(5) > 0 && sv(0) / sv(5) < 1e12) {
                G = CB.inverse();
                rigid_mode = true;
            }
        }
    }
    out.equations = rigid_mode ? "rigid-mode equations" : ne ? "projected" : "plain";
    if (prof && ne == 6) std::fprintf(stderr, "prof: rigid modes + null vector check %.1f ms\n", 1e3 * (now() - t0));

    if (method == "amg") {
        OrderedAmg *amg = new OrderedAmg(*Kq, m, rigid_mode);
        M.reset(amg);
        out.precond_info = amg->info();
    } else {
        Pmg *pmg;
        {
            SingleUse su(o.free_geometry);
            try { pmg = new Pmg(*Mf, rigid_mode, nullptr, 0, o.tol); }
            catch (...) { check_held(); throw; } // a part that is not held is the better reason
        }
        M.reset(pmg);
        out.precond_info = pmg->info();
        if (o.free_geometry) {
            if (pmg->amg) pmg->amg->release_build(); // nothing refreshes or exports this hierarchy: drop its build-only arrays
            NoInitVec<int>().swap(pmg->co.mc.tets);  // the tet4 connectivity and deck positions are only read by the assembly
            NoInitVec<int>().swap(pmg->co.mc.deck_pos);
        }
    }
    check_held();
    out.t_precond = now() - t0;
    fs::mem::mark("precond");
    mem_scope.set("solve");

    if (o.bench > 0 && !m.F.empty()) { // seconds per operator apply, per preconditioner apply, per empty parallel region
        Vec x = m.F[0], y(n), z(n);
        A->apply(x, y);
        t0 = now();
        for (int k = 0; k < o.bench; k++) A->apply(x, y);
        out.t_apply = (now() - t0) / o.bench;
        M->apply(x, z);
        t0 = now();
        for (int k = 0; k < o.bench; k++) M->apply(x, z);
        out.t_precond_apply = (now() - t0) / o.bench;
        long long cnt = 0;
        t0 = now();
        for (int k = 0; k < 2000; k++) {
#pragma omp parallel reduction(+ : cnt)
            cnt += omp_get_thread_num();
        }
        out.t_region = (now() - t0) / 2000 + 0.0 * (double)cnt;
    }
    t0 = now();

    std::unique_ptr<Proj> P;
    std::unique_ptr<ProjOp> PA;
    std::unique_ptr<WithRows> PM;
    const LinOp *Aop = A.get(), *Mop = M.get();
    if (ne && !rigid_mode) {
        P.reset(new Proj(m.C, n));
        PA.reset(new ProjOp(*A, *P));
        PM.reset(new WithRows(m, *A, *P));
        Aop = PA.get();
        Mop = PM->of(*M);
    }

    Eigen::VectorXd y;
    // FS_CG_ETOL: relative energy-norm error at which CG stops (default 30 x tol, 3e-5 at tol 1e-6: measured u and vm errors
    // stay under 2e-5 where the residual rule gave 1e-6..1e-8 for 2 to 11 more iterations; 0: residual rule only); FS_CG_DELAY: terms in
    // the estimate (default 2)
    // FS_CG_RECYCLE: later steps start from the solutions of the earlier ones (struct Solved; default 1; 0: off)
    const char *ev = std::getenv("FS_CG_ETOL");
    const double etol = ev ? std::atof(ev) : 30.0 * o.tol;
    ev = std::getenv("FS_CG_DELAY");
    const int delay = ev ? std::max(1, std::atoi(ev)) : 2;
    ev = std::getenv("FS_CG_RECYCLE");
    bool recycle = false; // only when a later step carries load
    if (!(ev && std::atoi(ev) == 0))
        for (size_t s = 1; s < m.F.size() && !recycle; s++)
            for (double v : m.F[s])
                if (v != 0) { recycle = true; break; }
    RigidGram Q_rigid;
    if (rigid_mode && !(std::getenv("FS_CG_RIGID") && std::atoi(std::getenv("FS_CG_RIGID")) == 0)) Q_rigid.init(m); // 0: leave them in
    std::function<void(Vec &)> no_rigid;
    if (Q_rigid.ok) no_rigid = [&](Vec &v) { Q_rigid.remove(v); };
    std::unique_ptr<LinOp> factor; // once an iteration has stood still
    ev = std::getenv("FS_CG_STILL"); // iterations without a halved residual after which the hierarchy is given up
    int still = ev ? std::atoi(ev) : 100;
    Solved solved;
    std::vector<Vec> loads(m.F.size()); // the loads the equations changed
    out.q.reserve(m.F.size());          // solved points into it
    ev = std::getenv("FS_TRUE_RES");
    const bool true_res = o.verbose || (ev && std::atoi(ev) != 0);
    EndCheck end(m, *Aop, P.get(), rigid_mode ? &G : nullptr, o.tol);
    auto to_factor = [&](std::string &note) { // the factor of the stiffness in place of the hierarchy, for this step and the ones after it
        if (factor || rigid_mode || !m.slip.empty() || !(factor = stiffness_factor(m, &note))) return false;
        still = 0;
        out.precond_info += note;
        Mop = P ? PM->of(*factor) : factor.get();
        return true;
    };
    for (size_t s = 0; s < m.F.size(); s++) {
        Vec q;
        Vec &bmod = loads[s]; // the load is copied only when the equations change it
        bool own = rigid_mode || P;
        for (int i = 0; i < n && !own; i++) own = m.fixed[i] && m.F[s][i] != 0;
        if (own) {
            bmod = m.F[s];
            for (int i = 0; i < n; i++)
                if (m.fixed[i]) bmod[i] = 0; // goes straight into the support; in the residual it would stay for ever
        }
        const Vec &b = own ? bmod : m.F[s];
        if (rigid_mode) { // b <- b - C' G' B' b
            double bt6[6];
            rigid_bt(m, b.data(), bt6);
            Eigen::VectorXd bt(6);
            for (int c = 0; c < 6; c++) bt[c] = bt6[c];
            y = G.transpose() * bt;
            rows_add_t(m.C, y, -1.0, bmod.data());
        } else if (P)
            (*P)(bmod);
        const Model::Lift *lift = s < m.lift.size() && m.lift[s].jj >= 0 ? &m.lift[s] : nullptr;
        double sum_res = 0;
        const Solved::Start from = recycle ? solved.start(b, lift, q, sum_res) : Solved::NONE;
        CgResult cr;
        if (from == Solved::SUM) { cr.converged = true; cr.rel_res = sum_res; }
        else {
            auto look_for_loose = [&]() { // a part that nothing holds: that is what the user has to know
                LooseAsk ask;
                ask.trace = o.verbose;
                if (P) ask.project = [&](Vec &v) { (*P)(v); };
                const std::string why = loose_part(m, m.fixed, *Aop, b, ask);
                if (!why.empty()) fail("step " + std::to_string(s + 1) + ": " + why);
            };
            try {
                cr = pcg_err(*Aop, *Mop, b, q, o.tol, o.maxiter, etol, delay, from == Solved::NEAR, o.verbose, lift, no_rigid, still);
                if (cr.quit) { // it stands still: the factor of the stiffness in place of the hierarchy, or without one on to the end
                    std::string note;
                    const bool other = to_factor(note);
                    still = 0;
                    if (o.verbose) std::fprintf(stderr, "  the residual stands still at %.1e: %s", cr.rel_res, other ? note.c_str() : "no factor, on with the hierarchy\n");
                    const int before = cr.iters;
                    cr = pcg_err(*Aop, *Mop, b, q, o.tol, o.maxiter, etol, delay, true, o.verbose, lift, no_rigid);
                    cr.iters += before;
                }
            } catch (const std::runtime_error &) {
                look_for_loose();
                throw;
            }
            if (!cr.converged) look_for_loose();
        }
        if (!cr.converged) fail("conjugate gradient did not converge: step " + std::to_string(s + 1) + ", " + std::to_string(cr.iters) + " iterations, relative residual " + std::to_string(cr.rel_res));
        if (from == Solved::SUM && !true_res) end.finish(q); // a sum of solutions that were looked at, with a bound on its residual
        else
            settle(end, b, q, cr, s, true_res, o.verbose,
                   [&] { return pcg_err(*Aop, *Mop, b, q, o.tol, o.maxiter, etol, delay, true, o.verbose, lift, no_rigid); },
                   [&] { std::string note; return to_factor(note); });
        // Reported residual: the one CG carried (round 18); FS_TRUE_RES=1 or --verbose: that of q
        const double rr = true_res ? end.res : cr.rel_res;
        if (o.verbose) std::fprintf(stderr, "step %d: %d iterations, relative residual %.3e\n", (int)s + 1, cr.iters, rr);
        out.q.push_back(std::move(q));
        out.iters.push_back(cr.iters);
        out.rel_res.push_back(rr);
        if (recycle && from != Solved::SUM && s + 1 < m.F.size() && cr.iters > 0) solved.put(out.q.back(), b, lift, cr.rel_res);
        else Vec().swap(bmod);
    }
    if (o.balance && !rigid_mode) balance(m, *Aop, P.get(), out.q);
    for (size_t s = 0; s < m.base.size(); s++) // what the supports impose
        if (!m.base[s].empty()) blas::axpy(1.0, m.base[s], out.q[s]);
    out.t_cg = now() - t0;
    if (keep) { // after the clock: Proj and ProjOp above hold references only and are done
        PA.reset(); PM.reset();
        keep->A = std::move(A); keep->M = std::move(M); keep->rigid_mode = rigid_mode; keep->filled = true;
        const char *wm = std::getenv("FS_WARM_MODE");
        Pmg *pk = dynamic_cast<Pmg *>(keep->M.get());
        if (Mf && pk && !keep->repeat && !mfop_skip_pack() && !(wm && std::atoi(wm) == 1)) { // B gets its own fine smoother: only A's
            mfop_release_apply(*Mf);                                        // diagonal, ranges, tet4 map and hierarchy are read again
            pmg_release_fine(*pk);
            Model &mw = const_cast<Model &>(m); // B's operator and stress read B's geometry, not A's
            mw.jinv.release();
            NoInitVec<double>().swap(mw.wdet);
        }
    }
    return out;
}

namespace {

// CG from a given start x (design A's solution). The stop test is the cold one, measured against the size of the solution
// and not against the small first residual: it stops when the last `delay` steps moved x by at most utol |x| (etol > 0: and
// changed the energy by little). The error of a warm start sits in the soft modes (a changed thickness: bending), where a small
// energy error is a large displacement error, so an energy estimate alone stops too early (plate-hole r0p5: u error 1e-3 at
// 13 iterations). The residual rule |r| <= tol |b| stays as the other way out; a start that already meets it costs no iteration.
// rtol_e: the displacement stop also needs |r| <= rtol_e |b|.
CgResult pcg_warm(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter, double etol, int delay, bool verbose,
                  double rtol_e, double utol, const RigidGram *Q_rigid)
{
    const size_t n = b.size();
    CgResult res;
    SpinCg spin_cg_;
    const double bn = blas::norm(b);
    if (bn == 0) { x.assign(n, 0.0); res.converged = true; return res; }
    Vec r = b, z(n), p(n), Ap(n);
    A.apply(x, Ap);
    { // the start is scaled to the Galerkin solution in span{x}: c = x'b / x'Ax (FS_WARM_SCALE=0: off)
        const char *sc = std::getenv("FS_WARM_SCALE");
        const double xb = blas::dot(x, b), xAx = blas::dot(x, Ap);
        const double c = (sc && std::atoi(sc) == 0) || !(xAx > 0) || !(xb > 0) ? 1.0 : xb / xAx;
        if (c != 1.0)
            for (size_t i = 0; i < n; i++) x[i] *= c;
        blas::axpy(-c, Ap, r);
        if (verbose) std::fprintf(stderr, "  warm start: scale %.6f\n", c);
    }
    res.rel_res = blas::norm(r) / bn;
    if (verbose) std::fprintf(stderr, "  warm start: relative residual %.3e\n", res.rel_res);
    if (res.rel_res <= tol) { res.converged = res.exact = true; return res; }
    const MfOp *mf_a = dynamic_cast<const MfOp *>(&A);
    const Pmg *pmg_m = dynamic_cast<const Pmg *>(&M);
    double rz = 0;
    std::function<void(Vec &)> no_rigid;
    if (Q_rigid && Q_rigid->ok) no_rigid = [&](Vec &v) { Q_rigid->remove(v); };
    RigidOut rigid_out{no_rigid}; // as in pcg_err
    rigid_out(r, res.rel_res);
    if (pmg_m) rz = pmg_m->apply_dot(r, z);
    else { M.apply(r, z); rz = blas::dot(r, z); }
    p = z;
    Fall fall(res.rel_res); // as in pcg_err, for the energy and for the steps of the displacement
    std::vector<double> g, dstep; // dstep: |x_k - x_k-1| = alpha_k |p_k| (projected orthogonal to rigid modes on free parts)
    const char *swv = std::getenv("FS_CPU_WARM_F32_SWITCH");
    const double sw_tol = (n >= 50000 && tol >= 1e-8 && mf_a) ? (swv ? std::atof(swv) : 1e-4) : 0.0;
    bool in_f32 = (sw_tol > 0.0) && (res.rel_res > sw_tol);
    bool fresh = !in_f32;
    struct LowPrecGuard { ~LowPrecGuard() { set_mfop_lowprec(false); } } lpg_;
    bool restart = false; // after a residual replacement, as in pcg_err
    int it_rs = 0;
    auto replace_resid_w = [&]() -> double {
        A.apply(x, Ap);
        const double *bp = b.data(), *ap = Ap.data(); double *rp = r.data();
        double rr = 0;
        if (fsspin::threads() > 1 && (std::ptrdiff_t)n >= 8192) {
            rr = fsspin::preduce_sum((long long)n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                double s = 0;
                for (std::ptrdiff_t i = lo; i < hi; i++) { const double v = bp[i] - ap[i]; rp[i] = v; s += v * v; }
                return s;
            });
        } else {
#pragma omp parallel for reduction(+ : rr) schedule(static) if (n > FS_PAR_MIN)
            for (long long i = 0; i < (long long)n; i++) { const double v = bp[i] - ap[i]; rp[i] = v; rr += v * v; }
        }
        fresh = true;
        return std::sqrt(rr) / bn;
    };
    for (int it = 1; it <= maxiter; it++) {
        double pAp = 0;
        if (in_f32) { set_mfop_lowprec(true); pAp = mf_a->apply_dot(p, Ap); set_mfop_lowprec(false); fresh = false; }
        else if (mf_a) pAp = mf_a->apply_dot(p, Ap);
        else { A.apply(p, Ap); pAp = blas::dot(p, Ap); }
        if (!(pAp > 0)) fail("conjugate gradient (warm): the operator or the preconditioner is not positive definite (p'Ap = " + std::to_string(pAp) + ")");
        const double al = rz / pAp;
        const double *pp = p.data(), *ap = Ap.data(), *bp = b.data();
        double *xx = x.data(), *rp = r.data();
        double rr = 0, xn = 0, en2 = 0;
        double sums[4] = {0, 0, 0, 0}; // pp, rr, xx, xb
        if (fsspin::threads() > 1 && (std::ptrdiff_t)n >= 8192) {
            fsspin::preduce_sum_k<4>((long long)n, sums, [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *s) {
                double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    const double pi = pp[i], xi = xx[i] + al * pi, ri = rp[i] - al * ap[i];
                    xx[i] = xi; rp[i] = ri;
                    s0 += pi * pi; s1 += ri * ri; s2 += xi * xi; s3 += xi * bp[i];
                }
                s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
            });
        } else {
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma omp parallel for reduction(+ : s0, s1, s2, s3) schedule(static) if (n > FS_PAR_MIN)
            for (long long i = 0; i < (long long)n; i++) {
                const double pi = pp[i], xi = xx[i] + al * pi, ri = rp[i] - al * ap[i];
                xx[i] = xi; rp[i] = ri;
                s0 += pi * pi; s1 += ri * ri; s2 += xi * xi; s3 += xi * bp[i];
            }
            sums[0] = s0; sums[1] = s1; sums[2] = s2; sums[3] = s3;
        }
        double pp_el = sums[0], xx_el = sums[2];
        if (Q_rigid && Q_rigid->ok) {
            double bp[6], bx[6];
            rigid_bt(*Q_rigid->m, pp, bp);
            rigid_bt(*Q_rigid->m, xx, bx);
            Eigen::Matrix<double, 6, 1> vp, vx;
            for (int c = 0; c < 6; c++) { vp[c] = bp[c] * Q_rigid->sc[c]; vx[c] = bx[c] * Q_rigid->sc[c]; }
            pp_el -= vp.dot(Q_rigid->Msi * vp);
            xx_el -= vx.dot(Q_rigid->Msi * vx);
            pp_el = std::max(0.0, pp_el);
            xx_el = std::max(0.0, xx_el);
        }
        dstep.push_back(al * std::sqrt(pp_el));
        rr = sums[1]; xn = std::sqrt(xx_el); en2 = std::max(0.0, sums[3]);
        res.iters = it;
        res.rel_res = std::sqrt(rr) / bn;
        g.push_back(al * rz);
        double ds = 0, es = 0;
        for (int j = std::max(0, it - delay); j < it; j++) { ds += dstep[j]; es += g[j]; }
        if (verbose) std::fprintf(stderr, "  it %d: rel res %.3e, step/|x| %.3e, energy change %.3e\n", it, res.rel_res, xn > 0 ? ds / xn : -1.0, en2 > 0 ? std::sqrt(es / en2) : -1.0);
        if (in_f32 && res.rel_res <= sw_tol) { in_f32 = false; res.rel_res = replace_resid_w(); fall.again(res.rel_res); restart = true; }
        fall.add(res.rel_res);
        bool ws = (res.rel_res <= tol || (it - it_rs >= std::min(delay, it) && ds * fall.steps(delay) <= utol * xn && (etol <= 0 || es * fall.energy(delay) <= etol * etol * en2) && res.rel_res <= rtol_e));
        if (ws && !fresh) {
            in_f32 = false;
            const double rt = replace_resid_w();
            if (rt <= std::max(tol, 2.5 * res.rel_res)) { res.rel_res = rt; res.converged = res.exact = true; break; }
            res.rel_res = rt; fall.again(rt); ws = false; restart = true;
        }
        if (ws) { res.converged = true; break; }
        if (it == maxiter) break; // no preconditioner apply for a direction that is never taken: k iterations are k V cycles
        double rz2 = 0;
        rigid_out(r, res.rel_res);
        if (pmg_m) rz2 = pmg_m->apply_dot(r, z);
        else { M.apply(r, z); rz2 = blas::dot(r, z); }
        blas::xpay(z, restart ? 0.0 : rz2 / rz, p);
        if (restart) it_rs = it;
        restart = false;
        rz = rz2;
    }
    return res;
}

} // namespace

// The mean relative change of the operator's diagonal from a to b. A dof with no stiffness in a (fixed, or of an unused node) counts as
// unchanged: 0/0 or x/0 would make the mean nan or inf, and that would always pick a refresh.
template <class V> static double diag_change(const V &a, const V &b, int n)
{
    const double *da = a.data(), *db = b.data();
    double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n > FS_PAR_MIN)
    for (int i = 0; i < n; i++)
        if (std::fabs(da[i]) > 0.0) s += std::fabs(db[i] / da[i] - 1.0);
    return s / std::max(1, n);
}

SolveOut solve_warm(const Model &m, const SolveOpts &o, const WarmKeep &keep, const std::vector<Vec> &qa, std::string &note)
{
    SolveOut out;
    const int n = m.nq();
    if (!keep.filled || keep.A->size() != n) fail("--warm-deck: design B has " + std::to_string(n) + " unknowns, design A's kept operator has another count");
    const char *ev = std::getenv("FS_WARM_MODE");
    int mode = ev ? std::atoi(ev) : 0; // 0 = auto (below); round 20: 4 costs nothing over 1 and gives the smoother B's operator and diagonal (real pairs: 20-23 -> 13-15 it)
    if (mode < 0 || mode > 4) fail("FS_WARM_MODE must be 0, 1, 2, 3 or 4");
    if (mode == 4 && !(o.method != "amg" && dynamic_cast<Pmg *>(keep.M.get()))) mode = 1;
    if (mode == 1 && mfop_skip_pack() && o.method != "amg" && dynamic_cast<Pmg *>(keep.M.get())) mode = 4; // on the GPU B takes over A's buffers
    const std::string method = o.method == "amg" && !m.slip.empty() ? "pmg" : o.method;
    if (!m.slip.empty()) mode = 3; // the axes turn with the surface: B's own preconditioner, A's solution as the start
    fs::mem::Scope mem_scope("operator");
    double t0 = now();
    std::unique_ptr<LinOp> A, Mown;
    Csr *Kq = nullptr;
    MfOp *Mf = nullptr;
    // How far B is from A, known before any operator exists: the mean relative change of the elements' weighted
    // Jacobian determinants (4 per element); printed with --verbose only (no threshold measured for it yet).
    Pmg *pa0 = o.method != "amg" ? dynamic_cast<Pmg *>(keep.M.get()) : nullptr;
    if (pa0 && o.verbose) {
        const auto &wa = pa0->A.m.wdet, &wb = m.wdet;
        double dv = 0;
        const std::ptrdiff_t nw = (std::ptrdiff_t)std::min(wa.size(), wb.size());
#pragma omp parallel for reduction(+ : dv) schedule(static) if (nw > FS_PAR_MIN)
        for (std::ptrdiff_t i = 0; i < nw; i++) dv += std::fabs(wb[i] / wa[i] - 1.0);
        if (nw > 0) std::fprintf(stderr, "  warm: mean element volume change %.5f, mode %d\n", dv / (double)nw, mode); // A's wdet is freed unless FS_WARM_MODE=1
    }
    if (method == "amg") { Kq = new Csr(assemble_tet10(m)); A.reset(Kq); }
    else {
        const bool compact = pa0 && !mfop_skip_pack(); // B's direct float64 apply computes its geometry: B's Model frees it
        {
            CompactMfop guard(compact);
            Mf = new MfOp(m, pa0 ? &pa0->A : nullptr);
        }
        A.reset(Mf);
        if (compact && mfop_release_geometry(*Mf)) {
            Model &mw = const_cast<Model &>(m);
            mw.jinv.release();
            NoInitVec<double>().swap(mw.wdet);
        }
    }
    refuse_loose(m, *A, o.verbose, supports_leave_free(m));
    if (mode == 0) { // auto: the mean relative change of the fine diagonal from A to B picks refresh (2) or keep (4).
        // Measured: at 0.058 (plate-hole r0p5, real) mode 4 leaves a soft-mode error (u 1.6e-4 on the fine deck), mode 2
        // does not (2.8e-5) and needs fewer iterations; up to 0.023 mode 4 costs nothing and passes with margin.
        mode = pa0 && Mf ? 4 : 1;
        if (mode == 4) {
            double dchange = 0;
            if (!pa0->A.diag.empty() && !Mf->diag.empty()) {
                dchange = diag_change(pa0->A.diag, Mf->diag, n);
            } else {
                // OCL backend skips CPU diag: compute mean relative change of linear-tet4 stiffness diagonal on sampled elements
                const Model &ma = pa0->A.m;
                const int E = m.n_elems, step = std::max(1, E / 4096);
                double dsum = 0; int cnt = 0;
                auto tet_diag = [](const Model &mo, const int *t, double *d3) {
                    const Vec &X = mo.X;
                    const double lam = mo.lam, mu = mo.mu;
                    const double *x0 = &X[3 * (size_t)t[0]], *x1 = &X[3 * (size_t)t[1]], *x2 = &X[3 * (size_t)t[2]], *x3 = &X[3 * (size_t)t[3]];
                    const double a00 = x1[0] - x0[0], a10 = x1[1] - x0[1], a20 = x1[2] - x0[2];
                    const double a01 = x2[0] - x0[0], a11 = x2[1] - x0[1], a21 = x2[2] - x0[2];
                    const double a02 = x3[0] - x0[0], a12 = x3[1] - x0[1], a22 = x3[2] - x0[2];
                    const double c00 = a11 * a22 - a21 * a12, c01 = a21 * a02 - a01 * a22, c02 = a01 * a12 - a11 * a02;
                    const double c10 = a12 * a20 - a22 * a10, c11 = a22 * a00 - a02 * a20, c12 = a02 * a10 - a12 * a00;
                    const double c20 = a10 * a21 - a20 * a11, c21 = a20 * a01 - a00 * a21, c22 = a00 * a11 - a10 * a01;
                    const double det = a00 * c00 + a10 * c01 + a20 * c02;
                    if (!(std::fabs(det) > 0.0)) return false;
                    const double inv = 1.0 / det, vol = std::fabs(det) / 6.0;
                    const double g[12] = {
                        -(c00 + c10 + c20) * inv, -(c01 + c11 + c21) * inv, -(c02 + c12 + c22) * inv,
                        c00 * inv, c01 * inv, c02 * inv, c10 * inv, c11 * inv, c12 * inv, c20 * inv, c21 * inv, c22 * inv
                    };
                    d3[0] = d3[1] = d3[2] = 0.0;
                    for (int a = 0; a < 4; a++) {
                        const double gx = g[3 * a], gy = g[3 * a + 1], gz = g[3 * a + 2];
                        const double gg = mu * (gx * gx + gy * gy + gz * gz);
                        d3[0] += vol * ((lam + mu) * gx * gx + gg);
                        d3[1] += vol * ((lam + mu) * gy * gy + gg);
                        d3[2] += vol * ((lam + mu) * gz * gz + gg);
                    }
                    return true;
                };
                for (int e = 0; e < E; e += step) {
                    double da[3], db[3];
                    const int *t = &m.tets[10 * (size_t)e];
                    if (tet_diag(ma, t, da) && tet_diag(m, t, db)) {
                        for (int i = 0; i < 3; i++)
                            if (da[i] > 0) { dsum += std::fabs(db[i] / da[i] - 1.0); cnt++; }
                    }
                }
                dchange = cnt ? (dsum / cnt) : 0.0;
            }
            const char *et = std::getenv("FS_WARM_DTHR");
            if (dchange >= (et ? std::atof(et) : 0.04)) mode = 2;
            if (o.verbose) std::fprintf(stderr, "  warm auto: mean fine change %.5f -> mode %d\n", dchange, mode);
        }
    }
    out.t_operator = now() - t0;
    fs::mem::mark("operator");
    mem_scope.set("precond");
    t0 = now();
    const int ne = (int)m.C.size();
    const bool rigid_mode = keep.rigid_mode; // A's finding: same mesh, same kind of support
    Eigen::MatrixXd G;
    RigidGram Q_rigid;
    if (rigid_mode) {
        if (ne != 6) fail("--warm-deck: design A was solved with rigid-mode equations, design B has " + std::to_string(ne) + " equations, not 6");
        // 6x6 Gram matrix (B'B)^-1 for pure-elastic step norm in CPU pcg_warm (no 6*n allocation)
        if (!mfop_skip_pack()) Q_rigid.init(m);
        Eigen::MatrixXd CB = rigid_cb(m, m.C);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(CB);
        const auto &sv = svd.singularValues();
        if (!(sv(5) > 0 && sv(0) / sv(5) < 1e12)) fail("--warm-deck: design B's equations do not hold the six rigid body modes");
        G = CB.inverse();
    }
    out.equations = rigid_mode ? "rigid-mode equations" : ne ? "projected" : "plain";
    const LinOp *Mop = keep.M.get();
    bool refreshed = false;
    if (mode >= 2) {
        Pmg *pa = mode != 3 && Mf ? dynamic_cast<Pmg *>(keep.M.get()) : nullptr;
        if (pa && o.verbose && !Mf->diag.empty() && !pa->A.diag.empty()) { // how far B's operator is from A's: the relative change of the fine diagonal
            double dmax = 0, dsum = 0;
            for (int i = 0; i < n; i++) {
                const double d = std::fabs(Mf->diag[i] / pa->A.diag[i] - 1.0);
                dmax = std::max(dmax, d);
                dsum += d;
            }
            std::fprintf(stderr, "  warm: fine diagonal change, max %.4f, mean %.5f\n", dmax, dsum / std::max(1, n));
        }
        if (Kq) Mown.reset(new OrderedAmg(*Kq, m, rigid_mode));
        else {
            const char *el = std::getenv("FS_WARM_LMAX");
            SingleUse su(true); // B is the last design of the run
            Pmg *pb = new Pmg(*Mf, rigid_mode, pa, (mode == 4 ? 1 : 0) | (el && std::atoi(el) == 1 ? 0 : 2), o.tol); // pa: A's Pmg gives up its hierarchy (it is not applied again)
            Mown.reset(pb);
            refreshed = pb->refreshed;
        }
        Mop = Mown.get();
    }
    out.t_precond = now() - t0;
    fs::mem::mark("precond");
    mem_scope.set("solve");
    t0 = now();
    std::unique_ptr<Proj> P;
    std::unique_ptr<ProjOp> PA;
    std::unique_ptr<WithRows> PM;
    const LinOp *Aop = A.get();
    if (ne && !rigid_mode) {
        P.reset(new Proj(m.C, n));
        PA.reset(new ProjOp(*A, *P));
        PM.reset(new WithRows(m, *A, *P));
        Aop = PA.get();
        Mop = PM->of(*Mop);
    }
    ev = std::getenv("FS_CG_DELAY");
    const int delay = ev ? std::max(1, std::atoi(ev)) : 2;
    ev = std::getenv("FS_WARM_RTOL"); // the warm stop also needs this relative residual (default: not asked)
    const double rtol_e = ev ? std::atof(ev) : 1e300;
    const char *eu = std::getenv("FS_WARM_UTOL"); // round 22: displacement change of last iterations vs |u_B| (tighter on mode 2 large geometry changes where soft-mode tail ratio is larger)
    const double utol = eu ? std::atof(eu) : (mode == 2 ? 25.0 : 48.0) * o.tol;
    const char *ee = std::getenv("FS_WARM_ETOL"); // the energy change is not asked (it is far too strict for stiff errors: brake-pedal u 1e-7); a value here asks it too
    const double etol_w = ee ? std::atof(ee) : 0.0;
    Vec xs0, b0;
    double res0 = 0;
    Eigen::VectorXd y;
    EndCheck end(m, *Aop, P.get(), rigid_mode ? &G : nullptr, o.tol);
    std::unique_ptr<LinOp> factor;
    for (size_t s = 0; s < m.F.size(); s++) {
        Vec b = m.F[s], q;
        for (int i = 0; i < n; i++)
            if (m.fixed[i]) b[i] = 0; // as in solve()
        if (rigid_mode) { // b <- b - C' G' B' b
            double bt6[6];
            rigid_bt(m, b.data(), bt6);
            Eigen::VectorXd bt(6);
            for (int c = 0; c < 6; c++) bt[c] = bt6[c];
            y = G.transpose() * bt;
            rows_add_t(m.C, y, -1.0, b.data());
        } else if (P)
            (*P)(b);
        CgResult cr;
        if (s > 0 && !xs0.empty()) { // a load proportional to step 1's: B's step 1 solution, scaled, is accepted as the cold path does
            const double den = blas::dot(b0, b0), b2 = blas::dot(b, b);
            if (den > 0 && b2 > 0) {
                const double c = blas::dot(b0, b) / den;
                double d2 = 0;
                for (int i = 0; i < n; i++) { const double v = b[i] - c * b0[i]; d2 += v * v; }
                // The loads themselves, not a residual of the solution, as in Solved::start: a small bending load beside a
                // large stiff one moves the part far more than its share of the residual says
                if (o.verbose) std::fprintf(stderr, "  against B's step 1: the loads differ by %.3e\n", std::sqrt(d2 / b2));
                if (d2 <= 1e-14 * b2) {
                    cr.rel_res = res0;
                    q = xs0;
                    for (int i = 0; i < n; i++) q[i] *= c;
                    cr.converged = cr.exact = true;
                }
            }
        }
        if (!cr.converged) {
            if (s < qa.size() && (int)qa[s].size() == n) q = qa[s]; else q.assign(n, 0.0);
            if (s < m.base.size() && !m.base[s].empty()) blas::axpy(-1.0, m.base[s], q);
            for (int i = 0; i < n; i++)
                if (m.fixed[i]) q[i] = 0;
            m.slip_project(q.data());
            if (P) (*P)(q);
            cr = pcg_warm(*Aop, *Mop, b, q, o.tol, o.maxiter, etol_w, delay, o.verbose, rtol_e, utol, rigid_mode ? &Q_rigid : nullptr);
        }
        if (s == 0 && m.F.size() > 1) { xs0 = q; b0 = b; res0 = cr.rel_res; }
        if (!cr.converged) fail("conjugate gradient (warm) did not converge: step " + std::to_string(s + 1) + ", " + std::to_string(cr.iters) + " iterations, relative residual " + std::to_string(cr.rel_res));
        settle(end, b, q, cr, s, o.verbose, o.verbose,
               [&] { return pcg_warm(*Aop, *Mop, b, q, o.tol, o.maxiter, etol_w, delay, o.verbose, rtol_e, utol, rigid_mode ? &Q_rigid : nullptr); },
               [&] {
                   if (factor || rigid_mode || !m.slip.empty() || !(factor = stiffness_factor(m, nullptr))) return false;
                   Mop = P ? PM->of(*factor) : factor.get();
                   return true;
               });
        const double rr = o.verbose ? end.res : cr.rel_res;
        if (o.verbose) std::fprintf(stderr, "warm step %d: %d iterations, relative residual %.3e\n", (int)s + 1, cr.iters, rr);
        out.q.push_back(std::move(q));
        out.iters.push_back(cr.iters);
        out.rel_res.push_back(rr);
    }
    for (size_t s = 0; s < m.base.size(); s++)
        if (!m.base[s].empty()) blas::axpy(1.0, m.base[s], out.q[s]);
    out.t_cg = now() - t0;
    note = mode == 4 ? "mode 4: kept A's tet4 matrix, hierarchy, coarse factor, lmax and A's solution (scaled) as the CG start; rebuilt for B: fine operator, fine smoother diagonal, rhs, constraint data" :
           refreshed ? "mode 2: kept A's tet4 map, aggregates, prolongators, symbolic coarse factor and A's solution (scaled) as the CG start; rebuilt for B: fine operator, fine diagonal and lmax, tet4 matrix values, coarse matrix values on A's aggregates, numeric factor, rhs, constraint data" :
           mode != 1 ? "mode 3: kept A's solution as the CG start; rebuilt for B: fine operator, whole preconditioner, rhs, constraint data"
                     : "mode 1: kept A's whole preconditioner (fine smoother with A's operator and diagonal, lmax, hierarchy, coarse factor) and A's solution (scaled) as the CG start, B's step 1 for proportional later steps; rebuilt for B: fine operator (geometry factors, diagonal), rhs, constraint data";
    return out;
}

SolveOut solve_warm_step(const Model &m, const SolveOpts &o, WarmKeep &keep, std::vector<Vec> &q_prev, int warm_mode, int fixed_cycles, bool keep_lmax, std::string *note)
{
    SolveOut out;
    const int n = m.nq();
    if (!keep.filled || !keep.A || !keep.M || keep.A->size() != n) fail("series: the kept operator does not belong to this model");
    if (warm_mode != 0 && (warm_mode < 2 || warm_mode > 4)) fail("series: the refresh mode must be 0, 2, 3 or 4");
    const std::string method = o.method == "amg" && !m.slip.empty() ? "pmg" : o.method;
    Pmg *pa = method != "amg" ? dynamic_cast<Pmg *>(keep.M.get()) : nullptr;
    int mode = warm_mode;
    if (!pa || !m.slip.empty()) mode = 3; // no kept hierarchy to refresh, or axes that turn with the surface: a new preconditioner
    fs::mem::Scope mem_scope("operator");
    double t0 = now();
    std::unique_ptr<LinOp> A, Mown;
    Csr *Kq = nullptr;
    MfOp *Mf = nullptr;
    if (method == "amg") { Kq = new Csr(assemble_tet10(m)); A.reset(Kq); }
    else { Mf = new MfOp(m, pa ? &pa->A : nullptr); A.reset(Mf); } // the kept operator lends its element ranges
    const bool moved = pa && &pa->A.m != &m; // other coordinates (--serve), not the kept Model with other stiffness factors
    if (moved) refuse_loose(m, *A, o.verbose, supports_leave_free(m));
    if (mode == 0) { // as solve_warm's auto. Without both diagonals (the OpenCL operator keeps none) a refresh: solve_warm's fallback compares
        mode = 2;     // the geometry, which never changes in a series, and would keep a preconditioner whose factors have moved
        if (Mf && !pa->A.diag.empty() && !Mf->diag.empty()) {
            const char *et = std::getenv("FS_WARM_DTHR");
            const double change = diag_change(pa->A.diag, Mf->diag, n) + (moved ? keep.drift : 0.0); // many small moves: from the design whose values are kept
            if (change < (et ? std::atof(et) : 0.04)) mode = 4;
            keep.drift = moved && mode == 4 ? change : 0.0;
        }
    }
    out.t_operator = now() - t0;
    fs::mem::mark("operator");
    mem_scope.set("precond");
    t0 = now();
    const int ne = (int)m.C.size();
    const bool rigid_mode = keep.rigid_mode; // the first solve's finding: same mesh, same supports
    Eigen::MatrixXd G;
    RigidGram Q_rigid;
    if (rigid_mode) {
        if (ne != 6) fail("series: the first solve used rigid-mode equations, this one has " + std::to_string(ne) + " equations, not 6");
        if (!mfop_skip_pack()) Q_rigid.init(m);
        const Eigen::MatrixXd CB = rigid_cb(m, m.C);
        if (moved) {
            const Eigen::VectorXd sv = Eigen::JacobiSVD<Eigen::MatrixXd>(CB).singularValues();
            if (!(sv(5) > 0 && sv(0) / sv(5) < 1e12)) fail("the equations do not hold the six rigid body modes of the moved mesh");
        }
        G = CB.inverse();
    }
    out.equations = rigid_mode ? "rigid-mode equations" : ne ? "projected" : "plain";
    bool refreshed = false;
    if (Kq) Mown.reset(new OrderedAmg(*Kq, m, rigid_mode));
    else {
        SingleUse su(false); // the hierarchy is refreshed again by the next step: nothing of it is freed
        const int kb = (mode == 4 ? 1 : 0) | (keep_lmax && mode != 3 && !(moved && mode == 2) ? 2 : 0);
        Pmg *pb = new Pmg(*Mf, rigid_mode, mode == 3 ? nullptr : pa, kb, o.tol); // pa gives up its tet4 map and hierarchy
        Mown.reset(pb);
        refreshed = pb->refreshed;
        if (mode == 2 && !refreshed) mode = 3; // the kept hierarchy did not take the new values: Pmg built a new one itself
    }
    const LinOp *Mop = Mown.get();
    out.t_precond = now() - t0;
    fs::mem::mark("precond");
    mem_scope.set("solve");
    t0 = now();
    std::unique_ptr<Proj> P;
    std::unique_ptr<ProjOp> PA;
    std::unique_ptr<WithRows> PM;
    const LinOp *Aop = A.get();
    if (ne && !rigid_mode) {
        P.reset(new Proj(m.C, n));
        PA.reset(new ProjOp(*A, *P));
        PM.reset(new WithRows(m, *A, *P));
        Aop = PA.get();
        Mop = PM->of(*Mop);
    }
    // converged: the stop rules of solve_warm; fixed cycles: none (tolerance 0 and no estimate), exactly fixed_cycles iterations
    const bool fixed = fixed_cycles > 0;
    const char *ev = std::getenv("FS_CG_DELAY");
    const int delay = ev ? std::max(1, std::atoi(ev)) : 2;
    ev = std::getenv("FS_WARM_UTOL");
    const double utol = fixed ? 0.0 : ev ? std::atof(ev) : (mode == 2 ? 25.0 : 48.0) * o.tol;
    ev = std::getenv("FS_WARM_ETOL");
    const double etol_w = fixed ? 0.0 : ev ? std::atof(ev) : 0.0;
    const double tol = fixed ? 0.0 : o.tol;
    const int maxiter = fixed ? fixed_cycles : o.maxiter;
    EndCheck end(m, *Aop, P.get(), rigid_mode ? &G : nullptr, o.tol);
    std::unique_ptr<LinOp> factor;
    Eigen::VectorXd y;
    q_prev.resize(m.F.size());
    for (size_t s = 0; s < m.F.size(); s++) {
        Vec b = m.F[s], q;
        for (int i = 0; i < n; i++)
            if (m.fixed[i]) b[i] = 0; // as in solve()
        if (rigid_mode) { // b <- b - C' G' B' b
            double bt6[6];
            rigid_bt(m, b.data(), bt6);
            Eigen::VectorXd bt(6);
            for (int c = 0; c < 6; c++) bt[c] = bt6[c];
            y = G.transpose() * bt;
            rows_add_t(m.C, y, -1.0, b.data());
        } else if (P)
            (*P)(b);
        if ((int)q_prev[s].size() == n) q = q_prev[s]; else q.assign(n, 0.0);
        if (s < m.base.size() && !m.base[s].empty()) blas::axpy(-1.0, m.base[s], q);
        for (int i = 0; i < n; i++)
            if (m.fixed[i]) q[i] = 0;
        m.slip_project(q.data());
        if (P) (*P)(q);
        auto again = [&] { return pcg_warm(*Aop, *Mop, b, q, tol, maxiter, etol_w, delay, o.verbose, 1e300, utol, rigid_mode ? &Q_rigid : nullptr); };
        CgResult cr = again();
        if (fixed) {
            if (!std::isfinite(cr.rel_res)) fail("conjugate gradient (series): step " + std::to_string(s + 1) + " gave no finite residual");
            end.finish(q); // onto the equations and the supports, as a converged one; cr.iters: fixed_cycles, or fewer when the residual was 0 already
        } else {
            if (!cr.converged) fail("conjugate gradient (series) did not converge: step " + std::to_string(s + 1) + ", " + std::to_string(cr.iters) + " iterations, relative residual " + std::to_string(cr.rel_res));
            settle(end, b, q, cr, s, o.verbose, o.verbose, again, [&] {
                if (factor || rigid_mode || !m.slip.empty() || !(factor = stiffness_factor(m, nullptr))) return false;
                Mop = P ? PM->of(*factor) : factor.get();
                return true;
            });
        }
        if (o.verbose) std::fprintf(stderr, "series step %d: mode %d, %d iterations, relative residual %.3e\n", (int)s + 1, mode, cr.iters, cr.rel_res);
        q_prev[s] = q;
        out.q.push_back(std::move(q));
        out.iters.push_back(cr.iters);
        out.rel_res.push_back(cr.rel_res);
    }
    if (o.balance && !rigid_mode) balance(m, *Aop, P.get(), out.q);
    for (size_t s = 0; s < m.base.size(); s++)
        if (!m.base[s].empty()) blas::axpy(1.0, m.base[s], out.q[s]);
    out.t_cg = now() - t0;
    PA.reset(); PM.reset();
    keep.M = std::move(Mown); // the old preconditioner goes first: it refers to the old operator
    keep.A = std::move(A);
    if (note) *note = mode == 4 ? "kept" : mode == 2 ? "refreshed" : "rebuilt";
    return out;
}

} // namespace fs
