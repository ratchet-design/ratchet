// A linear *DYNAMIC step solved in a small basis instead of with one linear solve per time step.
//
// The time steps of a linear step all have the same matrices K, M and C and the same few load shapes, so the whole
// history lies in a space of low dimension (the Krylov space of A^-1 M and A^-1 f, A the operator of a time step):
// E. L. Wilson, M.-W. Yuan, J. M. Dickens, Dynamic analysis by direct superposition of Ritz vectors, Earthquake Eng.
// Struct. Dyn. 10 (1982) 813-821. The basis grows by the residual: all time steps are marched in the basis there is,
// which costs next to nothing, the main direction of the residuals they leave is solved for loosely, and the solution
// joins the basis, until every time step meets the tolerance of the full equations. The time integration is that of
// DynamicsContributor, coordinate by coordinate.
//
// u, v and a are written in the vectors B (known motion: the state the step starts from and the supports), w (the
// accelerations right after the loads act, which only v and a have) and V (the unknown part, zero on the supports).
#pragma once
#include "krylov.hpp"
#include "nl_dynamic.hpp"
#include "nonlinear.hpp"
#include "spin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <omp.h>
#include <vector>

#include <Eigen/Dense>

namespace fs {

struct TimeBasis {
    typedef Eigen::MatrixXd Mat;
    typedef Eigen::VectorXd Col;
    typedef std::vector<const double *> Ptrs;
    struct Inc { double t, dt; bool start; }; // end and length of a time step; start: the short first one
    typedef std::vector<std::pair<int, Vec>> Shapes; // what scales a shape (-1: nothing, -2: the share of the step, else an amplitude)

    const NonlinearProblem &pb;
    std::function<void(Vec &)> project; // onto the free dofs and the *EQUATION rows
    std::ptrdiff_t n = 0;
    double tol = 1e-6, itol = 0.1;
    // Three more limits, which follow tol. The force the ties still miss, relative: open ties hardly move the displacements,
    // but the peak stress (1e-3 left it 5 % low where 1e-4 is 0.05 % off).
    double tie_tol = 1e-4;
    // The time steps are also done when the newest vectors change the strain energy norm of none by more than change_tol of
    // its peak and the residual is below res_loose: what is left then are oscillations of the acceleration that move nothing.
    double change_tol = 1e-5, res_loose = 1e-3;
    void set_tol(double t)
    {
        tol = t;
        tie_tol = std::min(1e-4, 100.0 * t);
        change_tol = std::min(1e-5, 10.0 * t);
        res_loose = std::min(1e-3, 1e3 * t);
    }
    // The springs of the ties are this many times stiffer on top in all that is solved here, so that few sweeps of the
    // multipliers close the gaps. What the ties do in the end does not depend on it.
    double tie_gain = 0.0;
    int max_vec = 250;
    int block = 8;         // directions solved for at a time with a factor
    double cut = 0.02;     // ... those not smaller than this share of the main one
    std::function<void(int, const double *const *, double *const *)> direct; // x = A^-1 b for at most 16 columns, if there is a factor
    double room = 1e300;   // bytes: what the vectors and their products may take before the products are no longer kept
    int krylov = 0;
    double res = 1e300;    // the largest relative residual of a time step

    std::vector<Vec> B; // see above
    // In double precision: the stiffness makes a residual of about 1e-3 of the rounding of a single precision vector, and
    // the basis then grows without getting any better.
    std::vector<Vec> V;
    std::vector<int> Bamp; // as in Shapes; -3: zero (a velocity the supports start with)
    Vec w;
    Mat U, Vel, Acc, Mu;   // coordinates (B, w, V) of each time step. Mu: the displacements whose gaps make the tie forces

    TimeBasis(const NonlinearProblem &p, std::function<void(Vec &)> pr) : pb(p), project(std::move(pr)), n(p.nq()) {}

    int size() const { return (int)V.size(); }

    static Ptrs ptrs(const std::vector<Vec> &a, size_t from = 0)
    {
        Ptrs p;
        for (size_t i = from; i < a.size(); i++) p.push_back(a[i].data());
        return p;
    }
    // a_i' x_j, all in one pass over the memory
    static Mat dots(const Ptrs &a, const Ptrs &x, std::ptrdiff_t n)
    {
        const int k = (int)a.size(), q = (int)x.size(), nt = std::max(1, fsspin::threads());
        std::vector<Mat> s((size_t)nt, Mat::Zero(k, q));
        auto part = [&](int t) {
            Mat o = Mat::Zero(k, q);
            const std::ptrdiff_t hi = n * (t + 1) / nt;
            for (std::ptrdiff_t l = n * t / nt; l < hi; l += 256) { // short tiles: those of all columns fit into the L2 cache
                const std::ptrdiff_t len = std::min<std::ptrdiff_t>(256, hi - l);
                for (int i = 0; i < k; i++) {
                    const Eigen::Map<const Col> ai(a[(size_t)i] + l, len);
                    for (int j = 0; j < q; j++) o(i, j) += ai.dot(Eigen::Map<const Col>(x[(size_t)j] + l, len));
                }
            }
            s[(size_t)t] = o;
        };
        fsspin::pfor(nt, part);
        for (int t = 1; t < nt; t++) s[0] += s[(size_t)t];
        return s[0];
    }
    // y_j += sum_i c_ij a_i
    static void axpys(const Ptrs &a, const Mat &c, std::ptrdiff_t n, const std::vector<double *> &y)
    {
        const int k = (int)a.size(), q = (int)y.size(), nt = std::max(1, fsspin::threads());
        auto part = [&](int t) {
            const std::ptrdiff_t hi = n * (t + 1) / nt;
            for (std::ptrdiff_t l = n * t / nt; l < hi; l += 1024) {
                const std::ptrdiff_t len = std::min<std::ptrdiff_t>(1024, hi - l);
                for (int i = 0; i < k; i++) {
                    if ((c.row(i).array() == 0.0).all()) continue;
                    const Eigen::Map<const Col> ai(a[(size_t)i] + l, len);
                    for (int j = 0; j < q; j++) if (c(i, j) != 0.0) Eigen::Map<Col>(y[(size_t)j] + l, len) += c(i, j) * ai;
                }
            }
        };
        fsspin::pfor(nt, part);
    }
    double norm(const Vec &x) const { return std::sqrt(dots({x.data()}, {x.data()}, n)(0, 0)); }

    // x as a short vector: each entry goes with a random sign to a random place. Norms of sums of columns come out right
    // within a few percent, and without the cancellation of products of the columns (O. Balabanov, A. Nouy, Randomized
    // linear algebra for model reduction, Adv. Comput. Math. 45 (2019) 2969-3019; K. Clarkson, D. Woodruff, STOC 2013).
    static constexpr int short_len = 1024;
    Col shorten(const Vec &x) const
    {
        const int nt = std::max(1, fsspin::threads());
        std::vector<Col> s((size_t)nt);
        auto part = [&](int t) {
            Col o = Col::Zero(short_len);
            const std::ptrdiff_t hi = n * (t + 1) / nt;
            for (std::ptrdiff_t i = n * t / nt; i < hi; i++) {
                uint64_t h = ((uint64_t)i + 1) * 0x9E3779B97F4A7C15ull;
                h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
                h ^= h >> 27;
                o[(Eigen::Index)(h & (short_len - 1))] += (h >> 40) & 1 ? x[(size_t)i] : -x[(size_t)i];
            }
            s[(size_t)t] = o;
        };
        fsspin::pfor(nt, part);
        for (int t = 1; t < nt; t++) s[0] += s[(size_t)t];
        return s[0];
    }

    // x = K v, M v, C v or the ties' share of K v (part 0 to 3) on the free dofs
    void column(int part, const Vec &v, Vec &x) const { apply(part, v, x); project(x); }
    void apply(int part, const Vec &v, Vec &x) const
    {
        pb.dynamic_apply(part, v, x);
        if (part != 0 || tie_gain == 0.0) return;
        Vec t;
        pb.dynamic_apply(3, v, t);
        axpys({t.data()}, Mat::Constant(1, 1, tie_gain), n, {x.data()});
    }

    // y_j += sum_i c_ij (B, w, V)_i
    void add_up(const Mat &c, const std::vector<double *> &y) const
    {
        Ptrs p = ptrs(B);
        p.push_back(w.data());
        axpys(p, c.topRows((Eigen::Index)p.size()), n, y);
        if (!V.empty()) axpys(ptrs(V), c.bottomRows(size()), n, y);
    }

    // The state at the end of time step i; mu: see Mu
    void state(int i, Vec &q, Vec &v, Vec &a, Vec &mu) const
    {
        Mat c(U.rows(), 4);
        c << U.col(i), Vel.col(i), Acc.col(i), Mu.col(i) + tie_gain * U.col(i);
        for (Vec *x : {&q, &v, &a, &mu}) x->assign((size_t)n, 0.0);
        add_up(c, {q.data(), v.data(), a.data(), mu.data()});
    }

    // q0, v0: state at the start (v0 empty: at rest). A, P: operator of a time step and its preconditioner,
    // both on the space of project. The vectors of loads and supports are given away. solve_start: x = S^-1 b there, for S = the mass matrix plus a share of K (the
    // number) or, without S, the mass matrix itself, to a relative residual. False: the basis got too large or something went wrong.
    bool run(const std::vector<Inc> &inc, const Vec &q0, const Vec &v0, Shapes &loads, Shapes &supports,
             double t_end, double t0, const LinOp &A, const LinOp &P,
             const std::function<bool(const LinOp *, double, const Vec &, Vec &, double)> &solve_start, KrylovWorkspace *ws, int max_krylov, bool verbose)
    {
        const Model &m = pb.model();
        const int ns = (int)inc.size();
        double am = 0.0;                                 // C = am M
        const bool has_c = pb.dynamic_damping(am) == 2;  // C is a matrix of its own
        const bool ties = pb.dynamic_ties();
        std::vector<int> parts = {0, 1};
        if (has_c) parts.push_back(2);
        if (ties) parts.push_back(3);
        const int np = (int)parts.size();
        auto value = [&](int amp, double t) {
            return amp == -1 ? 1.0 : amp == -2 ? t / t_end : amp == -3 ? 0.0 : m.amplitudes[(size_t)amp].eval(t, t0);
        };
        auto any = [](const Vec &x) { return std::any_of(x.begin(), x.end(), [](double v) { return v != 0.0; }); };
        double t_solve = 0.0, t_apply = 0.0, t_dir = 0.0, t_march = 0.0;
        const double t_begin = omp_get_wtime();

        B.clear(); Bamp.clear(); V.clear();
        const bool q0_on = any(q0), v0_on = !v0.empty() && any(v0);
        if (q0_on) { B.push_back(q0); Bamp.push_back(-1); }
        for (auto &sh : supports) { B.push_back(std::move(sh.second)); Bamp.push_back(sh.first); }
        Vec vf;
        if (v0_on) {
            vf = v0;
            project(vf);
            Vec vb = v0;
            for (std::ptrdiff_t i = 0; i < n; i++) vb[(size_t)i] -= vf[(size_t)i];
            B.push_back(std::move(vb));
            Bamp.push_back(-3);
        }
        const int nb = (int)B.size(), nf = (int)loads.size();
        w.assign((size_t)n, 0.0);

        // Per part: its columns for B and w, and in short form for B, w and V
        std::vector<Vec> X[4], F((size_t)nf);
        Mat S[4], SF(short_len, nf), Fraw = Mat::Zero(nf, nf);
        for (int p : parts) {
            X[p].resize((size_t)nb + 1);
            S[p].setZero(short_len, nb + 1);
            for (int j = 0; j < nb; j++) {
                column(p, B[(size_t)j], X[p][(size_t)j]);
                S[p].col(j) = shorten(X[p][(size_t)j]);
            }
            X[p][(size_t)nb].assign((size_t)n, 0.0);
        }
        Mat Kbb = Mat::Zero(nb, nb); // B' K B, the supports included
        for (int j = 0; j < nb; j++) {
            Vec y;
            apply(0, B[(size_t)j], y);
            Kbb.col(j) = dots(ptrs(B), {y.data()}, n);
        }
        if (nf > 0) {
            Ptrs p;
            for (const auto &l : loads) p.push_back(l.second.data());
            Fraw = dots(p, p, n);
        }
        for (int j = 0; j < nf; j++) {
            F[(size_t)j] = std::move(loads[(size_t)j].second);
            project(F[(size_t)j]);
            SF.col(j) = shorten(F[(size_t)j]);
        }
        // x = sum over the parts of its matrix times (B, w, V) c_p, minus F lf
        std::vector<Vec> comb;
        Vec tmp;
        auto fulls = [&](const Mat (&c)[4], const Mat &lf, std::vector<Vec> &x) { // for each column of c and lf
            const int q = (int)lf.cols();
            Mat cc(nb + 1 + size(), np * q);
            std::vector<double *> y;
            comb.resize((size_t)(np * q));
            for (int j = 0; j < q; j++)
                for (int i = 0; i < np; i++) {
                    cc.col(j * np + i) = c[parts[(size_t)i]].col(j);
                    comb[(size_t)(j * np + i)].assign((size_t)n, 0.0);
                    y.push_back(comb[(size_t)(j * np + i)].data());
                }
            add_up(cc, y);
            x.resize((size_t)q);
            y.clear();
            for (int j = 0; j < q; j++) {
                x[(size_t)j].assign((size_t)n, 0.0);
                y.push_back(x[(size_t)j].data());
                for (int i = 0; i < np; i++) {
                    apply(parts[(size_t)i], comb[(size_t)(j * np + i)], tmp);
                    axpys({tmp.data()}, Mat::Ones(1, 1), n, {x[(size_t)j].data()});
                }
            }
            axpys(ptrs(F), -lf, n, y);
            for (Vec &xj : x) project(xj);
            if (direct) { std::vector<Vec>().swap(comb); Vec().swap(tmp); } // seldom needed then
        };
        std::vector<Vec> some;
        auto full = [&](const Mat (&c)[4], const Mat &lf, Vec &x) { fulls(c, lf, some); x.swap(some[0]); };

        // Accelerations after the start increment: M a = f - K u - C v on the free dofs, u and v those at its end
        const HhtRule r0(inc[0].dt, true);
        Col ub(nb), vb0(nb), lv(nf);
        Vec rhs, md;
        {
            Mat c[4];
            for (Mat &x : c) x.setZero(nb + 1, 1);
            for (int j = 0; j < nb; j++) {
                ub[j] = q0_on && j == 0 ? 1.0 : 0.0;
                vb0[j] = Bamp[(size_t)j] == -3 ? 1.0 : 0.0;
                const double b = value(Bamp[(size_t)j], inc[0].t), a = r0.ca * (b - ub[j] - inc[0].dt * vb0[j]);
                const double v = vb0[j] + r0.gamma * inc[0].dt * a;
                c[0](j, 0) = b;
                c[1](j, 0) = a + am * v;
                c[2](j, 0) = v;
            }
            for (int j = 0; j < nf; j++) lv[j] = value(loads[(size_t)j].first, inc[0].t);
            full(c, lv, rhs);
            if (v0_on) { // the part of the damping that the free dofs start with
                column(2, vf, md);
                axpys({md.data()}, Mat::Ones(1, 1), n, {rhs.data()});
            }
            for (double &x : rhs) x = -x;
            const double top = norm(rhs);
            if (top > 0.0 && !solve_start(nullptr, 0.0, rhs, w, 1e-8)) return false;
            // What these accelerations add to u and v within the increment is next to nothing, except beside a support that
            // stops or starts at once
            struct StartOp : LinOp {
                const TimeBasis &b;
                double cm, cc, ck;
                bool has_c;
                StartOp(const TimeBasis &b_, double m, double c, double k, bool h) : b(b_), cm(m), cc(c), ck(k), has_c(h) {}
                int size() const override { return (int)b.n; }
                void apply(const Vec &x, Vec &y) const override
                {
                    Vec t;
                    y.assign((size_t)b.n, 0.0);
                    for (int p = 0; p < (has_c ? 3 : 2); p++) {
                        const double c = p == 0 ? ck : p == 1 ? cm : cc;
                        if (c == 0.0) continue;
                        b.pb.dynamic_apply(p, x, t);
                        axpys({t.data()}, Mat::Constant(1, 1, c), b.n, {y.data()});
                    }
                    b.project(y);
                }
            };
            const double cv0 = r0.gamma * inc[0].dt;
            Vec e, d;
            StartOp(*this, am * cv0, cv0, 1.0 / r0.ca, has_c).apply(w, e);
            if (v0_on) {
                StartOp(*this, 0.0, 0.0, inc[0].dt, false).apply(vf, d);
                axpys({d.data()}, Mat::Ones(1, 1), n, {e.data()});
            }
            const double off = norm(e);
            if (verbose) std::fprintf(stderr, "  time basis: forces of the first increment's own motion %.3e of all\n", off / std::max(top, 1e-300));
            if (off > 1e-4 * top) {
                for (double &x : e) x = -x;
                const StartOp S0(*this, 1.0 + am * cv0, cv0, 1.0 / r0.ca, has_c);
                if (!solve_start(&S0, 1.0 / r0.ca, e, d, std::max(1e-4, 1e-5 * top / off))) return false;
                axpys({d.data()}, Mat::Ones(1, 1), n, {w.data()});
            }
            for (int p : parts) {
                if (p == 0 || p == 3) continue; // w is part of the displacements of the start increment alone
                column(p, w, X[p][(size_t)nb]);
                S[p].col(nb) = shorten(X[p][(size_t)nb]);
            }
        }

        if (direct) for (Vec *x : {&rhs, &md}) Vec().swap(*x);
        Mat R[4], RF(0, nf); // V' times the columns of (B, w, V) and F
        for (int p : parts) R[p].resize(0, nb + 1);
        std::vector<Vec> col[4];
        // With a factor: K and C times the vectors of V in single precision, a block for each time the basis grew, to add up
        // residuals from. M and the ties are quick to apply, so their share is computed from the sum of the vectors instead;
        // once the memory gets tight, that of K and C too, and fewer columns are worked on at a time.
        std::vector<NoInitVec<float>> kept[4];
        std::vector<int> kept_n;
        bool quick_mass = false, tight = false;
        auto keeps = [&](int p) { return !tight && (p == 0 || p == 2 || (p == 1 && !quick_mass)); };
        auto mass = [&](const std::vector<const double *> &x, const std::vector<double *> &y) { // y = M x, eight at a time, y may be x; false: there is no quick way
            const int q = (int)x.size();
            for (int j = 0; j < q; j += 8)
                if (!pb.dynamic_mass(std::min(8, q - j), x.data() + j, y.data() + j)) return false;
            return true;
        };
        double scale_of_last = 1.0;
        // The vectors D join V, made orthonormal to each other in the products with A, G (without G: one vector). False: none is left.
        auto add = [&](std::vector<Vec> &D, Mat G) -> bool {
            const int q = (int)D.size();
            if (G.size() == 0) {
                if (q != 1) return false;
                const double l = norm(D[0]);
                G = Mat::Constant(1, 1, l * l);
            }
            if (!G.allFinite()) return false;
            G = (0.5 * (G + G.transpose())).eval();
            const Col sc = G.diagonal().cwiseMax(1e-300).cwiseSqrt().cwiseInverse();
            const Eigen::SelfAdjointEigenSolver<Mat> es(sc.asDiagonal() * G * sc.asDiagonal());
            std::vector<int> good;
            for (int j = q - 1; j >= 0; j--) if (es.eigenvalues()[j] > 1e-8 && G(0, 0) > 0.0) good.push_back(j);
            const int g = (int)good.size();
            if (g == 0) return false;
            Mat T(q, g);
            for (int j = 0; j < g; j++) T.col(j) = sc.cwiseProduct(es.eigenvectors().col(good[(size_t)j])) / std::sqrt(es.eigenvalues()[good[(size_t)j]]);
            if (q == 1) T(0, 0) = std::fabs(T(0, 0));
            scale_of_last = T(0, 0);
            const int k0 = size(), k = k0 + g;
            auto turn = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                Mat in(512, q), o(512, g);
                for (std::ptrdiff_t l = lo; l < hi; l += 512) {
                    const std::ptrdiff_t len = std::min<std::ptrdiff_t>(512, hi - l);
                    for (int j = 0; j < q; j++) in.col(j).head(len) = Eigen::Map<const Col>(D[(size_t)j].data() + l, len);
                    o.topRows(len).noalias() = in.topRows(len) * T;
                    for (int j = 0; j < g; j++) {
                        double *d = D[(size_t)j].data() + l;
                        for (std::ptrdiff_t i = 0; i < len; i++) d[i] = o(i, j);
                    }
                }
            };
            fsspin::prange(n, turn);
            D.resize((size_t)g);
            for (Vec &d : D) V.push_back(std::move(d));
            std::vector<Vec>().swap(D);
            if (direct && !tight) {
                int nk = 0;
                for (int p : parts) nk += keeps(p);
                if ((double)n * (8.0 * k + 4.0 * nk * k + 24.0 * g) > room) {
                    tight = true;
                    for (auto &b : kept) std::vector<NoInitVec<float>>().swap(b);
                }
            }
            const int some_ = tight ? std::min(4, g) : g, at_once = tight ? 1 : np;
            Mat c(k, np * g), row(g, np * (nb + 1) + nf);
            for (int p : parts) S[p].conservativeResize(Eigen::NoChange, nb + 1 + k);
            for (int i0 = 0; i0 < np; i0 += at_once) {
                const std::vector<int> now(parts.begin() + i0, parts.begin() + i0 + at_once);
                for (int j0 = 0; j0 < g; j0 += some_) {
                    const int w_ = std::min(some_, g - j0);
                    const double t0_ = omp_get_wtime();
                    auto space = [&](int p) {
                        col[p].resize((size_t)w_);
                        for (Vec &x : col[p]) x.resize((size_t)n);
                    };
                    bool m_done = false;
                    if (std::find(now.begin(), now.end(), 1) != now.end()) { // first: it needs room of its own, which the other products get after it
                        space(1);
                        std::vector<double *> y;
                        for (Vec &x : col[1]) y.push_back(x.data());
                        const Ptrs all = ptrs(V, (size_t)(k0 + j0));
                        m_done = mass(Ptrs(all.begin(), all.begin() + w_), y);
                        if (k0 == 0 && j0 == 0) quick_mass = m_done;
                    }
                    for (int p : now) if (p != 1) space(p);
                    for (int p : now)
                        for (int j = 0; j < w_; j++) {
                            if (p == 1 && m_done) project(col[p][(size_t)j]);
                            else column(p, V[(size_t)(k0 + j0 + j)], col[p][(size_t)j]);
                        }
                    t_apply += omp_get_wtime() - t0_;
                    if (direct)
                        for (int p : now) {
                            if (!keeps(p)) continue;
                            kept[p].emplace_back((size_t)n * (size_t)g);
                            float *to = kept[p].back().data();
                            auto each1 = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                                for (int j = 0; j < g; j++) for (std::ptrdiff_t i = lo; i < hi; i++) to[j * n + i] = (float)col[p][(size_t)j][(size_t)i];
                            };
                            fsspin::prange(n, each1);
                        }
                    Ptrs x;
                    for (int p : now) for (const Vec &v : col[p]) x.push_back(v.data());
                    const Mat vx = dots(ptrs(V), x, n);
                    for (int i = 0; i < at_once; i++) {
                        c.middleCols((i0 + i) * g + j0, w_) = vx.middleCols(i * w_, w_);
                        for (int j = 0; j < w_; j++) S[now[(size_t)i]].col(nb + 1 + k0 + j0 + j) = shorten(col[now[(size_t)i]][(size_t)j]);
                    }
                    if (direct) for (int p : now) std::vector<Vec>().swap(col[p]);
                }
            }
            if (direct && !tight) kept_n.push_back(g);
            Ptrs y;
            for (int p : parts) for (const Vec &xb : X[p]) y.push_back(xb.data());
            for (const Vec &f : F) y.push_back(f.data());
            row = dots(ptrs(V, (size_t)k0), y, n);
            for (int i = 0; i < np; i++) {
                Mat &M_ = R[parts[(size_t)i]];
                M_.conservativeResize(k, nb + 1 + k);
                M_.block(k0, 0, g, nb + 1) = row.middleCols(i * (nb + 1), nb + 1);
                M_.rightCols(g) = c.middleCols(i * g, g);
                M_.block(k0, nb + 1, g, k0) = c.middleCols(i * g, g).topRows(k0).transpose();
            }
            RF.conservativeResize(k, Eigen::NoChange);
            RF.bottomRows(g) = row.rightCols(nf);
            Mu.conservativeResize(nb + 1 + k, ns);
            Mu.bottomRows(g).setZero();
            return true;
        };
        Mu.setZero(nb + 1, ns);
        double v_start = 0.0; // coordinate of vf in V[0]
        if (v0_on && norm(vf) > 0.0) {
            std::vector<Vec> d(1, vf);
            if (!add(d, Mat())) return false;
            v_start = 1.0 / scale_of_last;
        }

        Mat Cm(0, 0), Lf(nf, ns), W; // coefficients of the mass columns and of the loads; residuals in short form
        Col fref(ns), rn(ns);
        double tie_res = 0.0;
        auto march = [&] {
            const int k = size(), N = nb + 1 + k;
            U.setZero(N, ns); Vel.setZero(N, ns); Acc.setZero(N, ns); Cm.setZero(N, ns);
            Col u = Col::Zero(N), v = Col::Zero(N), a = Col::Zero(N), g = Col::Zero(N), up, vp; // g: G of DynamicsContributor
            u.head(nb) = ub;
            v.head(nb) = vb0;
            if (v_start != 0.0) v[nb + 1] = v_start;
            std::map<double, Eigen::LDLT<Mat>> fac;
            for (int s = 0; s < ns; s++) {
                const double dt = inc[(size_t)s].dt, t = inc[(size_t)s].t;
                const bool start = inc[(size_t)s].start;
                const HhtRule r(dt, start);
                const double ia = 1.0 / (1.0 + r.alpha), wg = -r.alpha * ia;
                for (int j = 0; j < nf; j++) lv[j] = value(loads[(size_t)j].first, t);
                Lf.col(s) = lv;
                up = u + dt * v + (start ? 0.0 : dt * dt * (0.5 - r.beta)) * a;
                if (start) {
                    u = up;
                    a.setZero();
                    a[nb] = 1.0;
                    u[nb] += 1.0 / r.ca;
                    for (int j = 0; j < nb; j++) { u[j] = value(Bamp[(size_t)j], t); a[j] = r.ca * (u[j] - up[j]); }
                    v += dt * a;
                } else {
                    vp = v + dt * (1.0 - r.gamma) * a;
                    u.setZero();
                    for (int j = 0; j < nb; j++) u[j] = value(Bamp[(size_t)j], t);
                    a = r.ca * (u - up);
                    v = vp + r.gamma * dt * a;
                }
                Col cm = ia * a + am * v + wg * g;
                if (k > 0 && !start) {
                    const double wm = r.ca * ia + am * r.cv;
                    auto it = fac.find(dt);
                    if (it == fac.end()) {
                        Mat K = R[0].rightCols(k) + wm * R[1].rightCols(k);
                        if (has_c) K += r.cv * R[2].rightCols(k);
                        it = fac.emplace(dt, Eigen::LDLT<Mat>(K)).first;
                    }
                    Col b = RF * lv - R[0] * u - R[1] * cm;
                    if (has_c) b -= R[2] * v;
                    if (ties) b -= R[3] * Mu.col(s);
                    const Col y = it->second.solve(b);
                    u.tail(k) += y;
                    a.tail(k) += r.ca * y;
                    v.tail(k) += r.cv * y;
                    cm.tail(k) += wm * y;
                }
                g = ia * ((start ? 0.0 : r.alpha) * g - a);
                U.col(s) = u; Vel.col(s) = v; Acc.col(s) = a; Cm.col(s) = cm;
                fref[s] = nf > 0 ? std::sqrt(std::max(0.0, lv.dot(Fraw * lv))) : 0.0;
            }
            const Mat Ku = S[0] * U, Ma = S[1] * Acc;
            W = Ku + S[1] * Cm - SF * Lf;
            if (has_c) W += S[2] * Vel;
            Mat T;
            if (ties) { W += S[3] * Mu; T = S[3] * U; }
            tie_res = 0.0;
            // Measured against the loads, or the largest inertia or stiffness so far
            for (int s = 0; s < ns; s++) {
                fref[s] = std::max({fref[s], Ku.col(s).norm(), Ma.col(s).norm(), s > 0 ? fref[s - 1] : 0.0, 1e-300});
                if (inc[(size_t)s].start) W.col(s).setZero();
                W.col(s) /= fref[s];
                rn[s] = W.col(s).norm();
                if (ties) tie_res = std::max(tie_res, (1.0 + tie_gain) * T.col(s).norm() / fref[s]);
            }
        };
        std::vector<Vec> D; // the newest solutions; room for sums in between
        // x = - sum of the residuals times z, for each column; with a factor
        auto direction = [&](const Mat &z, NoInitVec<double> &x) {
            Mat c[4];
            c[0] = -U * z;
            c[1] = -Cm * z;
            c[2] = -Vel * z;
            c[3] = -Mu * z;
            const int q = (int)z.cols();
            x.resize((size_t)(n * q));
            const Mat lz = Lf * z;
            Eigen::MatrixXf cf[4];
            for (int p : parts) cf[p] = c[p].bottomRows(size()).cast<float>();
            const int nt = std::max(1, fsspin::threads());
            auto part = [&](int t) {
                typedef Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>> Cols;
                Eigen::MatrixXf o(512, q);
                const std::ptrdiff_t end = n * (t + 1) / nt;
                for (std::ptrdiff_t l = n * t / nt; l < end; l += 512) {
                    const std::ptrdiff_t len = std::min<std::ptrdiff_t>(512, end - l);
                    o.setZero();
                    for (int p : parts) {
                        if (!keeps(p)) continue;
                        int at = 0;
                        for (size_t b = 0; b < kept_n.size(); at += kept_n[b++])
                            o.topRows(len).noalias() += Cols(kept[p][b].data() + l, len, kept_n[b], Eigen::OuterStride<>(n)) * cf[p].middleRows(at, kept_n[b]);
                    }
                    for (int j = 0; j < q; j++) {
                        Eigen::Map<Col> y(x.data() + j * n + l, len);
                        y = o.col(j).head(len).cast<double>();
                        for (int p : parts)
                            for (int i = 0; i <= nb; i++)
                                if (c[p](i, j) != 0.0) y += c[p](i, j) * Eigen::Map<const Col>(X[p][(size_t)i].data() + l, len);
                        for (int i = 0; i < nf; i++) y += lz(i, j) * Eigen::Map<const Col>(F[(size_t)i].data() + l, len);
                    }
                }
            };
            fsspin::pfor(nt, part);
            // The products made anew
            const int some_ = tight ? 4 : 8;
            Vec y1;
            for (int j0 = 0; j0 < q && !V.empty(); j0 += some_) {
                const int w_ = std::min(some_, q - j0);
                D.resize((size_t)w_);
                for (int p : parts) {
                    if (keeps(p)) continue;
                    std::vector<double *> y;
                    for (Vec &d : D) { d.assign((size_t)n, 0.0); y.push_back(d.data()); }
                    axpys(ptrs(V), c[p].block(nb + 1, j0, size(), w_), n, y);
                    const bool m_done = p == 1 && mass(Ptrs(y.begin(), y.end()), y);
                    for (int j = 0; j < w_; j++) {
                        if (m_done) project(D[(size_t)j]);
                        else column(p, D[(size_t)j], y1);
                        axpys({m_done ? D[(size_t)j].data() : y1.data()}, Mat::Ones(1, 1), n, {x.data() + (j0 + j) * n});
                    }
                }
            }
            std::vector<Vec>().swap(D);
        };

        // The largest strain energy norm of a time step: of the share of the vectors from k0 on, and of the whole
        auto strain = [&](int k0) {
            const int k = size();
            double part = 0.0, all_ = 0.0;
            if (k == 0) return std::make_pair(0.0, 0.0);
            const Mat Uv = U.bottomRows(k), KU = R[0].rightCols(k) * Uv;
            const Mat Un = U.bottomRows(k - k0), KUn = R[0].bottomRightCorner(k - k0, k - k0) * Un;
            for (int s = 0; s < ns; s++) {
                part = std::max(part, Un.col(s).dot(KUn.col(s)));
                double e = Uv.col(s).dot(KU.col(s));
                if (nb > 0) {
                    const Col ub_ = U.col(s).head(nb);
                    e += ub_.dot(Kbb * ub_) + 2.0 * Uv.col(s).dot(R[0].leftCols(nb) * ub_);
                }
                all_ = std::max(all_, e);
            }
            return std::make_pair(std::sqrt(std::max(0.0, part)), std::sqrt(std::max(0.0, all_)));
        };
        std::vector<int> grown; // number of vectors at each turn
        double change = 1e300;
        double best = 1e300;
        int still = 0, sweeps = 0, said = -10;
        NoInitVec<double> bb;
        for (;;) {
            const double tm = omp_get_wtime();
            march();
            t_march += omp_get_wtime() - tm;
            int worst = 0;
            res = rn.maxCoeff(&worst);
            if (grown.empty() || grown.back() != size()) grown.push_back(size());
            {   // the last two turns, and at least eight vectors
                int k0 = -1;
                for (size_t i = 0; i + 2 < grown.size(); i++) if (grown[i] <= size() - 8) k0 = grown[i];
                if (k0 >= 0) {
                    const auto e = strain(k0);
                    change = e.second > 0.0 ? e.first / e.second : 1e300;
                }
            }
            if (verbose && size() >= said + 10) {
                said = size();
                std::fprintf(stderr, "  time basis: %d vectors, %d Krylov, residual %.3e, change %.3e, ties %.3e, %.2f s (solves %.2f s)\n",
                             size(), krylov, res, change, tie_res, omp_get_wtime() - t_begin, t_solve);
            }
            if (!std::isfinite(res)) return false;
            // Multipliers of the ties (augmented Lagrange), for all time steps at once
            const bool settled = change <= change_tol && res <= res_loose;
            if (ties && tie_res > tie_tol && (settled || res <= std::max(tol, 0.1 * tie_res))) {
                if (++sweeps > 60) return false;
                Mu += (1.0 + tie_gain) * U;
                best = 1e300;
                continue;
            }
            if (settled) break; // the ties are closed here
            if (res <= 0.9 * tol) { // the real residual of the worst time step
                Col z = Col::Zero(ns);
                z[worst] = 1.0 / fref[worst];
                Mat c[4];
                c[0] = U * z;
                c[1] = Cm * z;
                c[2] = Vel * z;
                c[3] = Mu * z;
                fulls(c, Lf * z, some);
                res = norm(some[0]);
                if (res <= tol) break;
            }
            if (res < 0.9 * best) { best = res; still = 0; }
            // With a factor a vector costs one pass over it. That is less than any time step solved for itself, so there it
            // goes on until there is a vector for each time step: with few vectors the residual can stand far above its start.
            else if (++still >= 25 && !(direct && size() < ns)) return false;
            if (size() >= max_vec) return false;
            if (direct) { // the main directions of the residuals of all time steps
                const double td = omp_get_wtime();
                // by subspace iteration with twice as many as are wanted, from sums of the residuals with random signs
                const int l = std::min(ns, 2 * block);
                Mat Y(ns, l);
                uint64_t h = 0x9E3779B97F4A7C15ull;
                for (int j = 0; j < l; j++)
                    for (int s = 0; s < ns; s++) { h ^= h << 13; h ^= h >> 7; h ^= h << 17; Y(s, j) = h >> 63 ? 1.0 : -1.0; }
                for (int i = 0; i < 3; i++) {
                    const Eigen::HouseholderQR<Mat> qr(Y);
                    const Mat Q = qr.householderQ() * Mat::Identity(ns, l);
                    Y = W.transpose() * (W * Q);
                    if (i == 2) {
                        const Mat H = Q.transpose() * Y;
                        const Eigen::SelfAdjointEigenSolver<Mat> es(0.5 * (H + H.transpose()));
                        const double top = es.eigenvalues()[l - 1];
                        if (!(top > 0.0)) return false;
                        int q = 1;
                        while (q < std::min(block, l) && es.eigenvalues()[l - 1 - q] > cut * cut * top) q++;
                        Y = (Q * es.eigenvectors().rightCols(q)).eval();
                    }
                }
                Mat z = Y;
                const int q = (int)z.cols();
                for (int s = 0; s < ns; s++) z.row(s) /= fref[s];
                direction(z, bb);
                t_dir += omp_get_wtime() - td;
                const double ts = omp_get_wtime();
                D.resize((size_t)q);
                Ptrs px, pb_;
                std::vector<double *> to;
                for (int j = 0; j < q; j++) {
                    D[(size_t)j].resize((size_t)n);
                    to.push_back(D[(size_t)j].data());
                    px.push_back(to.back());
                    pb_.push_back(bb.data() + j * n);
                }
                direct(q, pb_.data(), to.data());
                const Mat G = dots(px, pb_, n); // x' A x
                NoInitVec<double>().swap(bb);
                t_solve += omp_get_wtime() - ts;
                krylov += q;
                for (Vec &d : D) project(d);
                if (!add(D, G)) return false;
                continue;
            }
            // The main one, by the power method from the largest one
            const Mat WW = W.transpose() * W;
            Col z = Col::Unit(ns, worst);
            for (int i = 0; i < 6; i++) {
                const Col y = WW * z;
                if (!(y.norm() > 0.0)) break;
                z = y / y.norm();
            }
            for (int s = 0; s < ns; s++) z[s] /= fref[s];
            {
                Mat c[4];
                c[0] = -U * z;
                c[1] = -Cm * z;
                c[2] = -Vel * z;
                c[3] = -Mu * z;
                full(c, -Lf * z, rhs);
            }
            KrylovOpts ko;
            ko.tol = itol;
            ko.maxiter = max_krylov;
            ko.ws = ws;
            Vec d;
            const double ts = omp_get_wtime();
            const KrylovResult kr = fcg(A, &P, rhs, d, ko, 1);
            t_solve += omp_get_wtime() - ts;
            krylov += kr.iters;
            if (kr.breakdown || kr.iters == 0) return false;
            project(d);
            D.assign(1, d);
            if (!add(D, Mat())) return false;
        }
        if (verbose)
            std::fprintf(stderr, "  time basis: %d time steps in %d vectors, %d Krylov, residual %.3e, change %.3e, ties %.3e (%d sweeps), %.2f s (solves %.2f, products %.2f, residuals %.2f, small systems %.2f s)\n",
                         ns, size(), krylov, res, change, tie_res, sweeps, omp_get_wtime() - t_begin, t_solve, t_apply, t_dir, t_march);
        return true;
    }
};

} // namespace fs
