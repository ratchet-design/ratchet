// Contact solved in a small space. With small strains everything but the contact is linear, so the search directions Z
// of a preconditioned Krylov iteration stay useful when contact points open, close, stick or slip: only their products
// with the linear part K0 are needed, and those are kept. Each iteration adds one direction (the preconditioned
// residual) and solves the full nonlinear contact problem inside span(Z) by Newton: a dense system of some dozen
// unknowns, assembled from the contact nodes alone. (Full orthogonalization method with an exact nonlinear low-rank
// term; Y. Saad, Iterative Methods for Sparse Linear Systems, ch. 6; recycled spaces: Parks et al., SISC 28, 2006.)
// Inside the space each contact point slides on its tangent plane (ContactPart); the true projection is renewed whenever
// the residual has come down far enough for the bend of the surfaces to matter.
#pragma once
#include "nonlinear.hpp"
#include "spin.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include <Eigen/Dense>
#include "simd.hpp"

namespace fs {

// A search direction in 16 bit integers, each stretch of 256 entries with its own unit.
struct ShortVec {
    static constexpr std::ptrdiff_t L = 256;
    NoInitVec<int16_t> a;
    std::vector<float> unit;

    // Takes sc x; with back, x becomes what was stored, so that all that follows from x belongs to this very direction.
    void pack(double *x, std::ptrdiff_t n, double sc, bool back)
    {
        a.resize((size_t)n);
        unit.resize((size_t)((n + L - 1) / L));
        auto work = [&](std::ptrdiff_t b0, std::ptrdiff_t b1) {
            for (std::ptrdiff_t b = b0; b < b1; b++) {
                const std::ptrdiff_t lo = b * L, hi = std::min(n, lo + L);
                double mx = 0.0;
                for (std::ptrdiff_t i = lo; i < hi; i++) mx = std::max(mx, std::fabs(x[i]));
                const float u = (float)(mx * std::fabs(sc) * (1.0 + 1e-6) / 32767.0);
                const bool some = u > 1e-37f; // also false for a number that is none: the caller sees that in its norms
                const double f = some ? sc / (double)u : 0.0;
                unit[(size_t)b] = some ? u : 0.0f;
                for (std::ptrdiff_t i = lo; i < hi; i++) a[(size_t)i] = some ? (int16_t)_mm_cvtsd_si32(_mm_set_sd(x[i] * f)) : (int16_t)0;
                if (back) for (std::ptrdiff_t i = lo; i < hi; i++) x[i] = (double)a[(size_t)i] * (double)unit[(size_t)b];
            }
        };
        fsspin::prange((long long)unit.size(), work);
    }
    static __m256d four(const int16_t *p) { return _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)p))); }
    // Both inside one stretch of L entries
    double dot(const double *x, std::ptrdiff_t lo, std::ptrdiff_t hi) const
    {
        const int16_t *p = a.data();
        __m256d c0 = _mm256_setzero_pd(), c1 = c0;
        std::ptrdiff_t i = lo;
        for (; i + 8 <= hi; i += 8) {
            c0 = _mm256_fmadd_pd(four(p + i), _mm256_loadu_pd(x + i), c0);
            c1 = _mm256_fmadd_pd(four(p + i + 4), _mm256_loadu_pd(x + i + 4), c1);
        }
        alignas(32) double c[4];
        _mm256_store_pd(c, _mm256_add_pd(c0, c1));
        double s = (c[0] + c[1]) + (c[2] + c[3]);
        for (; i < hi; i++) s += (double)p[i] * x[i];
        return s * (double)unit[(size_t)(lo / L)];
    }
    static void add4(const ShortVec *V, const double *c, double *y, std::ptrdiff_t lo, std::ptrdiff_t hi)
    {
        const size_t b = (size_t)(lo / L);
        const int16_t *p[4];
        double f[4];
        __m256d F[4];
        for (int k = 0; k < 4; k++) { p[k] = V[k].a.data(); f[k] = c[k] * (double)V[k].unit[b]; F[k] = _mm256_set1_pd(f[k]); }
        std::ptrdiff_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            __m256d w = _mm256_loadu_pd(y + i);
            for (int k = 0; k < 4; k++) w = _mm256_fmadd_pd(F[k], four(p[k] + i), w);
            _mm256_storeu_pd(y + i, w);
        }
        for (; i < hi; i++) y[i] += f[0] * p[0][i] + f[1] * p[1][i] + f[2] * p[2][i] + f[3] * p[3][i];
    }
    void add(double c, double *y, std::ptrdiff_t lo, std::ptrdiff_t hi) const
    {
        const int16_t *p = a.data();
        const double f = c * (double)unit[(size_t)(lo / L)];
        for (std::ptrdiff_t i = lo; i < hi; i++) y[i] += f * (double)p[i];
    }
};

class ReducedContact {
public:
    struct Result {
        bool ok = false, tried = false; // tried: false when there is nothing it could work on
        int directions = 0, inner = 0, rebases = 0;
        double rel_r = 1.0;
        double t_krylov = 0.0, t_precond = 0.0;
    };
    // project: onto the free dofs and the constraint rows; rebuild: the preconditioner for the contact state at q
    std::function<void(Vec &)> project;
    std::function<void(const Vec &q)> rebuild;
    std::function<void(double rel, double aim)> progress; // before each call of the preconditioner: the residual, and where it must go
    std::function<void(Vec &q)> settle; // puts q exactly on the supports and constraint rows
    std::function<double(const Vec &f_ext, const Vec &f_int)> f_ref; // what the residual is measured against
    bool trace = false;
    // Large displacements: K0 is the tangent at the last rebuild. The true residuals say how far that holds.
    bool moves = false;

    int size() const { return m_; }
    void forget() { m_ = 0; }
    // Gives the memory of the space back
    void release()
    {
        std::vector<ShortVec>().swap(Z_);
        std::vector<ShortVec>().swap(KZ_);
        std::vector<double>().swap(G0_);
        std::vector<double>().swap(own_);
        std::vector<int>().swap(at_);
        B_.resize(0, 0);
        m_ = cap_ = lay_ = 0;
        n_ = 0;
    }

    // Which fixed dofs, constraint rows and elements the kept directions belong to; others drop them.
    void match(const std::vector<char> &fixed, const std::vector<int> &lock, uint64_t mask_version)
    {
        if (fixed == fixed_ && lock == lock_ && mask_version == mask_) return;
        fixed_ = fixed; lock_ = lock; mask_ = mask_version;
        m_ = 0;
        at_.clear(); // other supports can turn the elimination of ties on or off
    }

    std::function<double()> memory_left; // NlSolveOpts::memory_left

    // From q with f_int, f_ext and the projected residual r there to equilibrium. All of them belong to the q returned.
    // build_first: M does not exist yet or belongs to other supports.
    Result solve(NonlinearProblem &pb, ContactPart &ct, const LinOp &M, bool build_first, double lambda, double tol,
                 Vec &q, Vec &f_int, Vec &f_ext, Vec &r)
    {
        Result out;
        const double t0 = now(), b0 = t_build_;
        ct.keep_smoother(true);
        ct.record_planes(true);
        out.ok = run(pb, ct, M, build_first, lambda, tol, q, f_int, f_ext, r, out);
        ct.record_planes(false);
        ct.keep_smoother(false);
        out.t_precond = t_build_ - b0;
        out.t_krylov = now() - t0 - out.t_precond;
        return out;
    }

private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static double env(const char *name, double v) { const char *e = std::getenv(name); return e && *e ? std::atof(e) : v; }

    int m_ = 0, cap_ = 0, lay_ = 0; // lay_: directions that B_ and own_ have room for
    size_t n_ = 0, nc3_ = 0, n_own_ = 0;
    std::vector<ShortVec> Z_, KZ_; // 16 bit: Z is exactly what it says, KZ only steers the way to the next true residual
    std::vector<double> G0_;  // cap x cap: Z' K0 Z
    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    RowMat B_;                // 3 planes x lay: relative motion of the contact points
    // The displacements of the contact nodes along the directions stand in Z_ already. Only the dofs that are no entry
    // of q (constrained, tied, turned axes) are kept: at_[i] >= 0 is the entry of dof i, -1 - at_[i] else its row in own_.
    std::vector<int> at_;
    std::vector<double> own_; // rows x lay
    std::vector<char> fixed_;
    std::vector<int> lock_;
    uint64_t mask_ = 0;
    double t_build_ = 0.0;

    void reserve(size_t n, size_t nc3)
    {
        if (n == n_ && nc3 == nc3_) return;
        n_ = n; nc3_ = nc3; m_ = 0;
        // Z and KZ take two bytes a dof each, the tables of the contact points about eight a dof there. Read once, when
        // the run begins: the space may take a third of what is free (a second run may go on beside this one, and the solver's
        // own vectors come back), or 0.8 GB where that much is free. When it is full, or has no room for a start, Newton goes on alone.
        const double left = memory_left ? memory_left() : 0.8e9, bytes = env("FS_RC_MEM", std::max(left / 3.0, left >= 0.8e9 ? 0.8e9 : 0.0));
        cap_ = (int)std::clamp(bytes / (4.0 * (double)n + 16.0 * (double)nc3), 0.0, env("FS_RC_CAP", 320.0));
        if (trace) std::fprintf(stderr, "  [RC] %.2f GB free, room for %d directions\n", 1e-9 * left, cap_);
        Z_.assign((size_t)std::max(cap_, 0), {});
        KZ_.assign(Z_.size(), {});
        G0_.assign((size_t)cap_ * (size_t)cap_, 0.0);
        at_ = {};
        own_ = {};
        B_.resize(0, 0);
        lay_ = 0;
    }
    // Room for m directions in the tables of the contact nodes; B_ is empty afterwards when it had to grow.
    void widen(int m)
    {
        if (m <= lay_) return;
        const int w = std::min(cap_, (m + 31) / 32 * 32), had = lay_;
        B_.resize(0, 0);
        std::vector<double> U(n_own_ * (size_t)w);
        for (size_t i = 0; i < n_own_ && had > 0; i++)
            std::copy_n(&own_[i * (size_t)had], had, &U[i * (size_t)w]);
        own_.swap(U);
        lay_ = w;
    }
    // Finds at_: a dof that repeats an entry of a vector of random numbers is that entry.
    void find_entries(const NonlinearProblem &pb, const std::vector<int> &nodes)
    {
        const Model &mod = pb.model();
        Vec q(n_), u;
        uint64_t s = 88172645463325252ULL;
        for (double &x : q) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; x = (double)(s >> 12) * 0x1p-52 - 0.5; }
        pb.linear_nodes(q, u);
        at_.resize(nc3_);
        n_own_ = 0;
        for (size_t i = 0; i < nc3_; i++) {
            const size_t dof = 3 * (size_t)nodes[i / 3] + i % 3;
            const int qn = mod.qn[(size_t)nodes[i / 3]];
            const bool same = qn >= 0 && u[dof] == q[3 * (size_t)qn + i % 3];
            at_[i] = same ? 3 * qn + (int)(i % 3) : -1 - (int)n_own_++;
        }
        own_.assign(n_own_ * (size_t)lay_, 0.0); // no direction is there yet
    }
    // The rows of the contact points in the directions j0 to j1
    void fill_rows(const ContactPart &ct, int j0, int j1)
    {
        constexpr int W = 16;
        std::vector<double> U(nc3_ * (size_t)std::min(W, j1 - j0));
        for (int a = j0; a < j1; a += W) {
            const int b = std::min(j1, a + W), w = b - a;
            auto read = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i0 = lo; i0 < hi; i0 += 512)
                    for (int j = a; j < b; j++) {
                        const ShortVec &z = Z_[(size_t)j];
                        for (std::ptrdiff_t i = i0, i1 = std::min(hi, i0 + 512); i < i1; i++) {
                            const int e = at_[(size_t)i];
                            U[(size_t)i * (size_t)w + (size_t)(j - a)] = e >= 0 ? (double)z.a[(size_t)e] * (double)z.unit[(size_t)(e / ShortVec::L)]
                                                                               : own_[(size_t)(-1 - e) * (size_t)lay_ + (size_t)j];
                        }
                    }
            };
            fsspin::prange((long long)nc3_, read);
            ct.plane_rows(U.data(), w, lay_, a, b, B_.data());
        }
    }

    // h[j] = V[j]' x for j < m
    static void dots(const std::vector<ShortVec> &V, int m, const Vec &x, std::vector<double> &h)
    {
        h.assign((size_t)m, 0.0);
        if (m == 0) return;
        const int T = std::max(1, fsspin::threads());
        const std::ptrdiff_t n = (std::ptrdiff_t)x.size();
        std::vector<std::vector<double>> part((size_t)T);
        auto f = [&](int t) {
            std::vector<double> &s = part[(size_t)t];
            s.assign((size_t)m, 0.0);
            const std::ptrdiff_t nb = (n + ShortVec::L - 1) / ShortVec::L;
            const std::ptrdiff_t hi = std::min(n, nb * (t + 1) / T * ShortVec::L);
            for (std::ptrdiff_t b = nb * t / T * ShortVec::L; b < hi; b += ShortVec::L)
                for (int j = 0; j < m; j++) s[(size_t)j] += V[(size_t)j].dot(x.data(), b, std::min(hi, b + ShortVec::L));
        };
        fsspin::pfor(T, f);
        for (const auto &s : part) for (int j = 0; j < m; j++) h[(size_t)j] += s[(size_t)j];
    }
    // y += s V a
    static void combine(const std::vector<ShortVec> &V, const Eigen::VectorXd &a, double s, Vec &y)
    {
        const int m = (int)a.size();
        if (m == 0) return;
        double *yp = y.data();
        auto f = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t b = lo, e; b < hi; b = e) {
                e = std::min(hi, (b / ShortVec::L + 1) * ShortVec::L);
                int j = 0;
                for (; j + 4 <= m; j += 4) {
                    const double c[4] = {s * a[j], s * a[j + 1], s * a[j + 2], s * a[j + 3]};
                    ShortVec::add4(&V[(size_t)j], c, yp, b, e);
                }
                for (; j < m; j++) V[(size_t)j].add(s * a[j], yp, b, e);
            }
        };
        fsspin::prange((long long)y.size(), f);
    }
    // The rigid motions of every separate body that its supports leave free. Contact, friction and soft springs alone
    // hold these, so the preconditioner, built for one contact state, finds them late.
    static std::vector<Vec> body_motions(const Model &mod, const std::vector<char> &fixed, const std::function<void(Vec &)> &project)
    {
        std::vector<Vec> out;
        const int N = mod.n_nodes, npe = mod.npe;
        if (!mod.slaves.empty() || npe < 4) return out;
        std::vector<int> root((size_t)N, -1); // -1: no element has the node
        auto find = [&](int i) { while (root[(size_t)i] != i) i = root[(size_t)i] = root[(size_t)root[(size_t)i]]; return i; };
        for (int e = 0; e < mod.n_elems; e++) {
            const int *c = &mod.tets[(size_t)npe * (size_t)e];
            for (int k = 0; k < npe; k++) if (root[(size_t)c[k]] < 0) root[(size_t)c[k]] = c[k];
            int a = find(c[0]);
            for (int k = 1; k < npe; k++) {
                const int b = find(c[k]);
                if (b < a) { root[(size_t)a] = b; a = b; } else root[(size_t)b] = a;
            }
        }
        std::vector<int> bodies;
        for (int i = 0; i < N; i++) {
            if (root[(size_t)i] < 0) continue;
            root[(size_t)i] = find(i);
            if (root[(size_t)i] == i) bodies.push_back(i);
        }
        if (bodies.size() > 16) return out;
        Vec u, z, zp;
        for (int b : bodies) {
            double c[3] = {0, 0, 0}, big = 0.0;
            size_t cnt = 0;
            for (int i = 0; i < N; i++)
                if (root[(size_t)i] == b) { cnt++; for (int d = 0; d < 3; d++) c[d] += mod.X[3 * (size_t)i + (size_t)d]; }
            for (double &x : c) x /= (double)cnt;
            for (int i = 0; i < N; i++)
                if (root[(size_t)i] == b)
                    for (int d = 0; d < 3; d++) big = std::max(big, std::fabs(mod.X[3 * (size_t)i + (size_t)d] - c[d]));
            if (!(big > 0.0)) continue;
            // the rigid motion k of the body at node i, on top of zeros in w
            const auto rigid = [&](int k, size_t i, double *w) {
                if (k < 3) { w[k] = 1.0; return; }
                const int a = k - 3, p = (a + 1) % 3, s = (a + 2) % 3;
                w[p] = -(mod.X[3 * i + (size_t)s] - c[s]) / big;
                w[s] = (mod.X[3 * i + (size_t)p] - c[p]) / big;
            };
            for (int k = 0; k < 6; k++) {
                if (!mod.has_transform) { // a support in the way settles it
                    double s2 = 0.0;
                    for (int j = 0; j < mod.nq_nodes; j++) {
                        const size_t i = (size_t)mod.keep[(size_t)j];
                        if (root[i] != b) continue;
                        double w[3] = {0, 0, 0};
                        rigid(k, i, w);
                        for (int d = 0; d < 3; d++) if (fixed[3 * (size_t)j + (size_t)d]) s2 += w[d] * w[d];
                    }
                    if (s2 > 1e-11 * (double)cnt) continue;
                }
                u.assign(3 * (size_t)N, 0.0);
                for (int i = 0; i < N; i++) {
                    if (root[(size_t)i] != b) continue;
                    rigid(k, (size_t)i, &u[3 * (size_t)i]);
                }
                mod.restrict(u, z);
                // Nodes without elements (the end of a spring on a face) follow their row
                for (const auto &row : mod.C) {
                    double s = 0.0, cl = 0.0;
                    int l = -1, n_loose = 0;
                    for (const auto &t : row) {
                        s += t.second * z[(size_t)t.first];
                        if (root[(size_t)mod.keep[(size_t)(t.first / 3)]] < 0 && z[(size_t)t.first] == 0.0) { l = t.first; cl = t.second; n_loose++; }
                    }
                    if (n_loose == 1 && cl != 0.0) z[(size_t)l] = -s / cl;
                }
                zp = z;
                project(zp);
                double d2 = 0.0, z2 = 0.0;
                for (size_t i = 0; i < z.size(); i++) { const double d = zp[i] - z[i]; d2 += d * d; z2 += z[i] * z[i]; }
                if (z2 > 0.0 && d2 <= 1e-12 * z2) out.push_back(zp);
            }
        }
        return out;
    }

    bool run(NonlinearProblem &pb, ContactPart &ct, const LinOp &M, bool build_first, double lambda, double tol,
             Vec &q, Vec &f_int, Vec &f_ext, Vec &r, Result &out)
    {
        const std::vector<int> &nodes = ct.contact_nodes();
        const size_t nc = nodes.size(), n = q.size();
        reserve(n, 3 * nc);
        if (cap_ < 30 || nc == 0) return false;
        if (at_.empty()) find_entries(pb, nodes);
        out.tried = true;
        const double t_start = now();
        if (m_ > std::min(80, cap_ / 2)) m_ = 0; // room for this increment, and small matrices
        int old = m_, dirs0 = 0;   // directions of earlier increments; those made before the space was emptied
        const int refresh_min = (int)env("FS_RC_REFRESH_MIN", 10.0), refresh_free = (int)env("FS_RC_REFRESH_FREE", 3.0);
        const int patience = (int)env("FS_RC_PATIENCE", 60.0);
        const double inner_tol = env("FS_RC_INNER", 0.05);
        const Model &mod = pb.model();

        Vec u, uz, fd, rq, kz, z, rc;              // u: displacements at the last true evaluation
        std::vector<double> h;
        std::vector<uint64_t> st_built, st_last, st;
        Eigen::VectorXd a, g0, g;                  // coordinates; Z' r0; residual inside the space
        Eigen::VectorXd v, t, t_base;              // relative motion of the contact points, their forces, those at a = 0
        Eigen::MatrixXd J;
        fd.assign(3 * (size_t)mod.n_nodes, 0.0);
        double fref = f_ref(f_ext, f_int);
        int np = 0;
        bool held = false;
        double tm = 0, tk = 0, td = 0, te = 0, ts = 0, tl = 0, tr = 0, tb = 0;
        int ne = 0;
        const Eigen::Map<const RowMat> G(G0_.data(), cap_, cap_);

        // Starts anew at q, where r is the true residual.
        auto base = [&]() {
            const double t1 = now();
            if (moves) pb.restore_tangent();
            mod.expand(q, u);
            if (!held && blas::norm(r) <= 1e-4 * fref) held = ct.hold(u);
            np = ct.planes(u);
            if (B_.rows() < 3 * np || B_.cols() != lay_) B_.resize(3 * np, lay_);
            fill_rows(ct, 0, m_);
            v = Eigen::VectorXd::Zero(3 * np);
            t.resize(3 * np);
            ct.plane_force(v.data(), t.data());
            t_base = t;
            a = Eigen::VectorXd::Zero(m_);
            dots(Z_, m_, r, h);
            g0 = Eigen::Map<Eigen::VectorXd>(h.data(), m_);
            g = g0;
            tb += now() - t1;
        };
        // Contact force at x and the residual inside the space
        auto eval = [&](const Eigen::VectorXd &x, Eigen::VectorXd &res) {
            const double t1 = now();
            const int m = m_;
            v.noalias() = B_.topLeftCorner(3 * np, m) * x;
            ct.plane_force(v.data(), t.data());
            res = g0;
            res.noalias() -= G.topLeftCorner(m, m) * x;
            res.noalias() -= B_.topLeftCorner(3 * np, m).transpose() * (t - t_base);
            te += now() - t1;
            ne++;
        };
        auto step = [&](bool secant, Eigen::VectorXd &da) {
            const int m = m_;
            double t1 = now();
            J = G.topLeftCorner(m, m);
            ct.plane_tangent(B_.data(), lay_, m, J.data(), secant);
            const double shift = 1e-13 * J.diagonal().cwiseAbs().maxCoeff();
            for (int j = 0; j < m; j++) J(j, j) += shift;
            ts += now() - t1;
            t1 = now();
            da = J.partialPivLu().solve(g);
            tl += now() - t1;
        };
        // Newton inside the space down to gtol, from a with its residual g
        auto newton = [&](double gtol) {
            double gn = g.norm();
            Eigen::VectorXd at, gt, da, best;
            for (int it = 0; it < 12 && gn > gtol; it++) {
                step(false, da);
                if (!da.allFinite()) return false;
                out.inner++;
                double al = 1.0, bn = 1e300, bal = 0.0;
                for (int ls = 0; ls < 7; ls++, al *= 0.5) {
                    at = a + al * da;
                    eval(at, gt);
                    const double tn = gt.norm();
                    if (tn < bn) { bn = tn; bal = al; best = gt; }
                    if (tn <= (1.0 - 0.1 * al) * gn) break;
                    if (ls >= 2 && tn > bn && bn < gn) break; // growing again
                }
                if (!(bn < gn)) { eval(a, g); return false; }
                a += bal * da;
                if (al != bal) eval(a, g); else g = best;
                const bool slow = bn > 0.95 * gn;
                gn = bn;
                if (slow) return false;
            }
            return true;
        };
        // Newton, and where points between stick and slip jam its line search: whole steps with friction as force over
        // slip, which settle the state, then Newton again. Keeps the best point.
        int jams = 0;
        auto inner = [&](double gtol) {
            eval(a, g);
            if (newton(gtol)) return true;
            Eigen::VectorXd ab = a, da;
            double gb = g.norm();
            jams++;
            for (int round = 0; round < 3; round++) {
                for (int it = 0; it < 6 && g.norm() > gtol; it++) {
                    step(true, da);
                    if (!da.allFinite()) break;
                    a += da;
                    eval(a, g);
                    out.inner++;
                }
                const bool ok = newton(gtol);
                const double gn = g.norm();
                if (gn < gb) { gb = gn; ab = a; }
                if (ok) return true;
            }
            a = ab;
            eval(a, g);
            return false;
        };
        // The residual of the whole model at a
        auto residual = [&]() {
            const double t1 = now();
            t = t_base - t;
            ct.plane_scatter(t.data(), fd);
            t = t_base - t;
            pb.gather_forces(fd, rq);
            blas::axpy(1.0, r, rq);
            combine(KZ_, a, -1.0, rq);
            project(rq);
            rc.swap(rq);
            tr += now() - t1;
        };
        // Moves q by Z a and measures the true residual there
        auto rebase = [&]() {
            combine(Z_, a, 1.0, q);
            settle(q);
            if (!pb.eval_residual(q, lambda, f_int, f_ext)) return false;
            const double *e = f_ext.data(), *i0 = f_int.data();
            double *rp = r.data();
            auto sub = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) rp[i] = e[i] - i0[i]; };
            fsspin::prange((long long)n, sub);
            project(r);
            fref = f_ref(f_ext, f_int);
            out.rebases++;
            return true;
        };
        auto state_change = [&](const std::vector<uint64_t> &x, const std::vector<uint64_t> &y) {
            size_t i = 0, j = 0, c = 0;
            while (i < x.size() && j < y.size()) {
                if (x[i] == y[j]) { i++; j++; }
                else { c++; if (x[i] < y[j]) i++; else j++; }
            }
            return c + (x.size() - i) + (y.size() - j);
        };

        // z joins the space: its product with K0 and the motion it gives the contact points
        auto add = [&](double sc) {
            widen(m_ + 1);
            Z_[(size_t)m_].pack(z.data(), (std::ptrdiff_t)n, sc, true);
            double t1 = now();
            pb.apply_linear_part(z, kz, uz);
            project(kz);
            tk += now() - t1;
            KZ_[(size_t)m_].pack(kz.data(), (std::ptrdiff_t)n, 1.0, false);
            m_++;
            out.directions++;
            t1 = now();
            dots(Z_, m_, kz, h);
            td += now() - t1;
            for (int j = 0; j < m_; j++)
                G0_[(size_t)j * (size_t)cap_ + (size_t)(m_ - 1)] = G0_[(size_t)(m_ - 1) * (size_t)cap_ + (size_t)j] = h[(size_t)j];
            for (size_t i = 0; i < 3 * nc && n_own_ > 0; i++)
                if (at_[i] < 0) own_[(size_t)(-1 - at_[i]) * (size_t)lay_ + (size_t)(m_ - 1)] = uz[3 * (size_t)nodes[i / 3] + i % 3];
        };
        // Another K0: the products of the directions kept
        auto renew_products = [&]() {
            for (int j = 0; j < m_; j++) {
                z.assign(n, 0.0);
                double *zp = z.data();
                auto unpack = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t b = lo; b < hi; b++)
                        Z_[(size_t)j].add(1.0, zp, b * ShortVec::L, std::min((std::ptrdiff_t)n, (b + 1) * ShortVec::L));
                };
                fsspin::prange(((long long)n + ShortVec::L - 1) / ShortVec::L, unpack);
                pb.apply_linear_part(z, kz, uz);
                project(kz);
                KZ_[(size_t)j].pack(kz.data(), (std::ptrdiff_t)n, 1.0, false);
                dots(Z_, j + 1, kz, h);
                for (int i = 0; i <= j; i++)
                    G0_[(size_t)i * (size_t)cap_ + (size_t)j] = G0_[(size_t)j * (size_t)cap_ + (size_t)i] = h[(size_t)i];
            }
        };
        auto build_at_q = [&]() { // the preconditioner for the contact state at q
            const double t1 = now();
            ct.keep_smoother(false);
            rebuild(q);
            ct.keep_smoother(true);
            t_build_ += now() - t1;
            if (moves) renew_products();
        };
        // First the bodies move as a whole to where contact, friction and springs hold them, then the preconditioner
        // is built for the contact state there.
        if (m_ == 0 && env("FS_RC_BODIES", 1.0) != 0.0) {
            const double t1 = now();
            const std::vector<Vec> modes = body_motions(mod, fixed_, project);
            if (modes.size() + 30 > (size_t)cap_) { out.tried = false; return false; } // no room for a start: Newton goes on alone
            const double sc = 1.0 / std::sqrt(std::max(pb.mean_diag(), 1e-300) * (double)n);
            for (const Vec &v0 : modes) { z = v0; add(sc); }
            const Vec q_in = q, r_in = r, fi_in = f_int, fe_in = f_ext;
            const double r_was = blas::norm(r);
            double had0 = 0.0;
            for (int pass = 0; pass < 3 && m_ > 0; pass++) {
                base();
                if (pass == 0) had0 = g0.norm();
                else if (g0.norm() <= 1e-5 * had0) break;
                inner(1e-6 * std::max(g0.norm(), 1e-300));
                const double left = g.norm(), had = g0.norm();
                if (trace) std::fprintf(stderr, "  [RC] bodies: %d motions, pass %d, |Z'r| %.3e -> %.3e, |r|=%.3e of %.3e\n", m_, pass, had, left, blas::norm(r) / fref, r_was / fref);
                if (!(left < 0.9 * had) || !rebase()) break;
            }
            // Bodies pushed apart or far off: from where it was
            const double rb = blas::norm(r);
            if (m_ > 0 && !(std::isfinite(rb) && rb <= 10.0 * std::max(r_was, fref))) {
                q = q_in; r = r_in; f_int = fi_in; f_ext = fe_in;
                if (!pb.eval_residual(q, lambda, f_int, f_ext)) return false;
            }
            tb += now() - t1;
        }
        if (build_first) build_at_q();
        base();
        ct.plane_state(st_built);
        st_last = st_built;
        double rn = blas::norm(r), rn0 = rn, rn_built = rn, rn_base = rn, drop = env("FS_RC_DROP", 0.02);
        std::vector<double> hist;
        int since = 0, builds = 0;
        int since_last = 0;       // directions between the last two set-ups of the preconditioner
        double rn_last = rn;      // the residual at the one before the last
        double en = 0.0;
        bool stuck = false;
        double rn_best = 1e300; // of the true residuals
        int idle = 0;           // rebases since it was halved
        bool lost = false;      // the residual rc is rounding of KZ, no longer what the space leaves over
        if (m_ > 0) {
            stuck = !inner(1e-3 * std::max(g0.norm(), 1e-300));
            residual();
            rn = blas::norm(rc);
        } else rc = r;
        // A start that needs more costs about what it saves, and one that fails has cost that for nothing
        const int max_new = (int)env("FS_RC_MAXDIR", moves ? 160.0 : 300.0);
        auto room = [&]() { return (double)std::min(max_new - (out.directions - dirs0), cap_ - (old > 0 ? 0 : m_)); };
        std::vector<std::pair<int, double>> truth; // directions so far, and the smallest true residual up to there
        auto report = [&](const char *why) {
            if (trace) std::fprintf(stderr, "  [RC] ends: %s\n", why);
            if (trace)
                std::fprintf(stderr, "  [RC] ms: M=%.1f K=%.1f dots=%.1f eval=%.1f (%d) S=%.1f LU=%.1f res=%.1f base=%.1f all=%.1f; %d dirs, "
                             "%d inner, %d jams\n", 1e3 * tm, 1e3 * tk, 1e3 * td, 1e3 * te, ne, 1e3 * ts, 1e3 * tl, 1e3 * tr, 1e3 * tb,
                             1e3 * (now() - t_start), out.directions, out.inner, jams);
        };
        for (;;) {
            if (!std::isfinite(rn)) return false;
            if (lost || rn <= std::max(0.4 * tol * fref, drop * rn_base)) {
                const double expected = rn;
                if (!rebase()) return false;
                rn = blas::norm(r);
                out.rel_r = rn / fref;
                if (trace) std::fprintf(stderr, "  [RC] rebase %d: dirs=%d rel=%.3e, expected %.3e%s\n", out.rebases, m_, out.rel_r, expected / fref, lost ? ", lost in rounding" : "");
                lost = false;
                hist.clear(); // other planes, another residual: no rate across them
                if (rn <= 0.9 * tol * fref) { report("solved"); return true; }
                // Planes that jump to and fro bring nothing however often they are set up
                if (rn < 0.5 * rn_best) { rn_best = rn; idle = 0; }
                else idle++;
                // A start whose true residuals fall too slowly to arrive in the directions left
                if (moves) {
                    const int d = out.directions - dirs0;
                    double was = 0.0;
                    for (const auto &[at, best] : truth) if (d - at >= 40) was = best;
                    truth.emplace_back(d, truth.empty() ? rn : std::min(rn, truth.back().second));
                    if (was > 0.0) {
                        const double rate = std::log(truth.back().second / was) / 40.0;
                        if (!(rate < 0.0) || std::log(0.9 * tol * fref / rn) / rate > max_new - d) { report("too slow"); return false; }
                    }
                }
                if (idle >= 4 || out.rebases > 25) { report("new planes bring nothing"); return false; }
                // The next planes last down to about where these did
                drop = std::clamp(2.0 * rn / rn_base, 1e-3, 0.1);
                base();
                rn_base = rn;
                // The planes have moved: the kept directions first
                stuck = !inner(std::max(0.05 * g0.norm(), 1e-300));
                residual();
                rn = blas::norm(rc);
                if (rn <= 0.4 * tol * fref) continue;
            }
            ct.plane_state(st);
            const size_t moved = state_change(st, st_last), off = state_change(st, st_built);
            st_last = st;
            if (trace)
                std::fprintf(stderr, "  [RC] dirs=%d rel=%.3e inner=%d active=%d moved=%d off=%d%s t=%.1fms\n", m_, rn / fref,
                             out.inner, (int)st.size(), (int)moved, (int)off, stuck ? " stuck" : "", 1e3 * (now() - t_start));
            // A preconditioner for the contact state found meanwhile, when it pays for its own set-up
            if (since >= refresh_min && off > 0 && moved <= std::max<size_t>(4, st.size() / 20)) {
                const double rate = std::log(rn / rn_built) / since;
                const double left = rate < 0.0 ? std::log(0.4 * tol * fref / rn) / rate : 1e9;
                // The first ones are free, contact is still looking for its state. Many contact points take longer: go on as
                // long as the last one brought the residual down and, after a while, the last two lead there in time.
                bool pays = builds < refresh_free || rate < 0.0;
                if (builds >= refresh_free && pays && out.directions - dirs0 >= patience) {
                    const double both = std::log(rn / rn_last) / (since + since_last);
                    pays = both < 0.0 && std::log(0.4 * tol * fref / rn) / both <= room();
                }
                if (pays && left > env("FS_RC_REFRESH_LEFT", 20.0)) {
                    if (!rebase()) return false;
                    build_at_q();
                    base();
                    rc = r;
                    rn = rn_base = blas::norm(r);
                    ct.plane_state(st_built);
                    rn_last = rn_built;
                    since_last = since;
                    rn_built = rn;
                    since = 0;
                    hist.clear();
                    builds++;
                }
            }
            hist.push_back(rn);
            bool hopeless = false;
            // The motion a soft spring alone holds takes its time to be found, then the residual falls fast: be patient
            // The residual goes up and down on the way, so the best of the last W counts against the best of the W before.
            const std::ptrdiff_t W = 20;
            if (since >= patience && (std::ptrdiff_t)hist.size() >= 2 * W) {
                const double rate = std::log(*std::min_element(hist.end() - W, hist.end()) /
                                             *std::min_element(hist.end() - 2 * W, hist.end() - W)) / (double)W;
                hopeless = !(rate < 0.0) || std::log(0.4 * tol * fref / rn) / rate > room(); // it would not get there
            }
            if (m_ >= cap_ && old > 0 && !hopeless) { // full of directions of earlier increments: anew from here
                if (rn < rn_base && !rebase()) return false;
                if (trace) std::fprintf(stderr, "  [RC] space full: %d directions dropped\n", m_);
                old = m_ = 0;
                dirs0 = out.directions;
                base();
                rc = r;
                rn = rn_base = rn_built = rn_last = blas::norm(r);
                since_last = 0;
                hist.assign(1, rn);
                since = 0;
            }
            if (m_ >= cap_ || out.directions - dirs0 >= max_new || hopeless) {
                report(hopeless ? "too slow" : "out of directions");
                if (rn < rn0) rebase(); // hand the better start on
                return false;
            }
            double t1 = now();
            if (progress) progress(rn / fref, 0.4 * tol);
            M.apply(rc, z);
            project(z);
            tm += now() - t1;
            const double zr = blas::dot(z, rc);
            if (!std::isfinite(zr) || zr == 0.0) return false;
            en = std::sqrt(std::fabs(zr));
            const double sc = 1.0 / en;
            add(sc);
            since++;
            const bool wider = B_.cols() != lay_;
            if (wider) B_.resize(3 * np, lay_);
            fill_rows(ct, wider ? 0 : m_ - 1, m_);
            a.conservativeResize(m_);
            a[m_ - 1] = 0.0;
            g0.conservativeResize(m_);
            g0[m_ - 1] = blas::dot(z, r);
            // Along z the residual is zr / en, and the space, which knows the products with K0 in full, must say the same.
            // KZ is kept in 16 bit: after long ways that nearly cancel its rounding outgrows what is left of rc, z is then a
            // direction the space has already, and so would be all that follow. A new true residual ends that.
            {
                double s = g0[m_ - 1];
                for (int j = 0; j < m_ - 1; j++) s -= G(m_ - 1, j) * a[j];
                for (int i = 0; i < 3 * np; i++) s -= B_(i, m_ - 1) * (t[i] - t_base[i]);
                lost = std::fabs(s - zr * sc) > 0.5 * en;
            }
            stuck = !inner(inner_tol * en);
            residual();
            rn = blas::norm(rc);
        }
    }
};

} // namespace fs
