// Implicit time integration of the general solver (see nl_dynamic.hpp)
#include "nl_dynamic.hpp"
#include "elastic.hpp"
#include "modal_kernel.h"
#include "nl_solid.hpp"

#include <map>
#include <type_traits>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace fs {
namespace {

template <class F> void vfor(size_t n, const F &f)
{
    auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) f((size_t)i); };
    if (n >= 8192 && fsspin::threads() > 1) fsspin::prange((long long)n, part);
    else part(0, (std::ptrdiff_t)n);
}

// Mass matrix of an element, 10 x 10, with exact integrals. The rule with four points of the *FREQUENCY steps leaves
// some displacements without mass: with a short time step, where the mass is nearly all of the tangent, the equations
// would be close to singular. The volume factor is taken linear between the four Gauss points (constant with straight edges).
void element_mass(const double *wdet, double rho, double *m10)
{
    static const std::vector<double> tab = [] { // 4 x 100: integral of N_a N_b times the linear function of Gauss point g
        std::vector<double> t(400, 0.0);
        // Gauss-Legendre with 4 points in each direction of the cube that collapses to the element: exact to degree 5
        const double x4[4] = {-0.86113631159405257522, -0.33998104358485626480, 0.33998104358485626480, 0.86113631159405257522};
        const double w4[4] = {0.34785484513745385737, 0.65214515486254614263, 0.65214515486254614263, 0.34785484513745385737};
        const int ei[6] = {0, 1, 2, 0, 1, 2}, ej[6] = {1, 2, 0, 3, 3, 3};
        for (int i = 0; i < 64; i++) {
            const double r = 0.5 + 0.5 * x4[i / 16], s = 0.5 + 0.5 * x4[i / 4 % 4], q = 0.5 + 0.5 * x4[i % 4];
            // weights add up to 1/6, the volume the four weights in wdet stand for
            const double w = 0.125 * w4[i / 16] * w4[i / 4 % 4] * w4[i % 4] * (1 - r) * (1 - r) * (1 - s);
            const double L[4] = {(1 - r) * (1 - s) * (1 - q), r, (1 - r) * s, (1 - r) * (1 - s) * q};
            double N[10];
            for (int a = 0; a < 4; a++) N[a] = L[a] * (2 * L[a] - 1);
            for (int a = 0; a < 6; a++) N[4 + a] = 4 * L[ei[a]] * L[ej[a]];
            for (int g = 0; g < 4; g++) {
                const double h = 24.0 * w * (L[g] - FS_GB) / (FS_GA - FS_GB); // 1 at point g, 0 at the others; / (1/24)
                for (int a = 0; a < 10; a++)
                    for (int b = 0; b < 10; b++) t[(size_t)(100 * g + 10 * a + b)] += h * N[a] * N[b];
            }
        }
        return t;
    }();
    for (int k = 0; k < 100; k++) {
        double v = 0.0;
        for (int g = 0; g < 4; g++) v += wdet[g] * tab[(size_t)(100 * g + k)];
        m10[k] = rho * v;
    }
}

double norm2(const Vec &x)
{
    double s = 0.0;
    for (double v : x) s += v * v;
    return std::sqrt(s);
}

} // namespace

void nodal_strain(const Model &m, const Vec &u, bool nlgeom, Vec &E)
{
    double dN[120];
    fs_tet10_ref_grads4(dN);
    gp::to_nodes(m, 6, E, [&](int e, double *v) {
        for (int g = 0; g < 4; g++) {
            double G[30], H[9], F[9], *x = v + 6 * g;
            double ji[36], wd[4], xe[30];
            const double *jp = m.jinv.empty() ? ji : &m.jinv[36 * (size_t)e];
            if (m.jinv.empty()) {
                for (int a = 0; a < 10; a++)
                    for (int i = 0; i < 3; i++) xe[3 * a + i] = m.X[3 * (size_t)m.tets[10 * (size_t)e + a] + i];
                fs_tet10_geom_t(dN, xe, ji, wd);
            }
            gp::grads(dN + 30 * g, jp + 9 * g, G);
            gp::disp_grad(G, &m.tets[10 * (size_t)e], u.data(), 3, H);
            for (int k = 0; k < 9; k++) F[k] = (nlgeom ? 0.5 * H[k] : 0.0) + (k % 4 == 0); // E = sym((I + H/2)' H)
            gp::green_change(F, H, x);
            for (int k = 3; k < 6; k++) x[k] *= 0.5;
        }
        return true;
    });
}

DynamicsContributor::DynamicsContributor(const Model &m, const NlSolidProblem &p, double shift) : m_(m), p_(p), shift_(shift)
{
    fs_tet10_ref_grads4(dN_);
    const size_t nn = (size_t)m.n_nodes, n3 = 3 * nn;
    for (Vec *x : {&u_, &v_, &a_, &G_, &ut_}) x->assign(n3, 0.0);

    // Node pattern: the nodes that share an element
    std::vector<int> ep(nn + 1, 0), el(10 * (size_t)m.n_elems);
    for (int k : m.tets) ep[(size_t)k + 1]++;
    for (size_t k = 0; k < nn; k++) ep[k + 1] += ep[k];
    {
        std::vector<int> at(ep.begin(), ep.end() - 1);
        for (int e = 0; e < m.n_elems; e++)
            for (int a = 0; a < 10; a++) el[(size_t)at[(size_t)m.tets[10 * (size_t)e + a]]++] = 10 * e + a;
    }
    const int nt = std::max(1, m.n_nodes < 2000 ? 1 : fsspin::threads());
    rows_.assign((size_t)nt + 1, m.n_nodes);
    rows_[0] = 0;
    for (int k = 0, t = 1; k < m.n_nodes; k++)
        while (t < nt && ep[(size_t)k + 1] >= (long long)ep[nn] * t / nt) rows_[(size_t)t++] = k + 1;
    std::vector<std::vector<int>> cols((size_t)nt);
    ptr_.assign(nn + 1, 0);
    auto pattern = [&](int t) {
        std::vector<int> mark(nn, -1), r;
        for (int k = rows_[(size_t)t]; k < rows_[(size_t)t + 1]; k++) {
            r.clear();
            for (int i = ep[(size_t)k]; i < ep[(size_t)k + 1]; i++) {
                const int *c = &m.tets[10 * (size_t)(el[(size_t)i] / 10)];
                for (int b = 0; b < 10; b++)
                    if (mark[(size_t)c[b]] != k) { mark[(size_t)c[b]] = k; r.push_back(c[b]); }
            }
            std::sort(r.begin(), r.end());
            ptr_[(size_t)k + 1] = (int)r.size();
            cols[(size_t)t].insert(cols[(size_t)t].end(), r.begin(), r.end());
        }
    };
    fsspin::pfor(nt, pattern);
    for (size_t k = 0; k < nn; k++) ptr_[k + 1] += ptr_[k];
    col_.reserve((size_t)ptr_[nn]);
    for (auto &c : cols) { col_.insert(col_.end(), c.begin(), c.end()); std::vector<int>().swap(c); }

    bool any_alpha = false;
    for (const auto &mp : m.materials) any_alpha = any_alpha || (shift_ == 0.0 && mp.damp_alpha != 0.0);
    mass_.assign(col_.size(), 0.0f);
    if (any_alpha) amass_.assign(col_.size(), 0.0f);
    auto values = [&](int t) {
        double m10[100];
        std::vector<double> sum, asum; // of one row
        for (int k = rows_[(size_t)t]; k < rows_[(size_t)t + 1]; k++) {
            const int *b0 = col_.data() + ptr_[(size_t)k], *b1 = col_.data() + ptr_[(size_t)k + 1];
            sum.assign((size_t)(b1 - b0), 0.0);
            asum.assign((size_t)(b1 - b0), 0.0);
            for (int i = ep[(size_t)k]; i < ep[(size_t)k + 1]; i++) {
                const int e = el[(size_t)i] / 10, a = el[(size_t)i] % 10, *c = &m.tets[10 * (size_t)e];
                if (shift_ > 0.0) fs_tet10_me10(&m.wdet[4 * (size_t)e], m.elem_rho(e), m10); // the mass of the modes
                else element_mass(&m.wdet[4 * (size_t)e], m.elem_rho(e), m10);
                const double al = m.materials[(size_t)gp::mat_of(m, e)].damp_alpha;
                for (int b = 0; b < 10; b++) {
                    const size_t j = (size_t)(std::lower_bound(b0, b1, c[b]) - b0);
                    sum[j] += m10[10 * a + b];
                    asum[j] += al * m10[10 * a + b];
                }
            }
            for (size_t j = 0; j < sum.size(); j++) {
                mass_[(size_t)ptr_[(size_t)k] + j] = (float)sum[j];
                if (any_alpha) amass_[(size_t)ptr_[(size_t)k] + j] = (float)asum[j];
            }
        }
    };
    fsspin::pfor(nt, values);

    // beta x elastic stiffness of the elements with a stiffness-proportional damping
    std::map<std::pair<int, int>, int> shared;
    for (int e = 0; e < m.n_elems; e++) {
        const int mi = gp::mat_of(m, e), oi = m.elem_orient.empty() ? -1 : m.elem_orient[(size_t)e];
        const auto &mp = m.materials[(size_t)mi];
        if (shift_ > 0.0 || mp.damp_beta == 0.0) continue;
        els_.push_back(e);
        const bool own = mp.elastic.size() > 1 || (oi >= 0 && m.orientations[(size_t)oi].cylindrical);
        for (int g = 0; g < 4; g++) {
            const int next = (int)(tab_.size() / 21);
            const int k = own ? next : shared.emplace(std::make_pair(mi, oi), next).first->second;
            row_.push_back(k);
            if (k != next) continue;
            double C[36];
            global_stiffness(m, e, g, p.temperature_at(4 * (size_t)e + (size_t)g, 0.0), C);
            for (int r = 0; r < 6; r++)
                for (int c = r; c < 6; c++) tab_.push_back((float)(mp.damp_beta * C[6 * r + c]));
        }
    }
    if (!els_.empty()) loop_.build(m, els_);
}

void DynamicsContributor::begin_step(int step_idx, bool nlgeom, const std::vector<char> & /*step_fixed*/)
{
    const bool was = active_;
    active_ = step_idx >= 0 && step_idx < (int)m_.step_data.size() && m_.step_data[(size_t)step_idx].dynamic;
    nlgeom_ = nlgeom;
    if (step_idx == 0) std::fill(u_.begin(), u_.end(), 0.0);
    if (!active_ || !was) { // a static step brings the part to rest
        std::fill(v_.begin(), v_.end(), 0.0);
        std::fill(a_.begin(), a_.end(), 0.0);
    }
    scale_ = 0.0;
    if (active_ && nlgeom_ && !els_.empty()) F_.resize(36 * els_.size());
    shifted_ = shift_ > 0.0 && step_idx >= 0 && step_idx < (int)m_.step_data.size() && m_.step_data[(size_t)step_idx].is_frequency;
    if (shifted_) {
        ca_ = shift_;
        alpha_ = cv_ = 0.0;
    }
}

void DynamicsContributor::begin_increment(double dt, bool start)
{
    if (!active_) return;
    start_ = start;
    dt_ = dt;
    const HhtRule r(dt, start);
    alpha_ = r.alpha; beta_ = r.beta; gamma_ = r.gamma; ca_ = r.ca; cv_ = r.cv;
    done_ = false;
}

template <class T> void DynamicsContributor::mass(double wm, double wa, const T *x, T *y, int stride) const
{
    // The factor of a single matrix goes on the sum of a row, not on every entry: this loop is a good part of each iteration
    const bool both = !amass_.empty() && wa != 0.0 && wm != 0.0, only_a = !both && wm == 0.0;
    if (only_a && amass_.empty()) return;
    const float *val = only_a ? amass_.data() : mass_.data(), *more = both ? amass_.data() : nullptr;
    const T f = (T)(only_a ? wa : wm), g = both ? (T)(wa / wm) : (T)0;
    auto part = [&](int t) {
        const size_t st = (size_t)stride;
        for (int k = rows_[(size_t)t]; k < rows_[(size_t)t + 1]; k++) {
            const int j0 = ptr_[(size_t)k], j1 = ptr_[(size_t)k + 1];
            T *q = y + st * (size_t)k;
            T s[4] = {0, 0, 0, 0};
            int j = j0;
#ifdef __AVX2__
            if constexpr (std::is_same_v<T, float>) if (stride == 4 && !more) {
                __m128 a0 = _mm_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                auto at = [&](int i) { return _mm_loadu_ps(x + 4 * (size_t)col_[(size_t)i]); };
                for (; j + 3 < j1; j += 4) {
                    a0 = _mm_fmadd_ps(_mm_broadcast_ss(val + j), at(j), a0);
                    a1 = _mm_fmadd_ps(_mm_broadcast_ss(val + j + 1), at(j + 1), a1);
                    a2 = _mm_fmadd_ps(_mm_broadcast_ss(val + j + 2), at(j + 2), a2);
                    a3 = _mm_fmadd_ps(_mm_broadcast_ss(val + j + 3), at(j + 3), a3);
                }
                for (; j < j1; j++) a0 = _mm_fmadd_ps(_mm_broadcast_ss(val + j), at(j), a0);
                _mm_storeu_ps(s, _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
            }
#endif
            if (more) {
                for (; j < j1; j++) {
                    const T *p = x + st * (size_t)col_[(size_t)j], v = (T)val[j] + g * (T)more[j];
                    s[0] += v * p[0]; s[1] += v * p[1]; s[2] += v * p[2];
                }
            } else {
                for (; j < j1; j++) {
                    const T *p = x + st * (size_t)col_[(size_t)j], v = (T)val[j];
                    s[0] += v * p[0]; s[1] += v * p[1]; s[2] += v * p[2];
                }
            }
            q[0] += f * s[0]; q[1] += f * s[1]; q[2] += f * s[2];
        }
    };
    fsspin::pfor((int)rows_.size() - 1, part);
}

bool DynamicsContributor::eval_force(const Vec &u_nodes, double /*load_factor*/, Vec &f_int_nodes, Vec & /*f_ext_nodes*/)
{
    if (!active_) { // the state a *DYNAMIC step after this one starts from
        ut_ = u_nodes;
        return true;
    }
    double wa = 1.0 / (1.0 + alpha_), wg = -alpha_ / (1.0 + alpha_);
    const double *a = a_.data(), *v = v_.data();
    NoInitVec<double> at, vt; // of the trial state; vt only where there is damping
    if (plain_) {
        wa = 1.0; wg = 0.0;
    } else {
        const bool damped = !amass_.empty() || !els_.empty();
        at.resize(u_nodes.size());
        if (damped) vt.resize(u_nodes.size());
        vfor(u_nodes.size(), [&](size_t i) {
            ut_[i] = u_nodes[i];
            at[i] = accel(i, u_nodes[i]);
            if (damped) vt[i] = speed(i, u_nodes[i], at[i]);
        });
        a = at.data(); v = damped ? vt.data() : nullptr;
    }
    double *f = f_int_nodes.data();
    auto part = [&](int t) {
        for (int k = rows_[(size_t)t]; k < rows_[(size_t)t + 1]; k++) {
            double s[3] = {0, 0, 0};
            for (int j = ptr_[(size_t)k]; j < ptr_[(size_t)k + 1]; j++) {
                const size_t c = 3 * (size_t)col_[(size_t)j];
                const double wm = wa * mass_[(size_t)j], wv = amass_.empty() ? 0.0 : amass_[(size_t)j];
                for (int i = 0; i < 3; i++) s[i] += wm * a[c + (size_t)i];
                if (!amass_.empty()) for (int i = 0; i < 3; i++) s[i] += wv * v[c + (size_t)i];
            }
            for (int i = 0; i < 3; i++) f[3 * (size_t)k + (size_t)i] += s[i] + wg * G_[3 * (size_t)k + (size_t)i];
        }
    };
    fsspin::pfor((int)rows_.size() - 1, part);
    if (!els_.empty()) damp_force(u_nodes.data(), v, 1.0, f);
    return true;
}

// Viscous stress beta C : (rate of the Green strain); with small strain that is beta K v.
void DynamicsContributor::damp_force(const double *u, const double *v, double w, double *f) const
{
    loop_.each([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        double fe[30] = {0};
        for (int g = 0; g < 4; g++) {
            double G[30], L[9], F[9], de[6], s[6];
            gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
            gp::disp_grad(G, c, v, 3, L);
            if (nlgeom_) {
                gp::disp_grad(G, c, u, 3, F);
                F[0] += 1.0; F[4] += 1.0; F[8] += 1.0;
                gp::green_change(F, L, de);
            } else {
                gp::small_strain(L, de);
            }
            gp::mul_sym(&tab_[21 * (size_t)row_[4 * (size_t)i + (size_t)g]], de, s);
            const double wd = w * m_.wdet[4 * (size_t)e + (size_t)g];
            if (nlgeom_) {
                double P[9] = {0};
                gp::add_AS(F, s, P);
                gp::add_force_P(G, wd, P, fe);
            } else {
                gp::add_force(G, wd, s, fe);
            }
        }
        gp::scatter(c, lo, hi, fe, 3, f);
    });
}

void DynamicsContributor::update_tangent(const Vec &u_nodes, double /*load_factor*/)
{
    if (!active_ || !nlgeom_ || els_.empty()) return;
    loop_.each([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        if (c[0] < lo || c[0] >= hi) return; // one thread writes the element's Gauss points
        for (int g = 0; g < 4; g++) {
            double G[30], F[9];
            gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
            gp::disp_grad(G, c, u_nodes.data(), 3, F);
            for (int k = 0; k < 9; k++) F_[36 * (size_t)i + 9 * (size_t)g + (size_t)k] = (float)(F[k] + (k % 4 == 0));
        }
    });
}

// The change of the viscous stress with the strain rate; its change with F itself is of the order of dt and left out.
template <class T> void DynamicsContributor::damp_tangent(const T *x, T *y, int stride) const
{
    const T cv = (T)cv_;
    loop_.each([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        T fe[30] = {0};
        for (int g = 0; g < 4; g++) {
            T G[30], H[9], F[9], de[6], s[6];
            gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
            gp::disp_grad(G, c, x, stride, H);
            if (nlgeom_) {
                for (int k = 0; k < 9; k++) F[k] = (T)F_[36 * (size_t)i + 9 * (size_t)g + (size_t)k];
                gp::green_change(F, H, de);
            } else {
                gp::small_strain(H, de);
            }
            gp::mul_sym(&tab_[21 * (size_t)row_[4 * (size_t)i + (size_t)g]], de, s);
            const T wd = cv * (T)m_.wdet[4 * (size_t)e + (size_t)g];
            if (nlgeom_) {
                T P[9] = {0};
                gp::add_AS(F, s, P);
                gp::add_force_P(G, wd, P, fe);
            } else {
                gp::add_force(G, wd, s, fe);
            }
        }
        gp::scatter(c, lo, hi, fe, stride, y);
    });
}

void DynamicsContributor::apply_tangent(const Vec & /*u_nodes*/, double /*load_factor*/, const Vec &du_nodes, Vec &y_nodes) const
{
    if ((!active_ && !shifted_) || skip_) return;
    const double *x = du_nodes.data();
    double *y = y_nodes.data();
    mass(mass_share(), cv_, x, y, 3);
    if (!els_.empty()) damp_tangent(x, y, 3);
}

bool DynamicsContributor::apply_tangent_f32_4(const float *u4, float *f4) const
{
    if (!active_ && !shifted_) return true;
    mass(mass_share(), cv_, u4, f4, 4);
    if (!els_.empty()) damp_tangent(u4, f4, 4);
    return true;
}

void DynamicsContributor::add_diag3(const Vec & /*u_nodes*/, double /*load_factor*/, Vec &diag3_nodes) const
{
    if (!active_ && !shifted_) return;
    for (int k = 0; k < m_.n_nodes; k++) {
        const int j = (int)(std::lower_bound(col_.begin() + ptr_[(size_t)k], col_.begin() + ptr_[(size_t)k + 1], k) - col_.begin());
        if (j == ptr_[(size_t)k + 1] || col_[(size_t)j] != k) continue;
        const double v = mass_share() * mass_[(size_t)j] + (amass_.empty() ? 0.0 : cv_ * amass_[(size_t)j]);
        for (int i = 0; i < 3; i++) diag3_nodes[6 * (size_t)k + (size_t)i] += v;
    }
    if (els_.empty()) return;
    loop_.each([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        for (int g = 0; g < 4; g++) {
            double G[30], F[9];
            gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
            if (nlgeom_) for (int k = 0; k < 9; k++) F[k] = (double)F_[36 * (size_t)i + 9 * (size_t)g + (size_t)k];
            for (int a = 0; a < 10; a++) {
                if (c[a] < lo || c[a] >= hi) continue;
                double K[9] = {0}, *d = &diag3_nodes[6 * (size_t)c[a]];
                gp::add_block3(&tab_[21 * (size_t)row_[4 * (size_t)i + (size_t)g]], nlgeom_ ? F : nullptr, nullptr, G + 3 * a, G + 3 * a,
                               cv_ * m_.wdet[4 * (size_t)e + (size_t)g], K);
                d[0] += K[0]; d[1] += K[4]; d[2] += K[8]; d[3] += K[1]; d[4] += K[5]; d[5] += K[2];
            }
        }
    });
}

void DynamicsContributor::add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const
{
    if (!active_ && !shifted_) return;
    Vec d(2 * diag_nodes.size(), 0.0);
    add_diag3(u_nodes, load_factor, d);
    for (size_t k = 0; k < diag_nodes.size(); k++) diag_nodes[k] += d[6 * (k / 3) + k % 3];
}

void DynamicsContributor::assemble_coarse(const Coarse &co, bool /*spd_fallback*/,
                                          const std::function<void(int, int, const double *)> &add_block) const
{
    if (!active_ && !shifted_) return;
    const Model &mc = co.mc;
    size_t i = 0; // place in els_, which is in element order
    for (int e = 0; e < m_.n_elems; e++) {
        const int *c = &mc.tets[4 * (size_t)e]; // coarse element e is fine element e
        double K[16][9] = {{0}}, m4[16];
        const auto &mp = m_.materials[(size_t)gp::mat_of(m_, e)];
        fs_tet4_me4(&m_.wdet[4 * (size_t)e], (ca_ / (1.0 + alpha_) + cv_ * mp.damp_alpha) * m_.elem_rho(e), m4);
        for (int k = 0; k < 16; k++) K[k][0] = K[k][4] = K[k][8] = m4[k];
        if (i < els_.size() && els_[i] == e) {
            for (int g = 0; g < 4; g++) {
                double G[12], F[9];
                gp::grads4(&m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
                if (nlgeom_) for (int k = 0; k < 9; k++) F[k] = (double)F_[36 * i + 9 * (size_t)g + (size_t)k];
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        gp::add_block3(&tab_[21 * (size_t)row_[4 * i + (size_t)g]], nlgeom_ ? F : nullptr, nullptr, G + 3 * a, G + 3 * b,
                                       cv_ * m_.wdet[4 * (size_t)e + (size_t)g], K[4 * a + b]);
            }
            i++;
        }
        gp::add_coarse(mc, c, K, add_block);
    }
}

void DynamicsContributor::apply_part(bool damping, const double *x, double *y) const
{
    if (!damping) { mass(1.0, 0.0, x, y, 3); return; }
    if (!amass_.empty()) mass(0.0, 1.0, x, y, 3);
    if (!els_.empty()) damp_force(x, x, 1.0, y); // small strain: the displacements do not matter
}

void DynamicsContributor::mass_columns(int q, const double *const *x, double *const *y) const
{
    if (q <= 4) mass_of<4>(q, x, y);
    else mass_of<8>(q, x, y);
}

template <int W> void DynamicsContributor::mass_of(int q, const double *const *x, double *const *y) const
{
    const size_t n = 3 * (ptr_.size() - 1);
    NoInitVec<double> X(W * n);
    auto each0 = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++)
            for (int c = 0; c < W; c++) X[W * (size_t)i + (size_t)c] = c < q ? x[c][i] : 0.0;
    };
    fsspin::prange((std::ptrdiff_t)n, each0);
    auto part = [&](int t) {
        for (int k = rows_[(size_t)t]; k < rows_[(size_t)t + 1]; k++) {
            double s[3 * W] = {0};
            for (int j = ptr_[(size_t)k]; j < ptr_[(size_t)k + 1]; j++) {
                const double *p = &X[3 * W * (size_t)col_[(size_t)j]], v = mass_[(size_t)j];
                for (int i = 0; i < 3 * W; i++) s[i] += v * p[i];
            }
            for (int d = 0; d < 3; d++)
                for (int c = 0; c < q; c++) y[c][3 * (size_t)k + (size_t)d] = s[W * d + c];
        }
    };
    fsspin::pfor((int)rows_.size() - 1, part);
}

int DynamicsContributor::damping(double &alpha) const
{
    alpha = 0.0;
    if (!els_.empty()) return 2;
    if (amass_.empty()) return 0;
    alpha = m_.materials[(size_t)gp::mat_of(m_, 0)].damp_alpha;
    for (int e = 1; e < m_.n_elems; e++)
        if (m_.materials[(size_t)gp::mat_of(m_, e)].damp_alpha != alpha) { alpha = 0.0; return 2; }
    return 1;
}

void DynamicsContributor::mass_diag(Vec &d) const
{
    d.assign(u_.size(), 0.0);
    for (int k = 0; k < m_.n_nodes; k++) {
        const auto b = col_.begin() + ptr_[(size_t)k], e = col_.begin() + ptr_[(size_t)k + 1], j = std::lower_bound(b, e, k);
        if (j != e && *j == k)
            for (int i = 0; i < 3; i++) d[3 * (size_t)k + (size_t)i] = mass_[(size_t)(j - col_.begin())];
    }
}

void DynamicsContributor::set_state(const Vec &u, const Vec &v, const Vec &a)
{
    u_ = u;
    v_ = v;
    a_ = a;
    given_ = true;
}

void DynamicsContributor::commit()
{
    if (given_) { given_ = false; done_ = true; return; }
    if (!active_) {
        u_ = ut_;
        return;
    }
    vfor(u_.size(), [&](size_t i) {
        const double a = accel(i, ut_[i]);
        v_[i] = start_ && !done_ ? v_[i] + dt_ * a : speed(i, ut_[i], a);
        a_[i] = a;
        u_[i] = ut_[i];
    });
    done_ = true;
    Vec Ma(u_.size(), 0.0);
    mass(1.0, 0.0, a_.data(), Ma.data(), 3);
    vfor(G_.size(), [&](size_t i) { G_[i] = ((start_ ? 0.0 : alpha_ * G_[i]) - Ma[i]) / (1.0 + alpha_); });
    scale_ = std::max(scale_, norm2(Ma));
}

void SpinContributor::begin_step(int step_idx, bool nlgeom, const std::vector<char> & /*step_fixed*/)
{
    loads_.clear();
    els_.clear();
    D_tan_.clear();
    sd_ = step_idx >= 0 && step_idx < (int)m_.step_data.size() ? &m_.step_data[(size_t)step_idx] : nullptr;
    if (!nlgeom || !sd_ || sd_->is_frequency) return; // the natural frequencies take it off themselves (dynamics.cpp)
    std::vector<int> at((size_t)m_.n_elems, -1);
    auto add = [&](const Model::GravLoad &g, bool before) {
        if (g.rot < 0 || !p_.elem_on(g.elem)) return;
        int &k = at[(size_t)g.elem];
        if (k < 0) { k = (int)els_.size(); els_.push_back(g.elem); }
        Load l{k, g.amp, before, {}};
        const double *d = m_.rot_axes[(size_t)g.rot].dir;
        for (int i = 0; i < 3; i++) {
            l.T[i] = g.b[0] * (1.0 - d[i] * d[i]);
            l.T[3 + i] = -g.b[0] * d[i] * d[(i + 1) % 3];
        }
        loads_.push_back(l);
    };
    for (const auto &g : p_.base_body_loads()) add(g, true);
    if (!sd_->perturbation) for (const auto &g : sd_->grav_loads) add(g, false);
    if (!els_.empty()) loop_.build(m_, els_);
}

void SpinContributor::density(double load_factor, std::vector<double> &D) const
{
    D.assign(6 * els_.size(), 0.0);
    const double lw = sd_->perturbation ? 0.0 : sd_->dynamic ? 1.0 : load_factor; // as eval_residual weighs the loads
    const double t = load_factor * (sd_->t_end > 0.0 ? sd_->t_end : 1.0);
    for (const Load &l : loads_) {
        const double w = l.before ? 1.0 - lw : l.amp >= 0 ? m_.amplitudes[(size_t)l.amp].eval(t, sd_->t0) : lw;
        for (int i = 0; i < 6; i++) D[6 * (size_t)l.at + (size_t)i] += w * l.T[i];
    }
}

template <class T> void SpinContributor::apply(const std::vector<double> &D, T sign, const T *x, T *y, int stride) const
{
    loop_.each([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        const double *d = &D[6 * (size_t)i];
        double m10[100];
        T v[30], fe[30] = {0};
        for (int a = 0; a < 10; a++) {
            const T *u = x + (size_t)stride * (size_t)c[a];
            v[3 * a] = (T)d[0] * u[0] + (T)d[3] * u[1] + (T)d[5] * u[2];
            v[3 * a + 1] = (T)d[3] * u[0] + (T)d[1] * u[1] + (T)d[4] * u[2];
            v[3 * a + 2] = (T)d[5] * u[0] + (T)d[4] * u[1] + (T)d[2] * u[2];
        }
        fs_tet10_me10(&m_.wdet[4 * (size_t)e], (double)sign, m10);
        for (int a = 0; a < 10; a++)
            for (int b = 0; b < 10; b++)
                for (int k = 0; k < 3; k++) fe[3 * a + k] += (T)m10[10 * a + b] * v[3 * b + k];
        gp::scatter(c, lo, hi, fe, stride, y);
    });
}

bool SpinContributor::eval_force(const Vec &u_nodes, double load_factor, Vec & /*f_int_nodes*/, Vec &f_ext_nodes)
{
    if (els_.empty()) return true;
    density(load_factor, D_);
    apply(D_, 1.0, u_nodes.data(), f_ext_nodes.data(), 3);
    return true;
}

void SpinContributor::update_tangent(const Vec & /*u_nodes*/, double load_factor)
{
    if (!els_.empty()) density(load_factor, D_tan_);
}

void SpinContributor::apply_tangent(const Vec & /*u_nodes*/, double /*load_factor*/, const Vec &du_nodes, Vec &y_nodes) const
{
    if (!D_tan_.empty()) apply(D_tan_, -1.0, du_nodes.data(), y_nodes.data(), 3);
}

bool SpinContributor::apply_tangent_f32_4(const float *u4, float *f4) const
{
    if (!D_tan_.empty()) apply(D_tan_, -1.0f, u4, f4, 4);
    return true;
}

void SpinContributor::add_diag(const Vec & /*u_nodes*/, double /*load_factor*/, Vec &diag_nodes) const
{
    if (D_tan_.empty()) return;
    for (size_t i = 0; i < els_.size(); i++) {
        const int e = els_[i], *c = &m_.tets[10 * (size_t)e];
        double m10[100];
        fs_tet10_me10(&m_.wdet[4 * (size_t)e], 1.0, m10);
        for (int a = 0; a < 10; a++)
            for (int k = 0; k < 3; k++) diag_nodes[3 * (size_t)c[a] + (size_t)k] -= m10[11 * a] * D_tan_[6 * i + (size_t)k];
    }
}

void DynamicsContributor::add_elem_tangent(int e, double *ke) const
{
    if ((!active_ && !shifted_) || els_.empty()) return;
    const auto it = std::lower_bound(els_.begin(), els_.end(), e);
    if (it == els_.end() || *it != e) return;
    const size_t i = (size_t)(it - els_.begin());
    for (int g = 0; g < 4; g++) {
        double G[30], F[9];
        gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
        if (nlgeom_) for (int k = 0; k < 9; k++) F[k] = (double)F_[36 * i + 9 * (size_t)g + (size_t)k];
        gp::add_ke(&tab_[21 * (size_t)row_[4 * i + (size_t)g]], nlgeom_ ? F : nullptr, nullptr, G, cv_ * m_.wdet[4 * (size_t)e + (size_t)g], ke);
    }
}

void DynamicsContributor::node_blocks(const std::function<void(int, int, const double *)> &add) const
{
    if (!active_ && !shifted_) return;
    for (int k = 0; k < m_.n_nodes; k++)
        for (int j = ptr_[(size_t)k]; j < ptr_[(size_t)k + 1]; j++) {
            const double v = mass_share() * mass_[(size_t)j] + (amass_.empty() ? 0.0 : cv_ * amass_[(size_t)j]);
            const double K[9] = {v, 0, 0, 0, v, 0, 0, 0, v};
            add(k, col_[(size_t)j], K);
        }
}

} // namespace fs
