// Spring ForceContributor: SPRING1, SPRING2, SPRINGA (linear and *SPRING, NONLINEAR).
#include "nl_spring.hpp"

#include <algorithm>
#include <cmath>

namespace fs {

SpringContributor::SpringContributor(const Model &m)
    : m_(m), sfix_(&m.fixed)
{
    const size_t ns = m_.springs.size();
    L0_.assign(ns, 0.0);
    n0_.assign(3 * ns, 0.0);
    cache_.resize(ns);

    for (size_t i = 0; i < ns; i++) {
        const auto &sp = m_.springs[i];
        if (sp.nonlinear) has_nonlinear_ = true;
        if (sp.type == Deck::SpringType::SpringA) {
            if (sp.kept()) {
                for (int k = 0; k < 3; k++) n0_[3 * i + k] = cache_[i].n[k] = sp.along[k];
                cache_[i].kt = sp.k;
                continue;
            }
            has_springa_ = true;
            const double *x1 = &m_.X[3 * (size_t)sp.n1];
            const double *x2 = &m_.X[3 * (size_t)sp.n2];
            const double dx = x2[0] - x1[0], dy = x2[1] - x1[1], dz = x2[2] - x1[2];
            const double L = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(L > 1e-15))
                fail("SPRINGA element between nodes " + std::to_string(m_.nid[sp.n1]) + " and " +
                     std::to_string(m_.nid[sp.n2]) + " has zero initial length");
            L0_[i] = L;
            n0_[3 * i + 0] = dx / L;
            n0_[3 * i + 1] = dy / L;
            n0_[3 * i + 2] = dz / L;
            cache_[i].n[0] = n0_[3 * i + 0];
            cache_[i].n[1] = n0_[3 * i + 1];
            cache_[i].n[2] = n0_[3 * i + 2];
        }
        cache_[i].kt = sp.k;
    }
}

void SpringContributor::begin_step(int /*step_idx*/, bool nlgeom, const std::vector<char> &step_fixed)
{
    // Contact makes a step nonlinear for the springs too, as in CalculiX: SPRINGA pulls along its displaced axis
    // and *SPRING, NONLINEAR follows its table.
    cur_nlgeom_ = nlgeom || m_.has_contact;
    sfix_ = &step_fixed;
}

bool SpringContributor::is_linear() const
{
    return !(cur_nlgeom_ && (has_springa_ || has_nonlinear_));
}

void SpringContributor::eval_spring_law(const Model::Spring &sp, double delta, double &F, double &kt) const
{
    if (!sp.nonlinear || !cur_nlgeom_) {
        kt = sp.k;
        F = sp.k * delta;
        return;
    }
    const auto &tab = sp.table; // sorted by first = delta, second = force
    const size_t n = tab.size();
    if (n == 0) { F = 0.0; kt = 0.0; return; }
    if (n == 1) { F = tab[0].second; kt = 0.0; return; }
    if (delta < tab.front().first) {
        F = tab.front().second;
        kt = 0.0;
        return;
    }
    if (delta > tab.back().first) {
        F = tab.back().second;
        kt = 0.0;
        return;
    }
    // Locate segment [i, i+1] such that tab[i].first <= delta <= tab[i+1].first.
    // Prefer right-hand segment at interior knots (matches ccx k(0+) at delta = 0).
    size_t i = 0;
    for (size_t k = 0; k + 1 < n; k++) {
        if (delta >= tab[k].first && (delta < tab[k + 1].first || k + 2 == n)) {
            i = k;
            break;
        }
    }
    const double d0 = tab[i].first, f0 = tab[i].second;
    const double d1 = tab[i + 1].first, f1 = tab[i + 1].second;
    const double dd = d1 - d0;
    if (dd > 1e-30) {
        kt = (f1 - f0) / dd;
        F = f0 + kt * (delta - d0);
    } else {
        kt = 0.0;
        F = f1;
    }
}

void SpringContributor::eval_spring_state(size_t idx, const double *up, double &F, SpringCache &sc) const
{
    const auto &sp = m_.springs[idx];
    if (sp.type == Deck::SpringType::Spring1) {
        const double delta = up[3 * (size_t)sp.n1 + (size_t)sp.d1];
        eval_spring_law(sp, delta, F, sc.kt);
        sc.f_over_L = 0.0;
    } else if (sp.type == Deck::SpringType::Spring2) {
        const double delta = up[3 * (size_t)sp.n1 + (size_t)sp.d1] - up[3 * (size_t)sp.n2 + (size_t)sp.d2];
        eval_spring_law(sp, delta, F, sc.kt);
        sc.f_over_L = 0.0;
    } else {
        // SPRINGA: axial spring along line between n1 and n2
        const double *u1 = up + 3 * (size_t)sp.n1;
        const double *u2 = up + 3 * (size_t)sp.n2;
        if (!cur_nlgeom_ || sp.kept()) {
            const double *n0 = &n0_[3 * idx];
            const double delta = (u2[0] - u1[0]) * n0[0] + (u2[1] - u1[1]) * n0[1] + (u2[2] - u1[2]) * n0[2];
            eval_spring_law(sp, delta, F, sc.kt);
            sc.n[0] = n0[0]; sc.n[1] = n0[1]; sc.n[2] = n0[2];
            sc.f_over_L = 0.0;
        } else {
            const double *x1 = &m_.X[3 * (size_t)sp.n1];
            const double *x2 = &m_.X[3 * (size_t)sp.n2];
            const double dx = (x2[0] + u2[0]) - (x1[0] + u1[0]);
            const double dy = (x2[1] + u2[1]) - (x1[1] + u1[1]);
            const double dz = (x2[2] + u2[2]) - (x1[2] + u1[2]);
            const double L = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(L > 1e-15)) {
                sc.n[0] = n0_[3 * idx + 0]; sc.n[1] = n0_[3 * idx + 1]; sc.n[2] = n0_[3 * idx + 2];
                eval_spring_law(sp, -L0_[idx], F, sc.kt);
                sc.f_over_L = 0.0;
            } else {
                const double invL = 1.0 / L;
                sc.n[0] = dx * invL; sc.n[1] = dy * invL; sc.n[2] = dz * invL;
                const double delta = L - L0_[idx];
                eval_spring_law(sp, delta, F, sc.kt);
                sc.f_over_L = F * invL;
            }
        }
    }
}

double SpringContributor::force(size_t idx, const Vec &u_nodes) const
{
    double F = 0.0;
    SpringCache sc;
    eval_spring_state(idx, u_nodes.data(), F, sc);
    return F;
}

std::map<std::string, double> springa_set_forces(const Model &m, int step, const Vec &u_nodes)
{
    std::map<std::string, double> out;
    SpringContributor sc(m);
    const bool nlgeom = step < (int)m.step_data.size() ? m.step_data[(size_t)step].nlgeom : m.has_nlgeom;
    sc.begin_step(step, nlgeom, m.fixed);
    for (size_t i = 0; i < m.springs.size(); i++)
        if (m.springs[i].type == Deck::SpringType::SpringA && !m.springs[i].kept()) out[m.springs[i].set] += sc.force(i, u_nodes);
    return out;
}

bool SpringContributor::eval_force(const Vec &u_nodes, double /*load_factor*/, Vec &f_int_nodes, Vec & /*f_ext_nodes*/)
{
    const double *up = u_nodes.data();
    double *fp = f_int_nodes.data();
    const size_t ns = m_.springs.size();
    for (size_t i = 0; i < ns; i++) {
        const auto &sp = m_.springs[i];
        double F = 0.0;
        eval_spring_state(i, up, F, cache_[i]);
        if (sp.type == Deck::SpringType::Spring1) {
            fp[3 * (size_t)sp.n1 + (size_t)sp.d1] += F;
        } else if (sp.type == Deck::SpringType::Spring2) {
            fp[3 * (size_t)sp.n1 + (size_t)sp.d1] += F;
            fp[3 * (size_t)sp.n2 + (size_t)sp.d2] -= F;
        } else {
            const double *n = cache_[i].n;
            const double fx = F * n[0], fy = F * n[1], fz = F * n[2];
            fp[3 * (size_t)sp.n1 + 0] -= fx; fp[3 * (size_t)sp.n1 + 1] -= fy; fp[3 * (size_t)sp.n1 + 2] -= fz;
            fp[3 * (size_t)sp.n2 + 0] += fx; fp[3 * (size_t)sp.n2 + 1] += fy; fp[3 * (size_t)sp.n2 + 2] += fz;
        }
    }
    return true;
}

void SpringContributor::update_tangent(const Vec &u_nodes, double /*load_factor*/)
{
    const double *up = u_nodes.data();
    const size_t ns = m_.springs.size();
    for (size_t i = 0; i < ns; i++) {
        double F = 0.0;
        eval_spring_state(i, up, F, cache_[i]);
    }
}

void SpringContributor::apply_tangent(const Vec & /*u_nodes*/, double /*load_factor*/,
                                      const Vec &du_nodes, Vec &y_nodes) const
{
    const double *dup = du_nodes.data();
    double *yp = y_nodes.data();
    const size_t ns = m_.springs.size();
    for (size_t i = 0; i < ns; i++) {
        const auto &sp = m_.springs[i];
        const auto &sc = cache_[i];
        if (sp.type == Deck::SpringType::Spring1) {
            if (sc.kt == 0.0) continue;
            const size_t idx = 3 * (size_t)sp.n1 + (size_t)sp.d1;
            yp[idx] += sc.kt * dup[idx];
        } else if (sp.type == Deck::SpringType::Spring2) {
            if (sc.kt == 0.0) continue;
            const size_t i1 = 3 * (size_t)sp.n1 + (size_t)sp.d1;
            const size_t i2 = 3 * (size_t)sp.n2 + (size_t)sp.d2;
            const double df = sc.kt * (dup[i1] - dup[i2]);
            yp[i1] += df;
            yp[i2] -= df;
        } else {
            const double *u1 = dup + 3 * (size_t)sp.n1;
            const double *u2 = dup + 3 * (size_t)sp.n2;
            const double d0 = u2[0] - u1[0], d1 = u2[1] - u1[1], d2 = u2[2] - u1[2];
            const double *n = sc.n;
            const double dn = d0 * n[0] + d1 * n[1] + d2 * n[2];
            const double fl = sc.f_over_L;
            const double c_n = (sc.kt - fl) * dn;
            const double f0 = c_n * n[0] + fl * d0;
            const double f1 = c_n * n[1] + fl * d1;
            const double f2 = c_n * n[2] + fl * d2;
            yp[3 * (size_t)sp.n1 + 0] -= f0; yp[3 * (size_t)sp.n1 + 1] -= f1; yp[3 * (size_t)sp.n1 + 2] -= f2;
            yp[3 * (size_t)sp.n2 + 0] += f0; yp[3 * (size_t)sp.n2 + 1] += f1; yp[3 * (size_t)sp.n2 + 2] += f2;
        }
    }
}

bool SpringContributor::packed_points(PackedTangent &t) const
{
    for (size_t i = 0; i < m_.springs.size(); i++) {
        const auto &sp = m_.springs[i];
        const auto &sc = cache_[i];
        PackedTangent::Spring a{sp.n1, -1, 0, {}};
        if (sp.type == Deck::SpringType::SpringA) {
            a.other = sp.n2;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) a.k[3 * r + c] = (float)((sc.kt - sc.f_over_L) * sc.n[r] * sc.n[c] + (r == c ? sc.f_over_L : 0.0));
            t.springs.push_back(a);
            std::swap(a.node, a.other);
            t.springs.push_back(a);
            continue;
        }
        if (sc.kt == 0.0) continue;
        a.k[4 * sp.d1] = (float)sc.kt;
        if (sp.type == Deck::SpringType::Spring2) {
            PackedTangent::Spring b{sp.n2, sp.n1, (sp.d1 - sp.d2 + 3) % 3, {}};
            b.k[4 * sp.d2] = (float)sc.kt;
            t.springs.push_back(b);
            a.other = sp.n2;
            a.shift = (sp.d2 - sp.d1 + 3) % 3;
        }
        t.springs.push_back(a);
    }
    return true;
}

bool SpringContributor::apply_tangent_f32_4(const float *u4, float *f4) const
{
    const size_t ns = m_.springs.size();
    for (size_t i = 0; i < ns; i++) {
        const auto &sp = m_.springs[i];
        const auto &sc = cache_[i];
        if (sp.type == Deck::SpringType::Spring1) {
            if (sc.kt == 0.0) continue;
            const size_t idx = 4 * (size_t)sp.n1 + (size_t)sp.d1;
            f4[idx] += (float)sc.kt * u4[idx];
        } else if (sp.type == Deck::SpringType::Spring2) {
            if (sc.kt == 0.0) continue;
            const size_t i1 = 4 * (size_t)sp.n1 + (size_t)sp.d1;
            const size_t i2 = 4 * (size_t)sp.n2 + (size_t)sp.d2;
            const float df = (float)sc.kt * (u4[i1] - u4[i2]);
            f4[i1] += df;
            f4[i2] -= df;
        } else {
            const float *u1 = u4 + 4 * (size_t)sp.n1;
            const float *u2 = u4 + 4 * (size_t)sp.n2;
            const float d0 = u2[0] - u1[0], d1 = u2[1] - u1[1], d2 = u2[2] - u1[2];
            const float n0 = (float)sc.n[0], n1 = (float)sc.n[1], n2 = (float)sc.n[2];
            const float dn = d0 * n0 + d1 * n1 + d2 * n2;
            const float fl = (float)sc.f_over_L;
            const float c_n = ((float)sc.kt - fl) * dn;
            const float fx = c_n * n0 + fl * d0;
            const float fy = c_n * n1 + fl * d1;
            const float fz = c_n * n2 + fl * d2;
            f4[4 * (size_t)sp.n1 + 0] -= fx; f4[4 * (size_t)sp.n1 + 1] -= fy; f4[4 * (size_t)sp.n1 + 2] -= fz;
            f4[4 * (size_t)sp.n2 + 0] += fx; f4[4 * (size_t)sp.n2 + 1] += fy; f4[4 * (size_t)sp.n2 + 2] += fz;
        }
    }
    return true;
}

void SpringContributor::add_diag(const Vec & /*u_nodes*/, double /*load_factor*/, Vec &diag_nodes) const
{
    double *dp = diag_nodes.data();
    const size_t ns = m_.springs.size();
    for (size_t i = 0; i < ns; i++) {
        const auto &sp = m_.springs[i];
        const auto &sc = cache_[i];
        if (sp.type == Deck::SpringType::Spring1) {
            dp[3 * (size_t)sp.n1 + (size_t)sp.d1] += sc.kt;
        } else if (sp.type == Deck::SpringType::Spring2) {
            dp[3 * (size_t)sp.n1 + (size_t)sp.d1] += sc.kt;
            dp[3 * (size_t)sp.n2 + (size_t)sp.d2] += sc.kt;
        } else {
            const double *n = sc.n;
            const double fl = sc.f_over_L;
            const double c = sc.kt - fl;
            const double d0 = c * n[0] * n[0] + fl;
            const double d1 = c * n[1] * n[1] + fl;
            const double d2 = c * n[2] * n[2] + fl;
            dp[3 * (size_t)sp.n1 + 0] += d0; dp[3 * (size_t)sp.n1 + 1] += d1; dp[3 * (size_t)sp.n1 + 2] += d2;
            dp[3 * (size_t)sp.n2 + 0] += d0; dp[3 * (size_t)sp.n2 + 1] += d1; dp[3 * (size_t)sp.n2 + 2] += d2;
        }
    }
}

void SpringContributor::add_diag3(const Vec & /*u_nodes*/, double /*load_factor*/, Vec &diag3_nodes) const
{
    double *d3 = diag3_nodes.data();
    const size_t ns = m_.springs.size();
    for (size_t i = 0; i < ns; i++) {
        const auto &sp = m_.springs[i];
        const auto &sc = cache_[i];
        if (sp.type == Deck::SpringType::Spring1) {
            d3[6 * (size_t)sp.n1 + (size_t)sp.d1] += sc.kt;
        } else if (sp.type == Deck::SpringType::Spring2) {
            d3[6 * (size_t)sp.n1 + (size_t)sp.d1] += sc.kt;
            d3[6 * (size_t)sp.n2 + (size_t)sp.d2] += sc.kt;
        } else {
            const double *n = sc.n;
            const double fl = sc.f_over_L;
            const double c = sc.kt - fl;
            const double b00 = c * n[0] * n[0] + fl;
            const double b11 = c * n[1] * n[1] + fl;
            const double b22 = c * n[2] * n[2] + fl;
            const double b01 = c * n[0] * n[1];
            const double b12 = c * n[1] * n[2];
            const double b02 = c * n[0] * n[2];
            double *p1 = d3 + 6 * (size_t)sp.n1;
            double *p2 = d3 + 6 * (size_t)sp.n2;
            p1[0] += b00; p1[1] += b11; p1[2] += b22; p1[3] += b01; p1[4] += b12; p1[5] += b02;
            p2[0] += b00; p2[1] += b11; p2[2] += b22; p2[3] += b01; p2[4] += b12; p2[5] += b02;
        }
    }
}

void SpringContributor::collect_coarse_pairs(const Coarse &co, std::vector<std::pair<int, int>> &out_pairs) const
{
    int cn[4];
    for (const auto &sp : m_.springs) {
        int nc = 0;
        for (int nd : {sp.n1, sp.n2})
            if (nd >= 0) push_coarse_nodes(m_, co, nd, cn, nc, 4);
        for (int i = 0; i < nc; i++)
            for (int j = 0; j < nc; j++)
                out_pairs.push_back({cn[i], cn[j]});
    }
}

void SpringContributor::assemble_coarse(const Coarse &co, bool spd_fallback,
                                        const std::function<void(int, int, const double *)> &add_block) const
{
    const Model &mc = co.mc;
    const std::vector<char> &sf = *sfix_;
    const size_t ns = m_.springs.size();

    auto gather_coarse = [&](int fnode, int cq_out[2], double w_out[2]) -> int {
        if (fnode < 0) return 0;
        const int fq = m_.qn[fnode];
        if (fq < 0) return 0;
        const int c1 = co.c1[fq], c2 = co.c2[fq];
        const double pw = (c2 >= 0) ? 0.5 : 1.0;
        int n = 0;
        if (c1 >= 0 && mc.qn[c1] >= 0) { cq_out[n] = mc.qn[c1]; w_out[n] = pw; n++; }
        if (c2 >= 0 && mc.qn[c2] >= 0) { cq_out[n] = mc.qn[c2]; w_out[n] = pw; n++; }
        return n;
    };

    for (size_t i = 0; i < ns; i++) {
        const auto &sp = m_.springs[i];
        const auto &sc = cache_[i];
        const double kt = spd_fallback ? std::max(0.0, sc.kt) : sc.kt;
        const double fl = spd_fallback ? std::max(0.0, sc.f_over_L) : sc.f_over_L;

        int c1[2], c2[2];
        double w1[2], w2[2];
        const int n1 = gather_coarse(sp.n1, c1, w1);
        const int n2 = (sp.n2 >= 0) ? gather_coarse(sp.n2, c2, w2) : 0;

        if (sp.type == Deck::SpringType::Spring1) {
            if (kt == 0.0) continue;
            const int fq1 = m_.qn[sp.n1];
            if (!m_.has_transform && fq1 >= 0 && sf[3 * (size_t)fq1 + (size_t)sp.d1]) continue;
            for (int a = 0; a < n1; a++) {
                for (int b = 0; b < n1; b++) {
                    double blk[9] = {0};
                    blk[4 * sp.d1] = kt * w1[a] * w1[b];
                    add_block(c1[a], c1[b], blk);
                }
            }
        } else if (sp.type == Deck::SpringType::Spring2) {
            if (kt == 0.0) continue;
            const int fq1 = m_.qn[sp.n1], fq2 = m_.qn[sp.n2];
            const bool fix1 = !m_.has_transform && fq1 >= 0 && sf[3 * (size_t)fq1 + (size_t)sp.d1];
            const bool fix2 = !m_.has_transform && fq2 >= 0 && sf[3 * (size_t)fq2 + (size_t)sp.d2];
            // K_11
            if (!fix1) {
                for (int a = 0; a < n1; a++)
                    for (int b = 0; b < n1; b++) {
                        double blk[9] = {0};
                        blk[3 * sp.d1 + sp.d1] = kt * w1[a] * w1[b];
                        add_block(c1[a], c1[b], blk);
                    }
            }
            // K_22
            if (!fix2) {
                for (int a = 0; a < n2; a++)
                    for (int b = 0; b < n2; b++) {
                        double blk[9] = {0};
                        blk[3 * sp.d2 + sp.d2] = kt * w2[a] * w2[b];
                        add_block(c2[a], c2[b], blk);
                    }
            }
            // K_12 and K_21
            if (!fix1 && !fix2) {
                for (int a = 0; a < n1; a++)
                    for (int b = 0; b < n2; b++) {
                        double b12[9] = {0}, b21[9] = {0};
                        const double v = -kt * w1[a] * w2[b];
                        b12[3 * sp.d1 + sp.d2] = v;
                        b21[3 * sp.d2 + sp.d1] = v;
                        add_block(c1[a], c2[b], b12);
                        add_block(c2[b], c1[a], b21);
                    }
            }
        } else {
            // SPRINGA: K_rel = (kt - fl) * n n^T + fl * I
            if (kt == 0.0 && fl == 0.0) continue;
            const double *n = sc.n;
            const double c = kt - fl;
            double Krel[9] = {
                c * n[0] * n[0] + fl, c * n[0] * n[1],      c * n[0] * n[2],
                c * n[1] * n[0],      c * n[1] * n[1] + fl, c * n[1] * n[2],
                c * n[2] * n[0],      c * n[2] * n[1],      c * n[2] * n[2] + fl
            };
            const int fq1 = m_.qn[sp.n1], fq2 = m_.qn[sp.n2];
            double m1[3] = {1.0, 1.0, 1.0}, m2[3] = {1.0, 1.0, 1.0};
            if (!m_.has_transform) {
                if (fq1 >= 0) for (int d = 0; d < 3; d++) if (sf[3 * (size_t)fq1 + (size_t)d]) m1[d] = 0.0;
                if (fq2 >= 0) for (int d = 0; d < 3; d++) if (sf[3 * (size_t)fq2 + (size_t)d]) m2[d] = 0.0;
            }
            auto emit = [&](const int *ca, const double *wa, int na, const double ma[3],
                            const int *cb, const double *wb, int nb, const double mb[3], double sign) {
                for (int a = 0; a < na; a++) {
                    for (int b = 0; b < nb; b++) {
                        const double sc_ab = sign * wa[a] * wb[b];
                        double blk[9];
                        for (int r = 0; r < 3; r++)
                            for (int col = 0; col < 3; col++)
                                blk[3 * r + col] = sc_ab * ma[r] * mb[col] * Krel[3 * r + col];
                        add_block(ca[a], cb[b], blk);
                    }
                }
            };
            emit(c1, w1, n1, m1, c1, w1, n1, m1, +1.0);
            emit(c2, w2, n2, m2, c2, w2, n2, m2, +1.0);
            emit(c1, w1, n1, m1, c2, w2, n2, m2, -1.0);
            emit(c2, w2, n2, m2, c1, w1, n1, m1, -1.0);
        }
    }
}

void SpringContributor::node_blocks(const std::function<void(int, int, const double *)> &add) const
{
    for (size_t i = 0; i < m_.springs.size(); i++) {
        const auto &sp = m_.springs[i];
        const auto &sc = cache_[i];
        double K[9] = {0};
        if (sp.type == Deck::SpringType::Spring1) {
            K[4 * sp.d1] = sc.kt;
            add(sp.n1, sp.n1, K);
        } else if (sp.type == Deck::SpringType::Spring2) {
            double A[9] = {0}, B[9] = {0}, C[9] = {0};
            A[4 * sp.d1] = B[4 * sp.d2] = sc.kt;
            K[3 * sp.d1 + sp.d2] = C[3 * sp.d2 + sp.d1] = -sc.kt;
            add(sp.n1, sp.n1, A);
            add(sp.n2, sp.n2, B);
            add(sp.n1, sp.n2, K);
            add(sp.n2, sp.n1, C);
        } else {
            double N[9];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) {
                    K[3 * r + c] = (sc.kt - sc.f_over_L) * sc.n[r] * sc.n[c] + (r == c ? sc.f_over_L : 0.0);
                    N[3 * r + c] = -K[3 * r + c];
                }
            add(sp.n1, sp.n1, K);
            add(sp.n2, sp.n2, K);
            add(sp.n1, sp.n2, N);
            add(sp.n2, sp.n1, N);
        }
    }
}

} // namespace fs
