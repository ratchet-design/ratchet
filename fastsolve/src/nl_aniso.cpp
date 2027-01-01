// Orthotropic and temperature-dependent *ELASTIC in the general solver (see nl_aniso.hpp)
#include "nl_aniso.hpp"
#include "buckle_kernel.h"
#include "elastic.hpp"
#include "nl_solid.hpp"
#include "tet10_kernel.h"
#include "spin.hpp"

#include <algorithm>
#include <map>

namespace fs {
namespace {

using gp::UP; // xx yy zz xy yz zx
using gp::add_force;
using gp::grads;
using gp::mat_of;
using gp::mul_sym;

// engineering strain of the nodal displacements x (stride values per node)
template <class T> inline void strain(const T G[30], const int *c, const T *x, int stride, T e[6])
{
    T H[9];
    gp::disp_grad(G, c, x, stride, H);
    gp::small_strain(H, e);
}

} // namespace

AnisoContributor::AnisoContributor(const Model &m, const NlSolidProblem &p) : m_(m), p_(p)
{
    fs_tet10_ref_grads4(dN_);
    slot_.assign((size_t)m.n_elems, -1);
    std::map<std::pair<int, int>, int> shared;                 // (material, orientation) -> row for all its Gauss points
    for (int e = 0; e < m.n_elems; e++) {
        const int mi = mat_of(m, e), oi = m.elem_orient.empty() ? -1 : m.elem_orient[(size_t)e];
        const auto &mp = m.materials[(size_t)mi];
        if (mp.elastic.empty()) continue;
        const int i = (int)els_.size();
        slot_[(size_t)e] = i;
        els_.push_back(e);
        const bool own = mp.elastic.size() > 1 || (oi >= 0 && m.orientations[(size_t)oi].cylindrical);
        if (mp.elastic.size() > 1) by_temperature_ = true;
        for (int g = 0; g < 4; g++) {
            const int next = (int)rep_.size();
            const int k = own ? next : shared.emplace(std::make_pair(mi, oi), next).first->second;
            if (k == next) rep_.push_back(4 * i + g);
            row_.push_back(k);
        }
    }
    tab_.resize(21 * rep_.size());
    loop_.build(m, els_);
    build_table(0.0);
}

template <class F> void AnisoContributor::each_elem(const F &fn) const
{
    loop_.each([&](int i, int lo, int hi) { if (p_.elem_on(els_[(size_t)i])) fn(i, lo, hi); });
}

void AnisoContributor::delta(int e, int g, double load_factor, double D[36]) const
{
    const auto &mp = m_.materials[(size_t)mat_of(m_, e)];
    double C[36];
    global_stiffness(m_, e, g, p_.temperature_at(4 * (size_t)e + (size_t)g, load_factor), C);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) C[6 * i + j] -= mp.lam + (i == j ? 2.0 * mp.mu : 0.0);
        C[7 * (i + 3)] -= mp.mu;
    }
    std::copy(C, C + 36, D);
}

void AnisoContributor::stress(int i, int g, double load_factor, const double ep[6], double s[6]) const
{
    if (!by_temperature_) { mul_sym(&tab_[21 * (size_t)row_[4 * (size_t)i + (size_t)g]], ep, s); return; }
    double D[36];
    delta(els_[(size_t)i], g, load_factor, D);
    for (int r = 0; r < 6; r++) {
        s[r] = 0.0;
        for (int k = 0; k < 6; k++) s[r] += D[6 * r + k] * ep[k];
    }
}

void AnisoContributor::build_table(double load_factor)
{
    auto rows = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t k = lo; k < hi; k++) {
            double D[36];
            delta(els_[(size_t)rep_[(size_t)k] / 4], rep_[(size_t)k] % 4, load_factor, D);
            for (int r = 0; r < 6; r++)
                for (int c = r; c < 6; c++) tab_[21 * (size_t)k + (size_t)UP[r][c]] = (float)(0.5 * (D[6 * r + c] + D[6 * c + r]));
        }
    };
    if (loop_.nt > 1) fsspin::prange((long long)rep_.size(), rows);
    else rows(0, (std::ptrdiff_t)rep_.size());
    tab_lambda_ = load_factor;
    version_++;
}

void AnisoContributor::begin_step(int /*step_idx*/, bool nlgeom, const std::vector<char> & /*step_fixed*/)
{
    if (nlgeom) fail("*STEP, NLGEOM with an orthotropic or temperature-dependent *ELASTIC is not handled");
    if (by_temperature_) tab_lambda_ = -1.0;
}

bool AnisoContributor::eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec & /*f_ext_nodes*/)
{
    const double *u = u_nodes.data();
    double *y = f_int_nodes.data();
    const bool eig = m_.has_eigenstrain || m_.has_model_change;
    // Up to four elements at a time; the lanes that are left over repeat the first element and are not written
    auto four = [&](const int *ii, int n, int lo, int hi) {
        const int *c[4];
        const double *ji[4], *wd[4];
        for (int l = 0; l < 4; l++) {
            const size_t e = (size_t)els_[(size_t)ii[l < n ? l : 0]];
            c[l] = &m_.tets[10 * e]; ji[l] = &m_.jinv[36 * e]; wd[l] = &m_.wdet[4 * e];
        }
        fs_v4 ue[3][10], r[3][12], p[3][12], f[3][10];
        for (int k = 0; k < 3; k++) {
            for (int a = 0; a < 10; a++) {
                const size_t o = (size_t)k;
                ue[k][a] = fs_v4{u[3 * (size_t)c[0][a] + o], u[3 * (size_t)c[1][a] + o], u[3 * (size_t)c[2][a] + o], u[3 * (size_t)c[3][a] + o]};
            }
            fs_tet10_ref_grad_b4(ue[k], r[k]);
        }
        for (int g = 0; g < 4; g++) {
            fs_v4 J[9], H[9], ep[6], s[6];
            for (int q = 0; q < 9; q++) J[q] = fs_v4{ji[0][9 * g + q], ji[1][9 * g + q], ji[2][9 * g + q], ji[3][9 * g + q]};
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) H[3 * i + j] = r[i][3 * g] * J[j] + r[i][3 * g + 1] * J[3 + j] + r[i][3 * g + 2] * J[6 + j];
            ep[0] = H[0]; ep[1] = H[4]; ep[2] = H[8]; ep[3] = H[1] + H[3]; ep[4] = H[5] + H[7]; ep[5] = H[2] + H[6];
            if (eig) {
                double e0[4][6];
                for (int l = 0; l < 4; l++) p_.eigenstrain_at(els_[(size_t)ii[l < n ? l : 0]], g, load_factor, e0[l]);
                for (int k = 0; k < 6; k++) ep[k] -= (k < 3 ? 1.0 : 2.0) * fs_v4{e0[0][k], e0[1][k], e0[2][k], e0[3][k]};
            }
            if (by_temperature_) {
                for (int l = 0; l < n; l++) {
                    double el[6], sl[6];
                    for (int k = 0; k < 6; k++) el[k] = ep[k][l];
                    stress(ii[l], g, load_factor, el, sl);
                    for (int k = 0; k < 6; k++) s[k][l] = sl[k];
                }
            } else {
                const float *d[4];
                for (int l = 0; l < 4; l++) d[l] = &tab_[21 * (size_t)row_[4 * (size_t)ii[l < n ? l : 0] + (size_t)g]];
                fs_v4 D[21];
                for (int q = 0; q < 21; q++) D[q] = fs_v4{(double)d[0][q], (double)d[1][q], (double)d[2][q], (double)d[3][q]};
                for (int a = 0; a < 6; a++) {
                    s[a] = D[UP[a][0]] * ep[0];
                    for (int b = 1; b < 6; b++) s[a] += D[UP[a][b]] * ep[b];
                }
            }
            const fs_v4 w = {wd[0][g], wd[1][g], wd[2][g], wd[3][g]};
            for (int k = 0; k < 3; k++) {
                const fs_v4 x = w * J[3 * k], yy = w * J[3 * k + 1], z = w * J[3 * k + 2];
                p[0][3 * g + k] = s[0] * x + s[3] * yy + s[5] * z;
                p[1][3 * g + k] = s[3] * x + s[1] * yy + s[4] * z;
                p[2][3 * g + k] = s[5] * x + s[4] * yy + s[2] * z;
            }
        }
        for (int k = 0; k < 3; k++) fs_tet10_ref_grad_t_b4(p[k], f[k]);
        for (int l = 0; l < n; l++)
            for (int a = 0; a < 10; a++) {
                const int q = c[l][a];
                if (q >= lo && q < hi)
                    for (int k = 0; k < 3; k++) y[3 * (size_t)q + (size_t)k] += f[k][a][l];
            }
    };
    auto part = [&](int t) {
        auto run = [&](const std::vector<int> &list, int lo, int hi) {
            int ii[4], n = 0;
            for (int i : list) {
                if (!p_.elem_on(els_[(size_t)i])) continue;
                ii[n++] = i;
                if (n == 4) { four(ii, 4, lo, hi); n = 0; }
            }
            if (n > 0) four(ii, n, lo, hi);
        };
        run(loop_.in[(size_t)t], 0, m_.n_nodes);
        run(loop_.bd[(size_t)t], loop_.lo[(size_t)t], loop_.lo[(size_t)t + 1]);
    };
    fsspin::pfor(loop_.nt, part);
    return true;
}

void AnisoContributor::update_tangent(const Vec & /*u_nodes*/, double load_factor)
{
    if (by_temperature_ && load_factor != tab_lambda_) build_table(load_factor);
}

// Four elements at a time, in double whatever T is (the f32 operator rounds only what it reads and writes); the lanes
// that are left over repeat the first element and are not written. The table already holds the law at this load factor.
template <class T> void AnisoContributor::apply(const T *x, T *y, int stride) const
{
    auto four = [&](const int *ii, int n, int lo, int hi) {
        const int *c[4], *row[4];
        const double *ji[4], *wd[4];
        for (int l = 0; l < 4; l++) {
            const int i = ii[l < n ? l : 0];
            const size_t e = (size_t)els_[(size_t)i];
            c[l] = &m_.tets[10 * e]; ji[l] = &m_.jinv[36 * e]; wd[l] = &m_.wdet[4 * e]; row[l] = &row_[4 * (size_t)i];
        }
        fs_v4 ue[3][10], r[3][12], p[3][12], f[3][10];
        for (int k = 0; k < 3; k++) {
            for (int a = 0; a < 10; a++) {
                ue[k][a] = fs_v4{(double)x[(size_t)stride * (size_t)c[0][a] + (size_t)k], (double)x[(size_t)stride * (size_t)c[1][a] + (size_t)k],
                                 (double)x[(size_t)stride * (size_t)c[2][a] + (size_t)k], (double)x[(size_t)stride * (size_t)c[3][a] + (size_t)k]};
            }
            fs_tet10_ref_grad_b4(ue[k], r[k]);
        }
        for (int g = 0; g < 4; g++) {
            fs_v4 J[9], H[9], ep[6], s[6], D[21];
            for (int q = 0; q < 9; q++) J[q] = fs_v4{ji[0][9 * g + q], ji[1][9 * g + q], ji[2][9 * g + q], ji[3][9 * g + q]};
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) H[3 * i + j] = r[i][3 * g] * J[j] + r[i][3 * g + 1] * J[3 + j] + r[i][3 * g + 2] * J[6 + j];
            ep[0] = H[0]; ep[1] = H[4]; ep[2] = H[8]; ep[3] = H[1] + H[3]; ep[4] = H[5] + H[7]; ep[5] = H[2] + H[6];
            const float *d[4];
            for (int l = 0; l < 4; l++) d[l] = &tab_[21 * (size_t)row[l][g]];
            for (int q = 0; q < 21; q++) D[q] = fs_v4{(double)d[0][q], (double)d[1][q], (double)d[2][q], (double)d[3][q]};
            for (int a = 0; a < 6; a++) {
                s[a] = D[UP[a][0]] * ep[0];
                for (int b = 1; b < 6; b++) s[a] += D[UP[a][b]] * ep[b];
            }
            const fs_v4 w = {wd[0][g], wd[1][g], wd[2][g], wd[3][g]};
            for (int k = 0; k < 3; k++) {
                const fs_v4 xx = w * J[3 * k], yy = w * J[3 * k + 1], z = w * J[3 * k + 2];
                p[0][3 * g + k] = s[0] * xx + s[3] * yy + s[5] * z;
                p[1][3 * g + k] = s[3] * xx + s[1] * yy + s[4] * z;
                p[2][3 * g + k] = s[5] * xx + s[4] * yy + s[2] * z;
            }
        }
        for (int k = 0; k < 3; k++) fs_tet10_ref_grad_t_b4(p[k], f[k]);
        for (int l = 0; l < n; l++)
            for (int a = 0; a < 10; a++) {
                const int q = c[l][a];
                if (q >= lo && q < hi)
                    for (int k = 0; k < 3; k++) y[(size_t)stride * (size_t)q + (size_t)k] += (T)f[k][a][l];
            }
    };
    auto part = [&](int t) {
        auto run = [&](const std::vector<int> &list, int lo, int hi) {
            int ii[4], n = 0;
            for (int i : list) {
                if (!p_.elem_on(els_[(size_t)i])) continue;
                ii[n++] = i;
                if (n == 4) { four(ii, 4, lo, hi); n = 0; }
            }
            if (n > 0) four(ii, n, lo, hi);
        };
        run(loop_.in[(size_t)t], 0, m_.n_nodes);
        run(loop_.bd[(size_t)t], loop_.lo[(size_t)t], loop_.lo[(size_t)t + 1]);
    };
    fsspin::pfor(loop_.nt, part);
}

void AnisoContributor::apply_tangent(const Vec & /*u_nodes*/, double /*load_factor*/, const Vec &du_nodes, Vec &y_nodes) const
{
    apply(du_nodes.data(), y_nodes.data(), 3);
}

bool AnisoContributor::apply_tangent_f32_4(const float *u4, float *f4) const
{
    apply(u4, f4, 4);
    return true;
}

void AnisoContributor::add_diag3(const Vec & /*u_nodes*/, double /*load_factor*/, Vec &diag3_nodes) const
{
    each_elem([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        double k[6][10] = {{0}};
        for (int g = 0; g < 4; g++) {
            const double *dN = dN_ + 30 * g, *ji = &m_.jinv[36 * (size_t)e + 9 * (size_t)g];
            const double w = m_.wdet[4 * (size_t)e + (size_t)g];
            const float *d = &tab_[21 * (size_t)row_[4 * (size_t)i + (size_t)g]];
            double C[6][6];
            for (int r = 0; r < 6; r++) for (int q = 0; q < 6; q++) C[r][q] = w * d[UP[r][q]];
            for (int a = 0; a < 10; a++) { // w Ba' C Ba, the six numbers of the symmetric 3 x 3
                const double x = dN[3 * a] * ji[0] + dN[3 * a + 1] * ji[3] + dN[3 * a + 2] * ji[6];
                const double y = dN[3 * a] * ji[1] + dN[3 * a + 1] * ji[4] + dN[3 * a + 2] * ji[7];
                const double z = dN[3 * a] * ji[2] + dN[3 * a + 1] * ji[5] + dN[3 * a + 2] * ji[8];
                k[0][a] += C[0][0] * x * x + C[3][3] * y * y + C[5][5] * z * z + 2.0 * (C[0][3] * x * y + C[0][5] * x * z + C[3][5] * y * z);
                k[1][a] += C[1][1] * y * y + C[3][3] * x * x + C[4][4] * z * z + 2.0 * (C[1][3] * x * y + C[1][4] * y * z + C[3][4] * x * z);
                k[2][a] += C[2][2] * z * z + C[4][4] * y * y + C[5][5] * x * x + 2.0 * (C[2][4] * y * z + C[2][5] * x * z + C[4][5] * x * y);
                k[3][a] += x * (C[0][1] * y + C[0][3] * x + C[0][4] * z) + y * (C[1][3] * y + C[3][3] * x + C[3][4] * z) + z * (C[1][5] * y + C[3][5] * x + C[4][5] * z);
                k[4][a] += y * (C[1][2] * z + C[1][4] * y + C[1][5] * x) + x * (C[2][3] * z + C[3][4] * y + C[3][5] * x) + z * (C[2][4] * z + C[4][4] * y + C[4][5] * x);
                k[5][a] += x * (C[0][2] * z + C[0][4] * y + C[0][5] * x) + y * (C[2][3] * z + C[3][4] * y + C[3][5] * x) + z * (C[2][5] * z + C[4][5] * y + C[5][5] * x);
            }
        }
        for (int a = 0; a < 10; a++)
            if (c[a] >= lo && c[a] < hi)
                for (int q = 0; q < 6; q++) diag3_nodes[6 * (size_t)c[a] + (size_t)q] += k[q][a];
    });
}

void AnisoContributor::add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const
{
    Vec d(2 * diag_nodes.size(), 0.0);
    add_diag3(u_nodes, load_factor, d);
    for (size_t k = 0; k < diag_nodes.size(); k++) diag_nodes[k] += d[6 * (k / 3) + k % 3];
}

void AnisoContributor::assemble_coarse(const Coarse &co, bool /*spd_fallback*/,
                                       const std::function<void(int, int, const double *)> &add_block) const
{
    const Model &mc = co.mc;
    std::vector<float> K(144 * els_.size());
    auto blocks = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            double k[144];
            coarse_ke12(els_[(size_t)i], false, !p_.elem_curved(els_[(size_t)i]), k);
            std::copy(k, k + 144, &K[144 * (size_t)i]);
        }
    };
    if (loop_.nt > 1) fsspin::prange((long long)els_.size(), blocks);
    else blocks(0, (std::ptrdiff_t)els_.size());
    for (size_t i = 0; i < els_.size(); i++) {
        const int e = els_[i], *c = &mc.tets[4 * (size_t)e]; // coarse element e is fine element e
        if (!p_.elem_on(e)) continue;
        // An element of a rigid body or coupling keeps the isotropic stiffness, which is positive definite; half a
        // correction might not be.
        if (mc.qn[c[0]] < 0 || mc.qn[c[1]] < 0 || mc.qn[c[2]] < 0 || mc.qn[c[3]] < 0) continue;
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) {
                const float *k = &K[144 * i + 36 * (size_t)a + 3 * (size_t)b];
                const double B[9] = {k[0], k[1], k[2], k[12], k[13], k[14], k[24], k[25], k[26]};
                add_block(mc.qn[c[a]], mc.qn[c[b]], B);
            }
    }
}

bool AnisoContributor::coarse_ke12(int e, bool whole, bool straight, double K[144]) const
{
    if (slot_[(size_t)e] < 0) return false;
    double lam = 0.0, mu = 0.0;
    if (whole) m_.elem_lame(e, lam, mu);
    const int *row = &row_[4 * (size_t)slot_[(size_t)e]];
    const double *ji = &m_.jinv[36 * (size_t)e], *wd = &m_.wdet[4 * (size_t)e];
    std::fill(K, K + 144, 0.0);
    for (int g = 0; g < (straight ? 1 : 4); g++) {
        double c[21];
        const double w = straight ? wd[0] + wd[1] + wd[2] + wd[3] : wd[g];
        const float *d = row_data(row[g]);
        for (int k = 0; k < 21; k++) c[k] = w * d[k];
        if (straight && (row[1] != row[0] || row[2] != row[0] || row[3] != row[0])) { // the mean stiffness is enough
            const float *d1 = row_data(row[1]), *d2 = row_data(row[2]), *d3 = row_data(row[3]);
            for (int k = 0; k < 21; k++) c[k] = wd[0] * d[k] + wd[1] * d1[k] + wd[2] * d2[k] + wd[3] * d3[k];
        }
        for (int i = 0; i < 3; i++) {
            for (int j = i; j < 3; j++) c[UP[i][j]] += w * (lam + (i == j ? 2.0 * mu : 0.0));
            c[UP[i + 3][i + 3]] += w * mu;
        }
        double C[6][6];
        for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) C[i][j] = c[UP[i][j]];
        const double *j = ji + 9 * g;
        double G[4][3];
        for (int k = 0; k < 3; k++) { G[1][k] = j[k]; G[2][k] = j[3 + k]; G[3][k] = j[6 + k]; G[0][k] = -(j[k] + j[3 + k] + j[6 + k]); }
        // S(:, 3 b + i): stress of a unit displacement i of corner b
        double S[6][12];
        for (int r = 0; r < 6; r++)
            for (int b = 0; b < 4; b++) {
                S[r][3 * b] = C[r][0] * G[b][0] + C[r][3] * G[b][1] + C[r][5] * G[b][2];
                S[r][3 * b + 1] = C[r][3] * G[b][0] + C[r][1] * G[b][1] + C[r][4] * G[b][2];
                S[r][3 * b + 2] = C[r][5] * G[b][0] + C[r][4] * G[b][1] + C[r][2] * G[b][2];
            }
        for (int a = 0; a < 4; a++) {
            const double g0 = G[a][0], g1 = G[a][1], g2 = G[a][2];
            double *k0 = K + 36 * a, *k1 = k0 + 12, *k2 = k1 + 12;
            for (int q = 0; q < 12; q++) {
                k0[q] += g0 * S[0][q] + g1 * S[3][q] + g2 * S[5][q];
                k1[q] += g0 * S[3][q] + g1 * S[1][q] + g2 * S[4][q];
                k2[q] += g0 * S[5][q] + g1 * S[4][q] + g2 * S[2][q];
            }
        }
    }
    return true;
}

void AnisoContributor::add_stress(int e, const double *u_nodes, bool perturbation, double gp[24], double load_factor) const
{
    if (slot_[(size_t)e] < 0) return;
    for (int g = 0; g < 4; g++) {
        double G[30], ep[6], e0[6] = {0}, s[6];
        grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
        strain(G, &m_.tets[10 * (size_t)e], u_nodes, 3, ep);
        if (!perturbation) p_.eigenstrain_at(e, g, load_factor, e0);
        for (int k = 0; k < 6; k++) ep[k] -= k < 3 ? e0[k] : 2.0 * e0[k];
        stress(slot_[(size_t)e], g, load_factor, ep, s);
        for (int r = 0; r < 6; r++) gp[6 * g + r] += s[r];
    }
}

void AnisoContributor::add_elem_tangent(int e, double *ke) const
{
    const int i = slot_[(size_t)e];
    if (i < 0) return;
    for (int g = 0; g < 4; g++) {
        double G[30];
        grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
        gp::add_ke(&tab_[21 * (size_t)row_[4 * (size_t)i + (size_t)g]], nullptr, nullptr, G, m_.wdet[4 * (size_t)e + (size_t)g], ke);
    }
}

} // namespace fs
