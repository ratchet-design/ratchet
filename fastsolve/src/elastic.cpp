// Orthotropic, anisotropic and temperature-dependent *ELASTIC, and *ORIENTATION (see elastic.hpp). Stiffness from engineering
// constants: R. M. Jones, Mechanics of Composite Materials, 2nd ed., section 2.3.
#include "elastic.hpp"

#include <algorithm>
#include <cmath>

namespace fs {
namespace {

// Stiffness (6 x 6, engineering shear, material axes) of one table row
void row_matrix(int type, const double *c, double C[36])
{
    std::fill(C, C + 36, 0.0);
    if (type == 0) { // E, nu
        const double mu = c[0] / (2.0 * (1.0 + c[1])), lam = c[0] * c[1] / ((1.0 + c[1]) * (1.0 - 2.0 * c[1]));
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) C[6 * i + j] = lam + (i == j ? 2.0 * mu : 0.0);
            C[7 * (i + 3)] = mu;
        }
    } else {
        C[0] = c[0]; C[1] = C[6] = c[1]; C[7] = c[2]; C[2] = C[12] = c[3]; C[8] = C[13] = c[4]; C[14] = c[5];
        if (type == 1) { C[21] = c[6]; C[28] = c[8]; C[35] = c[7]; } // D1212 D1313 D2323
        else { // D1112 D2212 D3312 D1212, D1113 D2213 D3313 D1213 D1313, D1123 D2223 D3323 D1223 D1323 D2323
            static const int at[15][2] = {{0, 3}, {1, 3}, {2, 3}, {3, 3}, {0, 5}, {1, 5}, {2, 5}, {3, 5}, {5, 5}, {0, 4}, {1, 4}, {2, 4}, {3, 4}, {5, 4}, {4, 4}};
            for (int k = 0; k < 15; k++) C[6 * at[k][0] + at[k][1]] = C[6 * at[k][1] + at[k][0]] = c[6 + k];
        }
    }
}

bool positive(const double C[36]) // Cholesky
{
    double L[36] = {};
    for (int i = 0; i < 6; i++)
        for (int j = 0; j <= i; j++) {
            double v = C[6 * i + j];
            for (int k = 0; k < j; k++) v -= L[6 * i + k] * L[6 * j + k];
            if (i == j && !(v > 1e-12 * C[7 * i])) return false;
            L[6 * i + j] = i == j ? std::sqrt(v) : v / L[7 * j];
        }
    return true;
}

} // namespace

void material_matrix(const Model::MatProps &mp, double T, double C[36])
{
    const auto &r = mp.elastic;
    if (r.empty()) { const double c[2] = {mp.E, mp.nu}; row_matrix(0, c, C); return; }
    if (r.size() == 1 || T <= r.front().temp) { row_matrix(mp.elastic_type, r.front().c, C); return; }
    if (T >= r.back().temp) { row_matrix(mp.elastic_type, r.back().c, C); return; }
    size_t i = 1;
    while (T > r[i].temp) i++;
    const double w = (T - r[i - 1].temp) / (r[i].temp - r[i - 1].temp);
    double c[21];
    for (int k = 0; k < 21; k++) c[k] = (1.0 - w) * r[i - 1].c[k] + w * r[i].c[k];
    row_matrix(mp.elastic_type, c, C);
}

bool material_axes(const Model &m, int e, int g, double R[9])
{
    const int oi = m.elem_orient.empty() ? -1 : m.elem_orient[(size_t)e];
    if (oi < 0) return false;
    const auto &o = m.orientations[(size_t)oi];
    double x[3] = {0.0, 0.0, 0.0};
    if (o.cylindrical) {
        const double GA = 0.5854101966249685, GB = 0.1381966011250105;
        double L[4];
        const int *c = &m.tets[10 * (size_t)e];
        for (int a = 0; a < 4; a++) L[a] = (a == g) ? GA : GB;
        static const int EI[6] = {0, 1, 2, 0, 1, 2}, EJ[6] = {1, 2, 0, 3, 3, 3};
        for (int a = 0; a < 10; a++) {
            const double N = a < 4 ? L[a] * (2.0 * L[a] - 1.0) : 4.0 * L[EI[a - 4]] * L[EJ[a - 4]];
            for (int i = 0; i < 3; i++) x[i] += N * m.X[3 * (size_t)c[a] + (size_t)i];
        }
    }
    orientation_axes(o, x, R);
    return true;
}

void orientation_axes(const Deck::Orientation &o, const double x[3], double R[9])
{
    double p[3] = {o.a[0], o.a[1], o.a[2]}, q[3] = {o.b[0], o.b[1], o.b[2]};
    if (o.cylindrical) { // a and b are points of the axis: 1 points away from it, 3 along it
        double ax[3], r[3], n = 0.0, s = 0.0;
        for (int i = 0; i < 3; i++) { ax[i] = q[i] - p[i]; n += ax[i] * ax[i]; }
        for (int i = 0; i < 3; i++) { ax[i] /= std::sqrt(n); r[i] = x[i] - p[i]; s += r[i] * ax[i]; }
        for (int i = 0; i < 3; i++) p[i] = r[i] - s * ax[i];
        q[0] = ax[1] * p[2] - ax[2] * p[1]; q[1] = ax[2] * p[0] - ax[0] * p[2]; q[2] = ax[0] * p[1] - ax[1] * p[0];
    }
    const double pn = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    if (!(pn > 0.0)) fail("*ORIENTATION, SYSTEM=CYLINDRICAL: an integration point of the elements lies on the axis");
    for (int i = 0; i < 3; i++) R[i] = p[i] / pn;
    const double d = q[0] * R[0] + q[1] * R[1] + q[2] * R[2];
    double qn = 0.0;
    for (int i = 0; i < 3; i++) { q[i] -= d * R[i]; qn += q[i] * q[i]; }
    for (int i = 0; i < 3; i++) R[3 + i] = q[i] / std::sqrt(qn);
    R[6] = R[1] * R[5] - R[2] * R[4]; R[7] = R[2] * R[3] - R[0] * R[5]; R[8] = R[0] * R[4] - R[1] * R[3];
}

static const int PI[6] = {0, 1, 2, 0, 1, 2}, PJ[6] = {0, 1, 2, 1, 2, 0}; // the two axes of each strain component

void turn_stiffness(const double R[9], double C[36])
{
    double Q[36], CQ[36];
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            const double *p = R + 3 * PI[r], *q = R + 3 * PJ[r];
            double v = c < 3 ? p[c] * q[c] : p[PI[c]] * q[PJ[c]] + p[PJ[c]] * q[PI[c]];
            if (c < 3 && r > 2) v *= 2.0;
            if (c > 2 && r < 3) v *= 0.5;
            Q[6 * r + c] = v;
        }
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            double v = 0.0;
            for (int k = 0; k < 6; k++) v += C[6 * r + k] * Q[6 * k + c];
            CQ[6 * r + c] = v;
        }
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            double v = 0.0;
            for (int k = 0; k < 6; k++) v += Q[6 * k + r] * CQ[6 * k + c];
            C[6 * r + c] = v;
        }
}

void global_stiffness(const Model &m, int e, int g, double T, double C[36])
{
    double R[9];
    material_matrix(m.materials[(size_t)(m.single_material ? 0 : m.elem_mat[(size_t)e])], T, C);
    if (material_axes(m, e, g, R)) turn_stiffness(R, C);
}

void read_elastic_table(Deck::Material &mat, const std::string &type, const Vec &v, const std::string &where)
{
    const bool iso = type == "ISO", eng = type == "ENGINEERING CONSTANTS" || type == "ENGINEERINGCONSTANTS", full = type == "ANISO";
    if (!iso && !eng && !full && type != "ORTHO")
        fail(where + ": *ELASTIC, TYPE=" + type + " is not handled (supported: ISO, ORTHO, ENGINEERING CONSTANTS, ANISO)");
    const size_t nc = iso ? 2 : full ? 21 : 9;
    if (v.size() == nc) {
        mat.elastic.push_back({});
        std::copy(v.begin(), v.end(), mat.elastic[0].c);
    } else {
        if (v.empty() || v.size() % (nc + 1)) fail(where + ": *ELASTIC, TYPE=" + type + " needs " + std::to_string(nc) + " constants and a temperature in each row");
        for (size_t i = 0; i < v.size(); i += nc + 1) {
            Deck::Material::ElasticRow r;
            std::copy(v.begin() + (std::ptrdiff_t)i, v.begin() + (std::ptrdiff_t)(i + nc), r.c);
            r.temp = v[i + nc];
            if (!mat.elastic.empty() && !(r.temp > mat.elastic.back().temp)) fail(where + ": *ELASTIC temperatures must increase");
            mat.elastic.push_back(r);
        }
    }
    mat.elastic_type = iso ? 0 : full ? 2 : 1;
    double lam = 0.0, mu = 0.0;
    bool alike = true; // every row has the constants of an isotropic material
    for (auto &r : mat.elastic) {
        double *c = r.c;
        if (iso) {
            if (!(c[0] > 0) || !(c[1] > -1 && c[1] < 0.5)) fail(where + ": *ELASTIC: E must be positive and nu between -1 and 0.5");
        } else if (eng) { // E1 E2 E3 nu12 nu13 nu23 G12 G13 G23
            for (int k : {0, 1, 2, 6, 7, 8}) if (!(c[k] > 0)) fail(where + ": *ELASTIC, TYPE=ENGINEERING CONSTANTS: the moduli must be positive");
            const double E1 = c[0], E2 = c[1], E3 = c[2], n12 = c[3], n13 = c[4], n23 = c[5];
            const double n21 = n12 * E2 / E1, n31 = n13 * E3 / E1, n32 = n23 * E3 / E2;
            const double q = 1.0 - n12 * n21 - n23 * n32 - n31 * n13 - 2.0 * n21 * n32 * n13;
            if (!(q > 0) || !(n12 * n21 < 1) || !(n13 * n31 < 1) || !(n23 * n32 < 1))
                fail(where + ": *ELASTIC, TYPE=ENGINEERING CONSTANTS: no material has these Poisson ratios with these moduli");
            const double D[9] = {E1 * (1 - n23 * n32) / q, E1 * (n21 + n31 * n23) / q, E2 * (1 - n13 * n31) / q,
                                 E1 * (n31 + n21 * n32) / q, E2 * (n32 + n12 * n31) / q, E3 * (1 - n12 * n21) / q, c[6], c[7], c[8]};
            std::copy(D, D + 9, c);
        }
        double C[36];
        row_matrix(mat.elastic_type, c, C);
        if (!positive(C)) fail(where + ": *ELASTIC, TYPE=" + type + ": the stiffness is not positive");
        // the isotropic stiffness closest to C, averaged over all directions (Voigt)
        const double a = C[0] + C[7] + C[14], b = C[1] + C[2] + C[8], g = C[21] + C[28] + C[35], w = 1.0 / (15.0 * mat.elastic.size());
        lam += w * (a + 4.0 * b - 2.0 * g);
        mu += w * (a - b + 3.0 * g);
        const double l = (a + 4.0 * b - 2.0 * g) / 15.0, u = (a - b + 3.0 * g) / 15.0, near = 1e-5 * C[0];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) alike = alike && std::fabs(C[6 * i + j] - (i < 3 && j < 3 ? l : 0.0) - (i == j ? (i < 3 ? 2.0 * u : u) : 0.0)) <= near;
    }
    mat.E = mu * (3.0 * lam + 2.0 * mu) / (lam + mu);
    mat.nu = lam / (2.0 * (lam + mu));
    if (!iso && alike) { // TYPE=ORTHO is also how *PLASTIC, HARDENING=KINEMATIC gets its isotropic constants in CalculiX
        for (auto &r : mat.elastic) { const double l = r.c[1], u = r.c[full ? 9 : 6]; r.c[0] = u * (3.0 * l + 2.0 * u) / (l + u); r.c[1] = l / (2.0 * (l + u)); }
        mat.elastic_type = 0;
    }
    if (mat.elastic_type == 0 && mat.elastic.size() == 1) { mat.E = mat.elastic[0].c[0]; mat.nu = mat.elastic[0].c[1]; mat.elastic.clear(); } // the kernels' own law
}

void strain_to_global(const Model &m, int e, int g, double e6[6])
{
    double R[9], t[9];
    if (!material_axes(m, e, g, R)) return;
    const double E[9] = {e6[0], e6[3], e6[5], e6[3], e6[1], e6[4], e6[5], e6[4], e6[2]};
    for (int p = 0; p < 3; p++)
        for (int j = 0; j < 3; j++) t[3 * p + j] = E[3 * p] * R[j] + E[3 * p + 1] * R[3 + j] + E[3 * p + 2] * R[6 + j];
    for (int k = 0; k < 6; k++) e6[k] = R[PI[k]] * t[PJ[k]] + R[3 + PI[k]] * t[3 + PJ[k]] + R[6 + PI[k]] * t[6 + PJ[k]];
}

} // namespace fs
