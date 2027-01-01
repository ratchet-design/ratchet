#include "thin_beam.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace fs::thin {
namespace {
const double PI = 3.14159265358979323846;
// Gauss, 4 points on 0 .. 1: exact to degree 7
const double AT[4] = {0.06943184420297371, 0.33000947820757187, 0.66999052179242813, 0.93056815579702629};
const double WT[4] = {0.17392742256872693, 0.32607257743127307, 0.32607257743127307, 0.17392742256872693};

// Torsion of a rectangle |x| <= A, |y| <= B with A >= B (Timoshenko & Goodier, art. 109), for G * twist = 1: the shear
// stresses along x and y at a point.
void rectangle_twist(double A, double B, double x, double y, double &tx, double &ty)
{
    const double c = 16 * B / (PI * PI), ax = std::fabs(x);
    tx = -2 * y;
    ty = 0;
    for (int n = 1, sign = 1; n < 1200; n += 2, sign = -sign) {
        const double k = n * PI / (2 * B), up = std::exp(k * (ax - A)), down = std::exp(-k * (ax + A)), all = 1 + std::exp(-2 * k * A), w = c * sign / ((double)n * n);
        if (up < 1e-18) break;
        tx += w * (up + down) / all * std::sin(k * y);
        ty += w * (up - down) / all * std::cos(k * y) * (x < 0 ? -1 : 1);
    }
}
double rectangle_J(double A, double B)
{
    double s = 0;
    for (int n = 1; n < 200; n += 2) s += std::tanh(n * PI * A / (2 * B)) / std::pow((double)n, 5);
    return 16 * A * B * B * B * (1.0 / 3 - 64 / std::pow(PI, 5) * B / A * s);
}

// Shear stresses of a force V along x in a ring or a disc (Love, Mathematical Theory of Elasticity, art. 229 - 231).
void round_shear(double ro, double ri, double nu, double I, double V, double x, double y, double &tx, double &ty)
{
    const double k = 0.75 + 0.5 * nu, a2 = ro * ro, b2 = ri * ri, r2 = x * x + y * y, C = V / (2 * (1 + nu) * I);
    double fx = -k * (a2 + b2) + 0.75 * (x * x - y * y), fy = -1.5 * x * y;
    if (b2 > 0) {
        const double B = -k * a2 * b2;
        fx += B * (1 / r2 - 2 * x * x / (r2 * r2));
        fy -= 2 * B * x * y / (r2 * r2);
    }
    tx = -C * (fx + 0.5 * nu * x * x + (1 - 0.5 * nu) * y * y);
    ty = -C * (fy + (2 + nu) * x * y);
}

// The shear stresses of the forces vy and vz at a point.
void section_shear(const BeamSection &s, double vy, double vz, double y, double z, double &ty, double &tz)
{
    ty = tz = 0;
    if (s.kind == BeamSection::RECT) {
        ty = 1.5 * vy / s.A * (1 - 4 * y * y / (s.a * s.a));
        tz = 1.5 * vz / s.A * (1 - 4 * z * z / (s.b * s.b));
    } else if (s.kind == BeamSection::CIRC && s.a != s.b) {
        ty = 4.0 / 3 * vy / s.A * (1 - 4 * y * y / (s.a * s.a));
        tz = 4.0 / 3 * vz / s.A * (1 - 4 * z * z / (s.b * s.b));
    } else if (s.kind != BeamSection::BOX) {
        const double ro = 0.5 * s.a, ri = s.kind == BeamSection::PIPE ? ro - s.wall : 0;
        double p, q;
        round_shear(ro, ri, s.nu, s.Iz, vy, y, z, p, q);
        ty += p;
        tz += q;
        round_shear(ro, ri, s.nu, s.Iy, vz, z, -y, p, q);
        tz += p;
        ty -= q;
    } else {
        // the force runs in the two walls along it and closes through the other two
        auto wall = [&](double v, double I, double h, double w, double p, double q, double &along, double &over) {
            const double in = 0.5 * h - s.wall;
            if (std::fabs(q) >= 0.5 * w - s.wall) {
                const double g = std::min(std::fabs(p), in);
                along += v / (2 * s.wall * I) * (w * s.wall * 0.5 * (h - s.wall) + s.wall * (in * in - g * g)) * (std::fabs(p) > in ? (0.5 * h - std::fabs(p)) / s.wall : 1.0);
            }
            if (std::fabs(p) >= in) over -= v / I * 0.5 * (h - s.wall) * std::clamp(q, -0.5 * (w - s.wall), 0.5 * (w - s.wall)) * (p < 0 ? -1 : 1);
        };
        wall(vy, s.Iz, s.a, s.b, y, z, ty, tz);
        wall(vz, s.Iy, s.b, s.a, z, y, tz, ty);
    }
}
} // namespace

void BeamSection::finish(double poisson)
{
    nu = poisson;
    spots.clear();
    auto rows = [&](auto &&twist) { // around the edge, and the middle
        const int n = 32;
        for (int k = 0; k < n; k++) {
            const double p = -0.5 + (double)k / n;
            for (const auto &at : {std::pair<double, double>{p, -0.5}, {0.5, p}, {-p, 0.5}, {-0.5, -p}}) {
                Spot q{at.first * a, at.second * b, 0, 0};
                twist(q);
                spots.push_back(q);
            }
        }
        if (kind == RECT) spots.push_back({0, 0, 0, 0});
    };
    if (kind == RECT) {
        A = a * b;
        Iz = a * a * a * b / 12;
        Iy = a * b * b * b / 12;
        const double la = 0.5 * std::max(a, b), lb = 0.5 * std::min(a, b);
        J = rectangle_J(la, lb);
        rows([&](Spot &q) {
            double p, r;
            if (a >= b) rectangle_twist(la, lb, q.y, q.z, q.ty, q.tz);
            else { rectangle_twist(la, lb, q.z, -q.y, p, r); q.tz = p; q.ty = -r; }
            q.ty /= J;
            q.tz /= J;
        });
        double p, r;
        rectangle_twist(la, lb, 0, lb, p, r);
        turn = std::fabs(p) / J;
        ky = kz = 10 * (1 + nu) / (12 + 11 * nu);
    } else if (kind == CIRC) {
        const double p = 0.5 * a, q = 0.5 * b;
        A = PI * p * q;
        Iz = PI * p * p * p * q / 4;
        Iy = PI * p * q * q * q / 4;
        J = PI * p * p * p * q * q * q / (p * p + q * q);
        turn = 2 / (PI * p * q * std::min(p, q));
        auto cowper = [&](double u, double v) { // u: half width along the force
            const double u2 = u * u, v2 = v * v;
            return 12 * (1 + nu) * u2 * (3 * u2 + v2) / ((40 + 37 * nu) * u2 * u2 + (16 + 10 * nu) * u2 * v2 + nu * v2 * v2);
        };
        ky = cowper(p, q);
        kz = cowper(q, p);
    } else if (kind == PIPE) {
        const double ro = 0.5 * a, ri = ro - wall, m2 = (ri / ro) * (ri / ro), s = (1 + m2) * (1 + m2);
        A = PI * (ro * ro - ri * ri);
        Iy = Iz = PI * (std::pow(ro, 4) - std::pow(ri, 4)) / 4;
        J = 2 * Iy;
        turn = ro / J;
        ky = kz = 6 * (1 + nu) * s / ((7 + 6 * nu) * s + (20 + 12 * nu) * m2);
    } else {
        const double ia = a - 2 * wall, ib = b - 2 * wall, h = a - wall, w = b - wall;
        A = a * b - ia * ib;
        Iz = (a * a * a * b - ia * ia * ia * ib) / 12;
        Iy = (a * b * b * b - ia * ib * ib * ib) / 12;
        J = 2 * h * h * w * w * wall / (h + w);
        turn = 1 / (2 * h * w * wall);
        rows([&](Spot &q) {
            const bool side = std::fabs(q.z) >= 0.5 * b * (1 - 1e-12); // a wall along y; a corner belongs to both
            (side ? q.ty : q.tz) = side ? (q.z > 0 ? -turn : turn) : (q.y > 0 ? turn : -turn);
        });
        auto cowper = [&](double depth, double width) {
            const double m = width / depth, n2 = m * m, m3 = m * m * m;
            return 10 * (1 + nu) * (1 + 3 * m) * (1 + 3 * m) / (12 + 72 * m + 150 * m * m + 90 * m3 + nu * (11 + 66 * m + 135 * m * m + 90 * m3) + 10 * n2 * ((3 + nu) * m + 3 * m * m));
        };
        ky = cowper(h, w);
        kz = cowper(w, h);
    }
}

bool beam_shape(const double *xa, const double *xb, const double *dir, double off_y, double off_z, BeamShape &s)
{
    for (int c = 0; c < 3; c++) s.R[0][c] = xb[c] - xa[c];
    s.L = unit(s.R[0]);
    if (!(s.L > 0)) return false;
    double d[3] = {dir[0], dir[1], dir[2]};
    if (!(unit(d) > 0)) return false;
    const double p = dot(d, s.R[0]);
    for (int c = 0; c < 3; c++) s.R[1][c] = d[c] - p * s.R[0][c];
    if (!(unit(s.R[1]) > 1e-6)) return false;
    cross(s.R[0], s.R[1], s.R[2]);
    for (int c = 0; c < 3; c++) s.o[c] = off_y * s.R[1][c] + off_z * s.R[2][c];
    return true;
}

BeamShape beam_moved(const BeamShape &s, const double *xa, const double *xb, const double *u)
{
    double a[3], b[3], th[3], v[3], w[3], dir[3], o[3];
    cross(u + 3, s.o, v);
    cross(u + 9, s.o, w);
    for (int c = 0; c < 3; c++) {
        a[c] = xa[c] + u[c] + v[c];
        b[c] = xb[c] + u[6 + c] + w[c];
        th[c] = 0.5 * (u[3 + c] + u[9 + c]);
    }
    cross(th, s.R[1], v);
    cross(th, s.o, w);
    for (int c = 0; c < 3; c++) { dir[c] = s.R[1][c] + v[c]; o[c] = s.o[c] + w[c]; }
    BeamShape m = s;
    if (!beam_shape(a, b, dir, 0, 0, m)) return s;
    for (int c = 0; c < 3; c++) m.o[c] = o[c];
    return m;
}

namespace {
struct Field { // displacement and rotation of the axis in local axes and their slopes, as rows over the 12 unknowns
    double u[3][12], du[3][12], r[3][12], dr[3][12];
};

void field(const BeamShape &s, double x, Field &f)
{
    double l[12][12] = {}; // u v w  du dv dw  r1 r2 r3  dr1 dr2 dr3 over the local unknowns
    l[0][0] = 1 - x;
    l[0][6] = x;
    l[3][0] = -1 / s.L;
    l[3][6] = 1 / s.L;
    l[6][3] = 1 - x;
    l[6][9] = x;
    l[9][3] = -1 / s.L;
    l[9][9] = 1 / s.L;
    for (int plane = 0; plane < 2; plane++) { // 0: v and the rotation about z; 1: w and minus the rotation about y
        const BeamSection &c = *s.s;
        const double I = plane ? c.Iy : c.Iz, k = plane ? c.kz : c.ky, L = s.L, p = s.slender ? 0 : 24 * (1 + c.nu) * I / (k * c.A * L * L), g = 1 / (1 + p);
        const double N[4] = {g * (((2 * x - 3) * x - p) * x) + 1, g * L * x * ((x - (2 + 0.5 * p)) * x + 1 + 0.5 * p), -g * (((2 * x - 3) * x - p) * x), g * L * x * ((x - (1 - 0.5 * p)) * x - 0.5 * p)};
        const double D[4] = {g * (6 * x * x - 6 * x - p) / L, g * (3 * x * x - (4 + p) * x + 1 + 0.5 * p), -g * (6 * x * x - 6 * x - p) / L, g * (3 * x * x - (2 - p) * x - 0.5 * p)};
        const double M[4] = {6 * g / L * x * (x - 1), g * ((3 * x - (4 + p)) * x) + 1, -6 * g / L * x * (x - 1), g * x * (3 * x - (2 - p))};
        const double E[4] = {6 * g / (L * L) * (2 * x - 1), g * (6 * x - (4 + p)) / L, -6 * g / (L * L) * (2 * x - 1), g * (6 * x - (2 - p)) / L};
        const int at[4] = {1 + plane, plane ? 4 : 5, 7 + plane, plane ? 10 : 11}, v = 1 + plane, r = plane ? 7 : 8;
        const double turn = plane ? -1 : 1;
        for (int i = 0; i < 4; i++) {
            const double q = i % 2 ? turn : 1;
            l[v][at[i]] = q * N[i];
            l[3 + v][at[i]] = q * D[i];
            l[r][at[i]] = turn * q * M[i];
            l[3 + r][at[i]] = turn * q * E[i];
        }
    }
    double(*rows[4])[12] = {f.u, f.du, f.r, f.dr};
    for (int k = 0; k < 12; k++) {
        double *g = rows[k / 3][k % 3];
        for (int e = 0; e < 2; e++) { // translation of the axis = that of the node + rotation x o
            double w[3], t[3], m[3];
            for (int c = 0; c < 3; c++) {
                w[c] = l[k][6 * e] * s.R[0][c] + l[k][6 * e + 1] * s.R[1][c] + l[k][6 * e + 2] * s.R[2][c];
                t[c] = l[k][6 * e + 3] * s.R[0][c] + l[k][6 * e + 4] * s.R[1][c] + l[k][6 * e + 5] * s.R[2][c];
            }
            cross(s.o, w, m);
            for (int c = 0; c < 3; c++) { g[6 * e + c] = w[c]; g[6 * e + 3 + c] = t[c] + m[c]; }
        }
    }
}
void square(double *K, double c, const double *p)
{
    if (c == 0) return;
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) K[12 * i + j] += c * p[i] * p[j];
}
void both(double *K, double c, const double *p, const double *q) // of 2 c p q
{
    if (c == 0) return;
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) K[12 * i + j] += c * (p[i] * q[j] + q[i] * p[j]);
}
} // namespace

void beam_stiffness(const BeamShape &s, double E, double nu, double *K)
{
    const BeamSection &c = *s.s;
    const double G = E / (2 * (1 + nu));
    std::fill(K, K + 144, 0.0);
    Field f;
    for (int g = 0; g < 4; g++) {
        const double w = WT[g] * s.L;
        field(s, AT[g], f);
        square(K, w * E * c.A, f.du[0]);
        square(K, w * G * c.J, f.dr[0]);
        square(K, w * E * c.Iz, f.dr[2]);
        square(K, w * E * c.Iy, f.dr[1]);
        if (s.slender) continue;
        double y[12], z[12];
        for (int i = 0; i < 12; i++) { y[i] = f.du[1][i] - f.r[2][i]; z[i] = f.du[2][i] + f.r[1][i]; }
        square(K, w * c.ky * G * c.A, y);
        square(K, w * c.kz * G * c.A, z);
    }
}

void beam_mass(const BeamShape &s, double density, const double *W, double *M)
{
    const BeamSection &c = *s.s;
    double Q[3][3]; // W in local axes
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            Q[i][j] = 0;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) Q[i][j] += s.R[i][a] * W[3 * a + b] * s.R[j][b];
        }
    std::fill(M, M + 144, 0.0);
    Field f;
    for (int g = 0; g < 4; g++) {
        const double w = WT[g] * s.L * density;
        field(s, AT[g], f);
        double y[3][12], z[3][12]; // rotation x e_y, rotation x e_z
        for (int i = 0; i < 12; i++) {
            y[0][i] = -f.r[2][i]; y[1][i] = 0; y[2][i] = f.r[0][i];
            z[0][i] = f.r[1][i]; z[1][i] = -f.r[0][i]; z[2][i] = 0;
        }
        for (int a = 0; a < 3; a++) {
            square(M, w * c.A * Q[a][a], f.u[a]);
            square(M, w * c.Iz * Q[a][a], y[a]);
            square(M, w * c.Iy * Q[a][a], z[a]);
            for (int b = 0; b < a; b++) {
                both(M, w * c.A * Q[a][b], f.u[a], f.u[b]);
                both(M, w * c.Iz * Q[a][b], y[a], y[b]);
                both(M, w * c.Iy * Q[a][b], z[a], z[b]);
            }
        }
    }
}

void beam_load(const BeamShape &s, const double *qa, const double *qb, const double *c, double *f)
{
    Field h;
    for (int g = 0; g < 4; g++) {
        const double w = WT[g] * s.L, x = AT[g];
        field(s, x, h);
        for (int a = 0; a < 3; a++) {
            double q = 0, m = 0;
            for (int k = 0; k < 3; k++) { q += s.R[a][k] * ((1 - x) * qa[k] + x * qb[k]); m += s.R[a][k] * c[k]; }
            for (int i = 0; i < 12; i++) f[i] += w * (q * h.u[a][i] + m * h.r[a][i]);
        }
    }
}

void beam_forces(const BeamShape &s, const double *f, BeamForces &a, BeamForces &b)
{
    double F[2][3], M[2][3];
    for (int e = 0; e < 2; e++) {
        double m[3];
        cross(s.o, f + 6 * e, m);
        for (int c = 0; c < 3; c++) m[c] = f[6 * e + 3 + c] - m[c];
        for (int k = 0; k < 3; k++) { F[e][k] = dot(s.R[k], f + 6 * e); M[e][k] = dot(s.R[k], m); }
    }
    a = {-F[0][0], -F[0][1], -F[0][2], -M[0][0], M[0][2], -M[0][1]};
    b = {F[1][0], F[1][1], F[1][2], M[1][0], -M[1][2], M[1][1]};
}

// The work of the stresses on the quadratic part of the strains, with the displacements u + r x (0, y, z) in the section.
void beam_geometric(const BeamShape &s, const BeamForces &a, const BeamForces &b, double *K)
{
    const BeamSection &c = *s.s;
    std::fill(K, K + 144, 0.0);
    Field f;
    for (int g = 0; g < 4; g++) {
        const double w = WT[g] * s.L, x = AT[g], L = s.L;
        field(s, x, f);
        const double n = (1 - x) * a.n + x * b.n, vy = (1 - x) * a.vy + x * b.vy, vz = (1 - x) * a.vz + x * b.vz, t = (1 - x) * a.t + x * b.t;
        auto moment = [&](double ma, double mb, double va, double vb) { // its slope is the shear force; what is left over goes in evenly
            return ma + L * x * (va + 0.5 * x * (vb - va)) + x * (mb - ma - 0.5 * L * (va + vb));
        };
        const double my = moment(a.my, b.my, a.vy, b.vy), mz = moment(a.mz, b.mz, a.vz, b.vz);
        square(K, w * n, f.du[1]);
        square(K, w * n, f.du[2]);
        square(K, w * n * (c.Iy + c.Iz) / c.A, f.dr[0]);
        if (!s.slender) { // Euler's column leaves these out; they are as small as the strain at buckling
            square(K, w * n, f.du[0]);
            square(K, w * n * c.Iz / c.A, f.dr[2]);
            square(K, w * n * c.Iy / c.A, f.dr[1]);
        }
        both(K, -w * my, f.du[0], f.dr[2]);
        both(K, w * my, f.du[2], f.dr[0]);
        both(K, w * mz, f.du[0], f.dr[1]);
        both(K, -w * mz, f.du[1], f.dr[0]);
        both(K, -w * vy, f.du[0], f.r[2]);
        both(K, w * vy, f.du[2], f.r[0]);
        both(K, w * vz, f.du[0], f.r[1]);
        both(K, -w * vz, f.du[1], f.r[0]);
        both(K, 0.5 * w * t, f.r[2], f.dr[1]);
        both(K, -0.5 * w * t, f.r[1], f.dr[2]);
    }
}

void beam_follower(const BeamShape &s, const double *q, double *K, const double (*ends)[9])
{
    double l[3];
    for (int k = 0; k < 3; k++) l[k] = dot(s.R[k], q);
    std::fill(K, K + 144, 0.0);
    Field f;
    for (int g = 0; g < 4; g++) {
        const double w = -0.5 * WT[g] * s.L;
        field(s, AT[g], f);
        for (int k = 1; k < 3; k++) {
            both(K, -w * l[k], f.u[0], f.du[k]);
            both(K, w * l[k], f.u[k], f.du[0]);
        }
        if (ends) continue;
        both(K, w * l[1], f.u[2], f.r[0]);
        both(K, -w * l[2], f.u[1], f.r[0]);
    }
    for (int e = 0; ends && e < 2; e++) {
        field(s, e, f);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double w = 0;
                for (int x = 0; x < 3; x++) w += s.R[i][x] * dot(ends[e] + 3 * x, s.R[j]);
                if (w != 0) both(K, 0.5 * w, f.u[i], f.u[j]);
            }
    }
}

void beam_pull(const BeamShape &s, const BeamForces &f, bool end_b, double P[9])
{
    const double sign = end_b ? -1 : 1;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            P[3 * i + j] = sign * ((f.n * s.R[0][i] + f.vy * s.R[1][i] + f.vz * s.R[2][i]) * s.o[j] + s.R[0][i] * (f.my * s.R[1][j] + f.mz * s.R[2][j]));
}

void beam_stress(const BeamShape &s, const BeamForces &f, double S[6])
{
    const BeamSection &c = *s.s;
    const double mean = f.n / c.A, gy = f.my / c.Iz, gz = f.mz / c.Iy;
    double best = -1, sx = 0, sy = 0, sz = 0;
    auto look = [&](double y, double z, double ty, double tz) {
        if (!s.slender) {
            double p, q;
            section_shear(c, f.vy, f.vz, y, z, p, q);
            ty += p;
            tz += q;
        }
        const double n = mean + gy * y + gz * z, v = n * n + 3 * (ty * ty + tz * tz);
        if (v > best) { best = v; sx = n; sy = ty; sz = tz; }
    };
    if (c.kind == BeamSection::RECT || c.kind == BeamSection::BOX) {
        if (s.slender)
            for (int k = 0; k < 4; k++) look(k & 1 ? 0.5 * c.a : -0.5 * c.a, k & 2 ? 0.5 * c.b : -0.5 * c.b, f.t * c.turn, 0);
        else
            for (const auto &p : c.spots) look(p.y, p.z, f.t * p.ty, f.t * p.tz);
    } else {
        const double p = 0.5 * c.a, q = 0.5 * c.b, far = std::hypot(p * gy, q * gz), ey = far > 0 ? p * p * gy / far : p, ez = far > 0 ? q * q * gz / far : 0;
        const bool pipe = c.kind == BeamSection::PIPE;
        auto edge = [&](double y, double z) {
            if (s.slender) look(y, z, f.t * c.turn, 0);
            else look(y, z, -2 * f.t * z / (pipe ? 2 * c.J : PI * p * q * q * q), 2 * f.t * y / (pipe ? 2 * c.J : PI * p * p * p * q));
        };
        edge(ey, ez);
        edge(-ey, -ez);
        if (!s.slender) {
            const double in = pipe ? 1 - c.wall / p : 0;
            for (int k = 0; k < 128; k++) {
                const double y = p * std::cos(k * PI / 64), z = q * std::sin(k * PI / 64);
                edge(y, z);
                if (pipe) edge(in * y, in * z);
            }
            if (!pipe) edge(0, 0);
        }
    }
    const double *x = s.R[0], *y = s.R[1], *z = s.R[2];
    static const int at[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {1, 2}, {2, 0}};
    for (int k = 0; k < 6; k++) {
        const int i = at[k][0], j = at[k][1];
        S[k] = sx * x[i] * x[j] + sy * (x[i] * y[j] + y[i] * x[j]) + sz * (x[i] * z[j] + z[i] * x[j]);
    }
}

} // namespace fs::thin
