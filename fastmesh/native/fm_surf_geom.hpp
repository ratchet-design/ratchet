// Curves and surfaces of a CAD solid, evaluated natively (positions, first and second derivatives).
//
// Every type of the public B-rep exchange format is here: line, circle, ellipse, parabola, hyperbola, Bezier,
// B-spline, trimmed and offset curves; plane, cylinder, cone, sphere, torus, extrusion, revolution, Bezier, B-spline,
// trimmed and offset surfaces. Parametrizations follow the format description
// (https://occt3d.com/dev/doc/overview/html/specification__brep_format.html). Basis functions: Piegl & Tiller, The NURBS
// Book, 2nd ed., sections 2.2-2.5 (recurrence and derivatives), written from the formulas.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace fms {

static constexpr double PI = 3.14159265358979323846;
static constexpr int MAXDEG = 25;  // the CAD kernel's own limit

struct V2 { double x, y; };
struct V3 { double x, y, z; };

static inline V2 operator+(V2 a, V2 b) { return {a.x + b.x, a.y + b.y}; }
static inline V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.y - b.y}; }
static inline V2 operator*(double s, V2 a) { return {s * a.x, s * a.y}; }
static inline double dot(V2 a, V2 b) { return a.x * b.x + a.y * b.y; }
static inline double cross(V2 a, V2 b) { return a.x * b.y - a.y * b.x; }
static inline double norm(V2 a) { return std::sqrt(dot(a, a)); }

static inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V3 operator*(double s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
static inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline double norm2(V3 a) { return dot(a, a); }
static inline double norm(V3 a) { return std::sqrt(dot(a, a)); }
static inline double dist(V3 a, V3 b) { return norm(a - b); }
static inline V3 unit(V3 a) { double n = norm(a); return n > 0 ? (1.0 / n) * a : V3{0, 0, 0}; }
static inline double clampd(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

struct Xf {  // affine map of a location, rows (r | t)
    double m[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
    bool id = true;
    V3 vec(V3 a) const {
        return {m[0][0] * a.x + m[0][1] * a.y + m[0][2] * a.z, m[1][0] * a.x + m[1][1] * a.y + m[1][2] * a.z,
                m[2][0] * a.x + m[2][1] * a.y + m[2][2] * a.z};
    }
    V3 pnt(V3 a) const { V3 r = vec(a); return {r.x + m[0][3], r.y + m[1][3], r.z + m[2][3]}; }
};
static inline Xf operator*(const Xf& a, const Xf& b) {
    if (a.id) return b;
    if (b.id) return a;
    Xf r; r.id = false;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j] + (j == 3 ? a.m[i][3] : 0.0);
    return r;
}
static inline Xf inverse(const Xf& a) {  // rigid or uniformly scaled
    if (a.id) return a;
    Xf r; r.id = false;
    double s2 = a.m[0][0] * a.m[0][0] + a.m[1][0] * a.m[1][0] + a.m[2][0] * a.m[2][0];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[j][i] / s2;
    for (int i = 0; i < 3; ++i) r.m[i][3] = -(r.m[i][0] * a.m[0][3] + r.m[i][1] * a.m[1][3] + r.m[i][2] * a.m[2][3]);
    return r;
}

// --- B-spline basis ---------------------------------------------------------------------------------------------------

// Knot span i with U[i] <= u < U[i+1], kept inside [p, n-1] (n poles): outside the domain the end span is extended.
static inline int find_span(const double* U, int n, int p, double u, int hint) {
    if (hint >= p && hint < n && U[hint] <= u && u < U[hint + 1]) return hint;
    if (u >= U[n]) { int i = n - 1; while (i > p && U[i] >= U[n]) --i; return i; }
    if (u <= U[p]) { int i = p; while (i < n - 1 && U[i + 1] <= U[p]) ++i; return i; }
    int lo = p, hi = n;
    while (hi - lo > 1) { int m = (lo + hi) / 2; if (u < U[m]) hi = m; else lo = m; }
    return lo;
}

// The p+1 basis functions of span i at u, and with nd >= 1, 2 their derivatives.
static inline void basis(const double* U, int i, double u, int p, int nd, double* N0, double* N1, double* N2) {
    double left[MAXDEG + 2], right[MAXDEG + 2], K[MAXDEG + 2], M[MAXDEG + 2];
    N0[0] = 1.0;
    for (int j = 1; j <= p; ++j) {
        if (nd >= 2 && j == p - 1) for (int r = 0; r < j; ++r) K[r] = N0[r];
        if (nd >= 1 && j == p) for (int r = 0; r < j; ++r) M[r] = N0[r];
        left[j] = u - U[i + 1 - j];
        right[j] = U[i + j] - u;
        double saved = 0.0;
        for (int r = 0; r < j; ++r) {
            double t = N0[r] / (right[r + 1] + left[j - r]);
            N0[r] = saved + right[r + 1] * t;
            saved = left[j - r] * t;
        }
        N0[j] = saved;
    }
    if (nd < 1) return;
    auto diff = [&](const double* lo, int q, double* out) {  // degree q-1 values -> derivatives of the degree q functions
        double prev = 0.0;
        for (int k = 0; k <= q; ++k) {
            double cur = k < q ? lo[k] / (U[i + k + 1] - U[i - q + k + 1]) : 0.0;
            out[k] = q * (prev - cur);
            prev = cur;
        }
    };
    if (p == 0) { N1[0] = 0; if (nd >= 2) N2[0] = 0; return; }
    diff(M, p, N1);
    if (nd < 2) return;
    if (p == 1) { N2[0] = N2[1] = 0; return; }
    double D[MAXDEG + 2];
    diff(K, p - 1, D);
    diff(D, p, N2);
}

// Knots with multiplicities -> flat knots; periodic input is unrolled so that the first span uses poles 0..p.
// Returns the number of poles of the unrolled form (0: the counts do not fit together).
static inline int flat_knots(const std::vector<double>& k, const std::vector<int>& mult, int deg, bool per, int npoles,
                             std::vector<double>& U) {
    U.clear();
    size_t nk = k.size();
    if (nk < 2 || deg < 1 || deg > MAXDEG) return 0;
    if (!per) {
        for (size_t i = 0; i < nk; ++i) for (int j = 0; j < mult[i]; ++j) U.push_back(k[i]);
        return (int)U.size() == npoles + deg + 1 ? npoles : 0;
    }
    std::vector<double> one;  // one period without the last knot
    for (size_t i = 0; i + 1 < nk; ++i) for (int j = 0; j < mult[i]; ++j) one.push_back(k[i]);
    int n = (int)one.size();
    if (n != npoles || n < 1) return 0;
    double T = k[nk - 1] - k[0];
    int m1 = mult[0];
    // flat index of the last copy of the first knot must be deg
    for (int i = -(deg - (m1 - 1)); i < n + deg + m1; ++i) {
        int q = i >= 0 ? i / n : -((-i + n - 1) / n);
        U.push_back(one[i - q * n] + q * T);
    }
    int np = n + deg - (m1 - 1);  // spans from U[deg] = first knot to U[np] = first knot + T
    while ((int)U.size() > np + deg + 1) U.pop_back();
    return (int)U.size() == np + deg + 1 ? np : 0;
}

// --- curves -----------------------------------------------------------------------------------------------------------

enum CurveType { C_LINE = 1, C_CIRCLE, C_ELLIPSE, C_PARABOLA, C_HYPERBOLA, C_BEZIER, C_BSPLINE, C_TRIM, C_OFFSET };

// One struct for 2D and 3D curves (2D curves have z = 0). Conics: o + r1 cos(t) x + r2 sin(t) y and relatives.
struct Curve {
    int type = 0;
    V3 o{0, 0, 0}, x{0, 0, 0}, y{0, 0, 0}, dir{0, 0, 0};  // line: o + t x. offset: dir = reference direction
    double r1 = 0, r2 = 0;                                // radii, focal length, offset distance
    bool rat = false, flat2 = false;                      // rational; 2D curve
    int deg = 0, np = 0;                                  // spline: degree, poles
    double period = 0;                                    // closed splines given as periodic
    std::vector<double> U, P;                             // flat knots, homogeneous poles (x w, y w, z w, w)
    std::shared_ptr<Curve> base;                          // trimmed, offset

    void eval(double t, int nd, V3* C, int* hint = nullptr) const {  // C[0..nd]: value and derivatives, nd <= 2
        switch (type) {
        case C_LINE:
            C[0] = o + t * x;
            if (nd >= 1) C[1] = x;
            if (nd >= 2) C[2] = {0, 0, 0};
            return;
        case C_CIRCLE: case C_ELLIPSE: {
            double c = std::cos(t), s = std::sin(t);
            V3 a = r1 * x, b = r2 * y, q = c * a + s * b;
            C[0] = o + q;
            if (nd >= 1) C[1] = c * b - s * a;
            if (nd >= 2) C[2] = -1.0 * q;
            return;
        }
        case C_PARABOLA:
            C[0] = o + (t * t / (4 * r1)) * x + t * y;
            if (nd >= 1) C[1] = (t / (2 * r1)) * x + y;
            if (nd >= 2) C[2] = (1 / (2 * r1)) * x;
            return;
        case C_HYPERBOLA: {
            double c = std::cosh(t), s = std::sinh(t);
            C[0] = o + (r1 * c) * x + (r2 * s) * y;
            if (nd >= 1) C[1] = (r1 * s) * x + (r2 * c) * y;
            if (nd >= 2) C[2] = (r1 * c) * x + (r2 * s) * y;
            return;
        }
        case C_BEZIER: case C_BSPLINE: return spline(t, nd, C, hint);
        case C_TRIM: return base->eval(t, nd, C, hint);
        case C_OFFSET: return offset(t, nd, C, hint);
        }
        C[0] = o;
        for (int k = 1; k <= nd; ++k) C[k] = {0, 0, 0};
    }
    V3 pos(double t, int* hint = nullptr) const { V3 c[1]; eval(t, 0, c, hint); return c[0]; }

    const Curve& root() const { return type == C_TRIM ? base->root() : *this; }

    // Parameters inside (a, b) where the curve is not smooth: the inner knots.
    void breaks(double a, double b, std::vector<double>& out) const {
        if (type == C_TRIM || type == C_OFFSET) return base->breaks(a, b, out);
        if (type != C_BSPLINE) return;
        double e = 1e-9 * (std::fabs(b - a) + 1e-300);
        for (size_t i = 0; i < U.size(); ++i)
            if (U[i] > a + e && U[i] < b - e && (out.empty() || U[i] > out.back() + e)) out.push_back(U[i]);
    }

    void transform(const Xf& T) {
        if (T.id) return;
        o = T.pnt(o); x = T.vec(x); y = T.vec(y); dir = T.vec(dir);
        for (size_t i = 0; i + 3 < P.size(); i += 4) {
            double w = P[i + 3];
            V3 p = T.vec({P[i], P[i + 1], P[i + 2]});
            P[i] = p.x + w * T.m[0][3]; P[i + 1] = p.y + w * T.m[1][3]; P[i + 2] = p.z + w * T.m[2][3];
        }
        if (base) { base = std::make_shared<Curve>(*base); base->transform(T); }
    }

private:
    void spline(double t, int nd, V3* C, int* hint) const {
        double N[3][MAXDEG + 2];
        if (period > 0 && (t < U[deg] || t > U[np])) t -= period * std::floor((t - U[deg]) / period);
        int i = find_span(U.data(), np, deg, t, hint ? *hint : -1);
        if (hint) *hint = i;
        basis(U.data(), i, t, deg, nd, N[0], N[1], N[2]);
        const double* p = &P[4 * (size_t)(i - deg)];
        double A[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (int k = 0; k <= nd; ++k) {
            double a[4] = {0, 0, 0, 0};
            for (int j = 0; j <= deg; ++j) for (int c = 0; c < 4; ++c) a[c] += N[k][j] * p[4 * j + c];
            for (int c = 0; c < 4; ++c) A[k][c] = a[c];
        }
        if (!rat) {
            for (int k = 0; k <= nd; ++k) C[k] = {A[k][0], A[k][1], A[k][2]};
            return;
        }
        double iw = 1.0 / A[0][3];
        C[0] = iw * V3{A[0][0], A[0][1], A[0][2]};
        if (nd >= 1) C[1] = iw * (V3{A[1][0], A[1][1], A[1][2]} - A[1][3] * C[0]);
        if (nd >= 2) C[2] = iw * (V3{A[2][0], A[2][1], A[2][2]} - (2 * A[1][3]) * C[1] - A[2][3] * C[0]);
    }

    void offset(double t, int nd, V3* C, int* hint) const {
        // 3D: base + d (T x dir) / |T x dir|; 2D: base + d (Ty, -Tx) / |T|
        V3 b[3];
        base->eval(t, nd >= 1 ? 2 : 1, b, hint);
        V3 ref = flat2 ? V3{0, 0, 1} : dir;
        V3 n = cross(b[1], ref);
        double l = norm(n);
        if (l < 1e-300) { C[0] = b[0]; for (int k = 1; k <= nd; ++k) C[k] = b[k]; return; }
        V3 e = (1.0 / l) * n;
        C[0] = b[0] + r1 * e;
        if (nd < 1) return;
        V3 dn = cross(b[2], ref);
        C[1] = b[1] + (r1 / l) * (dn - dot(dn, e) * e);
        if (nd < 2) return;
        double h = 1e-5 * std::max(1.0, std::fabs(t));  // second derivative of an offset needs a third one: difference
        V3 p[2], q[2];
        offset(t + h, 1, p, hint); offset(t - h, 1, q, hint);
        C[2] = (0.5 / h) * (p[1] - q[1]);
    }
};

// --- surfaces ---------------------------------------------------------------------------------------------------------

enum SurfType { S_PLANE = 1, S_CYLINDER, S_CONE, S_SPHERE, S_TORUS, S_EXTRUSION, S_REVOLUTION, S_BEZIER, S_BSPLINE, S_TRIM, S_OFFSET };

struct SurfPt { V3 p, u, v, uu, uv, vv; };  // position and derivatives

struct Surface {
    int type = 0;
    V3 o{0, 0, 0}, x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};  // elementary frame; extrusion: z = direction; revolution: axis o, z
    double r1 = 0, r2 = 0, sa = 0, ca = 1;              // radii; cone: sine and cosine of the half angle; offset: r1
    int pu = 0, pv = 0, nu = 0, nv = 0;                 // spline degrees and poles
    bool rat = false;
    double peru = 0, perv = 0;                          // period (0: not periodic)
    std::vector<double> U, V, P;                        // flat knots, homogeneous poles [iu][iv][4]
    std::shared_ptr<Curve> c;                           // extrusion, revolution
    std::shared_ptr<Surface> base;                      // trimmed, offset

    const Surface& root() const { return type == S_TRIM ? base->root() : *this; }

    // nd = 0: p; 1: p, u, v; 2: all. hint: two ints kept by the caller (last knot spans).
    void eval(double u, double v, int nd, SurfPt& s, int* hint = nullptr) const {
        switch (type) {
        case S_PLANE:
            s.p = o + u * x + v * y;
            if (nd >= 1) { s.u = x; s.v = y; }
            if (nd >= 2) s.uu = s.uv = s.vv = {0, 0, 0};
            return;
        case S_CYLINDER: {
            double cu = std::cos(u), su = std::sin(u);
            V3 e = cu * x + su * y;
            s.p = o + r1 * e + v * z;
            if (nd >= 1) { s.u = r1 * (cu * y - su * x); s.v = z; }
            if (nd >= 2) { s.uu = -r1 * e; s.uv = s.vv = {0, 0, 0}; }
            return;
        }
        case S_CONE: {
            double cu = std::cos(u), su = std::sin(u), r = r1 + v * sa;
            V3 e = cu * x + su * y, f = cu * y - su * x;
            s.p = o + r * e + (v * ca) * z;
            if (nd >= 1) { s.u = r * f; s.v = sa * e + ca * z; }
            if (nd >= 2) { s.uu = -r * e; s.uv = sa * f; s.vv = {0, 0, 0}; }
            return;
        }
        case S_SPHERE: {
            double cu = std::cos(u), su = std::sin(u), cv = std::cos(v), sv = std::sin(v);
            V3 e = cu * x + su * y, f = cu * y - su * x;
            s.p = o + (r1 * cv) * e + (r1 * sv) * z;
            if (nd >= 1) { s.u = (r1 * cv) * f; s.v = (r1 * cv) * z - (r1 * sv) * e; }
            if (nd >= 2) { s.uu = (-r1 * cv) * e; s.uv = (-r1 * sv) * f; s.vv = (-r1 * cv) * e - (r1 * sv) * z; }
            return;
        }
        case S_TORUS: {
            double cu = std::cos(u), su = std::sin(u), cv = std::cos(v), sv = std::sin(v), r = r1 + r2 * cv;
            V3 e = cu * x + su * y, f = cu * y - su * x;
            s.p = o + r * e + (r2 * sv) * z;
            if (nd >= 1) { s.u = r * f; s.v = (r2 * cv) * z - (r2 * sv) * e; }
            if (nd >= 2) { s.uu = -r * e; s.uv = (-r2 * sv) * f; s.vv = (-r2 * cv) * e - (r2 * sv) * z; }
            return;
        }
        case S_EXTRUSION: {
            V3 b[3];
            c->eval(u, nd, b, hint);
            s.p = b[0] + v * z;
            if (nd >= 1) { s.u = b[1]; s.v = z; }
            if (nd >= 2) { s.uu = b[2]; s.uv = s.vv = {0, 0, 0}; }
            return;
        }
        case S_REVOLUTION: {
            V3 b[3];
            c->eval(v, nd, b, hint);
            double cu = std::cos(u), su = std::sin(u);
            V3 w = b[0] - o; double a = dot(w, z);
            V3 e = w - a * z, f = cross(z, w);
            s.p = o + a * z + cu * e + su * f;
            if (nd >= 1) {
                s.u = cu * f - su * e;
                double a1 = dot(b[1], z);
                V3 e1 = b[1] - a1 * z, f1 = cross(z, b[1]);
                s.v = a1 * z + cu * e1 + su * f1;
                if (nd >= 2) {
                    s.uu = -1.0 * (cu * e + su * f);
                    s.uv = cu * f1 - su * e1;
                    double a2 = dot(b[2], z);
                    V3 e2 = b[2] - a2 * z, f2 = cross(z, b[2]);
                    s.vv = a2 * z + cu * e2 + su * f2;
                }
            }
            return;
        }
        case S_BEZIER: case S_BSPLINE: return spline(u, v, nd, s, hint);
        case S_TRIM: return base->eval(u, v, nd, s, hint);
        case S_OFFSET: return offset(u, v, nd, s, hint);
        }
        s = SurfPt{};
    }

    // Largest absolute principal curvature at a point evaluated with nd = 2 (0 where the surface has no normal).
    static double kmax(const SurfPt& s) {
        V3 n = cross(s.u, s.v);
        double E = dot(s.u, s.u), F = dot(s.u, s.v), G = dot(s.v, s.v), W2 = E * G - F * F;
        if (!(W2 > 1e-20 * E * G) || !(W2 > 0)) return 0.0;
        double il = 1.0 / std::sqrt(dot(n, n));
        double L = il * dot(s.uu, n), M = il * dot(s.uv, n), N = il * dot(s.vv, n);
        double H = 0.5 * (E * N - 2 * F * M + G * L) / W2, K = (L * N - M * M) / W2;
        return std::fabs(H) + std::sqrt(std::max(0.0, H * H - K));
    }

    void transform(const Xf& T) {
        if (T.id) return;
        o = T.pnt(o); x = T.vec(x); y = T.vec(y); z = T.vec(z);
        for (size_t i = 0; i + 3 < P.size(); i += 4) {
            double w = P[i + 3];
            V3 p = T.vec({P[i], P[i + 1], P[i + 2]});
            P[i] = p.x + w * T.m[0][3]; P[i + 1] = p.y + w * T.m[1][3]; P[i + 2] = p.z + w * T.m[2][3];
        }
        if (c) { c = std::make_shared<Curve>(*c); c->transform(T); }
        if (base) { base = std::make_shared<Surface>(*base); base->transform(T); }
        double s2 = T.m[0][0] * T.m[0][0] + T.m[1][0] * T.m[1][0] + T.m[2][0] * T.m[2][0];
        double det = dot(cross(V3{T.m[0][0], T.m[1][0], T.m[2][0]}, V3{T.m[0][1], T.m[1][1], T.m[2][1]}), V3{T.m[0][2], T.m[1][2], T.m[2][2]});
        if (type == S_OFFSET) r1 *= det < 0 ? -std::sqrt(s2) : std::sqrt(s2);
        if (type == S_REVOLUTION) z = det < 0 ? -1.0 * unit(z) : unit(z);  // f = z x w mirrors: turn the axis so that P(u, v) stays the image
    }

    double period_u() const {
        switch (type) {
        case S_CYLINDER: case S_CONE: case S_SPHERE: case S_TORUS: case S_REVOLUTION: return 2 * PI;
        case S_EXTRUSION: { const Curve& r = c->root(); return r.type == C_CIRCLE || r.type == C_ELLIPSE ? 2 * PI : r.period; }
        case S_TRIM: case S_OFFSET: return base->period_u();
        }
        return peru;
    }
    double period_v() const {
        switch (type) {
        case S_TORUS: return 2 * PI;
        case S_REVOLUTION: { const Curve& r = c->root(); return r.type == C_CIRCLE || r.type == C_ELLIPSE ? 2 * PI : r.period; }
        case S_TRIM: case S_OFFSET: return base->period_v();
        }
        return perv;
    }

private:
    void spline(double u, double v, int nd, SurfPt& s, int* hint) const {
        double Nu[3][MAXDEG + 2], Nv[3][MAXDEG + 2];
        if (peru > 0 && (u < U[pu] || u > U[nu])) u -= peru * std::floor((u - U[pu]) / peru);
        if (perv > 0 && (v < V[pv] || v > V[nv])) v -= perv * std::floor((v - V[pv]) / perv);
        int iu = find_span(U.data(), nu, pu, u, hint ? hint[0] : -1), iv = find_span(V.data(), nv, pv, v, hint ? hint[1] : -1);
        if (hint) { hint[0] = iu; hint[1] = iv; }
        basis(U.data(), iu, u, pu, nd, Nu[0], Nu[1], Nu[2]);
        basis(V.data(), iv, v, pv, nd, Nv[0], Nv[1], Nv[2]);
        double A[3][3][4];  // [du][dv]
        std::memset(A, 0, sizeof A);
        for (int k = 0; k <= pu; ++k) {
            const double* row = &P[4 * ((size_t)(iu - pu + k) * nv + (iv - pv))];
            double T[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
            for (int d = 0; d <= nd; ++d)
                for (int l = 0; l <= pv; ++l) {
                    double w = Nv[d][l];
                    for (int q = 0; q < 4; ++q) T[d][q] += w * row[4 * l + q];
                }
            for (int a = 0; a <= nd; ++a)
                for (int b = 0; a + b <= nd; ++b) {
                    double w = Nu[a][k];
                    for (int q = 0; q < 4; ++q) A[a][b][q] += w * T[b][q];
                }
        }
        auto X = [&](int a, int b) { return V3{A[a][b][0], A[a][b][1], A[a][b][2]}; };
        if (!rat) {
            s.p = X(0, 0);
            if (nd >= 1) { s.u = X(1, 0); s.v = X(0, 1); }
            if (nd >= 2) { s.uu = X(2, 0); s.uv = X(1, 1); s.vv = X(0, 2); }
            return;
        }
        double iw = 1.0 / A[0][0][3];
        s.p = iw * X(0, 0);
        if (nd < 1) return;
        double wu = A[1][0][3], wv = A[0][1][3];
        s.u = iw * (X(1, 0) - wu * s.p);
        s.v = iw * (X(0, 1) - wv * s.p);
        if (nd < 2) return;
        s.uu = iw * (X(2, 0) - (2 * wu) * s.u - A[2][0][3] * s.p);
        s.uv = iw * (X(1, 1) - wu * s.v - wv * s.u - A[1][1][3] * s.p);
        s.vv = iw * (X(0, 2) - (2 * wv) * s.v - A[0][2][3] * s.p);
    }

    void offset(double u, double v, int nd, SurfPt& s, int* hint) const {
        SurfPt b;
        base->eval(u, v, nd >= 1 ? 2 : 1, b, hint);
        V3 n = cross(b.u, b.v);
        double l = norm(n);
        if (l < 1e-300) { s = b; return; }
        V3 e = (1.0 / l) * n;
        s.p = b.p + r1 * e;
        if (nd < 1) return;
        V3 nu_ = cross(b.uu, b.v) + cross(b.u, b.uv), nv_ = cross(b.uv, b.v) + cross(b.u, b.vv);
        s.u = b.u + (r1 / l) * (nu_ - dot(nu_, e) * e);
        s.v = b.v + (r1 / l) * (nv_ - dot(nv_, e) * e);
        if (nd < 2) return;
        double hu = 1e-5 * std::max(1.0, std::fabs(u)), hv = 1e-5 * std::max(1.0, std::fabs(v));  // third derivatives: differences
        SurfPt a, d;
        offset(u + hu, v, 1, a, hint); offset(u - hu, v, 1, d, hint);
        s.uu = (0.5 / hu) * (a.u - d.u);
        V3 m = (0.5 / hu) * (a.v - d.v);
        offset(u, v + hv, 1, a, hint); offset(u, v - hv, 1, d, hint);
        s.vv = (0.5 / hv) * (a.v - d.v);
        s.uv = 0.5 * (m + (0.5 / hv) * (a.u - d.u));
    }
};

}  // namespace fms
