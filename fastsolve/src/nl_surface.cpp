// Shared quadratic tri6 surface geometry, BVH broad-phase, closest-point projection,
// and Augmented Lagrangian *TIE constraint contributor with exact Galerkin coarse-grid coupling.
#include "nl_surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <unordered_map>

namespace fs {
namespace {

// The four flat triangles of a tri6 face
static constexpr int SUB[4][3] = {{0, 3, 5}, {3, 1, 4}, {5, 4, 2}, {3, 4, 5}};
// Exact closest point (barycentric u=xi, v=eta) on flat 3D triangle (A, B, C) to point P (Ericson).
inline void closest_point_tri3(const double A[3], const double B[3], const double C[3], const double P[3],
                               double &u_out, double &v_out, double &d2_out)
{
    const double ab[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
    const double ac[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
    const double ap[3] = {P[0] - A[0], P[1] - A[1], P[2] - A[2]};
    const double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    double u = 0.0, v = 0.0;
    if (d1 <= 0.0 && d2 <= 0.0) {
        u = 0.0; v = 0.0;
    } else {
        const double bp[3] = {P[0] - B[0], P[1] - B[1], P[2] - B[2]};
        const double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
        if (d3 >= 0.0 && d4 <= d3) {
            u = 1.0; v = 0.0;
        } else {
            const double vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                const double den = d1 - d3;
                u = (den > 0.0) ? (d1 / den) : 0.0;
                v = 0.0;
            } else {
                const double cp[3] = {P[0] - C[0], P[1] - C[1], P[2] - C[2]};
                const double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
                if (d6 >= 0.0 && d5 <= d6) {
                    u = 0.0; v = 1.0;
                } else {
                    const double vb = d5 * d2 - d1 * d6;
                    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                        const double den = d2 - d6;
                        u = 0.0;
                        v = (den > 0.0) ? (d2 / den) : 0.0;
                    } else {
                        const double va = d3 * d6 - d5 * d4;
                        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
                            const double den = (d4 - d3) + (d5 - d6);
                            const double w = (den > 0.0) ? ((d4 - d3) / den) : 0.0;
                            u = 1.0 - w; v = w;
                        } else {
                            const double den = va + vb + vc;
                            const double inv = (den > 0.0) ? (1.0 / den) : 0.0;
                            u = vb * inv;
                            v = vc * inv;
                        }
                    }
                }
            }
        }
    }
    const double w0 = 1.0 - u - v;
    const double dx = w0 * A[0] + u * B[0] + v * C[0] - P[0];
    const double dy = w0 * A[1] + u * B[1] + v * C[1] - P[1];
    const double dz = w0 * A[2] + u * B[2] + v * C[2] - P[2];
    u_out = u;
    v_out = v;
    d2_out = dx * dx + dy * dy + dz * dz;
}

// Clamp (xi, eta) onto reference triangle T = {xi >= 0, eta >= 0, xi + eta <= 1} via Euclidean projection in 2D.
inline bool clamp_ref_tri(double &xi, double &eta)
{
    if (xi >= 0.0 && eta >= 0.0 && xi + eta <= 1.0) return false;
    // Project onto the closest boundary segment of T
    double best_d2 = 1e300, bxi = 0.0, beta = 0.0;
    auto try_pt = [&](double x, double y) {
        const double d2 = (x - xi) * (x - xi) + (y - eta) * (y - eta);
        if (d2 < best_d2) { best_d2 = d2; bxi = x; beta = y; }
    };
    // Edge eta = 0: xi in [0, 1]
    try_pt(std::clamp(xi, 0.0, 1.0), 0.0);
    // Edge xi = 0: eta in [0, 1]
    try_pt(0.0, std::clamp(eta, 0.0, 1.0));
    // Hypotenuse xi + eta = 1: s = 0.5*(1 + xi - eta) in [0, 1] -> (s, 1 - s)
    const double s = std::clamp(0.5 * (1.0 + xi - eta), 0.0, 1.0);
    try_pt(s, 1.0 - s);
    xi = bxi;
    eta = beta;
    return true;
}

// Exact 1D closest point on quadratic Lagrange edge (X_a, X_mid, X_b) for s in [0, 1]:
// e(s) = (1-s)(1-2s) X_a + 4s(1-s) X_mid + s(2s-1) X_b
inline void closest_point_quad_edge(const double Xa[3], const double Xm[3], const double Xb[3],
                                    const double P[3], double &s_out, double &d2_out)
{
    // Sample 5 points to avoid local minima on strongly curved arcs
    double best_s = 0.0, best_d2 = 1e300;
    auto eval_edge = [&](double s, double x[3], double dx[3], double ddx[3]) {
        const double w0 = (1.0 - s) * (1.0 - 2.0 * s);
        const double w1 = 4.0 * s * (1.0 - s);
        const double w2 = s * (2.0 * s - 1.0);
        const double dw0 = 4.0 * s - 3.0;
        const double dw1 = 4.0 - 8.0 * s;
        const double dw2 = 4.0 * s - 1.0;
        for (int i = 0; i < 3; i++) {
            x[i] = w0 * Xa[i] + w1 * Xm[i] + w2 * Xb[i];
            dx[i] = dw0 * Xa[i] + dw1 * Xm[i] + dw2 * Xb[i];
            ddx[i] = 4.0 * (Xa[i] - 2.0 * Xm[i] + Xb[i]);
        }
    };
    for (int k = 0; k <= 4; k++) {
        const double s = 0.25 * k;
        double x[3], dx[3], ddx[3];
        eval_edge(s, x, dx, ddx);
        const double r[3] = {x[0] - P[0], x[1] - P[1], x[2] - P[2]};
        const double d2 = dot3(r, r);
        if (d2 < best_d2) { best_d2 = d2; best_s = s; }
    }
    double s = best_s;
    for (int it = 0; it < 12; it++) {
        double x[3], dx[3], ddx[3];
        eval_edge(s, x, dx, ddx);
        const double r[3] = {x[0] - P[0], x[1] - P[1], x[2] - P[2]};
        const double g = dot3(r, dx);
        const double dxdx = dot3(dx, dx);
        double h = dxdx + dot3(r, ddx);
        if (!(h > 1e-12 * dxdx)) h = dxdx;
        if (!(h > 1e-30)) break;
        const double ds = -g / h;
        double sn = std::clamp(s + ds, 0.0, 1.0);
        if (std::fabs(sn - s) < 1e-14) { s = sn; break; }
        // Armijo-like safeguard
        double xn[3], dxn[3], ddxn[3];
        eval_edge(sn, xn, dxn, ddxn);
        const double rn[3] = {xn[0] - P[0], xn[1] - P[1], xn[2] - P[2]};
        const double d2n = dot3(rn, rn);
        if (d2n <= best_d2) {
            best_d2 = d2n;
            best_s = sn;
            s = sn;
        } else {
            double alpha = 0.5;
            bool imp = false;
            for (int ls = 0; ls < 6; ls++, alpha *= 0.5) {
                sn = std::clamp(s + alpha * ds, 0.0, 1.0);
                eval_edge(sn, xn, dxn, ddxn);
                const double rt[3] = {xn[0] - P[0], xn[1] - P[1], xn[2] - P[2]};
                const double d2t = dot3(rt, rt);
                if (d2t < best_d2) { best_d2 = d2t; best_s = sn; s = sn; imp = true; break; }
            }
            if (!imp) break;
        }
    }
    s_out = best_s;
    d2_out = best_d2;
}

inline double aabb_dist2(const double lo[3], const double hi[3], const double p[3])
{
    double d2 = 0.0;
    for (int i = 0; i < 3; i++) {
        if (p[i] < lo[i]) { const double t = lo[i] - p[i]; d2 += t * t; }
        else if (p[i] > hi[i]) { const double t = p[i] - hi[i]; d2 += t * t; }
    }
    return d2;
}

} // namespace

void tri6_eval(const double Xf[18], double xi, double eta, double x[3], double t_xi[3], double t_eta[3], double n_out[3])
{
    double N[6], dNx[6], dNe[6];
    tri6_shape(xi, eta, N, dNx, dNe);
    x[0] = x[1] = x[2] = 0.0;
    t_xi[0] = t_xi[1] = t_xi[2] = 0.0;
    t_eta[0] = t_eta[1] = t_eta[2] = 0.0;
    for (int a = 0; a < 6; a++) {
        const double *xa = Xf + 3 * a;
        const double na = N[a], dx = dNx[a], de = dNe[a];
        x[0] += na * xa[0];     x[1] += na * xa[1];     x[2] += na * xa[2];
        t_xi[0] += dx * xa[0];  t_xi[1] += dx * xa[1];  t_xi[2] += dx * xa[2];
        t_eta[0] += de * xa[0]; t_eta[1] += de * xa[1]; t_eta[2] += de * xa[2];
    }
    // FS_TET10_FACE has (t_xi x t_eta) pointing INWARD, so outward normal is (t_eta x t_xi)
    cross3(t_eta, t_xi, n_out);
    unit_or_zero(n_out);
}

void tri6_bezier_aabb(const double Xf[18], double lo[3], double hi[3])
{
    // Exact quadratic Bezier control points (convex hull contains the entire curved tri6 face):
    // corners B200=X0, B020=X1, B002=X2; edge controls B110=2*X3-0.5*(X0+X1), B011=2*X4-0.5*(X1+X2), B101=2*X5-0.5*(X2+X0)
    const double *X0 = Xf + 0, *X1 = Xf + 3, *X2 = Xf + 6;
    const double *X3 = Xf + 9, *X4 = Xf + 12, *X5 = Xf + 15;
    for (int i = 0; i < 3; i++) {
        const double b0 = X0[i], b1 = X1[i], b2 = X2[i];
        const double b3 = 2.0 * X3[i] - 0.5 * (b0 + b1);
        const double b4 = 2.0 * X4[i] - 0.5 * (b1 + b2);
        const double b5 = 2.0 * X5[i] - 0.5 * (b2 + b0);
        lo[i] = std::min({b0, b1, b2, b3, b4, b5});
        hi[i] = std::max({b0, b1, b2, b3, b4, b5});
    }
}

Tri6Proj tri6_closest_point(const double Xf[18], const double p[3])
{
    // Fast path for flat/straight-sided tri6 faces (midsides at exact edge midpoints):
    // 1 flat closest_point_tri3 call with exact constant outward normal, zero Newton iterations.
    const double *X0 = Xf + 0, *X1 = Xf + 3, *X2 = Xf + 6;
    const double *X3 = Xf + 9, *X4 = Xf + 12, *X5 = Xf + 15;
    const double e01[3] = {X1[0] - X0[0], X1[1] - X0[1], X1[2] - X0[2]};
    const double e02[3] = {X2[0] - X0[0], X2[1] - X0[1], X2[2] - X0[2]};
    const double e12[3] = {X2[0] - X1[0], X2[1] - X1[1], X2[2] - X1[2]};
    const double scale2 = dot3(e01, e01) + dot3(e02, e02) + dot3(e12, e12);
    double dev2 = 0.0;
    for (int i = 0; i < 3; i++) {
        const double d3 = X3[i] - 0.5 * (X0[i] + X1[i]);
        const double d4 = X4[i] - 0.5 * (X1[i] + X2[i]);
        const double d5 = X5[i] - 0.5 * (X2[i] + X0[i]);
        dev2 += d3 * d3 + d4 * d4 + d5 * d5;
    }
    if (dev2 <= 1e-24 * scale2) {
        double xi = 0.0, eta = 0.0, d2_cur = 1e300;
        closest_point_tri3(X0, X1, X2, p, xi, eta, d2_cur);
        const double w0 = 1.0 - xi - eta;
        double n_out[3];
        cross3(e02, e01, n_out);
        unit_or_zero(n_out);
        Tri6Proj out;
        out.xi = xi;
        out.eta = eta;
        for (int i = 0; i < 3; i++) {
            out.x[i] = w0 * X0[i] + xi * X1[i] + eta * X2[i];
            out.n_out[i] = n_out[i];
        }
        out.dist = std::sqrt(std::max(0.0, d2_cur));
        out.signed_gap = (p[0] - out.x[0]) * n_out[0] + (p[1] - out.x[1]) * n_out[1] + (p[2] - out.x[2]) * n_out[2];
        out.on_boundary = (xi <= 1e-11) || (eta <= 1e-11) || (xi + eta >= 1.0 - 1e-11);
        return out;
    }

    // Step 1: initial guess from the 4 flat sub-triangles (handles strongly curved tri6 faces!)
    static constexpr double UV[6][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {0.5, 0.0}, {0.5, 0.5}, {0.0, 0.5}};
    double xi = 1.0 / 3.0, eta = 1.0 / 3.0, best_init_d2 = 1e300;
    for (int s = 0; s < 4; s++) {
        const int i0 = SUB[s][0], i1 = SUB[s][1], i2 = SUB[s][2];
        double u = 0.0, v = 0.0, d2 = 1e300;
        closest_point_tri3(Xf + 3 * i0, Xf + 3 * i1, Xf + 3 * i2, p, u, v, d2);
        if (d2 < best_init_d2) {
            best_init_d2 = d2;
            const double w0 = 1.0 - u - v;
            xi  = w0 * UV[i0][0] + u * UV[i1][0] + v * UV[i2][0];
            eta = w0 * UV[i0][1] + u * UV[i1][1] + v * UV[i2][1];
        }
    }

    // Constant second derivatives of quadratic tri6
    double x_xx[3], x_yy[3], x_xy[3];
    for (int i = 0; i < 3; i++) {
        x_xx[i] = 4.0 * (Xf[0 + i] + Xf[3 + i] - 2.0 * Xf[9 + i]);
        x_yy[i] = 4.0 * (Xf[0 + i] + Xf[6 + i] - 2.0 * Xf[15 + i]);
        x_xy[i] = 4.0 * (Xf[0 + i] - Xf[9 + i] + Xf[12 + i] - Xf[15 + i]);
    }

    // Step 2: Projected 2D Newton-Raphson with Gauss-Newton safeguard
    double x[3], t_xi[3], t_eta[3], n_out[3];
    tri6_eval(Xf, xi, eta, x, t_xi, t_eta, n_out);
    double r[3] = {x[0] - p[0], x[1] - p[1], x[2] - p[2]};
    double d2_cur = dot3(r, r);
    bool touched_bnd = false;

    for (int it = 0; it < 14; it++) {
        const double g0 = dot3(r, t_xi);
        const double g1 = dot3(r, t_eta);
        const double m00 = dot3(t_xi, t_xi);
        const double m01 = dot3(t_xi, t_eta);
        const double m11 = dot3(t_eta, t_eta);
        double h00 = m00 + dot3(r, x_xx);
        double h01 = m01 + dot3(r, x_xy);
        double h11 = m11 + dot3(r, x_yy);
        double det = h00 * h11 - h01 * h01;
        const double mdet = m00 * m11 - m01 * m01;
        if (!(h00 > 1e-12 * m00) || !(det > 1e-12 * mdet)) {
            h00 = m00; h01 = m01; h11 = m11; det = mdet;
        }
        if (!(det > 1e-30)) break;
        const double inv = 1.0 / det;
        const double dxi  = -(h11 * g0 - h01 * g1) * inv;
        const double deta = -(-h01 * g0 + h00 * g1) * inv;
        if (dxi * dxi + deta * deta < 1e-26) break;

        double alpha = 1.0;
        bool moved = false;
        for (int ls = 0; ls < 8; ls++, alpha *= 0.5) {
            double xi_t = xi + alpha * dxi;
            double eta_t = eta + alpha * deta;
            const bool cl = clamp_ref_tri(xi_t, eta_t);
            double xt[3], tx[3], te[3], no[3];
            tri6_eval(Xf, xi_t, eta_t, xt, tx, te, no);
            const double rt[3] = {xt[0] - p[0], xt[1] - p[1], xt[2] - p[2]};
            const double d2t = dot3(rt, rt);
            if (d2t <= d2_cur + 1e-18 * std::max(1.0, d2_cur)) {
                const double step2 = (xi_t - xi) * (xi_t - xi) + (eta_t - eta) * (eta_t - eta);
                xi = xi_t; eta = eta_t;
                for (int i = 0; i < 3; i++) { x[i] = xt[i]; t_xi[i] = tx[i]; t_eta[i] = te[i]; n_out[i] = no[i]; r[i] = rt[i]; }
                d2_cur = d2t;
                if (cl) touched_bnd = true;
                moved = true;
                if (step2 < 1e-26) it = 100;
                break;
            }
        }
        if (!moved) { touched_bnd = true; break; }
    }

    // Step 3: If iterate touched or landed near the triangle boundary, verify exact 1D closest point on all 3 quadratic edges
    const bool near_bnd = touched_bnd || (xi <= 1e-9) || (eta <= 1e-9) || (xi + eta >= 1.0 - 1e-9);
    if (near_bnd) {
        double best_d2 = d2_cur, bxi = xi, beta = eta;
        bool on_edge = (xi <= 1e-11) || (eta <= 1e-11) || (xi + eta >= 1.0 - 1e-11);
        double s, d2e;
        // Edge 0: (0, 3, 1) -> (s, 0)
        closest_point_quad_edge(Xf + 0, Xf + 9, Xf + 3, p, s, d2e);
        if (d2e < best_d2 - 1e-20) { best_d2 = d2e; bxi = s; beta = 0.0; on_edge = true; }
        // Edge 1: (1, 4, 2) -> (1 - s, s)
        closest_point_quad_edge(Xf + 3, Xf + 12, Xf + 6, p, s, d2e);
        if (d2e < best_d2 - 1e-20) { best_d2 = d2e; bxi = 1.0 - s; beta = s; on_edge = true; }
        // Edge 2: (2, 5, 0) -> (0, 1 - s)
        closest_point_quad_edge(Xf + 6, Xf + 15, Xf + 0, p, s, d2e);
        if (d2e < best_d2 - 1e-20) { best_d2 = d2e; bxi = 0.0; beta = 1.0 - s; on_edge = true; }
        xi = bxi;
        eta = beta;
        touched_bnd = on_edge;
        tri6_eval(Xf, xi, eta, x, t_xi, t_eta, n_out);
        for (int i = 0; i < 3; i++) r[i] = x[i] - p[i];
        d2_cur = dot3(r, r);
    }

    Tri6Proj out;
    out.xi = xi;
    out.eta = eta;
    for (int i = 0; i < 3; i++) { out.x[i] = x[i]; out.n_out[i] = n_out[i]; }
    out.dist = std::sqrt(std::max(0.0, d2_cur));
    // Signed gap = (p - x) . n_out (> 0 outside, < 0 penetrating)
    out.signed_gap = (p[0] - x[0]) * n_out[0] + (p[1] - x[1]) * n_out[1] + (p[2] - x[2]) * n_out[2];
    out.on_boundary = touched_bnd;
    return out;
}

// ---------------------------------------------------------------- SurfaceBvh

int SurfaceBvh::build_rec(const std::vector<double> &flos, const std::vector<double> &fhis,
                          const std::vector<double> &fcen, int start, int count)
{
    const int idx = (int)nodes_.size();
    nodes_.emplace_back();
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    double clo[3] = {1e300, 1e300, 1e300}, chi[3] = {-1e300, -1e300, -1e300};
    for (int k = start; k < start + count; k++) {
        const int f = order_[(size_t)k];
        for (int i = 0; i < 3; i++) {
            lo[i] = std::min(lo[i], flos[3 * (size_t)f + i]);
            hi[i] = std::max(hi[i], fhis[3 * (size_t)f + i]);
            clo[i] = std::min(clo[i], fcen[3 * (size_t)f + i]);
            chi[i] = std::max(chi[i], fcen[3 * (size_t)f + i]);
        }
    }
    for (int i = 0; i < 3; i++) { nodes_[(size_t)idx].lo[i] = lo[i]; nodes_[(size_t)idx].hi[i] = hi[i]; }
    if (count <= 4) {
        nodes_[(size_t)idx].left = -1;
        nodes_[(size_t)idx].right = -1;
        nodes_[(size_t)idx].start = start;
        nodes_[(size_t)idx].count = count;
        return idx;
    }
    int axis = 0;
    double span = chi[0] - clo[0];
    if (chi[1] - clo[1] > span) { span = chi[1] - clo[1]; axis = 1; }
    if (chi[2] - clo[2] > span) { span = chi[2] - clo[2]; axis = 2; }
    const int mid = start + count / 2;
    std::nth_element(order_.begin() + start, order_.begin() + mid, order_.begin() + start + count,
                     [&](int a, int b) { return fcen[3 * (size_t)a + axis] < fcen[3 * (size_t)b + axis]; });
    const int l = build_rec(flos, fhis, fcen, start, mid - start);
    const int r = build_rec(flos, fhis, fcen, mid, start + count - mid);
    nodes_[(size_t)idx].left = l;
    nodes_[(size_t)idx].right = r;
    nodes_[(size_t)idx].start = start;
    nodes_[(size_t)idx].count = count;
    return idx;
}

void SurfaceBvh::build(const std::vector<Model::SurfFace> &faces, const double *X_cur)
{
    nodes_.clear();
    order_.clear();
    cones_.clear();
    const int F = (int)faces.size();
    if (F == 0) return;
    order_.resize((size_t)F);
    std::iota(order_.begin(), order_.end(), 0);
    std::vector<double> flos(3 * (size_t)F), fhis(3 * (size_t)F), fcen(3 * (size_t)F);
    double Xf[18];
    for (int f = 0; f < F; f++) {
        gather_face_coords(faces[(size_t)f], X_cur, Xf);
        double lo[3], hi[3];
        tri6_bezier_aabb(Xf, lo, hi);
        for (int i = 0; i < 3; i++) {
            flos[3 * (size_t)f + i] = lo[i];
            fhis[3 * (size_t)f + i] = hi[i];
            fcen[3 * (size_t)f + i] = 0.5 * (lo[i] + hi[i]);
        }
    }
    nodes_.reserve((size_t)(2 * F));
    build_rec(flos, fhis, fcen, 0, F);
}

void SurfaceBvh::keep_normals(const std::vector<Model::SurfFace> &faces, const double *X_cur)
{
    cones_.resize(nodes_.size());
    auto unit = [](double v[3]) {
        const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (int i = 0; i < 3; i++) v[i] /= l > 0.0 ? l : 1.0;
    };
    auto angle = [](const double a[3], const double b[3]) { return std::acos(std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0, 1.0)); };
    double Xf[18];
    for (int idx = (int)nodes_.size() - 1; idx >= 0; idx--) { // children before parents
        const Node &nd = nodes_[(size_t)idx];
        Cone c{{0.0, 0.0, 0.0}, 0.0, -1.0};
        if (nd.left < 0) {
            double n[16][3];
            int k = 0;
            for (int f = nd.start; f < nd.start + nd.count; f++) {
                gather_face_coords(faces[(size_t)order_[(size_t)f]], X_cur, Xf);
                for (const auto &t : SUB) { // the face as four flat triangles
                    double u[3], v[3];
                    for (int i = 0; i < 3; i++) { u[i] = Xf[3 * t[1] + i] - Xf[3 * t[0] + i]; v[i] = Xf[3 * t[2] + i] - Xf[3 * t[0] + i]; }
                    n[k][0] = u[1] * v[2] - u[2] * v[1]; n[k][1] = u[2] * v[0] - u[0] * v[2]; n[k][2] = u[0] * v[1] - u[1] * v[0];
                    unit(n[k]);
                    for (int i = 0; i < 3; i++) c.n[i] += n[k][i];
                    k++;
                }
            }
            unit(c.n);
            for (int i = 0; i < k; i++) c.angle = std::max(c.angle, angle(c.n, n[i]));
            c.angle = 1.5 * c.angle + 0.05; // inside a curved face the normal turns farther than between its flat triangles
        } else {
            const Cone &L = cones_[(size_t)nd.left], &R = cones_[(size_t)nd.right];
            for (int i = 0; i < 3; i++) c.n[i] = L.n[i] + R.n[i];
            unit(c.n);
            c.angle = std::max(angle(c.n, L.n) + L.angle, angle(c.n, R.n) + R.angle);
        }
        if (c.angle < 1.3) c.tan = std::tan(c.angle);
        cones_[(size_t)idx] = c;
    }
}

void SurfaceBvh::refit(const std::vector<Model::SurfFace> &faces, const double *X_cur)
{
    if (nodes_.empty()) { build(faces, X_cur); return; }
    if (!cones_.empty()) keep_normals(faces, X_cur);
    // Nodes were created in preorder, so reverse order visits children before parents!
    double Xf[18];
    for (int idx = (int)nodes_.size() - 1; idx >= 0; idx--) {
        Node &nd = nodes_[(size_t)idx];
        if (nd.left < 0) {
            double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
            for (int k = nd.start; k < nd.start + nd.count; k++) {
                gather_face_coords(faces[(size_t)order_[(size_t)k]], X_cur, Xf);
                double flo[3], fhi[3];
                tri6_bezier_aabb(Xf, flo, fhi);
                for (int i = 0; i < 3; i++) { lo[i] = std::min(lo[i], flo[i]); hi[i] = std::max(hi[i], fhi[i]); }
            }
            for (int i = 0; i < 3; i++) { nd.lo[i] = lo[i]; nd.hi[i] = hi[i]; }
        } else {
            const Node &L = nodes_[(size_t)nd.left];
            const Node &R = nodes_[(size_t)nd.right];
            for (int i = 0; i < 3; i++) {
                nd.lo[i] = std::min(L.lo[i], R.lo[i]);
                nd.hi[i] = std::max(L.hi[i], R.hi[i]);
            }
        }
    }
}

// The faces are visited in an order that depends on p alone, so a bound from the seed changes which are skipped, not
// which one is found. Of faces at the same distance, such as the two at an edge the point lies on, rounding picks one:
// the room lets all of them take part, as without a seed. It is far above the rounding of the coordinates.
template <class Accept, class Skip>
Tri6Proj SurfaceBvh::search(const std::vector<Model::SurfFace> &faces, const double *X_cur, const double p[3], double max_dist,
                            int seed, const Accept &accept, const Skip &skip) const
{
    Tri6Proj best;
    if (nodes_.empty()) return best;
    double best_d2 = (max_dist >= 1e140) ? 1e300 : (max_dist * max_dist);
    double room = 0.0;
    for (int a = 0; a < 3; a++) room += 1e-9 * std::max({std::fabs(p[a]), std::fabs(nodes_[0].lo[a]), std::fabs(nodes_[0].hi[a])});
    auto wider = [room](double d) { const double w = d * (1.0 + 1e-9) + room; return w * w; };
    double box_d2 = best_d2; // faces whose box is farther than this are not looked at
    double Xf[18];
    Tri6Proj pr_seed;
    if (seed >= 0) {
        gather_face_coords(faces[(size_t)seed], X_cur, Xf);
        pr_seed = tri6_closest_point(Xf, p);
        pr_seed.face_idx = seed;
        const double d2 = wider(pr_seed.dist);
        if (d2 < best_d2 && accept(seed, pr_seed)) box_d2 = best_d2 = d2;
    }
    int stack[128];
    int sp = 0;
    if (aabb_dist2(nodes_[0].lo, nodes_[0].hi, p) <= best_d2) stack[sp++] = 0;
    while (sp > 0) {
        const int at = stack[--sp];
        const Node &nd = nodes_[(size_t)at];
        if (aabb_dist2(nd.lo, nd.hi, p) > best_d2 || skip(at)) continue;
        if (nd.left < 0) {
            for (int k = nd.start; k < nd.start + nd.count; k++) {
                const int fi = order_[(size_t)k];
                Tri6Proj pr;
                if (fi == seed) pr = pr_seed;
                else {
                    gather_face_coords(faces[(size_t)fi], X_cur, Xf);
                    double lo[3], hi[3];
                    tri6_bezier_aabb(Xf, lo, hi);
                    if (aabb_dist2(lo, hi, p) > box_d2) continue;
                    pr = tri6_closest_point(Xf, p);
                    pr.face_idx = fi;
                }
                const double d2 = pr.dist * pr.dist;
                if (d2 < best_d2 && accept(fi, pr)) {
                    best_d2 = d2;
                    box_d2 = std::min(box_d2, wider(pr.dist));
                    best = pr;
                }
            }
        } else {
            const double dl = aabb_dist2(nodes_[(size_t)nd.left].lo, nodes_[(size_t)nd.left].hi, p);
            const double dr = aabb_dist2(nodes_[(size_t)nd.right].lo, nodes_[(size_t)nd.right].hi, p);
            // Push farther child first so nearer child is popped first (tightens best_d2 fastest)
            if (dl <= dr) {
                if (dr <= best_d2 && sp < 128) stack[sp++] = nd.right;
                if (dl <= best_d2 && sp < 128) stack[sp++] = nd.left;
            } else {
                if (dl <= best_d2 && sp < 128) stack[sp++] = nd.left;
                if (dr <= best_d2 && sp < 128) stack[sp++] = nd.right;
            }
        }
    }
    return best;
}

Tri6Proj SurfaceBvh::closest_point(const std::vector<Model::SurfFace> &faces, const double *X_cur,
                                   const double p[3], double max_dist, int seed) const
{
    return search(faces, X_cur, p, max_dist, seed, [](int, const Tri6Proj &) { return true; }, [](int) { return false; });
}

Tri6Proj SurfaceBvh::closest_point_if(const std::vector<Model::SurfFace> &faces, const double *X_cur,
                                      const double p[3], double max_dist,
                                      const std::function<bool(int, const Tri6Proj &)> &accept, int seed) const
{
    return search(faces, X_cur, p, max_dist, seed, accept, [](int) { return false; });
}

Tri6Proj SurfaceBvh::closest_point_over(const std::vector<Model::SurfFace> &faces, const double *X_cur, const double p[3], double max_dist,
                                        double tol, const std::function<bool(int, const Tri6Proj &)> &accept) const
{
    // A line from p along a normal of the node's cone has to meet the ball around its box.
    return search(faces, X_cur, p, max_dist, -1, accept, [&](int i) {
        if (cones_.empty() || cones_[(size_t)i].tan < 0.0) return false;
        const Node &nd = nodes_[(size_t)i];
        const Cone &c = cones_[(size_t)i];
        double r2 = 0.0, d2 = 0.0, along = 0.0;
        for (int k = 0; k < 3; k++) {
            const double r = 0.5 * (nd.hi[k] - nd.lo[k]), d = p[k] - 0.5 * (nd.hi[k] + nd.lo[k]);
            r2 += r * r; d2 += d * d; along += d * c.n[k];
        }
        const double r = std::sqrt(r2);
        return std::sqrt(std::max(0.0, d2 - along * along)) > r + c.tan * (std::fabs(along) + r) + tol;
    });
}

void SurfaceBvh::query_aabb(const double qlo[3], const double qhi[3], const std::function<void(int)> &cb) const
{
    if (nodes_.empty()) return;
    int stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const Node &nd = nodes_[(size_t)stack[--sp]];
        if (nd.hi[0] < qlo[0] || nd.lo[0] > qhi[0] ||
            nd.hi[1] < qlo[1] || nd.lo[1] > qhi[1] ||
            nd.hi[2] < qlo[2] || nd.lo[2] > qhi[2]) continue;
        if (nd.left < 0) {
            for (int k = nd.start; k < nd.start + nd.count; k++) cb(order_[(size_t)k]);
        } else {
            if (sp < 128) stack[sp++] = nd.right;
            if (sp < 128) stack[sp++] = nd.left;
        }
    }
}

// ---------------------------------------------------------------- build_model_ties

// master nodes and weights of a tie: the shape functions at pr, zero below rounding noise, their sum exactly 1
static void set_tie_master(Model::TiePair &tp, const Model::SurfFace &mf, const Tri6Proj &pr)
{
    double N[6], dNx[6], dNe[6], sum = 0.0;
    tri6_shape(pr.xi, pr.eta, N, dNx, dNe);
    for (int a = 0; a < 6; a++) {
        tp.master[a] = mf.nd[a];
        sum += tp.w[a] = std::fabs(N[a]) < 1e-15 ? 0.0 : N[a];
    }
    for (double &w : tp.w) w /= sum;
}

void build_model_ties(Model &m, const Deck &d)
{
    if (d.ties.empty()) return;
    std::unordered_map<std::string, int> surf_by_name;
    for (size_t i = 0; i < m.surfaces.size(); i++) surf_by_name[m.surfaces[i].name] = (int)i;

    // The dofs that supports hold, in the model or in any step: deck node -> bits
    std::unordered_map<int64_t, uint8_t> held;
    auto hold = [&](const std::vector<Deck::Bound> &bound) {
        for (const auto &b : bound) {
            uint8_t bits = 0;
            for (int dof = std::max(b.a, 1); dof <= std::min(b.b, 3); dof++) bits |= (uint8_t)(1u << (dof - 1));
            if (!bits) continue;
            auto set = d.nsets.find(b.name);
            if (set != d.nsets.end()) for (int64_t id : set->second) held[id] |= bits;
            else held[std::strtoll(b.name.c_str(), nullptr, 10)] |= bits;
        }
    };
    hold(d.bound);
    for (const auto &so : d.step_opts) hold(so.bound);
    struct Back { int slave_surf, master_surf; double tol; };
    std::vector<Back> backs;
    auto is_held = [&](int nd) { auto it = held.find(m.nid[(size_t)nd]); return it != held.end() && it->second == 7; };

    std::vector<char> slave_taken((size_t)m.n_nodes, 0);
    for (const auto &dt : d.ties) {
        auto sit = surf_by_name.find(dt.slave_surf);
        if (sit == surf_by_name.end()) fail("*TIE: slave surface '" + dt.slave_surf + "' does not exist");
        auto mit = surf_by_name.find(dt.master_surf);
        if (mit == surf_by_name.end()) fail("*TIE: master surface '" + dt.master_surf + "' does not exist");
        const auto &ssurf = m.surfaces[(size_t)sit->second];
        const auto &msurf = m.surfaces[(size_t)mit->second];
        if (msurf.is_node || msurf.faces.empty())
            fail("*TIE: master surface '" + dt.master_surf + "' must be a non-empty TYPE=ELEMENT surface");
        if (ssurf.nodes.empty()) continue;

        // Build master node bitmap (skip self-tying nodes that already belong to the master surface)
        std::vector<char> is_master((size_t)m.n_nodes, 0);
        for (int mn : msurf.nodes) is_master[(size_t)mn] = 1;

        // Typical master face edge length for automatic POSITION TOLERANCE (CalculiX default: 2.5%)
        double sum_edge = 0.0;
        int n_edges = 0;
        for (const auto &f : msurf.faces) {
            const int c[3] = {f.nd[0], f.nd[1], f.nd[2]};
            for (int e = 0; e < 3; e++) {
                const double *pa = &m.X[3 * (size_t)c[e]];
                const double *pb = &m.X[3 * (size_t)c[(e + 1) % 3]];
                const double dx = pb[0] - pa[0], dy = pb[1] - pa[1], dz = pb[2] - pa[2];
                sum_edge += std::sqrt(dx * dx + dy * dy + dz * dz);
                n_edges++;
            }
        }
        const double mean_edge = (n_edges > 0) ? (sum_edge / n_edges) : 1.0;
        const double tol = (dt.pos_tol > 0.0) ? dt.pos_tol : (0.025 * mean_edge);
        // Slightly inflate BVH search radius to avoid boundary-rounding misses right at tol
        const double search_tol = tol * (1.0 + 1e-9) + 1e-12;

        SurfaceBvh bvh;
        bvh.build(msurf.faces, m.X.data());

        // Parallel BVH closest-point queries into indexed array, followed by deterministic serial commit
        const int ns = (int)ssurf.nodes.size();
        std::vector<Tri6Proj> projs((size_t)ns);
#pragma omp parallel for schedule(dynamic, 16) if (ns > 256)
        for (int idx = 0; idx < ns; idx++) {
            const int snode = ssurf.nodes[(size_t)idx];
            if (slave_taken[(size_t)snode] || is_master[(size_t)snode]) continue;
            const double *p = &m.X[3 * (size_t)snode];
            projs[(size_t)idx] = bvh.closest_point(msurf.faces, m.X.data(), p, search_tol);
        }

        // Collect adjustments in a temporary buffer before applying so order within one *TIE doesn't perturb master
        struct PendingAdj { int nd; double x[3]; };
        std::vector<PendingAdj> adjs;
        adjs.reserve(ssurf.nodes.size());

        for (int idx = 0; idx < ns; idx++) {
            const int snode = ssurf.nodes[(size_t)idx];
            if (slave_taken[(size_t)snode] || is_master[(size_t)snode]) continue;
            const Tri6Proj &pr = projs[(size_t)idx];
            if (pr.face_idx < 0 || pr.dist > search_tol) { m.untied.push_back(snode); continue; }

            const auto &mf = msurf.faces[(size_t)pr.face_idx];
            Model::TiePair tp;
            tp.slave = snode;
            set_tie_master(tp, mf, pr);
            m.ties.push_back(tp);
            slave_taken[(size_t)snode] = 1;
            if (dt.adjust) adjs.push_back({snode, {pr.x[0], pr.x[1], pr.x[2]}});
        }

        for (const auto &adj : adjs) {
            m.X[3 * (size_t)adj.nd + 0] = adj.x[0];
            m.X[3 * (size_t)adj.nd + 1] = adj.x[1];
            m.X[3 * (size_t)adj.nd + 2] = adj.x[2];
        }
        if (std::any_of(ssurf.nodes.begin(), ssurf.nodes.end(), is_held)) backs.push_back({sit->second, mit->second, search_tol});
    }
    if (m.ties.empty()) return;
    m.has_tie = true;
    // A held slave node is not tied, so a master face that lies on held nodes would hang on nothing: its nodes follow the held faces.
    // A surface of nodes has none of its own: the held faces of elements at its held nodes.
    for (const Back &b : backs) {
        const auto &ssurf = m.surfaces[(size_t)b.slave_surf];
        std::vector<char> own((size_t)m.n_nodes, 0);
        for (int nd : ssurf.nodes) own[(size_t)nd] = 1;
        std::vector<Model::SurfFace> faces;
        auto add = [&](const Model::SurfFace &f) { if (std::all_of(f.nd, f.nd + 6, is_held)) faces.push_back(f); };
        for (const auto &f : ssurf.faces) add(f);
        if (ssurf.is_node)
            for (int e = 0; e < m.n_elems; e++) {
                const int *c = &m.tets[10 * (size_t)e];
                if (std::none_of(c, c + 10, [&](int nd) { return own[(size_t)nd]; })) continue;
                for (int k = 0; k < 4; k++) {
                    Model::SurfFace f;
                    f.elem = e;
                    f.face = k;
                    for (int a = 0; a < 6; a++) f.nd[a] = c[FS_TET10_FACE[k][a]];
                    if (std::any_of(f.nd, f.nd + 6, [&](int nd) { return own[(size_t)nd] && is_held(nd); })) add(f);
                }
            }
        if (faces.empty()) continue;
        SurfaceBvh bvh;
        bvh.build(faces, m.X.data());
        for (int nd : m.surfaces[(size_t)b.master_surf].nodes) {
            if (slave_taken[(size_t)nd] || own[(size_t)nd]) continue;
            const Tri6Proj pr = bvh.closest_point(faces, m.X.data(), &m.X[3 * (size_t)nd], b.tol);
            if (pr.face_idx < 0 || pr.dist > b.tol) continue;
            Model::TiePair tp;
            tp.slave = nd;
            tp.back = true;
            set_tie_master(tp, faces[(size_t)pr.face_idx], pr);
            m.ties.push_back(tp);
            slave_taken[(size_t)nd] = 1;
        }
    }
    if (d.eq.empty()) return;
    std::unordered_map<int, uint8_t> eq; // deck node -> dofs that are the first term of an *EQUATION
    for (const auto &e : d.eq)
        if (!e.node.empty() && e.dof[0] >= 1 && e.dof[0] <= 3) eq[e.node[0]] |= (uint8_t)(1u << (e.dof[0] - 1));
    for (auto &tp : m.ties) {
        auto it = eq.find(m.nid[tp.slave]);
        if (it != eq.end()) tp.eq = it->second;
    }
}

uint8_t tie_directions(const Model &m, const Model::TiePair &tp, const std::vector<char> &fixed)
{
    const int q = m.qn[tp.slave];
    if (q < 0) return 0; // node of a rigid body
    if (tp.back)
        for (int a = 0; a < 6; a++) {
            if (tp.w[a] == 0.0) continue;
            const int p = m.qn[tp.master[a]];
            if (p < 0 || !fixed[3 * (size_t)p] || !fixed[3 * (size_t)p + 1] || !fixed[3 * (size_t)p + 2]) return 0;
        }
    uint8_t dirs = 7;
    for (int d = 0; d < 3; d++) {
        if (!fixed[3 * (size_t)q + (size_t)d] && !(tp.eq >> d & 1)) continue;
        int g = d;
        if (m.has_transform) {
            const double *ax = &m.node_Q[9 * (size_t)q + 3 * (size_t)d];
            double best = -1.0;
            for (int a = 0; a < 3; a++)
                if ((dirs >> a & 1) && std::fabs(ax[a]) > best) { best = std::fabs(ax[a]); g = a; }
        }
        dirs &= (uint8_t)~(1u << g);
    }
    return dirs;
}

// ---------------------------------------------------------------- TieContributor, TieExact

namespace {

// Reference tet10 shape-function gradients at the 4 Gauss points (same formula as tet10_kernel.h, local to avoid touching it).
void tie_tet10_ref_grads4(double dN4[120])
{
    const double a = 0.5854101966249685, b = 0.1381966011250105;
    const double gp[4][3] = {{b, b, b}, {a, b, b}, {b, a, b}, {b, b, a}};
    for (int g = 0; g < 4; g++) {
        const double r = gp[g][0], s = gp[g][1], t = gp[g][2];
        const double l0 = 1.0 - r - s - t;
        double *d = dN4 + 30 * g;
        d[0]  = 1.0 - 4.0 * l0; d[1]  = 1.0 - 4.0 * l0; d[2]  = 1.0 - 4.0 * l0;
        d[3]  = 4.0 * r - 1.0;  d[4]  = 0.0;            d[5]  = 0.0;
        d[6]  = 0.0;            d[7]  = 4.0 * s - 1.0;  d[8]  = 0.0;
        d[9]  = 0.0;            d[10] = 0.0;            d[11] = 4.0 * t - 1.0;
        d[12] = 4.0 * (l0 - r); d[13] = -4.0 * r;       d[14] = -4.0 * r;
        d[15] = 4.0 * s;        d[16] = 4.0 * r;        d[17] = 0.0;
        d[18] = -4.0 * s;       d[19] = 4.0 * (l0 - s); d[20] = -4.0 * s;
        d[21] = -4.0 * t;       d[22] = -4.0 * t;       d[23] = 4.0 * (l0 - t);
        d[24] = 4.0 * t;        d[25] = 0.0;            d[26] = 4.0 * r;
        d[27] = 0.0;            d[28] = 4.0 * t;        d[29] = 4.0 * s;
    }
}

// Compute mean elastic diagonal stiffness per node (trace(K_ii) / 3) for elements touching any tagged node.
Vec compute_tie_node_stiffness(const Model &m, const std::vector<char> &need_node)
{
    Vec nd_k((size_t)m.n_nodes, 0.0);
    double dN4[120];
    tie_tet10_ref_grads4(dN4);
    for (int e = 0; e < m.n_elems; e++) {
        const int *c = &m.tets[10 * (size_t)e];
        bool hit = false;
        for (int a = 0; a < 10; a++) if (need_node[(size_t)c[a]]) { hit = true; break; }
        if (!hit) continue;
        double lam = m.lam, mu = m.mu;
        m.elem_lame(e, lam, mu);
        const double *ji = &m.jinv[36 * (size_t)e];
        const double *wd = &m.wdet[4 * (size_t)e];
        for (int g = 0; g < 4; g++) {
            const double w = wd[g];
            const double c_tr = w * (lam + 4.0 * mu) / 3.0; // (w*(lam+mu)*|g|^2 + 3*w*mu*|g|^2) / 3
            const double *dN = dN4 + 30 * g;
            const double *J = ji + 9 * g;
            for (int a = 0; a < 10; a++) {
                if (!need_node[(size_t)c[a]]) continue;
                const double d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
                const double g0 = d0 * J[0] + d1 * J[3] + d2 * J[6];
                const double g1 = d0 * J[1] + d1 * J[4] + d2 * J[7];
                const double g2 = d0 * J[2] + d1 * J[5] + d2 * J[8];
                nd_k[(size_t)c[a]] += c_tr * (g0 * g0 + g1 * g1 + g2 * g2);
            }
        }
    }
    return nd_k;
}

} // namespace

bool TieExact::build(const Model &m, const std::vector<char> &bc)
{
    order_.clear(); diag_node_.clear(); diag6_.clear(); c_slaves_.clear(); c_id_.clear(); c_terms_.clear(); c_on_.clear();
    id_.assign((size_t)m.n_nodes, -1);
    std::vector<int> raw_id((size_t)m.n_nodes, -1);
    std::vector<Entry> raw;
    raw.reserve(m.ties.size());
    for (const auto &tp : m.ties) {
        if (tp.slave < 0 || raw_id[(size_t)tp.slave] >= 0) continue; // the first tie of a node holds
        const uint8_t dirs = tie_directions(m, tp, bc);
        if (!dirs) continue;
        Entry e;
        e.slave = tp.slave;
        for (int d = 0; d < 3; d++) e.on[d] = dirs >> d & 1;
        for (int a = 0; a < 6; a++) {
            if (tp.master[a] < 0 || std::fabs(tp.w[a]) <= 1e-15) continue;
            if (tp.master[a] == tp.slave) return false;
            e.master[e.n] = tp.master[a];
            e.w[e.n++] = tp.w[a];
        }
        if (!e.n) continue;
        raw_id[(size_t)tp.slave] = (int)raw.size();
        raw.push_back(e);
    }
    if (raw.empty()) return false;

    // Masters first
    std::vector<char> state(raw.size(), 0); // 1 on the way, 2 done
    order_.reserve(raw.size());
    auto visit = [&](auto &&self, int i) -> bool {
        if (state[(size_t)i] == 2) return true;
        if (state[(size_t)i] == 1) return false;
        state[(size_t)i] = 1;
        for (int a = 0; a < raw[(size_t)i].n; a++) {
            const int k = raw_id[(size_t)raw[(size_t)i].master[a]];
            if (k >= 0 && !self(self, k)) return false;
        }
        state[(size_t)i] = 2;
        id_[(size_t)raw[(size_t)i].slave] = (int)order_.size();
        order_.push_back(raw[(size_t)i]);
        return true;
    };
    for (int i = 0; i < (int)raw.size(); i++) if (!visit(visit, i)) return false;

    set_fixed(bc);
    build_diag(m);
    return true;
}

void TieExact::set_fixed(const std::vector<char> &bc)
{
    fixed_ = bc;
    for (const Entry &e : order_)
        for (int d = 0; d < 3; d++) if (e.on[d]) fixed_[3 * (size_t)e.slave + (size_t)d] = 1;
}

bool TieExact::same_ties(const TieExact &o) const
{
    if (order_.size() != o.order_.size()) return false;
    for (size_t i = 0; i < order_.size(); i++) {
        const Entry &a = order_[i], &b = o.order_[i];
        if (a.slave != b.slave || a.n != b.n) return false;
        for (int d = 0; d < 3; d++) if (a.on[d] != b.on[d]) return false;
        for (int k = 0; k < a.n; k++) if (a.master[k] != b.master[k] || a.w[k] != b.w[k]) return false;
    }
    return true;
}

static void add_term(std::vector<TieTerm> &v, int q, int d, double w)
{
    if (w == 0.0) return;
    for (TieTerm &t : v) if (t.q == q) { t.w[d] += w; return; }
    TieTerm t; t.q = q; t.w[d] = w; v.push_back(t);
}

std::vector<std::vector<TieExact::Term>> TieExact::terms() const
{
    std::vector<std::vector<Term>> ex(order_.size());
    for (size_t i = 0; i < order_.size(); i++) {
        const Entry &e = order_[i];
        for (int d = 0; d < 3; d++) {
            if (!e.on[d]) { add_term(ex[i], e.slave, d, 1.0); continue; }
            for (int a = 0; a < e.n; a++) {
                const int k = id_[(size_t)e.master[a]];
                if (k < 0) add_term(ex[i], e.master[a], d, e.w[a]);
                else for (const Term &t : ex[(size_t)k]) add_term(ex[i], t.q, d, e.w[a] * t.w[d]);
            }
        }
    }
    return ex;
}

void TieExact::build_diag(const Model &m)
{
    const std::vector<std::vector<Term>> ex = terms();
    double dN4[120];
    tie_tet10_ref_grads4(dN4);
    std::vector<int> slot((size_t)m.n_nodes, -1);
    for (int el = 0; el < m.n_elems; el++) {
        const int *c = &m.tets[10 * (size_t)el];
        bool hit = false;
        for (int a = 0; a < 10; a++) hit |= id_[(size_t)c[a]] >= 0;
        if (!hit) continue;
        double lam = m.lam, mu = m.mu;
        m.elem_lame(el, lam, mu);
        const double *ji = &m.jinv[36 * (size_t)el], *wd = &m.wdet[4 * (size_t)el];
        double G[4][10][3];
        for (int g = 0; g < 4; g++) {
            const double *J = ji + 9 * g;
            for (int a = 0; a < 10; a++) {
                const double *d = dN4 + 30 * g + 3 * a;
                for (int i = 0; i < 3; i++) G[g][a][i] = d[0] * J[i] + d[1] * J[3 + i] + d[2] * J[6 + i];
            }
        }
        Term self[10];
        const Term *tv[10];
        int tn[10];
        for (int a = 0; a < 10; a++) {
            const int k = id_[(size_t)c[a]];
            if (k >= 0) { tv[a] = ex[(size_t)k].data(); tn[a] = (int)ex[(size_t)k].size(); continue; }
            self[a].q = c[a]; self[a].w[0] = self[a].w[1] = self[a].w[2] = 1.0;
            tv[a] = &self[a]; tn[a] = 1;
        }
        for (int a = 0; a < 10; a++)
            for (int b = 0; b < 10; b++) {
                if (id_[(size_t)c[a]] < 0 && id_[(size_t)c[b]] < 0) continue;
                double K[3][3];
                bool have = false;
                for (int x = 0; x < tn[a]; x++)
                    for (int y = 0; y < tn[b]; y++) {
                        const Term &ta = tv[a][x], &tb = tv[b][y];
                        if (ta.q != tb.q || (a == b && ta.q == c[a])) continue;
                        if (!have) {
                            have = true;
                            for (auto &r : K) r[0] = r[1] = r[2] = 0.0;
                            for (int g = 0; g < 4; g++) {
                                const double *ga = G[g][a], *gb = G[g][b], wl = wd[g] * lam, wm = wd[g] * mu;
                                const double dot = wm * (ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]);
                                for (int i = 0; i < 3; i++) {
                                    for (int j = 0; j < 3; j++) K[i][j] += wl * ga[i] * gb[j] + wm * ga[j] * gb[i];
                                    K[i][i] += dot;
                                }
                            }
                        }
                        int &sl = slot[(size_t)ta.q];
                        if (sl < 0) { sl = (int)diag_node_.size(); diag_node_.push_back(ta.q); diag6_.resize(diag6_.size() + 6, 0.0); }
                        double *D = &diag6_[6 * (size_t)sl];
                        static constexpr int R[6] = {0, 1, 2, 0, 1, 0}, C[6] = {0, 1, 2, 1, 2, 2};
                        for (int k = 0; k < 6; k++) D[k] += ta.w[R[k]] * K[R[k]][C[k]] * tb.w[C[k]];
                    }
            }
    }
}

void TieExact::build_coarse(const Coarse &co)
{
    const Model &mc = co.mc;
    const int nc = mc.nq_nodes;
    c_slaves_.clear(); c_terms_.clear(); c_on_.clear();
    c_id_.assign((size_t)nc, -1);
    std::vector<int> fine;
    for (int i = 0; i < (int)order_.size(); i++) {
        const int q = order_[(size_t)i].slave;
        if (co.c1[(size_t)q] < 0 || co.c2[(size_t)q] >= 0) continue;
        const int p = mc.qn[(size_t)co.c1[(size_t)q]];
        if (p < 0 || c_id_[(size_t)p] >= 0) continue;
        c_id_[(size_t)p] = (int)c_slaves_.size();
        c_slaves_.push_back(p);
        c_on_.push_back({order_[(size_t)i].on[0], order_[(size_t)i].on[1], order_[(size_t)i].on[2]});
        fine.push_back(i);
    }
    c_terms_.resize(c_slaves_.size());
    std::vector<char> state(c_slaves_.size(), 0);
    auto make = [&](auto &&self, int s) -> void {
        state[(size_t)s] = 1;
        const Entry &e = order_[(size_t)fine[(size_t)s]];
        std::vector<Term> v;
        for (int d = 0; d < 3; d++) if (!e.on[d]) add_term(v, c_slaves_[(size_t)s], d, 1.0);
        for (int a = 0; a < e.n; a++) {
            const int mq = e.master[a], ends[2] = {co.c1[(size_t)mq], co.c2[(size_t)mq]};
            const double w = ends[1] >= 0 ? 0.5 * e.w[a] : e.w[a];
            for (int z = 0; z < 2; z++) {
                const int p = ends[z] >= 0 ? mc.qn[(size_t)ends[z]] : -1;
                if (p < 0) continue;
                const int k = c_id_[(size_t)p];
                if (k >= 0 && state[(size_t)k] == 0) self(self, k);
                if (k >= 0 && state[(size_t)k] == 1) continue; // the end of a master edge that follows this node: left out
                for (int d = 0; d < 3; d++) {
                    if (!e.on[d]) continue;
                    if (k < 0) add_term(v, p, d, w);
                    else for (const Term &t : c_terms_[(size_t)k]) add_term(v, t.q, d, w * t.w[d]);
                }
            }
        }
        c_terms_[(size_t)s] = std::move(v);
        state[(size_t)s] = 2;
    };
    for (int s = 0; s < (int)c_slaves_.size(); s++) if (!state[(size_t)s]) make(make, s);
}

void TieExact::coarse_expand(double *ec) const
{
    for (size_t s = 0; s < c_slaves_.size(); s++)
        for (int d = 0; d < 3; d++) {
            if (!c_on_[s][(size_t)d]) continue;
            double v = 0.0;
            for (const Term &t : c_terms_[s]) if (t.w[d] != 0.0) v += t.w[d] * ec[3 * (size_t)t.q + (size_t)d];
            ec[3 * (size_t)c_slaves_[s] + (size_t)d] = v;
        }
}

void TieExact::coarse_restrict(double *rc) const
{
    for (size_t s = 0; s < c_slaves_.size(); s++)
        for (int d = 0; d < 3; d++) {
            if (!c_on_[s][(size_t)d]) continue;
            double &r = rc[3 * (size_t)c_slaves_[s] + (size_t)d];
            for (const Term &t : c_terms_[s]) if (t.w[d] != 0.0) rc[3 * (size_t)t.q + (size_t)d] += t.w[d] * r;
            r = 0.0;
        }
}

// Harmonic mean of what the slave node and its masters (weighted) have
template <class F> static double pair_stiffness(int slave, const int (&master)[6], const double (&w)[6], const F &of)
{
    const double ds = of(slave);
    double num = 0.0, den = 0.0;
    for (int a = 0; a < 6; a++) {
        const double aw = std::fabs(w[a]);
        if (aw > 0.0) { num += aw * of(master[a]); den += aw; }
    }
    const double dm = den > 0.0 ? num / den : ds;
    return ds > 0.0 && dm > 0.0 ? 2.0 * ds * dm / (ds + dm) : std::max(ds, dm);
}

void TieContributor::set_added_stiffness(const Vec *diag3)
{
    for (Pair &p : pairs_)
        p.k = p.k0 + (diag3 ? alpha_ * pair_stiffness(p.slave, p.master, p.w, [&](int k) {
            const double *d = diag3->data() + 6 * (size_t)k;
            return (d[0] + d[1] + d[2]) / 3.0; }) : 0.0);
}

TieContributor::TieContributor(const Model &m) : m_(m), sfix_(&m.fixed)
{
    if (m.ties.empty()) return;
    std::vector<char> need_node((size_t)m.n_nodes, 0);
    for (const auto &tp : m.ties) {
        need_node[(size_t)tp.slave] = 1;
        for (int a = 0; a < 6; a++) need_node[(size_t)tp.master[a]] = 1;
    }
    Vec nd_k = compute_tie_node_stiffness(m, need_node);

    const char *env_a = std::getenv("FS_NL_TIE_ALPHA");
    alpha_ = (env_a && *env_a) ? std::max(1.0, std::atof(env_a)) : 10.0;

    pairs_.reserve(m.ties.size());
    for (const auto &tp : m.ties) {
        Pair p;
        p.slave = tp.slave;
        for (int a = 0; a < 6; a++) { p.master[a] = tp.master[a]; p.w[a] = tp.w[a]; }
        const double kh = pair_stiffness(tp.slave, tp.master, tp.w, [&](int k) { return nd_k[(size_t)k]; });
        p.k = p.k0 = alpha_ * std::max(kh, 1e-12 * std::max(m.E, 1.0));
        pairs_.push_back(p);
    }
    lam_trial_.assign(3 * pairs_.size(), 0.0);
    lam_committed_.assign(3 * pairs_.size(), 0.0);
}

void TieContributor::begin_step(int step_idx, bool /*nlgeom*/, const std::vector<char> &step_fixed)
{
    sfix_ = &step_fixed;
    for (size_t i = 0; i < pairs_.size(); i++) {
        pairs_[i].active_dof = tie_directions(m_, m_.ties[i], step_fixed);
        pairs_[i].k = pairs_[i].k0;
    }
    look_for_unheld(step_idx, step_fixed);
}

// What the supports of the step do to the ties: counted in the trace. A static step with a part that is left without any hold ends here:
// the solve could end on an answer of no use, and next to a contact elsewhere in the model nothing else would notice.
void TieContributor::look_for_unheld(int step_idx, const std::vector<char> &fixed)
{
    int some = 0, off = 0, back = 0;
    for (size_t i = 0; i < pairs_.size(); i++) {
        const uint8_t on = pairs_[i].active_dof;
        if (m_.ties[i].back) back += on != 0;
        else if (!on) off++;
        else some += on != 7;
    }
    const char *tr = std::getenv("FS_NL_TRACE");
    if (tr && std::atoi(tr) != 0)
        std::fprintf(stderr, "  [TIE] held by supports: %d nodes in one or two directions, %d in all; %d nodes follow the held side\n", some, off, back);
    if (back && !said_) {
        said_ = true;
        std::fprintf(stderr, "fastsolve: note: A support holds a glued face. The part glued to it follows that face (%d nodes). CalculiX drops this connection, so its answer is another one.\n", back);
    }
    if (!off) return;
    if (step_idx >= 0 && step_idx < (int)m_.step_data.size() && (m_.step_data[(size_t)step_idx].dynamic || m_.step_data[(size_t)step_idx].is_frequency)) return;
    // Parts: what elements, ties, rigid bodies, equations and springs join. A contact may hold a part, so one with a contact is not named.
    std::vector<int> up((size_t)m_.n_nodes);
    for (int k = 0; k < m_.n_nodes; k++) up[(size_t)k] = k;
    auto root = [&](int a) { while (up[(size_t)a] != a) a = up[(size_t)a] = up[(size_t)up[(size_t)a]]; return a; };
    auto join = [&](int a, int b) { up[(size_t)root(a)] = root(b); };
    for (int e = 0; e < m_.n_elems; e++)
        for (int a = 1; a < 10; a++) join(m_.tets[10 * (size_t)e + (size_t)a], m_.tets[10 * (size_t)e]);
    for (const Pair &p : pairs_)
        if (p.active_dof) for (int a = 0; a < 6; a++) if (p.w[a] != 0.0) join(p.master[a], p.slave);
    for (int k = 0; k < m_.n_nodes; k++)
        if (m_.qn[(size_t)k] < 0 && !m_.slave_of.empty() && m_.slave_of[(size_t)k] >= 0) {
            const auto &s = m_.slaves[(size_t)m_.slave_of[(size_t)k]];
            join(k, m_.keep[(size_t)s.ref_q]);
            join(k, m_.keep[(size_t)s.rot_q]);
        }
    for (const auto &r : m_.C) for (const auto &t : r) join(m_.keep[(size_t)t.first / 3], m_.keep[(size_t)r[0].first / 3]);
    for (const auto &s : m_.springs) if (s.n1 >= 0 && s.n2 >= 0) join(s.n1, s.n2);
    std::vector<char> holds((size_t)m_.n_nodes, 0);
    for (int p = 0; p < m_.nq_nodes; p++)
        if (fixed[3 * (size_t)p] || fixed[3 * (size_t)p + 1] || fixed[3 * (size_t)p + 2]) holds[(size_t)root(m_.keep[(size_t)p])] = 1;
    for (const auto &s : m_.slip) if (s.fix) holds[(size_t)root(m_.keep[(size_t)s.q])] = 1;
    for (const auto &s : m_.springs) if (s.n1 >= 0 && s.n2 < 0) holds[(size_t)root(s.n1)] = 1;
    for (const auto &c : m_.contacts)
        for (int s : {c.slave_surf, c.master_surf}) if (s >= 0) for (int nd : m_.surfaces[(size_t)s].nodes) holds[(size_t)root(nd)] = 1;
    for (const Pair &p : pairs_)
        if (!p.active_dof && !holds[(size_t)root(p.master[0])])
            fail("Hold the whole face, or take the support off the glued face. Nonlinear step " + std::to_string(step_idx + 1) + ": A part of the model is not held (the one with node " +
                 std::to_string(m_.nid[(size_t)p.master[0]]) + "): it is tied only to nodes that a support or a rigid body holds, and such nodes follow no "
                 "tie. Make the held side the second surface of the *TIE, or hold whole faces of it.");
}

bool TieContributor::eval_force(const Vec &u_nodes, double /*load_factor*/, Vec &f_int_nodes, Vec & /*f_ext_nodes*/)
{
    if (exact_) return true;
    const double *up = u_nodes.data();
    double *fp = f_int_nodes.data();
    const double *lp = lam_trial_.data();
    const size_t np = pairs_.size();
    for (size_t idx = 0; idx < np; idx++) {
        const Pair &p = pairs_[idx];
        const double *us = up + 3 * (size_t)p.slave;
        double *fs = fp + 3 * (size_t)p.slave;
        const double k = p.k;
        const uint8_t mask = p.active_dof;
        for (int d = 0; d < 3; d++) {
            if (!(mask & (1u << d))) continue;
            const double um = master_value<3>(p, up, d);
            const double f = lp[3 * idx + (size_t)d] + k * (us[d] - um);
            fs[d] += f;
            for (int a = 0; a < 6; a++) {
                if (p.w[a] != 0.0) fp[3 * (size_t)p.master[a] + (size_t)d] -= p.w[a] * f;
            }
        }
    }
    return true;
}

void TieContributor::apply_tangent(const Vec & /*u_nodes*/, double /*load_factor*/, const Vec &du_nodes, Vec &y_nodes) const
{
    if (exact_) return;
    const double *dup = du_nodes.data();
    double *yp = y_nodes.data();
    const size_t np = pairs_.size();
    for (size_t idx = 0; idx < np; idx++) {
        const Pair &p = pairs_[idx];
        const double *dus = dup + 3 * (size_t)p.slave;
        double *ys = yp + 3 * (size_t)p.slave;
        const double k = p.k;
        const uint8_t mask = p.active_dof;
        for (int d = 0; d < 3; d++) {
            if (!(mask & (1u << d))) continue;
            const double dum = master_value<3>(p, dup, d);
            const double df = k * (dus[d] - dum);
            ys[d] += df;
            for (int a = 0; a < 6; a++) {
                if (p.w[a] != 0.0) yp[3 * (size_t)p.master[a] + (size_t)d] -= p.w[a] * df;
            }
        }
    }
}

bool TieContributor::apply_tangent_f32_4(const float *u4, float *f4) const
{
    if (exact_) return true;
    const size_t np = pairs_.size();
    for (size_t idx = 0; idx < np; idx++) {
        const Pair &p = pairs_[idx];
        const float *us = u4 + 4 * (size_t)p.slave;
        float *fs = f4 + 4 * (size_t)p.slave;
        const float k = (float)p.k;
        const uint8_t mask = p.active_dof;
        for (int d = 0; d < 3; d++) {
            if (!(mask & (1u << d))) continue;
            const float dum = master_value<4>(p, u4, d);
            const float df = k * (us[d] - dum);
            fs[d] += df;
            for (int a = 0; a < 6; a++) {
                if (p.w[a] != 0.0) f4[4 * (size_t)p.master[a] + (size_t)d] -= (float)p.w[a] * df;
            }
        }
    }
    return true;
}

void TieContributor::add_diag_stride(size_t stride, double *dp) const
{
    if (exact_) return;
    for (const auto &p : pairs_) {
        const double k = p.k;
        const uint8_t mask = p.active_dof;
        for (int d = 0; d < 3; d++) {
            if (!(mask & (1u << d))) continue;
            dp[stride * (size_t)p.slave + (size_t)d] += k;
            for (int a = 0; a < 6; a++) {
                if (p.w[a] != 0.0) dp[stride * (size_t)p.master[a] + (size_t)d] += k * p.w[a] * p.w[a];
            }
        }
    }
}

double TieContributor::max_gap(const Vec &u_nodes) const
{
    const double *up = u_nodes.data();
    double mg = 0.0;
    for (const auto &p : pairs_) {
        const double *us = up + 3 * (size_t)p.slave;
        const uint8_t mask = p.active_dof;
        for (int d = 0; d < 3; d++) {
            if (!(mask & (1u << d))) continue;
            const double um = master_value<3>(p, up, d);
            mg = std::max(mg, std::fabs(us[d] - um));
        }
    }
    return mg;
}

bool TieContributor::augment(const Vec &u_nodes, double u_ref, double tol)
{
    if (exact_ || pairs_.empty()) return false;
    const double mg = max_gap(u_nodes);
    const double scale = std::max(u_ref, 1e-12);
    if (mg <= tol * scale) return false;

    const double *up = u_nodes.data();
    double *lp = lam_trial_.data();
    const size_t np = pairs_.size();
    for (size_t idx = 0; idx < np; idx++) {
        const Pair &p = pairs_[idx];
        const double *us = up + 3 * (size_t)p.slave;
        const double k = p.k;
        const uint8_t mask = p.active_dof;
        for (int d = 0; d < 3; d++) {
            if (!(mask & (1u << d))) continue;
            const double um = master_value<3>(p, up, d);
            lp[3 * idx + (size_t)d] += k * (us[d] - um);
        }
    }
    return true;
}

void TieContributor::commit()
{
    lam_committed_ = lam_trial_;
}

void TieContributor::rollback()
{
    lam_trial_ = lam_committed_;
}

void TieContributor::node_blocks(const std::function<void(int, int, const double *)> &add) const
{
    for (const auto &p : pairs_) {
        int nd[7] = {p.slave}, n = 1;
        double w[7] = {1.0};
        for (int a = 0; a < 6; a++)
            if (p.w[a] != 0.0) { nd[n] = p.master[a]; w[n++] = -p.w[a]; }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                double K[9] = {0};
                for (int d = 0; d < 3; d++)
                    if (p.active_dof & (1u << d)) K[4 * d] = p.k * w[i] * w[j];
                add(nd[i], nd[j], K);
            }
    }
}

void TieContributor::collect_coarse_pairs(const Coarse &co, std::vector<std::pair<int, int>> &out_pairs) const
{
    int cn[16];
    for (const auto &p : pairs_) {
        int n = 0;
        push_coarse_nodes(m_, co, p.slave, cn, n, 16);
        for (int a = 0; a < 6; a++) if (p.w[a] != 0.0) push_coarse_nodes(m_, co, p.master[a], cn, n, 16);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                out_pairs.push_back({cn[i], cn[j]});
    }
}

void TieContributor::assemble_coarse(const Coarse &co, bool /*spd_fallback*/,
                                     const std::function<void(int, int, const double *)> &add_block) const
{
    const Model &mc = co.mc;
    const std::vector<char> &sf = *sfix_;
    int cn[16];
    double cw[3][16];
    for (const auto &p : pairs_) {
        int n = 0;
        auto accum_fine = [&](int fnode, double alpha) {
            if (alpha == 0.0) return;
            const int fq = m_.qn[fnode];
            if (fq < 0) return;
            const int c1 = co.c1[fq], c2 = co.c2[fq];
            const double pw = (c2 >= 0) ? (0.5 * alpha) : alpha;
            auto add_c = [&](int cnode, double val) {
                if (cnode < 0) return;
                const int cq = mc.qn[cnode];
                if (cq < 0) return;
                int pos = -1;
                for (int i = 0; i < n; i++) if (cn[i] == cq) { pos = i; break; }
                if (pos < 0) {
                    if (n >= 16) return;
                    pos = n++;
                    cn[pos] = cq;
                    cw[0][pos] = cw[1][pos] = cw[2][pos] = 0.0;
                }
                for (int d = 0; d < 3; d++) {
                    if (!sf[3 * (size_t)fq + (size_t)d]) cw[d][pos] += val;
                }
            };
            add_c(c1, pw);
            if (c2 >= 0) add_c(c2, pw);
        };
        accum_fine(p.slave, 1.0);
        for (int a = 0; a < 6; a++) accum_fine(p.master[a], -p.w[a]);

        const double k = p.k;
        const uint8_t mask = p.active_dof;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double blk[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                if (mask & 1u) blk[0] = k * cw[0][i] * cw[0][j];
                if (mask & 2u) blk[4] = k * cw[1][i] * cw[1][j];
                if (mask & 4u) blk[8] = k * cw[2][i] * cw[2][j];
                if (blk[0] != 0.0 || blk[4] != 0.0 || blk[8] != 0.0) {
                    add_block(cn[i], cn[j], blk);
                }
            }
        }
    }
}

} // namespace fs
