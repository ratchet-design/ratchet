// Surface helpers shared by the contact and the thermal gap conductance: triangle quadrature, polygon clipping,
// face normal, area and free edges.
#pragma once

#include "nl_surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs {

// 7-point Dunavant Gauss quadrature on reference triangle (weights sum to 0.5, degree 5 exact).
struct TriGp7 { double xi, eta, w; };
static constexpr TriGp7 CONTACT_GP7[7] = {
    {1.0 / 3.0,          1.0 / 3.0,          0.5 * 0.2250000000000000},
    {0.7974269853530873, 0.1012865073234563, 0.5 * 0.1259391805448272},
    {0.1012865073234563, 0.7974269853530873, 0.5 * 0.1259391805448272},
    {0.1012865073234563, 0.1012865073234563, 0.5 * 0.1259391805448272},
    {0.0597158717897698, 0.4701420641051151, 0.5 * 0.1323941527885062},
    {0.4701420641051151, 0.0597158717897698, 0.5 * 0.1323941527885062},
    {0.4701420641051151, 0.4701420641051151, 0.5 * 0.1323941527885062}
};

// 6-point Dunavant Gauss quadrature on unit-area triangle (normalized weights sum to 1.0, degree 4 exact,
// all strictly interior positive weights; used on clipped STS mortar overlap sub-triangles).
static constexpr TriGp7 CONTACT_GP6_NORM[6] = {
    {0.8168475729804585, 0.0915762135097707, 0.1099517436553219},
    {0.0915762135097707, 0.8168475729804585, 0.1099517436553219},
    {0.0915762135097707, 0.0915762135097707, 0.1099517436553219},
    {0.1081030181680702, 0.4459484909159649, 0.2233815896780115},
    {0.4459484909159649, 0.1081030181680702, 0.2233815896780115},
    {0.4459484909159649, 0.4459484909159649, 0.2233815896780115}
};

// 2D point in slave reference triangle coordinates (xi, eta).
struct Pt2 { double u, v; };

// Sutherland-Hodgman clip of 2D triangle tri[3] against the reference triangle T = {u>=0, v>=0, 1-u-v>=0}.
// Returns number of polygon vertices written to out[0..5] (0 if empty) and unsigned 2D area in area_out.
inline int clip_tri_to_ref_tri(const Pt2 tri[3], Pt2 out[8], double &area_out)
{
    Pt2 buf_a[8], buf_b[8];
    int na = 3;
    for (int i = 0; i < 3; i++) buf_a[i] = tri[i];

    auto clip_plane = [](const Pt2 *in, int nin, Pt2 *dst, int plane) -> int {
        if (nin < 3) return 0;
        auto eval_f = [plane](const Pt2 &p) -> double {
            if (plane == 0) return p.u;
            if (plane == 1) return p.v;
            return 1.0 - p.u - p.v;
        };
        int nout = 0;
        for (int i = 0; i < nin; i++) {
            const Pt2 &A = in[i];
            const Pt2 &B = in[(i + 1) % nin];
            const double fa = eval_f(A);
            const double fb = eval_f(B);
            if (fa >= 0.0) {
                if (nout < 8) dst[nout++] = A;
                if (fb < 0.0) {
                    const double t = fa / (fa - fb);
                    if (nout < 8) dst[nout++] = {A.u + t * (B.u - A.u), A.v + t * (B.v - A.v)};
                }
            } else if (fb >= 0.0) {
                const double t = fa / (fa - fb);
                if (nout < 8) dst[nout++] = {A.u + t * (B.u - A.u), A.v + t * (B.v - A.v)};
            }
        }
        return nout;
    };

    int nb = clip_plane(buf_a, na, buf_b, 0);
    na = clip_plane(buf_b, nb, buf_a, 1);
    nb = clip_plane(buf_a, na, buf_b, 2);
    if (nb < 3) { area_out = 0.0; return 0; }

    // Deduplicate near-coincident consecutive vertices
    int nv = 0;
    for (int i = 0; i < nb; i++) {
        const Pt2 &p = buf_b[i];
        if (nv > 0) {
            const double du = p.u - out[nv - 1].u, dv = p.v - out[nv - 1].v;
            if (du * du + dv * dv < 1e-24) continue;
        }
        out[nv++] = p;
    }
    while (nv >= 2) {
        const double du = out[nv - 1].u - out[0].u, dv = out[nv - 1].v - out[0].v;
        if (du * du + dv * dv < 1e-24) nv--;
        else break;
    }
    if (nv < 3) { area_out = 0.0; return 0; }

    double a2 = 0.0;
    for (int i = 0; i < nv; i++) {
        const Pt2 &p = out[i], &q = out[(i + 1) % nv];
        a2 += p.u * q.v - q.u * p.v;
    }
    area_out = 0.5 * std::fabs(a2);
    if (area_out < 1e-11) { area_out = 0.0; return 0; }
    return nv;
}

// Project master face's 3 corners into slave face's affine (xi_s, eta_s) plane and clip against reference triangle.
inline int clip_master_on_slave(const double Xsf[18], const double Xmf[18], Pt2 poly[8], double &area_out)
{
    const double *s0 = Xsf + 0, *s1 = Xsf + 3, *s2 = Xsf + 6;
    const double e1[3] = {s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]};
    const double e2[3] = {s2[0] - s0[0], s2[1] - s0[1], s2[2] - s0[2]};
    const double g00 = dot3(e1, e1), g01 = dot3(e1, e2), g11 = dot3(e2, e2);
    const double det = g00 * g11 - g01 * g01;
    if (!(det > 1e-30)) { area_out = 0.0; return 0; }
    const double inv = 1.0 / det;
    Pt2 mtri[3];
    for (int k = 0; k < 3; k++) {
        const double *mk = Xmf + 3 * k;
        const double d[3] = {mk[0] - s0[0], mk[1] - s0[1], mk[2] - s0[2]};
        const double r0 = dot3(d, e1), r1 = dot3(d, e2);
        mtri[k].u = (g11 * r0 - g01 * r1) * inv;
        mtri[k].v = (-g01 * r0 + g00 * r1) * inv;
    }
    return clip_tri_to_ref_tri(mtri, poly, area_out);
}

// Points over a clipped polygon from clip_master_on_slave: emit(xi_s, eta_s, weight), the whole triangle with 7 points.
template <class Emit>
inline void for_each_clip_gp(const Pt2 *poly, int nv, double area_poly, Emit &&emit)
{
    if (nv == 3 && std::fabs(area_poly - 0.5) < 1e-11) {
        for (int g = 0; g < 7; g++) emit(CONTACT_GP7[g].xi, CONTACT_GP7[g].eta, CONTACT_GP7[g].w);
        return;
    }
    for (int t = 1; t < nv - 1; t++) {
        const Pt2 &A = poly[0], &B = poly[t], &C = poly[t + 1];
        const double sub_area = 0.5 * std::fabs((B.u - A.u) * (C.v - A.v) - (B.v - A.v) * (C.u - A.u));
        if (sub_area < 1e-11) continue;
        for (int g = 0; g < 6; g++) {
            const double ug = CONTACT_GP6_NORM[g].xi, vg = CONTACT_GP6_NORM[g].eta;
            const double wg = 1.0 - ug - vg;
            emit(wg * A.u + ug * B.u + vg * C.u,
                 wg * A.v + ug * B.v + vg * C.v,
                 sub_area * CONTACT_GP6_NORM[g].w);
        }
    }
}

// Compute unit outward face normal from a tri6 face's 3 corners (consistent with FS_TET10_FACE).
inline void face_corner_normal(const double Xf[18], double n_out[3], double &twice_area)
{
    const double e1[3] = {Xf[3] - Xf[0], Xf[4] - Xf[1], Xf[5] - Xf[2]};
    const double e2[3] = {Xf[6] - Xf[0], Xf[7] - Xf[1], Xf[8] - Xf[2]};
    cross3(e2, e1, n_out);
    twice_area = unit_or_zero(n_out);
}

inline double tri6_face_area(const double Xf[18])
{
    double area = 0.0;
    for (int g = 0; g < 7; g++) {
        double x[3], tx[3], te[3], n[3];
        tri6_eval(Xf, CONTACT_GP7[g].xi, CONTACT_GP7[g].eta, x, tx, te, n);
        double cr[3];
        cross3(te, tx, cr);
        area += CONTACT_GP7[g].w * std::sqrt(dot3(cr, cr));
    }
    return area;
}

inline uint64_t edge_key(int a, int b)
{
    const uint32_t lo = (uint32_t)std::min(a, b);
    const uint32_t hi = (uint32_t)std::max(a, b);
    return ((uint64_t)lo << 32) | (uint64_t)hi;
}

// Precompute free exterior edge bitmask per face of a surface:
// bit 0 = edge (0,1) [eta=0], bit 1 = edge (1,2) [xi+eta=1], bit 2 = edge (2,0) [xi=0].
inline std::vector<uint8_t> compute_free_edge_mask(const std::vector<Model::SurfFace> &faces)
{
    std::unordered_map<uint64_t, int> ecnt;
    ecnt.reserve(faces.size() * 4);
    for (const auto &f : faces) {
        ecnt[edge_key(f.nd[0], f.nd[1])]++;
        ecnt[edge_key(f.nd[1], f.nd[2])]++;
        ecnt[edge_key(f.nd[2], f.nd[0])]++;
    }
    std::vector<uint8_t> mask(faces.size(), 0);
    for (size_t i = 0; i < faces.size(); i++) {
        const auto &f = faces[i];
        uint8_t m = 0;
        if (ecnt[edge_key(f.nd[0], f.nd[1])] == 1) m |= 1u;
        if (ecnt[edge_key(f.nd[1], f.nd[2])] == 1) m |= 2u;
        if (ecnt[edge_key(f.nd[2], f.nd[0])] == 1) m |= 4u;
        mask[i] = m;
    }
    return mask;
}

// Bits 3 to 5 of the mask: corner 0 to 2 lies on a free edge, of this face or of another one.
inline void add_free_corners(const std::vector<Model::SurfFace> &faces, std::vector<uint8_t> &mask)
{
    std::unordered_set<int> rim;
    for (size_t i = 0; i < faces.size(); i++)
        for (int e = 0; e < 3; e++)
            if (mask[i] & (1u << e)) { rim.insert(faces[i].nd[e]); rim.insert(faces[i].nd[(e + 1) % 3]); }
    for (size_t i = 0; i < faces.size(); i++)
        for (int a = 0; a < 3; a++)
            if (rim.count(faces[i].nd[a])) mask[i] |= (uint8_t)(8u << a);
}

inline double compute_mean_edge(const std::vector<Model::SurfFace> &faces, const double *X)
{
    double sum_edge = 0.0;
    int n_edges = 0;
    for (const auto &f : faces) {
        const int c[3] = {f.nd[0], f.nd[1], f.nd[2]};
        for (int e = 0; e < 3; e++) {
            const double *pa = X + 3 * (size_t)c[e];
            const double *pb = X + 3 * (size_t)c[(e + 1) % 3];
            const double dx = pb[0] - pa[0], dy = pb[1] - pa[1], dz = pb[2] - pa[2];
            sum_edge += std::sqrt(dx * dx + dy * dy + dz * dz);
            n_edges++;
        }
    }
    return (n_edges > 0) ? (sum_edge / n_edges) : 1.0;
}

inline bool passes_free_edge_filter(const Tri6Proj &pr, const double p[3], uint8_t fem, double edge_tol)
{
    if (!fem) return true;
    const bool on_e0 = (pr.eta <= 1e-9);
    const bool on_e1 = (pr.xi + pr.eta >= 1.0 - 1e-9);
    const bool on_e2 = (pr.xi <= 1e-9);
    if (!((on_e0 && (fem & 1u)) || (on_e1 && (fem & 2u)) || (on_e2 && (fem & 4u)) ||
          (on_e2 && on_e0 && (fem & 8u)) || (on_e0 && on_e1 && (fem & 16u)) || (on_e1 && on_e2 && (fem & 32u)))) return true;
    const double rx = p[0] - pr.x[0], ry = p[1] - pr.x[1], rz = p[2] - pr.x[2];
    const double g = rx * pr.n_out[0] + ry * pr.n_out[1] + rz * pr.n_out[2];
    const double tx = rx - g * pr.n_out[0];
    const double ty = ry - g * pr.n_out[1];
    const double tz = rz - g * pr.n_out[2];
    return (tx * tx + ty * ty + tz * tz) <= edge_tol * edge_tol;
}

} // namespace fs
