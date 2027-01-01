// Contact contributor, with friction, for *CONTACT PAIR / *SURFACE INTERACTION / *SURFACE BEHAVIOR.
#include "nl_contact.hpp"
#include "spin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace fs {
namespace {

// A face as a polynomial: x = c + a xi + b eta + xx xi^2 / 2 + xy xi eta + yy eta^2 / 2, for four points at once
typedef double d4 __attribute__((vector_size(32)));
typedef long long l4 __attribute__((vector_size(32)));
inline d4 all4(double v) { return d4{v, v, v, v}; }
inline d4 sqrt4(d4 v) { for (int k = 0; k < 4; k++) v[k] = std::sqrt(v[k]); return v; }
inline bool any4(l4 v) { return (v[0] | v[1] | v[2] | v[3]) != 0; }

struct Face4 {
    double c[3], a[3], b[3], xx[3], xy[3], yy[3];
    explicit Face4(const double X[18])
    {
        for (int i = 0; i < 3; i++) {
            c[i] = X[i];
            a[i] = 4.0 * X[9 + i] - 3.0 * X[i] - X[3 + i];
            b[i] = 4.0 * X[15 + i] - 3.0 * X[i] - X[6 + i];
            xx[i] = 4.0 * (X[i] + X[3 + i] - 2.0 * X[9 + i]);
            yy[i] = 4.0 * (X[i] + X[6 + i] - 2.0 * X[15 + i]);
            xy[i] = 4.0 * (X[i] - X[9 + i] + X[12 + i] - X[15 + i]);
        }
    }
    void at(d4 u, d4 v, d4 x[3], d4 tu[3], d4 tv[3]) const
    {
        for (int i = 0; i < 3; i++) {
            const d4 hu = 0.5 * xx[i] * u + xy[i] * v, hv = 0.5 * yy[i] * v;
            x[i] = c[i] + u * (a[i] + hu) + v * (b[i] + hv);
            tu[i] = a[i] + xx[i] * u + xy[i] * v;
            tv[i] = b[i] + xy[i] * u + yy[i] * v;
        }
    }
};

inline d4 dot4(const d4 p[3], const d4 q[3]) { return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]; }
inline d4 normal4(const d4 tu[3], const d4 tv[3], d4 n[3]) // outward and of unit length; returns the length it had
{
    n[0] = tv[1] * tu[2] - tv[2] * tu[1];
    n[1] = tv[2] * tu[0] - tv[0] * tu[2];
    n[2] = tv[0] * tu[1] - tv[1] * tu[0];
    const d4 l = sqrt4(dot4(n, n)), inv = 1.0 / l;
    for (int i = 0; i < 3; i++) n[i] *= inv;
    return l;
}

// The closest points of a face to four points p, where they lie inside it: Newton from the flat triangle of the corners.
// Returns a mask of those found; the others, at an edge or on a strongly curved face, are for tri6_closest_point.
struct Near4 {
    d4 u, v, x[3], tu[3], tv[3], n[3];
};
inline l4 nearest4(const Face4 &F, const double X[18], const d4 p[3], Near4 &o)
{
    double e1[3], e2[3];
    for (int i = 0; i < 3; i++) { e1[i] = X[3 + i] - X[i]; e2[i] = X[6 + i] - X[i]; }
    const double g00 = dot3(e1, e1), g01 = dot3(e1, e2), g11 = dot3(e2, e2), det = g00 * g11 - g01 * g01;
    double bend = dot3(F.xx, F.xx) + dot3(F.xy, F.xy) + dot3(F.yy, F.yy);
    if (!(det > 1e-4 * g00 * g11) || !(bend < 1e-2 * std::min(g00, g11))) return l4{0, 0, 0, 0};
    const double inv = 1.0 / det;
    d4 r0 = all4(0.0), r1 = r0;
    for (int i = 0; i < 3; i++) { const d4 d = p[i] - X[i]; r0 += d * e1[i]; r1 += d * e2[i]; }
    o.u = (g11 * r0 - g01 * r1) * inv;
    o.v = (g00 * r1 - g01 * r0) * inv;
    l4 there = {0, 0, 0, 0};
    for (int it = 0; it < 6; it++) {
        F.at(o.u, o.v, o.x, o.tu, o.tv);
        d4 r[3], h00 = dot4(o.tu, o.tu), h01 = dot4(o.tu, o.tv), h11 = dot4(o.tv, o.tv);
        for (int i = 0; i < 3; i++) {
            r[i] = o.x[i] - p[i];
            h00 += r[i] * F.xx[i]; h01 += r[i] * F.xy[i]; h11 += r[i] * F.yy[i];
        }
        const d4 f0 = dot4(r, o.tu), f1 = dot4(r, o.tv), q = 1.0 / (h00 * h11 - h01 * h01);
        const d4 du = (h01 * f1 - h11 * f0) * q, dv = (h01 * f0 - h00 * f1) * q;
        there = (du * du + dv * dv < 1e-26) & (h00 > 0.0) & (q > 0.0);
        if (!any4(~there)) break;
        o.u += du; o.v += dv;
    }
    normal4(o.tu, o.tv, o.n);
    return there & (o.u > 1e-9) & (o.v > 1e-9) & (o.u + o.v < 1.0 - 1e-9);
}

// Solve smooth-normal ray projection x_m(xi, eta) + g * n_bar(xi, eta) = p on a single tri6 master face,
// where n_bar(xi, eta) = normalize(sum_a N_a(xi, eta) * Nf[a]) is the C0-continuous averaged nodal normal.
struct RayProj {
    bool valid = false;
    double xi = 0.0, eta = 0.0, g = 0.0;
    double margin = -1e300; // min(xi, eta, 1 - xi - eta)
    double n[3] = {0.0, 0.0, 0.0};
    double t0[3] = {0.0, 0.0, 0.0};
    double t1[3] = {0.0, 0.0, 0.0};
};

inline RayProj smooth_ray_project(const double Xmf[18], const double Nf[18], const double p[3],
                                  double xi0, double eta0, double h_char)
{
    RayProj out;
    double xi = xi0, eta = eta0;
    double N[6], dNx[6], dNe[6];
    auto eval_all = [&](double u, double v, double xm[3], double tx[3], double te[3],
                        double nb[3], double dnx[3], double dne[3]) -> bool {
        tri6_shape(u, v, N, dNx, dNe);
        double nt[3] = {0.0, 0.0, 0.0}, dntx[3] = {0.0, 0.0, 0.0}, dnte[3] = {0.0, 0.0, 0.0};
        xm[0] = xm[1] = xm[2] = 0.0;
        tx[0] = tx[1] = tx[2] = 0.0;
        te[0] = te[1] = te[2] = 0.0;
        for (int a = 0; a < 6; a++) {
            const double *xa = Xmf + 3 * a, *na = Nf + 3 * a;
            const double w = N[a], dx = dNx[a], de = dNe[a];
            for (int i = 0; i < 3; i++) {
                xm[i] += w * xa[i]; tx[i] += dx * xa[i]; te[i] += de * xa[i];
                nt[i] += w * na[i]; dntx[i] += dx * na[i]; dnte[i] += de * na[i];
            }
        }
        const double nl = std::sqrt(dot3(nt, nt));
        if (!(nl > 1e-15)) return false;
        const double inv = 1.0 / nl;
        nb[0] = nt[0] * inv; nb[1] = nt[1] * inv; nb[2] = nt[2] * inv;
        const double px = dot3(nb, dntx), pe = dot3(nb, dnte);
        for (int i = 0; i < 3; i++) {
            dnx[i] = (dntx[i] - px * nb[i]) * inv;
            dne[i] = (dnte[i] - pe * nb[i]) * inv;
        }
        return true;
    };

    double xm[3], tx[3], te[3], nb[3], dnx[3], dne[3];
    if (!eval_all(xi, eta, xm, tx, te, nb, dnx, dne)) return out;
    double g = (p[0] - xm[0]) * nb[0] + (p[1] - xm[1]) * nb[1] + (p[2] - xm[2]) * nb[2];

    for (int it = 0; it < 10; it++) {
        const double r[3] = {
            xm[0] + g * nb[0] - p[0],
            xm[1] + g * nb[1] - p[1],
            xm[2] + g * nb[2] - p[2]
        };
        if (dot3(r, r) <= 1e-26 * h_char * h_char) { out.valid = true; break; }
        const double c0[3] = {tx[0] + g * dnx[0], tx[1] + g * dnx[1], tx[2] + g * dnx[2]};
        const double c1[3] = {te[0] + g * dne[0], te[1] + g * dne[1], te[2] + g * dne[2]};
        const double *c2 = nb;
        double c1xc2[3], c2xc0[3], c0xc1[3];
        cross3(c1, c2, c1xc2);
        cross3(c2, c0, c2xc0);
        cross3(c0, c1, c0xc1);
        const double det = dot3(c0, c1xc2);
        if (std::fabs(det) < 1e-30) break;
        const double inv = -1.0 / det;
        double dxi  = dot3(r, c1xc2) * inv;
        double deta = dot3(r, c2xc0) * inv;
        double dg   = dot3(r, c0xc1) * inv;
        const double step = std::sqrt(dxi * dxi + deta * deta);
        if (step > 0.5) {
            const double sc = 0.5 / step;
            dxi *= sc; deta *= sc; dg *= sc;
        }
        xi += dxi; eta += deta; g += dg;
        if (xi < -0.5 || xi > 1.5 || eta < -0.5 || eta > 1.5) break;
        if (!eval_all(xi, eta, xm, tx, te, nb, dnx, dne)) return out;
        if (dxi * dxi + deta * deta < 1e-26 && dg * dg < 1e-26 * h_char * h_char) {
            out.valid = true;
            break;
        }
    }
    // Accept final residual check even if iteration cap hit
    const double rf[3] = {xm[0] + g * nb[0] - p[0], xm[1] + g * nb[1] - p[1], xm[2] + g * nb[2] - p[2]};
    if (dot3(rf, rf) <= 1e-18 * h_char * h_char) out.valid = true;
    out.xi = xi;
    out.eta = eta;
    out.g = g;
    out.margin = std::min({xi, eta, 1.0 - xi - eta});
    for (int i = 0; i < 3; i++) {
        out.n[i] = nb[i]; out.t0[i] = tx[i]; out.t1[i] = te[i];
    }
    return out;
}

static constexpr int PAIRING_UPDATES = 8;

// Shifted C3D10 tri6 nodal tributary weights for NTS contact (sum = 1.0, full-rank corners).
static constexpr double NTS_FACE_W[6] = {
    0.001, 0.001, 0.001, 997.0 / 3000.0, 997.0 / 3000.0, 997.0 / 3000.0
};

// A tri6 face as four flat triangles, and the triangle across each of their edges (-1 at the edge of the surface).
constexpr int FLAT[4][3] = {{0, 3, 5}, {3, 1, 4}, {5, 4, 2}, {3, 4, 5}};

std::vector<int> flat_neighbors(const std::vector<Model::SurfFace> &faces)
{
    std::vector<int> adj(12 * faces.size(), -1);
    std::unordered_map<uint64_t, int> open;
    open.reserve(adj.size());
    for (int e = 0; e < (int)adj.size(); e++) {
        const int *t = FLAT[e / 3 % 4], *nd = faces[(size_t)(e / 12)].nd;
        const auto [it, first] = open.emplace(edge_key(nd[t[e % 3]], nd[t[(e + 1) % 3]]), e);
        if (first || adj[(size_t)it->second] >= 0) continue;
        adj[(size_t)it->second] = e / 3;
        adj[(size_t)e] = it->second / 3;
    }
    return adj;
}

inline const double *flat_corner(const std::vector<Model::SurfFace> &faces, const double *X, int t, int a)
{
    return X + 3 * (size_t)faces[(size_t)(t / 4)].nd[FLAT[t % 4][a]];
}

// unit normal, pointing into the body as the node order of a face does
void flat_normal(const std::vector<Model::SurfFace> &faces, const double *X, int t, double n[3])
{
    const double *a = flat_corner(faces, X, t, 0), *b = flat_corner(faces, X, t, 1), *c = flat_corner(faces, X, t, 2);
    const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    cross3(u, v, n);
    const double l = std::sqrt(dot3(n, n));
    for (int i = 0; i < 3; i++) n[i] /= l > 0.0 ? l : 1.0;
}

// The flat triangle x belongs to: of the faces in near the one with the nearest centre, then across every edge that x
// lies more than tol beyond.
int flat_triangle(const std::vector<Model::SurfFace> &faces, const double *X, const std::vector<int> &adj, const int *near,
                  int n_near, const double x[3], double tol)
{
    int t = -1;
    double best = 1e300;
    for (int k = 0; k < n_near; k++)
        for (int s = 4 * near[k]; s < 4 * near[k] + 4; s++) {
            const double *a = flat_corner(faces, X, s, 0), *b = flat_corner(faces, X, s, 1), *c = flat_corner(faces, X, s, 2);
            double d2 = 0.0;
            for (int i = 0; i < 3; i++) { const double r = (a[i] + b[i] + c[i]) / 3.0 - x[i]; d2 += r * r; }
            if (d2 < best) { best = d2; t = s; }
        }
    for (int step = 0; step < 100; step++) {
        double n[3], far = tol;
        int next = -1;
        flat_normal(faces, X, t, n);
        for (int e = 0; e < 3; e++) { // the plane through an edge halves the angle of the two triangles
            const int nb = adj[3 * (size_t)t + (size_t)e];
            if (nb < 0) continue;
            const double *a = flat_corner(faces, X, t, e), *b = flat_corner(faces, X, t, (e + 1) % 3);
            double m[3], q[3];
            flat_normal(faces, X, nb, m);
            for (int i = 0; i < 3; i++) m[i] += n[i];
            const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, r[3] = {x[0] - a[0], x[1] - a[1], x[2] - a[2]};
            cross3(ab, m, q);
            const double l = std::sqrt(dot3(q, q)), d = l > 0.0 ? dot3(r, q) / l : 0.0;
            if (d > far) { far = d; next = nb; }
        }
        if (next < 0) break;
        t = next;
    }
    return t;
}

// The nearest face of a surface that p really lies over: all edges count as free, those between two faces too. A face that
// p is farther behind than half an edge (100 edge_tol) shows its back, like the far side of a part.
inline Tri6Proj project_over_surface(const SurfaceBvh &bvh, const std::vector<Model::SurfFace> &faces, const double *X, const double p[3],
                                     double max_dist, double edge_tol)
{
    return bvh.closest_point_over(faces, X, p, max_dist, edge_tol,
                                  [&](int, const Tri6Proj &c) { return c.signed_gap >= -50.0 * edge_tol && passes_free_edge_filter(c, p, 7u, edge_tol); });
}

// The nearest point of a surface. When that is past its free edge, p may still lie over another part, as beside a step;
// else there is none. The filter as a condition of the first search would let a point beyond the edge fall back on an
// inner edge of a face farther in.
inline Tri6Proj project_on_surface(const SurfaceBvh &bvh, const std::vector<Model::SurfFace> &faces, const double *X, const double p[3],
                                   double max_dist, const std::vector<uint8_t> &free_mask, double edge_tol, int seed = -1)
{
    Tri6Proj pr = bvh.closest_point(faces, X, p, max_dist, seed);
    if (pr.face_idx >= 0 && !passes_free_edge_filter(pr, p, free_mask[(size_t)pr.face_idx], edge_tol))
        return project_over_surface(bvh, faces, X, p, max_dist, edge_tol);
    return pr;
}

inline uint64_t pack_sm_key(int pair_idx, int entity_idx, int mf_idx)
{
    // Supports up to 256 contact pairs, 2^28 slave entities, 2^28 master faces
    return ((uint64_t)(uint8_t)pair_idx << 56) |
           (((uint64_t)(uint32_t)entity_idx & 0x0FFFFFFFULL) << 28) |
           ((uint64_t)(uint32_t)mf_idx & 0x0FFFFFFFULL);
}

inline uint64_t pack_cq_pair(int a, int b)
{
    const uint32_t lo = (uint32_t)std::min(a, b);
    const uint32_t hi = (uint32_t)std::max(a, b);
    return ((uint64_t)lo << 32) | (uint64_t)hi;
}

struct CornerTripleHash {
    size_t operator()(const std::array<int, 3> &k) const noexcept {
        uint64_t h = (uint64_t)(uint32_t)k[0] * 0x9E3779B185EBCA87ULL;
        h ^= (uint64_t)(uint32_t)k[1] * 0xC2B2AE3D27D4EB4FULL;
        h ^= (uint64_t)(uint32_t)k[2] * 0x165667B19E3779F9ULL;
        return (size_t)(h ^ (h >> 33));
    }
};

// Evaluate pressure p(g) and normal tangent stiffness kn_per_area (-p'(g), with floating-body
// subgradient activation at g <= 1e-12 * h_char for LINEAR/HARD). sigma_inf > 0: the smooth linear law of node-to-face
// contact in the CalculiX user's manual, "Regular *SURFACE BEHAVIOR": p = K d (1/2 + atan(d/eps)/pi), d = -g,
// eps = pi sigma_inf / K. It pulls with up to sigma_inf while the surfaces are slightly apart.
inline void eval_pressure_law(Deck::PressureOverclosure po_type, double k_pen, double c0_exp, double p0_exp,
                              double sigma_inf, double g, double h_char, double &p_out, double &kn_area_out)
{
    if (po_type == Deck::PressureOverclosure::Exponential) {
        const double beta = std::log(100.0) / c0_exp;
        const double z = -beta * g;
        if (z < -35.0) {
            p_out = 0.0;
            kn_area_out = 0.0;
        } else if (z <= 30.0) {
            const double p = p0_exp * std::exp(z);
            p_out = p;
            kn_area_out = beta * p;
        } else {
            const double p30 = p0_exp * std::exp(30.0);
            p_out = p30 * (1.0 + (z - 30.0));
            kn_area_out = beta * p30;
        }
        return;
    }
    if (sigma_inf > 0.0) {
        constexpr double PI = 3.14159265358979323846;
        const double z = -g * k_pen / (PI * sigma_inf);
        const double s = 0.5 + std::atan(z) / PI;
        p_out = -k_pen * g * s;
        kn_area_out = k_pen * (s + z / (PI * (1.0 + z * z)));
        return;
    }
    // LINEAR or HARD (linear penalty with K = k_pen)
    if (g < 0.0) {
        p_out = k_pen * (-g);
        kn_area_out = k_pen;
    } else if (g <= 1e-12 * h_char) {
        p_out = 0.0;
        kn_area_out = k_pen; // floating-body tangent stability at touching g = 0
    } else {
        p_out = 0.0;
        kn_area_out = 0.0;
    }
}

// Friction of a point that goes its way through the increment, not the law once at its end: that takes all the slip under the
// last pressure. A point that touches on the way, or that is pressed harder while it slides, would then stick with friction it
// never had. The way is straight, slip and clearance alike, starts where the point touches, and the law returns at every piece.
struct FrictionWay {
    double k_t = 0.0;
    double tau[3] = {0.0, 0.0, 0.0}, dir[3] = {0.0, 0.0, 0.0};
    double across = 1.0, along = 1.0; // of k_t that is left across dir and along it
    double normal = 0.0;              // friction along dir per closing of the point
    bool slides = false;              // at the end
    bool bent = false;                // it slid on the way, or touched on it: not simply the stress it had plus k_t times the slip

    // tr: the friction stress if nothing slid; du: motion of the slave point against the master in this increment
    template <class Pair>
    void go(const Pair &pd, double k_pen, double g, double p, double kn, const double n[3], const double tr[3], const double du[3])
    {
        constexpr int PIECES = 10;
        const double dn = dot3(du, n), g0 = g - dn;
        const bool lands = g0 > 0.0 && g < 0.0 && pd.po_type != Deck::PressureOverclosure::Exponential;
        const double part = lands ? g / dn : 1.0; // of the increment, from the touch on
        double t[3], a[3], C = 0.0;
        for (int d = 0; d < 3; d++) {
            t[d] = k_t * (du[d] - dn * n[d]);
            a[d] = tr[d] - t[d];
            t[d] *= part / PIECES;
        }
        double S = 0.0, A = 0.0;
        bool slid = false;
        for (int i = 1; i <= PIECES; i++) {
            const double s = (double)i / PIECES;
            double pi = p, ki = kn;
            if (i < PIECES) eval_pressure_law(pd.po_type, k_pen, pd.c0_exp, pd.p0_exp, pd.sigma_inf, lands ? g * s : g - dn * (1.0 - s), pd.mean_edge, pi, ki);
            for (int d = 0; d < 3; d++) a[d] += t[d];
            S += part / PIECES;
            A += part / PIECES;
            const double most = pd.mu_fric * std::fabs(pi), len = std::sqrt(dot3(a, a));
            slides = len > most && len > 1e-30;
            if (len > 1e-30) {
                for (int d = 0; d < 3; d++) dir[d] = a[d] / len;
                if (lands) C += dot3(t, dir) * g0 / (dn * g); // touches sooner when pressed harder
            }
            if (!slides) continue;
            slid = true;
            for (int d = 0; d < 3; d++) a[d] = most * dir[d];
            S *= most / len;
            A = 0.0;
            C = std::copysign(pd.mu_fric * ki, pi) * s;
        }
        for (int d = 0; d < 3; d++) tau[d] = a[d];
        bent = slid || lands;
        across = std::max(S, 1e-12);
        along = std::min(A, across);
        normal = C;
    }
};

} // namespace

// ---------------------------------------------------------------- build_model_contacts

void build_model_contacts(Model &m, const Deck &d)
{
    if (d.contacts.empty()) return;

    std::unordered_map<std::string, int> surf_by_name;
    for (size_t i = 0; i < m.surfaces.size(); i++) surf_by_name[m.surfaces[i].name] = (int)i;

    std::unordered_map<std::string, int> si_by_name;
    for (size_t i = 0; i < d.surface_interactions.size(); i++) si_by_name[d.surface_interactions[i].name] = (int)i;

    m.contacts.reserve(d.contacts.size());
    for (const auto &dc : d.contacts) {
        auto si_it = si_by_name.find(dc.interaction);
        if (si_it == si_by_name.end())
            fail("*CONTACT PAIR: surface interaction '" + dc.interaction + "' does not exist");
        auto sit = surf_by_name.find(dc.slave_surf);
        if (sit == surf_by_name.end())
            fail("*CONTACT PAIR: slave surface '" + dc.slave_surf + "' does not exist");
        auto mit = surf_by_name.find(dc.master_surf);
        if (mit == surf_by_name.end())
            fail("*CONTACT PAIR: master surface '" + dc.master_surf + "' does not exist");

        const auto &dsi = d.surface_interactions[(size_t)si_it->second];
        const auto &ssurf = m.surfaces[(size_t)sit->second];
        const auto &msurf = m.surfaces[(size_t)mit->second];
        if (msurf.is_node || msurf.faces.empty())
            fail("*CONTACT PAIR: master surface '" + dc.master_surf + "' must be a non-empty TYPE=ELEMENT surface");
        if (dc.surface_to_surface && (ssurf.is_node || ssurf.faces.empty()))
            fail("*CONTACT PAIR: TYPE=SURFACE TO SURFACE requires a non-empty TYPE=ELEMENT slave surface ('" + dc.slave_surf + "')");
        if (!dc.surface_to_surface && ssurf.nodes.empty())
            fail("*CONTACT PAIR: slave surface '" + dc.slave_surf + "' has no nodes");

        Model::ContactPair mcp;
        mcp.slave_surf = sit->second;
        mcp.master_surf = mit->second;
        mcp.po_type = dsi.po_type;
        mcp.k_lin = dsi.k_lin;
        mcp.sigma_inf = dsi.sigma_inf;
        // CalculiX's default, measured: the first elastic constant of the deck's first material / 70000
        if (!(mcp.sigma_inf > 0.0) && !d.materials.empty() && d.materials[0].has_elastic)
            mcp.sigma_inf = (d.materials[0].elastic.empty() ? d.materials[0].E : d.materials[0].elastic[0].c[0]) / 70000.0;
        mcp.c0_lin = dsi.c0_lin;
        mcp.c0_exp = dsi.c0_exp;
        mcp.p0_exp = dsi.p0_exp;
        mcp.surface_to_surface = dc.surface_to_surface;
        mcp.small_sliding = dc.small_sliding;
        mcp.has_friction = dsi.has_friction;
        mcp.mu_fric = dsi.mu_fric;
        mcp.k_tan = dsi.k_tan;
        mcp.has_gap_conductance = dsi.has_gap_conductance;
        mcp.gap_conductance = dsi.gap_conductance;
        m.contacts.push_back(mcp);

        // Apply ADJUST=<tol|nset> onto m.X BEFORE jinv/wdet computation (matching CalculiX)
        if (dc.has_adjust_tol || !dc.adjust_nset.empty()) {
            std::unordered_set<int> master_nodes(msurf.nodes.begin(), msurf.nodes.end());
            std::unordered_set<int> target_set;
            bool filter_by_set = false;
            if (!dc.adjust_nset.empty()) {
                auto nit = d.nsets.find(dc.adjust_nset);
                if (nit == d.nsets.end())
                    fail("*CONTACT PAIR: ADJUST node set '" + dc.adjust_nset + "' does not exist");
                filter_by_set = true;
                for (int64_t id : nit->second) {
                    if (id >= 0 && (size_t)id < m.ix.size() && m.ix[(size_t)id] >= 0) {
                        target_set.insert(m.ix[(size_t)id]);
                    }
                }
            }

            const double mean_edge = compute_mean_edge(msurf.faces, m.X.data());
            const double edge_tol = 0.01 * mean_edge;
            const std::vector<uint8_t> free_mask = compute_free_edge_mask(msurf.faces);
            const std::vector<int> flat_adj = flat_neighbors(msurf.faces);
            SurfaceBvh bvh;
            bvh.build(msurf.faces, m.X.data());

            struct PendingAdj { int nd; double x[3]; };
            std::vector<PendingAdj> adjs;
            adjs.reserve(ssurf.nodes.size());

            const double search_tol = filter_by_set
                ? 1e140
                : (std::max(dc.adjust_tol, 0.5 * mean_edge) * (1.0 + 1e-9) + 1e-12);
            const double neg_bound = -std::max(dc.adjust_tol, 0.5 * mean_edge) - 1e-12 * mean_edge;

            for (int snode : ssurf.nodes) {
                if (master_nodes.count(snode)) continue;
                if (filter_by_set && !target_set.count(snode)) continue;
                const double *p = &m.X[3 * (size_t)snode];
                Tri6Proj pr = bvh.closest_point_if(msurf.faces, m.X.data(), p, search_tol,
                                                   [&](int fi, const Tri6Proj &cand) {
                                                       if (filter_by_set) return true;
                                                       return passes_free_edge_filter(cand, p, free_mask[(size_t)fi], edge_tol);
                                                   });
                if (pr.face_idx < 0) continue;
                if (!filter_by_set) {
                    if (pr.signed_gap > dc.adjust_tol + 1e-12 * mean_edge) continue;
                    if (pr.signed_gap < neg_bound) continue;
                }
                // The node moves by the gap, along the normal of its flat triangle: measured on the reference, which
                // leaves gap * (1 - cos) between the node and a curved face.
                double n[3];
                flat_normal(msurf.faces, m.X.data(), flat_triangle(msurf.faces, m.X.data(), flat_adj, &pr.face_idx, 1, p, 0.0), n);
                adjs.push_back({snode, {p[0] + pr.signed_gap * n[0], p[1] + pr.signed_gap * n[1], p[2] + pr.signed_gap * n[2]}});
            }

            for (const auto &adj : adjs) {
                m.X[3 * (size_t)adj.nd + 0] = adj.x[0];
                m.X[3 * (size_t)adj.nd + 1] = adj.x[1];
                m.X[3 * (size_t)adj.nd + 2] = adj.x[2];
            }
        }
    }

    if (!m.contacts.empty()) m.has_contact = true;
}

// ---------------------------------------------------------------- ContactContributor

ContactContributor::ContactContributor(const Model &m)
    : m_(m), sfix_(&m.fixed), X_cur_(m.X)
{
    if (m.contacts.empty()) return;

    // Precompute exterior mesh faces lazily only if any NTS TYPE=NODE surface needs automatic tributary areas
    bool need_ext_faces = false;
    for (const auto &mcp : m.contacts) {
        const auto &ssurf = m.surfaces[(size_t)mcp.slave_surf];
        if (!mcp.surface_to_surface && ssurf.is_node) {
            if (ssurf.node_weights.size() != ssurf.nodes.size()) {
                need_ext_faces = true;
                break;
            }
            for (double w : ssurf.node_weights) {
                if (!(w > 0.0)) { need_ext_faces = true; break; }
            }
        }
        if (need_ext_faces) break;
    }

    std::vector<Model::SurfFace> ext_faces;
    if (need_ext_faces) {
        std::unordered_map<std::array<int, 3>, int, CornerTripleHash> fcnt;
        fcnt.reserve((size_t)m.n_elems * 4);
        for (int e = 0; e < m.n_elems; e++) {
            const int *t10 = &m.tets[10 * (size_t)e];
            for (int fi = 0; fi < 4; fi++) {
                const int *fn = FS_TET10_FACE[fi];
                std::array<int, 3> key = {t10[fn[0]], t10[fn[1]], t10[fn[2]]};
                std::sort(key.begin(), key.end());
                fcnt[key]++;
            }
        }
        for (int e = 0; e < m.n_elems; e++) {
            const int *t10 = &m.tets[10 * (size_t)e];
            for (int fi = 0; fi < 4; fi++) {
                const int *fn = FS_TET10_FACE[fi];
                std::array<int, 3> key = {t10[fn[0]], t10[fn[1]], t10[fn[2]]};
                std::sort(key.begin(), key.end());
                if (fcnt[key] == 1) {
                    Model::SurfFace sf;
                    sf.elem = e;
                    sf.face = fi;
                    for (int a = 0; a < 6; a++) sf.nd[a] = t10[fn[a]];
                    ext_faces.push_back(sf);
                }
            }
        }
    }

    std::vector<int> all_nodes;
    pairs_.resize(m.contacts.size());

    for (size_t pi = 0; pi < m.contacts.size(); pi++) {
        const auto &mcp = m.contacts[pi];
        PairData &pd = pairs_[pi];
        pd.cp_idx = (int)pi;
        pd.slave_surf = mcp.slave_surf;
        pd.master_surf = mcp.master_surf;
        pd.po_type = mcp.po_type;
        pd.k_lin = mcp.k_lin;
        if (mcp.po_type == Deck::PressureOverclosure::Linear && !mcp.surface_to_surface) {
            pd.sigma_inf = mcp.sigma_inf;
            pd.c0_lin = mcp.c0_lin > 0.0 ? mcp.c0_lin : 1e-3;
        }
        pd.c0_exp = mcp.c0_exp;
        pd.p0_exp = mcp.p0_exp;
        pd.surface_to_surface = mcp.surface_to_surface;
        pd.small_sliding = mcp.small_sliding;
        pd.has_friction = mcp.has_friction;
        pd.mu_fric = mcp.mu_fric;
        pd.k_tan = mcp.k_tan;
        if (pd.has_friction) any_friction_ = true;

        const auto &ssurf = m.surfaces[(size_t)mcp.slave_surf];
        const auto &msurf = m.surfaces[(size_t)mcp.master_surf];
        std::unordered_set<int> master_node_set(msurf.nodes.begin(), msurf.nodes.end());

        for (int nd : ssurf.nodes) all_nodes.push_back(nd);
        for (const auto &sf : ssurf.faces) for (int a = 0; a < 6; a++) all_nodes.push_back(sf.nd[a]);
        for (int nd : msurf.nodes) all_nodes.push_back(nd);
        for (const auto &mf : msurf.faces) for (int a = 0; a < 6; a++) all_nodes.push_back(mf.nd[a]);

        pd.mean_edge = compute_mean_edge(msurf.faces, m.X.data());
        pd.edge_tol = 0.01 * pd.mean_edge;
        pd.free_edge_mask = compute_free_edge_mask(msurf.faces);
        pd.has_interior_edges = false;
        for (uint8_t fm : pd.free_edge_mask) {
            if (fm != 7u) { pd.has_interior_edges = true; break; }
        }

        if (!pd.surface_to_surface && pd.sigma_inf > 0.0) {
            pd.flat_adj = flat_neighbors(msurf.faces);
        }
        if (!pd.surface_to_surface) add_free_corners(msurf.faces, pd.free_edge_mask);

        // Build local master node-to-face CSR adjacency for smooth nodal normal averaging on multi-face masters
        if (!pd.surface_to_surface && pd.has_interior_edges) {
            std::unordered_map<int, int> node2loc;
            node2loc.reserve(msurf.nodes.size() * 2);
            const int nmf = (int)msurf.faces.size();
            pd.mf_local_nd.resize(6 * (size_t)nmf);
            int nloc = 0;
            for (int fi = 0; fi < nmf; fi++) {
                for (int a = 0; a < 6; a++) {
                    const int nd = msurf.faces[(size_t)fi].nd[a];
                    auto it = node2loc.find(nd);
                    int l = (it == node2loc.end()) ? (node2loc[nd] = nloc++) : it->second;
                    pd.mf_local_nd[6 * (size_t)fi + (size_t)a] = l;
                }
            }
            pd.mnode_face_off.assign((size_t)(nloc + 1), 0);
            for (int fi = 0; fi < nmf; fi++)
                for (int a = 0; a < 6; a++)
                    pd.mnode_face_off[(size_t)pd.mf_local_nd[6 * (size_t)fi + (size_t)a] + 1]++;
            for (int l = 0; l < nloc; l++) pd.mnode_face_off[(size_t)(l + 1)] += pd.mnode_face_off[(size_t)l];
            pd.mnode_face_idx.resize((size_t)pd.mnode_face_off[(size_t)nloc]);
            std::vector<int> cur = pd.mnode_face_off;
            for (int fi = 0; fi < nmf; fi++)
                for (int a = 0; a < 6; a++) {
                    const int l = pd.mf_local_nd[6 * (size_t)fi + (size_t)a];
                    pd.mnode_face_idx[(size_t)cur[(size_t)l]++] = fi;
                }
            pd.mf_nodal_n.resize(18 * (size_t)nmf, 0.0);
        }

        pd.master_E.resize(msurf.faces.size());
        for (size_t fi = 0; fi < msurf.faces.size(); fi++) {
            const int e = msurf.faces[fi].elem;
            if (m.single_material || m.elem_mat.empty()) {
                pd.master_E[fi] = m.E;
            } else {
                pd.master_E[fi] = m.materials[(size_t)m.elem_mat[(size_t)e]].E;
            }
        }
        pd.bvh.build(msurf.faces, m.X.data());
        if (!pd.surface_to_surface) pd.bvh.keep_normals(msurf.faces, m.X.data());

        // Build slave integration points & pre-seed coarse pattern (with 1.5*mean_edge proximity halo for finite sliding)
        if (pd.surface_to_surface) {
            if (!pd.small_sliding && pd.has_friction) {
                pd.face_fric_committed = FaceFric{std::vector<int>(ssurf.faces.size() + 1, 0), {}};
            }
            double Xsf[18], Xmf[18];
            if (pd.small_sliding) {
                const double init_margin = pd.halo(0.35);
                for (size_t sfi = 0; sfi < ssurf.faces.size(); sfi++) {
                    const auto &sf = ssurf.faces[sfi];
                    gather_face_coords(sf, m.X.data(), Xsf);
                    double slo[3], shi[3];
                    tri6_bezier_aabb(Xsf, slo, shi);
                    for (int d = 0; d < 3; d++) { slo[d] -= init_margin; shi[d] += init_margin; }
                    double ns_avg[3], s_a2 = 0.0;
                    face_corner_normal(Xsf, ns_avg, s_a2);

                    pd.bvh.query_aabb(slo, shi, [&](int mfi) {
                        const auto &mf = msurf.faces[(size_t)mfi];
                        gather_face_coords(mf, m.X.data(), Xmf);
                        double nm_avg[3], m_a2 = 0.0;
                        face_corner_normal(Xmf, nm_avg, m_a2);
                        if (dot3(ns_avg, nm_avg) >= -0.1) return;

                        Pt2 poly[8];
                        double area_poly = 0.0;
                        const int nv = clip_master_on_slave(Xsf, Xmf, poly, area_poly);
                        if (nv < 3) return;

                        auto emit_ref_gp = [&](double xi_s, double eta_s, double w_ref) {
                            double N[6], dNx[6], dNe[6];
                            tri6_shape(xi_s, eta_s, N, dNx, dNe);
                            double xs[3], tx[3], te[3], ns0[3], cr[3];
                            tri6_eval(Xsf, xi_s, eta_s, xs, tx, te, ns0);
                            cross3(te, tx, cr);
                            const double w0 = w_ref * std::sqrt(dot3(cr, cr));
                            if (!(w0 > 0.0)) return;
                            Tri6Proj pr = tri6_closest_point(Xmf, xs);
                            if (dot3(ns0, pr.n_out) >= -0.1) return;
                            if (!passes_free_edge_filter(pr, xs, pd.free_edge_mask[(size_t)mfi], pd.edge_tol)) return;
                            SlavePt sp;
                            sp.entity_idx = (int)sfi;
                            sp.n_nodes = 6;
                            for (int a = 0; a < 6; a++) { sp.nd[a] = sf.nd[a]; sp.Ns[a] = N[a]; }
                            sp.w0 = w0;
                            sp.xi_s = xi_s;
                            sp.eta_s = eta_s;
                            sp.ref_mf = mfi;
                            sp.ref_g0 = pr.signed_gap;
                            for (int d = 0; d < 3; d++) sp.ref_n[d] = pr.n_out[d];
                            double dm0[6], dm1[6];
                            tri6_shape(pr.xi, pr.eta, sp.ref_Nm, dm0, dm1);
                            pd.slave_pts.push_back(sp);
                            register_seen_pair((int)pi, (int)sfi, mfi);
                        };

                        for_each_clip_gp(poly, nv, area_poly, emit_ref_gp);
                    });
                }
            } else {
                // Finite sliding STS: pre-seed 1.5*mean_edge candidate proximity halo to avoid mid-solve AMG rebuilds
                std::vector<double> m_nrm(3 * msurf.faces.size(), 0.0);
                for (size_t mfi = 0; mfi < msurf.faces.size(); mfi++) {
                    gather_face_coords(msurf.faces[mfi], m.X.data(), Xmf);
                    double a2 = 0.0;
                    face_corner_normal(Xmf, &m_nrm[3 * mfi], a2);
                }
                const double halo_margin = pd.halo(1.5);
                std::vector<int> near;
                for (size_t sfi = 0; sfi < ssurf.faces.size(); sfi++) {
                    const auto &sf = ssurf.faces[sfi];
                    gather_face_coords(sf, m.X.data(), Xsf);
                    double slo[3], shi[3];
                    tri6_bezier_aabb(Xsf, slo, shi);
                    for (int d = 0; d < 3; d++) { slo[d] -= halo_margin; shi[d] += halo_margin; }
                    double ns_avg[3], s_a2 = 0.0;
                    face_corner_normal(Xsf, ns_avg, s_a2);

                    near.clear();
                    pd.bvh.query_aabb(slo, shi, [&](int mfi) {
                        if (dot3(ns_avg, &m_nrm[3 * (size_t)mfi]) < -0.1) near.push_back(mfi);
                    });
                    coarse_pattern_version_ += seen_.insert_row((int)pi, (int)sfi, near);
                }
            }
        } else {
            // NODE TO SURFACE
            std::unordered_map<int, double> node_area;
            node_area.reserve(ssurf.nodes.size() * 2);
            if (!ssurf.is_node && !ssurf.faces.empty()) {
                double Xf[18];
                for (const auto &sf : ssurf.faces) {
                    gather_face_coords(sf, m.X.data(), Xf);
                    const double af = tri6_face_area(Xf);
                    for (int a = 0; a < 6; a++) node_area[sf.nd[a]] += NTS_FACE_W[a] * af;
                }
            } else {
                // TYPE=NODE: integrate adjacent exterior faces whose 6 nodes all lie in ssurf.nodes
                std::unordered_set<int> snode_set(ssurf.nodes.begin(), ssurf.nodes.end());
                double Xf[18];
                for (const auto &ef : ext_faces) {
                    bool all_in = true;
                    for (int a = 0; a < 6; a++) {
                        if (!snode_set.count(ef.nd[a])) { all_in = false; break; }
                    }
                    if (!all_in) continue;
                    gather_face_coords(ef, m.X.data(), Xf);
                    const double af = tri6_face_area(Xf);
                    for (int a = 0; a < 6; a++) node_area[ef.nd[a]] += NTS_FACE_W[a] * af;
                }
            }

            pd.slave_pts.reserve(ssurf.nodes.size());
            const bool has_exp_w = (ssurf.node_weights.size() == ssurf.nodes.size());
            for (size_t i = 0; i < ssurf.nodes.size(); i++) {
                const int snode = ssurf.nodes[i];
                if (master_node_set.count(snode)) continue; // never self-contact shared master nodes
                double w0 = 0.0;
                if (has_exp_w && ssurf.node_weights[i] > 0.0) {
                    w0 = ssurf.node_weights[i];
                } else {
                    auto it = node_area.find(snode);
                    w0 = (it != node_area.end() && it->second > 0.0) ? it->second : 1.0;
                }
                SlavePt sp;
                sp.entity_idx = snode;
                sp.n_nodes = 1;
                sp.nd[0] = snode;
                sp.Ns[0] = 1.0;
                sp.w0 = w0;
                pd.slave_pts.push_back(sp);
            }

            // Reference projection for NTS SMALL SLIDING and 1.5*mean_edge halo pre-seeding for finite sliding
            if (pd.small_sliding) {
                for (auto &sp : pd.slave_pts) {
                    const double *xp = &m.X[3 * (size_t)sp.nd[0]];
                    const double p0[3] = {xp[0], xp[1], xp[2]};
                    Tri6Proj pr = project_on_surface(pd.bvh, msurf.faces, m.X.data(), p0, 1e140, pd.free_edge_mask, pd.edge_tol);
                    if (pr.face_idx >= 0) {
                        sp.ref_mf = pr.face_idx;
                        sp.ref_g0 = pr.signed_gap;
                        for (int d = 0; d < 3; d++) sp.ref_n[d] = pr.n_out[d];
                        double dNx[6], dNe[6];
                        tri6_shape(pr.xi, pr.eta, sp.ref_Nm, dNx, dNe);
                        register_seen_pair((int)pi, sp.entity_idx, pr.face_idx);
                    }
                }
            } else {
                const double halo_margin = pd.halo(1.5);
                std::vector<std::pair<int, int>> order; // by node: the rows then only grow at their end
                for (const auto &sp : pd.slave_pts) order.push_back({sp.entity_idx, sp.nd[0]});
                std::sort(order.begin(), order.end());
                std::vector<int> near;
                for (const auto &sp : order) {
                    const double *xp = &m.X[3 * (size_t)sp.second];
                    const double slo[3] = {xp[0] - halo_margin, xp[1] - halo_margin, xp[2] - halo_margin};
                    const double shi[3] = {xp[0] + halo_margin, xp[1] + halo_margin, xp[2] + halo_margin};
                    near.clear();
                    pd.bvh.query_aabb(slo, shi, [&](int mfi) { near.push_back(mfi); });
                    coarse_pattern_version_ += seen_.insert_row((int)pi, sp.first, near);
                }
            }
        }
    }

    seen_.pack();

    std::sort(all_nodes.begin(), all_nodes.end());
    all_nodes.erase(std::unique(all_nodes.begin(), all_nodes.end()), all_nodes.end());
    contact_nodes_ = std::move(all_nodes);
    node_to_cidx_.assign((size_t)m.n_nodes, -1);
    for (size_t i = 0; i < contact_nodes_.size(); i++) node_to_cidx_[(size_t)contact_nodes_[i]] = (int)i;
    cached_u_contact_.assign(3 * contact_nodes_.size(), 0.0);
    u_committed_contact_.assign(3 * contact_nodes_.size(), 0.0);
    cache_valid_ = false;
}

void ContactContributor::begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed)
{
    sfix_ = &step_fixed;
    frozen_ = step_idx >= 0 && step_idx < (int)m_.step_data.size() && m_.step_data[(size_t)step_idx].is_frequency;
    if (nlgeom != nlgeom_ || frozen_) cache_valid_ = false;
    nlgeom_ = nlgeom;
    tangents_ = frozen_ ? PAIRING_UPDATES + 1 : 0;
    committed_ = -1;
    forget_rim_moves();
}

void ContactContributor::forget_rim_moves()
{
    for (auto &pd : pairs_) for (auto &sp : pd.slave_pts) { sp.rim_moves = 0; sp.left_mf = -1; sp.between = false; sp.holds_range = sp.in_range_committed; }
    range_renewals_ = 0;
}

int ContactContributor::kept_at_rim() const
{
    int n = 0;
    for (const auto &pd : pairs_) for (const auto &sp : pd.slave_pts) n += sp.rim_moves >= 2 && sp.cur_mf >= 0;
    return n;
}

bool ContactContributor::contact_u_matches(const Vec &u_nodes) const
{
    if (!cache_valid_) return false;
    const double *up = u_nodes.data();
    const double *cp = cached_u_contact_.data();
    const size_t nc = contact_nodes_.size();
    for (size_t i = 0; i < nc; i++) {
        const size_t off = 3 * (size_t)contact_nodes_[i];
        if (up[off + 0] != cp[3 * i + 0] || up[off + 1] != cp[3 * i + 1] || up[off + 2] != cp[3 * i + 2])
            return false;
    }
    return true;
}

void ContactContributor::record_contact_u(const Vec &u_nodes)
{
    const double *up = u_nodes.data();
    const double *X0 = m_.X.data();
    double *Xc = X_cur_.data();
    double *cp = cached_u_contact_.data();
    const size_t nc = contact_nodes_.size();
    for (size_t i = 0; i < nc; i++) {
        const size_t off = 3 * (size_t)contact_nodes_[i];
        const double ux = up[off + 0], uy = up[off + 1], uz = up[off + 2];
        cp[3 * i + 0] = ux; cp[3 * i + 1] = uy; cp[3 * i + 2] = uz;
        Xc[off + 0] = X0[off + 0] + ux;
        Xc[off + 1] = X0[off + 1] + uy;
        Xc[off + 2] = X0[off + 2] + uz;
    }
    cache_valid_ = true;
}

// appends the coarse nodes of solver node fnode to arr (room for 8), each once; nothing before node_to_cidx_ is filled
void ContactContributor::push_coarse(int fnode, int *arr, int &cnt) const
{
    const int ci = (fnode >= 0 && fnode < (int)node_to_cidx_.size()) ? node_to_cidx_[(size_t)fnode] : -1;
    if (ci < 0) return;
    for (int k = 0; k < 2; k++) {
        const int cq = cnode_cq_[2 * (size_t)ci + (size_t)k];
        if (cq >= 0) push_unique(cq, arr, cnt, 8);
    }
}

int ContactContributor::slave_coarse_nodes(const PairData &pd, int entity, int arr[8]) const
{
    int cnt = 0;
    if (pd.surface_to_surface) {
        const auto &sf = m_.surfaces[(size_t)pd.slave_surf].faces[(size_t)entity];
        for (int a = 0; a < 6; a++) push_coarse(sf.nd[a], arr, cnt);
    } else {
        push_coarse(entity, arr, cnt);
    }
    return cnt;
}

void ContactContributor::register_seen_pair(int pair_idx, int entity_idx, int mf_idx)
{
    if (!seen_.insert(pair_idx, entity_idx, mf_idx)) return;
    if (!coarse_seeded_) {
        coarse_pattern_version_++;
        return;
    }

    // Only bump coarse_pattern_version_ if this new (slave, master) pair introduces a cross coarse
    // (cq_s, cq_m) edge outside the already-seeded coarse sparsity graph.
    const PairData &pd = pairs_[(size_t)pair_idx];
    int s_cn[8], m_cn[8];
    const int ns_c = slave_coarse_nodes(pd, entity_idx, s_cn);
    int nm_c = 0;
    const auto &mf = m_.surfaces[(size_t)pd.master_surf].faces[(size_t)mf_idx];
    for (int b = 0; b < 6; b++) push_coarse(mf.nd[b], m_cn, nm_c);

    for (int i = 0; i < ns_c; i++) {
        for (int j = 0; j < nm_c; j++) {
            if (s_cn[i] == m_cn[j]) continue;
            const uint64_t pk = pack_cq_pair(s_cn[i], m_cn[j]);
            if (!std::binary_search(seeded_cq_pairs_.begin(), seeded_cq_pairs_.end(), pk)) {
                coarse_pattern_version_++;
                return;
            }
        }
    }
}

void ContactContributor::seed_active_halo_cur()
{
    const double *Xc = X_cur_.data();
    std::unordered_set<uint64_t> done_ent;
    done_ent.reserve(active_pts_.size());
    double Xsf[18], Xmf[18];
    for (const auto &ap : active_pts_) {
        const PairData &pd = pairs_[(size_t)ap.pair_idx];
        if (pd.small_sliding) continue;
        const uint64_t ekey = ((uint64_t)(uint8_t)ap.pair_idx << 56) | (uint64_t)(uint32_t)ap.entity_idx;
        if (!done_ent.insert(ekey).second) continue;
        const auto &ssurf = m_.surfaces[(size_t)pd.slave_surf];
        const auto &msurf = m_.surfaces[(size_t)pd.master_surf];
        const double halo_margin = pd.halo(1.5);
        if (pd.surface_to_surface) {
            const auto &sf = ssurf.faces[(size_t)ap.entity_idx];
            gather_face_coords(sf, Xc, Xsf);
            double slo[3], shi[3];
            tri6_bezier_aabb(Xsf, slo, shi);
            for (int d = 0; d < 3; d++) { slo[d] -= halo_margin; shi[d] += halo_margin; }
            double ns_avg[3], s_a2 = 0.0;
            face_corner_normal(Xsf, ns_avg, s_a2);
            pd.bvh.query_aabb(slo, shi, [&](int mfi) {
                gather_face_coords(msurf.faces[(size_t)mfi], Xc, Xmf);
                double nm_avg[3], m_a2 = 0.0;
                face_corner_normal(Xmf, nm_avg, m_a2);
                if (dot3(ns_avg, nm_avg) >= -0.1) return;
                seen_.insert(ap.pair_idx, ap.entity_idx, mfi);
            });
        } else {
            const double *xp = Xc + 3 * (size_t)ap.entity_idx;
            const double slo[3] = {xp[0] - halo_margin, xp[1] - halo_margin, xp[2] - halo_margin};
            const double shi[3] = {xp[0] + halo_margin, xp[1] + halo_margin, xp[2] + halo_margin};
            pd.bvh.query_aabb(slo, shi, [&](int mfi) {
                seen_.insert(ap.pair_idx, ap.entity_idx, mfi);
            });
        }
    }
}

void ContactContributor::ensure_tls(int nt) const
{
    const size_t nc = contact_nodes_.size();
    if ((int)tls_.size() < nt) tls_.resize((size_t)nt);
    for (int t = 0; t < nt; t++) {
        auto &tl = tls_[(size_t)t];
        if (tl.f64.size() < 3 * nc) tl.f64.resize(3 * nc, 0.0);
        if (tl.f32.size() < 3 * nc) tl.f32.resize(3 * nc, 0.0f);
        if (tl.d3.size() < 6 * nc) tl.d3.resize(6 * nc, 0.0);
    }
    if (u_c_f32_.size() < 3 * nc) u_c_f32_.resize(3 * nc, 0.0f);
    if (u_c_f64_.size() < 3 * nc) u_c_f64_.resize(3 * nc, 0.0);
}

// adds the first nt per-thread buffers (N numbers per contact node) to out (STRIDE numbers per solver node)
template <int N, int STRIDE, class T>
void ContactContributor::reduce_tls(std::vector<T> ContactTls::*buf, int nt, T *out) const
{
    const size_t nc = contact_nodes_.size();
    if (nt >= 2 && nc >= 2048) {
        auto merge = [&](int t) {
            const size_t lo = nc * (size_t)t / (size_t)nt;
            const size_t hi = nc * (size_t)(t + 1) / (size_t)nt;
            for (size_t ci = lo; ci < hi; ci++) {
                T s[N] = {};
                for (int w = 0; w < nt; w++) {
                    const T *lf = (tls_[(size_t)w].*buf).data() + N * ci;
                    for (int k = 0; k < N; k++) s[k] += lf[k];
                }
                T *dst = out + STRIDE * (size_t)contact_nodes_[ci];
                for (int k = 0; k < N; k++) dst[k] += s[k];
            }
        };
        fsspin::pfor(nt, merge);
    } else {
        T *f0 = (tls_[0].*buf).data();
        for (int w = 1; w < nt; w++) {
            const T *fw = (tls_[(size_t)w].*buf).data();
            for (size_t k = 0; k < N * nc; k++) f0[k] += fw[k];
        }
        for (size_t ci = 0; ci < nc; ci++) {
            T *dst = out + STRIDE * (size_t)contact_nodes_[ci];
            for (int k = 0; k < N; k++) dst[k] += f0[N * ci + (size_t)k];
        }
    }
}

void ContactContributor::build_f32_cache() const
{
    const size_t n_act = active_pts_.size();
    active_f32_.resize(n_act);
    if (any_friction_) active_fric_f32_.resize(n_act);
    else active_fric_f32_.clear();

    auto pack_range = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i++) {
            const ActivePt &ap = active_pts_[i];
            ActivePtF32 &dst = active_f32_[i];
            dst.ns = (uint8_t)ap.ns;
            dst.flags = (uint8_t)((ap.has_geom ? 1u : 0u) |
                                  (ap.has_fric ? 2u : 0u) |
                                  (ap.fric_bent ? 4u : 0u));
            for (int a = 0; a < ap.ns; a++) {
                dst.s_cidx[a] = ap.s_cidx[a];
                dst.Ns[a] = (float)ap.Ns[a];
            }
            for (int b = 0; b < 6; b++) {
                dst.m_cidx[b] = ap.m_cidx[b];
                dst.Nm[b] = (float)ap.Nm[b];
                dst.dNm0[b] = (float)ap.dNm0[b];
                dst.dNm1[b] = (float)ap.dNm1[b];
            }
            for (int d = 0; d < 3; d++) {
                dst.n[d] = (float)ap.n[d];
                dst.t0[d] = (float)ap.t0[d];
                dst.t1[d] = (float)ap.t1[d];
            }
            dst.m00 = (float)ap.kn;
            dst.m11 = (float)ap.M5[1][1];
            dst.m12 = (float)ap.M5[1][2];
            dst.m22 = (float)ap.M5[2][2];
            dst.m13 = (float)ap.M5[1][3];
            dst.m14 = (float)ap.M5[1][4];
            dst.m24 = (float)ap.M5[2][4];
            dst.g   = (float)ap.g;
            if (ap.has_fric) {
                dst.fric_idx = (int)i;
                ActiveFricF32 &fr = active_fric_f32_[i];
                fr.Hi00 = (float)ap.Hi00; fr.Hi01 = (float)ap.Hi01; fr.Hi11 = (float)ap.Hi11;
                fr.mi00 = (float)ap.mi00; fr.mi01 = (float)ap.mi01; fr.mi11 = (float)ap.mi11;
                fr.k00  = (float)ap.k00;  fr.k01  = (float)ap.k01;  fr.k11  = (float)ap.k11;
                fr.kt_w_raw   = (float)ap.kt_w_raw;
                fr.slip_scale = (float)ap.fric_slip_scale;
                fr.mu_kn      = (float)ap.fric_mu_kn;
                fr.wVn        = (float)ap.fric_wVn;
                for (int d = 0; d < 3; d++) {
                    fr.dir[d]   = (float)ap.fric_dir[d];
                    fr.off[d]   = (float)ap.fric_off[d];
                    fr.tau_w[d] = (float)ap.fric_tau_w[d];
                    fr.wV[d]    = (float)ap.fric_wV[d];
                    fr.dum0[d]  = (float)ap.fric_dum0[d];
                    fr.dum1[d]  = (float)ap.fric_dum1[d];
                }
            }
        }
    };

    const int nt = fsspin::threads();
    if (nt >= 2 && n_act >= 1024) {
        auto work = [&](int t) {
            pack_range(n_act * (size_t)t / (size_t)nt, n_act * (size_t)(t + 1) / (size_t)nt);
        };
        fsspin::pfor(nt, work);
    } else {
        pack_range(0, n_act);
    }
    f32_cache_valid_ = true;
}

// LINEAR, node to surface: a node belongs to the flat triangle with the nearest centre, and crosses an edge of it only
// when it lies more than c0 * sqrt(area) beyond. That far past the edge of the surface it leaves contact. Measured on
// the reference (nodes that start on a node of the master surface and slide less than that keep their face).
Tri6Proj ContactContributor::node_projection(const PairData &pd, const std::vector<Model::SurfFace> &faces, const double *X,
                                             const double x[3], double w0, int seed, bool keep, bool *past)
{
    if (pd.flat_adj.empty() || !(w0 > 0.0))
        return project_on_surface(pd.bvh, faces, X, x, 1e140, pd.free_edge_mask, pd.edge_tol, seed);
    Tri6Proj pr = pd.bvh.closest_point(faces, X, x, 1e140, seed);
    if (pr.face_idx < 0) return pr;
    thread_local std::vector<int> near;
    near.assign(1, pr.face_idx);
    if (!pd.mf_local_nd.empty())
        for (int a = 0; a < 6; a++) {
            const size_t loc = (size_t)pd.mf_local_nd[6 * (size_t)pr.face_idx + (size_t)a];
            for (int k = pd.mnode_face_off[loc]; k < pd.mnode_face_off[loc + 1]; k++)
                if (std::find(near.begin(), near.end(), pd.mnode_face_idx[(size_t)k]) == near.end()) near.push_back(pd.mnode_face_idx[(size_t)k]);
        }
    const double tol = pd.c0_lin * std::sqrt(w0);
    const int t = flat_triangle(faces, X, pd.flat_adj, near.data(), (int)near.size(), x, tol);
    if (t / 4 != pr.face_idx) {
        double lX[18];
        gather_face_coords(faces[(size_t)(t / 4)], X, lX);
        pr = tri6_closest_point(lX, x);
        pr.face_idx = t / 4;
    }
    if (!passes_free_edge_filter(pr, x, pd.free_edge_mask[(size_t)pr.face_idx], tol)) {
        if (!keep || !passes_free_edge_filter(pr, x, pd.free_edge_mask[(size_t)pr.face_idx], pd.edge_tol)) pr.face_idx = -1;
        else if (past) *past = true;
    }
    return pr;
}

void ContactContributor::evaluate_active_state(const Vec &u_nodes, Vec *f_int_nodes)
{
    if (committed_ >= 0 && !contact_u_matches(u_nodes)) {
        tangents_ -= committed_;
        committed_ = -1;
        forget_rim_moves();
    }
    record_contact_u(u_nodes);
    active_pts_.clear();
    for (auto &tl : tls_) tl.pts.clear();
    struct Run { int t; size_t lo, hi; };
    std::vector<Run> runs; // of active_pts_: the points of a pair by thread
    const auto new_pts = [&](int threads) {
        for (int t = 0; t < threads; t++) {
            size_t lo = 0;
            for (const Run &r : runs) if (r.t == t) lo = r.hi;
            runs.push_back({t, lo, tls_[(size_t)t].pts.size()});
        }
    };
    f32_cache_valid_ = smoother_kept_;
    if (any_friction_) {
        for (auto &pd : pairs_) {
            if (!pd.has_friction) continue;
            for (auto &sp : pd.slave_pts) {
                sp.fric_trial = sp.fric_committed;
                sp.fric_trial.in_contact = false;
                for (double &v : sp.fric_trial.tau) v = 0.0;
            }
        }
    }

    const double *up = u_nodes.data();
    const double *Xc = X_cur_.data();
    const double *X0 = m_.X.data();
    const auto start_of = [&](const PairData &pd) { return pd.touch_u.empty() ? u_committed_contact_.data() : pd.touch_u.data(); };
    double *fp = f_int_nodes ? f_int_nodes->data() : nullptr;

    std::mutex plane_mutex;
    if (planes_on_) {
        size_t k = 0;
        for (auto &pd : pairs_) { pd.plane_off = k; k += pd.slave_pts.size(); }
        plane_slot_.resize(k);
        for (auto &pl : plane_slot_) pl.pair_idx = -1;
        planes_.clear();
    }
    planes_valid_ = false;

    auto friction_stiffness = [](const PairData &pd, int mf_idx) {
        if (pd.k_tan > 0.0) return pd.k_tan;
        if (pd.po_type == Deck::PressureOverclosure::Linear) return 0.5 * pd.k_lin;
        if (pd.po_type == Deck::PressureOverclosure::Hard) return 25.0 * pd.master_E[(size_t)mf_idx];
        return std::max(0.5 * pd.p0_exp * std::log(100.0) / pd.c0_exp, 0.1 * pd.master_E[(size_t)mf_idx]);
    };
    // Slip of a point that friction works against, and the friction stress it starts from
    // Finite sliding of a point: slip since the start of the run, seen from the master point it now touches, less
    // the part that stays when the load goes. That part is kept while the point is open. The small tension of a
    // point just off the surface holds it like a pressure of the same size. Both as CalculiX 2.24 does it,
    // measured on its results: 1e-6 of the friction stress over 1 to 4 steps with nodes that open and close.
    auto friction_trial = [&](const PairData &pd, const SlavePt *sp, int entity_idx, double xi_s, double eta_s, int ns,
                              const int *s_nd, const double *Ns, const Model::SurfFace &mf, const double *Nm,
                              double du_rel[3], double tau_c[3]) {
        const bool keeps_slip = sp && !pd.small_sliding && !starts_here(*sp);
        const double *from = start_of(pd);
        for (int d = 0; d < 3; d++) du_rel[d] = tau_c[d] = 0.0;
        auto add = [&](int nd, double c) {
            const int ci = keeps_slip ? -1 : node_to_cidx_[(size_t)nd];
            const double *u1 = up + 3 * (size_t)nd, *u0 = ci >= 0 ? from + 3 * (size_t)ci : nullptr;
            for (int d = 0; d < 3; d++) du_rel[d] += c * (u1[d] - (u0 ? u0[d] : 0.0));
        };
        for (int a = 0; a < ns; a++) add(s_nd[a], Ns[a]);
        for (int b = 0; b < 6; b++) add(mf.nd[b], -Nm[b]);
        if (keeps_slip) {
            for (int i = 0; i < 3; i++) du_rel[i] -= sp->fric_committed.slip[i];
        } else if (sp) { // zero for a point that starts here
            if (sp->fric_committed.in_contact)
                for (int i = 0; i < 3; i++) tau_c[i] = sp->fric_committed.tau[i];
        } else pd.face_fric_committed.at(entity_idx, xi_s, eta_s, tau_c);
    };

    // LINEAR, node to surface: nothing acts beyond a clearance of c0 * sqrt(area). A point that was in range when the
    // increment began carries up to 1 % of an edge while Newton is on its way (renew_pairing).
    auto range_of = [&](const PairData &pd, const SlavePt &sp) {
        const double r = pd.c0_lin * std::sqrt(sp.w0);
        if (!sp.holds_range || (renewing_ && !sp.in_range)) return r;
        return renewing_ ? let_go_ * r : std::max(r, pd.edge_tol);
    };

    // Thread-safe helper to emit one active contact point into thread-local or global outputs. off: only its plane counts
    auto emit_active = [&](int pi, int slave_pt_idx, int entity_idx, int mf_idx, int ns,
                           const int s_nd[6], const double Ns[6], const Model::SurfFace &mf,
                           const double Xmf[18], const double Nm[6], const double dNm0[6], const double dNm1[6],
                           double xi_s, double eta_s,
                           const double n[3], const double t0[3], const double t1[3],
                           double g, double w0, bool use_geom, PairData &pd,
                           std::vector<ActivePt> &dst_pts, double *dst_f, bool dst_is_cidx, bool off) {
        const double k_pen = (pd.po_type == Deck::PressureOverclosure::Hard)
            ? (50.0 * pd.master_E[(size_t)mf_idx])
            : pd.k_lin;
        const SlavePt *const spc = slave_pt_idx >= 0 ? &pd.slave_pts[(size_t)slave_pt_idx] : nullptr;
        if (planes_on_ && g <= pd.mean_edge + pd.c0_lin * std::sqrt(w0)) {
            PlanePt pl;
            pl.key = pack_sm_key(pi, entity_idx, spc && !spc->between ? 0 : mf_idx);
            pl.pair_idx = pi;
            pl.ns = ns;
            for (int a = 0; a < ns; a++) { pl.s_cidx[a] = node_to_cidx_[(size_t)s_nd[a]]; pl.Ns[a] = Ns[a]; }
            for (int b = 0; b < 6; b++) { pl.m_cidx[b] = node_to_cidx_[(size_t)mf.nd[b]]; pl.Nm[b] = Nm[b]; }
            for (int d = 0; d < 3; d++) pl.n[d] = n[d];
            pl.g0 = g; pl.w0 = w0; pl.k_pen = k_pen;
            if (spc && pd.sigma_inf > 0.0) { pl.range = range_of(pd, *spc); pl.in_range = spc->in_range; }
            if (pd.has_friction) {
                double du[3], tc[3];
                friction_trial(pd, spc, entity_idx, xi_s, eta_s, ns, s_nd, Ns, mf, Nm, du, tc);
                pl.fric = true;
                pl.k_t = friction_stiffness(pd, mf_idx);
                for (int d = 0; d < 3; d++) pl.V0[d] = tc[d] + pl.k_t * du[d];
            }
            if (spc && !(spc->between && mf_idx == spc->left_mf)) plane_slot_[pd.plane_off + (size_t)slave_pt_idx] = pl;
            else {
                std::lock_guard<std::mutex> lock(plane_mutex);
                planes_.push_back(pl);
            }
        }
        if (off) return;
        double p = 0.0, kn_area = 0.0;
        eval_pressure_law(pd.po_type, k_pen, pd.c0_exp, pd.p0_exp, pd.sigma_inf, g, pd.mean_edge, p, kn_area);
        if (!(p > 0.0) && !(kn_area > 0.0)) return;

        const double wp = w0 * p;
        const double kn = w0 * kn_area;

        ActivePt ap;
        ap.pair_idx = pi;
        ap.slave_pt_idx = slave_pt_idx;
        ap.entity_idx = entity_idx;
        ap.mf_idx = mf_idx;
        ap.ns = ns;
        for (int a = 0; a < ns; a++) {
            ap.s_nd[a] = s_nd[a];
            ap.s_cidx[a] = node_to_cidx_[(size_t)s_nd[a]];
            ap.Ns[a] = Ns[a];
        }
        for (int b = 0; b < 6; b++) {
            ap.m_nd[b] = mf.nd[b];
            ap.m_cidx[b] = node_to_cidx_[(size_t)mf.nd[b]];
            ap.Nm[b] = Nm[b];
            ap.dNm0[b] = dNm0[b];
            ap.dNm1[b] = dNm1[b];
        }
        for (int d = 0; d < 3; d++) { ap.n[d] = n[d]; ap.t0[d] = t0[d]; ap.t1[d] = t1[d]; }
        ap.g = g;
        ap.p = p;
        ap.w0 = w0;
        ap.kn = kn;
        ap.xi_s = xi_s;
        ap.eta_s = eta_s;
        ap.M5[0][0] = kn;

        if (dst_f && wp != 0.0) {
            const double fn0 = wp * n[0], fn1 = wp * n[1], fn2 = wp * n[2];
            for (int a = 0; a < ns; a++) {
                const double c = Ns[a];
                double *dst = dst_f + 3 * (size_t)(dst_is_cidx ? ap.s_cidx[a] : ap.s_nd[a]);
                dst[0] -= c * fn0; dst[1] -= c * fn1; dst[2] -= c * fn2;
            }
            for (int b = 0; b < 6; b++) {
                const double c = Nm[b];
                double *dst = dst_f + 3 * (size_t)(dst_is_cidx ? ap.m_cidx[b] : ap.m_nd[b]);
                dst[0] += c * fn0; dst[1] += c * fn1; dst[2] += c * fn2;
            }
        }

        if (use_geom && wp != 0.0) {
            const double m00 = dot3(t0, t0), m01 = dot3(t0, t1), m11 = dot3(t1, t1);
            const double det_m = m00 * m11 - m01 * m01;
            if (det_m > 1e-30) {
                const double inv_dm = 1.0 / det_m;
                const double mi00 = m11 * inv_dm, mi01 = -m01 * inv_dm, mi11 = m00 * inv_dm;

                double x_xx[3], x_yy[3], x_xy[3];
                for (int i = 0; i < 3; i++) {
                    x_xx[i] = 4.0 * (Xmf[0 + i] + Xmf[3 + i] - 2.0 * Xmf[9 + i]);
                    x_yy[i] = 4.0 * (Xmf[0 + i] + Xmf[6 + i] - 2.0 * Xmf[15 + i]);
                    x_xy[i] = 4.0 * (Xmf[0 + i] - Xmf[9 + i] + Xmf[12 + i] - Xmf[15 + i]);
                }
                const double k00 = dot3(n, x_xx), k01 = dot3(n, x_xy), k11 = dot3(n, x_yy);
                const double H00 = m00 - g * k00, H01 = m01 - g * k01, H11 = m11 - g * k11;
                const double det_H = H00 * H11 - H01 * H01;

                double Hi00 = mi00, Hi01 = mi01, Hi11 = mi11;
                double C00 = 0.0, C01 = 0.0, C11 = 0.0;
                if (det_H > 1e-8 * det_m) {
                    const double inv_dH = 1.0 / det_H;
                    Hi00 = H11 * inv_dH;
                    Hi01 = -H01 * inv_dH;
                    Hi11 = H00 * inv_dH;
                    const double T00 = mi00 * k00 + mi01 * k01;
                    const double T01 = mi00 * k01 + mi01 * k11;
                    const double T10 = mi01 * k00 + mi11 * k01;
                    const double T11 = mi01 * k01 + mi11 * k11;
                    C00 = T00 * Hi00 + T01 * Hi01;
                    C01 = 0.5 * ((T00 * Hi01 + T01 * Hi11) + (T10 * Hi00 + T11 * Hi01));
                    C11 = T10 * Hi01 + T11 * Hi11;
                }

                ap.has_geom = true;
                ap.Hi00 = Hi00; ap.Hi01 = Hi01; ap.Hi11 = Hi11;
                ap.mi00 = mi00; ap.mi01 = mi01; ap.mi11 = mi11;
                ap.k00 = k00; ap.k01 = k01; ap.k11 = k11;
                ap.M5[1][1] = wp * C00;      ap.M5[1][2] = wp * C01;
                ap.M5[2][1] = wp * C01;      ap.M5[2][2] = wp * C11;

                ap.M5[1][3] = wp * Hi00;     ap.M5[1][4] = wp * Hi01;
                ap.M5[2][3] = wp * Hi01;     ap.M5[2][4] = wp * Hi11;
                ap.M5[3][1] = wp * Hi00;     ap.M5[4][1] = wp * Hi01;
                ap.M5[3][2] = wp * Hi01;     ap.M5[4][2] = wp * Hi11;

                ap.M5[3][3] = wp * g * Hi00; ap.M5[3][4] = wp * g * Hi01;
                ap.M5[4][3] = wp * g * Hi01; ap.M5[4][4] = wp * g * Hi11;
            }
        }

        // Coulomb friction return mapping & exact consistent tangent state
        // A point that only touches (no pressure yet) carries no friction stress but does not move sideways either: without
        // that stiffness nothing holds a part that lies on its floor by friction alone in the first iteration.
        if (pd.has_friction) {
            const double k_t = friction_stiffness(pd, mf_idx);
            SlavePt *sp_ptr = (slave_pt_idx >= 0) ? &pd.slave_pts[(size_t)slave_pt_idx] : nullptr;
            const bool keeps_slip = sp_ptr && !pd.small_sliding, here = keeps_slip && starts_here(*sp_ptr);
            double du_rel[3], tau_c_raw[3];
            friction_trial(pd, sp_ptr, entity_idx, xi_s, eta_s, ns, s_nd, Ns, mf, Nm, du_rel, tau_c_raw);
            if (ap.has_geom)
                for (int b = 0; b < 6; b++) {
                    const int ci = keeps_slip && !here ? -1 : ap.m_cidx[b];
                    const double *u1 = up + 3 * (size_t)mf.nd[b], *u0 = ci >= 0 ? start_of(pd) + 3 * (size_t)ci : nullptr;
                    for (int d = 0; d < 3; d++) {
                        const double du = u1[d] - (u0 ? u0[d] : 0.0);
                        ap.fric_dum0[d] += dNm0[b] * du;
                        ap.fric_dum1[d] += dNm1[b] * du;
                    }
                }

            const double V[3] = {
                tau_c_raw[0] + k_t * du_rel[0],
                tau_c_raw[1] + k_t * du_rel[1],
                tau_c_raw[2] + k_t * du_rel[2]
            };
            const double Vn = dot3(V, n);
            const double tau_tr[3] = {V[0] - Vn * n[0], V[1] - Vn * n[1], V[2] - Vn * n[2]};
            const double tau_norm = std::sqrt(dot3(tau_tr, tau_tr));
            const double tau_lim = here && late_holds_ ? 1e300 : pd.mu_fric * std::fabs(p);
            double tau[3];
            ap.has_fric = true;
            ap.kt_w_raw = w0 * k_t;
            ap.fric_wV[0] = w0 * V[0];
            ap.fric_wV[1] = w0 * V[1];
            ap.fric_wV[2] = w0 * V[2];
            ap.fric_wVn = w0 * Vn;
            FrictionWay way;
            if (follows_way_ && !frozen_ && tau_lim < 1e300) {
                way.k_t = k_t;
                double du[3] = {du_rel[0], du_rel[1], du_rel[2]};
                if (keeps_slip && !here) {
                    du[0] = du[1] = du[2] = 0.0;
                    auto add = [&](int nd, double c) {
                        const int ci = node_to_cidx_[(size_t)nd];
                        for (int d = 0; ci >= 0 && d < 3; d++) du[d] += c * (up[3 * (size_t)nd + (size_t)d] - start_of(pd)[3 * (size_t)ci + (size_t)d]);
                    };
                    for (int a = 0; a < ns; a++) add(s_nd[a], Ns[a]);
                    for (int b = 0; b < 6; b++) add(mf.nd[b], -Nm[b]);
                }
                way.go(pd, k_pen, g, p, kn_area, n, tau_tr, du);
            }
            if (way.bent) {
                for (int d = 0; d < 3; d++) {
                    tau[d] = way.tau[d];
                    ap.fric_dir[d] = way.dir[d];
                    ap.fric_off[d] = std::sqrt(std::max(0.0, 1.0 - way.along / way.across)) * way.dir[d];
                }
                ap.fric_bent = true;
                ap.fric_slip = way.slides;
                ap.fric_slip_scale = way.across;
                ap.kt_w = w0 * k_t * way.across;
                ap.fric_mu_kn = w0 * way.normal;
            } else if (tau_norm <= tau_lim || tau_norm <= 1e-30) {
                tau[0] = tau_tr[0]; tau[1] = tau_tr[1]; tau[2] = tau_tr[2];
                ap.fric_slip = false;
                ap.fric_slip_scale = 1.0;
                ap.kt_w = w0 * k_t;
                ap.fric_mu_kn = 0.0;
            } else {
                const double inv = 1.0 / tau_norm;
                ap.fric_dir[0] = tau_tr[0] * inv;
                ap.fric_dir[1] = tau_tr[1] * inv;
                ap.fric_dir[2] = tau_tr[2] * inv;
                for (int d = 0; d < 3; d++) ap.fric_off[d] = ap.fric_dir[d];
                ap.fric_bent = true;
                tau[0] = tau_lim * ap.fric_dir[0];
                tau[1] = tau_lim * ap.fric_dir[1];
                tau[2] = tau_lim * ap.fric_dir[2];
                ap.fric_slip = true;
                ap.fric_slip_scale = tau_lim * inv;
                ap.kt_w = w0 * k_t * ap.fric_slip_scale;
                ap.fric_mu_kn = std::copysign(pd.mu_fric * kn, p);
            }
            ap.fric_tau_w[0] = w0 * tau[0];
            ap.fric_tau_w[1] = w0 * tau[1];
            ap.fric_tau_w[2] = w0 * tau[2];
            if (frozen_) { // small vibration: every contact in range holds sideways, also one that slid in the preload or sits just off the surface
                ap.fric_slip = ap.fric_bent = false;
                ap.fric_slip_scale = 1.0;
                ap.kt_w = w0 * k_t;
                ap.fric_mu_kn = ap.fric_wVn = 0.0;
                ap.fric_off[0] = ap.fric_off[1] = ap.fric_off[2] = 0.0;
                for (int d = 0; d < 3; d++) ap.fric_tau_w[d] = ap.fric_wV[d] = ap.fric_dum0[d] = ap.fric_dum1[d] = 0.0;
            }

            if (sp_ptr) {
                sp_ptr->fric_trial.in_contact = true;
                sp_ptr->fric_trial.tau[0] = tau[0];
                sp_ptr->fric_trial.tau[1] = tau[1];
                sp_ptr->fric_trial.tau[2] = tau[2];
                if (here) { // from the next increment on it counts from the start of the run like all others
                    for (double &v : sp_ptr->fric_trial.slip) v = 0.0;
                    auto add = [&](int nd, double c) { for (int d = 0; d < 3; d++) sp_ptr->fric_trial.slip[d] += c * up[3 * (size_t)nd + (size_t)d]; };
                    for (int a = 0; a < ns; a++) add(s_nd[a], Ns[a]);
                    for (int b = 0; b < 6; b++) add(mf.nd[b], -Nm[b]);
                    for (int i = 0; i < 3; i++) sp_ptr->fric_trial.slip[i] -= tau[i] / k_t;
                } else if (keeps_slip) {
                    for (int i = 0; i < 3; i++) sp_ptr->fric_trial.slip[i] += du_rel[i] - tau[i] / k_t;
                }
            }

            if (dst_f) {
                const double ft0 = ap.fric_tau_w[0], ft1 = ap.fric_tau_w[1], ft2 = ap.fric_tau_w[2];
                for (int a = 0; a < ns; a++) {
                    const double c = Ns[a];
                    double *dst = dst_f + 3 * (size_t)(dst_is_cidx ? ap.s_cidx[a] : ap.s_nd[a]);
                    dst[0] += c * ft0; dst[1] += c * ft1; dst[2] += c * ft2;
                }
                for (int b = 0; b < 6; b++) {
                    const double c = Nm[b];
                    double *dst = dst_f + 3 * (size_t)(dst_is_cidx ? ap.m_cidx[b] : ap.m_nd[b]);
                    dst[0] -= c * ft0; dst[1] -= c * ft1; dst[2] -= c * ft2;
                }
            }
        }

        dst_pts.push_back(ap);
    };

    // The manual of the reference: contact is looked up again in the first 8 iterations of an increment, then kept.
    const bool update_pairing = tangents_ <= PAIRING_UPDATES;
    auto out_of_range = [&](SlavePt &sp, const PairData &pd, double g) {
        if (!(pd.sigma_inf > 0.0)) return false;
        if (update_pairing) {
            sp.in_range = g <= range_of(pd, sp);
            sp.past_range = sp.in_range ? std::max(0.0, g / (pd.c0_lin * std::sqrt(sp.w0)) - 1.0) : 0.0;
            if (renewing_ && !sp.in_range) sp.holds_range = false;
        }
        return !sp.in_range;
    };

    const double zero6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double zero3[3] = {0.0, 0.0, 0.0};
    const int nt = std::max(1, fsspin::threads());
    // eval(i, points, forces, forces are per contact node) for i < n: in threads from min_n on, in blocks or cyclic. The
    // points stay in the buffers of the threads until all pairs are done; the split sets the order of active_pts_.
    auto collect = [&](size_t n, size_t min_n, bool cyclic, const auto &eval) {
        if (nt < 2 || n < min_n) {
            ensure_tls(1);
            for (size_t i = 0; i < n; i++) eval(i, tls_[0].pts, fp, false);
            new_pts(1);
            return;
        }
        ensure_tls(nt);
        auto work = [&](int t) {
            auto &lpts = tls_[(size_t)t].pts;
            double *lfc = fp ? tls_[(size_t)t].f64.data() : nullptr;
            if (lfc) std::memset(lfc, 0, 3 * contact_nodes_.size() * sizeof(double));
            const size_t lo = cyclic ? (size_t)t : n * (size_t)t / (size_t)nt;
            const size_t hi = cyclic ? n : n * (size_t)(t + 1) / (size_t)nt;
            for (size_t i = lo; i < hi; i += cyclic ? (size_t)nt : 1) eval(i, lpts, lfc, true);
        };
        fsspin::pfor(nt, work);
        new_pts(nt);
        if (fp) reduce_tls<3, 3>(&ContactTls::f64, nt, fp);
    };

    for (size_t pi = 0; pi < pairs_.size(); pi++) {
        PairData &pd = pairs_[pi];
        const auto &ssurf = m_.surfaces[(size_t)pd.slave_surf];
        const auto &msurf = m_.surfaces[(size_t)pd.master_surf];

        if (!pd.small_sliding) {
            pd.bvh.refit(msurf.faces, Xc);
        }

        // Branch 1: SMALL SLIDING (both STS mortar-clipped and NTS nodal use pre-projected slave_pts)
        if (pd.small_sliding) {
            const size_t nsp = pd.slave_pts.size();
            auto eval_ss = [&](size_t si, std::vector<ActivePt> &dst_pts, double *dst_f, bool dst_is_cidx) {
                SlavePt &sp = pd.slave_pts[si];
                if (sp.ref_mf < 0) return;
                const auto &mf = msurf.faces[(size_t)sp.ref_mf];
                double du[3] = {0.0, 0.0, 0.0};
                for (int a = 0; a < sp.n_nodes; a++) {
                    const double *us = up + 3 * (size_t)sp.nd[a];
                    const double ns_a = sp.Ns[a];
                    du[0] += ns_a * us[0]; du[1] += ns_a * us[1]; du[2] += ns_a * us[2];
                }
                for (int b = 0; b < 6; b++) {
                    const double *um = up + 3 * (size_t)mf.nd[b];
                    const double nm_b = sp.ref_Nm[b];
                    du[0] -= nm_b * um[0]; du[1] -= nm_b * um[1]; du[2] -= nm_b * um[2];
                }
                const double g = sp.ref_g0 + dot3(du, sp.ref_n);
                const bool off = out_of_range(sp, pd, g);
                if (off && !planes_on_) return;
                double Xmf_dummy[18] = {};
                emit_active((int)pi, (int)si, sp.entity_idx, sp.ref_mf, sp.n_nodes, sp.nd, sp.Ns,
                            mf, Xmf_dummy, sp.ref_Nm, zero6, zero6, sp.xi_s, sp.eta_s,
                            sp.ref_n, zero3, zero3, g, sp.w0, false, pd, dst_pts, dst_f, dst_is_cidx, off);
            };
            collect(nsp, 128, false, eval_ss);
            continue;
        }

        // Branch 2: FINITE SLIDING SURFACE-TO-SURFACE (exact Sutherland-Hodgman mortar overlap clipping, parallelized)
        if (pd.surface_to_surface) {
            const double margin = pd.halo(0.35);
            const size_t nsf = ssurf.faces.size();
            // The corners of a part move much more than the faces do where two edges almost lie on each other. Cut anew in
            // every iteration, the points jump with them, and no tangent knows it: friction then never balances. So after
            // the start of an increment a face is cut anew only where the area over a master face has changed.
            const bool cut = update_pairing || !pd.clips_known, keep = pd.clips_known && tangents_ > 0;
            pd.clips.resize(nsf);
            auto eval_sts_face = [&](size_t sfi, std::vector<ActivePt> &dst_pts, double *dst_f, bool dst_is_cidx) {
                double lXsf[18], lXsf0[18], lXmf[18];
                const auto &sf = ssurf.faces[sfi];
                gather_face_coords(sf, Xc, lXsf);
                gather_face_coords(sf, X0, lXsf0);
                auto &clips = pd.clips[sfi];
                if (cut) {
                    static thread_local std::vector<PairData::Clip> now;
                    now.clear();
                    double slo[3], shi[3];
                    tri6_bezier_aabb(lXsf, slo, shi);
                    for (int d = 0; d < 3; d++) { slo[d] -= margin; shi[d] += margin; }
                    double ns_avg[3], s_a2 = 0.0;
                    face_corner_normal(lXsf, ns_avg, s_a2);
                    pd.bvh.query_aabb(slo, shi, [&](int mfi) {
                        gather_face_coords(msurf.faces[(size_t)mfi], Xc, lXmf);
                        double nm_avg[3], m_a2 = 0.0;
                        face_corner_normal(lXmf, nm_avg, m_a2);
                        if (dot3(ns_avg, nm_avg) >= -0.1) return;
                        PairData::Clip c;
                        c.mf = mfi;
                        c.nv = clip_master_on_slave(lXsf, lXmf, c.poly, c.area);
                        if (c.nv >= 3) now.push_back(c);
                    });
                    if (!keep || PairData::differ(clips, now)) clips = now;
                }

                for (const auto &clip : clips) {
                    const int mfi = clip.mf;
                    const auto &mf = msurf.faces[(size_t)mfi];
                    gather_face_coords(mf, Xc, lXmf);

                    auto eval_clipped_gp = [&](double xi_s, double eta_s, double w_ref) {
                        double Ns[6], dNsx[6], dNse[6];
                        tri6_shape(xi_s, eta_s, Ns, dNsx, dNse);
                        double tx0[3] = {0.0, 0.0, 0.0}, te0[3] = {0.0, 0.0, 0.0};
                        double xs[3] = {0.0, 0.0, 0.0}, stx[3] = {0.0, 0.0, 0.0}, ste[3] = {0.0, 0.0, 0.0};
                        for (int a = 0; a < 6; a++) {
                            const double na = Ns[a], dx = dNsx[a], de = dNse[a];
                            const double *x0a = lXsf0 + 3 * a;
                            const double *xca = lXsf + 3 * a;
                            tx0[0] += dx * x0a[0]; tx0[1] += dx * x0a[1]; tx0[2] += dx * x0a[2];
                            te0[0] += de * x0a[0]; te0[1] += de * x0a[1]; te0[2] += de * x0a[2];
                            xs[0]  += na * xca[0]; xs[1]  += na * xca[1]; xs[2]  += na * xca[2];
                            stx[0] += dx * xca[0]; stx[1] += dx * xca[1]; stx[2] += dx * xca[2];
                            ste[0] += de * xca[0]; ste[1] += de * xca[1]; ste[2] += de * xca[2];
                        }
                        double cr0[3];
                        cross3(te0, tx0, cr0);
                        const double w0 = w_ref * std::sqrt(dot3(cr0, cr0));
                        if (!(w0 > 0.0)) return;
                        double ns_cur[3];
                        cross3(ste, stx, ns_cur);
                        unit_or_zero(ns_cur);

                        Tri6Proj pr = tri6_closest_point(lXmf, xs);
                        if (dot3(ns_cur, pr.n_out) >= -0.1) return;
                        if (!passes_free_edge_filter(pr, xs, pd.free_edge_mask[(size_t)mfi], pd.edge_tol)) return;
                        bool off = false;
                        if (pd.po_type != Deck::PressureOverclosure::Exponential && pr.signed_gap > 1e-12 * pd.mean_edge) {
                            if (!planes_on_) return;
                            off = true;
                        }

                        double Nm[6], dNm0[6], dNm1[6];
                        tri6_shape(pr.xi, pr.eta, Nm, dNm0, dNm1);
                        double t0[3] = {0.0, 0.0, 0.0}, t1[3] = {0.0, 0.0, 0.0};
                        for (int b = 0; b < 6; b++) {
                            const double *xb = lXmf + 3 * b;
                            const double dx = dNm0[b], de = dNm1[b];
                            t0[0] += dx * xb[0]; t0[1] += dx * xb[1]; t0[2] += dx * xb[2];
                            t1[0] += de * xb[0]; t1[1] += de * xb[1]; t1[2] += de * xb[2];
                        }
                        double n[3];
                        cross3(t1, t0, n);
                        unit_or_zero(n);
                        emit_active((int)pi, -1, (int)sfi, mfi, 6, sf.nd, Ns, mf, lXmf,
                                    Nm, dNm0, dNm1, xi_s, eta_s, n, t0, t1, pr.signed_gap, w0, true, pd,
                                    dst_pts, dst_f, dst_is_cidx, off);
                    };

                    if (fast_) { // the same four points at a time, equal but for the last bits
                        double pu[4 * 12], pv[4 * 12], pw[4 * 12];
                        int np = 0;
                        for_each_clip_gp(clip.poly, clip.nv, clip.area, [&](double u, double v, double w) { pu[np] = u; pv[np] = v; pw[np++] = w; });
                        const Face4 S(lXsf), S0(lXsf0), M(lXmf);
                        const bool open_ok = pd.po_type == Deck::PressureOverclosure::Exponential;
                        for (int k = 0; k < np; k += 4) {
                            d4 u, v, w;
                            for (int l = 0; l < 4; l++) { const int q = std::min(k + l, np - 1); u[l] = pu[q]; v[l] = pv[q]; w[l] = pw[q]; }
                            d4 x[3], tu[3], tv[3], ns4[3], n0[3];
                            S0.at(u, v, x, tu, tv);
                            w *= normal4(tu, tv, n0);
                            S.at(u, v, x, tu, tv);
                            normal4(tu, tv, ns4);
                            Near4 o;
                            const l4 found = nearest4(M, lXmf, x, o);
                            d4 r[3];
                            for (int i = 0; i < 3; i++) r[i] = x[i] - o.x[i];
                            const d4 gap = dot4(r, o.n), facing = dot4(ns4, o.n);
                            for (int l = 0; l < 4 && k + l < np; l++) {
                                if (!found[l] || !(w[l] > 0.0)) { eval_clipped_gp(u[l], v[l], pw[k + l]); continue; }
                                if (facing[l] >= -0.1) continue;
                                const bool off = !open_ok && gap[l] > 1e-12 * pd.mean_edge;
                                if (off && !planes_on_) continue;
                                double Ns[6], Nm[6], dx[6], de[6];
                                tri6_shape(u[l], v[l], Ns, dx, de);
                                tri6_shape(o.u[l], o.v[l], Nm, dx, de);
                                const double n[3] = {o.n[0][l], o.n[1][l], o.n[2][l]}, t0[3] = {o.tu[0][l], o.tu[1][l], o.tu[2][l]},
                                             t1[3] = {o.tv[0][l], o.tv[1][l], o.tv[2][l]};
                                emit_active((int)pi, -1, (int)sfi, mfi, 6, sf.nd, Ns, mf, lXmf, Nm, dx, de, u[l], v[l],
                                            n, t0, t1, gap[l], w[l], true, pd, dst_pts, dst_f, dst_is_cidx, off);
                            }
                        }
                        continue;
                    }

                    for_each_clip_gp(clip.poly, clip.nv, clip.area, eval_clipped_gp);
                }
            };

            // Cyclic assignment balances partial-area contact patches deterministically across threads
            collect(nsf, 8, true, eval_sts_face);
            pd.clips_known = true;
            continue;
        }

        // Branch 3: FINITE SLIDING NODE-TO-SURFACE
        // On multi-face masters, compute C0-continuous averaged nodal normals and use smooth-normal ray projection
        // so slave nodes sitting on/crossing interior master edges or vertices have zero normal/force jump!
        // With small displacements nothing slides across an edge: the normal is that of the curved face itself.
        const bool use_smooth_n = pd.has_interior_edges && nlgeom_;
        if (use_smooth_n) {
            const int nmf = (int)msurf.faces.size();
            f_nrm_scratch_.resize(3 * (size_t)nmf);
            f_w_scratch_.resize((size_t)nmf);
            double Xmf_tmp[18];
            for (int fi = 0; fi < nmf; fi++) {
                gather_face_coords(msurf.faces[(size_t)fi], Xc, Xmf_tmp);
                double n0[3], a2 = 0.0;
                face_corner_normal(Xmf_tmp, n0, a2);
                f_nrm_scratch_[3 * (size_t)fi + 0] = n0[0];
                f_nrm_scratch_[3 * (size_t)fi + 1] = n0[1];
                f_nrm_scratch_[3 * (size_t)fi + 2] = n0[2];
                f_w_scratch_[(size_t)fi] = a2;
            }
            for (int fi = 0; fi < nmf; fi++) {
                const double *ni = &f_nrm_scratch_[3 * (size_t)fi];
                double *dst_f = &pd.mf_nodal_n[18 * (size_t)fi];
                for (int a = 0; a < 6; a++) {
                    const int loc = pd.mf_local_nd[6 * (size_t)fi + (size_t)a];
                    double sx = 0.0, sy = 0.0, sz = 0.0;
                    for (int idx = pd.mnode_face_off[(size_t)loc]; idx < pd.mnode_face_off[(size_t)(loc + 1)]; idx++) {
                        const int fj = pd.mnode_face_idx[(size_t)idx];
                        const double *nj = &f_nrm_scratch_[3 * (size_t)fj];
                        if (dot3(ni, nj) > 0.5) {
                            const double w = f_w_scratch_[(size_t)fj];
                            sx += w * nj[0]; sy += w * nj[1]; sz += w * nj[2];
                        }
                    }
                    const double len = std::sqrt(sx * sx + sy * sy + sz * sz);
                    if (len > 1e-30) {
                        dst_f[3 * a + 0] = sx / len;
                        dst_f[3 * a + 1] = sy / len;
                        dst_f[3 * a + 2] = sz / len;
                    } else {
                        dst_f[3 * a + 0] = ni[0];
                        dst_f[3 * a + 1] = ni[1];
                        dst_f[3 * a + 2] = ni[2];
                    }
                }
            }
        }

        const size_t nsp = pd.slave_pts.size();
        if (use_smooth_n) {
            const size_t nmf = msurf.faces.size(), nmn = pd.mnode_face_off.size() - 1;
            const bool first = pd.far.size() != nsp;
            if (first) { pd.master_x.assign(3 * nmn, 0.0); pd.far.assign(nsp, PairData::Far{{0.0, 0.0, 0.0}, 0.0, 0.0, -1}); }
            double w2 = 0.0;
            for (size_t f = 0; f < nmf; f++)
                for (size_t a = 0; a < 6; a++) {
                    double *was = &pd.master_x[3 * (size_t)pd.mf_local_nd[6 * f + a]];
                    const double *x = Xc + 3 * (size_t)msurf.faces[f].nd[a];
                    const double v[3] = {x[0] - was[0], x[1] - was[1], x[2] - was[2]};
                    w2 = std::max(w2, dot3(v, v));
                    was[0] = x[0]; was[1] = x[1]; was[2] = x[2];
                }
            if (!first) pd.master_way += std::sqrt(w2);
        }
        auto eval_nts_pt = [&](size_t si, std::vector<ActivePt> &dst_pts, double *dst_f, bool dst_is_cidx) {
            double lXmf[18];
            SlavePt &sp = pd.slave_pts[si];
            const double *px = Xc + 3 * (size_t)sp.nd[0];
            const double xs[3] = {px[0], px[1], px[2]};
            Tri6Proj pr;
            // The way to the answer does not take a partner from a node at the rim, only a renewal does
            const bool keep_at_rim = sp.rim_moves >= 2 || (sp.cur_mf >= 0 && !renewing_);
            if (update_pairing) { sp.past_rim = false; sp.past_range = 0.0; }
            if (sp.between) { // both faces carry, each with half of its area: together the same as one where they are in one plane
                const int faces[2] = {sp.cur_mf, sp.left_mf};
                double X2[2][18];
                Tri6Proj on[2];
                for (int k = 0; k < 2; k++) {
                    gather_face_coords(msurf.faces[(size_t)faces[k]], Xc, X2[k]);
                    on[k] = tri6_closest_point(X2[k], xs);
                }
                const bool off = out_of_range(sp, pd, std::min(on[0].signed_gap, on[1].signed_gap));
                if (off && !planes_on_) return;
                for (int k = 0; k < 2; k++) {
                    double xm[3], t0[3], t1[3], n[3], Nm[6], dNm0[6], dNm1[6];
                    tri6_eval(X2[k], on[k].xi, on[k].eta, xm, t0, t1, n);
                    tri6_shape(on[k].xi, on[k].eta, Nm, dNm0, dNm1);
                    emit_active((int)pi, (int)si, sp.entity_idx, faces[k], 1, sp.nd, sp.Ns, msurf.faces[(size_t)faces[k]], X2[k],
                                Nm, dNm0, dNm1, 0.0, 0.0, n, t0, t1, on[k].signed_gap, 0.5 * sp.w0, true, pd, dst_pts, dst_f, dst_is_cidx, off);
                }
                return;
            }
            if (use_smooth_n) {
                // The face is looked up every time, the normal is smooth across the edges. Whether the node is past the rim
                // is not: its force jumps there, and a residual with a jump has no root. So that is kept like the partners.
                const bool settle = update_pairing || frozen_;
                // A point of a face moves by at most sum |N_a| <= 5/3 of the largest move of its nodes. Beyond the reach of the
                // law (doubled: its clearance is taken along the smooth normal) the node carries nothing on any face.
                PairData::Far &fa = pd.far[si];
                if (fa.d > 0.0 && !frozen_ && (update_pairing || !sp.in_range)) {
                    const double v[3] = {xs[0] - fa.x[0], xs[1] - fa.x[1], xs[2] - fa.x[2]};
                    const double law = pd.po_type == Deck::PressureOverclosure::Exponential ? 8.0 * pd.c0_exp
                                     : pd.sigma_inf > 0.0 ? pd.c0_lin * std::sqrt(sp.w0) : 0.0;
                    const double reach = 2.0 * law + pd.edge_tol + (planes_on_ ? 2.0 * (pd.mean_edge + pd.c0_lin * std::sqrt(sp.w0)) : 0.0);
                    if (fa.d - std::sqrt(dot3(v, v)) - (5.0 / 3.0) * (pd.master_way - fa.way) > reach) {
                        if (update_pairing) { sp.cur_mf = fa.mf; sp.in_range = false; }
                        return;
                    }
                }
                if (settle || sp.cur_mf >= 0) pr = pd.bvh.closest_point(msurf.faces, Xc, xs, 1e140, sp.cur_mf);
                if (pr.face_idx >= 0 && !passes_free_edge_filter(pr, xs, pd.free_edge_mask[(size_t)pr.face_idx], pd.edge_tol)) {
                    const Tri6Proj over = project_over_surface(pd.bvh, msurf.faces, Xc, xs, 1e140, pd.edge_tol);
                    if (over.face_idx >= 0 || settle) pr = over;
                    fa.d = 0.0;
                } else {
                    fa = PairData::Far{{xs[0], xs[1], xs[2]}, pr.face_idx >= 0 && pr.signed_gap > 0.0 ? pr.dist : 0.0, pd.master_way, pr.face_idx};
                }
                // LINEAR: the rim ends c0 * sqrt(area) past the edge as it lies now, as with small displacements
                if (settle && pd.sigma_inf > 0.0 && pr.face_idx >= 0 &&
                    !passes_free_edge_filter(pr, xs, pd.free_edge_mask[(size_t)pr.face_idx], pd.c0_lin * std::sqrt(sp.w0))) {
                    if (keep_at_rim) sp.past_rim = update_pairing;
                    else { pr.face_idx = -1; fa.d = 0.0; }
                }
            } else if (update_pairing) {
                pr = node_projection(pd, msurf.faces, Xc, xs, sp.w0, sp.cur_mf, keep_at_rim, &sp.past_rim);
            }
            // a node over the edge of two faces stays with the face it had
            if (!use_smooth_n && sp.cur_mf >= 0 && pr.face_idx != sp.cur_mf && (!update_pairing || (pr.face_idx >= 0 && pd.flat_adj.empty()))) {
                gather_face_coords(msurf.faces[(size_t)sp.cur_mf], Xc, lXmf);
                Tri6Proj old = tri6_closest_point(lXmf, xs);
                old.face_idx = sp.cur_mf;
                if (!update_pairing || old.dist <= pr.dist + 1e-6 * pd.mean_edge) pr = old;
            }
            sp.cur_mf = pr.face_idx;
            if (pr.face_idx < 0) return;

            int mf_idx = pr.face_idx;
            double xi = pr.xi, eta = pr.eta, g = pr.signed_gap;
            bool off = !use_smooth_n && out_of_range(sp, pd, g);
            if (off && !planes_on_) return;
            double t0[3], t1[3], n[3];
            double Nm[6], dNm0[6], dNm1[6];

            if (!use_smooth_n) {
                gather_face_coords(msurf.faces[(size_t)mf_idx], Xc, lXmf);
                double xm[3];
                tri6_eval(lXmf, xi, eta, xm, t0, t1, n);
                tri6_shape(xi, eta, Nm, dNm0, dNm1);
                emit_active((int)pi, (int)si, sp.entity_idx, mf_idx, 1, sp.nd, sp.Ns,
                            msurf.faces[(size_t)mf_idx], lXmf, Nm, dNm0, dNm1, 0.0, 0.0, n, t0, t1, g, sp.w0, true, pd,
                            dst_pts, dst_f, dst_is_cidx, off);
            } else {
                // Collect candidate master faces: pr.face_idx plus faces incident to its nodes (O(1) local patch)
                int cand_f[32];
                int ncand = 0;
                auto push_cand = [&](int fj) {
                    for (int k = 0; k < ncand; k++) if (cand_f[k] == fj) return;
                    if (ncand < 32) cand_f[ncand++] = fj;
                };
                push_cand(mf_idx);
                const double m_bary = std::min({xi, eta, 1.0 - xi - eta});
                if (pr.on_boundary || m_bary < 0.08) {
                    for (int a = 0; a < 6; a++) {
                        const int loc = pd.mf_local_nd[6 * (size_t)mf_idx + (size_t)a];
                        for (int idx = pd.mnode_face_off[(size_t)loc]; idx < pd.mnode_face_off[(size_t)(loc + 1)]; idx++)
                            push_cand(pd.mnode_face_idx[(size_t)idx]);
                    }
                }

                int best_f = -1;
                RayProj best_rp;
                for (int k = 0; k < ncand; k++) {
                    const int fj = cand_f[k];
                    gather_face_coords(msurf.faces[(size_t)fj], Xc, lXmf);
                    const double *Nf = &pd.mf_nodal_n[18 * (size_t)fj];
                    const double u0 = (fj == mf_idx) ? xi : (1.0 / 3.0);
                    const double v0 = (fj == mf_idx) ? eta : (1.0 / 3.0);
                    RayProj rp = smooth_ray_project(lXmf, Nf, xs, u0, v0, pd.mean_edge);
                    if (!rp.valid) continue;
                    if (best_f < 0 || rp.margin > best_rp.margin) {
                        best_f = fj;
                        best_rp = rp;
                    }
                }

                if (best_f >= 0 && best_rp.margin >= -1e-7) {
                    mf_idx = best_f;
                    xi = std::clamp(best_rp.xi, 0.0, 1.0);
                    eta = std::clamp(best_rp.eta, 0.0, 1.0);
                    if (xi + eta > 1.0) {
                        const double sc = 1.0 / (xi + eta);
                        xi *= sc; eta *= sc;
                    }
                    g = best_rp.g;
                    for (int d = 0; d < 3; d++) { n[d] = best_rp.n[d]; t0[d] = best_rp.t0[d]; t1[d] = best_rp.t1[d]; }
                    gather_face_coords(msurf.faces[(size_t)mf_idx], Xc, lXmf);
                    tri6_shape(xi, eta, Nm, dNm0, dNm1);
                } else {
                    // Clamped on a free exterior edge within edge_tol: evaluate C0-continuous n_bar at clamped point!
                    gather_face_coords(msurf.faces[(size_t)mf_idx], Xc, lXmf);
                    double xm[3], n_dummy[3];
                    tri6_eval(lXmf, xi, eta, xm, t0, t1, n_dummy);
                    tri6_shape(xi, eta, Nm, dNm0, dNm1);
                    const double *Nf = &pd.mf_nodal_n[18 * (size_t)mf_idx];
                    double nt[3] = {0.0, 0.0, 0.0};
                    for (int a = 0; a < 6; a++) {
                        nt[0] += Nm[a] * Nf[3 * a + 0];
                        nt[1] += Nm[a] * Nf[3 * a + 1];
                        nt[2] += Nm[a] * Nf[3 * a + 2];
                    }
                    const double nl = std::sqrt(dot3(nt, nt));
                    if (nl > 1e-15) {
                        n[0] = nt[0] / nl; n[1] = nt[1] / nl; n[2] = nt[2] / nl;
                    } else {
                        n[0] = n_dummy[0]; n[1] = n_dummy[1]; n[2] = n_dummy[2];
                    }
                    g = (xs[0] - xm[0]) * n[0] + (xs[1] - xm[1]) * n[1] + (xs[2] - xm[2]) * n[2];
                }
                off = out_of_range(sp, pd, g);
                if (off && !planes_on_) return;
                emit_active((int)pi, (int)si, sp.entity_idx, mf_idx, 1, sp.nd, sp.Ns,
                            msurf.faces[(size_t)mf_idx], lXmf, Nm, dNm0, dNm1, 0.0, 0.0, n, t0, t1, g, sp.w0, true, pd,
                            dst_pts, dst_f, dst_is_cidx, off);
            }
        };

        collect(nsp, 64, true, eval_nts_pt);
    }
    for (const Run &r : runs) active_pts_.add(tls_[(size_t)r.t].pts, r.lo, r.hi); // now they do not move any more
    if (planes_on_) {
        // Points of clipped faces come in any order from the threads
        std::sort(planes_.begin(), planes_.end(), [](const PlanePt &a, const PlanePt &b) {
            if (a.key != b.key) return a.key < b.key;
            for (int i = 0; i < 6; i++) if (a.Ns[i] != b.Ns[i]) return a.Ns[i] < b.Ns[i];
            return a.w0 < b.w0;
        });
        for (const PlanePt &pl : plane_slot_) if (pl.pair_idx >= 0) planes_.push_back(pl);
        plane_state_.assign(planes_.size(), PlaneState{});
        planes_valid_ = true;
    }
}

bool ContactContributor::eval_force(const Vec &u_nodes, double /*load_factor*/, Vec &f_int_nodes, Vec & /*f_ext_nodes*/)
{
    evaluate_active_state(u_nodes, &f_int_nodes);
    return true;
}

void ContactContributor::update_tangent(const Vec &u_nodes, double /*load_factor*/)
{
    if (!contact_u_matches(u_nodes)) {
        evaluate_active_state(u_nodes, nullptr);
    }
    tangents_++;
    const uint64_t ver_before = coarse_pattern_version_;
    // Points with other faces than the one before them, looked for by all threads
    const size_t n_act = active_pts_.size();
    const int nt = n_act >= 1024 ? std::max(1, fsspin::threads()) : 1;
    std::vector<std::vector<const ActivePt *>> other((size_t)nt);
    const auto key_of = [](const ActivePt &ap) { return pack_sm_key(ap.pair_idx, ap.entity_idx, ap.mf_idx); };
    auto look = [&](int t) {
        uint64_t last = ~0ULL;
        for (size_t i = n_act * (size_t)t / (size_t)nt; i < n_act * (size_t)(t + 1) / (size_t)nt; i++)
            if (const uint64_t key = key_of(active_pts_[i]); key != last) { last = key; other[(size_t)t].push_back(&active_pts_[i]); }
    };
    if (nt > 1) fsspin::pfor(nt, look);
    else look(0);
    uint64_t last_key = ~0ULL;
    for (const auto &l : other)
        for (const ActivePt *ap : l) {
            const uint64_t key = key_of(*ap);
            if (key == last_key) continue;
            last_key = key;
            register_seen_pair(ap->pair_idx, ap->entity_idx, ap->mf_idx);
        }
    if (coarse_seeded_ && coarse_pattern_version_ != ver_before) {
        seed_active_halo_cur();
    }
    if (on_card) f32_cache_valid_ = false;
    else build_f32_cache();
}

// lf += K uc of one point
void ContactContributor::apply_point(const ActivePt &ap, const double *uc, double *lf)
{
    double dv[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < ap.ns; a++) {
        const double *us = uc + 3 * (size_t)ap.s_cidx[a];
        const double c = ap.Ns[a];
        dv[0] += c * us[0]; dv[1] += c * us[1]; dv[2] += c * us[2];
    }
    for (int b = 0; b < 6; b++) {
        const double *um = uc + 3 * (size_t)ap.m_cidx[b];
        const double c = ap.Nm[b];
        dv[0] -= c * um[0]; dv[1] -= c * um[1]; dv[2] -= c * um[2];
    }

    double dxi = 0.0, deta = 0.0;
    double z0 = 0.0, z3 = 0.0, z4 = 0.0;
    if (!ap.has_geom) {
        z0 = dot3(dv, ap.n);
        const double q0 = ap.kn * z0;
        const double f0 = q0 * ap.n[0], f1 = q0 * ap.n[1], f2 = q0 * ap.n[2];
        for (int a = 0; a < ap.ns; a++) {
            const double c = ap.Ns[a];
            double *dst = lf + 3 * (size_t)ap.s_cidx[a];
            dst[0] += c * f0; dst[1] += c * f1; dst[2] += c * f2;
        }
        for (int b = 0; b < 6; b++) {
            const double c = ap.Nm[b];
            double *dst = lf + 3 * (size_t)ap.m_cidx[b];
            dst[0] -= c * f0; dst[1] -= c * f1; dst[2] -= c * f2;
        }
    } else {
        double dm0[3] = {0.0, 0.0, 0.0}, dm1[3] = {0.0, 0.0, 0.0};
        for (int b = 0; b < 6; b++) {
            const double *um = uc + 3 * (size_t)ap.m_cidx[b];
            const double g0 = ap.dNm0[b], g1 = ap.dNm1[b];
            dm0[0] += g0 * um[0]; dm0[1] += g0 * um[1]; dm0[2] += g0 * um[2];
            dm1[0] += g1 * um[0]; dm1[1] += g1 * um[1]; dm1[2] += g1 * um[2];
        }

        z0 = dot3(dv, ap.n);
        const double z1 = dot3(dv, ap.t0);
        const double z2 = dot3(dv, ap.t1);
        z3 = dot3(dm0, ap.n);
        z4 = dot3(dm1, ap.n);
        const double r0 = z1 + ap.g * z3;
        const double r1 = z2 + ap.g * z4;
        dxi  = ap.Hi00 * r0 + ap.Hi01 * r1;
        deta = ap.Hi01 * r0 + ap.Hi11 * r1;

        const double q0 = ap.M5[0][0] * z0;
        const double q1 = ap.M5[1][1] * z1 + ap.M5[1][2] * z2 + ap.M5[1][3] * z3 + ap.M5[1][4] * z4;
        const double q2 = ap.M5[2][1] * z1 + ap.M5[2][2] * z2 + ap.M5[2][3] * z3 + ap.M5[2][4] * z4;
        const double q3 = ap.M5[3][1] * z1 + ap.M5[3][2] * z2 + ap.M5[3][3] * z3 + ap.M5[3][4] * z4;
        const double q4 = ap.M5[4][1] * z1 + ap.M5[4][2] * z2 + ap.M5[4][3] * z3 + ap.M5[4][4] * z4;

        const double fd0 = q0 * ap.n[0] + q1 * ap.t0[0] + q2 * ap.t1[0];
        const double fd1 = q0 * ap.n[1] + q1 * ap.t0[1] + q2 * ap.t1[1];
        const double fd2 = q0 * ap.n[2] + q1 * ap.t0[2] + q2 * ap.t1[2];

        for (int a = 0; a < ap.ns; a++) {
            const double c = ap.Ns[a];
            double *dst = lf + 3 * (size_t)ap.s_cidx[a];
            dst[0] += c * fd0; dst[1] += c * fd1; dst[2] += c * fd2;
        }
        for (int b = 0; b < 6; b++) {
            const double c = ap.Nm[b];
            const double qb = q3 * ap.dNm0[b] + q4 * ap.dNm1[b];
            double *dst = lf + 3 * (size_t)ap.m_cidx[b];
            dst[0] += -c * fd0 + qb * ap.n[0];
            dst[1] += -c * fd1 + qb * ap.n[1];
            dst[2] += -c * fd2 + qb * ap.n[2];
        }
    }

    if (ap.has_fric) {
        double dv_s[3];
        dv_s[0] = dv[0] - (ap.has_geom ? (ap.fric_dum0[0] * dxi + ap.fric_dum1[0] * deta) : 0.0);
        dv_s[1] = dv[1] - (ap.has_geom ? (ap.fric_dum0[1] * dxi + ap.fric_dum1[1] * deta) : 0.0);
        dv_s[2] = dv[2] - (ap.has_geom ? (ap.fric_dum0[2] * dxi + ap.fric_dum1[2] * deta) : 0.0);
        const double dvn = dot3(dv_s, ap.n);
        double d_tr[3] = {
            ap.kt_w_raw * (dv_s[0] - dvn * ap.n[0]),
            ap.kt_w_raw * (dv_s[1] - dvn * ap.n[1]),
            ap.kt_w_raw * (dv_s[2] - dvn * ap.n[2])
        };
        if (ap.has_geom) {
            const double c0 = z3 + ap.k00 * dxi + ap.k01 * deta;
            const double c1 = z4 + ap.k01 * dxi + ap.k11 * deta;
            const double a0 = -(ap.mi00 * c0 + ap.mi01 * c1);
            const double a1 = -(ap.mi01 * c0 + ap.mi11 * c1);
            const double dn[3] = {
                a0 * ap.t0[0] + a1 * ap.t1[0],
                a0 * ap.t0[1] + a1 * ap.t1[1],
                a0 * ap.t0[2] + a1 * ap.t1[2]
            };
            const double wV_dn = dot3(ap.fric_wV, dn);
            d_tr[0] -= wV_dn * ap.n[0] + ap.fric_wVn * dn[0];
            d_tr[1] -= wV_dn * ap.n[1] + ap.fric_wVn * dn[1];
            d_tr[2] -= wV_dn * ap.n[2] + ap.fric_wVn * dn[2];
        }
        double dft[3];
        if (!ap.fric_bent) {
            dft[0] = d_tr[0]; dft[1] = d_tr[1]; dft[2] = d_tr[2];
        } else {
            const double sc = ap.fric_slip_scale;
            const double dd = dot3(d_tr, ap.fric_off);
            dft[0] = sc * (d_tr[0] - dd * ap.fric_off[0]) - ap.fric_mu_kn * z0 * ap.fric_dir[0];
            dft[1] = sc * (d_tr[1] - dd * ap.fric_off[1]) - ap.fric_mu_kn * z0 * ap.fric_dir[1];
            dft[2] = sc * (d_tr[2] - dd * ap.fric_off[2]) - ap.fric_mu_kn * z0 * ap.fric_dir[2];
        }
        for (int a = 0; a < ap.ns; a++) {
            const double c = ap.Ns[a];
            double *dst = lf + 3 * (size_t)ap.s_cidx[a];
            dst[0] += c * dft[0]; dst[1] += c * dft[1]; dst[2] += c * dft[2];
        }
        for (int b = 0; b < 6; b++) {
            const double c = ap.Nm[b];
            const double dNb = ap.has_geom ? (ap.dNm0[b] * dxi + ap.dNm1[b] * deta) : 0.0;
            double *dst = lf + 3 * (size_t)ap.m_cidx[b];
            dst[0] -= c * dft[0] + dNb * ap.fric_tau_w[0];
            dst[1] -= c * dft[1] + dNb * ap.fric_tau_w[1];
            dst[2] -= c * dft[2] + dNb * ap.fric_tau_w[2];
        }
    }
}

void ContactContributor::apply_tangent_f64_range(size_t lo, size_t hi, const double *uc, double *lf) const
{
    for (size_t idx = lo; idx < hi; idx++) apply_point(active_pts_[idx], uc, lf);
}

void ContactContributor::apply_tangent(const Vec & /*u_nodes*/, double /*load_factor*/,
                                       const Vec &du_nodes, Vec &y_nodes) const
{
    const size_t n_act = active_pts_.size();
    if (n_act == 0) return;
    const size_t nc = contact_nodes_.size();
    const int nt = std::max(1, fsspin::threads());
    const int use_nt = (nt >= 2 && n_act >= 256) ? nt : 1;
    ensure_tls(use_nt);

    const double *dup = du_nodes.data();
    double *uc = u_c_f64_.data();
    for (size_t ci = 0; ci < nc; ci++) {
        const double *src = dup + 3 * (size_t)contact_nodes_[ci];
        uc[3 * ci + 0] = src[0];
        uc[3 * ci + 1] = src[1];
        uc[3 * ci + 2] = src[2];
    }

    if (use_nt > 1) {
        auto work = [&](int t) {
            double *lf = tls_[(size_t)t].f64.data();
            std::memset(lf, 0, 3 * nc * sizeof(double));
            apply_tangent_f64_range(n_act * (size_t)t / (size_t)use_nt,
                                    n_act * (size_t)(t + 1) / (size_t)use_nt, uc, lf);
        };
        fsspin::pfor(use_nt, work);
    } else {
        double *lf = tls_[0].f64.data();
        std::memset(lf, 0, 3 * nc * sizeof(double));
        apply_tangent_f64_range(0, n_act, uc, lf);
    }
    reduce_tls<3, 3>(&ContactTls::f64, use_nt, y_nodes.data());
}

void ContactContributor::apply_tangent_f32_range(size_t lo, size_t hi, const float *uc, float *lf) const
{
    auto dot3f = [](const float a[3], const float b[3]) -> float {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    const ActivePtF32 *pts = active_f32_.data();
    const ActiveFricF32 *fpts = active_fric_f32_.data();
    for (size_t idx = lo; idx < hi; idx++) {
        const ActivePtF32 &ap = pts[idx];
        float dv[3] = {0.0f, 0.0f, 0.0f};
        for (int a = 0; a < (int)ap.ns; a++) {
            const float *us = uc + 3 * (size_t)ap.s_cidx[a];
            const float c = ap.Ns[a];
            dv[0] += c * us[0]; dv[1] += c * us[1]; dv[2] += c * us[2];
        }
        for (int b = 0; b < 6; b++) {
            const float *um = uc + 3 * (size_t)ap.m_cidx[b];
            const float c = ap.Nm[b];
            dv[0] -= c * um[0]; dv[1] -= c * um[1]; dv[2] -= c * um[2];
        }

        const bool has_geom = (ap.flags & 1u) != 0;
        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f, z4 = 0.0f;
        if (!has_geom) {
            z0 = dot3f(dv, ap.n);
            const float q0 = ap.m00 * z0;
            const float f0 = q0 * ap.n[0], f1 = q0 * ap.n[1], f2 = q0 * ap.n[2];
            for (int a = 0; a < (int)ap.ns; a++) {
                const float c = ap.Ns[a];
                float *dst = lf + 3 * (size_t)ap.s_cidx[a];
                dst[0] += c * f0; dst[1] += c * f1; dst[2] += c * f2;
            }
            for (int b = 0; b < 6; b++) {
                const float c = ap.Nm[b];
                float *dst = lf + 3 * (size_t)ap.m_cidx[b];
                dst[0] -= c * f0; dst[1] -= c * f1; dst[2] -= c * f2;
            }
        } else {
            float dm0[3] = {0.0f, 0.0f, 0.0f}, dm1[3] = {0.0f, 0.0f, 0.0f};
            for (int b = 0; b < 6; b++) {
                const float *um = uc + 3 * (size_t)ap.m_cidx[b];
                const float g0 = ap.dNm0[b], g1 = ap.dNm1[b];
                dm0[0] += g0 * um[0]; dm0[1] += g0 * um[1]; dm0[2] += g0 * um[2];
                dm1[0] += g1 * um[0]; dm1[1] += g1 * um[1]; dm1[2] += g1 * um[2];
            }

            z0 = dot3f(dv, ap.n);
            z1 = dot3f(dv, ap.t0);
            z2 = dot3f(dv, ap.t1);
            z3 = dot3f(dm0, ap.n);
            z4 = dot3f(dm1, ap.n);
            const float h0 = ap.m13 * z3 + ap.m14 * z4;
            const float h1 = ap.m14 * z3 + ap.m24 * z4;
            const float q0 = ap.m00 * z0;
            const float q1 = ap.m11 * z1 + ap.m12 * z2 + h0;
            const float q2 = ap.m12 * z1 + ap.m22 * z2 + h1;
            const float q3 = ap.m13 * z1 + ap.m14 * z2 + ap.g * h0;
            const float q4 = ap.m14 * z1 + ap.m24 * z2 + ap.g * h1;

            const float fd0 = q0 * ap.n[0] + q1 * ap.t0[0] + q2 * ap.t1[0];
            const float fd1 = q0 * ap.n[1] + q1 * ap.t0[1] + q2 * ap.t1[1];
            const float fd2 = q0 * ap.n[2] + q1 * ap.t0[2] + q2 * ap.t1[2];

            for (int a = 0; a < (int)ap.ns; a++) {
                const float c = ap.Ns[a];
                float *dst = lf + 3 * (size_t)ap.s_cidx[a];
                dst[0] += c * fd0; dst[1] += c * fd1; dst[2] += c * fd2;
            }
            for (int b = 0; b < 6; b++) {
                const float c = ap.Nm[b];
                const float qb = q3 * ap.dNm0[b] + q4 * ap.dNm1[b];
                float *dst = lf + 3 * (size_t)ap.m_cidx[b];
                dst[0] += -c * fd0 + qb * ap.n[0];
                dst[1] += -c * fd1 + qb * ap.n[1];
                dst[2] += -c * fd2 + qb * ap.n[2];
            }
        }

        if (ap.flags & 2u) {
            const ActiveFricF32 &fr = fpts[(size_t)ap.fric_idx];
            float dxi = 0.0f, deta = 0.0f;
            if (has_geom) {
                const float r0 = z1 + ap.g * z3;
                const float r1 = z2 + ap.g * z4;
                dxi  = fr.Hi00 * r0 + fr.Hi01 * r1;
                deta = fr.Hi01 * r0 + fr.Hi11 * r1;
            }
            float dv_s[3];
            if (has_geom) {
                dv_s[0] = dv[0] - (fr.dum0[0] * dxi + fr.dum1[0] * deta);
                dv_s[1] = dv[1] - (fr.dum0[1] * dxi + fr.dum1[1] * deta);
                dv_s[2] = dv[2] - (fr.dum0[2] * dxi + fr.dum1[2] * deta);
            } else {
                dv_s[0] = dv[0]; dv_s[1] = dv[1]; dv_s[2] = dv[2];
            }
            const float dvn = dot3f(dv_s, ap.n);
            float d_tr[3] = {
                fr.kt_w_raw * (dv_s[0] - dvn * ap.n[0]),
                fr.kt_w_raw * (dv_s[1] - dvn * ap.n[1]),
                fr.kt_w_raw * (dv_s[2] - dvn * ap.n[2])
            };
            if (has_geom) {
                const float c0 = z3 + fr.k00 * dxi + fr.k01 * deta;
                const float c1 = z4 + fr.k01 * dxi + fr.k11 * deta;
                const float a0 = -(fr.mi00 * c0 + fr.mi01 * c1);
                const float a1 = -(fr.mi01 * c0 + fr.mi11 * c1);
                const float dn[3] = {
                    a0 * ap.t0[0] + a1 * ap.t1[0],
                    a0 * ap.t0[1] + a1 * ap.t1[1],
                    a0 * ap.t0[2] + a1 * ap.t1[2]
                };
                const float wV_dn = dot3f(fr.wV, dn);
                d_tr[0] -= wV_dn * ap.n[0] + fr.wVn * dn[0];
                d_tr[1] -= wV_dn * ap.n[1] + fr.wVn * dn[1];
                d_tr[2] -= wV_dn * ap.n[2] + fr.wVn * dn[2];
            }
            float dft[3];
            if (!(ap.flags & 4u)) {
                dft[0] = d_tr[0]; dft[1] = d_tr[1]; dft[2] = d_tr[2];
            } else {
                const float dd = dot3f(d_tr, fr.off);
                dft[0] = fr.slip_scale * (d_tr[0] - dd * fr.off[0]) - fr.mu_kn * z0 * fr.dir[0];
                dft[1] = fr.slip_scale * (d_tr[1] - dd * fr.off[1]) - fr.mu_kn * z0 * fr.dir[1];
                dft[2] = fr.slip_scale * (d_tr[2] - dd * fr.off[2]) - fr.mu_kn * z0 * fr.dir[2];
            }
            for (int a = 0; a < (int)ap.ns; a++) {
                const float c = ap.Ns[a];
                float *dst = lf + 3 * (size_t)ap.s_cidx[a];
                dst[0] += c * dft[0]; dst[1] += c * dft[1]; dst[2] += c * dft[2];
            }
            for (int b = 0; b < 6; b++) {
                const float c = ap.Nm[b];
                const float dNb = has_geom ? (ap.dNm0[b] * dxi + ap.dNm1[b] * deta) : 0.0f;
                float *dst = lf + 3 * (size_t)ap.m_cidx[b];
                dst[0] -= c * dft[0] + dNb * fr.tau_w[0];
                dst[1] -= c * dft[1] + dNb * fr.tau_w[1];
                dst[2] -= c * dft[2] + dNb * fr.tau_w[2];
            }
        }
    }
}

bool ContactContributor::apply_tangent_f32_4(const float *u4, float *f4) const
{
    if (!f32_cache_valid_) build_f32_cache();
    const size_t n_act = active_f32_.size();
    if (n_act == 0) return true;

    const size_t nc = contact_nodes_.size();
    const int nt = std::max(1, fsspin::threads());
    const int use_nt = (nt >= 2 && n_act >= 256) ? nt : 1;
    ensure_tls(use_nt);

    float *uc = u_c_f32_.data();
    for (size_t ci = 0; ci < nc; ci++) {
        const float *src = u4 + 4 * (size_t)contact_nodes_[ci];
        uc[3 * ci + 0] = src[0];
        uc[3 * ci + 1] = src[1];
        uc[3 * ci + 2] = src[2];
    }

    if (use_nt > 1) {
        auto work = [&](int t) {
            float *lf = tls_[(size_t)t].f32.data();
            std::memset(lf, 0, 3 * nc * sizeof(float));
            apply_tangent_f32_range(n_act * (size_t)t / (size_t)use_nt,
                                    n_act * (size_t)(t + 1) / (size_t)use_nt, uc, lf);
        };
        fsspin::pfor(use_nt, work);
    } else {
        float *lf = tls_[0].f32.data();
        std::memset(lf, 0, 3 * nc * sizeof(float));
        apply_tangent_f32_range(0, n_act, uc, lf);
    }
    reduce_tls<3, 4>(&ContactTls::f32, use_nt, f4);
    return true;
}

namespace {

// Build 5x3 node sensitivity matrix L for a node participating in an ActivePt.
inline void accum_node_L_slave(double alpha, const double n[3], const double t0[3], const double t1[3], double L[5][3])
{
    for (int d = 0; d < 3; d++) {
        L[0][d] += alpha * n[d];
        L[1][d] += alpha * t0[d];
        L[2][d] += alpha * t1[d];
    }
}

inline void accum_node_L_master(double beta, double g0, double g1,
                                const double n[3], const double t0[3], const double t1[3], double L[5][3])
{
    for (int d = 0; d < 3; d++) {
        L[0][d] += beta * n[d];
        L[1][d] += beta * t0[d];
        L[2][d] += beta * t1[d];
        L[3][d] += g0 * n[d];
        L[4][d] += g1 * n[d];
    }
}

// Compute 3x3 block B = Li^T * M5 * Lj (row-major 9 doubles).
inline void quad_L_M5_L(const double Li[5][3], const double M5[5][5], const double Lj[5][3], double B[9])
{
    double ML[5][3];
    for (int r = 0; r < 5; r++) {
        for (int j = 0; j < 3; j++) {
            double s = 0.0;
            for (int c = 0; c < 5; c++) s += M5[r][c] * Lj[c][j];
            ML[r][j] = s;
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double s = 0.0;
            for (int r = 0; r < 5; r++) s += Li[r][i] * ML[r][j];
            B[3 * i + j] = s;
        }
    }
}

// Symmetric diagonal 3x3 block B = L^T * M5 * L (M5 symmetric with row/col 0 decoupled); returns {00,11,22,01,12,02}.
inline void quad_L_M5_L_sym6(const double L[5][3], const double M5[5][5], double out6[6])
{
    const double m0 = M5[0][0];
    double b00 = m0 * L[0][0] * L[0][0];
    double b11 = m0 * L[0][1] * L[0][1];
    double b22 = m0 * L[0][2] * L[0][2];
    double b01 = m0 * L[0][0] * L[0][1];
    double b12 = m0 * L[0][1] * L[0][2];
    double b02 = m0 * L[0][0] * L[0][2];
    for (int r = 1; r < 5; r++) {
        const double mr1 = M5[r][1], mr2 = M5[r][2], mr3 = M5[r][3], mr4 = M5[r][4];
        const double ml0 = mr1 * L[1][0] + mr2 * L[2][0] + mr3 * L[3][0] + mr4 * L[4][0];
        const double ml1 = mr1 * L[1][1] + mr2 * L[2][1] + mr3 * L[3][1] + mr4 * L[4][1];
        const double ml2 = mr1 * L[1][2] + mr2 * L[2][2] + mr3 * L[3][2] + mr4 * L[4][2];
        b00 += L[r][0] * ml0;
        b11 += L[r][1] * ml1;
        b22 += L[r][2] * ml2;
        b01 += L[r][0] * ml1;
        b12 += L[r][1] * ml2;
        b02 += L[r][0] * ml2;
    }
    out6[0] = b00; out6[1] = b11; out6[2] = b22;
    out6[3] = b01; out6[4] = b12; out6[5] = b02;
}

} // namespace

void ContactContributor::add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const
{
    if (active_pts_.size() == 0) return;
    Vec d(2 * diag_nodes.size(), 0.0);
    add_diag3(u_nodes, load_factor, d);
    for (int nd : contact_nodes_)
        for (size_t k = 0; k < 3; k++) diag_nodes[3 * (size_t)nd + k] += d[6 * (size_t)nd + k];
}

void ContactContributor::add_diag3_range(size_t lo, size_t hi, double *ld3) const
{
    for (size_t idx = lo; idx < hi; idx++) {
        const ActivePt &ap = active_pts_[idx];
        if (ap.has_fric && ap.kt_w > 0.0) {
            const double kt = ap.kt_w;
            const double d0 = ap.fric_off[0];
            const double d1 = ap.fric_off[1];
            const double d2 = ap.fric_off[2];
            const double t00 = kt * (1.0 - ap.n[0] * ap.n[0] - d0 * d0);
            const double t11 = kt * (1.0 - ap.n[1] * ap.n[1] - d1 * d1);
            const double t22 = kt * (1.0 - ap.n[2] * ap.n[2] - d2 * d2);
            const double t01 = -kt * (ap.n[0] * ap.n[1] + d0 * d1);
            const double t12 = -kt * (ap.n[1] * ap.n[2] + d1 * d2);
            const double t02 = -kt * (ap.n[0] * ap.n[2] + d0 * d2);
            for (int a = 0; a < ap.ns; a++) {
                const double c2 = ap.Ns[a] * ap.Ns[a];
                double *dst = ld3 + 6 * (size_t)ap.s_cidx[a];
                dst[0] += c2 * t00; dst[1] += c2 * t11; dst[2] += c2 * t22;
                dst[3] += c2 * t01; dst[4] += c2 * t12; dst[5] += c2 * t02;
            }
            for (int b = 0; b < 6; b++) {
                const double c2 = ap.Nm[b] * ap.Nm[b];
                double *dst = ld3 + 6 * (size_t)ap.m_cidx[b];
                dst[0] += c2 * t00; dst[1] += c2 * t11; dst[2] += c2 * t22;
                dst[3] += c2 * t01; dst[4] += c2 * t12; dst[5] += c2 * t02;
            }
        }
        if (!ap.has_geom) {
            const double kn = ap.kn;
            const double b00 = kn * ap.n[0] * ap.n[0];
            const double b11 = kn * ap.n[1] * ap.n[1];
            const double b22 = kn * ap.n[2] * ap.n[2];
            const double b01 = kn * ap.n[0] * ap.n[1];
            const double b12 = kn * ap.n[1] * ap.n[2];
            const double b02 = kn * ap.n[0] * ap.n[2];
            for (int a = 0; a < ap.ns; a++) {
                const double c2 = ap.Ns[a] * ap.Ns[a];
                double *dst = ld3 + 6 * (size_t)ap.s_cidx[a];
                dst[0] += c2 * b00; dst[1] += c2 * b11; dst[2] += c2 * b22;
                dst[3] += c2 * b01; dst[4] += c2 * b12; dst[5] += c2 * b02;
            }
            for (int b = 0; b < 6; b++) {
                const double c2 = ap.Nm[b] * ap.Nm[b];
                double *dst = ld3 + 6 * (size_t)ap.m_cidx[b];
                dst[0] += c2 * b00; dst[1] += c2 * b11; dst[2] += c2 * b22;
                dst[3] += c2 * b01; dst[4] += c2 * b12; dst[5] += c2 * b02;
            }
            continue;
        }

        int cids[12];
        double Ls[12][5][3];
        int nn = 0;
        auto find_or_add = [&](int cid) -> int {
            for (int i = 0; i < nn; i++) if (cids[i] == cid) return i;
            const int pos = nn++;
            cids[pos] = cid;
            std::memset(Ls[pos], 0, sizeof(Ls[pos]));
            return pos;
        };
        for (int a = 0; a < ap.ns; a++) {
            const int pos = find_or_add(ap.s_cidx[a]);
            accum_node_L_slave(ap.Ns[a], ap.n, ap.t0, ap.t1, Ls[pos]);
        }
        for (int b = 0; b < 6; b++) {
            const int pos = find_or_add(ap.m_cidx[b]);
            accum_node_L_master(-ap.Nm[b], ap.dNm0[b], ap.dNm1[b], ap.n, ap.t0, ap.t1, Ls[pos]);
        }
        for (int i = 0; i < nn; i++) {
            double b6[6];
            quad_L_M5_L_sym6(Ls[i], ap.M5, b6);
            double *dst = ld3 + 6 * (size_t)cids[i];
            dst[0] += b6[0]; dst[1] += b6[1]; dst[2] += b6[2];
            dst[3] += b6[3]; dst[4] += b6[4]; dst[5] += b6[5];
        }
    }
}

void ContactContributor::add_diag3(const Vec & /*u_nodes*/, double /*load_factor*/, Vec &diag3_nodes) const
{
    const size_t n_act = active_pts_.size();
    if (n_act == 0) return;
    const size_t nc = contact_nodes_.size();
    const int nt = std::max(1, fsspin::threads());
    const int use_nt = (nt >= 2 && n_act >= 256) ? nt : 1;
    ensure_tls(use_nt);

    if (use_nt > 1) {
        auto work = [&](int t) {
            double *ld3 = tls_[(size_t)t].d3.data();
            std::memset(ld3, 0, 6 * nc * sizeof(double));
            add_diag3_range(n_act * (size_t)t / (size_t)use_nt,
                            n_act * (size_t)(t + 1) / (size_t)use_nt, ld3);
        };
        fsspin::pfor(use_nt, work);
    } else {
        double *ld3 = tls_[0].d3.data();
        std::memset(ld3, 0, 6 * nc * sizeof(double));
        add_diag3_range(0, n_act, ld3);
    }
    reduce_tls<6, 6>(&ContactTls::d3, use_nt, diag3_nodes.data());
}

void ContactContributor::collect_coarse_pairs(const Coarse &co, std::vector<std::pair<int, int>> &out_pairs) const
{
    const Model &mc = co.mc;
    const size_t ncn = contact_nodes_.size();
    cnode_cq_.assign(2 * ncn, -1);
    for (size_t i = 0; i < ncn; i++) {
        const int fnode = contact_nodes_[i];
        const int fq = m_.qn[fnode];
        if (fq < 0) continue;
        const int c1 = co.c1[fq], c2 = co.c2[fq];
        if (c1 >= 0) cnode_cq_[2 * i + 0] = mc.qn[c1];
        if (c2 >= 0) cnode_cq_[2 * i + 1] = mc.qn[c2];
    }

    seeded_cq_pairs_.clear();
    if (!seen_.empty()) {
        // The same pair of coarse nodes comes up dozens of times: first each slave entity against the coarse nodes of all
        // its master faces, then gathered by the lower node, each row once
        std::vector<std::pair<int, int>> raw;
        const int nqc = mc.nq_nodes;
        std::vector<int> met((size_t)nqc, -1), across;
        int round = 0;
        seen_.rows([&](int pi, int entity, const int *mf0, const int *mf1) {
            const PairData &pd = pairs_[(size_t)pi];
            const auto &msurf = m_.surfaces[(size_t)pd.master_surf];
            int s_cn[8], m_cn[8];
            const int ns_c = slave_coarse_nodes(pd, entity, s_cn);
            across.clear();
            for (const int *mf = mf0; mf != mf1; mf++) {
                const auto &face = msurf.faces[(size_t)*mf];
                int nm_c = 0;
                for (int b = 0; b < 6; b++) push_coarse(face.nd[b], m_cn, nm_c);
                for (int j = 0; j < nm_c; j++)
                    if (met[(size_t)m_cn[j]] != round) { met[(size_t)m_cn[j]] = round; across.push_back(m_cn[j]); }
            }
            round++;
            for (int i = 0; i < ns_c; i++)
                for (int c : across)
                    if (s_cn[i] != c) raw.push_back(std::minmax({s_cn[i], c}));
        });
        std::vector<size_t> at((size_t)nqc + 1, 0);
        for (const auto &pr : raw) at[(size_t)pr.first + 1]++;
        for (int i = 0; i < nqc; i++) at[(size_t)i + 1] += at[(size_t)i];
        std::vector<int> col(raw.size()), stamp((size_t)nqc, -1), row;
        {
            std::vector<size_t> to(at.begin(), at.end() - 1);
            for (const auto &pr : raw) col[to[(size_t)pr.first]++] = pr.second;
        }
        for (int i = 0; i < nqc; i++) {
            row.clear();
            for (size_t k = at[(size_t)i]; k < at[(size_t)i + 1]; k++)
                if (stamp[(size_t)col[k]] != i) { stamp[(size_t)col[k]] = i; row.push_back(col[k]); }
            std::sort(row.begin(), row.end());
            for (int j : row) seeded_cq_pairs_.push_back(pack_cq_pair(i, j));
        }
    }
    coarse_seeded_ = true;

    out_pairs.reserve(out_pairs.size() + seeded_cq_pairs_.size());
    for (uint64_t pk : seeded_cq_pairs_) {
        out_pairs.push_back({(int)(pk >> 32), (int)(pk & 0xFFFFFFFFULL)});
    }
}

void ContactContributor::assemble_coarse(const Coarse &co, bool spd_fallback,
                                         const std::function<void(int, int, const double *)> &add_block) const
{
    assemble_coarse_part(co, spd_fallback, 0, coarse_parts(), add_block);
}

void ContactContributor::assemble_coarse_part(const Coarse &co, bool spd_fallback, int from, int to,
                                              const std::function<void(int, int, const double *)> &add_block) const
{
    const Model &mc = co.mc;
    const std::vector<char> &sf = sfix_ ? *sfix_ : m_.fixed;

    int cn[16];
    double Lc[16][5][3];
    for (int p = from; p < to; p++) {
        const auto &ap = active_pts_[(size_t)p];
        const bool use_geom = ap.has_geom && !spd_fallback;
        int nc = 0;
        auto find_or_add = [&](int cq) -> int {
            for (int i = 0; i < nc; i++) if (cn[i] == cq) return i;
            if (nc >= 16) return -1;
            const int pos = nc++;
            cn[pos] = cq;
            std::memset(Lc[pos], 0, sizeof(Lc[pos]));
            return pos;
        };
        auto accum_fine_row0 = [&](int fnode, double alpha) {
            if (alpha == 0.0) return;
            const int fq = m_.qn[fnode];
            if (fq < 0) return;
            const int c1 = co.c1[fq], c2 = co.c2[fq];
            const double pw = (c2 >= 0) ? (0.5 * alpha) : alpha;
            auto add_c = [&](int cnode) {
                if (cnode < 0) return;
                const int cq = mc.qn[cnode];
                if (cq < 0) return;
                const int pos = find_or_add(cq);
                if (pos < 0) return;
                for (int d = 0; d < 3; d++) {
                    if (m_.has_transform || !sf[3 * (size_t)fq + (size_t)d]) Lc[pos][0][d] += pw * ap.n[d];
                }
            };
            add_c(c1);
            if (c2 >= 0) add_c(c2);
        };
        auto accum_fine_full = [&](int fnode, const double Lf[5][3]) {
            const int fq = m_.qn[fnode];
            if (fq < 0) return;
            const int c1 = co.c1[fq], c2 = co.c2[fq];
            const double pw = (c2 >= 0) ? 0.5 : 1.0;
            auto add_c = [&](int cnode) {
                if (cnode < 0) return;
                const int cq = mc.qn[cnode];
                if (cq < 0) return;
                const int pos = find_or_add(cq);
                if (pos < 0) return;
                for (int d = 0; d < 3; d++) {
                    if (!m_.has_transform && sf[3 * (size_t)fq + (size_t)d]) continue;
                    for (int r = 0; r < 5; r++) Lc[pos][r][d] += pw * Lf[r][d];
                }
            };
            add_c(c1);
            if (c2 >= 0) add_c(c2);
        };

        if (!use_geom) {
            for (int a = 0; a < ap.ns; a++) accum_fine_row0(ap.s_nd[a], ap.Ns[a]);
            for (int b = 0; b < 6; b++) accum_fine_row0(ap.m_nd[b], -ap.Nm[b]);
            const double kn = ap.kn;
            for (int i = 0; i < nc; i++) {
                const double *li = Lc[i][0];
                for (int j = 0; j < nc; j++) {
                    const double *lj = Lc[j][0];
                    double blk[9] = {
                        kn * li[0] * lj[0], kn * li[0] * lj[1], kn * li[0] * lj[2],
                        kn * li[1] * lj[0], kn * li[1] * lj[1], kn * li[1] * lj[2],
                        kn * li[2] * lj[0], kn * li[2] * lj[1], kn * li[2] * lj[2]
                    };
                    add_block(cn[i], cn[j], blk);
                }
            }
        } else {
            for (int a = 0; a < ap.ns; a++) {
                double Lf[5][3] = {};
                accum_node_L_slave(ap.Ns[a], ap.n, ap.t0, ap.t1, Lf);
                accum_fine_full(ap.s_nd[a], Lf);
            }
            for (int b = 0; b < 6; b++) {
                double Lf[5][3] = {};
                accum_node_L_master(-ap.Nm[b], ap.dNm0[b], ap.dNm1[b], ap.n, ap.t0, ap.t1, Lf);
                accum_fine_full(ap.m_nd[b], Lf);
            }
            for (int i = 0; i < nc; i++) {
                for (int j = 0; j < nc; j++) {
                    double blk[9];
                    quad_L_M5_L(Lc[i], ap.M5, Lc[j], blk);
                    add_block(cn[i], cn[j], blk);
                }
            }
        }

        // Symmetrized SPD tangential friction coarse Galerkin coupling: w_i w_j * K_t_sym
        if (ap.has_fric && ap.kt_w > 0.0) {
            int fcn[16];
            double fw[16][3];
            int fnc = 0;
            auto find_or_add_f = [&](int cq) -> int {
                for (int i = 0; i < fnc; i++) if (fcn[i] == cq) return i;
                if (fnc >= 16) return -1;
                const int pos = fnc++;
                fcn[pos] = cq;
                fw[pos][0] = fw[pos][1] = fw[pos][2] = 0.0;
                return pos;
            };
            auto accum_f = [&](int fnode, double alpha) {
                if (alpha == 0.0) return;
                const int fq = m_.qn[fnode];
                if (fq < 0) return;
                const int c1 = co.c1[fq], c2 = co.c2[fq];
                const double pw = (c2 >= 0) ? (0.5 * alpha) : alpha;
                auto add_c = [&](int cnode) {
                    if (cnode < 0) return;
                    const int cq = mc.qn[cnode];
                    if (cq < 0) return;
                    const int pos = find_or_add_f(cq);
                    if (pos < 0) return;
                    for (int d = 0; d < 3; d++)
                        if (m_.has_transform || !sf[3 * (size_t)fq + (size_t)d]) fw[pos][d] += pw;
                };
                add_c(c1);
                if (c2 >= 0) add_c(c2);
            };
            for (int a = 0; a < ap.ns; a++) accum_f(ap.s_nd[a], ap.Ns[a]);
            for (int b = 0; b < 6; b++) accum_f(ap.m_nd[b], -ap.Nm[b]);
            const double kt = ap.kt_w;
            const double d0 = ap.fric_off[0];
            const double d1 = ap.fric_off[1];
            const double d2 = ap.fric_off[2];
            const double Kt[9] = {
                kt * (1.0 - ap.n[0] * ap.n[0] - d0 * d0), -kt * (ap.n[0] * ap.n[1] + d0 * d1),         -kt * (ap.n[0] * ap.n[2] + d0 * d2),
                -kt * (ap.n[1] * ap.n[0] + d1 * d0),      kt * (1.0 - ap.n[1] * ap.n[1] - d1 * d1),    -kt * (ap.n[1] * ap.n[2] + d1 * d2),
                -kt * (ap.n[2] * ap.n[0] + d2 * d0),      -kt * (ap.n[2] * ap.n[1] + d2 * d1),         kt * (1.0 - ap.n[2] * ap.n[2] - d2 * d2)
            };
            for (int i = 0; i < fnc; i++) {
                for (int j = 0; j < fnc; j++) {
                    double blk[9];
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++)
                            blk[3 * r + c] = fw[i][r] * fw[j][c] * Kt[3 * r + c];
                    add_block(fcn[i], fcn[j], blk);
                }
            }
        }
    }
}

// Points of one slave face on one master face act on the same coarse nodes, and they follow each other: their matrices are
// summed over the up to 8 coarse nodes of the two faces first. Single precision, as the matrix they are for.
void ContactContributor::assemble_coarse_sums(const Coarse &co, bool spd_fallback, int from, int to,
                                              const std::function<void(int, int, const double *)> &add_block) const
{
    constexpr int NC = 8, W = 3 * NC;
    const Model &mc = co.mc;
    const std::vector<char> &sf = sfix_ ? *sfix_ : m_.fixed;
    auto same_faces = [](const ActivePt &a, const ActivePt &b) {
        return a.ns == b.ns && std::memcmp(a.s_nd, b.s_nd, sizeof(a.s_nd)) == 0 && std::memcmp(a.m_nd, b.m_nd, sizeof(a.m_nd)) == 0;
    };
    for (int p0 = from, p1; p0 < to; p0 = p1) {
        const ActivePt &first = active_pts_[(size_t)p0];
        for (p1 = p0 + 1; p1 < to && same_faces(first, active_pts_[(size_t)p1]);) p1++;

        // The share of each coarse displacement in those of the 12 nodes: 6 of the slave face, 6 of the master face
        int cn[NC], nc = 0;
        bool fits = true;
        alignas(32) float P[12][W] = {};
        for (int a = 0; a < 12; a++) {
            if (a < 6 && a >= first.ns) continue;
            const int fnode = a < 6 ? first.s_nd[a] : first.m_nd[a - 6];
            const int fq = fnode < 0 ? -1 : m_.qn[fnode];
            if (fq < 0) continue;
            const int c1 = co.c1[fq], c2 = co.c2[fq];
            for (int c : {c1, c2}) {
                const int cq = c < 0 ? -1 : mc.qn[c];
                if (cq < 0) continue;
                int at = 0;
                while (at < nc && cn[at] != cq) at++;
                if (at == NC) { fits = false; break; }
                if (at == nc) cn[nc++] = cq;
                for (int d = 0; d < 3; d++)
                    if (m_.has_transform || !sf[3 * (size_t)fq + (size_t)d]) P[a][3 * at + d] += c2 >= 0 ? 0.5f : 1.0f;
            }
        }
        if (!fits) { assemble_coarse_part(co, spd_fallback, p0, p1, add_block); continue; }

        alignas(32) float K[W][W] = {};
        for (int p = p0; p < p1; p++) {
            const ActivePt &ap = active_pts_[(size_t)p];
            const bool use_geom = ap.has_geom && !spd_fallback;
            alignas(32) float w[W] = {}, L[5][W] = {}, T[5][W] = {};
            for (int a = 0; a < 12; a++) {
                if (a < 6 && a >= ap.ns) continue;
                const float v = (float)(a < 6 ? ap.Ns[a] : -ap.Nm[a - 6]);
                for (int q = 0; q < W; q++) w[q] += v * P[a][q];
            }
            const int nr = use_geom ? 5 : 1;
            if (use_geom)
                for (int b = 0; b < 6; b++) {
                    const float g0 = (float)ap.dNm0[b], g1 = (float)ap.dNm1[b];
                    for (int q = 0; q < W; q++) { L[3][q] += g0 * P[6 + b][q]; L[4][q] += g1 * P[6 + b][q]; }
                }
            alignas(32) float n[W], t0[W], t1[W];
            for (int q = 0; q < W; q++) { n[q] = (float)ap.n[q % 3]; t0[q] = (float)ap.t0[q % 3]; t1[q] = (float)ap.t1[q % 3]; }
            for (int q = 0; q < W; q++) {
                L[0][q] = w[q] * n[q];
                L[1][q] = w[q] * t0[q];
                L[2][q] = w[q] * t1[q];
                L[3][q] *= n[q];
                L[4][q] *= n[q];
            }
            for (int r = 0; r < nr; r++)
                for (int c = 0; c < nr; c++) {
                    const float mrc = (float)(use_geom ? ap.M5[r][c] : ap.kn);
                    if (mrc == 0.0f) continue;
                    for (int q = 0; q < W; q++) T[r][q] += mrc * L[c][q];
                }
            // Friction, symmetric: stiff in the surface, but not along the direction a point slides in
            const bool fric = ap.has_fric && ap.kt_w > 0.0;
            alignas(32) float S[3][W] = {};
            if (fric)
                for (int r = 0; r < 3; r++)
                    for (int q = 0; q < W; q++) {
                        const int c = q % 3;
                        const double along = ap.fric_off[r] * ap.fric_off[c];
                        S[r][q] = (float)(ap.kt_w * ((r == c ? 1.0 : 0.0) - ap.n[r] * ap.n[c] - along)) * w[q];
                    }
            for (int i = 0; i < 3 * nc; i++) {
                float *Ki = K[i];
                for (int r = 0; r < nr; r++) {
                    const float l = L[r][i];
                    for (int q = 0; q < W; q++) Ki[q] += l * T[r][q];
                }
                if (!fric) continue;
                const float *s = S[i % 3];
                for (int q = 0; q < W; q++) Ki[q] += w[i] * s[q];
            }
        }
        for (int i = 0; i < nc; i++)
            for (int j = 0; j < nc; j++) {
                double blk[9];
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) blk[3 * r + c] = K[3 * i + r][3 * j + c];
                add_block(cn[i], cn[j], blk);
            }
    }
}

// The normal stiffness of the points in contact, and that of friction: in all directions of the surface where a point sticks,
// across the direction of slip where it slides. Positive semidefinite.
void ContactContributor::node_blocks(const std::function<void(int, int, const double *)> &add) const
{
    for (const auto &ap : active_pts_) {
        int nd[12], n = 0;
        double w[12];
        for (int a = 0; a < ap.ns; a++) if (ap.s_nd[a] >= 0) { nd[n] = ap.s_nd[a]; w[n++] = ap.Ns[a]; }
        for (int b = 0; b < 6; b++) if (ap.m_nd[b] >= 0) { nd[n] = ap.m_nd[b]; w[n++] = -ap.Nm[b]; }
        const double kt = ap.has_fric ? std::max(0.0, ap.kt_w) : 0.0;
        double K[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                K[3 * r + c] = ap.kn * ap.n[r] * ap.n[c] +
                               kt * ((r == c ? 1.0 : 0.0) - ap.n[r] * ap.n[c] - ap.fric_off[r] * ap.fric_off[c]);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                double k[9];
                for (int x = 0; x < 9; x++) k[x] = w[i] * w[j] * K[x];
                add(nd[i], nd[j], k);
            }
    }
}

// The master weights are the shape functions at (xi, eta), which come back out of them: xi = N1 + (N3 + N4) / 2, eta alike
bool ContactContributor::packed_points(PackedTangent &t) const
{
    constexpr size_t NS = PackedTangent::STATE, NF = PackedTangent::FRICTION;
    const size_t n = active_pts_.size(), at = t.points;
    t.grow_points(n, any_friction_);
    auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            const ActivePt &ap = active_pts_[(size_t)i];
            const size_t p = at + (size_t)i;
            int *nd = &t.pt_node[PackedTangent::pt(p, 12, 0)];
            float *st = &t.pt_state[PackedTangent::pt(p, NS, 0)];
            const auto put = [](float *&to, const double *v, int k) { for (int j = 0; j < k; j++, to += 32) *to = (float)v[j]; };
            for (int a = 0; a < 6; a++) {
                const bool on = a < ap.ns;
                nd[32 * a] = on ? ap.s_nd[a] : -1;
                nd[32 * (a + 6)] = ap.m_nd[a];
                st[32 * a] = on ? (float)ap.Ns[a] : 0.0f;
            }
            const double *N = ap.Nm;
            const double v[] = {N[1] + 0.5 * (N[3] + N[4]), N[2] + 0.5 * (N[4] + N[5]), ap.n[0], ap.n[1], ap.n[2], ap.t0[0], ap.t0[1], ap.t0[2],
                                ap.t1[0], ap.t1[1], ap.t1[2], ap.kn, ap.M5[1][1], ap.M5[1][2], ap.M5[2][2], ap.M5[1][3], ap.M5[1][4], ap.M5[2][4], ap.g,
                                (double)((ap.has_geom ? 1 : 0) | (ap.has_fric ? 2 : 0) | (ap.fric_bent ? 4 : 0))};
            st += 32 * 6;
            put(st, v, 20);
            if (!ap.has_fric) continue;
            const double c[] = {ap.Hi00, ap.Hi01, ap.Hi11, ap.mi00, ap.mi01, ap.mi11, ap.k00, ap.k01, ap.k11, ap.kt_w_raw, ap.fric_slip_scale, ap.fric_mu_kn, ap.fric_wVn};
            float *fr = &t.pt_fric[PackedTangent::pt(p, NF, 0)];
            put(fr, c, 13);
            for (const double *d : {ap.fric_dir, ap.fric_tau_w, ap.fric_wV, ap.fric_dum0, ap.fric_dum1, ap.fric_off}) put(fr, d, 3);
        }
    };
    if (fsspin::threads() > 1 && n >= 256) fsspin::prange((std::ptrdiff_t)n, part);
    else part(0, (std::ptrdiff_t)n);
    return true;
}

// What apply_tangent multiplies with, point by point: the products with unit motions of its nodes
void ContactContributor::tangent_blocks(const std::function<void(int, int, const double *)> &add) const
{
    const size_t n = active_pts_.size(), batch = 512;
    std::vector<double> Ks(1296 * std::min(n, batch)); // [36 x 36 per point] by columns: 6 nodes of the slave face, 6 of the master
    for (size_t p0 = 0; p0 < n; p0 += batch) {
        const size_t p1 = std::min(n, p0 + batch);
        auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                ActivePt ap = active_pts_[p0 + (size_t)i];
                for (int a = 0; a < 6; a++) { ap.s_cidx[a] = a; ap.m_cidx[a] = 6 + a; }
                double *K = &Ks[1296 * (size_t)i], u[36] = {0};
                std::fill(K, K + 1296, 0.0);
                for (int c = 0; c < 36; c++) {
                    u[c] = 1.0;
                    apply_point(ap, u, K + 36 * c);
                    u[c] = 0.0;
                }
            }
        };
        if (fsspin::threads() > 1 && p1 - p0 >= 32) fsspin::prange((std::ptrdiff_t)(p1 - p0), part);
        else part(0, (std::ptrdiff_t)(p1 - p0));
        for (size_t i = p0; i < p1; i++) {
            const ActivePt &ap = active_pts_[i];
            const double *K = &Ks[1296 * (i - p0)];
            int nd[12];
            for (int a = 0; a < 6; a++) { nd[a] = a < ap.ns ? ap.s_nd[a] : -1; nd[6 + a] = ap.m_nd[a]; }
            for (int a = 0; a < 12; a++)
                for (int b = 0; b < 12; b++) {
                    if (nd[a] < 0 || nd[b] < 0) continue;
                    double k[9];
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++) k[3 * r + c] = K[36 * (3 * b + c) + 3 * a + r];
                    add(nd[a], nd[b], k);
                }
        }
    }
}

void ContactContributor::contact_values(const Vec &u_nodes, std::vector<ContactValues> &out)
{
    if (!contact_u_matches(u_nodes)) evaluate_active_state(u_nodes, nullptr);
    std::vector<int> row((size_t)m_.n_nodes, -1);
    for (size_t pi = 0; pi < pairs_.size(); pi++) {
        const PairData &pd = pairs_[pi];
        const auto &mfaces = m_.surfaces[(size_t)pd.master_surf].faces;
        ContactValues c;
        c.pair = pd.cp_idx;
        auto add_node = [&](int nd) {
            if (row[(size_t)nd] < 0) { row[(size_t)nd] = (int)c.node.size(); c.node.push_back(nd); }
        };
        // Surface to surface: a face without a partner at the start can be in contact now, so all nodes of the surface.
        if (pd.surface_to_surface) {
            for (const auto &sf : m_.surfaces[(size_t)pd.slave_surf].faces)
                for (int nd : sf.nd) add_node(nd);
        } else {
            for (const auto &sp : pd.slave_pts) add_node(sp.nd[0]);
        }
        const size_t n = c.node.size();
        c.pressure.assign(n, 0.0);
        c.gap.assign(n, 0.0);
        c.force.assign(3 * n, 0.0);
        c.area.assign(n, 0.0);
        Vec w(n, 0.0);
        // the integration points in contact, spread to the nodes with their shape functions (one point = one node with
        // *CONTACT PAIR, TYPE=NODE TO SURFACE)
        for (const ActivePt &ap : active_pts_) {
            if (ap.pair_idx != (int)pi) continue;
            for (int a = 0; a < ap.ns; a++) {
                const size_t r = (size_t)row[(size_t)ap.s_nd[a]];
                const double wa = ap.w0 * ap.Ns[a] * ap.Ns[a];
                w[r] += wa;
                c.area[r] += ap.w0 * ap.Ns[a];
                c.pressure[r] += wa * ap.p;
                c.gap[r] += wa * ap.g;
                for (int i = 0; i < 3; i++) c.force[3 * r + (size_t)i] += ap.Ns[a] * (ap.w0 * ap.p * ap.n[i] - ap.fric_tau_w[i]);
            }
        }
        // open nodes: the distance to the master surface; no master face opposite: no row
        size_t k = 0;
        for (size_t r = 0; r < n; r++) {
            const int nd = c.node[r];
            row[(size_t)nd] = -1;
            double p = 0.0, g = 0.0;
            if (w[r] > 0.0) {
                p = c.pressure[r] / w[r];
                g = c.gap[r] / w[r];
            } else {
                const double *x = &X_cur_[3 * (size_t)nd];
                const Tri6Proj pr = node_projection(pd, mfaces, X_cur_.data(), x, pd.surface_to_surface ? 0.0 : pd.slave_pts[r].w0, -1,
                                                    !pd.surface_to_surface && pd.slave_pts[r].rim_moves >= 2);
                if (pr.face_idx < 0) continue;
                g = pr.signed_gap;
            }
            c.node[k] = nd;
            c.pressure[k] = p;
            c.gap[k] = g;
            c.area[k] = c.area[r];
            for (size_t i = 0; i < 3; i++) c.force[3 * k + i] = c.force[3 * r + i];
            k++;
        }
        c.node.resize(k);
        c.pressure.resize(k);
        c.gap.resize(k);
        c.area.resize(k);
        c.force.resize(3 * k);
        out.push_back(std::move(c));
    }
}

void ContactContributor::heat_links(const Vec &u_nodes, std::vector<HeatLink> &out)
{
    const bool planes_were_on = planes_on_;
    record_planes(true); // they hold the open points too
    planes(u_nodes);
    std::vector<double> area(pairs_.size(), 0.0);
    for (const PlanePt &pl : planes_) area[(size_t)pl.pair_idx] += pl.w0;
    for (const PlanePt &pl : planes_) {
        const PairData &pd = pairs_[(size_t)pl.pair_idx];
        double p = 0.0, kn = 0.0;
        eval_pressure_law(pd.po_type, pl.k_pen, pd.c0_exp, pd.p0_exp, pd.sigma_inf, pl.g0, pd.mean_edge, p, kn);
        const bool open = !pl.in_range || (pd.surface_to_surface && pd.po_type != Deck::PressureOverclosure::Exponential && pl.g0 > 1e-12 * pd.mean_edge);
        const bool lies_on = std::fabs(pl.g0) <= 1e-6 * std::sqrt(area[(size_t)pl.pair_idx]); // without a force
        if (!lies_on && (open || !(p > 0.0 || kn > 0.0))) continue;
        HeatLink l;
        l.pair = pd.cp_idx;
        l.ns = pl.ns;
        for (int a = 0; a < pl.ns; a++) { l.s[a] = contact_nodes_[(size_t)pl.s_cidx[a]]; l.Ns[a] = pl.Ns[a]; }
        for (int b = 0; b < 6; b++) { l.m[b] = contact_nodes_[(size_t)pl.m_cidx[b]]; l.Nm[b] = pl.Nm[b]; }
        l.w = pl.w0;
        out.push_back(l);
    }
    record_planes(planes_were_on);
}

int ContactContributor::planes(const Vec &u)
{
    if (!planes_valid_ || !contact_u_matches(u)) evaluate_active_state(u, nullptr);
    return (int)planes_.size();
}

void ContactContributor::plane_rows(const double *U, int wide, int cap, int j0, int j1, double *B) const
{
    auto work = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            const PlanePt &pl = planes_[(size_t)i];
            double *b = B + 3 * (size_t)i * (size_t)cap;
            for (size_t d = 0; d < 3; d++) std::fill(b + d * (size_t)cap + j0, b + d * (size_t)cap + j1, 0.0);
            auto add = [&](int ci, double c) {
                if (c == 0.0 || ci < 0) return;
                for (size_t d = 0; d < 3; d++) {
                    const double *u = U + (3 * (size_t)ci + d) * (size_t)wide;
                    double *bd = b + d * (size_t)cap + j0;
                    for (int j = 0; j < j1 - j0; j++) bd[j] += c * u[j];
                }
            };
            for (int a = 0; a < pl.ns; a++) add(pl.s_cidx[a], pl.Ns[a]);
            for (int a = 0; a < 6; a++) add(pl.m_cidx[a], -pl.Nm[a]);
        }
    };
    if ((long long)planes_.size() * (j1 - j0) >= 8192) fsspin::prange((long long)planes_.size(), work);
    else work(0, (std::ptrdiff_t)planes_.size());
}

void ContactContributor::plane_force(const double *v, double *t)
{
    const bool update_pairing = tangents_ <= PAIRING_UPDATES;
    for (size_t i = 0; i < planes_.size(); i++) {
        const PlanePt &pl = planes_[i];
        const PairData &pd = pairs_[(size_t)pl.pair_idx];
        PlaneState &s = plane_state_[i];
        const double *vi = v + 3 * i, *n = pl.n;
        double *ti = t + 3 * i;
        ti[0] = ti[1] = ti[2] = 0.0;
        s.on = s.slip = false;
        const double g = pl.g0 + dot3(vi, n);
        if (pl.range < 1e299 && !(update_pairing ? g <= pl.range : pl.in_range)) continue;
        double p = 0.0, kn = 0.0;
        eval_pressure_law(pd.po_type, pl.k_pen, pd.c0_exp, pd.p0_exp, pd.sigma_inf, g, pd.mean_edge, p, kn);
        if (!(p > 0.0) && !(kn > 0.0)) continue;
        s.on = true;
        kn *= pl.w0;
        for (int r = 0; r < 3; r++) {
            ti[r] = -pl.w0 * p * n[r];
            for (int c = 0; c < 3; c++) s.C[r][c] = kn * n[r] * n[c];
        }
        if (!pl.fric) continue;
        double V[3];
        for (int d = 0; d < 3; d++) V[d] = pl.V0[d] + pl.k_t * vi[d];
        const double Vn = dot3(V, n), lim = pd.mu_fric * std::fabs(p);
        for (int d = 0; d < 3; d++) V[d] -= Vn * n[d];
        const double tn = std::sqrt(dot3(V, V));
        s.slip = tn > lim && tn > 1e-30;
        const double scale = s.slip ? lim / tn : 1.0, kt = pl.w0 * pl.k_t * scale;
        const double mk = s.slip ? std::copysign(pd.mu_fric * kn, p) : 0.0;
        for (int r = 0; r < 3; r++) {
            ti[r] += pl.w0 * scale * V[r];
            for (int c = 0; c < 3; c++) s.C[r][c] += kt * ((r == c ? 1.0 : 0.0) - n[r] * n[c]);
        }
        if (s.slip)
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) {
                    s.Cs[r][c] = s.C[r][c];
                    s.C[r][c] -= V[r] / tn * (kt * V[c] / tn + mk * n[c]);
                }
    }
}

void ContactContributor::plane_scatter(const double *t, Vec &f) const
{
    for (int nd : contact_nodes_)
        for (size_t d = 0; d < 3; d++) f[3 * (size_t)nd + d] = 0.0;
    for (size_t i = 0; i < planes_.size(); i++) {
        const PlanePt &pl = planes_[i];
        const double *ti = t + 3 * i;
        if (ti[0] == 0.0 && ti[1] == 0.0 && ti[2] == 0.0) continue;
        auto add = [&](int ci, double c) {
            if (ci < 0) return;
            double *fi = &f[3 * (size_t)contact_nodes_[(size_t)ci]];
            for (int d = 0; d < 3; d++) fi[d] += c * ti[d];
        };
        for (int a = 0; a < pl.ns; a++) add(pl.s_cidx[a], pl.Ns[a]);
        for (int a = 0; a < 6; a++) add(pl.m_cidx[a], -pl.Nm[a]);
    }
}

void ContactContributor::plane_state(std::vector<uint64_t> &s) const
{
    s.clear();
    for (size_t i = 0; i < planes_.size(); i++)
        if (plane_state_[i].on) s.push_back(4 * planes_[i].key + (plane_state_[i].slip ? 1u : 0u));
    std::sort(s.begin(), s.end());
}

void ContactContributor::plane_tangent(const double *B, int cap, int m, double *J, bool secant) const
{
    std::vector<int> on;
    for (size_t i = 0; i < planes_.size(); i++) if (plane_state_[i].on) on.push_back((int)i);
    const size_t np = on.size(), mm = (size_t)m;
    if (np == 0 || m == 0) return;
    const int nt = np * mm * mm < 40000 ? 1 : std::max(1, fsspin::threads());
    std::vector<std::vector<double>> part((size_t)nt);
    auto work = [&](int t) {
        const size_t lo = np * (size_t)t / (size_t)nt, hi = np * (size_t)(t + 1) / (size_t)nt;
        std::vector<double> &S = part[(size_t)t];
        S.assign(mm * mm, 0.0);
        std::vector<double> W(12 * mm); // C B of four points at a time
        const double *b[12];
        for (size_t i0 = lo; i0 < hi; i0 += 4) {
            const size_t np4 = std::min(hi - i0, (size_t)4);
            for (size_t k = 0; k < np4; k++) {
                const size_t i = (size_t)on[i0 + k];
                const PlaneState &s = plane_state_[i];
                const double (*C)[3] = secant && s.slip ? s.Cs : s.C;
                for (size_t r = 0; r < 3; r++) b[3 * k + r] = B + (3 * i + r) * (size_t)cap;
                const double *b0 = b[3 * k], *b1 = b[3 * k + 1], *b2 = b[3 * k + 2];
                for (size_t r = 0; r < 3; r++) {
                    double *w = &W[(3 * k + r) * mm];
                    for (size_t j = 0; j < mm; j++) w[j] = C[r][0] * b0[j] + C[r][1] * b1[j] + C[r][2] * b2[j];
                }
            }
            for (size_t j = 0; j < mm; j++) {
                double *s = &S[j * mm];
                for (size_t k = 0; k < 3 * np4; k += 3) {
                    const double w0 = W[k * mm + j], w1 = W[(k + 1) * mm + j], w2 = W[(k + 2) * mm + j];
                    const double *b0 = b[k], *b1 = b[k + 1], *b2 = b[k + 2];
                    for (size_t i = 0; i < mm; i++) s[i] += w0 * b0[i] + w1 * b1[i] + w2 * b2[i];
                }
            }
        }
    };
    if (nt == 1) work(0);
    else fsspin::pfor(nt, work);
    for (const auto &S : part)
        for (size_t i = 0; i < S.size(); i++) J[i] += S[i];
}

// Slip counts from the start of the run, also for a point that was open so far. Such a point, touching only at the end of
// a large increment, is then held or pushed as if it had touched all the way, which smaller increments do not show.
// since_touch: of the motion of this increment only the part after the point touched, were it even. Newton's halving finds
// that by itself; a solution that comes in one go has to be asked.
double ContactContributor::untimely_friction(bool since_touch) const
{
    double wrong = 0.0, all = 0.0;
    const double *u = cached_u_contact_.data(), *u0 = u_committed_contact_.data();
    for (const auto &ap : active_pts_) {
        const PairData &pd = pairs_[(size_t)ap.pair_idx];
        if (!ap.has_fric) continue;
        const double lim = ap.w0 * pd.mu_fric * std::fabs(ap.p);
        all += lim;
        if (ap.slave_pt_idx < 0 || pd.small_sliding || pd.slave_pts[(size_t)ap.slave_pt_idx].fric_committed.in_contact) continue;
        double t[3] = {0.0, 0.0, 0.0}; // its friction force from the motion of this increment alone
        auto add = [&](int ci, double c) { for (int d = 0; ci >= 0 && d < 3; d++) t[d] += c * (u[3 * (size_t)ci + (size_t)d] - u0[3 * (size_t)ci + (size_t)d]); };
        for (int a = 0; a < ap.ns; a++) add(ap.s_cidx[a], ap.Ns[a]);
        for (int b = 0; b < 6; b++) add(ap.m_cidx[b], -ap.Nm[b]);
        const double tn = dot3(t, ap.n);
        const double after = since_touch && ap.g - tn > 0.0 ? std::clamp(ap.g / tn, 0.0, 1.0) : 1.0; // the gap was g - tn before
        for (int d = 0; d < 3; d++) t[d] = after * ap.kt_w_raw * (t[d] - tn * ap.n[d]);
        const double len = std::sqrt(dot3(t, t)), c = len > lim ? lim / len : 1.0;
        double e2 = 0.0;
        for (int d = 0; d < 3; d++) { const double e = ap.fric_tau_w[d] - c * t[d]; e2 += e * e; }
        wrong += std::sqrt(e2);
    }
    return all > 0.0 ? wrong / all : 0.0;
}

void ContactContributor::friction_follows(bool on)
{
    if (follows_way_ != on) cache_valid_ = f32_cache_valid_ = false;
    follows_way_ = on;
}

void ContactContributor::friction_starts_here(bool on)
{
    if (late_from_here_ == on) return;
    late_from_here_ = on;
    cache_valid_ = planes_valid_ = false;
}

bool ContactContributor::friction_touches()
{
    if (!follows_way_) return false;
    const Vec &u = cached_u_contact_, &u0 = u_committed_contact_;
    std::vector<double> at(pairs_.size(), 1.0); // share of the way
    std::vector<char> carried(pairs_.size(), 0);
    bool any = false;
    for (const auto &ap : active_pts_) {
        const size_t pi = (size_t)ap.pair_idx;
        if (!ap.has_fric || !(ap.g < 0.0)) continue;
        double dn = 0.0;
        auto add = [&](int ci, double c) { for (int d = 0; ci >= 0 && d < 3; d++) dn += c * ap.n[d] * (u[3 * (size_t)ci + (size_t)d] - u0[3 * (size_t)ci + (size_t)d]); };
        for (int i = 0; i < ap.ns; i++) add(ap.s_cidx[i], ap.Ns[i]);
        for (int i = 0; i < 6; i++) add(ap.m_cidx[i], -ap.Nm[i]);
        const double g0 = ap.g - dn;
        if (g0 > 0.0) at[pi] = std::min(at[pi], g0 / -dn);
        else carried[pi] = 1; // it touched when the increment began
    }
    for (size_t pi = 0; pi < pairs_.size(); pi++) {
        Vec &t = pairs_[pi].touch_u;
        t.clear();
        if (carried[pi] || at[pi] >= 1.0) continue;
        t.resize(u.size());
        for (size_t i = 0; i < t.size(); i++) t[i] = u0[i] + at[pi] * (u[i] - u0[i]);
        any = true;
    }
    cache_valid_ = f32_cache_valid_ = false;
    return any;
}

bool ContactContributor::friction_lands() const
{
    bool any = false, touches = false;
    for (const PairData &pd : pairs_) any = any || (pd.has_friction && !pd.small_sliding);
    if (!any) return false;
    for (const auto &ap : active_pts_) {
        if (!ap.has_fric) continue;
        touches = true;
        const PairData &pd = pairs_[(size_t)ap.pair_idx];
        if (ap.slave_pt_idx >= 0 && !pd.small_sliding && !pd.slave_pts[(size_t)ap.slave_pt_idx].fric_committed.in_contact) return true;
    }
    return !touches;
}

bool ContactContributor::friction_holds(bool on)
{
    bool over = false;
    if (late_holds_)
        for (const auto &ap : active_pts_) over = over || (ap.has_fric && dot3(ap.fric_tau_w, ap.fric_tau_w) > 1.000001 * std::pow(ap.w0 * pairs_[(size_t)ap.pair_idx].mu_fric * ap.p, 2));
    if (late_holds_ != on) cache_valid_ = planes_valid_ = false;
    late_holds_ = on;
    return over;
}

double ContactContributor::friction_along() const
{
    double s = 0.0;
    for (const auto &ap : active_pts_) {
        if (!ap.has_fric || ap.slave_pt_idx < 0) continue;
        const auto &was = pairs_[(size_t)ap.pair_idx].slave_pts[(size_t)ap.slave_pt_idx].fric_committed;
        if (was.in_contact) s += ap.w0 * dot3(ap.fric_tau_w, was.tau);
    }
    return s;
}

// A point begins to slide where the way of its trial stress, from the friction it starts with, leaves the circle of the
// friction limit; from there to the end of the increment the sliding turned to the direction the friction has now. Zero for
// a point that slides on straight, that begins to slide or that slides straight back.
double ContactContributor::friction_turn() const
{
    std::vector<FrictionPath> paths;
    friction_paths(paths);
    double off = 0.0, all = 0.0;
    for (const auto &p : paths) { off += p.off; all += p.limit; }
    return all > 0.0 ? off / all : 0.0;
}

void ContactContributor::friction_paths(std::vector<FrictionPath> &out) const
{
    const size_t first = out.size();
    out.resize(first + pairs_.size());
    const double *u = cached_u_contact_.data();
    for (const auto &ap : active_pts_) {
        const PairData &pd = pairs_[(size_t)ap.pair_idx];
        if (!ap.has_fric) continue;
        const double lim = ap.w0 * pd.mu_fric * std::fabs(ap.p);
        FrictionPath &path = out[first + (size_t)ap.pair_idx];
        path.limit += lim;
        double g[3] = {0.0, 0.0, 0.0};
        auto add = [&](int ci, double c) { for (int d = 0; ci >= 0 && d < 3; d++) g[d] += c * u[3 * (size_t)ci + (size_t)d]; };
        for (int i = 0; i < ap.ns; i++) add(ap.s_cidx[i], ap.Ns[i]);
        for (int i = 0; i < 6; i++) add(ap.m_cidx[i], -ap.Nm[i]);
        path.moved = std::max(path.moved, std::sqrt(dot3(g, g)));
        path.used += std::sqrt(dot3(ap.fric_tau_w, ap.fric_tau_w));
        if (!ap.fric_slip || !(lim > 0.0)) continue;
        path.slides += lim;
        double a[3] = {0.0, 0.0, 0.0}, v[3];
        if (ap.slave_pt_idx >= 0) {
            const FricState &was = pd.slave_pts[(size_t)ap.slave_pt_idx].fric_committed;
            for (int d = 0; was.in_contact && d < 3; d++) a[d] = ap.w0 * was.tau[d];
        } else if (pd.face_fric_committed.at(ap.entity_idx, ap.xi_s, ap.eta_s, a)) {
            for (double &x : a) x *= ap.w0;
        }
        const double an = dot3(a, ap.n), aa = dot3(a, a) - an * an;
        if (!(aa > 0.0)) continue;
        const double fit = std::min(1.0, lim / std::sqrt(aa)); // on the tangent plane of now, within the limit of now
        for (int d = 0; d < 3; d++) {
            a[d] = fit * (a[d] - an * ap.n[d]);
            v[d] = ap.fric_wV[d] - ap.fric_wVn * ap.n[d] - a[d];
        }
        const double vv = dot3(v, v), b = dot3(a, v), c = lim * lim - fit * fit * aa;
        if (!(vv > 0.0)) continue;
        const double s = std::clamp((-b + std::sqrt(std::max(0.0, b * b + vv * c))) / vv, 0.0, 1.0);
        double e2 = 0.0;
        for (int d = 0; d < 3; d++) { const double e = lim * ap.fric_dir[d] - (a[d] + s * v[d]); e2 += e * e; }
        const double off = 0.5 * std::sqrt(e2);
        path.off += off;
        if (ap.kt_w_raw > 0.0) path.way += off * std::sqrt(vv) / ap.kt_w_raw;
    }
}

// Pressed on, a node may lie inside the rim, and let go outside: the balance holds with it and without it. Or the other way
// round, and it comes and goes for ever. So a node in contact keeps its partner up to 1 % past the rim (the limit of the
// other kinds) while Newton is on its way, and the 1 um of the reference decides here, where the balance holds with it: the
// way to the answer has no say in it. From its second change on it keeps the 1 % for the rest of the increment.
// The clearance is the same: up to c0 * sqrt(area) the LINEAR law pulls, beyond it lets go, and the balance often holds
// both ways. A point in range at the start of the increment is let go here, not by a trial that overshoots. And the
// farthest go first, those past half of the largest excess: a corner that comes free tips the part, and brings back others
// that were as far past. Where that does not end, as in a joint that peels open, the law alone decides after four renewals.
// A pressed point that a renewal gives back to the face it came from lies on the edge of the two: each of them pushes it to
// the other, and the balance is on the edge, with a force from each of them. For the rest of the increment both carry it.
// Not with friction, whose slip is kept once per point.
bool ContactContributor::renew_pairing(const Vec &u_nodes)
{
    bool past = false;
    for (const auto &pd : pairs_) for (const auto &sp : pd.slave_pts) past |= sp.cur_mf >= 0 && ((sp.past_rim && sp.rim_moves < 2) || sp.past_range > 0.0);
    if (tangents_ <= PAIRING_UPDATES && !past) return false;
    std::vector<std::pair<int, bool>> was;
    for (const auto &pd : pairs_) for (const auto &sp : pd.slave_pts) was.emplace_back(sp.cur_mf, sp.in_range);
    const int kept = tangents_;
    std::vector<std::vector<std::vector<PairData::Clip>>> clips(pairs_.size());
    if (kept > PAIRING_UPDATES) for (size_t i = 0; i < pairs_.size(); i++) if (pairs_[i].clips_known) clips[i] = pairs_[i].clips;
    tangents_ = 0;
    renewing_ = true;
    let_go_ = 1e300;
    evaluate_active_state(u_nodes, nullptr);
    double farthest = 0.0;
    for (const auto &pd : pairs_) for (const auto &sp : pd.slave_pts) if (sp.cur_mf >= 0) farthest = std::max(farthest, sp.past_range);
    if (farthest > 0.0) {
        const bool last = ++range_renewals_ > 4;
        let_go_ = last ? 1.0 : 1.0 + 0.5 * farthest;
        tangents_ = 0;
        evaluate_active_state(u_nodes, nullptr);
        if (last) for (auto &pd : pairs_) for (auto &sp : pd.slave_pts) sp.holds_range = false;
    }
    size_t k = 0;
    bool restless = false, newly = false;
    for (auto &pd : pairs_)
        for (auto &sp : pd.slave_pts)
        {
            const int held = was[k++].first;
            if ((sp.cur_mf < 0) != (held < 0)) restless |= ++sp.rim_moves == 2;
            if (sp.cur_mf < 0 || held < 0 || sp.cur_mf == held || sp.between) continue;
            if (!pd.has_friction && !nlgeom_ && sp.in_range && sp.cur_mf == sp.left_mf) restless = sp.between = newly = true;
            sp.left_mf = held;
        }
    if (restless) evaluate_active_state(u_nodes, nullptr);
    renewing_ = false;
    k = 0;
    bool stale = newly;
    for (const auto &pd : pairs_)
        for (const auto &sp : pd.slave_pts) {
            stale |= (!sp.between && sp.cur_mf != was[k].first) || sp.in_range != was[k].second;
            k++;
        }
    bool cut = false;
    for (size_t i = 0; i < clips.size(); i++)
        for (size_t f = 0; f < clips[i].size(); f++) {
            cut = true;
            stale = stale || PairData::differ(clips[i][f], pairs_[i].clips[f]);
        }
    if (stale) return true;
    tangents_ = kept;
    if (cut) { // the balance was found with these
        for (size_t i = 0; i < clips.size(); i++) if (!clips[i].empty()) pairs_[i].clips.swap(clips[i]);
        evaluate_active_state(u_nodes, nullptr);
    }
    return false;
}

void ContactContributor::count_touching(std::vector<int> &n) const
{
    n.assign(pairs_.size(), 0);
    for (const auto &ap : active_pts_) n[(size_t)ap.pair_idx]++;
}

void ContactContributor::friction_pairs(std::vector<char> &p) const
{
    p.assign(pairs_.size(), 0);
    for (const auto &ap : active_pts_) {
        const PairData &pd = pairs_[(size_t)ap.pair_idx];
        if (pd.has_friction && pd.mu_fric > 0.0) p[(size_t)ap.pair_idx] = std::max(p[(size_t)ap.pair_idx], (char)(ap.p > 0.0 ? 2 : 1));
    }
}

// Nothing in the equations of an increment knows the way to its end: a body that jumps to the far side of its partner
// is in balance there, without any contact. So the way is looked at: with all nodes going straight from the start of the
// increment to u_nodes, a point that was in front of its partner surface, comes to lie behind it and is not held by it at
// the end went through. Points that lift off or slide over an edge never lie behind the surface; where the straight way
// cuts a corner, shorter increments do not. Small sliding cannot lose its partner.
void ContactContributor::passed_through(const Vec &u_nodes, ContactPassed &out)
{
    if (frozen_) return;
    if (!contact_u_matches(u_nodes)) evaluate_active_state(u_nodes, nullptr);
    out.pressed.assign(pairs_.size(), 0);
    for (const auto &ap : active_pts_) { out.touching++; out.force += ap.w0 * ap.p; out.pressed[(size_t)ap.pair_idx] += ap.p > 0.0; }
    const double *u1 = cached_u_contact_.data(), *u0 = u_committed_contact_.data();
    const double *X0 = m_.X.data();
    Vec Xs;
    for (size_t pi = 0; pi < pairs_.size(); pi++) {
        PairData &pd = pairs_[pi];
        if (pd.small_sliding) continue;
        const auto &ssurf = m_.surfaces[(size_t)pd.slave_surf];
        const auto &mfaces = m_.surfaces[(size_t)pd.master_surf].faces;
        // Motion against the mean motion of the partner: too small to go anywhere in nearly every increment
        const double deep = 0.05 * pd.mean_edge;
        double c[3] = {0.0, 0.0, 0.0}, spread = 0.0;
        size_t cnt = 0;
        auto du = [&](int nd, double d[3]) {
            const size_t k = 3 * (size_t)node_to_cidx_[(size_t)nd];
            for (size_t i = 0; i < 3; i++) d[i] = u1[k + i] - u0[k + i];
        };
        double d[3];
        for (const auto &mf : mfaces) for (int a = 0; a < 6; a++) { du(mf.nd[a], d); for (int i = 0; i < 3; i++) c[i] += d[i]; cnt++; }
        if (cnt == 0) continue;
        for (double &x : c) x /= (double)cnt;
        auto away = [&](int nd) { du(nd, d); for (int i = 0; i < 3; i++) d[i] -= c[i]; return std::sqrt(dot3(d, d)); };
        for (const auto &mf : mfaces) for (int a = 0; a < 6; a++) spread = std::max(spread, away(mf.nd[a]));
        struct Pt { int nd; double way, n[3]; };
        // By contact node: the push of the partner on it, and whether there is one (bit 1) and it is of this surface (bit 2)
        Vec push(3 * contact_nodes_.size(), 0.0);
        std::vector<char> mark(contact_nodes_.size(), 0);
        auto held = [&](int nd) { const size_t k = (size_t)node_to_cidx_[(size_t)nd]; return mark[k] & 1 ? &push[3 * k] : nullptr; };
        for (const auto &ap : active_pts_)
            if (ap.pair_idx == (int)pi && ap.p > 0.0)
                for (int a = 0; a < ap.ns; a++) {
                    const size_t k = (size_t)node_to_cidx_[(size_t)ap.s_nd[a]];
                    mark[k] |= 1;
                    for (size_t j = 0; j < 3; j++) push[3 * k + j] += ap.w0 * ap.n[j];
                }
        std::vector<Pt> pts;
        std::vector<int> snodes;
        auto take = [&](int nd) { char &c = mark[(size_t)node_to_cidx_[(size_t)nd]]; if (!(c & 2)) { c |= 2; snodes.push_back(nd); } };
        if (pd.surface_to_surface) for (const auto &sf : ssurf.faces) for (int a = 0; a < 6; a++) take(sf.nd[a]);
        else for (const auto &sp : pd.slave_pts) take(sp.nd[0]);
        std::sort(snodes.begin(), snodes.end());
        double way = 0.0;
        for (int nd : snodes) {
            const double w = away(nd) + spread;
            if (w <= deep) continue;
            // Held by a surface it did not move away from: it is on the side it came from
            if (const double *h = held(nd)) {
                if (dot3(d, h) + (spread - deep) * std::sqrt(dot3(h, h)) <= 0.0) continue;
            }
            pts.push_back({nd, w, {0.0, 0.0, 0.0}});
            way = std::max(way, w);
        }
        if (pts.empty()) continue;

        if (Xs.empty()) Xs = X_cur_;
        auto place = [&](double s) {
            for (size_t i = 0; i < contact_nodes_.size(); i++)
                for (size_t k = 0; k < 3; k++) {
                    const size_t j = 3 * (size_t)contact_nodes_[i] + k;
                    Xs[j] = X0[j] + u0[3 * i + k] + s * (u1[3 * i + k] - u0[3 * i + k]);
                }
            pd.bvh.refit(mfaces, Xs.data());
        };
        std::vector<Tri6Proj> pr;
        auto look = [&]() { // no point gets farther behind the surface than twice its way
            pr.assign(pts.size(), Tri6Proj{});
            auto f = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    const double *x = &Xs[3 * (size_t)pts[(size_t)i].nd];
                    pr[(size_t)i] = project_on_surface(pd.bvh, mfaces, Xs.data(), x, 2.0 * pts[(size_t)i].way + deep, pd.free_edge_mask, pd.edge_tol);
                }
            };
            if (pts.size() >= 64) fsspin::prange((long long)pts.size(), f);
            else f(0, (std::ptrdiff_t)pts.size());
        };
        // Those in front of the surface at the start and near enough to reach it
        place(0.0);
        look();
        size_t k = 0;
        for (size_t i = 0; i < pts.size(); i++) {
            const double g = pr[i].signed_gap;
            if (pr[i].face_idx < 0 || g < -deep || g + deep > pts[i].way) continue;
            pts[k] = pts[i];
            for (int j = 0; j < 3; j++) pts[k].n[j] = pr[i].n_out[j];
            k++;
        }
        pts.resize(k);
        // and not held at the end by the side they came from
        k = 0;
        for (const Pt &p : pts) {
            const double *h = held(p.nd);
            if (!h || dot3(h, p.n) < 0.0) pts[k++] = p;
        }
        pts.resize(k);
        const int ns = std::clamp((int)std::ceil(way / (0.25 * pd.mean_edge)), 2, 128);
        for (int s = 1; s <= ns && !pts.empty(); s++) {
            place((double)s / ns);
            look();
            k = 0;
            for (size_t i = 0; i < pts.size(); i++) {
                if (pr[i].face_idx < 0 || pr[i].signed_gap >= -deep) { pts[k++] = pts[i]; continue; }
                out.points++;
                if (-pr[i].signed_gap > out.depth) { out.depth = -pr[i].signed_gap; out.pair = (int)pi; }
            }
            pts.resize(k);
        }
        pd.bvh.refit(mfaces, X_cur_.data());
    }
}

bool ContactContributor::hold_pairing(const Vec &u_nodes)
{
    if (tangents_ > PAIRING_UPDATES) return false;
    evaluate_active_state(u_nodes, nullptr);
    tangents_ = PAIRING_UPDATES + 1;
    return true;
}

void ContactContributor::pairing(Pairing &p) const
{
    p.tangents = tangents_;
    p.pts.clear();
    for (const auto &pd : pairs_) for (const auto &sp : pd.slave_pts) p.pts.push_back({sp.cur_mf, sp.rim_moves, sp.left_mf, sp.in_range, sp.holds_range, sp.between});
}

void ContactContributor::set_pairing(const Pairing &p)
{
    tangents_ = p.tangents;
    size_t k = 0;
    for (auto &pd : pairs_)
        for (auto &sp : pd.slave_pts) {
            sp.cur_mf = p.pts[k].face;
            sp.rim_moves = p.pts[k].moves;
            sp.left_mf = p.pts[k].left;
            sp.between = p.pts[k].between;
            sp.in_range = p.pts[k].in_range;
            sp.holds_range = p.pts[k++].holds_range;
        }
    cache_valid_ = false;
    forget_clips();
}

void ContactContributor::contact_sums(ContactSums &c) const
{
    for (const auto &ap : active_pts_) {
        if (!(ap.p > 0.0)) continue;
        c.active++;
        c.slip += ap.fric_slip;
        c.fn += ap.w0 * ap.p;
        if (ap.has_fric) for (int d = 0; d < 3; d++) c.ft[d] += ap.fric_tau_w[d];
    }
}

void ContactContributor::save_pairing(PairingSave &p) const
{
    p.tangents = tangents_;
    p.committed = committed_;
    p.pts.clear();
    for (const auto &pd : pairs_) for (const auto &sp : pd.slave_pts) p.pts.push_back({sp.cur_mf, sp.rim_moves, sp.left_mf, sp.in_range, sp.past_rim, sp.in_range_committed, sp.holds_range, sp.between, sp.past_range});
}

void ContactContributor::load_pairing(const PairingSave &p)
{
    size_t k = 0;
    for (auto &pd : pairs_)
        for (auto &sp : pd.slave_pts) {
            const PairingSave::Pt &r = p.pts[k++];
            sp.cur_mf = r.cur_mf;
            sp.rim_moves = r.rim_moves;
            sp.left_mf = r.left_mf;
            sp.between = r.between;
            sp.in_range = r.in_range;
            sp.past_rim = r.past_rim;
            sp.in_range_committed = r.in_range_committed;
            sp.holds_range = r.holds_range;
            sp.past_range = r.past_range;
        }
    tangents_ = p.tangents;
    committed_ = p.committed;
    cache_valid_ = false;
    forget_clips();
}

bool ContactContributor::PairData::differ(const std::vector<Clip> &a, const std::vector<Clip> &b)
{
    const auto one_way = [](const std::vector<Clip> &p, const std::vector<Clip> &q) {
        for (const Clip &c : p) {
            double area = 0.0;
            for (const Clip &d : q) if (d.mf == c.mf) area = d.area;
            if (std::fabs(c.area - area) > 0.5e-4) return true; // the face is 0.5
        }
        return false;
    };
    return one_way(a, b) || one_way(b, a);
}

void ContactContributor::forget_clips()
{
    for (auto &pd : pairs_) pd.clips_known = false;
}

void ContactContributor::reset_warm_contact_pairing()
{
    for (auto &pd : pairs_)
        for (auto &sp : pd.slave_pts) {
            sp.cur_mf = -1;
            sp.past_rim = sp.in_range_committed = false;
            sp.past_range = 0.0;
        }
    tangents_ = 0;
    committed_ = -1;
    cache_valid_ = false;
    forget_rim_moves();
}

void ContactContributor::commit()
{
    committed_ = tangents_; // the results of this increment still use its pairing
    for (auto &pd : pairs_) { // a pair that carries has touched; one that went past the place where it should have does not know it
        if (pd.touch_u.empty()) continue;
        double left = 0.0;
        for (size_t i = 0; i < pd.touch_u.size(); i++) left += (pd.touch_u[i] - cached_u_contact_[i]) * (pd.touch_u[i] - u_committed_contact_[i]);
        bool carries = false;
        for (const auto &ap : active_pts_) carries = carries || (&pairs_[(size_t)ap.pair_idx] == &pd && ap.p > 0.0);
        if (carries || !(left > 0.0)) pd.touch_u.clear();
    }
    u_committed_contact_ = cached_u_contact_;
    for (auto &pd : pairs_) for (auto &sp : pd.slave_pts) sp.in_range_committed = sp.in_range && sp.cur_mf >= 0;
    if (!any_friction_) return;
    for (size_t pi = 0; pi < pairs_.size(); pi++) {
        auto &pd = pairs_[pi];
        if (!pd.has_friction) continue;
        for (auto &sp : pd.slave_pts) sp.fric_committed = sp.fric_trial;
        FaceFric &ff = pd.face_fric_committed;
        if (ff.off.empty()) continue;
        std::fill(ff.off.begin(), ff.off.end(), 0);
        const auto counts = [&](const ActivePt &ap) { return ap.pair_idx == (int)pi && ap.has_fric && ap.w0 > 0.0; };
        for (const auto &ap : active_pts_) if (counts(ap)) ff.off[(size_t)ap.entity_idx + 1]++;
        for (size_t f = 1; f < ff.off.size(); f++) ff.off[f] += ff.off[f - 1];
        ff.pts.resize((size_t)ff.off.back());
        std::vector<int> next(ff.off.begin(), ff.off.end() - 1);
        for (const auto &ap : active_pts_)
            if (counts(ap)) ff.pts[(size_t)next[(size_t)ap.entity_idx]++] = {ap.xi_s, ap.eta_s, {ap.fric_tau_w[0] / ap.w0, ap.fric_tau_w[1] / ap.w0, ap.fric_tau_w[2] / ap.w0}};
    }
}

// The mean of the points of the face, weighted by 1 / distance^4: a point that has not moved starts from its own stress, and
// one that moves a little from almost its own. The nearest point alone would change from one Newton step to the next, and the
// force would jump with it. A mean is never larger than the largest stress it is made of.
bool ContactContributor::FaceFric::at(int face, double xi, double eta, double tau[3]) const
{
    if (face < 0 || (size_t)face + 1 >= off.size()) return false;
    double sum = 0.0, t[3] = {0.0, 0.0, 0.0};
    for (int k = off[(size_t)face]; k < off[(size_t)face + 1]; k++) {
        const Pt &p = pts[(size_t)k];
        const double dx = p.xi - xi, dy = p.eta - eta, d2 = dx * dx + dy * dy;
        if (d2 < 1e-24) {
            for (int d = 0; d < 3; d++) tau[d] = p.tau[d];
            return true;
        }
        const double w = 1.0 / (d2 * d2);
        sum += w;
        for (int d = 0; d < 3; d++) t[d] += w * p.tau[d];
    }
    if (!(sum > 0.0)) return false;
    for (int d = 0; d < 3; d++) tau[d] = t[d] / sum;
    return true;
}

void ContactContributor::rollback()
{
    tangents_ = 0;
    committed_ = -1;
    cache_valid_ = false;
    forget_rim_moves();
    if (!any_friction_) return;
    for (auto &pd : pairs_) {
        if (!pd.has_friction) continue;
        for (auto &sp : pd.slave_pts) sp.fric_trial = sp.fric_committed;
    }
}

double ContactContributor::max_penetration() const
{
    double mp = 0.0;
    for (const auto &ap : active_pts_) {
        if (ap.g < 0.0) mp = std::max(mp, -ap.g);
    }
    return mp;
}

double ContactContributor::total_normal_force() const
{
    double tot = 0.0;
    for (const auto &ap : active_pts_) tot += ap.w0 * ap.p;
    return tot;
}

} // namespace fs
