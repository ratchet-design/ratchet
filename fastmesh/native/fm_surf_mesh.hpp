// Surface mesh of a CAD model: points on the edges, every face on its own between them, one numbering at the end.
#pragma once

#include <array>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "fm_surf_cross.hpp"
#include "fm_surf_face.hpp"
#include "fm_surf_pool.hpp"
#include "fm_surf_tidy.hpp"

namespace fms {

// Parameters of the point of s nearest to p: closed form on the elementary surfaces, else Gauss-Newton from (u, v).
static inline bool invert(const Surface& s, V3 p, double& u, double& v, int* hint) {
    const V3 d = p - s.o;
    auto near_u = [&](double a, double& w) { w = a + 2 * PI * std::round((w - a) / (2 * PI)); };
    switch (s.type) {
    case S_PLANE: u = dot(d, s.x) / dot(s.x, s.x); v = dot(d, s.y) / dot(s.y, s.y); return true;
    case S_CYLINDER: near_u(std::atan2(dot(d, s.y), dot(d, s.x)), u); v = dot(d, s.z) / dot(s.z, s.z); return true;
    case S_CONE: {
        double l = norm(s.x), a = dot(d, s.x) / l, b = dot(d, s.y) / l, r = std::sqrt(a * a + b * b) / l, z = dot(d, s.z) / (l * l);
        v = (r - s.r1) * s.sa + z * s.ca;
        if (r > 0) near_u(std::atan2(b, a), u);
        return true;
    }
    case S_SPHERE: {
        double a = dot(d, s.x), b = dot(d, s.y), c = dot(d, s.z), r = std::sqrt(a * a + b * b);
        v = std::atan2(c, r);
        if (r > 1e-12 * std::fabs(c)) near_u(std::atan2(b, a), u);
        return true;
    }
    case S_TORUS: {
        double l = norm(s.x), a = dot(d, s.x) / l, b = dot(d, s.y) / l, c = dot(d, s.z) / l;
        if (s.r1 > s.r2) {  // a self-crossing torus has two sheets: iterate
            near_u(std::atan2(b, a), u);
            near_u(std::atan2(c, std::sqrt(a * a + b * b) - s.r1 * l), v);
            return true;
        }
    }
    }
    SurfPt q; s.eval(u, v, 1, q, hint);
    double best = norm2(p - q.p);
    for (int it = 0; it < 30; ++it) {
        V3 r = p - q.p;
        double E = dot(q.u, q.u), F = dot(q.u, q.v), G = dot(q.v, q.v), a = dot(r, q.u), b = dot(r, q.v), W = E * G - F * F, du, dv;
        if (W > 1e-14 * E * G && W > 0) { du = (a * G - b * F) / W; dv = (b * E - a * F) / W; }
        else { du = E > 0 ? a / E : 0; dv = 0; if (G > E) { du = 0; dv = b / G; } }
        if (std::sqrt(E * du * du + G * dv * dv) < 1e-12 * (1 + norm(p))) return true;
        bool ok = false;
        for (int k = 0; k < 6; ++k) {
            SurfPt w; s.eval(u + du, v + dv, 1, w, hint);
            double n = norm2(p - w.p);
            if (n < best) { u += du; v += dv; q = w; ok = best - n > 1e-14 * best; best = n; break; }
            du *= 0.4; dv *= 0.4;
        }
        if (!ok) return true;
    }
    return true;
}

struct Mesher {
    const Model& m;
    SizeField sf;
    double grow = 0.34;       // slope of the size along an edge
    int rounds = 5;     // of the optimisation
    double around = 4;  // least elements round a tube, as size along its seam
    explicit Mesher(const Model& M) : m(M) {}

    std::vector<int> rep;              // per CAD vertex: the first one on the same spot
    std::vector<char> gone;            // per edge: shorter than the tolerance of its ends
    std::vector<char> line;            // per edge: its curve is damaged, it runs straight from end to end
    struct Use { int f; EdgeUse u; };
    std::vector<std::vector<Use>> on;  // per edge: where it bounds a face
    struct EdgeMesh { std::vector<double> t; std::vector<int> node; };
    std::vector<EdgeMesh> em;
    std::vector<V3> np;                // nodes: position, dimension and number of the CAD entity
    std::vector<int> ndim, nid;
    std::vector<std::string> notes;

    // -- edges
    void edge_eval(int e, double t, int nd, V3* C, int* hint) const {
        const Edg& g = m.E[e];
        if (g.c && !line[e]) return g.c->eval(t, nd, C, hint);
        if (!line[e]) for (auto& w : on[e]) {  // the edge exists only in the parameters of its faces
            const Curve* pc = m.pcurve(w.f, w.u);
            if (!pc) continue;
            V3 q[3]; pc->eval(t, nd, q);
            SurfPt s; m.F[w.f].s->eval(q[0].x, q[0].y, nd, s);
            C[0] = s.p;
            if (nd >= 1) C[1] = q[1].x * s.u + q[1].y * s.v;
            if (nd >= 2) C[2] = q[2].x * s.u + q[2].y * s.v + (q[1].x * q[1].x) * s.uu + (2 * q[1].x * q[1].y) * s.uv + (q[1].y * q[1].y) * s.vv;
            return;
        }
        double w = g.b != g.a ? (t - g.a) / (g.b - g.a) : 0;  // nothing known: the straight line
        V3 a = m.V[g.v[0]].p, b = m.V[g.v[1]].p;
        C[0] = a + w * (b - a);
        if (nd >= 1) C[1] = (g.b != g.a ? 1 / (g.b - g.a) : 0) * (b - a);
        if (nd >= 2) C[2] = {0, 0, 0};
    }
    struct Samples { std::vector<double> t, s, h; double turn = 0; bool even = false, free = false; };  // even: constant speed; free: neither line nor conic arc

    double arc(int e, double a, double b, int* hint) const {  // length by three Gauss points
        static const double X[3] = {0.1127016653792583, 0.5, 0.8872983346207417}, W[3] = {5. / 18, 8. / 18, 5. / 18};
        double s = 0;
        for (int i = 0; i < 3; ++i) { V3 C[2]; edge_eval(e, a + X[i] * (b - a), 1, C, hint); s += W[i] * norm(C[1]); }
        return s * std::fabs(b - a);
    }
    void sample(int e, Samples& q) const {
        const Edg& g = m.E[e];
        const Curve* c = g.c && !line[e] ? &g.c->root() : nullptr;
        auto seam = [&](const Use& w) { int k = 0; for (auto& o : on[e]) k += o.f == w.f; return k > 1 && m.F[w.f].s->root().type != S_PLANE; };
        bool graded = sf.curv > 0 || sf.local();
        for (auto& w : on[e]) graded = graded || seam(w);
        q = Samples{};
        q.even = line[e] || (c && (c->type == C_LINE || c->type == C_CIRCLE));
        q.free = !q.even && !(c && c->type == C_ELLIPSE);
        std::vector<double> br{g.a}, in;
        if (c) g.c->breaks(g.a, g.b, in);
        br.insert(br.end(), in.begin(), in.end()); br.push_back(g.b);
        const int ns = (int)br.size() - 1;
        int k = q.even ? 1 : std::max(3, (12 + ns - 1) / ns);
        if (graded) k = std::max(k, (32 + ns - 1) / ns);
        int hint = -1;
        if (sf.local()) {
            double L = 0;
            for (int i = 0; i < ns; ++i) L += arc(e, br[i], br[i + 1], &hint);
            k = std::max(k, (int)std::min(1000.0, std::ceil(4 * L / sf.size)) / ns + 1);
        }
        q.t.assign(1, g.a); q.s.assign(1, 0.0); q.turn = 0;
        for (int i = 0; i < ns; ++i)
            for (int j = 1; j <= k; ++j) {
                double t = j == k ? br[i + 1] : br[i] + (br[i + 1] - br[i]) * j / k;
                q.s.push_back(q.s.back() + arc(e, q.t.back(), t, &hint));
                q.t.push_back(t);
            }
        const int n = (int)q.t.size();
        q.h.assign(n, sf.size);
        // curvature of the edge and of its faces, local sizes
        struct FaceK { const Surface* s; const Curve* pc; double k; int hint[2]; int ch; bool seam; };
        std::vector<FaceK> fk;
        for (auto& w : on[e]) {
            const Surface& s = m.F[w.f].s->root();
            const bool sm = seam(w);
            if (s.type == S_PLANE || !(sf.curv > 0 || sm)) continue;
            if (s.type == S_CYLINDER || s.type == S_SPHERE) { fk.push_back({&s, nullptr, 1 / (s.r1 * norm(s.x)), {-1, -1}, -1, sm}); continue; }
            const Curve* pc = m.pcurve(w.f, w.u);
            if (pc) fk.push_back({&s, pc, 0, {-1, -1}, -1, sm});
        }
        double kp = 0;
        for (int i = 0; i < n; ++i) {
            V3 C[3]; edge_eval(e, q.t[i], 2, C, &hint);
            double sp = norm(C[1]), kk = sp > 0 ? norm(cross(C[1], C[2])) / (sp * sp * sp) : 0;
            if (i) q.turn += 0.5 * (kk + kp) * (q.s[i] - q.s[i - 1]);
            kp = kk;
            if (!graded) continue;
            for (auto& f : fk) {
                double k = f.k;
                if (f.pc) { V3 a = f.pc->pos(q.t[i], &f.ch); k = kmax_at(*f.s, a.x, a.y, f.hint); }
                kk = std::max(kk, k);
                // a tube much thinner than the size would get needles from one end to the other
                if (f.seam && k * sf.size * around > 2 * PI) q.h[i] = std::min(q.h[i], std::max(2 * PI / (around * k), 0.05 * sf.size));
            }
            q.h[i] = std::min(q.h[i], sf.curvature(kk));
            if (sf.local()) q.h[i] = std::min(q.h[i], sf.at(C[0]));
        }
        if (c && c->type == C_CIRCLE) q.turn = std::fabs(g.b - g.a);
    }
    void place(int e, const Samples& q) {
        const Edg& g = m.E[e];
        const int n = (int)q.t.size();
        std::vector<double> I(n, 0.0);
        for (int i = 1; i < n; ++i) {
            double ds = q.s[i] - q.s[i - 1], a = q.h[i - 1], b = q.h[i];
            I[i] = I[i - 1] + (std::fabs(b - a) > 1e-6 * a ? ds * std::log(b / a) / (b - a) : 2 * ds / (a + b));
        }
        const bool closed = rep[g.v[0]] == rep[g.v[1]];
        double tot = I[n - 1];
        if (!(tot < 5e4 && q.turn < 5e4)) throw Bad("edge " + std::to_string(e + 1) + " needs more than 50000 points at this size");
        int N = (int)std::ceil(tot - 1e-4);
        const double per = q.free ? 4 : 6;  // segments per full turn; a full circle takes 7
        N = std::max(N, !q.free && closed && q.turn > 2 * PI - 1e-6 ? 7 : (int)std::ceil(per * q.turn / (2 * PI) - 1e-3));
        N = std::max(N, closed ? 3 : (q.free ? 2 : 1));
        EdgeMesh& E = em[e];
        E.t.assign(1, g.a); E.node.assign(1, rep[g.v[0]]);
        int hint = -1;
        for (int j = 1, i = 1; j < N; ++j) {
            double w = tot * j / N;
            while (i < n - 1 && I[i] < w) ++i;
            double a = q.h[i - 1], b = q.h[i], ds = q.s[i] - q.s[i - 1], dI = w - I[i - 1], x;
            if (std::fabs(b - a) > 1e-6 * a) { double r = (b - a) / ds; x = a * (std::exp(r * dI) - 1) / r; }
            else x = dI * 0.5 * (a + b);
            x = clampd(x, 0, ds);
            double t0 = q.t[i - 1], t1 = q.t[i], t = t0 + (t1 - t0) * (ds > 0 ? x / ds : 0.5);
            if (!q.even) for (int k = 0; k < 3; ++k) {
                V3 C[2]; edge_eval(e, t, 1, C, &hint);
                double sp = norm(C[1]), er = arc(e, t0, t, &hint) - x;
                if (!(sp > 0) || std::fabs(er) < 1e-9 * ds) break;
                double tn = t - (g.b > g.a ? 1 : -1) * er / sp;
                t = clampd(tn, std::min(t0, t1), std::max(t0, t1));
            }
            E.t.push_back(t);
            E.node.push_back(edge_node(e, t));
        }
        E.t.push_back(g.b); E.node.push_back(rep[g.v[1]]);
    }
    int edge_node(int e, double t) {
        V3 C[1]; edge_eval(e, t, 0, C, nullptr);
        np.push_back(C[0]); ndim.push_back(1); nid.push_back(e);
        return (int)np.size() - 1;
    }
    void same_spot() {
        const int nv = (int)m.V.size();
        rep.resize(nv);
        std::vector<int> o(nv), so(nv, -1);  // only within one solid
        for (size_t s = 0; s < m.shells.size(); ++s) for (auto& f : m.shells[s].faces) for (auto& w : m.F[f.f].wires) for (auto& u : w) for (int v : m.E[u.e].v)
            if (v >= 0 && so[v] < 0) so[v] = m.shells[s].solid >= 0 ? m.shells[s].solid : m.nsolid + (int)s;
        double tol = 0;
        for (int v = 0; v < nv; ++v) { rep[v] = o[v] = v; tol = std::max(tol, m.V[v].tol); }
        tol = std::min(tol, 1e-2 * sf.hmin);
        std::sort(o.begin(), o.end(), [&](int a, int b) { return m.V[a].p.x != m.V[b].p.x ? m.V[a].p.x < m.V[b].p.x : a < b; });
        for (int i = 0; i < nv; ++i) for (int j = i + 1; j < nv && m.V[o[j]].p.x - m.V[o[i]].p.x <= 2 * tol; ++j) {
            int a = o[i], b = o[j];
            if (so[a] != so[b] || dist(m.V[a].p, m.V[b].p) > std::min(m.V[a].tol + m.V[b].tol, 1e-2 * sf.hmin)) continue;
            while (rep[a] != a) a = rep[a];
            while (rep[b] != b) b = rep[b];
            rep[std::max(a, b)] = std::min(a, b);
        }
        for (int v = 0; v < nv; ++v) while (rep[v] != rep[rep[v]]) rep[v] = rep[rep[v]];
    }
    // Two edges with one piece each between the same nodes would become one: the more curved ones get a point.
    void twins() {
        std::map<std::pair<int, int>, std::vector<int>> at;
        for (int e = 0; e < (int)em.size(); ++e) {
            if (em[e].node.size() != 2 || m.E[e].degen || gone[e]) continue;
            int a = em[e].node[0], b = em[e].node[1];
            at[{std::min(a, b), std::max(a, b)}].push_back(e);
        }
        for (auto& w : at) {
            if (w.second.size() < 2) continue;
            int keep = w.second[0]; double least = 1e300;
            for (int e : w.second) { double c = chord_error(e, 0); if (c < least) { least = c; keep = e; } }
            for (int e : w.second) if (e != keep) split(e, 0);
        }
    }
    void edges() {
        const int ne = (int)m.E.size(), nv = (int)m.V.size();
        same_spot();
        on.assign(ne, {});
        for (int f = 0; f < (int)m.F.size(); ++f) for (auto& w : m.F[f].wires) for (auto& u : w) on[u.e].push_back({f, u});
        np.resize(nv); ndim.assign(nv, 0); nid.resize(nv);
        for (int v = 0; v < nv; ++v) { np[v] = m.V[v].p; nid[v] = v; }
        em.assign(ne, {}); gone.assign(ne, 0); line.assign(ne, 0);
        std::vector<Samples> S(ne);
        std::vector<double> hv(nv, sf.size);
        std::vector<int> act;
        for (int e = 0; e < ne; ++e) {
            const Edg& g = m.E[e];
            if (on[e].empty()) continue;
            if (g.v[0] < 0 || g.v[1] < 0) throw Bad("an edge has no end vertices");
            if (g.degen) { em[e].t = {g.a, g.b}; em[e].node = {rep[g.v[0]], rep[g.v[1]]}; continue; }
            sample(e, S[e]);
            if (!(S[e].s.back() < 1e7) || !(std::isfinite(S[e].turn))) { line[e] = 1; sample(e, S[e]); }
            if (rep[g.v[0]] == rep[g.v[1]] && S[e].s.back() <= 4 * std::min(m.V[g.v[0]].tol + m.V[g.v[1]].tol, 1e-2 * sf.hmin)) {
                gone[e] = 1; em[e].t = {g.a, g.b}; em[e].node = {rep[g.v[0]], rep[g.v[1]]}; continue;
            }
            act.push_back(e);
        }
        if (sf.curv > 0 || sf.local())
            for (int sweep = 0; sweep < 20; ++sweep) {
                bool more = false;
                for (int e : act) {
                    auto& q = S[e]; const int n = (int)q.h.size(); double &a = hv[rep[m.E[e].v[0]]], &b = hv[rep[m.E[e].v[1]]];
                    q.h[0] = std::min(q.h[0], a); q.h[n - 1] = std::min(q.h[n - 1], b);
                    for (int i = 1; i < n; ++i) q.h[i] = std::min(q.h[i], q.h[i - 1] + grow * (q.s[i] - q.s[i - 1]));
                    for (int i = n - 1; i > 0; --i) q.h[i - 1] = std::min(q.h[i - 1], q.h[i] + grow * (q.s[i] - q.s[i - 1]));
                    if (q.h[0] < a * (1 - 1e-6)) { a = q.h[0]; more = true; }
                    if (q.h[n - 1] < b * (1 - 1e-6)) { b = q.h[n - 1]; more = true; }
                }
                if (!more) break;
            }
        for (int e : act) {
            const size_t n = np.size();
            place(e, S[e]);
            bool bad = false;
            for (size_t v = n; v < np.size() && !bad; ++v) bad = !sane(np[v]);
            if (!bad) continue;
            np.resize(n); ndim.resize(n); nid.resize(n);
            line[e] = 1; sample(e, S[e]); place(e, S[e]);
        }
        for (int e = 0; e < ne; ++e) if (line[e]) notes.push_back("edge " + std::to_string(e + 1) + ": its curve is damaged, it runs straight between its ends");
        twins();
    }
    void split(int e, int k) {  // halve piece k
        EdgeMesh& E = em[e];
        double t = 0.5 * (E.t[k] + E.t[k + 1]);
        int nd = edge_node(e, t);
        E.t.insert(E.t.begin() + k + 1, t); E.node.insert(E.node.begin() + k + 1, nd);
    }

    // -- faces
    struct LoopPt { int node; V2 a; int e, k; };  // point, and the edge piece that starts there
    struct Side { EdgeUse u; const Curve* pc; int vs, ve; V2 s, e; };

    // Boundary of face f as closed loops in the parameters of the surface. False: M.note says why.
    bool loops(int f, bool project, std::vector<std::vector<LoopPt>>& L, FaceMesher& M) const {
        const Fac& F = m.F[f]; const Surface& S = F.s->root();
        const double Pu = S.period_u(), Pv = S.period_v();
        L.clear();
        for (auto& w : F.wires) {
            std::vector<Side> sd;
            for (auto& u : w) {
                if (u.ori > REV) continue;
                const Edg& g = m.E[u.e];
                if (gone[u.e]) continue;
                Side s; s.u = u; s.pc = project ? nullptr : m.pcurve(f, u);
                s.vs = rep[g.v[u.ori == REV]]; s.ve = rep[g.v[u.ori != REV]];
                if (s.pc) {
                    V3 a = s.pc->pos(g.a), b = s.pc->pos(g.b);
                    s.s = {a.x, a.y}; s.e = {b.x, b.y};
                    if (u.ori == REV) std::swap(s.s, s.e);
                } else if (g.degen) continue;
                else s.s = s.e = {0, 0};
                sd.push_back(s);
            }
            const int n = (int)sd.size();
            std::vector<char> used(n, 0);
            int left = n;
            for (int first = 0; left > 0; ++first) {
                while (used[first]) ++first;
                std::vector<int> ord; int cur = first;
                std::vector<V2> sh; V2 shift{0, 0};
                for (;;) {
                    ord.push_back(cur); sh.push_back(shift); used[cur] = 1; --left;
                    int best = -1; double bd = 1e300, bw = 1e300; V2 bs{0, 0};
                    for (int q = 1; q <= n; ++q) {
                        int j = (cur + q) % n;
                        const bool home = j == first;
                        if ((used[j] && !home) || sd[j].vs != sd[cur].ve) continue;
                        V2 s = home ? sh[0] : V2{0, 0};
                        double d = 0;
                        if (sd[j].pc && sd[cur].pc) {
                            V2 gap = (sd[cur].e + shift) - (sd[j].s + s);
                            if (!home && Pu > 0) { double k = Pu * std::round(gap.x / Pu); s.x += k; gap.x -= k; }
                            if (!home && Pv > 0) { double k = Pv * std::round(gap.y / Pv); s.y += k; gap.y -= k; }
                            d = norm(gap);
                        }
                        double w = d;
                        if (!home && (s.x != shift.x || s.y != shift.y)) w += 0.01 * (Pu + Pv);
                        if (sd[j].u.e == sd[cur].u.e && !home) w += 0.02 * (Pu + Pv + norm(sd[j].e - sd[j].s));
                        if (w < bw - 1e-9 * (1 + bw)) { bw = w; bd = d; best = j; bs = s; }
                    }
                    if (best < 0) { M.note = "the boundary of the face is open"; return false; }
                    if (best == first) {
                        if (sd[first].pc && sd[cur].pc && ((Pu > 0 && bd > 0.5 * Pu) || (Pv > 0 && bd > 0.5 * Pv))) { M.note = "the boundary runs around the surface without a seam"; return false; }
                        break;
                    }
                    cur = best; shift = bs;
                }
                std::vector<LoopPt> lp;
                const int k = (int)ord.size();
                for (int i = 0; i < k; ++i) {
                    const Side& s = sd[ord[i]]; const EdgeMesh& E = em[s.u.e];
                    const int ns = (int)E.t.size() - 1; const bool rev = s.u.ori == REV;
                    const Side& pr = sd[ord[(i + k - 1) % k]];
                    for (int j = 0; j < ns; ++j) {
                        int q = rev ? ns - j : j;
                        LoopPt x; x.node = E.node[q]; x.e = s.u.e; x.k = rev ? q - 1 : q; x.a = {0, 0};
                        if (s.pc) {
                            if (j == 0) x.a = pr.pc ? 0.5 * ((s.s + sh[i]) + (pr.e + sh[(i + k - 1) % k])) : s.s + sh[i];
                            else { V3 a = s.pc->pos(E.t[q]); x.a = V2{a.x, a.y} + sh[i]; }
                        }
                        lp.push_back(x);
                    }
                }
                if (project && S.type != S_PLANE) {  // parameters from the points, each from the one before
                    double u = 0, v = 0; int hint[2] = {-1, -1};
                    start(S, np[lp[0].node], u, v, hint);
                    for (auto& x : lp) { invert(S, np[x.node], u, v, hint); x.a = {u, v}; }
                }
                L.push_back(std::move(lp));
            }
        }
        if (L.empty()) { M.note = "the face has no boundary"; return false; }
        return true;
    }
    void start(const Surface& s, V3 p, double& u, double& v, int* hint) const {  // coarse search for a first guess
        if (s.type < S_EXTRUSION) return;
        double u0 = 0, u1 = 1, v0 = 0, v1 = 1;
        const Surface* b = &s; while (b->base) b = b->base.get();
        if (b->type == S_BSPLINE || b->type == S_BEZIER) { u0 = b->U[b->pu]; u1 = b->U[b->nu]; v0 = b->V[b->pv]; v1 = b->V[b->nv]; }
        else {
            const Curve& c = b->c->root(); double a0 = -1e2, a1 = 1e2;
            if (c.type == C_BSPLINE || c.type == C_BEZIER) { a0 = c.U[c.deg]; a1 = c.U[c.np]; }
            else if (c.type == C_CIRCLE || c.type == C_ELLIPSE) { a0 = 0; a1 = 2 * PI; }
            if (b->type == S_EXTRUSION) { u0 = a0; u1 = a1; v0 = -1e3; v1 = 1e3; } else { u0 = 0; u1 = 2 * PI; v0 = a0; v1 = a1; }
        }
        double best = 1e300; const int n = 24;
        for (int i = 0; i <= n; ++i) for (int j = 0; j <= n; ++j) {
            double a = u0 + (u1 - u0) * i / n, c = v0 + (v1 - v0) * j / n;
            SurfPt q; s.eval(a, c, 0, q, hint);
            double d = norm2(q.p - p);
            if (d < best) { best = d; u = a; v = c; }
        }
    }
    static double area(const std::vector<LoopPt>& L) {
        double a = 0;
        for (size_t i = 0, j = L.size() - 1; i < L.size(); j = i++) a += cross(L[j].a - L[0].a, L[i].a - L[0].a);
        return 0.5 * a;
    }

    enum Mode { M_BEST, M_RAW, M_PROJECT, M_FLAT, M_END };

    // Chart, chart vertices and boundary segments of face f.
    bool build(int f, int mode, FaceMesher& M) const {
        const Fac& F = m.F[f]; const Surface& S = F.s->root();
        std::vector<std::vector<LoopPt>> L;
        if (!loops(f, mode >= M_PROJECT, L, M)) return false;
        M.sf = &sf;
        Chart& c = M.ch; c = Chart{}; c.s = &S;
        // holes a period away from the outer loop
        const double Pu = S.period_u(), Pv = S.period_v();
        auto box = [](const std::vector<LoopPt>& l, V2& lo, V2& hi) {
            lo = {1e300, 1e300}; hi = {-1e300, -1e300};
            for (auto& x : l) { lo = {std::min(lo.x, x.a.x), std::min(lo.y, x.a.y)}; hi = {std::max(hi.x, x.a.x), std::max(hi.y, x.a.y)}; }
        };
        V2 lo{0, 0}, hi{0, 0};
        if (S.type != S_PLANE) {
            size_t out = 0; double big = -1;
            for (size_t i = 0; i < L.size(); ++i) { double a = std::fabs(area(L[i])); if (a > big) { big = a; out = i; } }
            box(L[out], lo, hi);
            for (size_t i = 0; i < L.size(); ++i) {
                if (i == out) continue;
                V2 a, b, s{0, 0}; box(L[i], a, b);
                double mx = 0.5 * (a.x + b.x), my = 0.5 * (a.y + b.y);
                if (Pu > 0) { while (mx + s.x < lo.x - 1e-9 * Pu) s.x += Pu; while (mx + s.x > hi.x + 1e-9 * Pu) s.x -= Pu; }
                if (Pv > 0) { while (my + s.y < lo.y - 1e-9 * Pv) s.y += Pv; while (my + s.y > hi.y + 1e-9 * Pv) s.y -= Pv; }
                if (s.x != 0 || s.y != 0) for (auto& x : L[i]) x.a = x.a + s;
            }
        }
        const double scale = norm(S.x);
        bool from3 = false;
        M.flat = false; M.uniform = false;
        if (mode == M_FLAT) return flat_chart(f, L, M);
        if (S.type == S_PLANE) {
            c.kind = K_RAW; c.su = norm(S.x); c.sv = norm(S.y); c.iso = true; M.flat = from3 = true;
        } else if (S.type == S_CYLINDER) {
            c.su = S.r1 * scale; c.sv = norm(S.z); c.iso = M.uniform = true;
        } else if (S.type == S_CONE && mode == M_BEST && std::fabs(S.sa) > 1e-4 && S.r1 + lo.y * S.sa > -1e-6 && S.r1 + hi.y * S.sa > -1e-6) {
            c.kind = K_CONE; c.as = std::fabs(S.sa); c.sg = S.sa > 0 ? 1 : -1; c.th0 = c.as * 0.5 * (lo.x + hi.x);
            c.iso = std::fabs(scale - 1) < 1e-12;
        } else if (S.type == S_SPHERE && mode == M_BEST && !(lo.y < -PI / 2 + 1e-6 && hi.y > PI / 2 - 1e-6) &&
                   (hi.x - lo.x < PI + 1e-6 || hi.y > PI / 2 - 1e-6 || lo.y < -PI / 2 + 1e-6)) {
            c.kind = K_STEREO; c.R = S.r1 * scale; from3 = M.uniform = true;
            double u = 0.5 * (lo.x + hi.x), v = 0.5 * (lo.y + hi.y);
            if (hi.x - lo.x > PI + 1e-6) v = hi.y > PI / 2 - 1e-6 ? PI / 2 : -PI / 2;
            SurfPt q; S.eval(u, v, 0, q);
            c.n = unit(q.p - S.o);
            V3 a = std::fabs(dot(c.n, unit(S.z))) < 0.9 ? S.z : S.x;
            c.e1 = unit(cross(a, c.n)); c.e2 = cross(c.n, c.e1);
            if (dot(cross(S.x, S.y), S.z) < 0) c.e2 = -1.0 * c.e2;
        } else {
            M.uniform = S.type == S_SPHERE;
            double su = 0, sv = 0; int n = 0;
            for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) {
                SurfPt q; S.eval(lo.x + (hi.x - lo.x) * (i + 0.5) / 5, lo.y + (hi.y - lo.y) * (j + 0.5) / 5, 1, q, c.hint);
                su += norm(q.u); sv += norm(q.v); ++n;
            }
            c.su = std::max(su / n, 1e-9); c.sv = std::max(sv / n, 1e-9);
        }
        return vertices(L, from3, M);
    }
    // Loops -> chart vertices (one per node and place) and segments.
    bool vertices(const std::vector<std::vector<LoopPt>>& L, bool from3, FaceMesher& M) const {
        M.q.clear(); M.id.clear(); M.h.clear(); M.p.clear(); M.seg.clear();
        std::unordered_map<int, std::array<int, 4>> at;
        std::vector<double> sum; std::vector<int> cnt;
        double ext = 0; V2 q0{0, 0}; bool any = false;
        double sa = 0;
        for (auto& l : L) {
            std::vector<int> id(l.size());
            for (size_t i = 0; i < l.size(); ++i) {
                V2 a = from3 ? M.ch.from3(np[l[i].node]) : M.ch.map(l[i].a.x, l[i].a.y);
                if (!std::isfinite(a.x) || !std::isfinite(a.y)) { M.note = "a boundary point has no place on the surface"; return false; }
                if (!any) { q0 = a; any = true; }
                ext = std::max(ext, norm(a - q0));
                double len = std::max(dist(np[l[i].node], np[l[(i + 1) % l.size()].node]), dist(np[l[i].node], np[l[(i + l.size() - 1) % l.size()].node]));
                double tol = std::max(1e-7 * ext, std::min(5e-3, 0.1 * len));
                auto r = at.emplace(l[i].node, std::array<int, 4>{-1, -1, -1, -1});
                int v = -1, k = 0;
                for (; k < 4 && r.first->second[k] >= 0; ++k) if (norm(M.q[r.first->second[k]] - a) <= tol) { v = r.first->second[k]; break; }
                if (v < 0) {
                    v = M.add_vertex(a, l[i].node, 0, np[l[i].node]); sum.push_back(0); cnt.push_back(0);
                    if (k < 4) r.first->second[k] = v;
                }
                id[i] = v;
            }
            for (size_t i = 0; i < l.size(); ++i) {
                int a = id[i], b = id[(i + 1) % l.size()];
                if (a == b) continue;
                M.seg.push_back({a, b, l[i].e, l[i].k});
                sa += cross(M.q[a] - q0, M.q[b] - q0);
                double d = dist(M.p[a], M.p[b]);
                if (M.id[a] == M.id[b] || d < tiny()) continue;
                sum[a] += d; sum[b] += d; ++cnt[a]; ++cnt[b];
            }
        }
        M.pole.assign(M.q.size(), 0);
        M.tiny = tiny(); M.dust.clear();
        for (auto& s : M.seg) {
            if (M.id[s.a] == M.id[s.b]) M.pole[s.a] = M.pole[s.b] = 1;
            else if (dist(M.p[s.a], M.p[s.b]) < M.tiny) { M.dust.resize(M.q.size(), 0); M.dust[s.a] = M.dust[s.b] = 1; }
        }
        for (size_t v = 0; v < sum.size(); ++v) M.h[v] = cnt[v] ? std::min(sum[v] / cnt[v], sf.size) : sf.size;
        if (!(sa > 0)) { M.note = "the boundary of the face runs the wrong way round"; M.turned = true; }
        return true;
    }
    // Last resort: the plane through the boundary; the face becomes flat between its edges.
    bool flat_chart(int f, const std::vector<std::vector<LoopPt>>& L, FaceMesher& M) const {
        V3 n{0, 0, 0}, c{0, 0, 0}; int k = 0;
        for (auto& l : L) for (size_t i = 0; i < l.size(); ++i) { c = c + np[l[i].node]; ++k; }
        c = (1.0 / k) * c;
        for (auto& l : L) for (size_t i = 0; i < l.size(); ++i) n = n + cross(np[l[i].node] - c, np[l[(i + 1) % l.size()].node] - c);
        if (!(norm(n) > 0)) { M.note = "the face has no area"; return false; }
        n = unit(n);
        auto P = std::make_shared<Surface>();
        P->type = S_PLANE; P->o = c;
        P->x = unit(cross(std::fabs(n.x) < 0.8 ? V3{1, 0, 0} : V3{0, 1, 0}, n)); P->y = cross(n, P->x); P->z = n;
        M.own = P; M.ch.s = P.get(); M.ch.kind = K_RAW; M.ch.su = M.ch.sv = 1; M.ch.iso = true; M.flat = true;
        return vertices(L, true, M);
    }

    struct MidPt { int a, b, e; V3 p; };  // midside node between two nodes; CAD edge or -1
    struct FaceOut { std::vector<int> tri, node; std::vector<V3> p; std::vector<double> h; std::vector<MidPt> mid; };  // node -1: a point of the face
    std::vector<FaceOut> fo;
    std::vector<int> fmode;

    // Triangulates the boundary, or says in M.bad which pieces are in the way (not when they stay as they are), or in M.note why not.
    bool prepare(int f, FaceMesher& M, int& mode, bool stay, std::string why = "") const {
        for (; mode < M_END; ++mode) {
            M = FaceMesher{};
            if (build(f, mode, M) && !(M.turned && mode == M_BEST)) {
                if (M.triangulate()) { if (mode == M_FLAT) M.note = "meshed flat between its edges" + (why.empty() ? "" : " (" + why + ")"); return true; }
                if (!M.bad.empty()) { if (!stay) return false; M.bad.clear(); M.note = "its edges cross each other"; }
            }
            if (!M.note.empty() && mode < M_FLAT && why.empty()) why = M.note;
        }
        M.note = why;
        return false;
    }
    double chord_error(int e, int k) const {
        const EdgeMesh& E = em[e];
        V3 C[1]; edge_eval(e, 0.5 * (E.t[k] + E.t[k + 1]), 0, C, nullptr);
        return dist(C[0], 0.5 * (np[E.node[k]] + np[E.node[k + 1]]));
    }
    std::vector<char> only;            // per face: mesh it (empty: all)
    void run() {
        const int nf = (int)m.F.size();
        edges(); around_all();
        std::vector<FaceMesher> fm(nf);
        fmode.assign(nf, 0);
        std::vector<int> todo; for (int f = 0; f < nf; ++f) if (only.empty() || only[f]) todo.push_back(f);
        std::vector<char> ok(nf, 0);
        // Where edges of a face cross, their pieces are halved. A face that asks for too much of that is broken: the edges
        // go back to their first division, for the sake of its neighbours, and it has to do with them.
        const std::vector<EdgeMesh> first = em; const size_t np0 = np.size();
        const std::vector<int> all = todo;
        std::vector<char> stay(nf, 0); std::vector<size_t> asked(nf, 0), whole(nf, 0);  // pieces to halve, pieces at the start
        for (int round = 0, most = 8; !todo.empty(); ++round) {
            std::vector<std::pair<int, int>> cut;
            Pool::get().each((int)todo.size(), [&](int i) { const int f = todo[i]; ok[f] = prepare(f, fm[f], fmode[f], stay[f]); });
            bool back = false;
            for (int f : todo) {
                if (ok[f] || fm[f].bad.empty()) continue;
                asked[f] += fm[f].bad.size();
                if (!whole[f]) whole[f] = fm[f].seg.size();
                if (round >= most || asked[f] > 40 + 2 * whole[f]) stay[f] = back = true;
            }
            if (back) {
                em = first; np.resize(np0); ndim.resize(np0); nid.resize(np0);
                todo = all; round = -1; most /= 2;
                std::fill(asked.begin(), asked.end(), 0); std::fill(fmode.begin(), fmode.end(), 0);
                continue;
            }
            for (int f : todo) {
                if (ok[f] || fm[f].bad.empty()) continue;
                // the pieces that leave their curve the most give way
                double worst = 0; std::vector<double> er;
                for (auto& b : fm[f].bad) { er.push_back(m.E[b.e].degen ? 0 : chord_error(b.e, b.k)); worst = std::max(worst, er.back()); }
                for (size_t i = 0; i < er.size(); ++i) if (er[i] >= 0.2 * worst && !m.E[fm[f].bad[i].e].degen) cut.push_back({fm[f].bad[i].e, fm[f].bad[i].k});
            }
            std::sort(cut.begin(), cut.end()); cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
            std::vector<char> again(nf, 0);
            for (size_t i = cut.size(); i-- > 0;) { split(cut[i].first, cut[i].second); for (auto& u : on[cut[i].first]) again[u.f] = 1; }
            todo.clear();
            for (int f = 0; f < nf; ++f) if (again[f] && (only.empty() || only[f])) { todo.push_back(f); fmode[f] = 0; }
        }
        fo.assign(nf, {});
        std::vector<std::pair<double, int>> big;  // the faces with the most triangles to come go first
        for (int f = 0; f < nf; ++f) if (ok[f]) big.push_back({-work(fm[f]), f});
        std::sort(big.begin(), big.end());
        around_all();
        Pool::get().each((int)big.size(), [&](int i) { const int f = big[i].second; ok[f] = finish(f, fm[f]); fm[f].count(1); });
        if (budget.spent()) return;
        for (int f : all) {
            FaceMesher& M = fm[f];
            if (!ok[f]) { M.note = (patch(f) ? "closed with triangles from edge to edge (" : "left open (") + M.note + ")"; }
            if (!M.note.empty()) notes.push_back("face " + std::to_string(f + 1) + ": " + M.note);
            if (!ok[f]) M = FaceMesher{};
        }
        settle(fm);
        Pool::get().each((int)big.size(), [&](int i) { const int f = big[i].second; if (ok[f]) emit(f, fm[f]); fm[f] = FaceMesher{}; });
        merge();
    }
    // An edge between two boundary points may exist in two faces, or twice in one face with a seam: it gets a point in each.
    void settle(std::vector<FaceMesher>& fm) const {
        struct Ed { int64_t k; int f, a, b; bool operator<(const Ed& o) const { return k != o.k ? k < o.k : (f != o.f ? f < o.f : (a != o.a ? a < o.a : b < o.b)); } };
        std::vector<Ed> l;
        const int64_t big = (int64_t)1 << 31;
        for (size_t e = 0; e < em.size(); ++e) if (!m.E[e].degen && !gone[e]) for (size_t k = 0; k + 1 < em[e].node.size(); ++k) {
            int a = em[e].node[k], b = em[e].node[k + 1];
            l.push_back({std::min(a, b) * big + std::max(a, b), -1, (int)e, (int)k});
        }
        for (auto& o : fo) for (auto& w : o.mid) l.push_back({std::min(o.node[w.a], o.node[w.b]) * big + std::max(o.node[w.a], o.node[w.b]), -1, 0, 0});  // patches
        std::vector<int> cut;
        auto same = [](const std::vector<Ed>& w, size_t i) { return (i && w[i].k == w[i - 1].k) || (i + 1 < w.size() && w[i].k == w[i + 1].k); };
        for (int f = 0; f < (int)fm.size(); ++f) {
            FaceMesher& M = fm[f];
            std::unordered_map<int, int> cnt; for (int v = 0; v < M.nbnd; ++v) ++cnt[M.id[v]];
            std::vector<Ed> in;
            for (int t = 0; t < (int)M.T.size(); ++t) {
                const Tri& A = M.T[t];
                if (A.del) continue;
                for (int i = 0; i < 3; ++i) {
                    if (A.n[i] < t || ((A.c >> i) & 1)) continue;
                    int a = A.v[FaceMesher::nx(i)], b = A.v[FaceMesher::pv(i)];
                    if (a > b) std::swap(a, b);
                    if (M.id[a] >= 0 && M.id[b] >= 0) { int x = M.id[a], y = M.id[b]; l.push_back({std::min(x, y) * big + std::max(x, y), f, a, b}); }
                    else if (M.id[a] >= 0 && cnt[M.id[a]] > 1) in.push_back({M.id[a] * big + b, f, a, b});
                }
            }
            std::sort(in.begin(), in.end());
            for (size_t i = 0; i < in.size(); ++i) if (same(in, i) && halve(M, in[i].a, in[i].b)) cut.push_back(f);
        }
        std::sort(l.begin(), l.end());
        for (size_t i = 0; i < l.size(); ++i) if (l[i].f >= 0 && same(l, i) && halve(fm[l[i].f], l[i].a, l[i].b)) cut.push_back(l[i].f);
        std::sort(cut.begin(), cut.end()); cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
        Pool::get().each((int)cut.size(), [&](int i) { fm[cut[i]].settled = true; fm[cut[i]].optimize(3); });
    }
    static bool halve(FaceMesher& M, int a, int b) {
        int t, i;
        if (!M.find_edge(a, b, t, i) || M.T[t].n[i] < 0) return false;
        M.legal = false;
        bool r = M.split_edge(t, i);
        M.legal = true;
        return r;
    }
    static double area(const FaceMesher& M) {
        double A = 0;
        for (auto& t : M.T) A += 0.5 * norm(cross(M.p[t.v[1]] - M.p[t.v[0]], M.p[t.v[2]] - M.p[t.v[0]]));
        return A;
    }
    static double work(const FaceMesher& M) {  // about how many triangles the face gets
        double s = 0;
        for (double h : M.h) s += 1 / (h * h);
        return (double)M.T.size() + area(M) * s / (double)std::max<size_t>(1, M.h.size());
    }
    V3 mid{0, 0, 0}; double far2 = 0, diag = 0;  // no point of the part is farther than far2 (squared) from mid
    void around_all() {
        V3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (auto& E : em) for (int v : E.node) {
            const V3 p = np[v];
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)}; hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        mid = 0.5 * (lo + hi); diag = dist(lo, hi); far2 = 9 * diag * diag;
    }
    FaceMesher::Budget budget;  // spent: there is no mesh
    // Inner points of face f. False: no usable mesh, M.note says why.
    bool finish(int f, FaceMesher& M) {
        for (int mode = M_BEST;; mode = M_FLAT) {
            M.mid = mid; M.far2 = far2; M.budget = &budget;
            fill(M);
            if (!M.away) return true;
            M.note = "its surface runs far away from the part";
            int flat = M_FLAT;
            if (mode == M_FLAT || !prepare(f, M, flat, true, M.note)) return false;
        }
    }
    void fill(FaceMesher& M) {
        double hm = 1e300; const double A = area(M);
        for (double h : M.h) hm = std::min(hm, h);
        if (sf.curv > 0 || sf.local()) hm = std::min(hm, sf.least());
        size_t cap = (size_t)std::min(5e6, 30.0 * (double)M.q.size() + 40 * A / (hm * hm) + 1000);
        M.refine(cap);
        if (M.away || budget.spent()) return;
        M.drop_folded();
        M.optimize(rounds);
    }
    // Last resort for a face without any chart: its boundary is triangulated in space, without inner points, so that the squared
    // lengths of all inner edges add up to the least (dynamic programming as in Barequet & Sharir 1995); holes hang on a bridge.
    bool patch(int f) {
        std::vector<std::vector<LoopPt>> L; FaceMesher M;
        if (!loops(f, true, L, M)) return false;
        std::vector<int> v; for (auto& x : L[0]) v.push_back(x.node);
        for (std::vector<char> in(L.size(), 0); (size_t)std::count(in.begin(), in.end(), 1) + 1 < L.size();) {
            double best = 1e300; size_t bl = 0, bi = 0, bj = 0;
            for (size_t l = 1; l < L.size(); ++l) if (!in[l]) for (size_t i = 0; i < v.size(); ++i) for (size_t j = 0; j < L[l].size(); ++j) {
                double d = norm2(np[v[i]] - np[L[l][j].node]);
                if (d < best) { best = d; bl = l; bi = i; bj = j; }
            }
            if (!bl) return false;
            std::vector<int> w; const auto& l = L[bl];
            for (size_t j = 0; j <= l.size(); ++j) w.push_back(l[(bj + j) % l.size()].node);
            w.push_back(v[bi]);
            v.insert(v.begin() + bi + 1, w.begin(), w.end());
            in[bl] = 1;
        }
        const int64_t big = (int64_t)1 << 31;
        if (taken.empty()) for (auto& E : em) for (size_t k = 0; k + 1 < E.node.size(); ++k) taken.insert(std::min(E.node[k], E.node[k + 1]) * big + std::max(E.node[k], E.node[k + 1]));
        auto cost = [&](int a, int b) { return a == b || taken.count(std::min(a, b) * big + std::max(a, b)) ? 1e30 : norm2(np[a] - np[b]); };
        FaceOut& o = fo[f]; o = FaceOut{};
        std::unordered_map<int, int> at;
        auto no = [&](int a) { auto r = at.emplace(a, (int)o.node.size()); if (r.second) { o.node.push_back(a); o.p.push_back(np[a]); o.h.push_back(sf.size); } return r.first->second; };
        auto put = [&](int a, int b, int c) { for (int x : {a, b, c}) o.tri.push_back(no(x)); };
        auto inner = [&](int a, int b) { if (a != b) { o.mid.push_back({no(a), no(b), -1, 0.5 * (np[a] + np[b])}); taken.insert(std::min(a, b) * big + std::max(a, b)); } };
        if (v.size() > 600) {  // too many for the table: ears with the shortest base go first
            const int n = (int)v.size(); int left = n;
            std::vector<int> nx(n), pv(n); std::vector<double> d(n);
            std::set<std::pair<double, int>> s;  // base length, tip
            auto ear = [&](int i) { s.erase({d[i], i}); d[i] = cost(v[pv[i]], v[nx[i]]); s.insert({d[i], i}); };
            for (int i = 0; i < n; ++i) { nx[i] = (i + 1) % n; pv[i] = (i + n - 1) % n; }
            for (int i = 0; i < n; ++i) ear(i);
            while (left > 600) {
                const int i = s.begin()->second, a = pv[i], c = nx[i];
                s.erase(s.begin()); --left;
                put(v[a], v[i], v[c]); inner(v[a], v[c]);
                nx[a] = c; pv[c] = a; d[i] = -1;
                ear(a); ear(c);
            }
            std::vector<int> w;
            for (int i = 0; i < n; ++i) if (d[i] >= 0) w.push_back(v[i]);
            v = w;
        }
        const int n = (int)v.size();
        if (n < 3) return !o.tri.empty();
        std::vector<double> C((size_t)n * n, 0); std::vector<int> K((size_t)n * n, -1);
        for (int d = 2; d < n; ++d) for (int i = 0; i + d < n; ++i) {
            const int j = i + d; double best = 1e300; int bk = i + 1;
            for (int k = i + 1; k < j; ++k) { double c = C[(size_t)i * n + k] + C[(size_t)k * n + j]; if (c < best) { best = c; bk = k; } }
            C[(size_t)i * n + j] = best + (d < n - 1 ? cost(v[i], v[j]) : 0); K[(size_t)i * n + j] = bk;
        }
        std::vector<std::pair<int, int>> st{{0, n - 1}};
        while (!st.empty()) {
            const int i = st.back().first, j = st.back().second; st.pop_back();
            if (j - i < 2) continue;
            const int k = K[(size_t)i * n + j];
            put(v[i], v[k], v[j]);
            if (k - i > 1) inner(v[i], v[k]);
            if (j - k > 1) inner(v[k], v[j]);
            st.push_back({i, k}); st.push_back({k, j});
        }
        return true;
    }
    std::unordered_set<int64_t> taken;  // node pairs that have an edge already, once a face is patched
    V3 edge_mid(int e, int k) const {  // on the curve, equally far from both ends of piece k
        const EdgeMesh& E = em[e]; const Edg& g = m.E[e];
        const V3 A = np[E.node[k]], B = np[E.node[k + 1]];
        const int type = g.c ? g.c->root().type : -1;
        if (type == C_LINE || line[e]) return 0.5 * (A + B);
        double w = 0.5; V3 C[1]; int hint = -1;
        for (int i = 0; i < 12; ++i) {
            edge_eval(e, E.t[k] + w * (E.t[k + 1] - E.t[k]), 0, C, &hint);
            double la = dist(C[0], A), lb = dist(C[0], B), d = la + lb > 0 ? 0.5 * (lb - la) / (la + lb) : 0;
            if (type == C_CIRCLE || std::fabs(d) < 1e-7) break;
            w = clampd(w + d, 0.1, 0.9);
        }
        return C[0];
    }
    void emit(int f, FaceMesher& M) {
        FaceOut& o = fo[f];
        std::vector<int> nw(M.q.size(), -1);
        for (auto& t : M.T) {
            if (t.del) continue;
            for (int i = 0; i < 3; ++i) {
                int v = t.v[i];
                if (nw[v] < 0) { nw[v] = (int)o.node.size(); o.node.push_back(M.id[v]); o.p.push_back(M.p[v]); o.h.push_back(M.h[v]); }
                o.tri.push_back(nw[v]);
            }
        }
        for (int t = 0; t < (int)M.T.size(); ++t) {
            const Tri& A = M.T[t];
            if (A.del) continue;
            for (int i = 0; i < 3; ++i) {
                if (((A.c >> i) & 1) || A.n[i] < t) continue;
                int a = A.v[FaceMesher::nx(i)], b = A.v[FaceMesher::pv(i)];
                o.mid.push_back({nw[a], nw[b], -1, M.midside(a, b)});
            }
        }
    }

    double tiny() const { return std::min({0.02 * sf.size, 0.4 * sf.hmin, 0.002 * diag}); }  // details up to here may vanish, mm

    // -- one numbering: CAD vertices, edge points in edge order, face points in face order
    std::vector<V3> P; std::vector<double> H;
    std::vector<int> T, TF, dim, ent;       // triangles along the natural side of their face, face, node dimension and entity
    std::vector<MidPt> mids;                // one per edge of the mesh, a < b, in that order
    void merge() {
        std::vector<int> nw(np.size(), -1);
        auto add = [&](V3 p, int d, int e, double h) { P.push_back(p); dim.push_back(d); ent.push_back(e); H.push_back(h); return (int)P.size() - 1; };
        for (int v = 0; v < (int)m.V.size(); ++v) nw[v] = -2;
        for (size_t e = 0; e < em.size(); ++e) if (!on[e].empty() && !gone[e]) { nw[em[e].node.front()] = -1; nw[em[e].node.back()] = -1; }
        for (int v = 0; v < (int)m.V.size(); ++v) if (nw[v] == -1) nw[v] = add(np[v], 0, v, sf.size);
        for (size_t e = 0; e < em.size(); ++e) for (size_t i = 1; i + 1 < em[e].node.size(); ++i) nw[em[e].node[i]] = add(np[em[e].node[i]], 1, (int)e, sf.size);
        std::vector<MidPt> ml;
        std::vector<Box> box(fo.size());  // per face: around all its nodes
        for (size_t e = 0; e < em.size(); ++e) if (!on[e].empty() && !gone[e] && !m.E[e].degen)
            for (size_t k = 0; k + 1 < em[e].node.size(); ++k) {
                ml.push_back({nw[em[e].node[k]], nw[em[e].node[k + 1]], (int)e, edge_mid((int)e, (int)k)});
                for (auto& u : on[e]) box[u.f].add(ml.back().p);
            }
        for (size_t f = 0; f < fo.size(); ++f) {
            FaceOut& o = fo[f];
            std::vector<int> g(o.node.size());
            for (size_t i = 0; i < g.size(); ++i) g[i] = o.node[i] >= 0 ? nw[o.node[i]] : add(o.p[i], 2, (int)f, o.h[i]);
            for (size_t t = 0; t + 2 < o.tri.size(); t += 3) {
                int a = g[o.tri[t]], b = g[o.tri[t + 1]], c = g[o.tri[t + 2]];
                if (a == b || b == c || c == a) continue;
                T.push_back(a); T.push_back(b); T.push_back(c); TF.push_back((int)f);
                for (int v : {a, b, c}) box[f].add(P[v]);
            }
            for (auto& w : o.mid) { ml.push_back({g[w.a], g[w.b], -1, w.p}); box[f].add(w.p); }
            o = FaceOut{};
        }
        const double slack = 5e-4 * sf.size;  // half of what the app allows a node of a face to lie outside the box of the face
        Tidy td(P, T, TF, dim, tiny(), box, slack); td.run();
        std::vector<int> no(P.size(), -1);
        for (int v : T) no[v] = 0;
        int k = 0;
        for (size_t v = 0; v < P.size(); ++v) if (no[v] == 0) { P[k] = P[v]; dim[k] = dim[v]; ent[k] = ent[v]; no[v] = k++; }
        P.resize(k); dim.resize(k); ent.resize(k); H.resize(k);
        for (int& v : T) v = no[v];
        midsides(ml, td.to, no, box, slack);
        // size at a node: mean length of its edges
        std::vector<double> s(P.size(), 0); std::vector<int> n(P.size(), 0);
        for (size_t t = 0; t < T.size(); t += 3) for (int i = 0; i < 3; ++i) {
            int a = T[t + i], b = T[t + (i + 1) % 3]; double d = dist(P[a], P[b]);
            s[a] += d; s[b] += d; ++n[a]; ++n[b];
        }
        for (size_t i = 0; i < P.size(); ++i) if (n[i]) H[i] = s[i] / n[i];
    }
    // A note for every solid whose triangles leave an edge open: with one sign per direction, hashes of a closed surface add up to 0.
    void check_closed() {
        std::vector<std::vector<std::pair<int, int>>> of(m.F.size());  // solid, sign
        for (auto& s : m.shells) if (s.solid >= 0) for (auto& f : s.faces) if (f.ori <= REV) of[f.f].push_back({s.solid, f.ori == REV ? -1 : 1});
        std::vector<uint64_t> sum(m.nsolid, 0);
        std::vector<char> any(m.nsolid, 0);
        for (int f : TF) for (auto& s : of[f]) any[s.first] = 1;
        for (int s = 0; s < m.nsolid; ++s) if (!any[s]) notes.push_back("solid " + std::to_string(s + 1) + " has no triangles");
        auto each = [&](auto fn) {
            for (size_t t = 0; t < TF.size(); ++t) for (auto& s : of[TF[t]]) for (int i = 0; i < 3; ++i) {
                int a = T[3 * t + i], b = T[3 * t + (i + 1) % 3];
                fn(s.first, std::min(a, b), std::max(a, b), (a < b) == (s.second > 0) ? 1 : -1);
            }
        };
        each([&](int s, int a, int b, int sg) {
            uint64_t x = ((uint64_t)a << 32 | (uint32_t)b) + 0x9e3779b97f4a7c15ull;  // splitmix64
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; x ^= x >> 31;
            sum[s] += sg > 0 ? x : 0 - x;
        });
        for (int s = 0; s < m.nsolid; ++s) {
            if (!sum[s]) continue;
            std::map<std::pair<int, int>, int> net;
            each([&](int o, int a, int b, int sg) { if (o == s) net[{a, b}] += sg; });
            int n = 0; V3 at{0, 0, 0};
            for (auto& e : net) if (e.second && !n++) at = 0.5 * (P[e.first.first] + P[e.first.second]);
            char w[160];
            std::snprintf(w, sizeof w, "the surface of solid %d is open along %d element edges, the first near x %.4g, y %.4g, z %.4g", s + 1, n, at.x, at.y, at.z);
            notes.push_back(w);
        }
    }
    // Triangles of one solid that cut or touch each other.
    std::vector<Crossing> crossings() {
        std::vector<std::vector<int>> of(m.F.size());
        for (size_t s = 0; s < m.shells.size(); ++s) for (auto& f : m.shells[s].faces) of[f.f].push_back(m.shells[s].solid >= 0 ? m.shells[s].solid : m.nsolid + (int)s);
        CrossFinder C(P, T);
        auto r = C.find(TF, (int)m.F.size(), [&](int f, int g) {
            for (int a : of[f]) for (int b : of[g]) if (a == b) return true;
            return false;
        }, [&](int f) { return m.F[f].s->root().type == S_PLANE; });
        for (auto& d : C.dense) notes.push_back("faces " + std::to_string(d.first + 1) + " and " + std::to_string(d.second + 1) + ": too many triangles on one spot, not all of them checked for cuts");
        return r;
    }
    // Midside nodes of all edges of the final triangles: ml as made edge by edge and face by face, to and no lead to the final nodes.
    void midsides(std::vector<MidPt>& ml, const std::vector<int>& to, const std::vector<int>& no, const std::vector<Box>& box, double slack) {
        const int n = (int)P.size();
        std::vector<int> at(n + 1, 0), wa(n + 1, 0);
        size_t k = 0;
        for (auto& w : ml) {  // edges that became others keep their point
            int a = no[to[w.a]], b = no[to[w.b]];
            if (a < 0 || b < 0 || a == b) continue;
            ml[k++] = {std::min(a, b), std::max(a, b), w.e, w.p};
        }
        ml.resize(k);
        for (auto& w : ml) ++wa[w.a + 1];
        for (int i = 0; i < n; ++i) wa[i + 1] += wa[i];
        std::vector<int> wl(ml.size()), pos(wa.begin(), wa.end() - 1);
        for (size_t i = 0; i < ml.size(); ++i) wl[pos[ml[i].a]++] = (int)i;
        for (size_t t = 0; t < T.size(); t += 3) for (int i = 0; i < 3; ++i) ++at[std::min(T[t + i], T[t + (i + 1) % 3]) + 1];
        for (int i = 0; i < n; ++i) at[i + 1] += at[i];
        std::vector<std::pair<int, int>> l(T.size());  // other end, triangle
        pos.assign(at.begin(), at.end() - 1);
        for (size_t t = 0; t < T.size(); t += 3) for (int i = 0; i < 3; ++i) {
            int a = T[t + i], b = T[t + (i + 1) % 3];
            l[pos[std::min(a, b)]++] = {std::max(a, b), (int)(t / 3)};
        }
        mids.clear();
        for (int a = 0; a < n; ++a) {
            std::sort(l.begin() + at[a], l.begin() + at[a + 1]);
            for (int j = at[a]; j < at[a + 1]; ++j) {
                const int b = l[j].first;
                if (j > at[a] && l[j - 1].first == b) continue;
                const V3 c = 0.5 * (P[a] + P[b]);
                const MidPt* best = nullptr; double bd = 0;
                for (int i = wa[a]; i < wa[a + 1]; ++i) {
                    const MidPt& w = ml[wl[i]];
                    if (w.b != b) continue;
                    double d = norm2(w.p - c);
                    if (!best || (best->e < 0 && w.e >= 0) || ((best->e < 0) == (w.e < 0) && d < bd)) { best = &w; bd = d; }
                }
                MidPt r{a, b, -1, c};
                if (best) r = *best;
                else {
                    const Surface& s = m.F[TF[l[j].second]].s->root();
                    if (s.type != S_PLANE) {
                        double u = 0, v = 0; int hint[2] = {-1, -1}; SurfPt q;
                        start(s, c, u, v, hint); invert(s, c, u, v, hint); s.eval(u, v, 0, q, hint);
                        r.p = q.p;
                    }
                }
                bool out = norm2(r.p - c) > 0.16 * dist(P[a], P[b]) * dist(P[a], P[b]);
                for (int i = j; i < at[a + 1] && l[i].first == b; ++i) out = out || !box[TF[l[i].second]].holds(r.p, slack);
                if (out) r.p = c;
                mids.push_back(r);
            }
        }
    }
};

}  // namespace fms
