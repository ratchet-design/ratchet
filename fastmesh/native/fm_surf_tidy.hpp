// Details far below the wanted size leave the finished surface: needles collapse, caps give their long edge away.
// Works across CAD edges, so slivers between two CAD vertices or edges a few micrometres apart go too.
// A step is taken only when the worst triangle around it gets better and no two walls of the part touch or fold.
// Every CAD face stays: it keeps nine tenths of its area at least, and no node joins a face from outside the box around that face.
// Edge collapse and its link condition: Dey, Edelsbrunner, Guha, Nekhayev, Publ. Inst. Math. 66 (1999) 23-45.
#pragma once

#include <unordered_map>

#include "fm_surf_geom.hpp"

namespace fms {

struct Box {
    V3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    void add(V3 p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    bool holds(V3 p, double tol) const {
        return p.x >= lo.x - tol && p.y >= lo.y - tol && p.z >= lo.z - tol && p.x <= hi.x + tol && p.y <= hi.y + tol && p.z <= hi.z + tol;
    }
};

struct Tidy {
    std::vector<V3>& P; std::vector<int>& T; const std::vector<int>& dim;
    std::vector<int>& TF;
    double small;                       // edges and heights up to here may vanish, mm
    const std::vector<Box>& box;        // per CAD face: around its nodes as they were made
    double slack;                       // a node may join a face from this far outside its box, mm
    std::vector<int> to;                // per node: itself, or the one it went into

    Tidy(std::vector<V3>& p, std::vector<int>& t, std::vector<int>& tf, const std::vector<int>& d, double s, const std::vector<Box>& b, double sl) : P(p), T(t), dim(d), TF(tf), small(s), box(b), slack(sl) {}

    std::vector<int> at, lst; std::vector<char> del; std::vector<double> rad;
    std::unordered_map<int, std::vector<int>> now;   // rings that changed
    std::vector<double> full, left;                  // area of every CAD face: at the start, now

    typedef std::vector<std::pair<int, double>> Change;  // face, area it gains
    static void gain(Change& c, int f, double a) {
        for (auto& w : c) if (w.first == f) { w.second += a; return; }
        c.push_back({f, a});
    }
    bool stays(const Change& c) const {
        for (auto& w : c) if (w.second < 0 && !(left[w.first] + w.second > 0.9 * full[w.first])) return false;
        return true;
    }
    static double area(V3 a, V3 b, V3 c) { return 0.5 * norm(cross(b - a, c - a)); }
    double area(int t) const { return area(P[T[3 * t]], P[T[3 * t + 1]], P[T[3 * t + 2]]); }

    static double quality(V3 a, V3 b, V3 c) {  // 1 for the equilateral triangle, 0 for a flat one
        double l = norm2(b - a) + norm2(c - b) + norm2(a - c);
        return l > 0 ? 2 * std::sqrt(3.0) * norm(cross(b - a, c - a)) / l : 0;
    }
    double quality(int t) const { return quality(P[T[3 * t]], P[T[3 * t + 1]], P[T[3 * t + 2]]); }
    static double height(V3 a, V3 b, V3 c) {
        double l = std::sqrt(std::max({norm2(b - a), norm2(c - b), norm2(a - c)}));
        return l > 0 ? norm(cross(b - a, c - a)) / l : 0;
    }
    void ring(int v, std::vector<int>& r) const {
        r.clear();
        auto w = now.find(v);
        if (w != now.end()) { for (int t : w->second) if (!del[t]) r.push_back(t); return; }
        for (int i = at[v]; i < at[v + 1]; ++i) if (!del[lst[i]]) r.push_back(lst[i]);
    }
    bool has(int t, int v) const { return T[3 * t] == v || T[3 * t + 1] == v || T[3 * t + 2] == v; }

    // Two walls at v closer than 15 degrees: neighbours folded onto each other, or a direction inside one triangle that lies
    // over another one. Slivers do not count.
    struct Fan { V3 e1, e2, n; int a, b; };
    bool pinched(int v, const std::vector<std::array<int, 3>>& tr) const {
        std::vector<Fan> f;
        for (auto& t : tr) {
            int i = t[0] == v ? 0 : t[1] == v ? 1 : 2;
            V3 a = P[t[i]], b = P[t[(i + 1) % 3]], c = P[t[(i + 2) % 3]];
            if (height(a, b, c) <= small) continue;
            f.push_back({unit(b - a), unit(c - a), unit(cross(b - a, c - a)), t[(i + 1) % 3], t[(i + 2) % 3]});
        }
        for (size_t i = 0; i < f.size(); ++i) for (size_t j = 0; j < f.size(); ++j) {
            if (i == j) continue;
            if (f[i].b == f[j].a || f[i].a == f[j].b) { if (dot(f[i].n, f[j].n) < -0.9659) return true; continue; }
            for (double w : {0.2, 0.5, 0.8}) {
                V3 d = unit((1 - w) * f[i].e1 + w * f[i].e2);
                double s = dot(d, f[j].n);
                if (std::fabs(s) > 0.2588) continue;
                V3 q = d - s * f[j].n;
                if (dot(cross(f[j].e1, q), f[j].n) > 0.05 && dot(cross(q, f[j].e2), f[j].n) > 0.05) return true;
            }
        }
        return false;
    }

    // Worst triangle around b once b is moved into a; -1 when that is not allowed. ch: what it does to the faces.
    double collapse_gain(int a, int b, const std::vector<int>& ra, const std::vector<int>& rb, double& old, Change& ch) const {
        ch.clear();
        if (dim[b] < dim[a] || rad[b] + dist(P[a], P[b]) > small) return -1;
        std::vector<int> na, nb, op;
        double q = 1; old = 1;
        std::vector<std::array<int, 3>> tr;
        for (int t : ra) {
            for (int i = 0; i < 3; ++i) if (T[3 * t + i] != a) na.push_back(T[3 * t + i]);
            if (!has(t, b)) tr.push_back({T[3 * t], T[3 * t + 1], T[3 * t + 2]});
        }
        for (int t : rb) {
            std::array<int, 3> w{T[3 * t], T[3 * t + 1], T[3 * t + 2]};
            old = std::min(old, quality(t));
            for (int x : w) if (x != b) nb.push_back(x);
            gain(ch, TF[t], -area(t));
            if (has(t, a)) { for (int x : w) if (x != a && x != b) op.push_back(x); continue; }
            if (!box[TF[t]].holds(P[a], slack)) return -1;
            V3 o[3] = {P[w[0]], P[w[1]], P[w[2]]};
            for (int& x : w) if (x == b) x = a;
            V3 n0 = cross(o[1] - o[0], o[2] - o[0]), n1 = cross(P[w[1]] - P[w[0]], P[w[2]] - P[w[0]]);
            if (height(o[0], o[1], o[2]) > small && dot(n0, n1) < 0.7 * norm(n0) * norm(n1)) return -1;
            q = std::min(q, quality(P[w[0]], P[w[1]], P[w[2]]));
            gain(ch, TF[t], area(P[w[0]], P[w[1]], P[w[2]]));
            tr.push_back(w);
        }
        if (!stays(ch)) return -1;
        auto uniq = [](std::vector<int>& v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); };
        uniq(na); uniq(nb); uniq(op);
        std::vector<int> both;
        std::set_intersection(na.begin(), na.end(), nb.begin(), nb.end(), std::back_inserter(both));
        if (both != op) return -1;
        std::vector<std::array<int, 3>> k = tr;
        for (auto& w : k) std::sort(w.begin(), w.end());
        std::sort(k.begin(), k.end());
        if (std::adjacent_find(k.begin(), k.end()) != k.end()) return -1;
        if (pinched(a, tr)) return -1;
        return q;
    }
    bool collapse(int a, int b, std::vector<int>& next) {
        std::vector<int> ra, rb; ring(a, ra); ring(b, rb);
        Change c1, c2;
        double o1, o2, g1 = collapse_gain(a, b, ra, rb, o1, c1), g2 = collapse_gain(b, a, rb, ra, o2, c2);
        auto turn = [&] { std::swap(a, b); std::swap(ra, rb); std::swap(g1, g2); std::swap(o1, o2); std::swap(c1, c2); };
        if (g1 - o1 < g2 - o2) turn();
        if (g1 < 0 || g1 <= o1 * 1.01) turn();
        if (g1 < 0 || g1 <= o1 * 1.01) return false;
        rad[a] = std::max(rad[a], rad[b] + dist(P[a], P[b]));
        to[b] = a;
        for (auto& w : c1) left[w.first] += w.second;
        std::vector<int> r;
        for (int t : ra) if (!has(t, b)) r.push_back(t);
        for (int t : rb) {
            if (has(t, a)) { del[t] = 1; continue; }
            for (int i = 0; i < 3; ++i) if (T[3 * t + i] == b) T[3 * t + i] = a;
            r.push_back(t); next.push_back(t);
        }
        now[a] = std::move(r); now[b] = {};
        return true;
    }
    // The long edge p-q of cap t goes: its other triangle is split at the tip of the cap.
    bool cap(int t, int i, std::vector<int>& next) {
        const int b = T[3 * t + i], p = T[3 * t + (i + 1) % 3], q = T[3 * t + (i + 2) % 3];
        std::vector<int> r, s; ring(p, r);
        int n = -1, cnt = 0;
        for (int k : r) if (has(k, q)) { ++cnt; if (k != t) n = k; }
        if (cnt != 2 || n < 0) return false;
        int j = 0; while (T[3 * n + j] == p || T[3 * n + j] == q) ++j;
        const int x = T[3 * n + j], u = T[3 * n + (j + 1) % 3], v = T[3 * n + (j + 2) % 3];
        if (x == b) return false;
        Change ch;
        if (TF[t] != TF[n]) {  // the cap goes over to another CAD face
            ch = {{TF[t], -area(t)}, {TF[n], area(t)}};
            if (!box[TF[n]].holds(P[b], slack) || !stays(ch)) return false;
        }
        ring(b, s);
        for (int k : s) if (has(k, x)) return false;
        double old = std::min(quality(t), quality(n)), nw = std::min(quality(P[x], P[u], P[b]), quality(P[x], P[b], P[v]));
        if (nw <= old * 1.01) return false;
        V3 n0 = cross(P[u] - P[x], P[v] - P[x]);
        for (V3 w : {cross(P[u] - P[x], P[b] - P[x]), cross(P[b] - P[x], P[v] - P[x])}) if (dot(n0, w) < 0.7 * norm(n0) * norm(w)) return false;
        const int o[2][3] = {{T[3 * t], T[3 * t + 1], T[3 * t + 2]}, {T[3 * n], T[3 * n + 1], T[3 * n + 2]}}; const int of = TF[t];
        auto put = [&](int k, int a0, int a1, int a2) { T[3 * k] = a0; T[3 * k + 1] = a1; T[3 * k + 2] = a2; };
        std::vector<int> rp = r, rq, rx; ring(q, rq); ring(x, rx);
        put(t, x, u, b); put(n, x, b, v); TF[t] = TF[n];
        // t keeps u, n keeps v; b and x are in both
        std::vector<int> &ru = u == p ? rp : rq, &rv = u == p ? rq : rp;
        ru.erase(std::remove(ru.begin(), ru.end(), n), ru.end());
        rv.erase(std::remove(rv.begin(), rv.end(), t), rv.end());
        s.push_back(n); rx.push_back(t);
        auto fold = [&](int w, const std::vector<int>& k) {
            std::vector<std::array<int, 3>> tr; for (int c : k) tr.push_back({T[3 * c], T[3 * c + 1], T[3 * c + 2]});
            return pinched(w, tr);
        };
        if (fold(b, s)) { put(t, o[0][0], o[0][1], o[0][2]); put(n, o[1][0], o[1][1], o[1][2]); TF[t] = of; return false; }
        now[p] = rp; now[q] = rq; now[b] = s; now[x] = rx;
        for (auto& w : ch) left[w.first] += w.second;
        next.push_back(t); next.push_back(n);
        return true;
    }
    bool bad(int t) const {
        V3 a = P[T[3 * t]], b = P[T[3 * t + 1]], c = P[T[3 * t + 2]];
        return quality(a, b, c) < 0.3 && height(a, b, c) <= small;
    }
    bool mend(int t, std::vector<int>& next) {
        double l[3]; for (int i = 0; i < 3; ++i) l[i] = dist(P[T[3 * t + (i + 1) % 3]], P[T[3 * t + (i + 2) % 3]]);
        int s = l[0] <= l[1] ? (l[0] <= l[2] ? 0 : 2) : (l[1] <= l[2] ? 1 : 2), g = l[0] >= l[1] ? (l[0] >= l[2] ? 0 : 2) : (l[1] >= l[2] ? 1 : 2);
        if (l[s] <= small && collapse(T[3 * t + (s + 1) % 3], T[3 * t + (s + 2) % 3], next)) return true;
        return g != s && cap(t, g, next);
    }
    void run() {
        const int nt = (int)TF.size(), n = (int)P.size();
        to.resize(n); for (int i = 0; i < n; ++i) to[i] = i;
        std::vector<int> todo, next;
        for (int t = 0; t < nt; ++t) if (bad(t)) todo.push_back(t);
        if (todo.empty()) return;
        full.assign(box.size(), 0);
        for (int t = 0; t < nt; ++t) full[TF[t]] += area(t);
        left = full;
        at.assign(n + 1, 0); lst.resize(3 * (size_t)nt); del.assign(nt, 0); rad.assign(n, 0);
        for (int v : T) ++at[v + 1];
        for (int i = 0; i < n; ++i) at[i + 1] += at[i];
        std::vector<int> w(at.begin(), at.end() - 1);
        for (int t = 0; t < nt; ++t) for (int i = 0; i < 3; ++i) lst[w[T[3 * t + i]]++] = t;
        for (int pass = 0; pass < 30 && !todo.empty(); ++pass) {
            std::sort(todo.begin(), todo.end()); todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
            std::vector<std::pair<double, int>> o;
            for (int t : todo) if (!del[t] && bad(t)) o.push_back({quality(t), t});
            std::sort(o.begin(), o.end());
            next.clear();
            int hit = 0;
            for (auto& q : o) {
                if (del[q.second] || !bad(q.second)) continue;
                if (mend(q.second, next)) ++hit; else next.push_back(q.second);
            }
            if (!hit) break;
            todo.swap(next);
        }
        for (int i = 0; i < n; ++i) { int r = i; while (to[r] != r) r = to[r]; to[i] = r; }
        std::vector<int> o; for (int t = 0; t < nt; ++t) if (!del[t]) o.push_back(t);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return TF[a] < TF[b]; });  // face by face again
        std::vector<int> nt3, nf;
        for (int t : o) { nt3.insert(nt3.end(), {T[3 * t], T[3 * t + 1], T[3 * t + 2]}); nf.push_back(TF[t]); }
        T.swap(nt3); TF.swap(nf);
    }
};

}  // namespace fms
