// Reader of the CAD kernel's public binary B-rep stream (version 4, no triangulation) and the topology it holds.
//
// Python hands over one byte string (BinTools.Write_s into a BytesIO), so no per-face call crosses the language border.
// The binary records carry the fields of the documented text format in the same order
// (https://occt3d.com/dev/doc/overview/html/specification__brep_format.html); their widths were found by writing the
// same shape both ways. Every read is bounds checked: a stream that does not fit ends in an error text, never a crash.
#pragma once

#include <map>
#include <stdexcept>
#include <unordered_map>

#include "fm_surf_geom.hpp"

namespace fms {

struct Bad : std::runtime_error { using std::runtime_error::runtime_error; };

struct Reader {
    const uint8_t *p, *e;
    Reader(const uint8_t* b, size_t n) : p(b), e(b + n) {}
    void need(size_t n) const { if ((size_t)(e - p) < n) throw Bad("B-rep stream ends early"); }
    uint8_t u8() { need(1); return *p++; }
    uint16_t u16() { need(2); uint16_t v; std::memcpy(&v, p, 2); p += 2; return v; }
    int32_t i32() { need(4); int32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
    double f64() { need(8); double v; std::memcpy(&v, p, 8); p += 8; return v; }
    double fin() { double v = f64(); if (!std::isfinite(v)) throw Bad("B-rep stream holds a number that is not finite"); return v; }
    V3 v3() { V3 a; a.x = fin(); a.y = fin(); a.z = fin(); return a; }
    V3 v2() { V3 a; a.x = fin(); a.y = fin(); a.z = 0; return a; }
    // "Name count\n": returns the count
    int section(const char* name) {
        while (p < e && *p == '\n') ++p;
        size_t n = std::strlen(name);
        need(n + 1);
        if (std::memcmp(p, name, n) != 0) throw Bad(std::string("B-rep stream: section ") + name + " expected");
        p += n;
        while (p < e && *p == ' ') ++p;
        long v = 0; bool any = false;
        while (p < e && *p >= '0' && *p <= '9' && v < 100000000) { v = 10 * v + (*p++ - '0'); any = true; }
        if (!any || p >= e || *p != '\n') throw Bad(std::string("B-rep stream: bad count in ") + name);
        ++p;
        return (int)v;
    }
    int count(int lo, int hi) { int v = i32(); if (v < lo || v > hi) throw Bad("B-rep stream: a count is out of range"); return v; }
};

static inline void read_knots(Reader& r, int nk, std::vector<double>& k, std::vector<int>& m) {
    k.resize(nk); m.resize(nk);
    for (int i = 0; i < nk; ++i) {
        k[i] = r.fin(); m[i] = r.count(1, MAXDEG + 1);
        if (i && !(k[i] > k[i - 1])) throw Bad("B-rep stream: knots do not increase");
    }
}

static std::shared_ptr<Curve> read_curve(Reader& r, bool flat, int depth = 0) {
    if (depth > 8) throw Bad("B-rep stream: curves nested too deep");
    auto c = std::make_shared<Curve>();
    c->type = r.u8();
    c->flat2 = flat;
    auto pt = [&] { return flat ? r.v2() : r.v3(); };
    switch (c->type) {
    case C_LINE: c->o = pt(); c->x = pt(); break;
    case C_CIRCLE: case C_ELLIPSE: case C_PARABOLA: case C_HYPERBOLA:
        c->o = pt();
        if (!flat) r.v3();  // the axis: x and y follow
        c->x = pt(); c->y = pt(); c->r1 = r.fin();
        c->r2 = c->type == C_ELLIPSE || c->type == C_HYPERBOLA ? r.fin() : c->r1;
        break;
    case C_BEZIER: case C_BSPLINE: {
        c->rat = r.u8() != 0;
        bool per = c->type == C_BSPLINE && r.u8() != 0;
        c->deg = r.u16();
        if (c->deg < 1 || c->deg > MAXDEG) throw Bad("B-rep stream: spline degree out of range");
        int np = c->type == C_BSPLINE ? r.count(2, 50000000) : c->deg + 1;
        int nk = c->type == C_BSPLINE ? r.count(2, 50000000) : 2;
        r.need((size_t)np * 8 * (flat ? 2 : 3));
        c->P.resize(4 * (size_t)np);
        for (int i = 0; i < np; ++i) {
            V3 a = pt(); double w = c->rat ? r.fin() : 1.0;
            c->P[4 * i] = w * a.x; c->P[4 * i + 1] = w * a.y; c->P[4 * i + 2] = w * a.z; c->P[4 * i + 3] = w;
        }
        std::vector<double> k{0.0, 1.0}; std::vector<int> m{c->deg + 1, c->deg + 1};
        if (c->type == C_BSPLINE) read_knots(r, nk, k, m);
        c->np = flat_knots(k, m, c->deg, per, np, c->U);
        if (!c->np) throw Bad("B-rep stream: knots and poles of a curve do not fit");
        for (int i = np; i < c->np; ++i) for (int q = 0; q < 4; ++q) c->P.push_back(c->P[4 * (size_t)(i - np) + q]);
        if (per) c->period = k.back() - k.front();
        break;
    }
    case C_TRIM: r.fin(); r.fin(); c->base = read_curve(r, flat, depth + 1); break;
    case C_OFFSET:
        c->r1 = r.fin();
        if (!flat) c->dir = r.v3();
        c->base = read_curve(r, flat, depth + 1);
        break;
    default: throw Bad("B-rep stream: unknown curve type " + std::to_string(c->type));
    }
    return c;
}

static std::shared_ptr<Surface> read_surface(Reader& r, int depth = 0) {
    if (depth > 8) throw Bad("B-rep stream: surfaces nested too deep");
    auto s = std::make_shared<Surface>();
    s->type = r.u8();
    switch (s->type) {
    case S_PLANE: case S_CYLINDER: case S_CONE: case S_SPHERE: case S_TORUS: {
        s->o = r.v3(); s->z = r.v3(); s->x = r.v3(); s->y = r.v3();
        if (s->type != S_PLANE) s->r1 = r.fin();
        if (s->type == S_TORUS) s->r2 = r.fin();
        if (s->type == S_CONE) { double a = r.fin(); s->sa = std::sin(a); s->ca = std::cos(a); }
        break;
    }
    case S_EXTRUSION: s->z = r.v3(); s->c = read_curve(r, false); break;
    case S_REVOLUTION: s->o = r.v3(); s->z = r.v3(); s->c = read_curve(r, false); break;
    case S_BEZIER: case S_BSPLINE: {
        bool ru = r.u8() != 0, rv = r.u8() != 0, spl = s->type == S_BSPLINE;
        bool pu = spl && r.u8() != 0, pv = spl && r.u8() != 0;
        s->rat = ru || rv;
        s->pu = r.u16(); s->pv = r.u16();
        if (s->pu < 1 || s->pu > MAXDEG || s->pv < 1 || s->pv > MAXDEG) throw Bad("B-rep stream: spline degree out of range");
        int nu = spl ? r.count(2, 1000000) : s->pu + 1, nv = spl ? r.count(2, 1000000) : s->pv + 1;
        int ku = spl ? r.count(2, 1000000) : 2, kv = spl ? r.count(2, 1000000) : 2;
        r.need((size_t)nu * (size_t)nv * 24);
        std::vector<double> Q(4 * (size_t)nu * nv);
        for (size_t i = 0; i < (size_t)nu * nv; ++i) {
            V3 a = r.v3(); double w = s->rat ? r.fin() : 1.0;
            Q[4 * i] = w * a.x; Q[4 * i + 1] = w * a.y; Q[4 * i + 2] = w * a.z; Q[4 * i + 3] = w;
        }
        std::vector<double> k{0.0, 1.0}; std::vector<int> m{s->pu + 1, s->pu + 1};
        if (spl) read_knots(r, ku, k, m);
        s->nu = flat_knots(k, m, s->pu, pu, nu, s->U);
        if (pu) s->peru = k.back() - k.front();
        k = {0.0, 1.0}; m = {s->pv + 1, s->pv + 1};
        if (spl) read_knots(r, kv, k, m);
        s->nv = flat_knots(k, m, s->pv, pv, nv, s->V);
        if (pv) s->perv = k.back() - k.front();
        if (!s->nu || !s->nv) throw Bad("B-rep stream: knots and poles of a surface do not fit");
        s->P.resize(4 * (size_t)s->nu * s->nv);
        for (int i = 0; i < s->nu; ++i)
            for (int j = 0; j < s->nv; ++j)
                std::memcpy(&s->P[4 * ((size_t)i * s->nv + j)], &Q[4 * ((size_t)(i % nu) * nv + j % nv)], 32);
        break;
    }
    case S_TRIM: for (int i = 0; i < 4; ++i) r.fin(); s->base = read_surface(r, depth + 1); break;
    case S_OFFSET: s->r1 = r.fin(); s->base = read_surface(r, depth + 1); break;
    default: throw Bad("B-rep stream: unknown surface type " + std::to_string(s->type));
    }
    return s;
}

enum ShapeType { T_COMPOUND, T_COMPSOLID, T_SOLID, T_SHELL, T_FACE, T_WIRE, T_EDGE, T_VERTEX };
enum Ori { FWD, REV, INTERN, EXTERN };

static inline int compose(int outer, int inner) {  // orientation of a sub-shape seen through its parent
    if (inner >= INTERN) return inner;
    if (outer >= INTERN) return outer;
    return outer ^ inner;
}

struct PRep { int c[2], surf, loc; };  // parameter curves of an edge on a surface: [0] the edge as stored, [1] its reversed use on a seam

static inline bool sane(V3 p) { return std::fabs(p.x) < 1e7 && std::fabs(p.y) < 1e7 && std::fabs(p.z) < 1e7; }  // mm; false for NaN too

struct Vtx { V3 p; double tol; };
struct EdgeUse { int e; uint8_t ori; };                       // ori in the wire of the face as stored
struct Edg {
    std::shared_ptr<Curve> c;                                 // 3D curve, in place; null: only on its surfaces
    double a = 0, b = 0;                                      // range
    bool degen = false;
    int v[2] = {-1, -1};                                      // start and end vertex
    int ts = -1, loc = 0;
};
struct Fac {
    std::shared_ptr<Surface> s;                               // in place
    int ts = -1, surf = -1, loc = 0;                          // loc: of the surface record in the model
    std::vector<std::vector<EdgeUse>> wires;
};
struct FaceUse { int f; uint8_t ori; };
struct Shell { int solid; std::vector<FaceUse> faces; };

struct Model {
    std::vector<std::shared_ptr<Curve>> curves2, curves3;
    std::vector<std::shared_ptr<Surface>> surfs;
    std::vector<Vtx> V;
    std::vector<Edg> E;
    std::vector<Fac> F;
    std::vector<Shell> shells;                                // every shell, with the solid it bounds (-1: none)
    int nsolid = 0;

    struct Sub { uint8_t ori; int ts, loc; };
    struct TS { uint8_t type; int data; std::vector<Sub> sub; };
    struct EData { int c3 = -1, loc = 0; double a = 0, b = 0; bool degen = false; std::vector<PRep> reps; };
    struct FData { int surf, loc; };
    std::vector<TS> ts;                                       // 1-based, as numbered in the stream
    std::vector<Vtx> vdat;
    std::vector<EData> edat;
    std::vector<FData> fdat;

    // Locations: chains of (elementary placement, power), kept unique so that equal placements have equal ids.
    std::vector<Xf> datum;
    std::vector<std::vector<std::pair<int, int>>> chain{{}};
    std::vector<Xf> xf{Xf{}};
    std::map<std::vector<std::pair<int, int>>, int> chain_id{{{}, 0}};

    int intern(std::vector<std::pair<int, int>> c) {
        std::vector<std::pair<int, int>> r;
        for (auto& it : c) {
            if (!r.empty() && r.back().first == it.first) { r.back().second += it.second; if (!r.back().second) r.pop_back(); }
            else if (it.second) r.push_back(it);
        }
        auto f = chain_id.find(r);
        if (f != chain_id.end()) return f->second;
        Xf X;
        for (auto& it : r) {
            Xf d = it.second > 0 ? datum[it.first] : inverse(datum[it.first]);
            for (int k = std::abs(it.second); k > 0; --k) X = X * d;
        }
        int id = (int)chain.size();
        chain.push_back(r); xf.push_back(X); chain_id[r] = id;
        return id;
    }
    int mul(int a, int b) {
        if (!a) return b;
        if (!b) return a;
        auto c = chain[a]; c.insert(c.end(), chain[b].begin(), chain[b].end());
        return intern(c);
    }

    void read(const uint8_t* buf, size_t n) {
        Reader r(buf, n);
        const char* head = "Open CASCADE Topology V4";
        while (r.p < r.e && *r.p == '\n') ++r.p;
        r.need(std::strlen(head));
        if (std::memcmp(r.p, head, std::strlen(head)) != 0) throw Bad("not a binary B-rep stream of version 4");
        while (r.p < r.e && *r.p != '\n') ++r.p;
        std::vector<int> lid{0};  // number in the stream -> location id
        for (int k = r.section("Locations"); k > 0; --k) {
            int t = r.u8();
            if (t == 1) {
                Xf X; X.id = false;
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) X.m[i][j] = r.fin();
                datum.push_back(X);
                lid.push_back(intern({{(int)datum.size() - 1, 1}}));
            } else if (t == 2) {
                std::vector<std::pair<int, int>> c;
                for (;;) {
                    int i = r.i32();
                    if (!i) break;
                    int pw = r.i32();
                    if (i < 1 || i >= (int)lid.size() || std::abs(pw) > 1000) throw Bad("B-rep stream: bad location");
                    std::vector<std::pair<int, int>> one = chain[lid[i]], inv;
                    if (pw < 0) { for (size_t q = one.size(); q-- > 0;) inv.push_back({one[q].first, -one[q].second}); one = inv; }
                    for (int q = std::abs(pw); q > 0; --q) c.insert(c.begin(), one.begin(), one.end());  // the last pair acts last
                }
                lid.push_back(intern(c));
            } else throw Bad("B-rep stream: unknown location record");
        }
        auto loc = [&](int i) { if (i < 0 || i >= (int)lid.size()) throw Bad("B-rep stream: location out of range"); return lid[i]; };
        for (int k = r.section("Curve2ds"); k > 0; --k) curves2.push_back(read_curve(r, true));
        for (int k = r.section("Curves"); k > 0; --k) curves3.push_back(read_curve(r, false));
        if (r.section("Polygon3D") || r.section("PolygonOnTriangulations")) throw Bad("B-rep stream holds a triangulation");
        for (int k = r.section("Surfaces"); k > 0; --k) surfs.push_back(read_surface(r));
        if (r.section("Triangulations")) throw Bad("B-rep stream holds a triangulation");
        int nts = r.section("TShapes");
        auto c2 = [&] { int i = r.i32(); if (i < 1 || i > (int)curves2.size()) throw Bad("B-rep stream: 2D curve out of range"); return i - 1; };
        auto sf = [&] { int i = r.i32(); if (i < 1 || i > (int)surfs.size()) throw Bad("B-rep stream: surface out of range"); return i - 1; };
        ts.resize((size_t)nts + 1);
        for (int k = 0; k < nts; ++k) {
            TS& t = ts[(size_t)(nts - k)];
            t.type = r.u8(); t.data = -1;
            if (t.type == T_VERTEX) {
                Vtx v; v.tol = r.fin(); v.p = r.v3();
                for (int q; (q = r.u8()) != 0;) {
                    if (q == 1) { r.f64(); r.i32(); r.i32(); }
                    else if (q == 2) { r.f64(); r.i32(); r.i32(); r.i32(); }
                    else if (q == 3) { r.f64(); r.f64(); r.i32(); r.i32(); }
                    else throw Bad("B-rep stream: unknown vertex record");
                }
                t.data = (int)vdat.size(); vdat.push_back(v);
            } else if (t.type == T_EDGE) {
                EData d; r.fin(); r.u8(); r.u8(); d.degen = r.u8() != 0;
                for (int q; (q = r.u8()) != 0;) {
                    if (q == 1) {
                        int c = r.i32(); d.loc = loc(r.i32()); d.a = r.f64(); d.b = r.f64();
                        if (c < 0 || c > (int)curves3.size()) throw Bad("B-rep stream: 3D curve out of range");
                        d.c3 = c - 1;
                    } else if (q == 2 || q == 3) {
                        PRep pr; pr.c[0] = c2(); pr.c[1] = -1;
                        if (q == 3) { pr.c[1] = c2(); r.u8(); }
                        pr.surf = sf(); pr.loc = loc(r.i32());
                        double a = r.f64(), b = r.f64();
                        if (d.c3 < 0) { d.a = a; d.b = b; }
                        d.reps.push_back(pr);
                    } else if (q == 4) { r.u8(); r.i32(); r.i32(); r.i32(); r.i32(); }
                    else throw Bad("B-rep stream holds a triangulation");
                }
                if (!std::isfinite(d.a) || !std::isfinite(d.b)) throw Bad("an edge has no finite range");
                t.data = (int)edat.size(); edat.push_back(std::move(d));
            } else if (t.type == T_FACE) {
                FData d; r.u8(); r.fin();
                int s = r.i32(); d.loc = loc(r.i32());
                if (s < 1 || s > (int)surfs.size()) throw Bad("a face has no surface");
                d.surf = s - 1;
                if (r.u8() == 2) throw Bad("B-rep stream holds a triangulation");
                t.data = (int)fdat.size(); fdat.push_back(d);
            } else if (t.type > T_VERTEX) throw Bad("B-rep stream: unknown shape type");
            r.need(7); r.p += 7;
            for (int o; (o = r.u8()) != '*';) {
                Sub s; s.ori = (uint8_t)o; s.ts = r.i32(); s.loc = loc(r.i32());
                if (o > EXTERN || s.ts <= nts - k || s.ts > nts) throw Bad("B-rep stream: bad sub-shape");
                t.sub.push_back(s);
            }
        }
        Sub root; root.ori = r.u8(); root.ts = r.i32(); root.loc = loc(r.i32());
        if (root.ori > EXTERN || root.ts < 1 || root.ts > nts) throw Bad("B-rep stream: bad root shape");
        walk(root.ts, root.loc, root.ori, -1, -1);
    }

private:
    std::unordered_map<uint64_t, int> fmap, emap, vmap;
    static uint64_t key(int t, int l) { return ((uint64_t)(uint32_t)t << 32) | (uint32_t)l; }

    int vertex(int t, int l) {
        auto it = vmap.emplace(key(t, l), (int)V.size());
        if (it.second) {
            Vtx v = vdat[ts[t].data]; v.p = xf[l].pnt(v.p); V.push_back(v);
            if (!sane(v.p)) throw Bad("a corner of the part lies more than 10 km away");
        }
        return it.first->second;
    }
    int edge(int t, int l) {
        auto it = emap.emplace(key(t, l), (int)E.size());
        if (!it.second) return it.first->second;
        const EData& d = edat[ts[t].data];
        Edg e; e.a = d.a; e.b = d.b; e.degen = d.degen; e.ts = t; e.loc = l;
        if (d.c3 >= 0) {
            const Xf& X = xf[mul(l, d.loc)];
            e.c = curves3[d.c3];
            if (!X.id) { e.c = std::make_shared<Curve>(*e.c); e.c->transform(X); }
        }
        E.push_back(e);
        for (auto& s : ts[t].sub) {
            if (ts[s.ts].type != T_VERTEX) continue;
            int v = vertex(s.ts, mul(l, s.loc));
            if (s.ori == FWD) E[it.first->second].v[0] = v;
            else if (s.ori == REV) E[it.first->second].v[1] = v;
        }
        return it.first->second;
    }
    int face(int t, int l) {
        auto it = fmap.emplace(key(t, l), (int)F.size());
        if (!it.second) return it.first->second;
        const FData d = fdat[ts[t].data];
        Fac f; f.ts = t; f.surf = d.surf; f.loc = mul(l, d.loc);
        f.s = surfs[d.surf];
        if (!xf[f.loc].id) { f.s = std::make_shared<Surface>(*f.s); f.s->transform(xf[f.loc]); }
        F.push_back(Fac{});
        for (auto& w : ts[t].sub) {
            int lw = mul(l, w.loc);
            if (ts[w.ts].type == T_VERTEX) { vertex(w.ts, lw); continue; }
            if (ts[w.ts].type != T_WIRE) continue;
            f.wires.emplace_back();
            for (auto& s : ts[w.ts].sub)
                if (ts[s.ts].type == T_EDGE)
                    f.wires.back().push_back({edge(s.ts, mul(lw, s.loc)), (uint8_t)compose(w.ori, s.ori)});
        }
        F[it.first->second] = std::move(f);
        return it.first->second;
    }
    void walk(int t, int l, int ori, int solid, int shell) {
        const int type = ts[t].type;
        if (type == T_FACE) {
            int f = face(t, l);
            if (shell < 0) { shells.push_back({solid, {}}); shell = (int)shells.size() - 1; }
            shells[shell].faces.push_back({f, (uint8_t)ori});
            return;
        }
        if (type == T_SOLID) solid = nsolid++;
        if (type == T_SHELL) { shells.push_back({solid, {}}); shell = (int)shells.size() - 1; }
        if (type == T_EDGE) edge(t, l);  // a loose edge bounds nothing
        if (type >= T_WIRE) return;
        for (size_t i = 0; i < ts[t].sub.size(); ++i) {
            Sub s = ts[t].sub[i];
            walk(s.ts, mul(l, s.loc), compose(ori, s.ori), solid, shell);
        }
    }

public:
    // Parameter curve of a use of an edge in a face, or null. Equal surface records: the placement decides.
    const Curve* pcurve(int fi, const EdgeUse& u) const {
        const Fac& f = F[fi]; const Edg& e = E[u.e];
        const EData& d = edat[ts[e.ts].data];
        const PRep* best = nullptr; double bd = 1e300;
        for (auto& r : d.reps) {
            if (r.surf != f.surf) continue;
            const Xf A = xf[e.loc] * xf[r.loc]; const Xf& B = xf[f.loc];
            double q = 0;
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) q = std::max(q, std::fabs(A.m[i][j] - B.m[i][j]));
            if (q < bd) { bd = q; best = &r; }
        }
        if (!best || bd > 1e-6) return nullptr;
        return curves2[u.ori == REV && best->c[1] >= 0 ? best->c[1] : best->c[0]].get();
    }
};

}  // namespace fms
