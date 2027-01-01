// Surface mesher for every CAD face (C++17 standard library only, Windows + Linux, same result on every run).

#include "fm_export.h"
#include <cstdio>
#include <memory>
#include <stdexcept>

#include "fm_surf_bend.hpp"
#include "fm_surf_mesh.hpp"
#include "fm_surf_slide.hpp"

#ifdef _WIN32
#define FM_API __declspec(dllexport)
#else
#define FM_API __attribute__((visibility("default")))
#endif

using namespace fms;

struct Handle {
    Model m; std::string err, note; std::unique_ptr<Mesher> s;
    std::vector<SizeField::Box> box; std::vector<SizeField::Grid> grid;
    struct On { std::vector<char> face; double s; }; std::vector<On> on;
};
// All local sizes of the handle; faces with a size of their own are meshed coarsely first, distances go to those triangles.
static void local_sizes(Handle* h, SizeField& sf) {
    sf.box = h->box; sf.grid = h->grid;
    for (auto& o : h->on) {
        Mesher pre(h->m);
        pre.sf.size = sf.size; pre.sf.hmin = sf.size / 20; pre.sf.curv = 24; pre.only = o.face; pre.rounds = 1;
        pre.budget.most = 3000000;
        pre.run();
        std::vector<std::array<V3, 3>> t(pre.TF.size());
        for (size_t i = 0; i < t.size(); ++i) for (int k = 0; k < 3; ++k) t[i][k] = pre.P[pre.T[3 * i + k]];
        if (!t.empty()) sf.near.push_back({o.s, std::make_shared<TriTree>(std::move(t))});
    }
}
// Meshes the model; where the surface cuts itself the elements are halved, up to six times. -> where it still does, empty when nowhere.
static std::string mesh(Handle* h, SizeField sf) {
    size_t least = 0; int64_t most = 3000000; std::string cut;
    for (int round = 0, stale = 0; round < 7 && stale < 3; ++round) {
        auto s = std::make_unique<Mesher>(h->m);
        s->sf = sf;
        s->budget.most = most;
        s->run();
        if (s->budget.spent()) {
            if (round) break;
            throw Bad("the surface needs more than " + std::to_string(most / 1000000) + " million points at this size");
        }
        for (const V3& p : s->P) for (double c : {p.x, p.y, p.z})
            if (!(std::fabs(c) < 1e7)) { char w[100]; std::snprintf(w, sizeof w, "the shape reaches %.3g mm, its data is damaged", c); throw Bad(w); }
        if (!round) most = 4 * (int64_t)s->P.size() + 10000;  // finer elements at the cuts add little, or do not help
        const auto x = s->crossings();
        if (h->s && x.size() > 0.8 * least) stale += x.size() > 1000 ? 3 : 1; else stale = 0;
        if (!h->s || x.size() < least) {
            least = x.size(); h->s = std::move(s);
            if (least) {
                char w[200];
                std::snprintf(w, sizeof w, "faces %d and %d cut each other near x %.4g, y %.4g, z %.4g, with finer elements too: the CAD part cuts itself there", h->s->TF[x[0].t] + 1, h->s->TF[x[0].u] + 1, x[0].p.x, x[0].p.y, x[0].p.z);
                cut = w;
            } else cut.clear();
        }
        if (!least || x.size() > CrossFinder::many) break;
        std::vector<Spots::Spot> add;
        for (auto& c : x) {
            bool done = false;
            for (size_t k = 0; k < add.size() && !done; ++k) done = dist(add[k].c, c.p) < 0.5 * add[k].r && add[k].s <= 0.5 * c.h;
            if (!done) add.push_back({c.p, c.h, 0.5 * c.h});
        }
        sf.spot.t.insert(sf.spot.t.end(), add.begin(), add.end());
        sf.spot.build();
    }
    return cut;
}

// The handle of a call from outside. Null, or no mesh yet where one is needed: an error for fm_last_error(), not a crash.
static Handle* handle(void* h) {
    if (!h) throw std::invalid_argument("null handle");
    return (Handle*)h;
}
static Mesher& meshed(void* h) {
    Handle* k = handle(h);
    if (!k->s) throw std::invalid_argument("no mesh yet");
    return *k->s;
}

extern "C" {

FM_LAST_ERROR_EXPORT

FM_API void* fm_surf_open(const uint8_t* buf, int64_t n) {
    FM_TRY
    Handle* h = new Handle;
    try { h->m.read(buf, (size_t)n); } catch (const std::exception& e) { h->err = e.what(); }
    return h;
    FM_CATCH(nullptr)
}
FM_API void fm_surf_close(void* h) { FM_TRY delete (Handle*)h; FM_CATCH() }
FM_API const char* fm_surf_error(void* h) { FM_TRY return handle(h)->err.c_str(); FM_CATCH(nullptr) }
FM_API void fm_surf_counts(void* h, int32_t* out) {
    FM_TRY
    Model& m = handle(h)->m;
    out[0] = (int32_t)m.F.size(); out[1] = (int32_t)m.E.size(); out[2] = (int32_t)m.V.size();
    out[3] = (int32_t)m.shells.size(); out[4] = m.nsolid;
    FM_CATCH()
}
// Local sizes for the next meshes: s inside a box, values on a grid (v[ix][iy][iz]), s on faces (numbers from 0). See SizeField.
FM_API void fm_surf_box(void* h, const double* lo, const double* hi, double s) {
    FM_TRY
    handle(h)->box.push_back({{lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]}, s});
    FM_CATCH()
}
FM_API void fm_surf_grid(void* h, const double* lo, double d, const int32_t* n, const double* v) {
    FM_TRY
    handle(h)->grid.push_back({{lo[0], lo[1], lo[2]}, d, {n[0], n[1], n[2]}, std::vector<double>(v, v + (size_t)n[0] * n[1] * n[2])});
    FM_CATCH()
}
FM_API int32_t fm_surf_on(void* hv, int32_t n, const int32_t* f, double s) {
    FM_TRY
    Handle* h = handle(hv); Handle::On o{std::vector<char>(h->m.F.size(), 0), s};
    for (int i = 0; i < n; ++i) { if (f[i] < 0 || f[i] >= (int)h->m.F.size()) return 0; o.face[f[i]] = 1; }
    h->on.push_back(std::move(o));
    return 1;
    FM_CATCH(-1)
}
// Wanted size at n points by the local sizes of the last mesh, for the inside of the volume.
FM_API void fm_surf_at(void* h, int64_t n, const double* p, double* out) {
    FM_TRY
    const SizeField& sf = meshed(h).sf;
    for (int64_t i = 0; i < n; ++i) out[i] = sf.at({p[3 * i], p[3 * i + 1], p[3 * i + 2]});
    FM_CATCH()
}
// Surface mesh. curv: elements per full circle, 0 for none; hmin: smallest size. Returns the number of points, -1 on failure.
FM_API int64_t fm_surf_mesh(void* hv, double size, double hmin, double curv, int64_t* ntri) {
    FM_TRY
    Handle* h = handle(hv);
    h->err.clear(); h->note.clear();
    try {
        SizeField sf; sf.size = size; sf.hmin = hmin; sf.curv = curv;
        local_sizes(h, sf);
        h->s.reset();
        const std::string cut = mesh(h, sf);
        if (h->s->TF.empty()) throw Bad(h->m.F.empty() ? "the shape has no faces" : "no face of the shape could be meshed" + (h->s->notes.empty() ? "" : ": " + h->s->notes[0]));
        h->s->check_closed();
        if (!cut.empty()) throw Bad(cut);  // no tets fill it, and to find that out again can take minutes
        for (auto& n : h->s->notes) { if (!h->note.empty()) h->note += "\n"; h->note += n; }
        *ntri = (int64_t)h->s->TF.size();
        return (int64_t)h->s->P.size();
    } catch (const std::exception& e) { h->err = e.what(); }
    return -1;
    FM_CATCH(-1)
}
FM_API const char* fm_surf_note(void* h) { FM_TRY return handle(h)->note.c_str(); FM_CATCH(nullptr) }
// Triangles run along the natural side of their face; fm_surf_uses says how each solid uses the faces.
FM_API void fm_surf_get(void* hv, double* P, double* H, int32_t* dim, int32_t* ent, int32_t* T, int32_t* TF) {
    FM_TRY
    Mesher& s = meshed(hv);
    std::memcpy(P, s.P.data(), s.P.size() * 24); std::memcpy(H, s.H.data(), s.H.size() * 8);
    std::memcpy(dim, s.dim.data(), s.dim.size() * 4); std::memcpy(ent, s.ent.data(), s.ent.size() * 4);
    std::memcpy(T, s.T.data(), s.T.size() * 4); std::memcpy(TF, s.TF.data(), s.TF.size() * 4);
    FM_CATCH()
}
// Midside nodes on the true geometry, one per edge of the mesh: its nodes a < b, the point, the CAD edge or -1. Returns their number.
FM_API int64_t fm_surf_mids(void* hv, int32_t* ab, double* p, int32_t* e) {
    FM_TRY
    auto& w = meshed(hv).mids;
    if (ab) for (size_t i = 0; i < w.size(); ++i) { ab[2 * i] = w[i].a; ab[2 * i + 1] = w[i].b; std::memcpy(p + 3 * i, &w[i].p, 24); e[i] = w[i].e; }
    return (int64_t)w.size();
    FM_CATCH(-1)
}
// rows (shell, solid, face, 1 when reversed); returns their number
FM_API int32_t fm_surf_uses(void* h, int32_t* out) {
    FM_TRY
    Model& m = handle(h)->m; int32_t k = 0;
    for (size_t i = 0; i < m.shells.size(); ++i) for (auto& f : m.shells[i].faces) {
        if (out) { out[4 * k] = (int32_t)i; out[4 * k + 1] = m.shells[i].solid; out[4 * k + 2] = f.f; out[4 * k + 3] = f.ori; }
        ++k;
    }
    return k;
    FM_CATCH(-1)
}
// Betters the worst tets on this surface by sliding points in flat faces and along straight edges, see Slide. X, mid change.
FM_API int64_t fm_surf_slide(int64_t n, double* X, int64_t m, const int32_t* C, int64_t nt, const int32_t* T, int64_t ns, const int32_t* dim, int64_t nm, const int32_t* ab, double* mid, double lim, int32_t rounds) {
    FM_TRY
    return Slide{n, m, nt, ns, nm, X, C, T, dim, ab, mid}.run(lim, rounds);
    FM_CATCH(-1)
}
// Bends the sides inside with those on the surface so that no tet10 turns over, see Bend. mid changes where that is not enough;
// ab and p, when given, take the sides inside that bend and their middle nodes. Returns a handle for the second call, which ends it.
FM_API void* fm_surf_bend(int64_t n, const double* X, int64_t m, const int32_t* C, int64_t ns, int64_t nm, const int32_t* ab, double* mid, int64_t* count) {
    FM_TRY
    std::unique_ptr<Bend> b(new Bend(n, m, ns, nm, X, C, ab, mid));  // freed when run() throws
    b->run();
    count[0] = 0;
    for (auto& e : b->E) count[0] += e.j < 0 && norm2(e.o) > 0;
    std::copy(b->stat, b->stat + 4, count + 1);
    return b.release();
    FM_CATCH(nullptr)
}
// ab or p null: only ends the handle (Python could not make room for them).
FM_API void fm_surf_bent(void* h, int32_t* ab, double* p) {
    FM_TRY
    std::unique_ptr<Bend> b((Bend*)h); int64_t k = 0;
    if (b && ab && p) for (auto& e : b->E) if (e.j < 0 && norm2(e.o) > 0) {
        const V3 c = 0.5 * (b->at(e.a) + b->at(e.b)) + e.o;
        ab[2 * k] = e.a; ab[2 * k + 1] = e.b; std::memcpy(p + 3 * k++, &c, 24);
    }
    FM_CATCH()
}

}  // extern "C"
