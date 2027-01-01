// The free edges of faces under pressure: where only one loaded face lies, or two with different pressures.
#pragma once
#include "fastsolve.hpp"
#include "nl_surface.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

namespace fs {

// The stiffness of a pressure that turns with its face is symmetric but for terms along the edge of the loaded area. Half of the
// matrix and its transpose keeps half of them, and that would raise the buckling factor of a column under a pressed free end. With
// what is added here such an end counts as pressed in a direction that it keeps: p / 2 times the integral of
// (v.N u.o + v.o u.N) along the edge, o = t x N. N is one direction for a whole rim, the normal of the area it goes round. Then
// the term does no work when the part shifts, also at a domed or hollow face; with the normal of the face on the spot it does.
// Two loaded faces on one edge: the pressure they share closes there, the rest of each is on its own.
// A rim is what hangs together: areas that touch in a node alone have rims of their own, an annular face has two.
// An edge whose nodes are all held in one direction across it adds nothing: what is not symmetric is (v x u).t there, which is
// zero. If that direction lies in the face, the edge lies on a plane of symmetry: the rim goes on behind it as its mirror
// image, and N lies in that plane. Between two parallel planes the images go on without end and close no area: such a rim takes
// the direction of the whole outline between the planes.
// Where a *TIE joins the edges of two loaded faces, the pressure they share closes there, as in a mesh without the seam.
// Every rim is tested: a shift that the held edges allow must do no work. If one does, the rims between the same planes get
// one direction together. If that does not do either, or the edge is tied to another one by equations (a sector of a wheel),
// all is left alone (unclear): the caller leaves the turning out.
struct FreeEdges {
    struct Edge {
        int nd[3];     // both ends, middle
        int face, side; // of the list of faces; side k runs from corner k to the next
        float s[3][6]; // at 3 Gauss points: 11, 22, 33, 12, 13, 23
    };
    std::vector<Edge> edge;
    bool unclear = false; // there is no clear direction; edge is empty then
    struct Face {
        int nd[6]; // corners, then the middles of 01, 12, 20
        double p;  // the force per area is p (x,xi x x,eta)
    };

    FreeEdges() = default;
    // loads: p at the time asked for. base: displacement of the nodes the pressures act at, 3 per node, or none
    // fixed: the held dofs, 3 per q-node
    FreeEdges(const Model &m, std::vector<Model::FaceLoad> loads, const double *base, const char *fixed)
    {
        std::sort(loads.begin(), loads.end(), [](const auto &a, const auto &b) { return a.elem != b.elem ? a.elem < b.elem : a.face < b.face; });
        size_t n = 0; // several loads on one face are one
        for (const auto &l : loads) {
            if (n > 0 && loads[n - 1].elem == l.elem && loads[n - 1].face == l.face) loads[n - 1].p += l.p;
            else loads[n++] = l;
        }
        std::vector<Face> faces(n);
        for (size_t k = 0; k < n; k++) {
            for (int a = 0; a < 6; a++) faces[k].nd[a] = m.tets[10 * (size_t)loads[k].elem + (size_t)FS_TET10_FACE[loads[k].face][a]];
            faces[k].p = loads[k].p;
        }
        const auto global = [&](int q, int d) { // the direction of a dof
            Eigen::Vector3d e = Eigen::Vector3d::Unit(d);
            if (m.has_transform) for (int c = 0; c < 3; c++) e[c] = m.node_Q[9 * (size_t)q + 3 * (size_t)d + (size_t)c];
            return e;
        };
        std::unordered_multimap<int, Eigen::Vector3d> by_row; // q-node -> a direction that an equation of this node alone holds
        for (const auto &row : m.C) {
            int q = -1;
            bool one = true;
            Eigen::Vector3d e = Eigen::Vector3d::Zero();
            for (const auto &t : row) {
                if (fixed[(size_t)t.first]) continue;
                one = one && (q < 0 || q == t.first / 3);
                q = t.first / 3;
                e += t.second * global(q, t.first % 3);
            }
            if (one && q >= 0) by_row.emplace(q, e);
        }
        const auto held_at = [&](int nd) {
            Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
            const auto is = [&](int q, int d) { return fixed[3 * (size_t)q + (size_t)d] != 0; };
            const int q = m.qn[(size_t)nd];
            if (q < 0) { // on a rigid body: held with it, or free
                const auto &b = m.slaves[(size_t)m.slave_of[(size_t)nd]];
                bool all = true;
                for (int d = 0; d < 3; d++) all = all && is(b.ref_q, d) && (b.rot_q < 0 || is(b.rot_q, d));
                if (all) H.setIdentity();
                return H;
            }
            for (int d = 0; d < 3; d++) {
                if (!is(q, d)) continue;
                const Eigen::Vector3d e = global(q, d);
                H += e * e.transpose();
            }
            for (auto r = by_row.equal_range(q); r.first != r.second; ++r.first) also_held(H, r.first->second);
            return H;
        };
        find(faces, [&](size_t k, int a, double *x) {
            for (size_t c = 0, at = 3 * (size_t)faces[k].nd[a]; c < 3; c++) x[c] = m.X[at + c] + (base ? base[at + c] : 0.0);
        }, held_at, [&](int nd) { return m.qn[(size_t)nd]; }, [&](auto &&two_nodes) { // of the equations
            for (const auto &row : m.C) {
                int a = -1, b = -1;
                bool two = true;
                for (const auto &t : row) {
                    const int q = t.first / 3;
                    if (a < 0 || q == a) a = q;
                    else if (b < 0 || q == b) b = q;
                    else two = false;
                }
                if (two && b >= 0) two_nodes(a, b);
            }
        }, m.ties);
    }
    static void also_held(Eigen::Matrix3d &H, const Eigen::Vector3d &d) // one more direction, whatever H has of it already
    {
        const Eigen::Vector3d e = d - H * d;
        if (e.norm() > 1e-6 * d.norm()) H += e * e.transpose() / e.squaredNorm();
    }
    // The faces of any part, each of them once for every side it is pressed from.
    // place(k, a, x): where node a of face k is. held_at(node): the sum of d d' of the directions held there, 3 x 3.
    // name(node), pairs(f): f(a, b) for every equation between two nodes alone, by their names (-1: none)
    // ties: nodes that follow the face of another part
    template <class Place, class Held, class Name, class Pairs>
    void find(const std::vector<Face> &loads, const Place &place, const Held &held_at, const Name &name, const Pairs &pairs, const std::vector<Model::TiePair> &ties = {})
    {
        static const int SIDE[3][3] = {{0, 1, 3}, {1, 2, 4}, {2, 0, 5}}; // nodes of a face: ends and middle, outside on the right of the way as seen against xi x eta
        static const double W[3] = {5.0 / 18, 8.0 / 18, 5.0 / 18};
        const size_t n = loads.size();
        struct Side { int a, b, face, side; };
        std::vector<Side> sides;
        sides.reserve(3 * n);
        for (size_t k = 0; k < n; k++)
            for (int e = 0; e < 3; e++) {
                const int a = loads[k].nd[SIDE[e][0]], b = loads[k].nd[SIDE[e][1]];
                sides.push_back({std::min(a, b), std::max(a, b), (int)k, e});
            }
        std::sort(sides.begin(), sides.end(), [](const Side &x, const Side &y) { return std::array<int, 4>{x.a, x.b, x.face, x.side} < std::array<int, 4>{y.a, y.b, y.face, y.side}; });
        // Corners of the faces that belong together: across the edges around a node, and along a free edge
        std::vector<int> up(3 * n);
        for (size_t i = 0; i < up.size(); i++) up[i] = (int)i;
        const auto root = [&](int i) { while (up[(size_t)i] != i) i = up[(size_t)i] = up[(size_t)up[(size_t)i]]; return i; };
        const auto corner = [&](const Side &s, int nd) { return 3 * s.face + (loads[(size_t)s.face].nd[SIDE[s.side][0]] == nd ? SIDE[s.side][0] : SIDE[s.side][1]); };
        typedef Eigen::Vector3d V3;
        typedef Eigen::Matrix3d M3;
        struct Piece {
            double x[3][3], t[3][3], w; // places and tangents at the Gauss points
            double ends[2][3];          // places of both ends
            int corner, end;            // of its face, at both ends
            int nd[3];                  // as in Edge
            bool live = true, mirror = false; // not held across; on a plane of symmetry
            M3 held = M3::Zero();       // the directions its nodes share as held ones
            V3 d = V3::Zero();          // mirror: normal of the plane
            int edge = -1;
        };
        std::vector<Piece> piece;
        for (size_t i = 0, j; i < sides.size(); i = j) {
            for (j = i + 1; j < sides.size() && sides[j].a == sides[i].a && sides[j].b == sides[i].b;) j++;
            for (size_t k = i + 1; k < j; k++)
                for (int nd : {sides[i].a, sides[i].b}) up[(size_t)root(corner(sides[k], nd))] = root(corner(sides[i], nd));
            // What runs from a to b closes against what runs from b to a
            const auto along = [&](const Side &s) { const Face &f = loads[(size_t)s.face]; return f.nd[SIDE[s.side][0]] == s.a ? f.p : -f.p; };
            double up_p = 0.0, down_p = 0.0;
            for (size_t k = i; k < j; k++) { const double p = along(sides[k]); (p > 0.0 ? up_p : down_p) += std::fabs(p); }
            const double shared = std::min(up_p, down_p);
            for (size_t k = i; k < j; k++) {
                const size_t f = (size_t)sides[k].face;
                const double all = along(sides[k]) > 0.0 ? up_p : down_p;
                if (loads[f].p == 0.0 || all - shared <= 1e-12 * all) continue; // p = 0: loads on one face that cancel
                const double p = loads[f].p * (1.0 - shared / all);
                const int *en = SIDE[sides[k].side];
                Edge E = {};
                E.face = sides[k].face;
                E.side = sides[k].side;
                Piece P;
                double x[3][3];
                for (int a = 0; a < 3; a++) {
                    E.nd[a] = loads[f].nd[en[a]];
                    place(f, en[a], x[a]);
                }
                for (int g = 0; g < 3; g++) {
                    const double s = at_gauss(g), d[3] = {4 * s - 3, 4 * s - 1, 4 - 8 * s};
                    double N[3];
                    shape(s, N);
                    for (int c = 0; c < 3; c++) P.x[g][c] = P.t[g][c] = 0.0;
                    for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) { P.x[g][c] += N[a] * x[a][c]; P.t[g][c] += d[a] * x[a][c]; }
                }
                P.w = p;
                std::copy(E.nd, E.nd + 3, P.nd);
                std::copy(&x[0][0], &x[0][0] + 6, &P.ends[0][0]);
                P.corner = 3 * sides[k].face + en[0];
                P.end = 3 * sides[k].face + en[1];
                const Eigen::SelfAdjointEigenSolver<M3> es(held_at(E.nd[0]) + held_at(E.nd[1]) + held_at(E.nd[2]));
                int dim = 0;
                for (int c = 0; c < 3; c++)
                    if (es.eigenvalues()[c] > 2.999) { P.d = es.eigenvectors().col(c); P.held += P.d * P.d.transpose(); dim++; }
                if (dim == 1) {
                    double along = 0.0;
                    for (const auto &t : P.t) { const V3 tv(t[0], t[1], t[2]); along = std::max(along, std::fabs(P.d.dot(tv)) / tv.norm()); }
                    P.live = along > 0.01;
                    V3 c[3];
                    for (int a = 0; a < 3; a++) place(f, a, c[a].data());
                    P.mirror = !P.live && std::fabs(P.d.dot((c[1] - c[0]).cross(c[2] - c[0]).normalized())) < 0.5;
                } else {
                    P.live = dim == 0;
                }
                if (P.live) { P.edge = (int)edge.size(); edge.push_back(E); }
                piece.push_back(P);
            }
        }

        if (edge.empty()) return;
        if (!ties.empty()) {
            std::unordered_map<int, const Model::TiePair *> tie; // slave ->
            for (const auto &tp : ties) if (!tp.back) tie[tp.slave] = &tp;
            std::vector<char> tied_on(piece.size());
            for (size_t i = 0; i < piece.size(); i++) tied_on[i] = !piece[i].mirror && tie.count(piece[i].nd[0]) && tie.count(piece[i].nd[1]) && tie.count(piece[i].nd[2]);
            const auto mid = [&](size_t i) { return V3(piece[i].x[1][0], piece[i].x[1][1], piece[i].x[1][2]); };
            const auto way = [&](size_t i) { return V3(piece[i].t[1][0], piece[i].t[1][1], piece[i].t[1][2]); };
            const auto beside = [&](size_t i, size_t k) { // the middle of k lies along i
                const V3 t = way(i), r = mid(k) - mid(i);
                const double s = r.dot(t) / t.squaredNorm();
                return std::fabs(s) < 0.501 && (r - s * t).norm() < 0.05 * t.norm();
            };
            std::vector<size_t> seam(piece.size()); // the pieces of a seam hang together from side to side
            for (size_t i = 0; i < seam.size(); i++) seam[i] = i;
            const auto first = [&](size_t i) { while (seam[i] != i) i = seam[i] = seam[seam[i]]; return i; };
            std::vector<char> met(piece.size(), 0);
            for (size_t i = 0; i < piece.size(); i++) {
                if (!tied_on[i]) continue;
                for (size_t k = 0; k < piece.size(); k++) {
                    if (tied_on[k] || piece[k].mirror || way(i).dot(way(k)) > -0.9 * way(i).norm() * way(k).norm() || !(beside(i, k) || beside(k, i))) continue;
                    seam[first(k)] = first(i);
                    met[i] = met[k] = 1;
                }
            }
            for (size_t i = 0; i + 1 < piece.size(); i++) // and along each side
                for (size_t k = i + 1; met[i] && k < piece.size(); k++)
                    if (met[k] && tied_on[i] == tied_on[k] && (piece[i].nd[1] == piece[k].nd[0] || piece[i].nd[0] == piece[k].nd[1])) seam[first(k)] = first(i);
            std::unordered_map<size_t, std::vector<size_t>> seams;
            for (size_t i = 0; i < piece.size(); i++) if (met[i]) seams[first(i)].push_back(i);
            std::vector<char> gone(piece.size(), 0);
            for (const auto &sm : seams) {
                double len[2] = {}, p[2] = {}, off[2] = {};
                std::unordered_map<int, int> count[2]; // of the end nodes
                for (size_t i : sm.second) {
                    const int side = tied_on[i];
                    len[side] += way(i).norm();
                    if (p[side] == 0.0) p[side] = piece[i].w;
                    off[side] = std::max(off[side], std::fabs(piece[i].w - p[side]));
                    for (int e = 0; e < 2; e++) count[side][piece[i].nd[e]]++;
                }
                struct End { V3 x; int corner; double l; bool start; };
                std::vector<End> at[2];
                for (size_t i : sm.second)
                    for (int e = 0; e < 2; e++)
                        if (count[(int)tied_on[i]][piece[i].nd[e]] == 1) at[(int)tied_on[i]].push_back({V3(piece[i].ends[e][0], piece[i].ends[e][1], piece[i].ends[e][2]), e ? piece[i].end : piece[i].corner, way(i).norm(), e == 0});
                const double most = std::max(std::fabs(p[0]), std::fabs(p[1])), shared = std::min(std::fabs(p[0]), std::fabs(p[1]));
                bool whole = std::fabs(len[0] - len[1]) < 0.02 * std::max(len[0], len[1]) && p[0] * p[1] > 0.0 && std::max(off[0], off[1]) <= 1e-9 * most && at[0].size() == at[1].size();
                std::vector<std::array<int, 2>> across;
                for (const End &a : at[1]) {
                    const End *to = nullptr;
                    for (const End &b : at[0]) if (a.start != b.start && (a.x - b.x).norm() < 0.05 * std::max(a.l, b.l)) to = &b;
                    whole = whole && to;
                    if (to) across.push_back({a.corner, to->corner});
                }
                if (whole) { // as in a mesh without the seam: the pressure both sides share closes there, and the way round goes on across it
                    for (const auto &c : across) up[(size_t)root(c[0])] = root(c[1]);
                    for (size_t i : sm.second) {
                        const double left = std::fabs(piece[i].w) - shared;
                        if (left > 1e-9 * most) piece[i].w = piece[i].w > 0.0 ? left : -left;
                        else gone[i] = 1;
                    }
                } else { // one way round for both sides
                    for (size_t i : sm.second) up[(size_t)root(piece[i].corner)] = root(piece[sm.second[0]].corner);
                }
            }
            std::vector<Edge> still;
            size_t n_left = 0;
            for (size_t i = 0; i < piece.size(); i++) {
                if (gone[i]) continue;
                Piece P = piece[i];
                if (P.edge >= 0) { still.push_back(edge[(size_t)P.edge]); P.edge = (int)still.size() - 1; }
                piece[n_left++] = P;
            }
            piece.resize(n_left);
            edge.swap(still);
            if (edge.empty()) return;
        }
        for (const Piece &P : piece) if (!P.mirror) up[(size_t)root(P.end)] = root(P.corner);
        if (tied(name, pairs)) { unclear = true; edge.clear(); return; }

        // The direction of every rim. A rim: pieces that hang together, first without the edges on planes of symmetry (0), then with them (1).
        struct Rim {
            double len = 0, all = 0, way = 0, apart = 0; // way: its length without the load; apart: how far its end planes are from one point
            V3 mid = V3::Zero(), area = V3::Zero(), out = V3::Zero(), N = V3::Zero();
            M3 tt = M3::Zero(), dd = M3::Zero(), held = M3::Zero(); // of the tangents; of the planes; of all held edges
            V3 dp = V3::Zero();                                     // where the planes lie
            bool live = false, good = false;
        };
        std::vector<int> of[2], group_of; // piece -> rim (-1: a mirror piece); rim of 0 -> rim of 1
        std::vector<Rim> rims[2];
        std::vector<std::array<int, 2>> ends(piece.size()); // the rims of 0 at both ends of a piece
        {
            std::vector<int> id(3 * n, -1);
            const auto number = [&](int c, std::vector<Rim> &R) { int &r = id[(size_t)root(c)]; if (r < 0) { r = (int)R.size(); R.emplace_back(); } return r; };
            for (size_t i = 0; i < piece.size(); i++) {
                ends[i] = {number(piece[i].corner, rims[0]), number(piece[i].end, rims[0])};
                of[0].push_back(piece[i].mirror ? -1 : ends[i][0]);
            }
            for (const Piece &P : piece) if (P.mirror) up[(size_t)root(P.end)] = root(P.corner);
            std::fill(id.begin(), id.end(), -1);
            group_of.assign(rims[0].size(), -1);
            for (size_t i = 0; i < piece.size(); i++) {
                const int g = number(piece[i].corner, rims[1]);
                of[1].push_back(g);
                group_of[(size_t)ends[i][0]] = group_of[(size_t)ends[i][1]] = g;
            }
        }
        for (int k = 0; k < 2; k++) {
            const auto each = [&](auto &&f) {
                for (size_t i = 0; i < piece.size(); i++)
                    for (int g = 0; g < 3; g++) {
                        if (of[k][i] < 0) continue;
                        const double *t = piece[i].t[g], *x = piece[i].x[g];
                        const V3 tv(t[0], t[1], t[2]);
                        f(rims[k][(size_t)of[k][i]], piece[i], V3(x[0], x[1], x[2]), tv, W[g] * piece[i].w, tv.norm());
                    }
            };
            each([](Rim &r, const Piece &, const V3 &x, const V3 &, double w, double l) { r.len += std::fabs(w) * l; r.way += l; r.mid += std::fabs(w) * l * x; });
            for (Rim &r : rims[k]) if (r.len > 0.0) r.mid /= r.len;
            for (size_t i = 0; i < piece.size(); i++) {
                const Piece &P = piece[i];
                if (!P.live && of[1][i] >= 0) rims[1][(size_t)of[1][i]].held += k == 1 ? P.held : M3::Zero();
                if (!P.mirror) continue;
                const V3 x(P.x[1][0], P.x[1][1], P.x[1][2]);
                for (int e = 0; e < 2 - k; e++) {
                    Rim &r = rims[k][(size_t)(k == 0 ? ends[i][(size_t)e] : of[1][i])];
                    r.dd += P.d * P.d.transpose();
                    r.dp += P.d * P.d.dot(x - r.mid);
                }
            }
            for (Rim &r : rims[k]) r.mid += inverse(r.dd) * r.dp; // a point on the planes, about which area and mirror image agree
            for (size_t i = 0; k == 0 && i < piece.size(); i++) {
                if (!piece[i].mirror) continue;
                const V3 x(piece[i].x[1][0], piece[i].x[1][1], piece[i].x[1][2]);
                for (int e : ends[i]) { Rim &r = rims[0][(size_t)e]; r.apart = std::max(r.apart, std::fabs(piece[i].d.dot(x - r.mid))); }
            }
            each([](Rim &r, const Piece &P, const V3 &x, const V3 &t, double w, double l) {
                const V3 a = (x - r.mid).cross(t);
                r.area += w * a;
                r.all += std::fabs(w) * a.norm();
                if (!P.live) return;
                r.live = true;
                r.out += w * t; // x N: what a shift meets
                r.tt += std::fabs(w) / l * t * t.transpose();
            });
        }
        for (int k = 0; k < 2; k++)
            for (size_t i = 0; i < rims[k].size(); i++) {
                Rim &r = rims[k][i];
                r.good = !r.live || (r.apart <= 1e-3 * r.way && direction(r.dd, r.area, r.all, r.tt, r.N) &&
                                     no_work(rims[1][k == 0 ? (size_t)group_of[i] : i].held, r.N, r.out.cross(r.N), r.len));
            }
        std::vector<char> together(rims[1].size(), 0);
        for (size_t i = 0; i < rims[0].size(); i++) if (!rims[0][i].good) together[(size_t)group_of[i]] = 1;
        for (size_t i = 0; i < together.size(); i++) if (together[i] && !rims[1][i].good) { unclear = true; edge.clear(); return; }
        for (size_t i = 0; i < piece.size(); i++) {
            if (!piece[i].live) continue;
            const V3 &nn = together[(size_t)of[1][i]] ? rims[1][(size_t)of[1][i]].N : rims[0][(size_t)of[0][i]].N;
            for (int g = 0; g < 3; g++) {
                const double *t = piece[i].t[g];
                const V3 o = V3(t[0], t[1], t[2]).cross(nn); // times the length
                const double w = 0.5 * piece[i].w * W[g];
                static const int I[6] = {0, 1, 2, 0, 0, 1}, J[6] = {0, 1, 2, 1, 2, 2};
                for (int c = 0; c < 6; c++) edge[(size_t)piece[i].edge].s[g][c] = (float)(w * (nn[I[c]] * o[J[c]] + o[I[c]] * nn[J[c]]));
            }
        }
    }

    // y += scale x this x u, 3 values per node; held: values that are zero in u and stay as they are in y, or none
    void add(const double *u, double *y, double scale, const char *held = nullptr) const
    {
        double N[3][3];
        for (int g = 0; g < 3; g++) shape(at_gauss(g), N[g]);
        for (const Edge &e : edge)
            for (int g = 0; g < 3; g++) {
                double v[3] = {};
                for (int a = 0; a < 3; a++)
                    for (int c = 0; c < 3; c++) {
                        const size_t i = 3 * (size_t)e.nd[a] + (size_t)c;
                        if (!held || !held[i]) v[c] += N[g][a] * u[i];
                    }
                const float *s = e.s[g];
                const double f[3] = {s[0] * v[0] + s[3] * v[1] + s[4] * v[2], s[3] * v[0] + s[1] * v[1] + s[5] * v[2], s[4] * v[0] + s[5] * v[1] + s[2] * v[2]};
                for (int a = 0; a < 3; a++)
                    for (int c = 0; c < 3; c++) {
                        const size_t i = 3 * (size_t)e.nd[a] + (size_t)c;
                        if (!held || !held[i]) y[i] += scale * N[g][a] * f[c];
                    }
            }
    }

    static int free_part(const Eigen::Matrix3d &dd, Eigen::Matrix3d &F) // F: onto what is across all d of dd = sum of d d'; returns its dimension
    {
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(dd);
        int k = 0;
        F.setZero();
        for (int c = 0; c < 3; c++)
            if (es.eigenvalues()[c] <= 1e-6 * dd.trace()) { F += es.eigenvectors().col(c) * es.eigenvectors().col(c).transpose(); k++; }
        return k;
    }
    static Eigen::Matrix3d inverse(const Eigen::Matrix3d &dd) // of the part that is not zero
    {
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(dd);
        Eigen::Matrix3d R = Eigen::Matrix3d::Zero();
        for (int c = 0; c < 3; c++)
            if (es.eigenvalues()[c] > 1e-6 * dd.trace()) R += es.eigenvectors().col(c) * es.eigenvectors().col(c).transpose() / es.eigenvalues()[c];
        return R;
    }
    // The normal of the area a rim goes round, in the planes of symmetry dd it ends at
    static bool direction(const Eigen::Matrix3d &dd, const Eigen::Vector3d &area, double all, const Eigen::Matrix3d &tt, Eigen::Vector3d &N)
    {
        Eigen::Matrix3d F;
        const int dim = free_part(dd, F);
        if (dim == 0) return false;
        N = F * area;
        if (dim == 1 || N.norm() < 0.1 * all) { // the parts of the area cancel, as with p beside -p: a flat rim still has its normal
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(F * tt * F + 4.0 * tt.trace() * (Eigen::Matrix3d::Identity() - F));
            if (dim > 1 && (es.eigenvalues()[1] < 1e-3 * tt.trace() || es.eigenvalues()[0] > 1e-3 * es.eigenvalues()[1])) return false;
            N = es.eigenvectors().col(0);
        }
        N.normalize();
        return true;
    }
    static bool no_work(const Eigen::Matrix3d &held, const Eigen::Vector3d &N, const Eigen::Vector3d &out, double len)
    {
        Eigen::Matrix3d F;
        free_part(held, F);
        return (F * (N * out.transpose() + out * N.transpose()) * F).norm() < 1e-3 * len;
    }
    // Equations that tie the three nodes of an edge to nodes of other edges, each to its own
    template <class Name, class Pairs>
    bool tied(const Name &name, const Pairs &pairs) const
    {
        std::vector<int> other; // -2: on no edge
        for (const Edge &e : edge)
            for (int v : e.nd) {
                const int q = name(v);
                if (q < 0) continue;
                if ((size_t)q >= other.size()) other.resize((size_t)q + 1, -2);
                other[(size_t)q] = -1;
            }
        const auto on = [&](int q) { return q >= 0 && (size_t)q < other.size() && other[(size_t)q] != -2; };
        pairs([&](int a, int b) { if (on(a) && on(b)) { other[(size_t)a] = b; other[(size_t)b] = a; } });
        for (const Edge &e : edge) {
            int o[3];
            for (int k = 0; k < 3; k++) { const int q = name(e.nd[k]); o[k] = q < 0 ? -1 : other[(size_t)q]; }
            if (o[0] >= 0 && o[1] >= 0 && o[2] >= 0 && o[0] != o[1] && o[1] != o[2] && o[0] != o[2]) return true;
        }
        return false;
    }
    static void shape(double s, double *N) // ends, middle
    {
        N[0] = (1 - s) * (1 - 2 * s);
        N[1] = s * (2 * s - 1);
        N[2] = 4 * s * (1 - s);
    }
    static double at_gauss(int g) { return 0.5 + (g - 1) * 0.387298334620742; } // of 0..1, exact to degree 5
};

} // namespace fs
