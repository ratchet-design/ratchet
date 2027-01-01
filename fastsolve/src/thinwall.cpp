#include "thinwall.hpp"
#include "buckle.hpp"
#include "elastic.hpp"
#include "free_edges.hpp"
#include "results.hpp"
#include "thin_beam.hpp"
#include "thin_core.hpp"
#include "thin_shell.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <omp.h>
#include <set>
#include <unordered_map>
#include <utility>

namespace fs {
using namespace thin;

namespace {
double seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

using Supports = std::map<std::pair<int, int>, double>; // (node, dof 0..5) -> value

struct Loads {
    std::map<std::pair<int, int>, double> point; // (node, dof 0..5)
    std::map<std::pair<int, int>, double> face;  // (shell, 0 bottom or 1 top), (beam, 0 or 1 = its direction 1 or 2) -> pressure
    std::map<std::string, std::vector<Deck::Dload>> body;
};
// The place of a number: a table when the numbers lie close together.
class Places {
public:
    void reserve(size_t count, int64_t largest)
    {
        if (largest >= 0 && (uint64_t)largest < 4 * (uint64_t)count + 1000) table_.assign((size_t)largest + 1, -1);
    }
    bool put(int64_t id, int k) // false: the number is there already
    {
        if (id < 0 || (size_t)id >= table_.size()) return rest_.emplace(id, k).second;
        int &t = table_[(size_t)id];
        if (t >= 0) return false;
        t = k;
        return true;
    }
    int find(int64_t id) const // -1: not there
    {
        if (id >= 0 && (size_t)id < table_.size()) return table_[(size_t)id];
        const auto it = rest_.find(id);
        return it == rest_.end() ? -1 : it->second;
    }

private:
    std::vector<int> table_;
    std::unordered_map<int64_t, int> rest_;
};
struct State { // what the stresses of a solution are made of
    std::vector<double> shell;    // 54 per shell: the tensors at its nine points
    std::vector<BeamForces> beam; // of both ends of every beam
    std::vector<BeamShape> at;    // where the beams are, if they have moved: the forces are in these axes
};
using Terms = std::vector<std::pair<double, ElementMatrix>>;
struct LoadEdges { // what makes the pressures keep their direction at the free edges of the loaded area (free_edges.hpp)
    std::vector<std::pair<int, int>> face; // (shell, side) of the faces of `shells`
    FreeEdges shells;
    std::vector<int> first;                // the edges of every shell: first[e] .. first[e + 1]
    std::vector<std::array<double, 18>> beams; // a matrix for each end of every beam; empty: no beam is loaded
    bool unclear = false;                  // there is no clear direction
};

class ThinModel {
public:
    explicit ThinModel(const Deck &d);

    // The deck's nodes and elements for the result writers.
    Model outline() const;
    int n_nodes() const { return (int)nodes_.size(); }
    int n_shells() const { return (int)shape_.size(); }
    int n_beams() const { return (int)beams_.size(); }
    std::string kind; // "shell elements", for messages

    void step_supports(size_t s, Supports &sup) const; // the running supports go over to those of step s
    void step_loads(size_t s, Loads &l) const;
    Conditions conditions(const Supports &sup);  // also finds the motions that nothing resists and stops them
    Vec forces(const Loads &l, const Vec *moved = nullptr) const; // on all unknowns; moved: where the part is, for the pressures
    void check_idle(const Vec &f) const;         // a load on a motion that nothing resists is an error
    int rigid_motions(const Conditions &c, const Sym &A, std::string *what = nullptr) const; // how many the conditions leave to the part
    void rigid_at(int i, double r[6]) const;     // 3 translations, 3 rotations about the origin, at the unknown i
    // The forces that the elements put on all unknowns at the solution u for the loads f: where nothing holds an unknown
    // they are its load, and only the elements at the others are computed.
    void inner_forces(const Conditions &c, const Vec &u, const Vec &f, Vec &out) const;

    // The elements in el: shells, beams, springs, and the nodes where beams meet.
    ElementMatrix stiffness(const Vec *moved = nullptr) const; // moved: of the part that has moved so far
    ElementTimes stiffness_times(const Vec *moved = nullptr) const; // of the shells
    ElementMatrix mass(bool even = false) const; // even: as if the density were 1 everywhere
    ElementMatrix geometric(const State &S) const;
    // of the pressures, which turn with the element. edges: they keep their direction at the free edges of the loaded area
    ElementMatrix follower(const Loads &l, const Vec &u, std::shared_ptr<const LoadEdges> edges = nullptr) const;
    std::shared_ptr<const LoadEdges> load_edges(const Loads &l, const Vec &u, const Supports &sup) const;
    bool spins(const Loads &l) const;
    ElementMatrix softening(const Loads &l) const; // what a rotating mass takes off the stiffness: its pull grows on the way out
    // more: what the elements feel besides their stiffness (a factor and a matrix each), l: the loads along them.
    // With moved and pre, the displacements and the state of a preload, u is what happens on top of it.
    State state(const Vec &u, const Loads *l, const Terms &more = {}, const Vec *moved = nullptr, const State *pre = nullptr) const;
    // 6 per node, where the von Mises stress of the section is largest. at, both: also bottom and top, 12 for each group of elements and each end of a beam (twice the same), and their nodes
    void nodal_stress(const State &S, Vec &out, std::vector<int> *at = nullptr, std::vector<double> *both = nullptr) const;
    void displacement(const Vec &u, Vec &out) const; // 3 per node
    void reactions(const Vec &f, Vec &out) const;    // 3 per node, from the forces on all unknowns
    bool has_springs() const { return !sticks_.empty(); }
    double slowest(bool even = false) const; // rough lower bound of the first elastic omega^2 of the free part; even: with density 1
    void need_density() const;
    // The unknowns of the midside nodes of the shells as sums over those of the corners, for TwoLevel
    std::function<void(int, Row &)> midsides() const;
    double flatness() const; // edge / thickness that one shell in a hundred exceeds

    Elements el;
    int n = 0; // unknowns: those of the groups, then those of the nodes

private:
    struct Node {
        int first = -1, groups = 0;     // its shell groups
        int w = -1, th = -1, al = -1;   // own translations, rotations, expansion
        int axes = -1;                  // *TRANSFORM
        bool beam = false;              // a beam ends here
        bool turns = false;             // ROT NODE of a rigid body: its translations are rotations
    };
    // The elements at a node whose normals are within 20 degrees share one line through the thickness.
    struct Group {
        int node;
        double n[3], t, off;
        bool corner, loose; // loose: an element with assumed strains meets here
        int m, d, c;        // unknowns; c = -1 at a midside
    };
    struct Mat { double E = 0, nu = 0, rho = -1; std::string name; bool plain = true; double C[36]; }; // C: in its own axes, when not isotropic
    struct Beam { int a, b, mat, sort; BeamShape s; }; // sort: its *BEAM SECTION
    struct Joint { int node; std::vector<std::pair<int, int>> ends; }; // (beam, 0 or 1)
    struct Stick { Row row; double k; };

    const Deck &d_;
    std::vector<Node> nodes_;
    Places ix_, elem_ix_;            // nodes; elements: shells, then beams. Those of one number follow each other
    std::vector<char> more_;         // beam: the next one has the same number
    int numbered_ = 0;               // elements of the deck
    std::vector<int> conn_, grp_; // 6 per shell
    std::vector<ShellShape> shape_;
    std::vector<int> mat_, orient_; // of every shell; orient_: -1 none
    std::vector<Mat> mats_;
    std::vector<Group> groups_;
    std::vector<int> own_; // the nodes with unknowns of their own
    std::vector<std::array<double, 9>> axes_; // rows: the three axes
    std::vector<Stick> sticks_;
    std::vector<BeamSection> sorts_;
    std::vector<Beam> beams_;
    std::vector<Joint> joints_;
    std::vector<std::pair<std::string, Row>> idle_; // motions that nothing resists

    int node(int64_t id, const char *what) const;
    std::vector<int> nodes_of(const std::string &name, const char *what) const;
    std::vector<int> elements_of(const std::string &name, const char *what) const;
    const double *x(int k) const { return &d_.X[3 * (size_t)k]; }
    std::string name(int k) const { return std::to_string(d_.nid[(size_t)k]); }
    int material(const std::string &name, const std::string &where, bool isotropic) const;
    ShellLaw law(int e, double C[9][36]) const;
    void sections();
    void beam_sections();
    void lines();
    void read_axes();
    void edges_of_symmetry();
    void springs();
    void drills();
    std::vector<double> beam_loads(const Loads &l, const Vec *moved = nullptr) const; // 12 per beam
    BeamShape beam_at(int i, const Vec &u) const; // after the displacements u
    void beam_ends(const Loads &l, const Vec &u, const std::function<Eigen::Matrix3d(int)> &held_at, const std::vector<std::array<int, 2>> &pairs, LoadEdges &out) const;
    Row shift(int k, const double *a) const; // translation along a
    Row turn(int k, const double *a) const;  // rotation about a; empty: about the normal of a smooth shell
    Row motion(int k, int dof) const;        // dof 0..5 in the axes of the node
    void axis(int k, int c, double *a) const;
    void stop_idle(Conditions &c);
};

int ThinModel::node(int64_t id, const char *what) const
{
    const int k = ix_.find(id);
    if (k < 0) fail(std::string(what) + ": node " + std::to_string(id) + " does not exist");
    return k;
}
bool number(const std::string &s, int64_t &id)
{
    char *end;
    id = std::strtoll(s.c_str(), &end, 10);
    return !s.empty() && !*end;
}
std::vector<int> ThinModel::nodes_of(const std::string &name, const char *what) const
{
    std::vector<int> v;
    const auto it = d_.nsets.find(name);
    int64_t id;
    if (it != d_.nsets.end()) for (int64_t i : it->second) v.push_back(node(i, what));
    else if (number(name, id)) v.push_back(node(id, what));
    else fail(std::string(what) + ": node set '" + name + "' does not exist");
    return v;
}
std::vector<int> ThinModel::elements_of(const std::string &name, const char *what) const
{
    std::vector<int> v;
    auto put = [&](int64_t id) {
        int e = elem_ix_.find(id);
        if (e < 0) fail(std::string(what) + ": element " + std::to_string(id) + " is not one of the " + kind);
        v.push_back(e);
        for (; e >= n_shells() && more_[(size_t)(e - n_shells())]; e++) v.push_back(e + 1);
    };
    const auto it = d_.elsets.find(name);
    int64_t id;
    if (it != d_.elsets.end()) for (int64_t i : it->second) put(i);
    else if (number(name, id)) put(id);
    else fail(std::string(what) + ": element set '" + name + "' does not exist");
    return v;
}

ThinModel::ThinModel(const Deck &d) : d_(d)
{
    kind = d.beam_elems.empty() ? "shell elements" : d.shell_eid.empty() ? "beam elements" : "shell and beam elements";
    // what they do not have
    if (!d.conn.empty()) fail(kind + " and solid elements in one model are not supported");
    if (!d.contacts.empty()) fail("contact between " + kind + " is not supported");
    if (!d.ties.empty()) fail("*TIE between " + kind + " is not supported");
    if (!d.init_temp.empty()) fail("temperatures are not supported with " + kind);
    for (const auto &so : d.step_opts) {
        if (so.nlgeom) fail("*STEP, NLGEOM is not supported with " + kind);
        if (so.heat_transfer || so.coupled) fail("heat transfer is not supported with " + kind);
        if (so.has_temperature) fail("temperatures are not supported with " + kind);
        if (!so.model_changes.empty()) fail("*MODEL CHANGE is not supported with " + kind);
        if (so.has_inherent) fail("*INHERENT STRAIN is not supported with " + kind);
        for (const auto &b : so.bound)
            if (b.hold) fail("*BOUNDARY, FIXED is not supported with " + kind);
        for (const auto &b : so.bound)
            if (!b.amp.empty()) fail("*AMPLITUDE is not supported with " + kind);
        for (const auto &l : so.dloads)
            if (!l.amp.empty()) fail("*AMPLITUDE is not supported with " + kind);
    }
    for (const auto &st : d.steps)
        for (const auto &c : st)
            if (!c.amp.empty()) fail("*AMPLITUDE is not supported with " + kind);

    const int nn = (int)d.nid.size();
    nodes_.resize((size_t)nn);
    ix_.reserve((size_t)nn, nn ? *std::max_element(d.nid.begin(), d.nid.end()) : -1);
    for (int k = 0; k < nn; k++)
        if (!ix_.put(d.nid[(size_t)k], k)) fail("node " + name(k) + " is defined twice");
    const size_t ns = d.shell_eid.size();
    int64_t largest = -1;
    for (int64_t id : d.shell_eid) largest = std::max(largest, id);
    for (const auto &b : d.beam_elems) largest = std::max<int64_t>(largest, b.eid);
    elem_ix_.reserve(ns + d.beam_elems.size(), largest);
    auto put = [&](int64_t id, size_t e) {
        if (!elem_ix_.put(id, (int)e)) fail("element " + std::to_string(id) + " is defined twice");
        numbered_++;
    };
    for (size_t e = 0; e < ns; e++) put(d.shell_eid[e], e);
    for (const auto &b : d.beam_elems) {
        if (b.second) more_.back() = 1;
        else put(b.eid, ns + beams_.size());
        more_.push_back(0);
        beams_.push_back({node(b.a, "*ELEMENT, TYPE=B3"), node(b.b, "*ELEMENT, TYPE=B3"), -1, -1, {}});
        beams_.back().s.slender = b.slender;
        nodes_[(size_t)beams_.back().a].beam = nodes_[(size_t)beams_.back().b].beam = true;
    }
    conn_.resize(6 * ns);
    for (size_t i = 0; i < conn_.size(); i++) conn_[i] = node(d.shell_conn[i], "*ELEMENT, TYPE=S6");
    shape_.resize(ns);
    mat_.assign(ns, -1);
    orient_.assign(ns, -1);
    for (const auto &m : d_.materials) {
        Mat o;
        o.name = m.name;
        o.E = m.E;
        o.nu = m.nu;
        if (m.has_density) o.rho = m.density;
        if (m.elastic_type != 0 && m.elastic.size() == 1) {
            Model::MatProps p;
            p.elastic_type = m.elastic_type;
            p.elastic = m.elastic;
            material_matrix(p, 0, o.C);
            o.plain = false;
        }
        mats_.push_back(o);
    }
    lap("numbers");
    read_axes();
    sections();
    lap("sections");
    beam_sections();
    lines();
    springs();
    drills();
    lap("lines");
    std::map<int, size_t> at; // where beams meet, and no shell
    for (size_t b = 0; b < beams_.size(); b++)
        for (int e = 0; e < 2; e++) {
            const int k = e ? beams_[b].b : beams_[b].a;
            if (nodes_[(size_t)k].first >= 0) continue;
            const auto it = at.emplace(k, joints_.size());
            if (it.second) joints_.push_back({k, {}});
            joints_[it.first->second].ends.push_back({(int)b, e});
        }
    joints_.erase(std::remove_if(joints_.begin(), joints_.end(), [](const Joint &j) { return j.ends.size() < 2; }), joints_.end());
    for (const Joint &j : joints_) {
        const int th = nodes_[(size_t)j.node].th, q[3] = {th, th + 1, th + 2};
        el.add(q, 3);
    }
}

int ThinModel::material(const std::string &name, const std::string &where, bool isotropic) const
{
    size_t k = 0;
    while (k < d_.materials.size() && d_.materials[k].name != name) k++;
    if (k == d_.materials.size()) fail(where + ": material '" + name + "' does not exist");
    const auto &m = d_.materials[k];
    if (!m.has_elastic) fail("material '" + m.name + "' has no *ELASTIC");
    if (isotropic && m.elastic_type != 0) fail("material '" + m.name + "': beam elements need an isotropic *ELASTIC");
    if (m.elastic.size() > 1) fail("material '" + m.name + "': " + kind + " need one *ELASTIC row");
    if (m.has_plastic || m.has_hyperelastic) fail("material '" + m.name + "': " + kind + " are only supported with elastic materials");
    return (int)k;
}

void ThinModel::beam_sections()
{
    sorts_.resize(d_.beam_profiles.size()); // the beams point to them
    for (size_t p = 0; p < sorts_.size(); p++) {
        const auto &s = d_.beam_profiles[p];
        const int m = material(s.material, s.where + ": *BEAM SECTION", true);
        BeamSection &c = sorts_[p];
        c.kind = s.shape == "RECT" ? BeamSection::RECT : s.shape == "CIRC" ? BeamSection::CIRC : s.shape == "PIPE" ? BeamSection::PIPE : BeamSection::BOX;
        c.a = s.a;
        c.b = s.b;
        c.wall = s.wall;
        c.finish(mats_[(size_t)m].nu);
        for (int e : elements_of(s.elset, "*BEAM SECTION")) {
            const int i = e - n_shells();
            if (i < 0) fail(s.where + ": *BEAM SECTION: element " + std::to_string(d_.shell_eid[(size_t)e]) + " is a shell element");
            Beam &b = beams_[(size_t)i];
            b.mat = m;
            b.sort = (int)p;
        }
    }
    for (size_t i = 0; i < beams_.size(); i++) {
        Beam &b = beams_[i];
        const std::string who = "beam element " + std::to_string(d_.beam_elems[i].eid);
        if (b.sort < 0) fail(who + " has no *BEAM SECTION");
        const auto &s = d_.beam_profiles[(size_t)b.sort];
        const double v[3] = {x(b.b)[0] - x(b.a)[0], x(b.b)[1] - x(b.a)[1], x(b.b)[2] - x(b.a)[2]};
        if (!(dot(v, v) > 0)) fail(who + " has no length");
        if (!beam_shape(x(b.a), x(b.b), s.dir, -s.off[0] * s.a, -s.off[1] * s.b, b.s)) fail(who + ": the direction 1 of its *BEAM SECTION is parallel to the beam; give another one");
        b.s.s = &sorts_[(size_t)b.sort];
    }
}

void ThinModel::sections()
{
    std::vector<double> t(shape_.size(), 0.0), off(shape_.size(), 0.0);
    for (const auto &s : d_.shell_sections) {
        const int k = material(s.material, s.where + ": *SHELL SECTION", false);
        int o = -1;
        if (!s.orientation.empty()) {
            const auto it = std::find_if(d_.orientations.begin(), d_.orientations.end(), [&](const auto &q) { return q.name == s.orientation; });
            if (it == d_.orientations.end()) fail(s.where + ": *SHELL SECTION: orientation '" + s.orientation + "' does not exist");
            o = (int)(it - d_.orientations.begin());
        }
        for (int e : elements_of(s.elset, "*SHELL SECTION")) {
            if (e >= n_shells()) fail(s.where + ": *SHELL SECTION: element " + std::to_string(d_.beam_elems[(size_t)(e - n_shells())].eid) + " is a beam element");
            mat_[(size_t)e] = k;
            orient_[(size_t)e] = o;
            t[(size_t)e] = s.thickness;
            off[(size_t)e] = s.offset;
        }
    }
    for (size_t e = 0; e < shape_.size(); e++)
        if (mat_[e] < 0) fail("element " + std::to_string(d_.shell_eid[e]) + " has no *SHELL SECTION");

    // normals at the nodes of every element
    static const double at[6][2] = {{0, 0}, {1, 0}, {0, 1}, {.5, 0}, {.5, .5}, {0, .5}};
    NoInitVec<std::array<double, 3>> nrm(conn_.size());
    double N[6][15], dN[6][15][3];
    for (int k = 0; k < 6; k++) shell_field(at[k][0], at[k][1], 0, N[k], dN[k]);
    const int ne = n_shells();
    int bad = ne; // the first one that is wrong
#pragma omp parallel for schedule(static) reduction(min : bad)
    for (int e = 0; e < ne; e++) {
        const double *xs[6];
        for (int i = 0; i < 6; i++) xs[i] = x(conn_[6 * (size_t)e + (size_t)i]);
        for (int k = 0; k < 6; k++) {
            double a[3] = {}, b[3] = {}, *v = nrm[6 * (size_t)e + (size_t)k].data();
            for (int i = 0; i < 6; i++)
                for (int c = 0; c < 3; c++) {
                    a[c] += dN[k][i][0] * xs[i][c];
                    b[c] += dN[k][i][1] * xs[i][c];
                }
            cross(a, b, v);
            if (!(unit(v) > 0)) bad = std::min(bad, e);
        }
    }
    if (bad < ne) fail("shell element " + std::to_string(d_.shell_eid[(size_t)bad]) + " has no area");
    std::vector<int> hp(nodes_.size() + 2, 0), here(conn_.size()); // 6 e + place, node after node
    for (int k : conn_) hp[(size_t)k + 2]++;
    for (size_t i = 2; i < hp.size(); i++) hp[i] += hp[i - 1];
    for (size_t i = 0; i < conn_.size(); i++) here[(size_t)hp[(size_t)conn_[i] + 1]++] = (int)i;
    grp_.assign(conn_.size(), -1);
    groups_.reserve(nodes_.size() + nodes_.size() / 8);
    const double close = std::cos(20 * std::acos(-1.0) / 180);
    for (size_t i = 0; i < nodes_.size(); i++) {
        const int h0 = hp[i], h1 = hp[i + 1];
        nodes_[i].first = h0 == h1 ? -1 : (int)groups_.size();
        for (int left = h0; left < h1; left++) {
            const int p = here[(size_t)left];
            if (grp_[(size_t)p] >= 0) continue;
            Group g{(int)i, {0, 0, 0}, t[(size_t)p / 6], off[(size_t)p / 6], p % 6 < 3, false, -1, -1, -1};
            for (int k = left; k < h1; k++) {
                const int q = here[(size_t)k];
                if (grp_[(size_t)q] >= 0 || t[(size_t)q / 6] != g.t || off[(size_t)q / 6] != g.off || dot(nrm[(size_t)q].data(), nrm[(size_t)p].data()) <= close) continue;
                if ((q % 6 < 3) != g.corner) fail("node " + name((int)i) + " is a corner of one shell element and a midside node of another");
                grp_[(size_t)q] = (int)groups_.size();
                for (int c = 0; c < 3; c++) g.n[c] += nrm[(size_t)q][(size_t)c];
            }
            unit(g.n);
            groups_.push_back(g);
            nodes_[i].groups++;
        }
    }
    edges_of_symmetry();
#pragma omp parallel for schedule(static) reduction(min : bad)
    for (int i = 0; i < ne; i++) {
        const size_t e = (size_t)i;
        double longest = 0, dv[9];
        for (int k = 0; k < 3; k++) {
            const double *a = x(conn_[6 * e + (size_t)k]), *b = x(conn_[6 * e + (size_t)((k + 1) % 3)]);
            const double v[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            longest = std::max(longest, std::sqrt(dot(v, v)));
        }
        ShellShape &s = shape_[e];
        s.blend = shell_blend(longest, t[e]);
        for (int k = 0; k < 6; k++) {
            const Group &g = groups_[(size_t)grp_[6 * e + (size_t)k]];
            for (int c = 0; c < 3; c++) {
                s.m[k][c] = x(g.node)[c] - g.off * g.t * g.n[c];
                s.d[k][c] = 0.5 * g.t * g.n[c];
            }
        }
        if (!shell_volumes(s, dv)) bad = std::min(bad, i);
    }
    if (bad < ne) fail("shell element " + std::to_string(d_.shell_eid[(size_t)bad]) + " is turned inside out: too curved for its thickness");
    for (size_t i = 0; i < grp_.size(); i++)
        if (shape_[i / 6].blend > 0.5) groups_[(size_t)grp_[i]].loose = true;
}

void ThinModel::read_axes()
{
    for (const auto &t : d_.transforms)
        for (int k : nodes_of(t.nset, "*TRANSFORM")) {
            std::array<double, 9> q;
            double *e1 = &q[0], *e2 = &q[3], *e3 = &q[6];
            if (!t.cylindrical) {
                for (int c = 0; c < 3; c++) e1[c] = t.a[c];
                if (!(unit(e1) > 0)) fail("*TRANSFORM, TYPE=R: point a must be non-zero");
                const double p = dot(t.b, e1);
                for (int c = 0; c < 3; c++) e2[c] = t.b[c] - p * e1[c];
                if (!(unit(e2) > 1e-15)) fail("*TRANSFORM, TYPE=R: points a and b must not be collinear");
                cross(e1, e2, e3);
            } else {
                double r[3];
                for (int c = 0; c < 3; c++) { e3[c] = t.b[c] - t.a[c]; r[c] = x(k)[c] - t.a[c]; }
                if (!(unit(e3) > 0)) fail("*TRANSFORM, TYPE=C: axis points a and b must be distinct");
                const double far = std::sqrt(dot(r, r));
                auto radial = [&]() {
                    const double p = dot(r, e3);
                    for (int c = 0; c < 3; c++) e1[c] = r[c] - p * e3[c];
                    return unit(e1);
                };
                if (!(radial() > 1e-12 * std::max(1.0, far))) { // on the axis
                    const bool along_x = std::fabs(e3[0]) >= 0.9;
                    r[0] = along_x ? 0 : 1;
                    r[1] = along_x ? 1 : 0;
                    r[2] = 0;
                    radial();
                }
                cross(e3, e1, e2);
            }
            nodes_[(size_t)k].axes = (int)axes_.size();
            axes_.push_back(q);
        }
}

// Two rotations held: the normal stays in their plane. That is an edge of symmetry when it also starts there. The elements
// of one side alone give a normal that misses the plane by the error of the net (up to 2 degrees), and the half would be
// another part than the whole: a thin tube under pressure bends towards such an edge. Where two such edges meet, all
// rotations are held and only the way along the normal is free.
void ThinModel::edges_of_symmetry()
{
    Supports sup;
    step_supports(0, sup);
    for (auto it = sup.begin(); it != sup.end();) {
        const int k = it->first.first;
        bool held[6] = {};
        for (; it != sup.end() && it->first.first == k; ++it) held[it->first.second] = true;
        const int ways = held[0] + held[1] + held[2], turns = held[3] + held[4] + held[5];
        if (turns < 2 || (turns == 3 && ways != 2)) continue;
        const Node &v = nodes_[(size_t)k];
        for (int j = v.first; v.first >= 0 && j < v.first + v.groups; j++) {
            double *n = groups_[(size_t)j].n, to[3] = {};
            for (int i = 0; i < 3; i++) {
                if (turns == 2 ? !held[3 + i] : held[i]) continue;
                double a[3];
                axis(k, i, a);
                const double p = dot(a, n);
                for (int c = 0; c < 3; c++) to[c] += p * a[c];
            }
            if (unit(to) > 0.9993908270190958) std::copy(to, to + 3, n); // cos 2 degrees
        }
    }
}

double ThinModel::flatness() const
{
    std::vector<double> v(shape_.size());
    for (size_t e = 0; e < v.size(); e++) {
        for (int k = 0; k < 3; k++) {
            const double *a = x(conn_[6 * e + (size_t)k]), *b = x(conn_[6 * e + (size_t)((k + 1) % 3)]);
            const double s[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            v[e] = std::max(v[e], std::sqrt(dot(s, s)));
        }
        v[e] /= groups_[(size_t)grp_[6 * e]].t;
    }
    if (v.empty()) return 1e300;
    const auto at = v.begin() + (std::ptrdiff_t)(v.size() - 1 - v.size() / 100);
    std::nth_element(v.begin(), at, v.end());
    return *at;
}

// Along a side with the ends 0 and 1, the length L and the direction s a bent sheet follows a cubic: its middle lies
// L / 8 (slope 0 - slope 1) above the mean, and the slope there is 3/2 (w1 - w0) / L - (slope 0 + slope 1) / 4. d is half the
// thickness along the normal n, so slope = -2/t s.d. A thick sheet also shears, which takes the part f of the second one away.
std::function<void(int, Row &)> ThinModel::midsides() const
{
    std::vector<int> side(groups_.size(), -1), of((size_t)n, -1); // of a midside: 3 e + side; of an unknown: 2 group + (1: d)
    for (size_t e = 0; e < shape_.size(); e++)
        for (int k = 0; k < 3; k++) {
            const size_t g = (size_t)grp_[6 * e + 3 + (size_t)k];
            if (side[g] >= 0) continue;
            side[g] = (int)(3 * e) + k;
            for (int a = 0; a < 3; a++) {
                of[(size_t)(groups_[g].m + a)] = (int)(2 * g);
                of[(size_t)(groups_[g].d + a)] = (int)(2 * g) + 1;
            }
        }
    return [this, side = std::move(side), of = std::move(of)](int i, Row &row) {
        if (of[(size_t)i] < 0) return;
        auto put = [&](int j, double v) { if (v != 0) row.push_back({j, v}); };
        const size_t of_i = (size_t)of[(size_t)i], e = (size_t)side[of_i / 2] / 3, k = (size_t)side[of_i / 2] % 3;
        const Group &g = groups_[of_i / 2];
        const Group *c[2] = {&groups_[(size_t)grp_[6 * e + k]], &groups_[(size_t)grp_[6 * e + (k + 1) % 3]]};
        const double *p = x(c[0]->node), *q = x(c[1]->node);
        double s[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
        const double L = std::sqrt(dot(s, s)), f = 1 / (1 + 3.1 * (g.t / L) * (g.t / L));
        for (double &v : s) v /= L;
        const bool turn = of_i % 2 == 1;
        const int a = i - (turn ? g.d : g.m);
        for (int o = 0; o < 2; o++) {
            const double sign = o ? 1 : -1;
            put((turn ? c[o]->d : c[o]->m) + a, 0.5);
            for (int b = 0; b < 3; b++) {
                if (turn) {
                    put(c[o]->m + b, -sign * 0.75 * f * g.t / L * s[a] * g.n[b]);
                    put(c[o]->d + b, -0.75 * f * s[a] * s[b]);
                } else put(c[o]->d + b, sign * g.n[a] * L / 8 * 2 / c[o]->t * s[b]);
            }
        }
    };
}

// Gives every node its unknowns and every element its list.
void ThinModel::lines()
{
    std::vector<char> own(nodes_.size(), 0); // needs translations of its own
    auto use = [&](int k) { own[(size_t)k] = 1; };
    for (const auto &r : d_.rigid) { use(node(r.ref, "*RIGID BODY")); use(node(r.rot, "*RIGID BODY")); nodes_[(size_t)node(r.rot, "*RIGID BODY")].turns = true; }
    for (const auto &e : d_.eq)
        for (int64_t i : e.node) use(node(i, "*EQUATION"));
    for (const auto &s : d_.spring_elems) {
        use(node(s.n1, "*ELEMENT SPRING"));
        if (s.type != Deck::SpringType::Spring1) use(node(s.n2, "*ELEMENT SPRING"));
    }
    std::vector<char> turned(nodes_.size(), 0); // a rotation is prescribed: the node turns as a rigid body
    auto supports = [&](const std::vector<Deck::Bound> &v) {
        for (const auto &b : v)
            for (int k : nodes_of(b.name, "*BOUNDARY")) {
                use(k);
                if (b.val != 0 && b.b > 3) turned[(size_t)k] = 1;
            }
    };
    supports(d_.bound);
    for (const auto &so : d_.step_opts) supports(so.bound);
    for (const auto &st : d_.steps)
        for (const auto &c : st)
            for (int k : nodes_of(c.name, "*CLOAD")) use(k);
    n = 0;
    for (auto &g : groups_) {
        g.m = n;
        g.d = n + 3;
        n += 6;
        if (g.corner) { g.c = n; n += 3; }
    }
    for (size_t k = 0; k < nodes_.size(); k++) {
        Node &v = nodes_[k];
        if (v.first >= 0 && v.groups < 2 && !turned[k] && !v.beam) continue; // a smooth shell
        if (v.first < 0 && !own[k] && !v.beam) continue;                    // a node of nothing
        v.w = n;
        own_.push_back((int)k);
        n += 3;
        if (v.first >= 0 || v.beam) { v.th = n; n += 3; }
        if (v.first >= 0) v.al = n++;
    }
    el.dof.reserve(SHELL_DOF * shape_.size() + BEAM_DOF * beams_.size());
    el.ptr.reserve(shape_.size() + beams_.size() + 1);
    for (size_t e = 0; e < shape_.size(); e++) {
        int q[SHELL_DOF];
        for (int k = 0; k < 6; k++) {
            const Group &g = groups_[(size_t)grp_[6 * e + (size_t)k]];
            for (int c = 0; c < 3; c++) {
                q[3 * k + c] = g.m + c;
                q[18 + 3 * k + c] = g.d + c;
                if (k < 3) q[36 + 3 * k + c] = g.c + c;
            }
        }
        el.add(q, SHELL_DOF);
    }
    for (const Beam &b : beams_) {
        int q[BEAM_DOF];
        for (int c = 0; c < 12; c++) {
            const Node &v = nodes_[(size_t)(c < 6 ? b.a : b.b)];
            q[c] = (c % 6 < 3 ? v.w : v.th) + c % 3;
        }
        el.add(q, BEAM_DOF);
    }
}

// A beam on a smooth shell turns about the normal with the material of the shell, whose own nodes have no such rotation:
// w = 1/2 n . curl u, the mean over the elements around the node, held to the beam by a spring as stiff as the shell.
void ThinModel::drills()
{
    static const double at[6][2] = {{0, 0}, {1, 0}, {0, 1}, {.5, 0}, {.5, .5}, {0, .5}};
    std::map<int, Stick> rows;
    std::map<int, int> count;
    double N[15], dN[15][3];
    for (size_t i = 0; i < conn_.size(); i++) {
        const int k = conn_[i];
        if (!nodes_[(size_t)k].beam) continue;
        const size_t e = i / 6;
        const ShellShape &s = shape_[e];
        shell_field(at[i % 6][0], at[i % 6][1], 0, N, dN);
        double a[3] = {}, b[3] = {}, m[3];
        for (int p = 0; p < 6; p++)
            for (int c = 0; c < 3; c++) { a[c] += dN[p][0] * s.m[p][c]; b[c] += dN[p][1] * s.m[p][c]; }
        cross(a, b, m);
        const double J = unit(m);
        Stick &r = rows[k];
        for (int c = 0; c < 3; c++) {
            r.row.push_back({nodes_[(size_t)k].th + c, m[c]});
            for (int p = 0; p < 6; p++) r.row.push_back({groups_[(size_t)grp_[6 * e + (size_t)p]].m + c, -(dN[p][0] * b[c] - dN[p][1] * a[c]) / (2 * J)});
        }
        const Mat &o = mats_[(size_t)mat_[e]];
        r.k += o.E / (2 * (1 + o.nu)) * groups_[(size_t)grp_[i]].t * J / 6; // a third of its area
        count[k]++;
    }
    for (auto &r : rows) {
        std::map<int, double> sum;
        for (const auto &q : r.second.row) sum[q.first] += q.second / count[r.first];
        r.second.row.assign(sum.begin(), sum.end());
        std::vector<int> q;
        for (const auto &p : r.second.row) q.push_back(p.first);
        el.add(q.data(), (int)q.size());
        sticks_.push_back(std::move(r.second));
    }
}

void ThinModel::springs()
{
    std::unordered_map<int64_t, const Deck::SpringElem *> by_id;
    for (const auto &s : d_.spring_elems) {
        if (s.type == Deck::SpringType::SpringA) fail("SPRINGA elements are not supported with " + kind);
        by_id[s.eid] = &s;
    }
    std::set<int64_t> done;
    auto numbers = [](const std::string &r) {
        std::vector<double> v;
        for (const char *p = r.c_str(); *p;) {
            char *end;
            const double a = std::strtod(p, &end);
            if (end == p) p++;
            else { v.push_back(a); p = end; }
        }
        return v;
    };
    for (const auto &s : d_.spring_defs) {
        const std::string at = s.where + ": *SPRING";
        if (s.nonlinear) fail(at + ", NONLINEAR is not supported with " + kind);
        const auto set = d_.elsets.find(s.elset);
        if (set == d_.elsets.end() || set->second.empty()) fail(at + ": element set '" + s.elset + "' does not exist or is empty");
        const auto dofs = s.rows.empty() ? std::vector<double>() : numbers(s.rows[0]), k = s.rows.size() < 2 ? std::vector<double>() : numbers(s.rows[1]);
        for (int64_t id : set->second) {
            const auto it = by_id.find(id);
            if (it == by_id.end()) fail(at + ": element " + std::to_string(id) + " in ELSET=" + s.elset + " is not a spring");
            const bool two = it->second->type == Deck::SpringType::Spring2;
            if (dofs.size() < (two ? 2u : 1u) || k.empty()) fail(at + " needs a line with its degree" + (two ? "s" : "") + " of freedom and one with its stiffness");
            auto end = [&](int64_t nid, double dof) {
                if (dof < 1 || dof > 6) fail(at + ": degree of freedom " + std::to_string((int)dof) + " does not exist");
                Row r = motion(node(nid, "*ELEMENT SPRING"), (int)dof - 1);
                if (r.empty()) fail(at + ": node " + std::to_string(nid) + ": a shell has no stiffness against a rotation about its normal");
                return r;
            };
            Stick b{end(it->second->n1, dofs[0]), k[0]};
            if (two)
                for (const auto &t : end(it->second->n2, dofs[1])) b.row.push_back({t.first, -t.second});
            std::vector<int> q;
            for (const auto &t : b.row) q.push_back(t.first);
            if (b.k < 0) fail(at + ": a negative stiffness is not supported with " + kind);
            el.add(q.data(), (int)q.size());
            sticks_.push_back(std::move(b));
            done.insert(id);
        }
    }
    for (const auto &s : d_.spring_elems)
        if (!done.count(s.eid)) fail("spring element " + std::to_string(s.eid) + " has no *SPRING definition");
}

Row ThinModel::shift(int k, const double *a) const
{
    const Node &v = nodes_[(size_t)k];
    const int q = v.w >= 0 ? v.w : groups_[(size_t)v.first].m;
    Row r;
    for (int c = 0; c < 3; c++)
        if (a[c] != 0) r.push_back({q + c, a[c]});
    return r;
}

// On a smooth shell the part along a of the rotation of the line from bottom to top (thickness t, half difference d):
// that is n x 2 d / t, so a . (n x 2 d / t) = (a x n) . 2 d / t. Linear in a, as the parts of one moment are added up.
Row ThinModel::turn(int k, const double *a) const
{
    const Node &v = nodes_[(size_t)k];
    Row r;
    if (v.th >= 0) {
        for (int c = 0; c < 3; c++)
            if (a[c] != 0) r.push_back({v.th + c, a[c]});
        return r;
    }
    if (v.first < 0) fail("node " + name(k) + " has no rotation of its own (degrees of freedom 4 to 6): it is no node of a shell or a beam; use the ROT NODE of its rigid body");
    const Group &g = groups_[(size_t)v.first];
    const double an = dot(a, g.n);
    if (!(1 - an * an > 1e-6)) return r;
    double q[3];
    cross(a, g.n, q);
    for (int c = 0; c < 3; c++)
        if (q[c] != 0) r.push_back({g.d + c, 2 * q[c] / g.t});
    return r;
}

void ThinModel::axis(int k, int c, double *a) const
{
    const int q = nodes_[(size_t)k].axes;
    for (int i = 0; i < 3; i++) a[i] = q < 0 ? (i == c ? 1.0 : 0.0) : axes_[(size_t)q][(size_t)(3 * c + i)];
}
Row ThinModel::motion(int k, int dof) const
{
    double a[3];
    axis(k, dof % 3, a);
    return dof < 3 ? shift(k, a) : turn(k, a);
}

// ---------------------------------------------------------------- steps
void ThinModel::step_supports(size_t s, Supports &sup) const
{
    auto put = [&](const std::vector<Deck::Bound> &v) {
        for (const auto &b : v)
            for (int k : nodes_of(b.name, "*BOUNDARY"))
                for (int q = std::max(b.a, 1); q <= b.b; q++) {
                    if (q > 6) fail("*BOUNDARY on degree of freedom " + std::to_string(q) + " is not handled");
                    if (q > 3 && nodes_[(size_t)k].first < 0 && !nodes_[(size_t)k].beam) fail("*BOUNDARY: node " + name(k) + " has no rotation of its own (degrees of freedom 4 to 6); use the ROT NODE of its rigid body");
                    sup[{k, q - 1}] = b.val;
                }
    };
    if (s == 0) put(d_.bound);
    if (s >= d_.step_opts.size()) return;
    if (d_.step_opts[s].bc_op_new) sup.clear();
    put(d_.step_opts[s].bound);
}

// The first row of a step on a load replaces what the steps before left there, further rows add to it.
void ThinModel::step_loads(size_t s, Loads &l) const
{
    const auto &so = d_.step_opts[s];
    if (so.cload_op_new) l.point.clear();
    if (so.dload_op_new) { l.face.clear(); l.body.clear(); }
    std::set<std::pair<int, int>> seen;
    std::vector<char> seen_face;
    std::set<std::string> seen_body;
    for (const auto &c : d_.steps[s])
        for (int k : nodes_of(c.name, "*CLOAD")) {
            const std::pair<int, int> key{k, c.dof - 1};
            double &v = l.point[key];
            v = seen.insert(key).second ? c.v : v + c.v;
        }
    for (const auto &p : so.dloads) {
        if (p.type[0] == 'P') {
            const int f = std::atoi(p.type.c_str() + 1);
            for (int e : elements_of(p.target, "*DLOAD")) {
                if (f != 1 && f != 2) fail("*DLOAD " + p.type + (e < n_shells() ? " is not supported on a shell element; P1 is the pressure on its bottom, P2 on its top" : " is not supported on a beam element; P1 pushes it along its direction 1, P2 along its direction 2"));
                double &v = l.face.emplace_hint(l.face.end(), std::make_pair(e, f - 1), 0.0)->second; // mostly in order
                if (seen_face.empty()) seen_face.assign(2 * (shape_.size() + beams_.size()), 0);
                char &old = seen_face[(size_t)(2 * e + f - 1)];
                v = old ? v + p.val : p.val;
                old = 1;
            }
        } else {
            std::string key = p.target + p.type;
            for (int c = 0; c < 3; c++) key += " " + std::to_string(p.dir[c]) + " " + std::to_string(p.org[c]);
            auto &v = l.body[key];
            if (seen_body.insert(key).second) v.clear();
            v.push_back(p);
        }
    }
}

Vec ThinModel::forces(const Loads &l, const Vec *moved) const
{
    Vec f((size_t)n, 0.0);
    std::map<int, double> moment; // the largest one at a node
    for (const auto &p : l.point)
        if (p.first.second >= 3) moment[p.first.first] = std::max(moment[p.first.first], std::fabs(p.second));
    for (const auto &p : l.point) {
        const int k = p.first.first, dof = p.first.second;
        if (p.second == 0) continue;
        const Row r = motion(k, dof);
        if (r.empty() && std::fabs(p.second) > 1e-6 * moment[k])
            fail("node " + name(k) + ": a shell cannot take a moment about its normal; give the moment as a pair of forces, or through a rigid body");
        for (const auto &t : r) f[(size_t)t.first] += p.second * t.second;
        const Node &v = nodes_[(size_t)k];
        if (dof < 3 && v.w < 0 && groups_[(size_t)v.first].c >= 0) { // a sixth, two thirds and a sixth on bottom, middle and top
            const int c0 = groups_[(size_t)v.first].c - groups_[(size_t)v.first].m;
            for (const auto &t : r) f[(size_t)(t.first + c0)] += 2.0 / 3 * p.second * t.second;
        }
    }
    // the loads of shells: one after the other in parallel, then added up
    std::vector<int> on;
    auto spread = [&](auto load) {
        NoInitVec<double> part(SHELL_DOF * on.size());
#pragma omp parallel for schedule(static) if (on.size() > 100)
        for (int i = 0; i < (int)on.size(); i++) {
            double *o = &part[SHELL_DOF * (size_t)i];
            std::fill(o, o + SHELL_DOF, 0.0);
            load(i, on[(size_t)i], o);
        }
        for (size_t i = 0; i < on.size(); i++) {
            const int *q = el.dofs(on[i]);
            for (int k = 0; k < SHELL_DOF; k++) f[(size_t)q[k]] += part[SHELL_DOF * i + (size_t)k];
        }
    };
    std::vector<std::pair<int, double>> push; // side, pressure
    for (const auto &p : l.face)
        if (p.first.first < n_shells()) { on.push_back(p.first.first); push.push_back({p.first.second, p.second}); }
    if (!on.empty()) {
        double N[2][6][15], dN[2][6][15][3];
        for (int side = 0; side < 2; side++)
            for (int k = 0; k < 6; k++) shell_field(SHELL_TRI6[k][0], SHELL_TRI6[k][1], side ? 1.0 : -1.0, N[side][k], dN[side][k]);
        spread([&](int i, int e, double *o) {
            const int side = push[(size_t)i].first;
            const double z = side ? 1.0 : -1.0;
            double xs[36];
            std::copy_n(&shape_[(size_t)e].m[0][0], 36, xs); // m and d follow each other: 12 rows
            for (int k = 0; moved && k < 36; k++) xs[k] += (*moved)[(size_t)el.dofs(e)[k]];
            for (int k = 0; k < 6; k++) {
                double a[3] = {}, b[3] = {}, v[3];
                for (int j = 0; j < 12; j++)
                    for (int c = 0; c < 3; c++) {
                        a[c] += dN[side][k][j][0] * xs[3 * j + c];
                        b[c] += dN[side][k][j][1] * xs[3 * j + c];
                    }
                cross(a, b, v);
                for (int j = 0; j < 12; j++)
                    for (int c = 0; c < 3; c++) o[3 * j + c] -= z * push[(size_t)i].second * SHELL_TRI6[k][2] * N[side][k][j] * v[c];
            }
        });
    }
    static const double at[3][2] = {{1.0 / 6, 1.0 / 6}, {2.0 / 3, 1.0 / 6}, {1.0 / 6, 2.0 / 3}};
    double N[9][15], dN[15][3];
    if (!l.body.empty())
        for (int k = 0; k < 9; k++) shell_field(at[k % 3][0], at[k % 3][1], SHELL_LINE3[k / 3][0], N[k], dN);
    for (const auto &b : l.body)
        for (const auto &p : b.second) {
            on.clear();
            for (int e : elements_of(p.target, "*DLOAD")) {
                const Mat &m = mats_[(size_t)(e < n_shells() ? mat_[(size_t)e] : beams_[(size_t)(e - n_shells())].mat)];
                if (m.rho < 0) fail("*DLOAD, " + p.type + ": material '" + m.name + "' has no *DENSITY");
                if (e < n_shells()) on.push_back(e);
            }
            spread([&](int, int e, double *o) {
                const double rho = mats_[(size_t)mat_[(size_t)e]].rho, *xs = &shape_[(size_t)e].m[0][0];
                double dv[9], g[3];
                shell_volumes(shape_[(size_t)e], dv);
                for (int k = 0; k < 9; k++) {
                    if (p.type == "GRAV") for (int c = 0; c < 3; c++) g[c] = p.val * p.dir[c];
                    else {
                        double r[3] = {-p.org[0], -p.org[1], -p.org[2]};
                        for (int i = 0; i < 12; i++)
                            for (int c = 0; c < 3; c++) r[c] += N[k][i] * xs[3 * i + c];
                        const double along = dot(r, p.dir);
                        for (int c = 0; c < 3; c++) g[c] = p.val * (r[c] - along * p.dir[c]);
                    }
                    for (int i = 0; i < 15; i++)
                        for (int c = 0; c < 3; c++) o[3 * i + c] += rho * dv[k] * N[k][i] * g[c];
                }
            });
        }
    const std::vector<double> along = beam_loads(l, moved);
    for (size_t i = 0; i < along.size(); i++) f[(size_t)el.dofs(n_shells() + (int)(i / 12))[i % 12]] += along[i];
    return f;
}

std::vector<double> ThinModel::beam_loads(const Loads &l, const Vec *moved) const
{
    std::vector<double> f(12 * beams_.size(), 0.0);
    const int ns = n_shells();
    const double none[3] = {};
    for (const auto &p : l.face) {
        if (p.first.first < ns) continue;
        const size_t i = (size_t)(p.first.first - ns);
        BeamShape s = beams_[i].s;
        if (moved) {
            double u[BEAM_DOF];
            for (int c = 0; c < BEAM_DOF; c++) u[c] = (*moved)[(size_t)el.dofs(p.first.first)[c]];
            s = beam_moved(s, x(beams_[i].a), x(beams_[i].b), u);
        }
        const int k = p.first.second;
        double q[3];
        for (int c = 0; c < 3; c++) q[c] = p.second * (k ? s.s->a : s.s->b) * s.R[1 + k][c];
        beam_load(s, q, q, none, &f[12 * i]);
    }
    for (const auto &b : l.body)
        for (const auto &p : b.second)
            for (int e : elements_of(p.target, "*DLOAD")) {
                if (e < ns) continue;
                const Beam &g = beams_[(size_t)(e - ns)];
                const BeamSection &s = *g.s.s;
                const double rho = mats_[(size_t)g.mat].rho;
                double q[2][3], m[3] = {};
                for (int end = 0; end < 2; end++) {
                    double r[3];
                    for (int c = 0; c < 3; c++) r[c] = x(end ? g.b : g.a)[c] + g.s.o[c] - p.org[c];
                    const double a = dot(r, p.dir);
                    for (int c = 0; c < 3; c++) q[end][c] = rho * s.A * p.val * (p.type == "GRAV" ? p.dir[c] : r[c] - a * p.dir[c]);
                }
                for (int k = 1; k < 3 && p.type != "GRAV"; k++) { // the fibres farther out pull more
                    double y[3], v[3];
                    const double a = dot(g.s.R[k], p.dir);
                    for (int c = 0; c < 3; c++) y[c] = g.s.R[k][c] - a * p.dir[c];
                    cross(g.s.R[k], y, v);
                    for (int c = 0; c < 3; c++) m[c] += rho * p.val * (k == 1 ? s.Iz : s.Iy) * v[c];
                }
                beam_load(g.s, q[0], q[1], m, &f[12 * (size_t)(e - ns)]);
            }
    return f;
}

// ---------------------------------------------------------------- conditions
const double NEAR = 0.9396926207859084; // cos 20 degrees, as for normals

// Whether n lies in the plane of a and b (unit vectors, normal to each other), within 20 degrees; w: the direction of the
// plane that is normal to n.
static bool in_plane(const double *a, const double *b, const double *n, double *w)
{
    const double p = dot(a, n), q = dot(b, n), l = std::hypot(p, q);
    for (int i = 0; i < 3; i++) w[i] = l > 0 ? (q * a[i] - p * b[i]) / l : 0;
    return l > NEAR;
}

Conditions ThinModel::conditions(const Supports &sup)
{
    Conditions c(n);
    // a node where shells meet at an angle turns and grows as one body: u = w + th x dx + al dx
    for (const Node &v : nodes_) {
        if (v.th < 0 || v.first < 0) continue;
        for (int k = v.first; k < v.first + v.groups; k++) {
            const Group &g = groups_[(size_t)k];
            for (int part = 0; part < 2; part++) {
                double dx[3];
                for (int i = 0; i < 3; i++) dx[i] = (part ? 0.5 : -g.off) * g.t * g.n[i];
                for (int i = 0; i < 3; i++) {
                    const int a = (i + 1) % 3, b = (i + 2) % 3;
                    Row r;
                    if (!part) r.push_back({v.w + i, 1.0});
                    if (dx[b] != 0) r.push_back({v.th + a, dx[b]});
                    if (dx[a] != 0) r.push_back({v.th + b, -dx[a]});
                    if (dx[i] != 0) r.push_back({v.al, dx[i]});
                    c.define((part ? g.d : g.m) + i, std::move(r));
                }
            }
            for (int i = 0; g.c >= 0 && i < 3; i++) c.define(g.c + i, {});
        }
        if (v.beam) continue;
        // with parallel normals nothing resists a rotation about them, unless supports do
        const Group &g = groups_[(size_t)v.first];
        bool folded = false;
        for (int k = v.first + 1; k < v.first + v.groups; k++) folded |= std::fabs(dot(g.n, groups_[(size_t)k].n)) < 1 - 1e-10;
        double a[3][3], w[3];
        int held = 0;
        for (int i = 3; i < 6; i++)
            if (sup.count({(int)(&v - nodes_.data()), i})) axis((int)(&v - nodes_.data()), i - 3, a[held++]);
        if (!folded && held < 3 && !(held == 2 && in_plane(a[0], a[1], g.n, w)) && !(held == 1 && std::fabs(dot(a[0], g.n)) > NEAR)) c.add({{v.th, g.n[0]}, {v.th + 1, g.n[1]}, {v.th + 2, g.n[2]}}, 0, -1, "");
    }
    // supports
    for (auto it = sup.begin(); it != sup.end();) {
        const int k = it->first.first;
        const Node &v = nodes_[(size_t)k];
        const std::string what = "node " + name(k) + ": the supports and couplings contradict each other";
        int held = 0;
        const auto start = it;
        std::vector<int> turns;
        for (auto s = it; s != sup.end() && s->first.first == k; ++s)
            if (s->first.second > 2) turns.push_back(s->first.second - 3);
        // Two rotations held on a smooth shell whose normal lies in their plane: an edge of symmetry. The normal stays
        // in the plane; as the shell has no stiffness about the normal, that is one condition and not two.
        double a0[3], a1[3], w[3];
        bool edge = v.th < 0 && v.first >= 0 && turns.size() == 2;
        if (edge) {
            axis(k, turns[0], a0);
            axis(k, turns[1], a1);
            edge = in_plane(a0, a1, groups_[(size_t)v.first].n, w);
            if (edge) c.add(turn(k, w), 0, -1, what);
        }
        for (; it != sup.end() && it->first.first == k; ++it) {
            const int dof = it->first.second;
            if (dof > 2 && edge) continue;
            const Row r = motion(k, dof);
            if (r.empty()) {
                if (it->second != 0) fail("node " + name(k) + ": a shell cannot be turned about its normal");
                continue;
            }
            c.add(r, it->second, r.size() == 1 ? r[0].first : -1, what);
            held += dof < 3;
        }
        if (v.w >= 0 || !held) continue;
        // the middle node goes with the support. Where the strains are assumed, a clamped point keeps its change of
        // thickness instead: its Poisson strain
        const Group &g = groups_[(size_t)v.first];
        if (g.c < 0) continue;
        if (held == 3 && g.loose) {
            int big = 0;
            for (int i = 1; i < 3; i++)
                if (std::fabs(g.n[i]) > std::fabs(g.n[big])) big = i;
            for (int i = 0; i < 3; i++)
                if (i != big) c.define(g.c + i, g.n[i] != 0 ? Row{{g.c + big, g.n[i] / g.n[big]}} : Row{});
            continue;
        }
        for (auto s = start; s != it; ++s) {
            if (s->first.second > 2) continue;
            double a[3];
            axis(k, s->first.second, a);
            Row r;
            for (int i = 0; i < 3; i++)
                if (a[i] != 0) r.push_back({g.c + i, a[i]});
            c.add(r, 0, -1, what);
        }
    }
    for (const auto &rb : d_.rigid) {
        const int a = node(rb.ref, "*RIGID BODY"), b = node(rb.rot, "*RIGID BODY");
        const int w = nodes_[(size_t)a].w, th = nodes_[(size_t)b].w;
        for (int k : {a, b})
            if (nodes_[(size_t)k].first >= 0 || nodes_[(size_t)k].beam) fail("*RIGID BODY: REF NODE and ROT NODE must not be nodes of the " + kind);
        for (int k : nodes_of(rb.nset, "*RIGID BODY")) {
            if (k == a || k == b) continue;
            if (nodes_[(size_t)k].w < 0 && nodes_[(size_t)k].first < 0) continue; // a node of nothing
            double dx[3];
            for (int i = 0; i < 3; i++) dx[i] = x(k)[i] - x(a)[i];
            for (int i = 0; i < 3; i++) {
                const int p = (i + 1) % 3, q = (i + 2) % 3;
                double e[3] = {};
                e[i] = 1;
                Row r = shift(k, e);
                const int own = r[0].first;
                r.push_back({w + i, -1.0});
                if (dx[q] != 0) r.push_back({th + p, -dx[q]});
                if (dx[p] != 0) r.push_back({th + q, dx[p]});
                c.add(r, 0, own, "*RIGID BODY at node " + name(k) + ": the supports and couplings contradict each other");
                if (nodes_[(size_t)k].beam) c.add({{nodes_[(size_t)k].th + i, 1.0}, {th + i, -1.0}}, 0, nodes_[(size_t)k].th + i, "*RIGID BODY at node " + name(k) + ": the supports and couplings contradict each other");
            }
        }
    }
    for (const auto &e : d_.eq) {
        Row r;
        int own = -1;
        for (size_t t = 0; t < e.node.size(); t++) {
            const Row m = motion(node(e.node[t], "*EQUATION"), e.dof[t] - 1);
            if (m.empty() && e.coef[t] != 0) fail("*EQUATION: node " + std::to_string(e.node[t]) + ": a shell has no rotation about its normal");
            for (const auto &q : m) r.push_back({q.first, q.second * e.coef[t]});
            if (t == 0 && m.size() == 1) own = m[0].first;
        }
        c.add(r, 0, own, "*EQUATION of node " + std::to_string(e.node[0]) + ": the supports and couplings contradict each other");
    }
    c.finish();
    stop_idle(c);
    return c;
}

// A rigid body on a straight line of nodes turns about that line, a reference node may hang on nothing: motions of the
// reference nodes that move no element. They are the null space of the part of T between those free unknowns and the
// unknowns of shells and springs.
void ThinModel::stop_idle(Conditions &c)
{
    idle_.clear();
    std::vector<int> place((size_t)c.nq, -1), loose; // free unknowns of nodes outside the elements
    std::vector<char> ref((size_t)n, 0);
    for (const Node &v : nodes_)
        if (v.w >= 0 && v.first < 0 && !v.beam)
            for (int i = 0; i < 3; i++) ref[(size_t)(v.w + i)] = 1;
    for (int q = 0; q < c.nq; q++)
        if (ref[(size_t)c.free_of[(size_t)q]]) { place[(size_t)q] = (int)loose.size(); loose.push_back(q); }
    if (loose.empty()) return;
    std::vector<std::vector<std::pair<int, double>>> rows;
    auto take = [&](const Row &r) {
        std::map<int, double> s;
        for (const auto &t : r)
            for (int k = c.ptr[(size_t)t.first]; k < c.ptr[(size_t)t.first + 1]; k++)
                if (place[(size_t)c.col[(size_t)k]] >= 0) s[place[(size_t)c.col[(size_t)k]]] += t.second * c.val[(size_t)k];
        if (!s.empty()) rows.emplace_back(s.begin(), s.end());
    };
    for (int i = 0; i < n; i++)
        if (!ref[(size_t)i]) take({{i, 1.0}});
    for (const auto &s : sticks_) take(s.row);
    const int nl = (int)loose.size();
    std::vector<int> up((size_t)nl);
    std::iota(up.begin(), up.end(), 0);
    std::function<int(int)> top = [&](int i) { return up[(size_t)i] == i ? i : up[(size_t)i] = top(up[(size_t)i]); };
    Vec size((size_t)nl, 0.0);
    for (const auto &r : rows)
        for (const auto &t : r) {
            up[(size_t)top(t.first)] = top(r[0].first);
            size[(size_t)t.first] += t.second * t.second;
        }
    std::map<int, std::vector<int>> parts;
    for (int i = 0; i < nl; i++) parts[top(i)].push_back(i);
    std::map<int, Eigen::MatrixXd> gram;
    std::vector<int> in((size_t)nl);
    for (auto &p : parts) {
        if (p.second.size() > 3000) refuse("a coupling joins more than 1000 reference nodes");
        for (size_t k = 0; k < p.second.size(); k++) in[(size_t)p.second[k]] = (int)k;
        gram[p.first] = Eigen::MatrixXd::Zero((Eigen::Index)p.second.size(), (Eigen::Index)p.second.size());
    }
    for (const auto &r : rows) {
        auto &G = gram[top(r[0].first)];
        for (const auto &a : r)
            for (const auto &b : r) G(in[(size_t)a.first], in[(size_t)b.first]) += a.second * b.second / std::sqrt(size[(size_t)a.first] * size[(size_t)b.first]);
    }
    std::vector<Row> stop;
    for (auto &p : parts) {
        const auto &v = p.second;
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(gram[p.first]);
        for (Eigen::Index k = 0; k < es.eigenvalues().size(); k++) {
            if (es.eigenvalues()[k] > 1e-10) break;
            Vec z((size_t)c.nq, 0.0), u((size_t)n);
            Row r;
            double big = 0;
            for (size_t i = 0; i < v.size(); i++) {
                const double s = size[(size_t)v[i]], a = es.eigenvectors()((Eigen::Index)i, k) / (s > 0 ? std::sqrt(s) : 1.0);
                z[(size_t)loose[(size_t)v[i]]] = a;
                big = std::max(big, std::fabs(a));
            }
            int at = -1;
            for (int i : v) {
                const double a = z[(size_t)loose[(size_t)i]];
                if (std::fabs(a) > 1e-9 * big) r.push_back({c.free_of[(size_t)loose[(size_t)i]], a / big});
                if (at < 0 && std::fabs(a) == big) at = c.free_of[(size_t)loose[(size_t)i]];
            }
            c.expand(z.data(), u.data(), false);
            Row motion;
            std::string where;
            for (int i = 0; i < n; i++)
                if (std::fabs(u[(size_t)i]) > 1e-9 * big && ref[(size_t)i]) motion.push_back({i, u[(size_t)i] / big});
            for (size_t i = 0; i < nodes_.size() && where.empty(); i++)
                if (nodes_[i].w >= 0 && at >= nodes_[i].w && at < nodes_[i].w + 3) where = name((int)i);
            idle_.push_back({where, std::move(motion)});
            stop.push_back(std::move(r));
        }
    }
    if (stop.empty()) return;
    for (const auto &r : stop) c.add(r, 0, -1, "");
    c.finish();
}

void ThinModel::check_idle(const Vec &f) const
{
    double big = 0;
    for (double v : f) big = std::max(big, std::fabs(v));
    for (const auto &z : idle_) {
        double w = 0;
        for (const auto &t : z.second) w += t.second * f[(size_t)t.first];
        if (std::fabs(w) > 1e-7 * big)
            fail("the load on reference node " + z.first + " has nothing to act on: its coupling does not resist this motion (a moment about a straight line of nodes, or a node that is coupled to nothing)");
    }
}

void ThinModel::rigid_at(int i, double r[6]) const
{
    std::fill(r, r + 6, 0.0);
    auto put = [&](int j, const double *p, bool moves) { // component j of a and of a x p, for the three axes a
        if (moves) r[j] = 1;
        r[3 + (j + 1) % 3] = p[(j + 2) % 3];
        r[3 + (j + 2) % 3] = -p[(j + 1) % 3];
    };
    const auto g = std::upper_bound(groups_.begin(), groups_.end(), i, [](int v, const Group &q) { return v < q.m; });
    if (g != groups_.begin() && i < g[-1].m + (g[-1].c >= 0 ? 9 : 6)) {
        const Group &q = g[-1];
        double p[3];
        const bool m = i < q.d;
        if (i >= q.d + 3) return; // the middle against bottom and top
        for (int c = 0; c < 3; c++) p[c] = m ? x(q.node)[c] - q.off * q.t * q.n[c] : 0.5 * q.t * q.n[c];
        put(m ? i - q.m : i - q.d, p, m);
        return;
    }
    const int k = *(std::upper_bound(own_.begin(), own_.end(), i, [&](int v, int q) { return v < nodes_[(size_t)q].w; }) - 1);
    const Node &v = nodes_[(size_t)k];
    if (i == v.al) return;
    if (v.th >= 0 && i >= v.th) r[3 + i - v.th] = 1;
    else if (v.turns) r[3 + i - v.w] = 1;
    else put(i - v.w, x(k), true);
}

void ThinModel::inner_forces(const Conditions &c, const Vec &u, const Vec &f, Vec &out) const
{
    std::vector<char> uses((size_t)c.nq, 0), other((size_t)n, 0);
    for (int q : c.col) uses[(size_t)q] = (char)std::min(uses[(size_t)q] + 1, 2);
    auto look = [&](int i) {
        const int b = c.ptr[(size_t)i];
        other[(size_t)i] = !(c.ptr[(size_t)i + 1] == b + 1 && c.val[(size_t)b] == 1 && c.free_of[(size_t)c.col[(size_t)b]] == i && uses[(size_t)c.col[(size_t)b]] == 1);
    };
    for (const Group &g : groups_)
        for (int k = 0; k < 3; k++) look(g.m + k);
    for (int k : own_)
        for (int j = 0; j < 3; j++) look(nodes_[(size_t)k].w + j);
    for (const auto &rb : d_.rigid) { // reactions() sums up what its nodes carry
        for (int64_t id : {rb.ref, rb.rot})
            for (int j = 0; j < 3; j++) other[(size_t)(nodes_[(size_t)node(id, "*RIGID BODY")].w + j)] = 1; // the elements alone, not the load
        for (int k : nodes_of(rb.nset, "*RIGID BODY")) {
            const Node &v = nodes_[(size_t)k];
            if (!v.beam) continue;
            for (int j = 0; j < 3; j++) look(v.th + j);
            for (int g = v.first; g >= 0 && g < v.first + v.groups; g++)
                for (int j = 0; j < 3; j++) look(groups_[(size_t)g].d + j);
        }
    }
    std::vector<int> some;
    for (int e = 0; e < el.count(); e++) {
        const int *q = el.dofs(e), nd = el.size(e);
        bool any = false;
        for (int k = 0; k < nd; k++) any |= other[(size_t)q[k]] != 0;
        if (any) some.push_back(e);
    }
    element_forces(el, stiffness(), u, out, &some);
    for (int i = 0; i < n; i++)
        if (!other[(size_t)i]) out[(size_t)i] = f[(size_t)i]; // the rotations and the thickness are not asked for
}

int ThinModel::rigid_motions(const Conditions &c, const Sym &A, std::string *what) const
{
    // pieces of the part: the blocks of free unknowns that elements join
    std::vector<int> up(A.first.size());
    std::iota(up.begin(), up.end(), 0);
    auto top = [&](int i) {
        while (up[(size_t)i] != i) i = up[(size_t)i] = up[(size_t)up[(size_t)i]];
        return i;
    };
    std::vector<char> hit(up.size(), 0), used((size_t)n, 0);
    std::vector<int> held; // the elements at held unknowns
    for (int e = 0; e < el.count(); e++) {
        int first = -1;
        for (int k = A.ep[(size_t)e]; k < A.ep[(size_t)e + 1]; k++) {
            const int q = top(A.eb[(size_t)k]);
            hit[(size_t)A.eb[(size_t)k]] = 1;
            if (first < 0) first = q;
            else up[(size_t)q] = first;
        }
        bool any = false;
        for (int k = 0; k < el.size(e); k++) {
            const int i = el.dofs(e)[k];
            used[(size_t)i] = 1;
            any |= c.ptr[(size_t)i] == c.ptr[(size_t)i + 1];
        }
        if (any) held.push_back(e);
    }
    // about the middle, with the size of the part as the unit of length
    double mid[3] = {}, L = 0;
    std::vector<int> all;
    all.reserve(groups_.size() + 2 * beams_.size());
    for (const Group &g : groups_) all.push_back(g.node);
    for (const Beam &b : beams_) { all.push_back(b.a); all.push_back(b.b); }
    for (int k : all)
        for (int i = 0; i < 3; i++) mid[i] += x(k)[i];
    for (int i = 0; i < 3; i++) mid[i] /= (double)all.size();
    for (int k : all)
        for (int i = 0; i < 3; i++) L = std::max(L, std::fabs(x(k)[i] - mid[i]));
    using Six = Eigen::Matrix<double, 6, 1>;
    auto motion = [&](int i) {
        Six r;
        rigid_at(i, r.data());
        for (int a = 0; a < 3; a++) {
            const int b = (a + 1) % 3, q = (a + 2) % 3;
            r[3 + a] = (r[3 + a] - (r[q] * mid[b] - r[b] * mid[q])) / L;
        }
        return r;
    };
    auto weight = [&](int i) { // lengths of the line through the thickness and rotations count as displacements at L
        const auto g = std::upper_bound(groups_.begin(), groups_.end(), i, [](int v, const Group &q) { return v < q.m; });
        if (g != groups_.begin() && i < g[-1].m + (g[-1].c >= 0 ? 9 : 6)) return i >= g[-1].d && i < g[-1].d + 3 ? 2 * L / g[-1].t : 1.0;
        const Node &v = nodes_[(size_t) * (std::upper_bound(own_.begin(), own_.end(), i, [&](int k, int q) { return k < nodes_[(size_t)q].w; }) - 1)];
        return v.beam && i >= v.th && i < v.th + 3 ? L : 1.0;
    };
    std::map<int, Eigen::Matrix<double, 6, 6>> G;
    for (size_t b = 0; b < hit.size(); b++)
        if (hit[b] && up[b] == (int)b) G[(int)b].setZero();
    for (int i = 0; i < n; i++) {
        const int b = c.ptr[(size_t)i], e = c.ptr[(size_t)i + 1];
        if (e == b + 1 && c.val[(size_t)b] == 1 && c.free_of[(size_t)c.col[(size_t)b]] == i) continue; // it moves along
        if (!used[(size_t)i] || b == e) continue; // a held unknown belongs to every piece its elements touch: below
        const int piece = top(A.block[(size_t)c.col[(size_t)b]]);
        Six r = -motion(i);
        for (int p = b; p < e; p++) r += c.val[(size_t)p] * motion(c.free_of[(size_t)c.col[(size_t)p]]);
        r *= weight(i);
        G[piece] += r * r.transpose();
    }
    for (int e : held) {
        if (A.ep[(size_t)e] == A.ep[(size_t)e + 1]) continue;
        auto &g = G[top(A.eb[(size_t)A.ep[(size_t)e]])];
        for (int k = 0; k < el.size(e); k++) {
            const int i = el.dofs(e)[k];
            if (c.ptr[(size_t)i] < c.ptr[(size_t)i + 1]) continue;
            const Six r = motion(i) * weight(i);
            g += r * r.transpose();
        }
    }
    int found = 0;
    for (const auto &g : G) {
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(g.second);
        for (int k = 0; k < 6; k++)
            if (es.eigenvalues()[k] < 1e-10) {
                if (what && what->empty()) *what = es.eigenvectors().col(k).head(3).norm() > 0.7 ? "move" : "turn";
                found++;
            }
    }
    return found;
}

// ---------------------------------------------------------------- elements
ShellLaw ThinModel::law(int e, double C[9][36]) const
{
    const Mat &m = mats_[(size_t)mat_[(size_t)e]];
    if (m.plain) return {m.E, m.nu, nullptr};
    const int o = orient_[(size_t)e];
    double x[9][3], n[9][3];
    shell_places(shape_[(size_t)e], x, n);
    for (int k = 0; k < 9; k++) {
        // CalculiX manual 2.21, section 6.2.14: axis 1 is laid into the sheet and axis 3 is its normal, with *ORIENTATION
        // and without. Where 1 stands on the sheet, 3 is laid into it instead. "Stands" is up to 2 degrees here (0.1 in the
        // manual): the curved net of a tube misses the true normal by that much, and 1 of a cylindrical system is radial.
        double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, S[9];
        if (o >= 0) orientation_axes(d_.orientations[(size_t)o], x[k], R);
        for (const double *a : {R, R + 6}) {
            const double h = a[0] * n[k][0] + a[1] * n[k][1] + a[2] * n[k][2];
            for (int c = 0; c < 3; c++) S[c] = a[c] - h * n[k][c];
            const double s = std::sqrt(S[0] * S[0] + S[1] * S[1] + S[2] * S[2]);
            for (int c = 0; c < 3; c++) S[c] /= s;
            if (s > 0.035) break;
        }
        for (int c = 0; c < 3; c++) {
            S[6 + c] = n[k][c];
            S[3 + c] = n[k][(c + 1) % 3] * S[(c + 2) % 3] - n[k][(c + 2) % 3] * S[(c + 1) % 3];
        }
        std::copy(m.C, m.C + 36, C[k]);
        turn_stiffness(S, C[k]);
    }
    return {m.E, m.nu, C};
}
ElementMatrix ThinModel::stiffness(const Vec *moved) const
{
    return [this, moved](int e, double *K) {
        const int ns = n_shells(), nb = n_beams();
        if (e < ns) {
            double u[SHELL_DOF], C[9][36];
            for (int k = 0; moved && k < SHELL_DOF; k++) u[k] = (*moved)[(size_t)el.dofs(e)[k]];
            shell_stiffness(shape_[(size_t)e], law(e, C), K, moved ? u : nullptr);
        } else if (e < ns + nb) {
            const Beam &b = beams_[(size_t)(e - ns)];
            const Mat &m = mats_[(size_t)b.mat];
            if (!moved) return beam_stiffness(b.s, m.E, m.nu, K);
            double u[BEAM_DOF];
            for (int k = 0; k < BEAM_DOF; k++) u[k] = (*moved)[(size_t)el.dofs(e)[k]];
            beam_stiffness(beam_moved(b.s, x(b.a), x(b.b), u), m.E, m.nu, K);
        } else if (e < ns + nb + (int)sticks_.size()) {
            const Stick &s = sticks_[(size_t)(e - ns - nb)];
            const size_t k = s.row.size();
            for (size_t i = 0; i < k; i++)
                for (size_t j = 0; j < k; j++) K[i * k + j] = s.k * s.row[i].second * s.row[j].second;
        }
    };
}
ElementTimes ThinModel::stiffness_times(const Vec *moved) const
{
    return [this, moved](int e, const double *x, double *f, int k) {
        if (e >= n_shells()) return false;
        double u[SHELL_DOF], C[9][36];
        for (int i = 0; moved && i < SHELL_DOF; i++) u[i] = (*moved)[(size_t)el.dofs(e)[i]];
        (k == 1 ? shell_times : shell_times8)(shape_[(size_t)e], law(e, C), x, f, moved ? u : nullptr);
        return true;
    };
}
ElementMatrix ThinModel::mass(bool even) const
{
    return [this, even](int e, double *K) {
        static const double one[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const int i = e - n_shells();
        if (i < 0) shell_mass(shape_[(size_t)e], even ? 1.0 : mats_[(size_t)mat_[(size_t)e]].rho, K);
        else if (i < n_beams()) beam_mass(beams_[(size_t)i].s, even ? 1.0 : mats_[(size_t)beams_[(size_t)i].mat].rho, one, K);
    };
}
// Where beams meet, their ends turn as one body. A turn also moves a point r of the section by 1/2 th x (th x r), and the
// forces P of the ends work on it; within one straight beam these parts cancel, at a corner they do not:
//   J. H. Argyris et al., Finite element method - the natural approach, Comput. Methods Appl. Mech. Eng. 17/18 (1979)
ElementMatrix ThinModel::geometric(const State &S) const
{
    return [this, &S](int e, double *K) {
        if (e < n_shells()) return shell_geometric(shape_[(size_t)e], (const double(*)[6]) & S.shell[54 * (size_t)e], K);
        const size_t i = (size_t)(e - n_shells()), nb = beams_.size(), ns = sticks_.size();
        const auto shape = [&](size_t k) -> const BeamShape & { return S.at.empty() ? beams_[k].s : S.at[k]; };
        if (i < nb) return beam_geometric(shape(i), S.beam[2 * i], S.beam[2 * i + 1], K);
        if (i < nb + ns) return;
        double P[9] = {}, q[9];
        for (const auto &p : joints_[i - nb - ns].ends) {
            beam_pull(shape((size_t)p.first), S.beam[2 * (size_t)p.first + (size_t)p.second], p.second == 1, q);
            for (int k = 0; k < 9; k++) P[k] += q[k];
        }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) K[3 * a + b] = (a == b ? P[0] + P[4] + P[8] : 0.0) - 0.5 * (P[3 * a + b] + P[3 * b + a]);
    };
}
std::shared_ptr<const LoadEdges> ThinModel::load_edges(const Loads &l, const Vec &u, const Supports &sup) const
{
    auto out = std::make_shared<LoadEdges>();
    std::unordered_map<int, size_t> body; // node -> its rigid body
    for (size_t i = 0; i < d_.rigid.size(); i++)
        for (int k : nodes_of(d_.rigid[i].nset, "*RIGID BODY")) body[k] = i;
    std::unordered_multimap<int, Eigen::Vector3d> by_row; // node -> a direction that an equation of this node alone holds
    for (const auto &e : d_.eq) {
        int k = -1;
        bool one = true;
        Eigen::Vector3d sum = Eigen::Vector3d::Zero(), a;
        for (size_t t = 0; t < e.node.size(); t++) {
            const int nd = node(e.node[t], "*EQUATION"), c = e.dof[t] - 1;
            if (e.coef[t] == 0 || sup.count({nd, c})) continue;
            one = one && c < 3 && (k < 0 || k == nd);
            k = nd;
            axis(nd, c % 3, a.data());
            sum += e.coef[t] * a;
        }
        if (one && k >= 0) by_row.emplace(k, sum);
    }
    const auto held_at = [&](int k) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        const auto it = body.find(k);
        if (it != body.end()) { // held with its body, or free
            const auto &rb = d_.rigid[it->second];
            bool all = true;
            for (int c = 0; c < 3; c++) all = all && sup.count({node(rb.ref, "*RIGID BODY"), c}) && sup.count({node(rb.rot, "*RIGID BODY"), c});
            if (all) H.setIdentity();
            return H;
        }
        for (int c = 0; c < 3; c++) {
            if (!sup.count({k, c})) continue;
            Eigen::Vector3d a;
            axis(k, c, a.data());
            H += a * a.transpose();
        }
        for (auto r = by_row.equal_range(k); r.first != r.second; ++r.first) FreeEdges::also_held(H, r.first->second);
        return H;
    };
    std::vector<std::array<int, 2>> pairs; // the equations between two nodes alone
    for (const auto &e : d_.eq) {
        std::set<int64_t> of(e.node.begin(), e.node.end());
        if (of.size() == 2) pairs.push_back({node(*of.begin(), "*EQUATION"), node(*of.rbegin(), "*EQUATION")});
    }
    std::vector<FreeEdges::Face> faces;
    for (const auto &p : l.face) {
        const int e = p.first.first, side = p.first.second;
        if (e >= n_shells() || p.second == 0) continue;
        FreeEdges::Face f;
        for (int a = 0; a < 6; a++) f.nd[a] = conn_[6 * (size_t)e + (size_t)a];
        f.p = side ? -p.second : p.second;
        faces.push_back(f);
        out->face.push_back(p.first);
    }
    out->shells.find(faces, [&](size_t k, int a, double *x) {
        const int e = out->face[k].first, *at = el.dofs(e);
        const double z = out->face[k].second ? 1 : -1;
        const ShellShape &s = shape_[(size_t)e];
        for (int c = 0; c < 3; c++) x[c] = s.m[a][c] + u[(size_t)at[3 * a + c]] + z * (s.d[a][c] + u[(size_t)at[18 + 3 * a + c]]);
    }, held_at, [](int k) { return k; }, [&](auto &&f) { for (const auto &p : pairs) f(p[0], p[1]); });
    out->unclear = out->shells.unclear;
    auto &edge = out->shells.edge;
    std::sort(edge.begin(), edge.end(), [&](const auto &a, const auto &b) { return a.face != b.face ? out->face[(size_t)a.face] < out->face[(size_t)b.face] : a.side < b.side; });
    out->first.assign((size_t)n_shells() + 1, 0);
    for (const auto &e : edge) out->first[(size_t)out->face[(size_t)e.face].first + 1]++;
    std::partial_sum(out->first.begin(), out->first.end(), out->first.begin());
    if (n_beams() > 0) beam_ends(l, u, held_at, pairs, *out);
    return out;
}
// The same for beams, taken as strips that the load presses on: the edges are the two ends of a chain of loaded beams, both get the
// direction across the line between them. T: what the edge is in free_edges.hpp, times the load; where two beams meet they cancel.
BeamShape ThinModel::beam_at(int i, const Vec &u) const
{
    const Beam &b = beams_[(size_t)i];
    double v[BEAM_DOF];
    for (int k = 0; k < BEAM_DOF; k++) v[k] = u[(size_t)el.dofs(n_shells() + i)[k]];
    return beam_moved(b.s, x(b.a), x(b.b), v);
}
void ThinModel::beam_ends(const Loads &l, const Vec &u, const std::function<Eigen::Matrix3d(int)> &held_at, const std::vector<std::array<int, 2>> &pairs, LoadEdges &out) const
{
    typedef Eigen::Vector3d V3;
    typedef Eigen::Matrix3d M3;
    std::map<int, V3> load; // beam -> force per length
    for (const auto &p : l.face) {
        const int b = p.first.first - n_shells(), side = p.first.second;
        if (b < 0 || p.second == 0) continue;
        const BeamShape s = beam_at(b, u);
        load.emplace(b, V3::Zero()).first->second += p.second * (side ? s.s->a : s.s->b) * V3(s.R[1 + side]);
    }
    if (load.empty()) return;
    out.beams.assign((size_t)n_beams(), std::array<double, 18>{});
    std::map<int, int> up; // the nodes that hang together
    const auto root = [&](int k) { while (up[k] != k) k = up[k] = up[up[k]]; return k; };
    struct End { V3 T = V3::Zero(), d = V3::Zero(); double all = 0; bool live = false, mirror = false; };
    std::map<int, End> ends; // node ->
    const auto edge_of = [&](int b, const V3 &q) -> V3 { return q.cross(V3(beam_at(b, u).R[0])); };
    std::map<int, int> at_node; // node -> its first unknown
    std::map<int, M3> along; // node -> the directions its beams and their loads span
    for (const auto &p : load) {
        const Beam &b = beams_[(size_t)p.first];
        const V3 T = edge_of(p.first, p.second);
        for (int k : {b.a, b.b}) {
            up.emplace(k, k);
            at_node[k] = el.dofs(n_shells() + p.first)[k == b.b ? 6 : 0];
            End &e = ends[k];
            e.T += k == b.b ? T : -T;
            e.all += T.norm();
            const V3 t(beam_at(p.first, u).R[0]);
            along.emplace(k, M3::Zero()).first->second += t * t.transpose();
        }
        up[root(b.a)] = root(b.b);
    }
    struct Chain { double len = 0; V3 mid = V3::Zero(), area = V3::Zero(), out = V3::Zero(), N = V3::Zero(), dp = V3::Zero(); M3 dd = M3::Zero(), held = M3::Zero(); bool live = false; };
    std::map<int, Chain> chains;
    const auto place = [&](int k) -> V3 { V3 at(x(k)); for (int c = 0; c < 3; c++) at[c] += u[(size_t)at_node[k] + (size_t)c]; return at; };
    const auto each = [&](auto &&f) { for (auto &p : ends) if (p.second.T.norm() > 1e-9 * p.second.all) f(p.first, p.second, chains[root(p.first)], place(p.first)); };
    each([&](int k, End &e, Chain &c, const V3 &at) {
        const double T = e.T.norm();
        c.len += T;
        c.mid += T * at;
        // Held in one direction of the plane across T, what is not symmetric is zero there
        const M3 H = held_at(k), P = M3::Identity() - e.T * e.T.transpose() / (T * T);
        const Eigen::SelfAdjointEigenSolver<M3> es(P * H * P);
        e.live = es.eigenvalues()[2] < 1 - 1e-6;
        if (e.live) return;
        const V3 d = es.eigenvectors().col(2);
        e.mirror = es.eigenvalues()[1] < 1 - 1e-6 && d.dot(along[k] * d) > 0.5 * along[k].trace();
        e.d = d;
        c.held += H;
        if (e.mirror) c.dd += d * d.transpose();
    });
    for (auto &p : chains) p.second.mid /= p.second.len;
    each([&](int, End &e, Chain &c, const V3 &at) { if (e.mirror) c.dp += e.d * e.d.dot(at - c.mid); });
    for (auto &p : chains) p.second.mid += FreeEdges::inverse(p.second.dd) * p.second.dp;
    each([&](int, End &e, Chain &c, const V3 &at) {
        c.area += (at - c.mid).cross(e.T);
        if (e.live) { c.live = true; c.out += e.T; }
    });
    for (auto &p : chains) {
        Chain &c = p.second;
        if (!c.live) continue;
        M3 F;
        FreeEdges::free_part(c.dd, F);
        c.N = F * c.area;
        if (!(c.N.norm() > 1e-9 * c.area.norm())) { out.unclear = true; return; }
        c.N.normalize();
        if (!FreeEdges::no_work(c.held, c.N, c.out.cross(c.N), c.len)) { out.unclear = true; return; }
    }
    const auto live = [&](int k) { const auto it = ends.find(k); return it != ends.end() && it->second.live && it->second.T.norm() > 1e-9 * it->second.all; };
    for (const auto &p : pairs)
        if (live(p[0]) && live(p[1])) { out.unclear = true; return; }
    for (const auto &p : load) {
        const Beam &b = beams_[(size_t)p.first];
        for (int e = 0; e < 2; e++) {
            const int k = e ? b.b : b.a;
            if (!live(k)) continue;
            const V3 N = chains[root(k)].N, o = (e ? edge_of(p.first, p.second) : V3(-edge_of(p.first, p.second))).cross(N);
            Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(out.beams[(size_t)p.first].data() + 9 * e) = -0.5 * (N * o.transpose() + o * N.transpose());
        }
    }
}
ElementMatrix ThinModel::follower(const Loads &l, const Vec &u, std::shared_ptr<const LoadEdges> edges) const
{
    return [this, &l, &u, edges](int e, double *K) {
        double v[SHELL_DOF], F[SHELL_DOF * SHELL_DOF];
        for (int side = 0; side < 2; side++) {
            const auto it = l.face.find({e, side});
            if (it == l.face.end()) continue;
            if (e >= n_shells()) {
                const BeamShape s = beam_at(e - n_shells(), u);
                double q[3];
                for (int c = 0; c < 3; c++) q[c] = it->second * (side ? s.s->a : s.s->b) * s.R[1 + side][c];
                static const double none[2][9] = {};
                beam_follower(s, q, F, edges ? none : nullptr);
                for (int k = 0; k < BEAM_DOF * BEAM_DOF; k++) K[k] += F[k];
                continue;
            }
            for (int k = 0; k < SHELL_DOF; k++) v[k] = u[(size_t)el.dofs(e)[k]];
            shell_follower(shape_[(size_t)e], side ? 1.0 : -1.0, it->second, v, F);
            for (int k = 0; k < SHELL_DOF * SHELL_DOF; k++) K[k] += F[k];
        }
        if (!edges) return;
        if (e >= n_shells()) {
            if (e >= n_shells() + n_beams() || edges->beams.empty()) return;
            const double none[3] = {};
            beam_follower(beam_at(e - n_shells(), u), none, F, reinterpret_cast<const double (*)[9]>(edges->beams[(size_t)(e - n_shells())].data()));
            for (int k = 0; k < BEAM_DOF * BEAM_DOF; k++) K[k] += F[k];
            return;
        }
        double N[3][3];
        for (int g = 0; g < 3; g++) FreeEdges::shape(FreeEdges::at_gauss(g), N[g]);
        for (int k = edges->first[(size_t)e]; k < edges->first[(size_t)e + 1]; k++) {
            const auto &E = edges->shells.edge[(size_t)k];
            shell_follower_edge(E.side, edges->face[(size_t)E.face].second ? 1.0 : -1.0, N, E.s, K);
        }
    };
}
bool ThinModel::spins(const Loads &l) const
{
    for (const auto &b : l.body)
        for (const auto &p : b.second)
            if (p.type == "CENTRIF" && p.val != 0) return true;
    return false;
}
ElementMatrix ThinModel::softening(const Loads &l) const
{
    std::vector<std::array<double, 9>> w(shape_.size() + beams_.size(), std::array<double, 9>{}); // sum of omega^2 (1 - a a')
    for (const auto &b : l.body)
        for (const auto &p : b.second)
            if (p.type == "CENTRIF")
                for (int e : elements_of(p.target, "*DLOAD"))
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) w[(size_t)e][(size_t)(3 * i + j)] += p.val * ((i == j) - p.dir[i] * p.dir[j]);
    return [this, w = std::move(w)](int e, double *K) {
        if (e >= n_shells()) {
            const int i = e - n_shells();
            if (i < n_beams()) beam_mass(beams_[(size_t)i].s, mats_[(size_t)beams_[(size_t)i].mat].rho, w[(size_t)e].data(), K);
            return;
        }
        double M[SHELL_DOF * SHELL_DOF];
        shell_mass(shape_[(size_t)e], mats_[(size_t)mat_[(size_t)e]].rho, M);
        for (int a = 0; a < SHELL_DOF; a += 3)
            for (int b = 0; b < SHELL_DOF; b += 3)
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) K[(a + i) * SHELL_DOF + b + j] = M[a * SHELL_DOF + b] * w[(size_t)e][(size_t)(3 * i + j)];
    };
}
void ThinModel::need_density() const
{
    std::set<int> all(mat_.begin(), mat_.end());
    for (const Beam &b : beams_) all.insert(b.mat);
    for (int k : all)
        if (!(mats_[(size_t)k].rho > 0)) fail("*FREQUENCY: material '" + mats_[(size_t)k].name + "' needs a positive *DENSITY");
}

State ThinModel::state(const Vec &u, const Loads *l, const Terms &more, const Vec *moved, const State *pre) const
{
    State out;
    std::vector<double> &S = out.shell;
    S.resize(54 * shape_.size());
    out.beam.resize(2 * beams_.size());
#pragma omp parallel for schedule(static)
    for (int e = 0; e < n_shells(); e++) {
        double v[SHELL_DOF], w[SHELL_DOF], C[9][36];
        for (int k = 0; k < SHELL_DOF; k++) v[k] = u[(size_t)el.dofs(e)[k]];
        for (int k = 0; moved && k < SHELL_DOF; k++) w[k] = (*moved)[(size_t)el.dofs(e)[k]];
        shell_stress(shape_[(size_t)e], law(e, C), v, (double(*)[6]) & S[54 * (size_t)e], moved ? w : nullptr);
    }
    if (beams_.empty()) return out;
    std::vector<double> f(12 * beams_.size(), 0.0);
    if (l) f = beam_loads(*l, moved);
    if (moved) out.at.resize(beams_.size());
    const ElementMatrix stiff = stiffness(moved);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_beams(); i++) {
        const int e = n_shells() + i, *q = el.dofs(e);
        const Beam &b = beams_[(size_t)i];
        double p[BEAM_DOF], w[BEAM_DOF];
        for (int k = 0; k < BEAM_DOF; k++) p[k] = -f[(size_t)(12 * i + k)];
        auto add = [&](double c, const ElementMatrix &m) {
            double K[BEAM_DOF * BEAM_DOF] = {};
            m(e, K);
            for (int a = 0; a < BEAM_DOF; a++)
                for (int b = 0; b < BEAM_DOF; b++) p[a] += c * K[a * BEAM_DOF + b] * u[(size_t)q[b]];
        };
        add(1, stiff);
        for (const auto &m : more) add(m.first, m.second);
        for (int k = 0; moved && k < BEAM_DOF; k++) w[k] = (*moved)[(size_t)q[k]];
        const BeamShape s = moved ? beam_moved(b.s, x(b.a), x(b.b), w) : b.s;
        if (moved) out.at[(size_t)i] = s;
        beam_forces(s, p, out.beam[(size_t)(2 * i)], out.beam[(size_t)(2 * i + 1)]);
        for (int k = 0; pre && k < 2; k++) { // the section turns by th and takes the preload with it: this part is no stress
            const BeamForces &f0 = pre->beam[(size_t)(2 * i + k)];
            BeamForces &d = out.beam[(size_t)(2 * i + k)];
            double turn[3], th[3], F[3] = {f0.n, f0.vy, f0.vz}, M[3] = {f0.t, f0.mz, -f0.my}, dF[3], dM[3];
            for (int c = 0; c < 3; c++) turn[c] = u[(size_t)q[6 * k + 3 + c]];
            for (int c = 0; c < 3; c++) th[c] = dot(s.R[c], turn);
            cross(th, F, dF);
            cross(th, M, dM);
            d.n -= dF[0]; d.vy -= dF[1]; d.vz -= dF[2];
            d.t -= dM[0]; d.mz -= dM[1]; d.my += dM[2];
        }
    }
    return out;
}

// From the points to the nodes: a straight line through the three values across the thickness (least squares), the plane
// through the three points of a level to the corners, the mean of its corners at a midside node, the mean over the elements
// of a group. Of bottom and top the side with the larger von Mises stress counts, the bottom when they are within 1 %.
void ThinModel::nodal_stress(const State &state, Vec &out, std::vector<int> *at, std::vector<double> *both) const
{
    const std::vector<double> &S = state.shell;
    const double a = std::sqrt(0.6), w[2][3] = {{1.0 / 3 + 0.5 / a, 1.0 / 3, 1.0 / 3 - 0.5 / a}, {1.0 / 3 - 0.5 / a, 1.0 / 3, 1.0 / 3 + 0.5 / a}};
    std::vector<double> sum(12 * groups_.size(), 0.0);
    std::vector<int> count(groups_.size(), 0);
    for (int e = 0; e < n_shells(); e++) {
        const double *s = &S[54 * (size_t)e];
        double p[2][6][6];
        for (int side = 0; side < 2; side++)
            for (int c = 0; c < 6; c++) {
                double v[3];
                for (int k = 0; k < 3; k++) v[k] = w[side][0] * s[6 * k + c] + w[side][1] * s[18 + 6 * k + c] + w[side][2] * s[36 + 6 * k + c];
                for (int k = 0; k < 3; k++) p[side][k][c] = 5.0 / 3 * v[k] - (v[(k + 1) % 3] + v[(k + 2) % 3]) / 3;
                for (int k = 0; k < 3; k++) p[side][3 + k][c] = 0.5 * (p[side][k][c] + p[side][(k + 1) % 3][c]);
            }
        for (int k = 0; k < 6; k++) {
            const size_t g = (size_t)grp_[6 * (size_t)e + (size_t)k];
            count[g]++;
            for (int side = 0; side < 2; side++)
                for (int c = 0; c < 6; c++) sum[12 * g + (size_t)(6 * side + c)] += p[side][k][c];
        }
    }
    out.assign(6 * nodes_.size(), 0.0);
    std::vector<double> best(nodes_.size(), -1.0);
    for (size_t g = 0; g < groups_.size(); g++) {
        double *s = &sum[12 * g];
        for (int c = 0; c < 12; c++) s[c] /= count[g];
        const double lo = mises(s), hi = mises(s + 6);
        const bool upper = hi > 1.01 * lo;
        const size_t k = (size_t)groups_[g].node;
        if ((upper ? hi : lo) <= best[k]) continue;
        best[k] = upper ? hi : lo;
        std::copy(s + (upper ? 6 : 0), s + (upper ? 12 : 6), &out[6 * k]);
    }
    std::vector<std::array<double, 6>> ends(state.beam.size());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)ends.size(); i++) beam_stress(beams_[(size_t)i / 2].s, state.beam[(size_t)i], ends[(size_t)i].data());
    for (size_t i = 0; i < ends.size(); i++) {
        const size_t k = (size_t)(i % 2 ? beams_[i / 2].b : beams_[i / 2].a);
        const double v = mises(ends[i].data());
        if (v <= best[k]) continue;
        best[k] = v;
        std::copy(ends[i].begin(), ends[i].end(), &out[6 * k]);
    }
    if (!at || !both) return;
    at->clear();
    for (const Group &g : groups_) at->push_back(g.node);
    *both = std::move(sum); // the means by now
    for (size_t i = 0; i < ends.size(); i++) {
        at->push_back(i % 2 ? beams_[i / 2].b : beams_[i / 2].a);
        for (int side = 0; side < 2; side++) both->insert(both->end(), ends[i].begin(), ends[i].end());
    }
}

void ThinModel::displacement(const Vec &u, Vec &out) const
{
    out.assign(3 * nodes_.size(), 0.0);
    for (size_t k = 0; k < nodes_.size(); k++) {
        const int q = nodes_[k].first >= 0 ? groups_[(size_t)nodes_[k].first].m : nodes_[k].w;
        for (int c = 0; q >= 0 && c < 3; c++) out[3 * k + (size_t)c] = u[(size_t)(q + c)];
    }
}
void ThinModel::reactions(const Vec &f, Vec &out) const
{
    out.assign(3 * nodes_.size(), 0.0);
    for (const Group &g : groups_)
        for (int c = 0; c < 3; c++) out[3 * (size_t)g.node + (size_t)c] += f[(size_t)(g.m + c)];
    for (size_t k = 0; k < nodes_.size(); k++)
        for (int c = 0; nodes_[k].w >= 0 && c < 3; c++) out[3 * k + (size_t)c] += f[(size_t)(nodes_[k].w + c)];
    // A rigid body takes the forces of its nodes to the reference node and their moment about it to the rotation node, that
    // of the rotations too where conditions() ties them (beams)
    for (const auto &rb : d_.rigid) {
        const int a = node(rb.ref, "*RIGID BODY"), b = node(rb.rot, "*RIGID BODY");
        double F[3] = {}, M[3] = {};
        for (int k : nodes_of(rb.nset, "*RIGID BODY")) {
            const Node &v = nodes_[(size_t)k];
            if (k == a || k == b || (v.w < 0 && v.first < 0)) continue;
            const double *p = &out[3 * (size_t)k];
            double r[3], m[3];
            for (int i = 0; i < 3; i++) { F[i] += p[i]; r[i] = x(k)[i] - x(a)[i]; }
            cross(r, p, m);
            for (int i = 0; i < 3; i++) M[i] += m[i];
            if (!v.beam) continue;
            for (int i = 0; i < 3; i++) M[i] += f[(size_t)(v.th + i)];
            for (int g = v.first; g >= 0 && g < v.first + v.groups; g++) {
                const Group &q = groups_[(size_t)g];
                for (int s = 0; s < 2; s++) {
                    double l[3];
                    for (int i = 0; i < 3; i++) l[i] = (s ? 0.5 : -q.off) * q.t * q.n[i];
                    cross(l, &f[(size_t)(s ? q.d : q.m)], m);
                    for (int i = 0; i < 3; i++) M[i] += m[i];
                }
            }
        }
        for (int i = 0; i < 3; i++) { out[3 * (size_t)a + (size_t)i] += F[i]; out[3 * (size_t)b + (size_t)i] += M[i]; }
    }
}

double ThinModel::slowest(bool even) const
{
    // the first bending wave of a free plate as long as the part: omega^2 = 500 E t^2 / (12 rho L^4)
    double lo[3], hi[3], best = 0;
    for (int c = 0; c < 3; c++) { lo[c] = 1e300; hi[c] = -1e300; }
    auto reach = [&](int k) {
        for (int c = 0; c < 3; c++) { lo[c] = std::min(lo[c], x(k)[c]); hi[c] = std::max(hi[c], x(k)[c]); }
    };
    for (const Group &g : groups_) reach(g.node);
    for (const Beam &b : beams_) { reach(b.a); reach(b.b); }
    const double v[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}, L2 = dot(v, v);
    for (int e = 0; e < n_shells(); e++) {
        const Mat &m = mats_[(size_t)mat_[(size_t)e]];
        const double t = groups_[(size_t)grp_[6 * (size_t)e]].t, w = 500 * m.E * t * t / (12 * (even ? 1.0 : m.rho) * L2 * L2);
        best = best > 0 ? std::min(best, w) : w;
    }
    for (const Beam &b : beams_) {
        const BeamSection &c = *b.s.s;
        const double w = 500 * mats_[(size_t)b.mat].E * std::min(c.Iy, c.Iz) / ((even ? 1.0 : mats_[(size_t)b.mat].rho) * c.A * L2 * L2);
        best = best > 0 ? std::min(best, w) : w;
    }
    return best;
}

Model ThinModel::outline() const
{
    Model m;
    m.n_nodes = n_nodes();
    m.n_elems = numbered_;
    m.npe = 6;
    m.nid = d_.nid;
    m.tets.assign(conn_.begin(), conn_.end());
    for (const Beam &b : beams_) { m.tets.push_back(b.a); m.tets.push_back(b.b); } // the writers only ask which nodes are used
    for (const auto &so : d_.step_opts) {
        m.has_frequency |= so.is_frequency;
        m.has_buckle |= so.is_buckle;
    }
    return m;
}

std::string text(double v)
{
    char b[40];
    if (!std::isfinite(v)) return "null";
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}
std::string text(const std::array<double, 6> &a)
{
    std::string s = "[";
    for (int i = 0; i < 6; i++) s += (i ? ", " : "") + text(a[(size_t)i]);
    return s + "]";
}
template <class T> std::string text(const std::vector<T> &v)
{
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + text(v[i]);
    return s + "]";
}

// One stiffness with its factors, kept as long as the conditions stay the same.
struct Solid {
    Conditions c{0};
    Sym A;
    Slim M; // the mass, for a step that asks for modes first
    Direct chol;
    std::unique_ptr<TwoLevel> levels; // instead of chol
};

class ThinRun {
public:
    ThinRun(const Deck &d, Job &job, const ThinOpts &o) : d_(d), job_(job), o_(o), tm_(d), m_(tm_.outline()) {}
    void go();

private:
    const Deck &d_;
    Job &job_;
    const ThinOpts &o_;
    ThinModel tm_;
    Model m_;
    std::unique_ptr<StaticResults> res_;
    std::unique_ptr<Solid> k_;
    std::ofstream f_u_, f_vm_;
    Vec u_max_, vm_peak_;
    double rel_res_ = 0, t_build_ = 0, t_solve_ = 0, t_write_ = 0;
    int n_free_ = 0;
    std::string more_; // further lines of the summary

    Vec load_;    // of the last statics(), on all unknowns

    bool hold(const Supports &sup, bool must_hold); // true: with a new factor, whose weakest() nobody has looked at
    void factor(); // of k_
    Vec lumped() const;
    double rounding(const ElementMatrix &stiff, const ElementMatrix &heavy) const;
    double shift_ = 0; // the factor of k_ is that of K + shift_ M, M the diagonal of the mass with density 1
    bool one_static_ = false; // a single static step: modes and buckling factors need the factor, more loads are cheaper with it
    std::string method_ = "direct";
    Vec statics(const Supports &sup, const Loads &l);
    void write_static(size_t s, const Vec &u, const State &S);
    void modes(size_t s, const Supports &sup, const Loads &l, const Vec *preload, const State *pre);
    void factors(size_t s, const Supports &sup, const Loads &before, const Vec *preload, const State *pre);
    static void bin(const std::string &path, const std::vector<Vec> &v);
};

void ThinRun::bin(const std::string &path, const std::vector<Vec> &v)
{
    if (path.empty()) return;
    std::ofstream f(path, std::ios::binary);
    if (!f) fail("cannot write " + path);
    for (const auto &x : v) f.write((const char *)x.data(), (std::streamsize)(x.size() * sizeof(double)));
}

const char *const HINGE = "the supports do not hold the part: a piece of it can turn like a hinge or hangs on nothing";

static int asked_single() // for the tests: 0 never, 1 small parts too, 2 very thin ones too, -1 not asked
{
    const char *e = std::getenv("FS_THIN_SINGLE");
    return e && *e ? *e - '0' : -1;
}

// The conditions, the stiffness and its factors for these supports.
bool ThinRun::hold(const Supports &sup, bool must_hold)
{
    const double t = seconds();
    lap("-");
    Conditions c = tm_.conditions(sup);
    lap("conditions");
    if (k_ && k_->c.same_matrix(c)) {
        k_->c = std::move(c);
        t_build_ += seconds() - t;
        return false;
    }
    k_ = std::make_unique<Solid>();
    k_->c = std::move(c);
    n_free_ = k_->c.nq;
    reduced_pattern(tm_.el, k_->c, k_->A);
    lap("pattern");
    std::string what;
    if (must_hold && tm_.rigid_motions(k_->c, k_->A, &what) > 0) fail("the supports leave the part free to " + what + ": hold it so that it can neither move nor turn");
    lap("rigid motions");
    if (!must_hold && n_free_ > 0) {
        k_->M = element_slim(tm_.el, k_->c, tm_.mass(), k_->A);
        lap("mass");
    }
    // A thick sheet needs few steps of an iteration, whose coarse matrix has a third of the unknowns; the factor of a big one
    // takes most of the memory. The steps grow with edge / thickness: 6 at 1.1, 8 at 1.5; from about
    // 3 on some parts do not reach the answer in 25.
    const char *lv = std::getenv("FS_THIN_LEVELS"); // for the tests: 0 never, 1 always
    if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  edge / thickness %.3g, %d free\n", tm_.flatness(), n_free_);
    if (must_hold && one_static_ && n_free_ > 0 && (lv && *lv ? *lv == '1' : n_free_ > 150000 && tm_.flatness() < 1.25)) {
        k_->levels = std::make_unique<TwoLevel>(tm_.el, k_->c, k_->A, tm_.stiffness(), tm_.midsides());
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  %d free, %d coarse, %.1f M in L\n", n_free_, k_->levels->coarse(), 1e-6 * (double)k_->levels->entries());
        if (k_->levels->good) {
            t_build_ += seconds() - t;
            return false;
        }
        k_->levels.reset();
    }
    // Single precision takes half the memory and a third off the time of the factor; the iteration with K itself takes that time
    // again. The factor is that of K + s M: the pivot of a motion without stiffness, a piece that turns like a hinge, is then
    // seldom negative, and in the iteration that motion has none and stops it (solve_low). `lost` is what the rounding takes of the
    // lowest stiffness of the free part, more than all of it on thin sheets: at 11 (shell-pressure) 5 steps and 10 % less time
    // than in double precision, at 180 (a quarter of the thickness) 8 and as much time, at 710 11 and 12 % more. The answer is
    // within 1e-5 of the one in double precision up to 11000, but there it takes 60 % longer: such parts stay in double.
    shift_ = 0;
    if (must_hold && one_static_ && n_free_ > 0 && asked_single() != 0 && (asked_single() == 1 || n_free_ > 30000)) {
        const double low = tm_.slowest(true), lost = rounding(tm_.stiffness(), tm_.mass(true)) / low;
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  rounding in single precision %.2g of the lowest stiffness\n", lost);
        if (lost < 200 || asked_single() == 2) shift_ = low / 16;
        lap("shift");
    }
    if (must_hold && n_free_ > 0) factor();
    if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  %d free, %zu in K, %.1f M in L, %.1f Gflop, %d threads\n", n_free_, k_->A.nnz(), 1e-6 * (double)k_->chol.entries(), 1e-9 * k_->chol.flops(), omp_get_max_threads());
    t_build_ += seconds() - t;
    return must_hold && n_free_ > 0;
}

// What single precision loses of the stiffness along a movement of the whole part, over the mass that moves: from some elements
double ThinRun::rounding(const ElementMatrix &stiff, const ElementMatrix &heavy) const
{
    double round = 0, mass = 0;
    Vec K;
    for (int k = 0, ne = tm_.el.count(), step = std::max(1, ne / 64); k < ne; k += step) {
        const int nd = tm_.el.size(k), *d = tm_.el.dofs(k);
        Vec r((size_t)nd * 6);
        for (int i = 0; i < nd; i++) tm_.rigid_at(d[i], &r[6 * (size_t)i]);
        for (const bool m : {false, true}) {
            K.assign((size_t)nd * (size_t)nd, 0.0);
            (m ? heavy : stiff)(k, K.data());
            for (int c = 0; c < 3; c++)
                for (int i = 0; i < nd; i++) {
                    if (!m) round += std::fabs(K[(size_t)i * (size_t)nd + (size_t)i]) * r[6 * (size_t)i + (size_t)c] * r[6 * (size_t)i + (size_t)c];
                    else for (int j = 0; j < nd; j++) mass += r[6 * (size_t)i + (size_t)c] * K[(size_t)i * (size_t)nd + (size_t)j] * r[6 * (size_t)j + (size_t)c];
                }
        }
    }
    return 0x1p-24 * round / mass;
}

// shift_ times the diagonal of M, for the free unknowns
Vec ThinRun::lumped() const
{
    const ElementMatrix even = tm_.mass(true);
    const Conditions &c = k_->c;
    Vec D((size_t)c.nq, 0.0);
#pragma omp parallel
    {
        Vec M;
#pragma omp for schedule(static)
        for (int e = 0; e < tm_.el.count(); e++) {
            const int nd = tm_.el.size(e), *d = tm_.el.dofs(e);
            M.assign((size_t)nd * (size_t)nd, 0.0);
            even(e, M.data());
            for (int i = 0; i < nd; i++)
                for (int t = c.ptr[(size_t)d[i]]; t < c.ptr[(size_t)d[i] + 1]; t++) {
                    const double x = shift_ * c.val[(size_t)t] * c.val[(size_t)t] * M[(size_t)i * (size_t)(nd + 1)];
#pragma omp atomic
                    D[(size_t)c.col[(size_t)t]] += x;
                }
        }
    }
    return D;
}

void ThinRun::factor()
{
    bool solid = false;
    if (shift_ > 0) {
        solid = k_->chol.factor_low(k_->A, tm_.el, k_->c, tm_.stiffness(), lumped());
        lap("factor, single");
        if (!solid) {
            k_->chol = Direct();
            shift_ = 0;
        }
    }
    if (!solid) {
        solid = k_->chol.factor(k_->A, tm_.el, k_->c, tm_.stiffness(), tm_.stiffness_times());
        lap("factor");
    }
    if (!solid) fail(HINGE);
}

Vec ThinRun::statics(const Supports &sup, const Loads &l)
{
    bool fresh = hold(sup, true);
    const double t = seconds();
    const Conditions &c = k_->c;
    Vec f = tm_.forces(l), g;
    tm_.check_idle(f);
    load_ = f;
    if (std::any_of(c.u0.begin(), c.u0.end(), [](double v) { return v != 0; })) {
        element_forces(tm_.el, tm_.stiffness(), c.u0, g);
        for (size_t i = 0; i < f.size(); i++) f[i] -= g[i];
    }
    Vec b((size_t)c.nq), q((size_t)c.nq), u((size_t)tm_.n);
    c.gather(f.data(), b.data());
    lap("forces");
    if (c.nq > 0) {
        double weak = 1;
        const char *es = std::getenv("FS_THIN_STOP");
        const double stop = es && *es ? std::atof(es) : 0; // tighter, to measure the errors of the usual ones
        bool solved = false;
        const bool steps = k_->levels || k_->chol.single;
        // Reactions node by node are then right to about 0.01 %. What is left of the load must also be little in sum, or
        // the supports would not carry it all: on thin sheets that comes later
        double load = 0;
        for (size_t i = 0; steps && i < f.size(); i++) {
            double r[6];
            tm_.rigid_at((int)i, r);
            if (r[0] + r[1] + r[2] > 0) load += std::fabs(f[i]);
        }
        const auto little = [&](const double *left) {
            double s[3] = {0, 0, 0};
            for (int i = 0; i < n_free_; i++) {
                double r[6];
                tm_.rigid_at(c.free_of[(size_t)i], r);
                for (int k = 0; k < 3; k++) s[k] += r[k] * left[i];
            }
            if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  of the load %.3g is left in sum: %.2e %.2e %.2e\n", load, s[0], s[1], s[2]);
            return std::max({std::fabs(s[0]), std::fabs(s[1]), std::fabs(s[2])}) <= 1e-4 * load;
        };
        if (k_->levels) {
            solved = k_->levels->solve(b.data(), q.data(), stop > 0 ? stop : 1e-5, little);
            if (solved) method_ = "two levels";
            else { // too many steps, or a motion without stiffness: the factor tells
                std::fprintf(stderr, "the iteration on two levels gives up after %d steps; direct solution\n", k_->levels->steps);
                k_->levels.reset();
                factor();
                fresh = true;
                method_ = "direct";
            }
        }
        if (!solved && k_->chol.single && !(solved = k_->chol.solve_low(b.data(), q.data(), stop > 0 ? stop : 2e-6, little))) {
            std::fprintf(stderr, "the iteration with a factor in single precision gives up after %d steps; double precision\n", k_->chol.low_steps);
            k_->chol = Direct();
            shift_ = 0;
            factor();
            fresh = true;
        }
        if (!solved) k_->chol.solve(b.data(), q.data(), 1, stop > 0 ? stop : 1e-6, fresh ? &weak : nullptr);
        lap("solve");
        if (!(weak > 1e-14)) fail(HINGE);
        const double error = k_->levels ? k_->levels->last_error : k_->chol.last_error;
        rel_res_ = std::max(rel_res_, error);
        if (!(error < 1e-4)) fail("the equations of the " + tm_.kind + " could not be solved accurately (relative error about " + text(error) + "): the part is too thin for its size, or a piece of it hardly holds");
    }
    c.expand(q.data(), u.data());
    t_solve_ += seconds() - t;
    return u;
}

void ThinRun::write_static(size_t s, const Vec &u, const State &state)
{
    const double t = seconds();
    Vec U, S, F;
    std::vector<int> side_node;
    std::vector<double> sides;
    const bool both = res_ && res_->sides();
    tm_.displacement(u, U);
    tm_.nodal_stress(state, S, both ? &side_node : nullptr, both ? &sides : nullptr);
    lap("nodal stress");
    double um = 0, vm = 0;
    std::vector<char> in((size_t)m_.n_nodes, 0);
    for (int k : m_.tets) in[(size_t)k] = 1;
    Vec v((size_t)m_.n_nodes);
    for (size_t k = 0; k < v.size(); k++) {
        v[k] = mises(&S[6 * k]);
        vm = std::max(vm, v[k]);
        for (size_t i = 0; in[k] && i < 3; i++) um = std::max(um, std::fabs(U[3 * k + i]));
    }
    u_max_.push_back(um);
    vm_peak_.push_back(vm);
    if (res_) {
        if (res_->forces()) {
            Vec f;
            tm_.inner_forces(k_->c, u, load_, f);
            tm_.reactions(f, F);
            lap("reactions");
        }
        StaticResults::Fields x;
        x.u.swap(U);
        x.stress.swap(S);
        x.f.swap(F);
        x.side_node.swap(side_node);
        x.sides.swap(sides);
        res_->step((int)s + 1, x);
        U.swap(x.u); // written below too
        lap("step written");
        job_.progress(10 + (int)(85 * (s + 1) / d_.steps.size()), "solving");
    }
    if (f_u_.is_open()) f_u_.write((const char *)U.data(), (std::streamsize)(U.size() * sizeof(double)));
    if (f_vm_.is_open()) f_vm_.write((const char *)v.data(), (std::streamsize)(v.size() * sizeof(double)));
    t_write_ += seconds() - t;
}

// The matrix of an element and its product: `stiff` with the terms of `more` and `shift` times `load` on top. All are read
// when an element is asked for and may change until then, so they have to live as long as the result.
static std::pair<ElementMatrix, ElementTimes> with_extra(const Elements &el, const ElementMatrix &stiff, const ElementTimes &strains, const Terms &more,
                                                         const double &shift, const ElementMatrix &load)
{
    const auto extra = [&](int e, double *K) { // on top of the stiffness
        static thread_local Vec T;
        const size_t nd = (size_t)el.size(e);
        const auto add = [&](double f, const ElementMatrix &of) {
            T.assign(nd * nd, 0.0);
            of(e, T.data());
            for (size_t i = 0; i < T.size(); i++) K[i] += f * T[i];
        };
        for (const auto &m : more) add(m.first, m.second);
        if (shift != 0) add(shift, load);
    };
    return {[&stiff, extra](int e, double *K) {
                stiff(e, K);
                extra(e, K);
            },
            [&, extra](int e, const double *x, double *f, int k) {
                if (!strains(e, x, f, k)) return false;
                if (more.empty() && shift == 0) return true;
                static thread_local Vec T;
                const int nd = el.size(e);
                T.assign((size_t)nd * (size_t)nd, 0.0);
                extra(e, T.data());
                add_times(T.data(), nd, x, f, k);
                return true;
            }};
}

// (K + s M) x = 1 / theta x' ..., omega^2 = 1 / theta - s. The shift s is used for a part that can move freely, and with a
// factor in single precision.
void ThinRun::modes(size_t s, const Supports &sup, const Loads &l, const Vec *preload, const State *pre)
{
    tm_.need_density();
    hold(sup, false);
    double t = seconds();
    Conditions &c = k_->c;
    const int n = c.nq;
    if (n < 1) fail("*FREQUENCY: every node of the part is held");
    Sym &A = k_->A;
    lap("held");
    Slim &M = k_->M;
    if (M.row.empty()) { // the stiffness is that of a step before
        M = element_slim(tm_.el, c, tm_.mass(), A);
        lap("mass");
    }
    Terms more; // of a loaded part: the tangent stiffness at the end of the static steps
    if (preload) {
        more.push_back({1, tm_.geometric(*pre)});
        if (!l.face.empty()) more.push_back({1, tm_.follower(l, *preload)});
        if (tm_.spins(l)) more.push_back({-1, tm_.softening(l)});
    }
    lap("preload");
    const int loose = tm_.rigid_motions(c, A);
    double shift = loose > 0 ? tm_.slowest() : 0;
    lap("rigid motions");
    // The stiffness of an element with what the preload adds to it, and its mass times the shift
    const ElementMatrix stiff = tm_.stiffness(preload), heavy = tm_.mass();
    const ElementTimes strains = tm_.stiffness_times(preload);
    const auto with = with_extra(tm_.el, stiff, strains, more, shift, heavy);
    const ElementMatrix &shifted = with.first;
    const ElementTimes &quickly = with.second;
    // A big part gets its factor in single precision, half the memory and time: the search does with a rough one, and its
    // pairs are corrected with products in double precision. Motions without stiffness drown in the rounding of K itself (a free
    // sheet lost one of its six without a word), so the factor is that of K + s M, where they are pairs like the others
    // as long as s M is well above the rounding: slack() tells. Otherwise, on very thin parts, in double precision.
    Direct &chol = k_->chol;
    const double plain = shift;
    {
        // the rounding of K along a movement of the whole part, against s M: from some elements, before a factor is spent on it
        // Every pair to be corrected takes six columns in double precision and products with K: 60 pairs needed as much memory as
        // the double factor and twice the time. A column of the factor of a sheet grows with log n, so the limit does too
        const bool few = d_.step_opts[s].freq_nev <= 0.8 * std::log2((double)n);
        bool low = !preload && (asked_single() >= 0 ? asked_single() == 1 : n > 30000 && few);
        if (low) {
            shift = 4 * tm_.slowest();
            const double lost = rounding(stiff, heavy) / shift;
            if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  shift %.3e, rounding %.2e of it\n", shift, lost);
            // A free sheet failed from 0.8 on, and the factor of nearly everything from 10 on; the softest motion of a held part is stiffer than s M
            low = asked_single() == 1 || lost < (loose > 0 ? 0.5 : 8);
        }
        if (low != chol.single) {
            chol = Direct();
            chol.single = low;
        }
        if (!low) shift = plain;
    }
    double slack = 0;
    int round = 0;
    bool look = false; // the first block of the search tells, for nothing, whether a motion has no stiffness
    auto above = [] { fail("the preload is above the buckling load of the part (or its critical speed): its stiffness is no longer positive, so it has no natural frequencies"); };
    auto factor = [&] {
      for (;; round++) {
        if (chol.single) {
            const bool good = chol.factor(A, tm_.el, c, shifted, quickly);
            lap("factor, single");
            if (good && (slack = chol.slack()) < 0.5) break; // the softest motion within a factor of two
            if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  single precision given up: %s, slack %.1e\n", good ? "too rough" : "not positive", slack);
            chol = Direct();
            shift = plain;
        }
        if (chol.factor(A, tm_.el, c, shifted, quickly) && (!look || chol.weakest() > 1e-14)) break;
        if (preload) above();
        if (round == 4) fail("*FREQUENCY: a piece of the model has neither stiffness nor mass");
        shift = shift > 0 ? 100 * shift : tm_.slowest(); // a hinge
      }
    };
    factor();
    lap("factor, weakest");
    t_build_ += seconds() - t;
    t = seconds();

    const auto &so = d_.step_opts[s];
    ModalOut out;
    out.nev_requested = std::max(1, so.freq_nev);
    out.shift = shift;
    out.n_dof = n;
    Pencil p;
    p.n = n;
    // The rigid motions on the free unknowns
    Vec R((size_t)n * 6);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        double r[6];
        tm_.rigid_at(c.free_of[(size_t)i], r);
        for (size_t k = 0; k < 6; k++) R[k * (size_t)n + (size_t)i] = r[k];
    }
    // The frequencies are far more accurate than the shapes: at 1e-4 the stresses are the same as at 1e-9 to 0.001 %.
    const char *et = std::getenv("FS_THIN_MODE_TOL");
    const double tol = et && *et ? std::atof(et) : 1e-4;
    p.G = [&](const double *x, double *y, int k) { M.apply(x, y, k); };
    p.definite = true;
    // Not refined: the search tests its result with a product of its own, and polishes it where the factor was not good enough
    const auto quick = [&](const double *b, double *x, int k) { k_->chol.solve_rough(b, x, k); };
    struct Loose {};
    bool asked = chol.single;
    p.solve_A = [&](const double *b, double *x, int k) {
        quick(b, x, k);
        if (asked) return;
        asked = true;
        if (chol.stretch(b, x, k) > 1e9 && !(chol.weakest() > 1e-14)) throw Loose{};
    };
    p.solve_fine = [&](const double *b, double *x, int k) { k_->chol.solve(b, x, k); };
    if (chol.single) {
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  single precision, slack %.1e\n", slack);
        p.solve_A = [&](const double *b, double *x, int k) { chol.solve_rough(b, x, k); };
        p.A = [&](const double *x, double *y, int k) { // the mass by its rows: the elements would make its matrices again
            element_times(tm_.el, c, stiff, strains, x, y, k);
            Vec m((size_t)n * (size_t)k);
            M.apply(x, m.data(), k);
#pragma omp parallel for schedule(static)
            for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)m.size(); i++) y[i] += shift * m[(size_t)i];
        };
    }
    // Every motion that the supports leave free must be among the modes; a hinge adds to them. Springs to ground and a preload
    // give such a motion a frequency.
    const int sure = preload || tm_.has_springs() ? 0 : loose;
    const double still = sure > 0 ? 0.01 * tm_.slowest() : 0;
    // In the last 0.1 % before buckling the first mode is so soft that the search loses others. x' K x = 1 in every pair; its
    // energy without the load tells how much of the stiffness the load has left. A part that can move freely has nothing to
    // compare with: its motions have no stiffness without the load.
    auto buckled = [&](const double *x, int k) {
        lap(" search: so far");
        const size_t N = (size_t)tm_.n;
        Vec u(N * (size_t)k), one(N), e((size_t)k, 0.0);
        for (int j = 0; j < k; j++) {
            c.expand(x + (size_t)j * (size_t)n, one.data(), false);
            std::copy(one.begin(), one.end(), u.begin() + (std::ptrdiff_t)((size_t)j * N));
        }
#pragma omp parallel
        {
            const int side = k == 1 ? 1 : 8;
            Vec K, X, F, mine((size_t)k, 0.0);
#pragma omp for schedule(static)
            for (int i = 0; i < tm_.el.count(); i++) {
                const int nd = tm_.el.size(i), *d = tm_.el.dofs(i);
                bool made = false;
                for (int at = 0; at < k; at += side) {
                    X.assign((size_t)(nd * side), 0.0);
                    F.assign((size_t)(nd * side), 0.0);
                    const int now = std::min(side, k - at);
                    for (int j = 0; j < now; j++)
                        for (int a = 0; a < nd; a++) X[(size_t)(a * side + j)] = u[(size_t)(at + j) * N + (size_t)d[a]];
                    if (made || !strains(i, X.data(), F.data(), side)) {
                        if (!made) {
                            K.assign((size_t)nd * (size_t)nd, 0.0);
                            stiff(i, K.data());
                            made = true;
                        }
                        add_times(K.data(), nd, X.data(), F.data(), side);
                    }
                    for (int j = 0; j < now; j++)
                        for (int a = 0; a < nd; a++) mine[(size_t)(at + j)] += X[(size_t)(a * side + j)] * F[(size_t)(a * side + j)];
                }
            }
#pragma omp critical
            for (int j = 0; j < k; j++) e[(size_t)j] += mine[(size_t)j];
        }
        const double most = *std::max_element(e.begin(), e.end());
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  %.2e of the stiffness is left\n", 1 / most);
        if (most > 1000) fail("the preload is within 0.1 % of the buckling load of the part (or its critical speed): this close to it, its modes cannot be computed reliably");
        lap("distance to buckling");
    };
    if (preload && loose == 0) p.soft = [&](const double *x) { buckled(x, 1); };
    auto search = [&](int want) {
        Pairs pr = largest_pairs(p, want, false, tol, std::max(200, 6 * want));
        int found = 0;
        for (double theta : pr.theta) found += 1 / theta - shift < still;
        if (found < std::min(sure, want))
            fail("the supports leave the part " + std::to_string(sure) + " free motions, and the search for its modes found only " + std::to_string(found) + " of them: hold the part, or give it more thickness");
        if (p.soft && !pr.x.empty()) { // the one the load has softened most need not be the slowest
            Vec X;
            for (const Vec &x : pr.x) X.insert(X.end(), x.begin(), x.end());
            buckled(X.data(), (int)pr.x.size());
        }
        return pr;
    };
    const double TWO_PI = 2 * std::acos(-1.0);
    for (int want = std::min(n, out.nev_requested);; want = std::min(n, 2 * want)) {
        Pairs pr;
        try {
            try {
                pr = search(want);
            } catch (const Loose &) { // a hinge
                if (preload) above();
                shift = shift > 0 ? 100 * shift : tm_.slowest();
                look = true;
                round++;
                factor();
                out.shift = shift;
                pr = search(want);
            }
        } catch (const std::runtime_error &) { // the factor in single precision was too rough after all
            if (!chol.single) throw;
            if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  single precision given up: the pairs did not converge\n");
            chol = Direct();
            out.shift = shift = plain;
            look = true;
            factor();
            out.shift = shift;
            p.A = nullptr;
            p.solve_A = quick;
            pr = search(want);
        }
        out.iters += pr.steps;
        lap("pairs");
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  %d steps, %d polish, noise %.1e, %d free, %.1f M in L, %.1f Gflop\n", pr.steps, pr.polish, pr.noise, n, 1e-6 * (double)k_->chol.entries(), 1e-9 * k_->chol.flops());
        out.modes_q.clear();
        out.eigenvalues.clear();
        out.freq_rad.clear();
        out.freq_hz.clear();
        out.rel_res.clear();
        bool past = false;
        for (size_t k = 0; k < pr.theta.size() && (int)out.eigenvalues.size() < out.nev_requested; k++) {
            if (!(pr.theta[k] > 1e-14 * pr.theta[0])) { past = true; break; } // a motion without mass
            const double w2 = 1 / pr.theta[k] - shift, w = std::sqrt(std::max(w2, 0.0)), hz = w / TWO_PI;
            if (so.freq_fmin > 0 && hz < so.freq_fmin) continue;
            if (so.freq_fmax > 0 && hz > so.freq_fmax) { past = true; break; }
            out.eigenvalues.push_back(w2);
            out.freq_rad.push_back(w);
            out.freq_hz.push_back(hz);
            Vec q = pr.x[k];
            for (double &v : q) v /= std::sqrt(pr.theta[k]);
            out.modes_q.push_back(std::move(q));
            out.rel_res.push_back(pr.res[k]);
        }
        const bool enough = (int)out.eigenvalues.size() >= out.nev_requested || past || want >= n;
        if (!pr.complete && !past && (int)out.eigenvalues.size() < out.nev_requested && pr.theta.size() < (size_t)want)
            fail("only " + std::to_string(out.eigenvalues.size()) + " of " + std::to_string(out.nev_requested) + " modes converged" + (preload ? ": the preload may be too close to the buckling load of the part (or its critical speed)" : ""));
        if (enough) { if (past || want >= n) out.nev_requested = (int)out.eigenvalues.size(); break; }
    }
    for (double r : out.rel_res) rel_res_ = std::max(rel_res_, r);
    out.n_converged = (int)out.modes_q.size();
    // what the app needs to superpose them: the rigid motions on the free unknowns
    Vec MR((size_t)n * 6);
    M.apply(R.data(), MR.data(), 6);
    auto dot = [n](const double *a, const double *b) {
        double s = 0;
        for (int i = 0; i < n; i++) s += a[i] * b[i];
        return s;
    };
    for (size_t k = 0; k < 6; k++) out.total_effective_mass[k] = dot(&R[k * (size_t)n], &MR[k * (size_t)n]);
    lap("participation");
    std::vector<Vec> stress;
    more.push_back({0, tm_.mass()});
    for (size_t at = 0; at < out.modes_q.size(); at++) {
        const Vec &q = out.modes_q[at];
        std::array<double, 6> pf, em;
        for (size_t k = 0; k < 6; k++) { pf[k] = dot(q.data(), &MR[k * (size_t)n]); em[k] = pf[k] * pf[k]; }
        out.participation_factors.push_back(pf);
        out.effective_mass.push_back(em);
        Vec u((size_t)tm_.n), U;
        c.expand(q.data(), u.data(), false);
        tm_.displacement(u, U);
        out.modes_u.push_back(std::move(U));
        if (res_ && res_->stress()) {
            stress.emplace_back();
            more.back().first = -out.eigenvalues[at];
            tm_.nodal_stress(tm_.state(u, nullptr, more, preload, preload ? pre : nullptr), stress.back());
        }
    }
    t_solve_ += seconds() - t;
    t = seconds();
    lap("shapes, stress");
    if (res_) res_->modes((int)s + 1, out, [&](size_t k, Vec &S) { S.swap(stress[k]); });
    if (!o_.write_dat.empty()) write_modal_dat(o_.write_dat, out);
    f_u_.close();
    bin(o_.write_u, out.modes_u);
    bin(o_.write_modes, out.modes_u);
    lap("written");
    t_write_ += seconds() - t;
    more_ += " \"analysis\": \"modal\",\n \"nev\": " + std::to_string(out.nev_requested) + ",\n \"n_converged\": " + std::to_string(out.n_converged) + ",\n \"iters\": " + std::to_string(out.iters) + ",\n";
    more_ += " \"shift\": " + text(out.shift) + ",\n \"eigenvalues\": " + text(out.eigenvalues) + ",\n \"freq_rad\": " + text(out.freq_rad) + ",\n \"freq_hz\": " + text(out.freq_hz) + ",\n";
    more_ += " \"participation_factors\": " + text(out.participation_factors) + ",\n \"effective_mass\": " + text(out.effective_mass) + ",\n \"total_effective_mass\": " + text(out.total_effective_mass) + ",\n";
    k_.reset(); // the factor is that of the search, and A may be the tangent of a loaded part
}

// K x = -lambda Kg x with Kg of the loads of the *BUCKLE step alone. With PERTURBATION the part carries the loads `before` of the last
// static step, which do not grow: preload and pre are its displacements and stresses, and K is the tangent stiffness there.
// A pressure turns with the wall, in both loads: a ring folds at 3 EI/R^3 and not at 4, which CalculiX gives.
//   CalculiX manual 2.7, "Buckling analysis", *BUCKLE and *STEP
void ThinRun::factors(size_t s, const Supports &sup, const Loads &before, const Vec *preload, const State *pre)
{
    Loads l;
    tm_.step_loads(s, l);
    Supports held = sup; // a support that a step before has moved stays where it is
    if (s > 0) {
        Supports own;
        tm_.step_supports(s, own);
        for (auto &h : held)
            if (!own.count(h.first)) h.second = 0;
    }
    const bool stays = preload && !before.face.empty(), grows = !l.face.empty(); // the pressures
    const Vec none(!preload && grows ? (size_t)tm_.n : 0);
    std::shared_ptr<const LoadEdges> at_before, at_l;
    if (stays) at_before = tm_.load_edges(before, *preload, held);
    if (grows) at_l = tm_.load_edges(l, preload ? *preload : none, held);
    const bool unclear = (stays && at_before->unclear) || (grows && at_l->unclear), turns = !unclear && (stays || grows);
    if (unclear) std::fprintf(stderr, "the edge of the area under pressure has no clear direction: the pressure of the buckling step keeps its direction everywhere, as if it did not turn with the wall\n");
    Terms more;
    if (preload) {
        more.push_back({1, tm_.geometric(*pre)});
        if (tm_.spins(before)) more.push_back({-1, tm_.softening(before)});
        if (turns && stays) more.push_back({1, tm_.follower(before, *preload, at_before)});
    }
    // The stiffness of an element: with what the preload adds to it, and under `shift` times the growing loads
    double shift = 0;
    ElementMatrix load;
    const ElementMatrix stiff = tm_.stiffness(preload);
    const ElementTimes strains = tm_.stiffness_times(preload);
    const auto with = with_extra(tm_.el, stiff, strains, more, shift, load);
    const ElementMatrix &shifted = with.first;
    const ElementTimes &quickly = with.second;
    Vec u;
    if (!preload) {
        if (k_ && k_->chol.single) k_.reset();
        u = statics(held, l);
    } else { // what the growing loads do to the loaded part
        const double t = seconds();
        Conditions now = tm_.conditions(held);
        const bool same = k_ && k_->c.same_matrix(now);
        if (same) { // never two factors at a time
            k_->chol = Direct();
            k_->levels.reset();
            k_->c = std::move(now);
        } else {
            k_ = nullptr;
            k_ = std::make_unique<Solid>();
            k_->c = std::move(now);
            reduced_pattern(tm_.el, k_->c, k_->A);
            std::string what;
            if (tm_.rigid_motions(k_->c, k_->A, &what) > 0) fail("the supports leave the part free to " + what + ": hold it so that it can neither move nor turn");
        }
        const Conditions &c = k_->c;
        n_free_ = c.nq;
        if (n_free_ < 1) fail("*BUCKLE: every node of the part is held");
        const auto above = [&] {
            fail(same ? "the preload alone already buckles the part (or is above its critical speed): its stiffness is no longer positive, so there is no buckling factor for further loads"
                      : "the stiffness of the preloaded part is not positive with the supports of the *BUCKLE step, so there is no buckling factor: these supports differ from those of the preload and may leave a piece loose, or the preload alone already buckles the part");
        };
        method_ = "direct";
        if (!k_->chol.factor(k_->A, tm_.el, c, shifted, quickly)) above();
        lap("factor of the loaded part");
        t_build_ += seconds() - t;
        const double t1 = seconds();
        Vec f = tm_.forces(l, preload), g; // a pressure that grows pushes on the wall where the preload has moved it
        tm_.check_idle(f);
        if (std::any_of(c.u0.begin(), c.u0.end(), [](double v) { return v != 0; })) {
            element_forces(tm_.el, shifted, c.u0, g);
            for (size_t i = 0; i < f.size(); i++) f[i] -= g[i];
        }
        Vec b((size_t)c.nq), q((size_t)c.nq);
        c.gather(f.data(), b.data());
        double weak = 1;
        k_->chol.solve(b.data(), q.data(), 1, 1e-6, &weak);
        if (!(weak > 1e-14)) above();
        rel_res_ = std::max(rel_res_, k_->chol.last_error);
        if (!(k_->chol.last_error < 1e-4)) fail("the equations of the " + tm_.kind + " could not be solved accurately under the preload (relative error about " + text(k_->chol.last_error) + "): the preload is close to the buckling load, or the part is too thin for its size");
        u.resize((size_t)tm_.n);
        c.expand(q.data(), u.data());
        t_solve_ += seconds() - t1;
    }
    double t = seconds();
    const Conditions &c = k_->c;
    BuckleOut out;
    out.nev_requested = std::max(1, d_.step_opts[s].buckle_nev);
    out.preload_rel_res = rel_res_;
    const State S = tm_.state(u, &l, more, preload, pre);
    load = tm_.geometric(S);
    if (turns && grows)
        load = [stress = std::move(load), turn = tm_.follower(l, preload ? *preload : none, at_l)](int e, double *K) {
            stress(e, K);
            turn(e, K);
        };
    if (job_.on && (turns || unclear)) std::printf(turns ? "@note pressure_turns\n" : "@note pressure_turns_unclear\n");
    tm_.displacement(u, out.u_preload);
    tm_.nodal_stress(S, out.s_preload);
    Slim G = element_slim(tm_.el, c, load, k_->A);
    for (double &v : G.val) v = -v;
    t_build_ += seconds() - t;
    t = seconds();
    // The buckling factors lie close together, a search on the stiffness alone takes tens of steps for them. So the lowest one is
    // estimated, and the search is made on the stiffness under 0.98 of that load, where it stands far above the others. That
    // stiffness is positive only if no factor lies below, so the factorization is the proof. The factors of the opposite load
    // are found in the same way from their side.
    //   R. G. Grimes, J. G. Lewis, H. D. Simon, SIAM J. Matrix Anal. Appl. 15 (1994)
    double sign = 1; // a pair of the search: K x = f G x, theta = sign / (f - shift)
    Pencil p;
    p.n = c.nq;
    p.G = [&](const double *x, double *y, int k) {
        G.apply(x, y, k);
        if (sign < 0) for (size_t i = 0; i < (size_t)p.n * (size_t)k; i++) y[i] = -y[i];
    };
    p.solve_A = [&](const double *b, double *x, int k) { k_->chol.solve_quick(b, x, k); };
    p.solve_fine = [&](const double *b, double *x, int k) { k_->chol.solve(b, x, k); };
    struct Found { double f; Vec x; double res; };
    std::vector<Found> found;
    bool complete = true;
    const int want = out.nev_requested;
    auto search = [&](bool both) {
        Pairs pr = largest_pairs(p, want, both, 1e-7, std::max(300, 10 * want));
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  %d steps, %d polish, noise %.1e, on the side of %.6g\n", pr.steps, pr.polish, pr.noise, shift);
        complete = complete && pr.complete;
        for (size_t k = 0; k < pr.theta.size(); k++) {
            if (!(both ? std::fabs(pr.theta[k]) : pr.theta[k]) || (!both && !(pr.theta[k] > 1e-12 * std::fabs(pr.theta[0])))) break;
            found.push_back({shift + sign / pr.theta[k], std::move(pr.x[k]), pr.res[k]});
        }
        lap("factors");
    };
    // The lowest factor of each sign, 0: not known. Of one sign when only that is asked for
    auto estimate = [&](bool both, double (&low)[2]) {
        const int block = p.block;
        p.block = 8;
        const Pairs pr = largest_pairs(p, both ? 2 : 1, both, 2e-2, 120);
        p.block = block;
        if (pr.complete)
            for (const double theta : pr.theta) {
                const double f = theta ? shift + sign / theta : 0;
                double &l = low[f < 0];
                if (f && (both || theta > 0) && (!l || std::fabs(f) < std::fabs(l))) l = f;
            }
        lap("lowest factor, roughly");
    };
    auto put = [&](double f) { // the stiffness under a load just below f
        for (const double part : {0.98, 0.9, 0.6}) {
            shift = part * f;
            if (k_->chol.factor(k_->A, tm_.el, c, shifted, quickly)) { lap("factor under load"); return true; }
        }
        shift = 0;
        return false;
    };
    double low[2] = {0, 0};
    lap("geometric stiffness");
    estimate(o_.negative, low);
    bool good = low[0] || low[1];
    if (good) {
        int side = !low[0] || (low[1] && -low[1] < low[0]);
        good = put(low[side]);
        if (good) {
            sign = side ? -1 : 1;
            search(false);
            if (o_.negative) {
                side = 1 - side;
                sign = -sign;
                const double last = (int)found.size() < want ? 1e300 : std::fabs(found[(size_t)want - 1].f);
                bool none = false;
                if (!low[side] && last < 1e300) {
                    // Often there is no such load, or a far one, and a search for it finds no end. The stiffness under the last
                    // load found, turned round, is positive only if none lies closer
                    const double here = std::exchange(shift, (side ? -1 : 1) * last);
                    none = k_->chol.factor(k_->A, tm_.el, c, shifted, quickly);
                    if (!none) {
                        shift = here;
                        if (!k_->chol.factor(k_->A, tm_.el, c, shifted, quickly)) fail("the stiffness is not positive");
                    }
                    lap(none ? "no load of the other sign" : "a load of the other sign");
                }
                if (!low[side] && !none) { // seen from here
                    double two[2] = {0, 0};
                    estimate(false, two);
                    low[side] = two[side];
                }
                if (none) {}
                else if (!low[side]) search(false); // not found quickly: all of them from here
                else if (0.9 * std::fabs(low[side]) < last && (good = put(low[side]))) search(false);
            }
        }
        if (!good) {
            found.clear();
            complete = true;
            if (!k_->chol.factor(k_->A, tm_.el, c, shifted, quickly)) fail("the stiffness is not positive");
        }
    }
    if (!good) { sign = 1; search(o_.negative); }
    std::stable_sort(found.begin(), found.end(), [](const Found &a, const Found &b) { return std::fabs(a.f) < std::fabs(b.f); });
    if ((int)found.size() > want) found.resize((size_t)want);
    for (const Found &one : found) {
        out.factors.push_back(one.f);
        Vec v((size_t)tm_.n), U;
        c.expand(one.x.data(), v.data(), false);
        tm_.displacement(v, U);
        out.modes_u.push_back(std::move(U));
        out.mode_res.push_back(one.res);
        rel_res_ = std::max(rel_res_, one.res);
    }
    if (!complete && (int)out.factors.size() < std::min(out.nev_requested, c.nq)) fail("only " + std::to_string(out.factors.size()) + " of " + std::to_string(out.nev_requested) + " buckling factors converged");
    out.pure_tension = out.factors.empty();
    k_->chol = Direct(); // it asks for elements under a load that ends here
    t_solve_ += seconds() - t;
    t = seconds();
    double um = 0, vm = 0;
    Vec v((size_t)m_.n_nodes);
    for (double a : out.u_preload) um = std::max(um, std::fabs(a));
    for (size_t k = 0; k < v.size(); k++) vm = std::max(vm, v[k] = mises(&out.s_preload[6 * k]));
    if (res_) res_->buckling((int)s + 1, out); // beside the steps before
    else if (job_.on) {
        ResultFile rf(job_.result, m_);
        rf.table("eigenvalues", 1, out.factors);
        for (size_t k = 0; k < out.modes_u.size(); k++) {
            double big = 0;
            for (double a : out.modes_u[k]) big = std::max(big, std::fabs(a));
            rf.nodal("mode_shape", 1, (int)k + 1, 3, out.modes_u[k], out.factors[k], big > 0 ? 1 / big : 1);
        }
        rf.close();
    }
    if (!o_.write_dat.empty()) write_buckle_dat(o_.write_dat, out);
    f_u_.close();
    f_vm_.close();
    bin(o_.write_u, {out.u_preload});
    bin(o_.write_vm, {v});
    bin(o_.write_modes, out.modes_u);
    t_write_ += seconds() - t;
    more_ += " \"buckle\": true,\n \"n_modes_requested\": " + std::to_string(out.nev_requested) + ",\n \"n_modes\": " + std::to_string(out.factors.size()) + ",\n";
    if (turns) more_ += " \"pressure_turns\": true,\n";
    if (unclear) more_ += " \"pressure_turns_unclear\": true,\n";
    more_ += " \"pure_tension\": " + std::string(out.pure_tension ? "true" : "false") + ",\n \"buckling_factors\": " + text(out.factors) + ",\n";
    more_ += " \"u_max_preload\": " + text(um) + ",\n \"vm_peak_preload\": " + text(vm) + ",\n";
}

void ThinRun::go()
{
    const double t0 = seconds();
    const size_t ns = d_.steps.size();
    if (ns == 0) fail("the deck has no *STEP");
    size_t last = ns; // the *FREQUENCY or *BUCKLE step
    for (size_t s = 0; s < ns; s++) {
        const auto &so = d_.step_opts[s];
        if (last < ns) fail(std::string("a step after a *") + (d_.step_opts[last].is_buckle ? "BUCKLE" : "FREQUENCY") + " step is not supported with " + tm_.kind);
        if (so.is_frequency || so.is_buckle) last = s;
        else if (so.perturbation) fail("*STEP, PERTURBATION with *STATIC is not supported with " + tm_.kind);
    }
    one_static_ = last == 1 && ns == 1;
    if (job_.on && !d_.step_opts[0].is_buckle) res_ = std::make_unique<StaticResults>(job_, m_);
    if (o_.set_threads) { // OMP_NUM_THREADS is a limit
        const int want = 1 + tm_.n / 6000;
        if (want < omp_get_max_threads()) omp_set_num_threads(want);
    }
    if (!o_.write_u.empty()) {
        f_u_.open(o_.write_u, std::ios::binary);
        if (!f_u_) fail("cannot write " + o_.write_u);
    }
    if (!o_.write_vm.empty()) {
        f_vm_.open(o_.write_vm, std::ios::binary);
        if (!f_vm_) fail("cannot write " + o_.write_vm);
    }
    Supports sup;
    Loads l;
    // what the model can say about its supports and loads before anything is solved: not supported rather than failed
    for (size_t s = 0; s < ns; s++) {
        tm_.step_supports(s, sup);
        if (s != last || !d_.step_opts[s].is_buckle) tm_.step_loads(s, l);
        else { Loads own; tm_.step_loads(s, own); }
    }
    lap("checks");
    job_.model = true;
    job_.progress(10, "solving");
    const bool known = ns == 1 && last != 0; // one static step: what the checks found is what it needs
    if (!known) { sup.clear(); l = Loads(); }
    Vec u;
    State S;
    for (size_t s = 0; s < ns; s++) {
        const auto &so = d_.step_opts[s];
        if (!known) tm_.step_supports(s, sup);
        if (so.is_buckle) { factors(s, sup, l, so.perturbation && s > 0 ? &u : nullptr, so.perturbation && s > 0 ? &S : nullptr); break; }
        if (!known) tm_.step_loads(s, l);
        if (so.is_frequency) { modes(s, sup, l, so.perturbation && s > 0 ? &u : nullptr, &S); break; }
        u = statics(sup, l);
        S = tm_.state(u, &l);
        lap("stress");
        write_static(s, u, S);
    }
    if (res_) res_->close();
    f_u_.close();
    f_vm_.close();
    lap("close");
    std::string j = "{\n \"n_nodes\": " + std::to_string(m_.n_nodes) + ",\n \"n_elems\": " + std::to_string(m_.n_elems) + ",\n \"n_dof\": " + std::to_string(n_free_) + ",\n";
    j += " \"element\": \"" + std::string(tm_.n_beams() == 0 ? "shell" : tm_.n_shells() == 0 ? "beam" : "shell and beam") + "\",\n \"method\": \"" + method_ + "\",\n \"threads\": " + std::to_string(omp_get_max_threads()) + ",\n \"n_steps\": " + std::to_string(ns) + ",\n";
    j += more_;
    if (shift_ > 0) j += " \"shift\": " + text(shift_) + ",\n";
    if (!u_max_.empty()) j += " \"u_max\": " + text(u_max_) + ",\n \"vm_peak_per_step\": " + text(vm_peak_) + ",\n \"vm_peak\": " + text(*std::max_element(vm_peak_.begin(), vm_peak_.end())) + ",\n";
    j += " \"rel_res\": " + text(rel_res_) + ",\n \"t_read\": " + text(o_.t_read) + ",\n \"t_setup\": " + text(t_build_) + ",\n \"t_solve\": " + text(t_solve_) + ",\n \"t_write\": " + text(t_write_) + ",\n";
    j += " \"t_total\": " + text(o_.t_read + seconds() - t0) + "\n}\n";
    std::fputs(j.c_str(), stdout);
    if (!o_.json.empty()) {
        std::ofstream f(o_.json, std::ios::binary);
        if (!(f << j)) fail("cannot write " + o_.json);
    }
}
} // namespace

void solve_thin(const Deck &d, Job &job, const ThinOpts &o)
{
    auto run = std::make_unique<ThinRun>(d, job, o);
    run->go();
    if (o.last) run.release(); // the end of the process gives the memory back at once
}

} // namespace fs
