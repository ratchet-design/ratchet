// Reader of the engine's CalculiX deck (job.inp and the mesh it includes) and of ccx's ASCII result file.
#include "fastsolve.hpp"
#include "elastic.hpp"
#include "mesh_bin.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs {
namespace {

inline bool is_ws(char c) noexcept
{
    return c == ' ' || (unsigned char)(c - '\t') <= (unsigned char)('\r' - '\t');
}

inline bool is_sep(char c) noexcept
{
    return c == ',' || is_ws(c);
}

inline bool is_dig(char c) noexcept
{
    return (unsigned char)(c - '0') <= 9u;
}

inline int deck_threads(size_t nr) noexcept
{
    if (nr < 4096) return 1;
#ifdef _OPENMP
    const int mx = omp_get_max_threads();
    if (mx <= 1) return 1;
    return std::min(mx, std::min(8, (int)(nr / 4096) + 1));
#else
    (void)nr;
    return 1;
#endif
}

std::map<std::filesystem::path, std::string> &given()
{
    static std::map<std::filesystem::path, std::string> files;
    return files;
}

std::filesystem::path full(const std::string &path) { return std::filesystem::absolute(path).lexically_normal(); }

} // namespace

void hold_input(const std::string &path, std::string &&data) { given()[full(path)] = std::move(data); }
void drop_inputs() { given().clear(); }
const std::string *peek_input(const std::string &path)
{
    if (given().empty()) return nullptr;
    auto it = given().find(full(path));
    return it == given().end() ? nullptr : &it->second;
}
std::vector<std::string> held_inputs()
{
    std::vector<std::string> o;
    for (const auto &kv : given()) o.push_back(kv.first.string());
    return o;
}

std::string read_file(const std::string &path)
{
    if (!given().empty())
        if (auto it = given().find(full(path)); it != given().end()) return it->second; // a copy: a deck may include a file twice; drop_inputs() ends the job's files
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) fail("cannot open " + path);
    const std::streampos sz = f.tellg();
    if (sz >= 0) {
        std::string out((size_t)sz, '\0');
        if (sz > 0) {
            f.seekg(0, std::ios::beg);
            f.read(&out[0], sz);
            if (!f && !f.eof()) fail("cannot read " + path);
            out.resize((size_t)f.gcount());
        }
        return out;
    }
    f.clear();
    f.seekg(0, std::ios::beg);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

namespace {

inline std::string_view trim_sv(std::string_view s) noexcept
{
    size_t a = 0, b = s.size();
    while (a < b && is_ws(s[a])) a++;
    while (b > a && is_ws(s[b - 1])) b--;
    return s.substr(a, b - a);
}

std::string upper(std::string_view s)
{
    std::string out(s);
    for (auto &c : out)
        if (c >= 'a' && c <= 'z') c = (char)(c - ('a' - 'A'));
    return out;
}

std::vector<std::string_view> split_sv(std::string_view s, char sep)
{
    std::vector<std::string_view> out;
    size_t a = 0;
    for (;;) {
        size_t b = s.find(sep, a);
        if (b == std::string_view::npos) { out.push_back(trim_sv(s.substr(a))); break; }
        out.push_back(trim_sv(s.substr(a, b - a)));
        a = b + 1;
    }
    return out;
}

// The fields of a data row; empty ones at its end do not count.
std::vector<std::string_view> split_row(std::string_view r)
{
    auto w = split_sv(r, ',');
    while (!w.empty() && w.back().empty()) w.pop_back();
    return w;
}

struct Block {
    std::string kw, where;
    std::map<std::string, std::string> opt;
    std::vector<std::string_view> rows;
};

// The parameters the reader uses, per card. A card with any other one is refused: it would be read as another card.
// (*MODEL CHANGE, *MESH BINARY and *INHERENT STRAIN check their own; NSET of *NODE is not kept, a card that uses the
// set is refused; SOLVER names a solver of CalculiX.)
const std::map<std::string, std::vector<std::string>> CARD_PARAMS = {
    {"*NODE", {"NSET"}}, {"*ELEMENT", {"TYPE", "ELSET"}}, {"*NSET", {"NSET", "GENERATE"}}, {"*ELSET", {"ELSET", "GENERATE"}},
    {"*MATERIAL", {"NAME"}}, {"*ELASTIC", {"TYPE"}}, {"*DENSITY", {}}, {"*CONDUCTIVITY", {"TYPE"}}, {"*SPECIFIC HEAT", {}},
    {"*EXPANSION", {"TYPE", "ZERO", "USER"}}, {"*PLASTIC", {"HARDENING"}}, {"*PHYSICAL CONSTANTS", {"ABSOLUTE ZERO", "STEFAN BOLTZMANN"}},
    {"*INITIAL CONDITIONS", {"TYPE"}}, {"*SOLID SECTION", {"ELSET", "MATERIAL", "ORIENTATION"}}, {"*SHELL SECTION", {"ELSET", "MATERIAL", "OFFSET", "ORIENTATION"}}, {"*BEAM SECTION", {"ELSET", "MATERIAL", "SECTION", "OFFSET1", "OFFSET2"}}, {"*ORIENTATION", {"NAME", "SYSTEM"}},
    {"*AMPLITUDE", {"NAME", "TIME"}}, {"*SURFACE", {"NAME", "TYPE"}}, {"*SURFACE INTERACTION", {"NAME"}}, {"*SURFACE BEHAVIOR", {"PRESSURE-OVERCLOSURE"}},
    {"*FRICTION", {}}, {"*GAP CONDUCTANCE", {}}, {"*TIE", {"NAME", "POSITION TOLERANCE", "ADJUST", "CYCLIC SYMMETRY", "MULTISTAGE"}},
    {"*CONTACT PAIR", {"INTERACTION", "TYPE", "SMALL SLIDING", "ADJUST"}}, {"*TRANSFORM", {"NSET", "TYPE"}}, {"*SPRING", {"ELSET", "NONLINEAR", "ORIENTATION"}},
    {"*RIGID BODY", {"NSET", "REF NODE", "ROT NODE"}}, {"*EQUATION", {}}, {"*BOUNDARY", {"OP", "AMPLITUDE", "FIXED"}},
    {"*STEP", {"INC", "NLGEOM", "PERTURBATION"}}, {"*STATIC", {"DIRECT", "SOLVER"}}, {"*FREQUENCY", {"STORAGE", "SOLVER"}}, {"*BUCKLE", {"SOLVER"}},
    {"*DYNAMIC", {"DIRECT", "SOLVER"}}, {"*DAMPING", {"ALPHA", "BETA"}}, {"*TIME POINTS", {"NAME", "TIME", "GENERATE"}},
    {"*HEAT TRANSFER", {"STEADY STATE", "DIRECT", "DELTMX", "SOLVER"}}, {"*UNCOUPLED TEMPERATURE-DISPLACEMENT", {"STEADY STATE", "DIRECT", "DELTMX", "SOLVER"}}, {"*CLOAD", {"OP", "AMPLITUDE"}}, {"*DLOAD", {"OP", "AMPLITUDE"}},
    {"*CFLUX", {"OP", "AMPLITUDE"}}, {"*DFLUX", {"OP", "AMPLITUDE"}}, {"*FILM", {"OP", "AMPLITUDE", "FILM AMPLITUDE"}},
    {"*RADIATE", {"OP", "AMPLITUDE", "RADIATION AMPLITUDE"}}, {"*TEMPERATURE", {"OP", "AMPLITUDE", "FILE", "BSTEP", "SUBMODEL", "TIME DELAY", "USER"}},
};

void check_params(const Block &bl)
{
    auto it = CARD_PARAMS.find(bl.kw);
    if (it == CARD_PARAMS.end()) return;
    for (const auto &kv : bl.opt)
        if (!kv.first.empty() && std::find(it->second.begin(), it->second.end(), kv.first) == it->second.end())
            fail(bl.where + ": " + bl.kw + ", " + kv.first + (kv.second.empty() ? "" : "=" + kv.second) + " is not handled");
}

void take(const std::string &path, std::deque<std::string> &bufs, std::vector<Block> &blocks, int depth, std::vector<std::string> &paths)
{
    if (depth > 8) fail("*INCLUDE nested deeper than 8 files: " + path);
    paths.push_back(path);
    bufs.push_back(read_file(path));
    const std::string &text = bufs.back();
    // Each thread splits a part of the text that begins with a line; the cards are read afterwards, in their order.
    struct Card { size_t row; const char *a, *b; int line; };
    struct Part { std::vector<std::string_view> rows; std::vector<Card> cards; int lines = 0; };
    const int nt = deck_threads(text.size() / 64);
    std::vector<Part> parts((size_t)nt);
    const char *const text_end = text.data() + text.size();
    auto cut = [&](int t) {
        if (t == 0) return text.data();
        if (t == nt) return text_end;
        const char *p = text.data() + text.size() / (size_t)nt * (size_t)t - 1;
        const char *nl = (const char *)std::memchr(p, '\n', (size_t)(text_end - p));
        return nl ? nl + 1 : text_end;
    };
#pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
    for (int t = 0; t < nt; t++) {
        Part &pt = parts[(size_t)t];
        const char *p = cut(t), *const end = cut(t + 1);
        pt.rows.reserve((size_t)(end - p) / 40 + 16);
        while (p < end) {
            const char *nl = (const char *)std::memchr(p, '\n', (size_t)(end - p));
            const char *a = p, *b = nl ? nl : end;
            p = nl ? nl + 1 : end;
            pt.lines++;
            while (a < b && is_ws(*a)) a++;
            while (b > a && is_ws(b[-1])) b--;
            if (a == b) continue;
            if (*a != '*') pt.rows.emplace_back(a, (size_t)(b - a));
            else if (b - a < 2 || a[1] != '*') pt.cards.push_back({pt.rows.size(), a, b, pt.lines}); // ** is a comment
        }
    }
    std::vector<std::string_view> *cur_rows = (!blocks.empty() && !blocks.back().kw.empty()) ? &blocks.back().rows : nullptr;
    auto add_rows = [&](const std::string_view *r0, const std::string_view *r1) {
        if (r0 == r1) return;
        if (!cur_rows) fail(path + ":" + std::to_string(1 + std::count(text.data(), r0->data(), '\n')) + ": data line outside any card");
        cur_rows->insert(cur_rows->end(), r0, r1);
    };
    int line0 = 0;
    for (const Part &pt : parts) {
        const std::string_view *const rows = pt.rows.data();
        size_t done = 0;
        for (const Card &c : pt.cards) {
            add_rows(rows + done, rows + c.row);
            done = c.row;
            auto w = split_sv(std::string_view(c.a, (size_t)(c.b - c.a)), ',');
            Block bl;
            bl.kw = upper(w[0]);
            bl.where = path + ":" + std::to_string(line0 + c.line);
            for (size_t i = 1; i < w.size(); i++) {
                size_t q = w[i].find('=');
                if (q == std::string_view::npos) bl.opt[upper(w[i])] = "";
                else bl.opt[upper(trim_sv(w[i].substr(0, q)))] = std::string(trim_sv(w[i].substr(q + 1)));
            }
            if (bl.kw == "*INCLUDE") {
                auto it = bl.opt.find("INPUT");
                if (it == bl.opt.end()) fail(bl.where + ": *INCLUDE without INPUT=");
                size_t s = path.find_last_of("/\\");
                take((s == std::string::npos ? std::string() : path.substr(0, s + 1)) + it->second, bufs, blocks, depth + 1, paths);
                Block none; // data rows after an *INCLUDE belong to no card
                none.kw = "";
                none.where = bl.where;
                blocks.push_back(std::move(none));
                cur_rows = nullptr;
            } else {
                blocks.push_back(std::move(bl));
                cur_rows = &blocks.back().rows;
            }
        }
        add_rows(rows + done, rows + pt.rows.size());
        line0 += pt.lines;
    }
}

inline bool parse_i64_tok(const char *&p, const char *end, int64_t &val) noexcept
{
    const char *q = p;
    if (q >= end) return false;
    const bool neg = (*q == '-');
    if (*q == '-' || *q == '+') q++;
    uint64_t iv = 0;
    int nd = 0;
    while (q < end && is_dig(*q) && nd < 18) {
        iv = iv * 10u + (uint64_t)(*q - '0');
        q++;
        nd++;
    }
    if (nd > 0 && (q == end || is_sep(*q))) {
        val = neg ? -(int64_t)iv : (int64_t)iv;
        p = q;
        return true;
    }
    return false;
}

inline bool parse_f64_tok(const char *&p, const char *end, double &val) noexcept
{
    if (p >= end) return false;
    const char *q = p;
    if (*q == '+') {
        if (q + 1 >= end || (!is_dig(q[1]) && q[1] != '.')) return false;
        q++;
    }
    double v = 0.0;
    auto res = std::from_chars(q, end, v);
    if (res.ec == std::errc()) {
        val = v;
        p = res.ptr;
        return true;
    }
    if (res.ec == std::errc::result_out_of_range && res.ptr > q) {
        const size_t len = (size_t)(res.ptr - p);
        if (len < 127) {
            char buf[128];
            std::memcpy(buf, p, len);
            buf[len] = '\0';
            char *se = nullptr;
            val = std::strtod(buf, &se);
            if (se > buf) { p += (se - buf); return true; }
        }
    }
    return false;
}

// all numbers of the rows; commas and blanks separate
void nums(const Block &bl, Vec &out)
{
    for (std::string_view r : bl.rows) {
        const char *p = r.data(), *const end = p + r.size();
        for (;;) {
            while (p < end && is_sep(*p)) p++;
            if (p >= end) break;
            int64_t iv = 0;
            if (parse_i64_tok(p, end, iv)) {
                out.push_back((double)iv);
                continue;
            }
            double v = 0.0;
            if (!parse_f64_tok(p, end, v))
                fail(bl.where + ": " + bl.kw + ": not a number in row '" + std::string(r) + "'");
            out.push_back(v);
        }
    }
}

// The same for rows of whole numbers, on all threads; false: something else stands among them. An element may go on in the
// next row, so the rows say nothing about where one ends.
bool ints(const Block &bl, NoInitVec<int64_t> &out)
{
    const std::ptrdiff_t nr = (std::ptrdiff_t)bl.rows.size();
    const int nt = deck_threads((size_t)nr);
    std::vector<size_t> at((size_t)nt + 1, 0);
    bool ok = true;
#pragma omp parallel num_threads(nt) reduction(&& : ok) if (nt > 1)
    {
        int me = 0, n = 1;
#ifdef _OPENMP
        me = omp_get_thread_num();
        n = omp_get_num_threads();
#endif
        const std::ptrdiff_t r0 = nr * me / n, r1 = nr * (me + 1) / n;
        NoInitVec<int64_t> own;
        own.reserve((size_t)(r1 - r0) * 11 + 11);
        for (std::ptrdiff_t r = r0; r < r1 && ok; r++) {
            const char *p = bl.rows[(size_t)r].data(), *const end = p + bl.rows[(size_t)r].size();
            for (;;) {
                while (p < end && is_sep(*p)) p++;
                if (p >= end) break;
                int64_t v = 0;
                if (!parse_i64_tok(p, end, v)) { ok = false; break; }
                own.push_back(v);
            }
        }
        at[(size_t)me + 1] = own.size();
#pragma omp barrier
#pragma omp single
        {
            for (int t = 0; t < nt; t++) at[(size_t)t + 1] += at[(size_t)t];
            out.resize(at[(size_t)nt]);
        }
        std::copy(own.begin(), own.end(), out.begin() + (std::ptrdiff_t)at[(size_t)me]);
    }
    return ok;
}

inline bool is_int_sv(std::string_view s) noexcept
{
    if (s.empty()) return false;
    for (char c : s)
        if (!is_dig(c)) return false;
    return true;
}

inline int64_t parse_u64_digits(std::string_view s) noexcept
{
    uint64_t v = 0;
    for (char c : s) v = v * 10u + (uint64_t)(c - '0');
    return (int64_t)v;
}

inline bool parse_node_row(std::string_view r, int64_t &nid, double &x, double &y, double &z) noexcept
{
    const char *p = r.data(), *const end = p + r.size();
    while (p < end && is_sep(*p)) p++;
    if (!parse_i64_tok(p, end, nid)) return false;
    auto next_f64 = [&](double &v) noexcept -> bool {
        while (p < end && is_sep(*p)) p++;
        if (!parse_f64_tok(p, end, v)) return false;
        return p == end || is_sep(*p);
    };
    if (!next_f64(x) || !next_f64(y) || !next_f64(z)) return false;
    while (p < end && is_sep(*p)) p++;
    return p == end;
}

inline bool parse_set_row_ints(std::string_view r, std::vector<int64_t> &dst)
{
    const char *p = r.data(), *const end = p + r.size();
    while (p < end) {
        const char *c = (const char *)std::memchr(p, ',', (size_t)(end - p));
        const char *e = c ? c : end;
        const char *a = p, *b = e;
        p = c ? c + 1 : end;
        while (a < b && is_ws(*a)) a++;
        while (b > a && is_ws(b[-1])) b--;
        if (a == b) continue;
        uint64_t v = 0;
        for (const char *q = a; q < b; q++) {
            if (!is_dig(*q)) return false;
            v = v * 10u + (uint64_t)(*q - '0');
        }
        dst.push_back((int64_t)v);
    }
    return true;
}

} // namespace

// To a *DYNAMIC deck with contact the app adds one element NL_ENERGY on four held nodes of its own, which only steers the
// time step of CalculiX. It is no part of the model: its cards, and its rows in cards for all nodes, are left out.
static void drop_energy_element(std::vector<Block> &blocks)
{
    const std::string name = "NL_ENERGY";
    auto named = [&](const Block &b) {
        return std::any_of(b.opt.begin(), b.opt.end(), [&](const auto &o) { return upper(o.second) == name; });
    };
    std::set<std::string> own{name};
    for (const Block &b : blocks)
        if (b.kw == "*NODE" && named(b))
            for (std::string_view r : b.rows) own.insert(std::string(split_sv(r, ',')[0]));
    if (own.size() == 1) return;
    std::vector<Block> kept;
    bool in_mat = false;
    for (Block &b : blocks) {
        const bool law = b.kw == "*ELASTIC" || b.kw == "*DENSITY";
        if (!law) in_mat = b.kw == "*MATERIAL" && named(b);
        if (named(b) || (law && in_mat)) continue;
        if (b.kw == "*BOUNDARY" || b.kw == "*INITIAL CONDITIONS") {
            const size_t n = b.rows.size();
            b.rows.erase(std::remove_if(b.rows.begin(), b.rows.end(), [&](std::string_view r) {
                return own.count(upper(split_sv(r, ',')[0])) > 0;
            }), b.rows.end());
            if (n && b.rows.empty()) continue;
        }
        kept.push_back(std::move(b));
    }
    blocks.swap(kept);
}

// A support on nodes that a *RIGID BODY moves holds the body: u + turn x r of its reference and its rotation node (r: from the
// reference node to the held node). All held directions of a body together leave at most six independent equations. Those with
// one term become supports of the two nodes, the others *EQUATION rows. Supports of the two nodes themselves come first: what they
// hold already is not held again, and a support that contradicts them is refused.
static void hold_rigid_bodies(Deck &d)
{
    if (d.thin()) return;
    d.rigid_held = d.rigid.empty();
    if (d.rigid_held) return;
    std::unordered_map<int64_t, int> body; // node -> rigid body
    for (size_t b = 0; b < d.rigid.size(); b++) {
        const auto it = d.nsets.find(d.rigid[b].nset);
        if (it == d.nsets.end()) return; // the model says so
        for (int64_t id : it->second) if (id != d.rigid[b].ref && id != d.rigid[b].rot) body.emplace(id, (int)b);
    }
    auto each = [&](const std::string &name, auto &&fn) { // the nodes of a set, or one node, that belong to a body
        const auto it = d.nsets.find(name);
        if (it != d.nsets.end()) { for (int64_t id : it->second) { const auto b = body.find(id); if (b != body.end()) fn(id, b->second); } }
        else { const auto b = body.find(std::atoll(name.c_str())); if (b != body.end()) fn(b->first, b->second); }
    };
    std::unordered_map<int64_t, std::array<double, 3>> place;
    std::unordered_map<int64_t, std::array<double, 9>> axes; // *TRANSFORM of the held nodes: three rows
    for (const auto &tr : d.transforms) each(tr.nset, [&](int64_t id, int) { place[id]; });
    auto need_places = [&](const std::vector<Deck::Bound> &bs) { for (const auto &x : bs) if (x.a <= 3) each(x.name, [&](int64_t id, int) { place[id]; }); };
    need_places(d.bound);
    for (const auto &so : d.step_opts) need_places(so.bound);
    d.rigid_held = true;
    if (place.empty()) return;
    for (const auto &r : d.rigid) place[r.ref];
    for (size_t k = 0; k < d.nid.size(); k++) {
        const auto it = place.find(d.nid[k]);
        if (it != place.end()) it->second = {d.X[3 * k], d.X[3 * k + 1], d.X[3 * k + 2]};
    }
    typedef std::array<double, 3> V3;
    auto cross = [](const V3 &a, const V3 &b) { return V3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; };
    auto dot = [](const V3 &a, const V3 &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    auto unit = [&](V3 a) { const double l = std::sqrt(dot(a, a)); if (l > 0.0) for (double &v : a) v /= l; return a; };
    for (const auto &tr : d.transforms)
        each(tr.nset, [&](int64_t id, int) {
            V3 e1{tr.a[0], tr.a[1], tr.a[2]}, e2{tr.b[0], tr.b[1], tr.b[2]}, e3;
            if (tr.cylindrical) {
                const V3 &x = place[id];
                e3 = unit({tr.b[0] - tr.a[0], tr.b[1] - tr.a[1], tr.b[2] - tr.a[2]});
                const V3 dx{x[0] - tr.a[0], x[1] - tr.a[1], x[2] - tr.a[2]};
                const double h = dot(dx, e3);
                e1 = {dx[0] - h * e3[0], dx[1] - h * e3[1], dx[2] - h * e3[2]};
                if (std::sqrt(dot(e1, e1)) <= 1e-12 * std::max(1.0, std::sqrt(dot(dx, dx)))) refuse("*TRANSFORM: a node of a rigid body lies on the axis");
                e1 = unit(e1);
                e2 = cross(e3, e1);
            } else {
                e1 = unit(e1);
                e3 = unit(cross(e1, e2));
                e2 = cross(e3, e1);
            }
            axes[id] = {e1[0], e1[1], e1[2], e2[0], e2[1], e2[2], e3[0], e3[1], e3[2]};
            d.rigid_turned.push_back(id);
        });
    bool large = false;
    for (const auto &so : d.step_opts) large = large || so.nlgeom;
    // A support: e . (u + turn x r) = val. pin: 0..2 the reference node's u, 3..5 the turn of the rotation node, -1 a node of the body.
    struct Row { V3 e, r; int pin, col, when; double val; };
    struct Col { const Deck::Bound *x; int when; }; // values that follow one amplitude; when: the step, -1 before the first
    std::map<int64_t, std::vector<std::pair<int, int>>> pilot; // reference and rotation nodes: body, first pin
    for (size_t b = 0; b < d.rigid.size(); b++) { pilot[d.rigid[b].ref].push_back({(int)b, 0}); pilot[d.rigid[b].rot].push_back({(int)b, 3}); }
    auto each_pilot = [&](const std::string &name, auto &&fn) {
        const auto it = d.nsets.find(name);
        auto one = [&](int64_t id) { const auto q = pilot.find(id); if (q != pilot.end()) for (const auto &w : q->second) fn(w.first, w.second); };
        if (it != d.nsets.end()) for (int64_t id : it->second) one(id);
        else one(std::atoll(name.c_str()));
    };
    std::vector<char> pilot_turned(d.rigid.size(), 0);
    for (const auto &tr : d.transforms) each_pilot(tr.nset, [&](int b, int) { pilot_turned[(size_t)b] = 1; });
    std::vector<std::map<std::pair<int64_t, int>, Row>> own(d.rigid.size()), pins(d.rigid.size()); // in force: by node and direction
    std::deque<std::vector<Deck::Bound>> kept; // the lists as they were: cols and like point into them
    std::vector<Col> cols;
    const double tiny = 1e-5; // the coordinates of a deck are rounded: less than this is no direction of its own
    auto held = [&](std::vector<Deck::Bound> &bound, int when, bool anew) {
        if (anew) for (size_t b = 0; b < own.size(); b++) { own[b].clear(); pins[b].clear(); }
        std::vector<const Deck::Bound *> like(d.rigid.size(), nullptr);
        std::vector<std::array<char, 6>> moved(d.rigid.size(), std::array<char, 6>{}); // pins this list sets or changes
        kept.push_back(bound);
        for (const auto &x : kept.back()) {
            int col = -1;
            if (x.has_val && x.val != 0.0 && !x.hold) {
                for (size_t c = 0; c < cols.size(); c++) if (cols[c].when == when && cols[c].x->amp == x.amp) col = (int)c;
                if (col < 0) { col = (int)cols.size(); cols.push_back({&x, when}); }
            }
            const double val = col < 0 ? 0.0 : x.val;
            for (int dof = std::max(x.a, 1); dof <= std::min(x.b, 3); dof++) {
                each(x.name, [&](int64_t id, int b) {
                    const auto &o = like[(size_t)b];
                    if (o && o->hold != x.hold) refuse("*BOUNDARY, FIXED beside another support on the nodes of one rigid body is not handled");
                    if (!o) like[(size_t)b] = &x;
                    Row w;
                    const V3 &p = place[id], &c = place[d.rigid[(size_t)b].ref];
                    w.r = {p[0] - c[0], p[1] - c[1], p[2] - c[2]};
                    w.e = {dof == 1 ? 1.0 : 0.0, dof == 2 ? 1.0 : 0.0, dof == 3 ? 1.0 : 0.0};
                    const auto ax = axes.find(id);
                    if (ax != axes.end()) for (int i = 0; i < 3; i++) w.e[(size_t)i] = ax->second[(size_t)(3 * (dof - 1) + i)];
                    w.pin = -1; w.col = col; w.when = when; w.val = val;
                    own[(size_t)b][{id, dof}] = w;
                });
                each_pilot(x.name, [&](int b, int first) {
                    const int c = first + dof - 1;
                    Row w{V3{}, V3{}, c, col, when, val};
                    const auto it = pins[(size_t)b].find({0, c});
                    if (it == pins[(size_t)b].end() || val != 0.0 || it->second.val != 0.0) moved[(size_t)b][(size_t)c] = 1;
                    pins[(size_t)b][{0, c}] = w;
                });
            }
        }
        std::vector<Deck::Bound> more;
        for (size_t b = 0; b < own.size(); b++) {
            if (own[b].empty() || (!like[b] && std::find(moved[b].begin(), moved[b].end(), 1) == moved[b].end())) continue;
            if (pilot_turned[b]) refuse("supports on the nodes of a rigid body whose reference or rotation node has a *TRANSFORM are not handled");
            double L = 0.0, big = 0.0;
            for (const auto &w : own[b]) L = std::max(L, std::sqrt(dot(w.second.r, w.second.r)));
            if (!(L > 0.0)) L = 1.0;
            const size_t nc = 6 + cols.size();
            auto line = [&](const Row &w) { // u, turns times L, a value per amplitude
                std::vector<double> v(nc, 0.0);
                if (w.pin >= 0) v[(size_t)w.pin] = 1.0;
                else { const V3 q = cross(w.r, w.e); for (size_t i = 0; i < 3; i++) { v[i] = w.e[i]; v[3 + i] = q[i] / L; } }
                if (w.col >= 0) v[6 + (size_t)w.col] = w.pin >= 3 ? w.val * L : w.val;
                for (size_t c = 6; c < nc; c++) big = std::max(big, std::fabs(v[c]));
                return v;
            };
            std::vector<std::vector<double>> P, A, M; // the two nodes, all of the body's nodes, those to be written now
            std::vector<int> pivot;
            std::vector<const Row *> R;
            bool again = false; // a new hold of the two nodes changes what the earlier supports of the body's nodes ask of the rest
            for (const auto &w : pins[b]) { P.push_back(line(w.second)); pivot.push_back(w.second.pin); }
            for (const auto &w : own[b]) {
                A.push_back(line(w.second));
                for (size_t c = 0; c < 6; c++) again = again || (w.second.when != when && moved[b][c] && std::fabs(A.back()[c]) > tiny);
                if (large) for (const auto &q : pins[b])
                    if (q.second.pin >= 3 && q.second.val != 0.0 && std::fabs(A.back()[(size_t)q.second.pin]) > tiny) refuse("with NLGEOM a support on the nodes of a rigid body that is turned by its rotation node is not handled");
            }
            size_t i = 0;
            for (const auto &w : own[b]) { if (again || w.second.when == when) { M.push_back(A[i]); R.push_back(&w.second); } i++; }
            const size_t held_before = P.size();
            auto reduce = [&](std::vector<std::vector<double>> &Q, std::vector<int> &pv) { // Gauss-Jordan: P first, then the largest entry of all as the pivot
                Q.insert(Q.begin(), P.begin(), P.end());
                pv.resize(held_before);
                for (size_t n = 0; n < 6; n++) {
                    size_t pr = n, pc = 0;
                    if (n < held_before) pc = (size_t)pv[n];
                    else {
                        double best = 0.0;
                        for (size_t r = n; r < Q.size(); r++)
                            for (size_t c = 0; c < 6; c++) if (std::fabs(Q[r][c]) > best) { best = std::fabs(Q[r][c]); pr = r; pc = c; }
                        if (best <= tiny) break;
                        std::swap(Q[n], Q[pr]);
                        pv.push_back((int)pc);
                    }
                    const double g = Q[n][pc];
                    for (double &v : Q[n]) v /= g;
                    for (size_t r = 0; r < Q.size(); r++) {
                        const double f = Q[r][pc];
                        if (r == n || f == 0.0) continue;
                        for (size_t c = 0; c < nc; c++) Q[r][c] -= f * Q[n][c];
                        Q[r][pc] = 0.0;
                    }
                }
                for (size_t r = pv.size(); r < Q.size(); r++)
                    for (size_t c = 6; c < nc; c++)
                        if (std::fabs(Q[r][c]) > tiny * big) refuse("the supports on the nodes of a rigid body and on its reference and rotation node move them in a way the body cannot follow");
            };
            if (M.size() < A.size()) { std::vector<int> pv = pivot; reduce(A, pv); }
            if (R.empty()) continue;
            reduce(M, pivot);
            if (large && pivot.size() < 6) { // the equations are those of a small turn: does every turn they leave keep them?
                for (int s = 0; s < 6; s++) {
                    std::array<double, 6> x{};
                    for (size_t c = 0; c < 6; c++) if (std::find(pivot.begin(), pivot.end(), (int)c) == pivot.end()) x[c] = std::sin(1.0 + 2.3 * (double)(c + 1) * (s + 1));
                    for (size_t n = 0; n < pivot.size(); n++) { double v = 0.0; for (size_t c = 0; c < 6; c++) if ((int)c != pivot[n]) v -= M[n][c] * x[c]; x[(size_t)pivot[n]] = v; }
                    const V3 t{x[3], x[4], x[5]};
                    const double a = std::sqrt(dot(t, t));
                    if (!(a > 0.0)) continue;
                    const V3 k = unit(t);
                    for (const Row *w : R) {
                        const V3 kr = cross(k, w->r), kkr = cross(k, kr);
                        double v = 0.0;
                        for (size_t j = 0; j < 3; j++) v += w->e[j] * (x[j] + (std::sin(a) * kr[j] + (1.0 - std::cos(a)) * kkr[j]) / L);
                        if (std::fabs(v) > 1e-4) refuse("with NLGEOM a support on the nodes of a rigid body that lets the body turn out of the held direction is not handled");
                    }
                }
            }
            bool released = when >= 0;
            for (const auto &so : d.step_opts) released = released || so.bc_op_new;
            for (size_t n = held_before; n < pivot.size(); n++) {
                Deck::Eq e;
                for (size_t c = 0; c < 6; c++) {
                    if ((int)c != pivot[n] && std::fabs(M[n][c]) <= tiny) continue;
                    e.node.push_back(c < 3 ? d.rigid[b].ref : d.rigid[b].rot);
                    e.dof.push_back((int)(c % 3) + 1);
                    e.coef.push_back(c < 3 ? M[n][c] : M[n][c] * L);
                }
                int col = -1;
                for (size_t c = 6; c < nc; c++)
                    if (std::fabs(M[n][c]) > tiny * big) {
                        if (col >= 0) refuse("supports with different amplitudes on the nodes of one rigid body are not handled");
                        col = (int)c - 6;
                    }
                if (e.node.size() == 1 && (col < 0 || cols[(size_t)col].when == when)) {
                    Deck::Bound x;
                    if (col >= 0) x = *cols[(size_t)col].x;
                    else if (like[b]) { x = *like[b]; x.val = 0.0; }
                    else { x.val = 0.0; x.has_val = true; }
                    x.name = std::to_string(e.node[0]);
                    x.a = x.b = e.dof[0];
                    if (col >= 0) x.val = M[n][6 + (size_t)col] / e.coef[0];
                    more.push_back(std::move(x));
                    continue;
                }
                if (released || col >= 0) refuse("a support on the nodes of a rigid body that moves or changes between steps is handled only along the axes of the model");
                d.eq.push_back(std::move(e));
            }
        }
        bound.insert(bound.end(), more.begin(), more.end());
    };
    held(d.bound, -1, false);
    for (size_t s = 0; s < d.step_opts.size(); s++) {
        auto &so = d.step_opts[s];
        if (so.bound.empty() && !so.bc_op_new) continue;
        const auto own0 = own, pins0 = pins;
        held(so.bound, (int)s, so.bc_op_new);
        if (so.perturbation) { own = own0; pins = pins0; } // its supports are its own
    }
}

Deck read_deck(const std::string &job)
{
    std::deque<std::string> bufs;
    std::vector<Block> blocks;
    std::vector<std::string> sources;
    struct Lap { // FS_PROF=1: the time spent in the reader so far
        const bool on = std::getenv("FS_PROF") != nullptr;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        void operator()(const char *what) const { if (on) std::fprintf(stderr, "prof: deck %s at %.1f ms\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
        ~Lap() { (*this)("read"); }
    } lap;
    take(job, bufs, blocks, 0, sources);
    lap("lines");
    drop_energy_element(blocks);
    Deck D;
    D.sources = std::move(sources);
    int cur_mat = -1;
    int cur_si = -1;
    bool has_constit = false;
    bool in_step = false;
    std::string out_points; // TIME POINTS= and FREQUENCY= of the output cards; they hold for the later steps too
    int out_freq = 1;
    Vec a;
    auto parse_double = [](std::string_view s, const std::string &where, const std::string &kw) -> double {
        const char *p = s.data(), *const end = p + s.size();
        double v = 0.0;
        if (!parse_f64_tok(p, end, v) || p != end)
            fail(where + ": " + kw + ": not a number '" + std::string(s) + "'");
        return v;
    };
    // Rows stress, plastic strain, temperature of *PLASTIC and *CYCLIC HARDENING: one curve after the other, by temperature
    auto hardening_curves = [&](const Block &bl) {
        std::vector<Deck::Material::Curve> cs;
        for (std::string_view r : bl.rows) {
            auto w = split_row(r);
            if (w.size() < 2 || w.size() > 3) fail(bl.where + ": " + bl.kw + " row '" + std::string(r) + "' needs stress, plastic strain and an optional temperature");
            const double s = parse_double(w[0], bl.where, bl.kw), p = parse_double(w[1], bl.where, bl.kw), T = w.size() > 2 ? parse_double(w[2], bl.where, bl.kw) : 0.0;
            if (cs.empty() || T != cs.back().temp) {
                if (!cs.empty() && T < cs.back().temp) fail(bl.where + ": " + bl.kw + ": the temperatures must increase");
                cs.push_back({T, {}});
            }
            auto &c = cs.back().pts;
            if (!(s > 0.0) || p < 0.0 || (!c.empty() && p < c.back().second)) fail(bl.where + ": " + bl.kw + " invalid table entry '" + std::string(r) + "'");
            c.push_back({s, p});
        }
        if (cs.empty()) fail(bl.where + ": " + bl.kw + " requires at least one row (stress, plastic strain)");
        return cs;
    };
    // FILE= of a card: a relative path is taken from the deck that holds the card, like *INCLUDE
    auto deck_rel_path = [](const Block &bl, std::string fp) -> std::string {
        const bool absolute = !fp.empty() && (fp[0] == '/' || fp[0] == '\\' || (fp.size() > 1 && fp[1] == ':'));
        if (!absolute) {
            const std::string src = bl.where.substr(0, bl.where.rfind(':'));
            const size_t sl = src.find_last_of("/\\");
            if (sl != std::string::npos) fp = src.substr(0, sl + 1) + fp;
        }
        return fp;
    };
    auto parse_set = [&](const Block &bl, std::map<std::string, std::vector<int64_t>> &sets, const std::string &set_name, bool generate) {
        auto &set = sets[set_name];
        if (generate) {
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() != 2 && w.size() != 3)
                    fail(bl.where + ": " + bl.kw + ", GENERATE rows must hold first, last[, step]");
                int64_t first = (int64_t)parse_double(w[0], bl.where, bl.kw);
                int64_t last = (int64_t)parse_double(w[1], bl.where, bl.kw);
                int64_t step = w.size() == 3 ? std::max<int64_t>(1, (int64_t)parse_double(w[2], bl.where, bl.kw)) : 1;
                if (first <= last) set.reserve(set.size() + (size_t)((last - first) / step + 1));
                for (int64_t v = first; v <= last; v += step) set.push_back(v);
            }
        } else {
            const size_t nr = bl.rows.size();
            const int nt = deck_threads(nr);
            bool par_done = false;
            if (nt > 1) {
                std::vector<std::vector<int64_t>> chunks((size_t)nt);
                std::atomic<bool> all_int{true};
                const std::string_view *rows = bl.rows.data();
#pragma omp parallel num_threads(nt)
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
                    const int nact = omp_get_num_threads();
#else
                    const int tid = 0, nact = 1;
#endif
                    const size_t lo = (size_t)tid * nr / (size_t)nact;
                    const size_t hi = (size_t)(tid + 1) * nr / (size_t)nact;
                    auto &loc = chunks[(size_t)tid];
                    loc.reserve((hi - lo) * 8);
                    for (size_t i = lo; i < hi; i++) {
                        if (!all_int.load(std::memory_order_relaxed)) break;
                        if (!parse_set_row_ints(rows[i], loc)) {
                            all_int.store(false, std::memory_order_relaxed);
                            break;
                        }
                    }
                }
                if (all_int.load(std::memory_order_relaxed)) {
                    size_t tot = 0;
                    for (const auto &ch : chunks) tot += ch.size();
                    set.reserve(set.size() + tot);
                    for (const auto &ch : chunks) set.insert(set.end(), ch.begin(), ch.end());
                    par_done = true;
                }
            }
            if (!par_done) {
                for (std::string_view r : bl.rows) {
                    for (std::string_view tok : split_sv(r, ',')) {
                        if (tok.empty()) continue;
                        if (is_int_sv(tok)) {
                            set.push_back(parse_u64_digits(tok));
                        } else {
                            std::string ref = upper(tok);
                            auto it = sets.find(ref);
                            if (it == sets.end()) fail(bl.where + ": " + bl.kw + ": unknown referenced set '" + std::string(tok) + "'");
                            set.insert(set.end(), it->second.begin(), it->second.end());
                        }
                    }
                }
            }
        }
    };
    // *FILM and *RADIATE: a sink temperature and a coefficient on the faces L1..L4 (or L) of a target
    auto exchange_rows = [&](const Block &bl, char L, const char *coef, const char *coef_name, const char *amp_key, auto list, bool Deck::StepOpts::*op_new) {
        auto opt = [&](const char *k) { const auto it = bl.opt.find(k); return it == bl.opt.end() ? std::string() : it->second; };
        if (!in_step) fail(bl.where + ": " + bl.kw + " outside a *STEP");
        const std::string l(1, L), amp = upper(opt("AMPLITUDE")), coef_amp = upper(opt(amp_key));
        auto &so = D.step_opts.back();
        auto &to = so.*list;
        if (upper(opt("OP")) == "NEW") { so.*op_new = true; to.clear(); }
        to.reserve(to.size() + bl.rows.size());
        for (std::string_view r : bl.rows) {
            auto w = split_row(r);
            if (w.size() < 4) fail(bl.where + ": " + bl.kw + " row '" + std::string(r) + "' needs target, type (" + l + "1.." + l + "4|" + l + "), sink_temp, and " + coef);
            std::string ty = upper(w[1]);
            if (ty != l && ty != l + "1" && ty != l + "2" && ty != l + "3" && ty != l + "4")
                fail(bl.where + ": " + bl.kw + " type '" + std::string(w[1]) + "' is not handled (supported: " + l + "1.." + l + "4, " + l + ")");
            const double ts = parse_double(w[2], bl.where, bl.kw);
            const double v = parse_double(w[3], bl.where, bl.kw);
            if (v < 0.0 || !std::isfinite(v)) fail(bl.where + ": " + bl.kw + " " + coef_name + " must be non-negative");
            to.push_back({upper(w[0]), std::move(ty), ts, v, amp, coef_amp});
        }
    };
    auto read_increments = [&](const Block &bl, Deck::StepOpts &so) {
        auto w = split_sv(bl.rows[0], ',');
        double t_end = (w.size() > 1 && !w[1].empty()) ? parse_double(w[1], bl.where, bl.kw) : 1.0;
        double dt0 = (w.size() > 0 && !w[0].empty()) ? parse_double(w[0], bl.where, bl.kw) : t_end;
        double dt_min = (w.size() > 2 && !w[2].empty()) ? parse_double(w[2], bl.where, bl.kw) : std::min(1e-5 * t_end, dt0);
        double dt_max = (w.size() > 3 && !w[3].empty()) ? parse_double(w[3], bl.where, bl.kw) : so.dynamic ? dt0 : t_end; // *DYNAMIC: the time step is held
        if (!(t_end > 0) || !(dt0 > 0) || !(dt_min > 0) || !(dt_max > 0))
            fail(bl.where + ": " + bl.kw + " increment parameters must be positive");
        so.t_end = t_end;
        so.dt0 = std::min(dt0, t_end);
        so.dt_min = std::min(dt_min, so.dt0);
        so.dt_max = std::min(dt_max, t_end);
    };
    auto parse_bound_rows = [&](const Block &bl, std::vector<Deck::Bound> &dst, const std::string &amp) {
        for (std::string_view r : bl.rows) {
            auto w = split_sv(r, ',');
            if (w.size() < 2 || !is_int_sv(w[1])) fail(bl.where + ": *BOUNDARY row '" + std::string(r) + "' needs a node or set and a dof");
            if (w.size() > 2 && !w[2].empty() && !is_int_sv(w[2])) fail(bl.where + ": *BOUNDARY row '" + std::string(r) + "': the last dof is not a number");
            int d0 = (int)parse_u64_digits(w[1]);
            int d1 = (w.size() > 2 && !w[2].empty()) ? (int)parse_u64_digits(w[2]) : d0;
            bool has_val = (w.size() > 3 && !w[3].empty());
            double val = has_val ? parse_double(w[3], bl.where, bl.kw) : 0.0;
            if (has_val && bl.opt.count("FIXED")) fail(bl.where + ": *BOUNDARY, FIXED takes no value (it holds the current displacement)");
            dst.push_back({upper(w[0]), d0, d1, val, has_val, amp, bl.opt.count("FIXED") > 0});
        }
    };
    for (const auto &bl : blocks) {
        const std::string &kw = bl.kw;
        if (bl.rows.size() > 4096) lap((kw + " from").c_str());
        auto opt = [&](const char *k) { auto it = bl.opt.find(k); return it == bl.opt.end() ? std::string() : it->second; };
        auto has = [&](const char *k) { return bl.opt.count(k) > 0; };
        a.clear();
        if (in_step && (kw == "*NODE FILE" || kw == "*EL FILE" || kw == "*NODE OUTPUT" || kw == "*ELEMENT OUTPUT") && (has("TIME POINTS") || has("FREQUENCY"))) {
            out_points = upper(opt("TIME POINTS"));
            out_freq = has("FREQUENCY") ? std::max(1, std::atoi(opt("FREQUENCY").c_str())) : 1;
            D.step_opts.back().out_points = out_points;
            D.step_opts.back().out_freq = out_freq;
        }
        if (kw.empty() || kw == "*HEADING" || kw == "*NODE PRINT" || kw == "*EL PRINT" || kw == "*NODE FILE" || kw == "*EL FILE" ||
            kw == "*NODE OUTPUT" || kw == "*ELEMENT OUTPUT" || kw == "*OUTPUT" || kw == "*CONTACT FILE" || kw == "*CONTACT PRINT" ||
            kw == "*CONTACT OUTPUT" || kw == "*SECTION PRINT") continue;
        check_params(bl);
        if (kw != "*SURFACE INTERACTION" && kw != "*SURFACE BEHAVIOR" && kw != "*FRICTION" && kw != "*GAP CONDUCTANCE") cur_si = -1;
        if (kw != "*ELASTIC" && kw != "*DENSITY" && kw != "*DAMPING" && kw != "*CONDUCTIVITY" && kw != "*SPECIFIC HEAT" && kw != "*EXPANSION" &&
            kw != "*PLASTIC" && kw != "*CYCLIC HARDENING" && kw != "*HYPERELASTIC") cur_mat = -1; // only these cards continue a *MATERIAL
        if (kw == "*NODE") {
            const size_t first = D.nid.size();
            const size_t nr = bl.rows.size();
            bool fast_ok = (nr > 0);
            if (fast_ok) {
                const size_t base = D.nid.size();
                D.nid.resize(base + nr);
                D.X.resize(3 * (base + nr));
                auto *nid_dst = D.nid.data() + base;
                double *x_dst = D.X.data() + 3 * base;
                const std::string_view *rows = bl.rows.data();
                const int nt = deck_threads(nr);
                std::atomic<bool> ok{true};
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
                for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)nr; i++) {
                    if (!ok.load(std::memory_order_relaxed)) continue;
                    int64_t nid = 0;
                    double x = 0, y = 0, z = 0;
                    if (!parse_node_row(rows[i], nid, x, y, z)) {
                        ok.store(false, std::memory_order_relaxed);
                        continue;
                    }
                    nid_dst[i] = nid;
                    x_dst[3 * (size_t)i] = x;
                    x_dst[3 * (size_t)i + 1] = y;
                    x_dst[3 * (size_t)i + 2] = z;
                }
                fast_ok = ok.load(std::memory_order_relaxed);
                if (!fast_ok) {
                    D.nid.resize(base);
                    D.X.resize(3 * base);
                }
            }
            if (!fast_ok && nr > 0) {
                nums(bl, a);
                if (a.size() % 4) fail(bl.where + ": *NODE rows must hold an id and 3 coordinates");
                D.nid.reserve(D.nid.size() + a.size() / 4);
                D.X.reserve(D.X.size() + 3 * (a.size() / 4));
                for (size_t i = 0; i < a.size(); i += 4) {
                    D.nid.push_back((int64_t)a[i]);
                    D.X.insert(D.X.end(), {a[i + 1], a[i + 2], a[i + 3]});
                }
            }
            if (has("NSET")) {  // the nodes of this card are also a set
                auto &set = D.nsets[upper(opt("NSET"))];
                set.insert(set.end(), D.nid.begin() + (std::ptrdiff_t)first, D.nid.end());
            }
        } else if (kw == "*ELEMENT") {
            const std::string et = upper(opt("TYPE"));
            std::vector<int64_t> *eset = has("ELSET") ? &D.elsets[upper(opt("ELSET"))] : nullptr;
            if (et == "C3D10") {
                NoInitVec<int64_t> v;
                const bool whole = ints(bl, v);
                if (whole) {
                    if (v.size() % 11) fail(bl.where + ": *ELEMENT, TYPE=C3D10 needs an id and 10 nodes per element");
                    const std::ptrdiff_t ne = (std::ptrdiff_t)(v.size() / 11);
                    const size_t e0 = D.eid.size(), c0 = D.conn.size(), s0 = eset ? eset->size() : 0;
                    D.eid.resize(e0 + (size_t)ne);
                    D.conn.resize(c0 + 10 * (size_t)ne);
                    if (eset) eset->resize(s0 + (size_t)ne);
                    const int nt = deck_threads((size_t)ne);
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
                    for (std::ptrdiff_t e = 0; e < ne; e++) {
                        const int64_t *w = &v[11 * (size_t)e];
                        D.eid[e0 + (size_t)e] = w[0];
                        if (eset) (*eset)[s0 + (size_t)e] = w[0];
                        for (int k = 0; k < 10; k++) D.conn[c0 + 10 * (size_t)e + (size_t)k] = w[k + 1];
                    }
                }
                if (!whole) {
                    nums(bl, a);
                    if (a.size() % 11) fail(bl.where + ": *ELEMENT, TYPE=C3D10 needs an id and 10 nodes per element");
                    const size_t ne = a.size() / 11;
                    D.eid.reserve(D.eid.size() + ne);
                    D.conn.reserve(D.conn.size() + 10 * ne);
                    if (eset) eset->reserve(eset->size() + ne);
                    for (size_t i = 0; i < a.size(); i += 11) {
                        const int64_t eid = (int64_t)a[i];
                        D.eid.push_back(eid);
                        if (eset) eset->push_back(eid);
                        for (int k = 1; k <= 10; k++) D.conn.push_back((int64_t)a[i + k]);
                    }
                }
            } else if (et == "SPRING1") {
                nums(bl, a);
                if (a.size() % 2) fail(bl.where + ": *ELEMENT, TYPE=SPRING1 needs an id and 1 node per element");
                for (size_t i = 0; i < a.size(); i += 2) {
                    const int64_t eid = (int64_t)a[i];
                    if (eset) eset->push_back(eid);
                    D.spring_elems.push_back({eid, Deck::SpringType::Spring1, (int64_t)a[i + 1], -1});
                }
            } else if (et == "SPRING2" || et == "SPRINGA") {
                nums(bl, a);
                if (a.size() % 3) fail(bl.where + ": *ELEMENT, TYPE=" + et + " needs an id and 2 nodes per element");
                const Deck::SpringType st = (et == "SPRING2") ? Deck::SpringType::Spring2 : Deck::SpringType::SpringA;
                for (size_t i = 0; i < a.size(); i += 3) {
                    const int64_t eid = (int64_t)a[i];
                    if (eset) eset->push_back(eid);
                    D.spring_elems.push_back({eid, st, (int64_t)a[i + 1], (int64_t)a[i + 2]});
                }
            } else if (et == "S6") {
                NoInitVec<int64_t> v;
                if (ints(bl, v)) a.assign(v.begin(), v.end());
                else nums(bl, a);
                if (a.size() % 7) fail(bl.where + ": *ELEMENT, TYPE=S6 needs an id and 6 nodes per element");
                for (size_t i = 0; i < a.size(); i += 7) {
                    D.shell_eid.push_back((int64_t)a[i]);
                    if (eset) eset->push_back((int64_t)a[i]);
                    for (int k = 1; k <= 6; k++) D.shell_conn.push_back((int64_t)a[i + k]);
                }
            } else if (et == "B31" || et == "B31R" || et == "B33" || et == "B32" || et == "B32R") {
                nums(bl, a);
                const size_t nn = et[2] == '2' ? 3 : 2;
                if (a.size() % (nn + 1)) fail(bl.where + ": *ELEMENT, TYPE=" + et + " needs an id and " + std::to_string(nn) + " nodes per element");
                for (size_t i = 0; i < a.size(); i += nn + 1) {
                    if (eset) eset->push_back((int64_t)a[i]);
                    for (size_t k = 1; k < nn; k++) D.beam_elems.push_back({(int64_t)a[i], (int64_t)a[i + k], (int64_t)a[i + k + 1], et == "B33", k > 1});
                }
            } else {
                fail(bl.where + ": element type '" + opt("TYPE") + "': only C3D10, S6, B31, B32, B33, SPRING1, SPRING2, SPRINGA are handled");
            }
        } else if (kw == "*NSET") {
            if (!has("NSET")) fail(bl.where + ": *NSET without NSET=");
            parse_set(bl, D.nsets, upper(opt("NSET")), has("GENERATE"));
        } else if (kw == "*ELSET") {
            if (!has("ELSET")) fail(bl.where + ": *ELSET without ELSET=");
            parse_set(bl, D.elsets, upper(opt("ELSET")), has("GENERATE"));
        } else if (kw == "*MESH BINARY") {
            // fastsolve card: C3D10 nodes, elements and sets from a FSMESH01 file (mesh_bin.hpp), appended like
            // further *NODE / *ELEMENT / *NSET / *ELSET cards
            if (in_step) fail(bl.where + ": *MESH BINARY inside a *STEP");
            for (const auto &kv : bl.opt)
                if (kv.first != "FILE") fail(bl.where + ": *MESH BINARY parameter " + kv.first + " is not handled (supported: FILE=)");
            if (opt("FILE").empty()) fail(bl.where + ": *MESH BINARY needs FILE=<mesh file>");
            if (!bl.rows.empty()) fail(bl.where + ": *MESH BINARY takes no data lines");
            const std::string mesh_file = deck_rel_path(bl, opt("FILE"));
            D.sources.push_back(mesh_file);
            read_mesh_bin(mesh_file, D, bl.where);
        } else if (kw == "*MATERIAL") {
            std::string name = upper(opt("NAME"));
            if (name.empty()) fail(bl.where + ": *MATERIAL without NAME=");
            Deck::Material mat;
            mat.name = name;
            D.materials.push_back(std::move(mat));
            cur_mat = (int)D.materials.size() - 1;
        } else if (kw == "*ELASTIC") {
            if (cur_mat < 0) fail(bl.where + ": *ELASTIC outside a *MATERIAL block");
            nums(bl, a);
            auto &mat = D.materials[cur_mat];
            if (mat.has_elastic) fail(bl.where + ": duplicate *ELASTIC in material '" + mat.name + "'");
            read_elastic_table(mat, has("TYPE") ? upper(opt("TYPE")) : std::string("ISO"), a, bl.where);
            mat.has_elastic = true;
            has_constit = true;
            if (D.E == 0) { D.E = mat.E; D.nu = mat.nu; }
        } else if (kw == "*DENSITY") {
            if (cur_mat < 0) fail(bl.where + ": *DENSITY outside a *MATERIAL block");
            nums(bl, a);
            if (a.empty() || a[0] < 0) fail(bl.where + ": *DENSITY requires a non-negative density value");
            D.materials[cur_mat].has_density = true;
            D.materials[cur_mat].density = a[0];
        } else if (kw == "*DAMPING") {
            if (cur_mat < 0) fail(bl.where + ": *DAMPING outside a *MATERIAL block");
            auto &mat = D.materials[cur_mat];
            if (has("ALPHA")) mat.damp_alpha = parse_double(opt("ALPHA"), bl.where, bl.kw);
            if (has("BETA")) mat.damp_beta = parse_double(opt("BETA"), bl.where, bl.kw);
            if (mat.damp_alpha < 0 || mat.damp_beta < 0) fail(bl.where + ": *DAMPING, ALPHA and BETA must not be negative");
        } else if (kw == "*CONDUCTIVITY") {
            if (cur_mat < 0) fail(bl.where + ": *CONDUCTIVITY outside a *MATERIAL block");
            std::string ty = has("TYPE") ? upper(opt("TYPE")) : std::string("ISO");
            const bool ortho = (ty == "ORTHO");
            if (ty != "ISO" && !ortho)
                fail(bl.where + ": *CONDUCTIVITY, TYPE=" + opt("TYPE") + " is not handled (supported: ISO, ORTHO)");
            if (bl.rows.empty()) fail(bl.where + ": *CONDUCTIVITY requires at least one row");
            auto &mat = D.materials[cur_mat];
            if (mat.has_conductivity) fail(bl.where + ": duplicate *CONDUCTIVITY in material '" + mat.name + "'");
            mat.cond_ortho = ortho;
            double prev_t = -1e300;
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                Deck::Material::CondRow row;
                if (!ortho) {
                    if (w.empty()) fail(bl.where + ": *CONDUCTIVITY row '" + std::string(r) + "' needs conductivity k");
                    const double kv = parse_double(w[0], bl.where, bl.kw);
                    if (!(kv > 0.0) || !std::isfinite(kv)) fail(bl.where + ": *CONDUCTIVITY requires k > 0");
                    row.k[0] = row.k[1] = row.k[2] = kv;
                    row.temp = (w.size() >= 2 && !w[1].empty()) ? parse_double(w[1], bl.where, bl.kw) : 0.0;
                } else {
                    if (w.size() < 3) fail(bl.where + ": *CONDUCTIVITY, TYPE=ORTHO row '" + std::string(r) + "' needs k11, k22, k33");
                    for (int c = 0; c < 3; c++) {
                        row.k[c] = parse_double(w[c], bl.where, bl.kw);
                        if (!(row.k[c] > 0.0) || !std::isfinite(row.k[c])) fail(bl.where + ": *CONDUCTIVITY, TYPE=ORTHO requires k > 0");
                    }
                    row.temp = (w.size() >= 4 && !w[3].empty()) ? parse_double(w[3], bl.where, bl.kw) : 0.0;
                }
                if (!mat.conductivity.empty() && row.temp < prev_t)
                    fail(bl.where + ": *CONDUCTIVITY temperatures must be non-decreasing");
                prev_t = row.temp;
                mat.conductivity.push_back(row);
            }
            mat.has_conductivity = true;
            has_constit = true;
        } else if (kw == "*SPECIFIC HEAT") {
            if (cur_mat < 0) fail(bl.where + ": *SPECIFIC HEAT outside a *MATERIAL block");
            if (bl.rows.empty()) fail(bl.where + ": *SPECIFIC HEAT requires at least one row");
            auto &mat = D.materials[cur_mat];
            if (mat.has_specific_heat) fail(bl.where + ": duplicate *SPECIFIC HEAT in material '" + mat.name + "'");
            double prev_t = -1e300;
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.empty()) fail(bl.where + ": *SPECIFIC HEAT row '" + std::string(r) + "' needs cp");
                const double cp = parse_double(w[0], bl.where, bl.kw);
                if (cp < 0.0 || !std::isfinite(cp)) fail(bl.where + ": *SPECIFIC HEAT requires cp >= 0");
                const double tv = (w.size() >= 2 && !w[1].empty()) ? parse_double(w[1], bl.where, bl.kw) : 0.0;
                if (!mat.specific_heat.empty() && tv < prev_t)
                    fail(bl.where + ": *SPECIFIC HEAT temperatures must be non-decreasing");
                prev_t = tv;
                mat.specific_heat.push_back({cp, tv});
            }
            mat.has_specific_heat = true;
        } else if (kw == "*EXPANSION") {
            if (cur_mat < 0) fail(bl.where + ": *EXPANSION outside a *MATERIAL block");
            if (has("USER")) fail(bl.where + ": *EXPANSION, USER is not handled");
            const std::string ty = has("TYPE") ? upper(opt("TYPE")) : std::string("ISO");
            const int et = ty == "ISO" ? 0 : ty == "ORTHO" ? 1 : ty == "ANISO" ? 2 : -1;
            if (et < 0) fail(bl.where + ": *EXPANSION, TYPE=" + opt("TYPE") + " is not handled (supported: ISO, ORTHO, ANISO)");
            if (bl.rows.empty()) fail(bl.where + ": *EXPANSION requires at least one row");
            auto &mat = D.materials[cur_mat];
            if (mat.has_expansion) fail(bl.where + ": duplicate *EXPANSION in material '" + mat.name + "'");
            mat.exp_type = et;
            mat.exp_zero = has("ZERO") ? parse_double(opt("ZERO"), bl.where, bl.kw) : 0.0;
            const size_t nc = et == 0 ? 1 : et == 1 ? 3 : 6;
            double prev_t = -1e300;
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() < nc || w.size() > nc + 1)
                    fail(bl.where + ": *EXPANSION, TYPE=" + ty + " row '" + std::string(r) + "' needs " + std::to_string(nc) + " coefficients and an optional temperature");
                double v[6];
                for (size_t c = 0; c < nc; c++) {
                    v[c] = parse_double(w[c], bl.where, bl.kw);
                    if (!std::isfinite(v[c])) fail(bl.where + ": *EXPANSION coefficients must be finite");
                }
                Deck::Material::ExpRow row;
                if (et == 0) {
                    row.a[0] = row.a[1] = row.a[2] = v[0];
                } else if (et == 1) {
                    row.a[0] = v[0]; row.a[1] = v[1]; row.a[2] = v[2];
                } else {
                    // ccx order a11 a22 a33 a12 a13 a23 -> fastsolve xx yy zz xy yz zx
                    row.a[0] = v[0]; row.a[1] = v[1]; row.a[2] = v[2];
                    row.a[3] = v[3]; row.a[4] = v[5]; row.a[5] = v[4];
                }
                row.temp = (w.size() > nc && !w[nc].empty()) ? parse_double(w[nc], bl.where, bl.kw) : 0.0;
                if (!mat.expansion.empty() && row.temp < prev_t)
                    fail(bl.where + ": *EXPANSION temperatures must be non-decreasing");
                prev_t = row.temp;
                mat.expansion.push_back(row);
            }
            mat.has_expansion = true;
        } else if (kw == "*PHYSICAL CONSTANTS") {
            if (has("ABSOLUTE ZERO")) {
                D.abs_zero = parse_double(opt("ABSOLUTE ZERO"), bl.where, bl.kw);
                D.has_abs_zero = true;
            }
            if (has("STEFAN BOLTZMANN")) {
                D.stefan_boltzmann = parse_double(opt("STEFAN BOLTZMANN"), bl.where, bl.kw);
                if (!(D.stefan_boltzmann > 0.0) || !std::isfinite(D.stefan_boltzmann))
                    fail(bl.where + ": *PHYSICAL CONSTANTS, STEFAN BOLTZMANN must be positive");
                D.has_stefan_boltzmann = true;
            }
        } else if (kw == "*INITIAL CONDITIONS") {
            const std::string ty = upper(opt("TYPE"));
            if (ty != "TEMPERATURE")
                fail(bl.where + ": *INITIAL CONDITIONS, TYPE=" + opt("TYPE") + " is not handled (supported: TEMPERATURE)");
            D.init_temp.reserve(D.init_temp.size() + bl.rows.size());
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() < 2) fail(bl.where + ": *INITIAL CONDITIONS row '" + std::string(r) + "' needs node/nset and temperature");
                D.init_temp.push_back({upper(w[0]), parse_double(w[1], bl.where, bl.kw)});
            }
        } else if (kw == "*PLASTIC") {
            if (cur_mat < 0) fail(bl.where + ": *PLASTIC outside a *MATERIAL block");
            const std::string h = has("HARDENING") ? upper(opt("HARDENING")) : std::string("ISOTROPIC");
            auto &mat = D.materials[cur_mat];
            mat.hardening = h == "ISOTROPIC" ? Deck::Material::ISOTROPIC : h == "KINEMATIC" ? Deck::Material::KINEMATIC : Deck::Material::COMBINED;
            if (mat.hardening == Deck::Material::COMBINED && h != "COMBINED")
                fail(bl.where + ": *PLASTIC, HARDENING=" + opt("HARDENING") + " is not handled (supported: ISOTROPIC, KINEMATIC, COMBINED)");
            mat.curve = hardening_curves(bl);
            mat.has_plastic = true;
        } else if (kw == "*CYCLIC HARDENING") {
            if (cur_mat < 0) fail(bl.where + ": *CYCLIC HARDENING outside a *MATERIAL block");
            D.materials[cur_mat].cyclic = hardening_curves(bl);
        } else if (kw == "*HYPERELASTIC") {
            if (cur_mat < 0) fail(bl.where + ": *HYPERELASTIC outside a *MATERIAL block");
            auto &mat = D.materials[cur_mat];
            size_t nc = 1, nd = 1;
            const char *law = "NEO HOOKE";
            if (has("MOONEY-RIVLIN")) { law = "MOONEY-RIVLIN"; mat.hyper_law = Deck::Material::MOONEY_RIVLIN; nc = 2; }
            else if (has("YEOH")) { law = "YEOH"; mat.hyper_law = Deck::Material::YEOH; nc = nd = 3; }
            else if (has("OGDEN")) {
                law = "OGDEN"; mat.hyper_law = Deck::Material::OGDEN;
                const double n = has("N") ? parse_double(opt("N"), bl.where, bl.kw) : 1.0;
                if (n != 1.0 && n != 2.0 && n != 3.0) fail(bl.where + ": *HYPERELASTIC, OGDEN: N must be 1, 2 or 3");
                nd = (size_t)n; nc = 2 * nd;
            } else if (!(has("NEO HOOKE") || has("NEO HOOKEAN") || has("NEO-HOOKE") || has("NEOHOOKE") || bl.opt.empty()))
                fail(bl.where + ": *HYPERELASTIC: this law is not handled (supported: NEO HOOKE, MOONEY-RIVLIN, YEOH, OGDEN)");
            nums(bl, a);
            if (a.size() != nc + nd && a.size() != nc + nd + 1)
                fail(bl.where + ": *HYPERELASTIC, " + law + " needs " + std::to_string(nc) + " constants and " + std::to_string(nd) + " values D, at one temperature");
            mat.hyp.assign(a.begin(), a.begin() + (std::ptrdiff_t)nc);
            mat.hyp_D.assign(a.begin() + (std::ptrdiff_t)nc, a.begin() + (std::ptrdiff_t)(nc + nd));
            mat.C10 = a[0];
            if (mat.hyper_law == Deck::Material::MOONEY_RIVLIN) mat.C10 = a[0] + a[1];
            if (mat.hyper_law == Deck::Material::OGDEN) {
                mat.C10 = 0.0;
                for (size_t i = 0; i < nc; i += 2) {
                    if (a[i + 1] == 0.0) fail(bl.where + ": *HYPERELASTIC, OGDEN: an exponent is 0");
                    mat.C10 += 0.5 * a[i];
                }
            }
            mat.D1 = mat.hyp_D[0];
            if (!(mat.C10 > 0) || !(mat.D1 > 0) || std::any_of(mat.hyp_D.begin(), mat.hyp_D.end(), [](double v) { return v < 0.0; }))
                fail(bl.where + ": *HYPERELASTIC, " + law + ": the initial shear modulus and D1 must be positive");
            mat.has_hyperelastic = true;
            has_constit = true;
            if (D.E == 0) {
                const double mu0 = 2.0 * mat.C10, K0 = 2.0 / mat.D1;
                D.E = 9.0 * K0 * mu0 / (3.0 * K0 + mu0);
                D.nu = (3.0 * K0 - 2.0 * mu0) / (2.0 * (3.0 * K0 + mu0));
            }
        } else if (kw == "*SOLID SECTION") {
            if (has("ELSET") || has("MATERIAL") || has("ORIENTATION")) {
                if (!has("ELSET") || !has("MATERIAL")) fail(bl.where + ": *SOLID SECTION needs both ELSET= and MATERIAL=");
                D.sections.push_back({upper(opt("ELSET")), upper(opt("MATERIAL")), upper(opt("ORIENTATION"))});
            }
        } else if (kw == "*SHELL SECTION") {
            Deck::ShellSection s;
            s.elset = upper(opt("ELSET"));
            s.material = upper(opt("MATERIAL"));
            s.where = bl.where;
            if (s.elset.empty() || s.material.empty()) fail(bl.where + ": *SHELL SECTION needs both ELSET= and MATERIAL=");
            if (has("OFFSET")) s.offset = parse_double(opt("OFFSET"), bl.where, bl.kw);
            if (has("ORIENTATION")) s.orientation = upper(opt("ORIENTATION"));
            nums(bl, a);
            if (a.size() != 1 || !(a[0] > 0)) fail(bl.where + ": *SHELL SECTION needs one positive thickness");
            s.thickness = a[0];
            D.shell_sections.push_back(std::move(s));
        } else if (kw == "*BEAM SECTION") {
            Deck::BeamProfile s;
            s.elset = upper(opt("ELSET"));
            s.material = upper(opt("MATERIAL"));
            s.shape = upper(opt("SECTION"));
            s.where = bl.where;
            const std::string at = bl.where + ": *BEAM SECTION";
            if (s.elset.empty() || s.material.empty()) fail(at + " needs both ELSET= and MATERIAL=");
            if (s.shape != "RECT" && s.shape != "CIRC" && s.shape != "PIPE" && s.shape != "BOX") fail(at + ", SECTION=" + s.shape + " is not handled (supported: RECT, CIRC, PIPE, BOX)");
            if (has("OFFSET1")) s.off[0] = parse_double(opt("OFFSET1"), bl.where, bl.kw);
            if (has("OFFSET2")) s.off[1] = parse_double(opt("OFFSET2"), bl.where, bl.kw);
            nums(bl, a);
            const size_t want = s.shape == "BOX" ? 6 : 2;
            if (a.size() != want && a.size() != want + 3) fail(at + ", SECTION=" + s.shape + " needs a row with " + std::to_string(want) + " sizes and, if wanted, a row with the direction 1");
            for (size_t i = 0; i < want; i++)
                if (!(a[i] > 0)) fail(at + ": the sizes must be positive");
            s.a = a[0];
            s.b = a[1];
            if (s.shape == "PIPE") { // outer radius, wall
                s.wall = a[1];
                s.a = s.b = 2 * a[0];
            } else if (s.shape == "BOX") {
                s.wall = a[2];
                for (size_t i = 3; i < 6; i++)
                    if (std::fabs(a[i] - s.wall) > 1e-9 * s.wall) fail(at + ", SECTION=BOX is only handled with four walls of the same thickness");
            }
            if (s.wall > 0 && !(2 * s.wall < std::min(s.a, s.b))) fail(at + ", SECTION=" + s.shape + ": the walls fill the section; use " + (s.shape == "BOX" ? "RECT" : "CIRC"));
            if (a.size() > want)
                for (size_t i = 0; i < 3; i++) s.dir[i] = a[want + i];
            D.beam_profiles.push_back(std::move(s));
        } else if (kw == "*ORIENTATION") {
            Deck::Orientation o;
            o.name = upper(opt("NAME"));
            const std::string sys = has("SYSTEM") ? upper(opt("SYSTEM")) : std::string("RECTANGULAR");
            if (o.name.empty()) fail(bl.where + ": *ORIENTATION without NAME=");
            if (sys != "RECTANGULAR" && sys != "CYLINDRICAL") fail(bl.where + ": *ORIENTATION, SYSTEM=" + sys + " is not handled (supported: RECTANGULAR, CYLINDRICAL)");
            nums(bl, a);
            if (bl.rows.size() != 1 || a.size() != 6) fail(bl.where + ": *ORIENTATION: one row with two points is handled, nothing else");
            o.cylindrical = sys == "CYLINDRICAL";
            for (int i = 0; i < 3; i++) { o.a[i] = a[(size_t)i]; o.b[i] = a[(size_t)i + 3]; }
            const double *p = o.a, *q = o.b;
            const double pp = p[0] * p[0] + p[1] * p[1] + p[2] * p[2], qq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2], pq = p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
            if (o.cylindrical ? !(pp + qq - 2.0 * pq > 0.0) : !(pp * qq - pq * pq > 1e-20 * pp * qq))
                fail(bl.where + ": *ORIENTATION: the two points give no direction");
            D.orientations.push_back(o);
        } else if (kw == "*AMPLITUDE") {
            std::string name = upper(opt("NAME"));
            if (name.empty()) fail(bl.where + ": *AMPLITUDE without NAME=");
            Deck::Amplitude amp;
            amp.name = name;
            if (has("TIME")) {
                std::string tm = upper(opt("TIME"));
                if (tm == "TOTAL TIME") amp.total_time = true;
                else if (tm == "STEP TIME") amp.total_time = false;
                else fail(bl.where + ": *AMPLITUDE, TIME=" + opt("TIME") + " is not handled (supported: STEP TIME, TOTAL TIME)");
            }
            nums(bl, a);
            if (a.size() < 2 || (a.size() % 2) != 0)
                fail(bl.where + ": *AMPLITUDE requires one or more (time, value) pairs");
            for (size_t i = 0; i < a.size(); i += 2) {
                if (i > 0 && a[i] < a[i - 2])
                    fail(bl.where + ": *AMPLITUDE time values must be non-decreasing");
                amp.pts.push_back({a[i], a[i + 1]});
            }
            D.amplitudes.push_back(std::move(amp));
        } else if (kw == "*TIME POINTS") {
            Deck::TimePoints tp;
            tp.name = upper(opt("NAME"));
            if (tp.name.empty()) fail(bl.where + ": *TIME POINTS without NAME=");
            const std::string tm = has("TIME") ? upper(opt("TIME")) : std::string("STEP TIME");
            if (tm != "STEP TIME" && tm != "TOTAL TIME") fail(bl.where + ": *TIME POINTS, TIME=" + tm + " is not handled (supported: STEP TIME, TOTAL TIME)");
            tp.total_time = tm == "TOTAL TIME";
            for (std::string_view r : bl.rows) {
                std::vector<double> v;
                for (std::string_view w : split_sv(r, ',')) if (!w.empty()) v.push_back(parse_double(w, bl.where, bl.kw));
                if (!has("GENERATE")) { tp.t.insert(tp.t.end(), v.begin(), v.end()); continue; }
                if (v.size() != 3 || !(v[2] > 0) || v[1] < v[0]) fail(bl.where + ": *TIME POINTS, GENERATE rows must hold first, last, increment");
                const int n = (int)std::floor((v[1] - v[0]) / v[2] * (1.0 + 1e-9) + 1e-9);
                for (int i = 0; i <= n; i++) tp.t.push_back(v[0] + i * v[2]);
            }
            std::sort(tp.t.begin(), tp.t.end());
            D.time_points.push_back(std::move(tp));
        } else if (kw == "*SURFACE") {
            std::string name = upper(opt("NAME"));
            if (name.empty()) fail(bl.where + ": *SURFACE without NAME=");
            bool is_node = false;
            if (has("TYPE")) {
                std::string ty = upper(opt("TYPE"));
                if (ty == "NODE") is_node = true;
                else if (ty == "ELEMENT") is_node = false;
                else fail(bl.where + ": *SURFACE, TYPE=" + opt("TYPE") + " is not handled (supported: ELEMENT, NODE)");
            }
            Deck::Surface *surf = nullptr;
            for (auto &s : D.surfaces) {
                if (s.name == name) {
                    if (s.is_node != is_node) fail(bl.where + ": *SURFACE '" + name + "' redefined with conflicting TYPE=");
                    surf = &s;
                    break;
                }
            }
            if (!surf) {
                Deck::Surface ns;
                ns.name = name;
                ns.is_node = is_node;
                D.surfaces.push_back(std::move(ns));
                surf = &D.surfaces.back();
            }
            if (is_node) {
                for (std::string_view r : bl.rows) {
                    auto w = split_row(r);
                    if (w.empty()) continue;
                    if (w.size() == 2 && !w[0].empty() && !w[1].empty()) {
                        const char *p = w[1].data(), *const end = p + w[1].size();
                        double wt = 0.0;
                        if (parse_f64_tok(p, end, wt) && p == end && std::isfinite(wt)) {
                            if (!(wt > 0.0)) fail(bl.where + ": *SURFACE, TYPE=NODE area weight must be positive");
                            surf->node_refs.push_back(upper(w[0]));
                            surf->node_weights.push_back(wt);
                            continue;
                        }
                    }
                    for (std::string_view tok : w) {
                        if (tok.empty()) continue;
                        surf->node_refs.push_back(upper(tok));
                        surf->node_weights.push_back(-1.0);
                    }
                }
            } else {
                surf->elem_faces.reserve(surf->elem_faces.size() + bl.rows.size());
                for (std::string_view r : bl.rows) {
                    auto w = split_row(r);
                    if (w.size() < 2) fail(bl.where + ": *SURFACE, TYPE=ELEMENT row '" + std::string(r) + "' needs element/elset and face S1..S4");
                    std::string fl = upper(w[1]);
                    if (fl.size() != 2 || (fl[0] != 'S' && fl[0] != 'P') || fl[1] < '1' || fl[1] > '4')
                        fail(bl.where + ": *SURFACE face '" + std::string(w[1]) + "' is not handled (supported: S1..S4)");
                    surf->elem_faces.push_back({upper(w[0]), fl[1] - '1'});
                }
            }
        } else if (kw == "*TIE") {
            if (has("CYCLIC SYMMETRY") || has("MULTISTAGE"))
                fail(bl.where + ": *TIE with CYCLIC SYMMETRY / MULTISTAGE is not handled");
            std::string name = has("NAME") ? upper(opt("NAME")) : ("TIE_" + std::to_string(D.ties.size() + 1));
            double pos_tol = -1.0;
            if (has("POSITION TOLERANCE")) {
                pos_tol = parse_double(opt("POSITION TOLERANCE"), bl.where, bl.kw);
                if (pos_tol < 0.0) fail(bl.where + ": *TIE POSITION TOLERANCE must be non-negative");
            }
            bool adjust = true;
            if (has("ADJUST")) {
                std::string av = upper(opt("ADJUST"));
                if (av == "YES" || av.empty()) adjust = true;
                else if (av == "NO") adjust = false;
                else fail(bl.where + ": *TIE, ADJUST=" + opt("ADJUST") + " (expected YES or NO)");
            }
            if (bl.rows.empty()) fail(bl.where + ": *TIE requires at least one (slave_surface, master_surface) row");
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() < 2) fail(bl.where + ": *TIE row '" + std::string(r) + "' needs slave_surface, master_surface");
                D.ties.push_back({name, upper(w[0]), upper(w[1]), pos_tol, adjust});
            }
        } else if (kw == "*SURFACE INTERACTION") {
            std::string name = upper(opt("NAME"));
            if (name.empty()) fail(bl.where + ": *SURFACE INTERACTION without NAME=");
            cur_si = -1;
            for (size_t i = 0; i < D.surface_interactions.size(); i++) {
                if (D.surface_interactions[i].name == name) { cur_si = (int)i; break; }
            }
            if (cur_si < 0) {
                Deck::SurfaceInteraction si;
                si.name = name;
                D.surface_interactions.push_back(std::move(si));
                cur_si = (int)D.surface_interactions.size() - 1;
            }
        } else if (kw == "*SURFACE BEHAVIOR") {
            if (cur_si < 0) fail(bl.where + ": *SURFACE BEHAVIOR outside a *SURFACE INTERACTION");
            auto &si = D.surface_interactions[(size_t)cur_si];
            std::string po = has("PRESSURE-OVERCLOSURE") ? upper(opt("PRESSURE-OVERCLOSURE")) : std::string("HARD");
            if (po == "HARD") {
                si.po_type = Deck::PressureOverclosure::Hard;
            } else if (po == "LINEAR") {
                si.po_type = Deck::PressureOverclosure::Linear;
                nums(bl, a);
                if (a.empty()) fail(bl.where + ": *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR requires slope K");
                if (!(a[0] > 0.0)) fail(bl.where + ": *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR requires K > 0");
                si.k_lin = a[0];
                si.sigma_inf = (a.size() >= 2) ? a[1] : 0.0;
                si.c0_lin = (a.size() >= 3) ? a[2] : 0.0;
            } else if (po == "EXPONENTIAL") {
                si.po_type = Deck::PressureOverclosure::Exponential;
                nums(bl, a);
                if (a.size() < 2) fail(bl.where + ": *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL requires c0 and p0");
                if (!(a[0] > 0.0) || !(a[1] > 0.0))
                    fail(bl.where + ": *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL requires c0 > 0 and p0 > 0");
                si.c0_exp = a[0];
                si.p0_exp = a[1];
            } else {
                fail(bl.where + ": *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=" + opt("PRESSURE-OVERCLOSURE") +
                     " is not handled (supported: HARD, LINEAR, EXPONENTIAL)");
            }
        } else if (kw == "*FRICTION") {
            if (cur_si < 0) fail(bl.where + ": *FRICTION outside a *SURFACE INTERACTION");
            auto &si = D.surface_interactions[(size_t)cur_si];
            nums(bl, a);
            if (a.empty()) fail(bl.where + ": *FRICTION requires friction coefficient mu");
            if (a[0] < 0.0 || !std::isfinite(a[0])) fail(bl.where + ": *FRICTION requires mu >= 0");
            si.mu_fric = a[0];
            si.has_friction = (a[0] > 0.0);
            if (a.size() >= 2) {
                if (!(a[1] > 0.0) || !std::isfinite(a[1])) fail(bl.where + ": *FRICTION stick slope must be > 0");
                si.k_tan = a[1];
            } else {
                si.k_tan = 0.0;
            }
        } else if (kw == "*GAP CONDUCTANCE") {
            if (cur_si < 0) fail(bl.where + ": *GAP CONDUCTANCE outside a *SURFACE INTERACTION");
            if (bl.rows.empty()) fail(bl.where + ": *GAP CONDUCTANCE requires at least one row");
            auto &si = D.surface_interactions[(size_t)cur_si];
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.empty()) continue;
                Deck::SurfaceInteraction::GapCondRow gr;
                gr.h = parse_double(w[0], bl.where, bl.kw);
                if (gr.h < 0.0 || !std::isfinite(gr.h)) fail(bl.where + ": *GAP CONDUCTANCE requires conductance >= 0");
                if (w.size() >= 2 && !w[1].empty()) gr.p = parse_double(w[1], bl.where, bl.kw);
                if (w.size() >= 3 && !w[2].empty()) gr.temp = parse_double(w[2], bl.where, bl.kw);
                si.gap_conductance.push_back(gr);
            }
            if (si.gap_conductance.empty()) fail(bl.where + ": *GAP CONDUCTANCE requires at least one row");
            si.has_gap_conductance = true;
        } else if (kw == "*TRANSFORM") {
            const std::string nset = upper(opt("NSET"));
            if (nset.empty()) fail(bl.where + ": *TRANSFORM without NSET=");
            bool cyl = false;
            if (has("TYPE")) {
                const std::string ty = upper(opt("TYPE"));
                if (ty == "R") cyl = false;
                else if (ty == "C") cyl = true;
                else fail(bl.where + ": *TRANSFORM, TYPE=" + opt("TYPE") + " is not handled (supported: R, C)");
            }
            nums(bl, a);
            if (a.size() < 6) fail(bl.where + ": *TRANSFORM requires 6 coordinate values (a1, a2, a3, b1, b2, b3)");
            Deck::Transform tr;
            tr.nset = nset;
            tr.cylindrical = cyl;
            tr.a[0] = a[0]; tr.a[1] = a[1]; tr.a[2] = a[2];
            tr.b[0] = a[3]; tr.b[1] = a[4]; tr.b[2] = a[5];
            D.transforms.push_back(std::move(tr));
        } else if (kw == "*SPRING") {
            const std::string elset = upper(opt("ELSET"));
            if (elset.empty()) fail(bl.where + ": *SPRING without ELSET=");
            if (bl.rows.empty()) fail(bl.where + ": *SPRING requires stiffness data");
            Deck::SpringDef sd;
            sd.elset = elset;
            sd.nonlinear = has("NONLINEAR");
            if (has("ORIENTATION")) sd.orientation = upper(opt("ORIENTATION"));
            sd.rows.reserve(bl.rows.size());
            for (std::string_view r : bl.rows) sd.rows.emplace_back(r);
            sd.where = bl.where;
            D.spring_defs.push_back(std::move(sd));
        } else if (kw == "*CONTACT PAIR") {
            std::string inter = upper(opt("INTERACTION"));
            if (inter.empty()) fail(bl.where + ": *CONTACT PAIR without INTERACTION=");
            bool sts = false;
            if (has("TYPE")) {
                std::string ty = upper(opt("TYPE"));
                if (ty == "SURFACE TO SURFACE") sts = true;
                else if (ty == "NODE TO SURFACE") sts = false;
                else fail(bl.where + ": *CONTACT PAIR, TYPE=" + opt("TYPE") + " is not handled (supported: NODE TO SURFACE, SURFACE TO SURFACE)");
            }
            const bool small_sl = has("SMALL SLIDING");
            bool has_adj_tol = false;
            double adj_tol = -1.0;
            std::string adj_nset;
            if (has("ADJUST")) {
                std::string av = opt("ADJUST");
                if (av.empty()) fail(bl.where + ": *CONTACT PAIR, ADJUST= requires a tolerance or node set name");
                char *end = nullptr;
                const double tv = std::strtod(av.c_str(), &end);
                if (end != av.c_str() && *end == '\0' && std::isfinite(tv)) {
                    if (tv < 0.0) fail(bl.where + ": *CONTACT PAIR, ADJUST tolerance must be non-negative");
                    has_adj_tol = true;
                    adj_tol = tv;
                } else {
                    adj_nset = upper(av);
                }
            }
            if (bl.rows.empty()) fail(bl.where + ": *CONTACT PAIR requires at least one (slave_surface, master_surface) row");
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() < 2) fail(bl.where + ": *CONTACT PAIR row '" + std::string(r) + "' needs slave_surface, master_surface");
                Deck::ContactPair cp;
                cp.interaction = inter;
                cp.slave_surf = upper(w[0]);
                cp.master_surf = upper(w[1]);
                cp.surface_to_surface = sts;
                cp.small_sliding = small_sl;
                cp.has_adjust_tol = has_adj_tol;
                cp.adjust_tol = adj_tol;
                cp.adjust_nset = adj_nset;
                D.contacts.push_back(std::move(cp));
            }
        } else if (kw == "*BOUNDARY") {
            std::string amp = upper(opt("AMPLITUDE"));
            if (in_step) {
                auto &so = D.step_opts.back();
                if (upper(opt("OP")) == "NEW") { so.bc_op_new = true; so.bound.clear(); }
                parse_bound_rows(bl, so.bound, amp);
            } else {
                parse_bound_rows(bl, D.bound, amp);
            }
        } else if (kw == "*RIGID BODY") {
            if (!has("NSET") || !has("REF NODE") || !has("ROT NODE")) fail(bl.where + ": *RIGID BODY needs NSET, REF NODE and ROT NODE");
            D.rigid.push_back({upper(opt("NSET")), std::atoll(opt("REF NODE").c_str()), std::atoll(opt("ROT NODE").c_str())});
        } else if (kw == "*EQUATION") {
            nums(bl, a);
            size_t i = 0;
            while (i < a.size()) {
                size_t n = (size_t)a[i++];
                if (n == 0 || i + 3 * n > a.size()) fail(bl.where + ": *EQUATION: term count does not match");
                Deck::Eq e;
                for (size_t t = 0; t < n; t++, i += 3) {
                    e.node.push_back((int64_t)a[i]);
                    e.dof.push_back((int)a[i + 1]);
                    e.coef.push_back(a[i + 2]);
                    if (e.dof.back() < 1 || e.dof.back() > (D.thin() ? 6 : 3)) fail(bl.where + ": *EQUATION on dof " + std::to_string(e.dof.back()) + " is not handled");
                }
                D.eq.push_back(std::move(e));
            }
        } else if (kw == "*STEP") {
            Deck::StepOpts so;
            so.perturbation = has("PERTURBATION");
            so.out_points = out_points;
            so.out_freq = out_freq;
            if (has("NLGEOM") && upper(opt("NLGEOM")) != "NO") so.nlgeom = true;
            if (has("INC")) {
                so.max_inc = std::atoi(opt("INC").c_str());
                if (so.max_inc < 1) fail(bl.where + ": *STEP, INC must be >= 1");
            }
            D.steps.emplace_back();
            D.step_opts.push_back(std::move(so));
            in_step = true;
        } else if (kw == "*END STEP") {
            in_step = false;
        } else if (kw == "*BUCKLE") {
            if (!in_step) fail(bl.where + ": *BUCKLE outside a *STEP");
            auto &so = D.step_opts.back();
            so.is_buckle = true;
            so.buckle_nev = 1;
            if (!bl.rows.empty()) {
                auto w = split_row(bl.rows[0]);
                if (!w.empty() && !w[0].empty()) {
                    if (!is_int_sv(w[0])) fail(bl.where + ": *BUCKLE number of eigenvalues must be a positive integer");
                    so.buckle_nev = (int)parse_u64_digits(w[0]);
                    if (so.buckle_nev < 1) fail(bl.where + ": *BUCKLE number of eigenvalues must be >= 1");
                }
                if (w.size() > 1 && !w[1].empty()) {
                    so.buckle_acc = parse_double(w[1], bl.where, bl.kw);
                    if (!(so.buckle_acc > 0.0)) fail(bl.where + ": *BUCKLE accuracy must be positive");
                }
                if (w.size() > 2 && !w[2].empty() && is_int_sv(w[2])) so.buckle_lanczos = (int)parse_u64_digits(w[2]);
                if (w.size() > 3 && !w[3].empty() && is_int_sv(w[3])) so.buckle_maxiter = (int)parse_u64_digits(w[3]);
            }
        } else if (kw == "*STATIC" || kw == "*DYNAMIC") {
            if (!in_step) fail(bl.where + ": " + kw + " outside a *STEP");
            auto &so = D.step_opts.back();
            so.dynamic = kw == "*DYNAMIC";
            if (so.dynamic && D.thin()) fail(bl.where + ": *DYNAMIC with shell or beam elements is not handled");
            if (so.dynamic && so.perturbation) fail(bl.where + ": *DYNAMIC in a *STEP, PERTURBATION is not handled");
            if (has("DIRECT")) so.direct = true;
            if (!bl.rows.empty()) {
                read_increments(bl, so);
            }
        } else if (kw == "*HEAT TRANSFER" || kw == "*UNCOUPLED TEMPERATURE-DISPLACEMENT") {
            if (!in_step) fail(bl.where + ": " + kw + " outside a *STEP");
            auto &so = D.step_opts.back();
            (kw == "*HEAT TRANSFER" ? so.heat_transfer : so.coupled) = true;
            if (has("STEADY STATE")) so.steady_state = true;
            if (has("DIRECT")) so.direct = true;
            if (has("DELTMX")) {
                so.deltmx = parse_double(opt("DELTMX"), bl.where, bl.kw);
                if (!(so.deltmx > 0.0) || !std::isfinite(so.deltmx))
                    fail(bl.where + ": " + kw + ", DELTMX must be positive");
            }
            if (!bl.rows.empty()) {
                read_increments(bl, so);
            }
        } else if (kw == "*CFLUX") {
            if (!in_step) fail(bl.where + ": *CFLUX outside a *STEP");
            std::string amp = upper(opt("AMPLITUDE"));
            auto &so = D.step_opts.back();
            if (upper(opt("OP")) == "NEW") { so.cflux_op_new = true; so.cflux.clear(); }
            so.cflux.reserve(so.cflux.size() + bl.rows.size());
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() < 3 || !is_int_sv(w[1])) fail(bl.where + ": *CFLUX row '" + std::string(r) + "' needs node/nset, dof 11, and flux");
                const int dof = (int)parse_u64_digits(w[1]);
                if (dof != 11) fail(bl.where + ": *CFLUX on dof " + std::string(w[1]) + " is not handled (expected 11)");
                so.cflux.push_back({upper(w[0]), parse_double(w[2], bl.where, bl.kw), amp});
            }
        } else if (kw == "*DFLUX") {
            if (!in_step) fail(bl.where + ": *DFLUX outside a *STEP");
            std::string amp = upper(opt("AMPLITUDE"));
            auto &so = D.step_opts.back();
            if (upper(opt("OP")) == "NEW") { so.dflux_op_new = true; so.dflux.clear(); }
            so.dflux.reserve(so.dflux.size() + bl.rows.size());
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() < 3) fail(bl.where + ": *DFLUX row '" + std::string(r) + "' needs target, type (BF|S1..S4|S), and magnitude");
                std::string ty = upper(w[1]);
                if (ty != "BF" && ty != "S" && ty != "S1" && ty != "S2" && ty != "S3" && ty != "S4")
                    fail(bl.where + ": *DFLUX type '" + std::string(w[1]) + "' is not handled (supported: BF, S1..S4, S)");
                so.dflux.push_back({upper(w[0]), std::move(ty), parse_double(w[2], bl.where, bl.kw), amp});
            }
        } else if (kw == "*FILM") {
            exchange_rows(bl, 'F', "h", "film coefficient", "FILM AMPLITUDE", &Deck::StepOpts::film, &Deck::StepOpts::film_op_new);
        } else if (kw == "*RADIATE") {
            exchange_rows(bl, 'R', "emissivity", "emissivity", "RADIATION AMPLITUDE", &Deck::StepOpts::radiate, &Deck::StepOpts::rad_op_new);
        } else if (kw == "*TEMPERATURE") {
            if (!in_step) fail(bl.where + ": *TEMPERATURE outside a *STEP");
            if (has("AMPLITUDE")) fail(bl.where + ": *TEMPERATURE, AMPLITUDE= is not handled");
            if (has("USER") || has("SUBMODEL") || has("TIME DELAY")) fail(bl.where + ": *TEMPERATURE: only OP=, FILE= and BSTEP= are handled");
            auto &so = D.step_opts.back();
            so.has_temperature = true;
            if (upper(opt("OP")) == "NEW") { so.temp_op_new = true; so.temperature.clear(); so.temp_file.clear(); }
            if (has("FILE")) {
                std::string fp = opt("FILE");
                if (fp.empty()) fail(bl.where + ": *TEMPERATURE, FILE= needs a file name");
                so.temp_file = deck_rel_path(bl, fp);
                so.temp_bstep = has("BSTEP") ? std::atoi(opt("BSTEP").c_str()) : 1;
                if (so.temp_bstep < 1) fail(bl.where + ": *TEMPERATURE, BSTEP must be >= 1");
                if (!bl.rows.empty()) fail(bl.where + ": *TEMPERATURE with FILE= takes no data lines");
            } else if (has("BSTEP")) {
                fail(bl.where + ": *TEMPERATURE, BSTEP= needs FILE=");
            }
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() != 2) fail(bl.where + ": *TEMPERATURE row '" + std::string(r) + "' needs node/nset and temperature (gradients are not handled)");
                so.temperature.push_back({upper(w[0]), parse_double(w[1], bl.where, bl.kw)});
            }
        } else if (kw == "*INHERENT STRAIN") {
            // fastsolve card: per-element inherent (eigen)strain targets, fastsolve order xx yy zz xy yz zx with
            // tensor shear. Inline rows or a FSEIG001 file; checks against the model are in build_model.
            if (!in_step) fail(bl.where + ": *INHERENT STRAIN outside a *STEP");
            for (const auto &kv : bl.opt)
                if (kv.first != "OP" && kv.first != "RAMP" && kv.first != "FILE" && kv.first != "STEP")
                    fail(bl.where + ": *INHERENT STRAIN parameter " + kv.first + " is not handled (supported: OP=, RAMP=, FILE=, STEP=)");
            auto &so = D.step_opts.back();
            Deck::InherentCard card;
            bool op_new = false;
            if (has("OP")) {
                const std::string op = upper(opt("OP"));
                if (op != "MOD" && op != "NEW") fail(bl.where + ": *INHERENT STRAIN, OP=" + opt("OP") + " is not handled (supported: MOD, NEW)");
                op_new = op == "NEW";
            }
            if (has("RAMP")) {
                const std::string rv = upper(opt("RAMP"));
                if (rv != "YES" && rv != "NO") fail(bl.where + ": *INHERENT STRAIN, RAMP=" + opt("RAMP") + " is not handled (supported: YES, NO)");
                card.ramp = rv == "YES";
            }
            if (has("FILE")) {
                if (opt("FILE").empty()) fail(bl.where + ": *INHERENT STRAIN, FILE= needs a file name");
                card.file = deck_rel_path(bl, opt("FILE"));
                if (!bl.rows.empty()) fail(bl.where + ": *INHERENT STRAIN with FILE= takes no data lines");
            }
            if (has("STEP")) {
                if (!has("FILE")) fail(bl.where + ": *INHERENT STRAIN, STEP= needs FILE=");
                const std::string sv = opt("STEP");
                if (!is_int_sv(sv) || sv.size() > 9 || parse_u64_digits(sv) < 1)
                    fail(bl.where + ": *INHERENT STRAIN, STEP=" + sv + " must be an integer >= 1");
                card.file_step = (int)parse_u64_digits(sv);
            }
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                const size_t nv = w.empty() ? 0 : w.size() - 1;
                if (w.empty() || w[0].empty() || (nv != 1 && nv != 3 && nv != 6))
                    fail(bl.where + ": *INHERENT STRAIN row '" + std::string(r) + "' needs an element or elset and 1, 3 or 6 strain values");
                Deck::InherentRow row;
                row.target = upper(w[0]);
                double v[6];
                for (size_t c = 0; c < nv; c++) {
                    v[c] = parse_double(w[c + 1], bl.where, bl.kw);
                    if (!std::isfinite(v[c])) fail(bl.where + ": *INHERENT STRAIN values must be finite");
                }
                if (nv == 1) row.e[0] = row.e[1] = row.e[2] = v[0];
                else for (size_t c = 0; c < nv; c++) row.e[c] = v[c];
                card.rows.push_back(std::move(row));
            }
            if (op_new) {
                so.inherent.clear();
                so.inherent_op_new = true;
                so.inherent_op_new_ramp = card.ramp;
            }
            so.has_inherent = true;
            so.inherent.push_back(std::move(card));
        } else if (kw == "*FREQUENCY") {
            if (!in_step) fail(bl.where + ": *FREQUENCY outside a *STEP");
            auto &so = D.step_opts.back();
            so.is_frequency = true;
            if (has("STORAGE")) {
                const std::string sv = upper(opt("STORAGE"));
                if (sv == "YES") so.freq_storage = true;
                else if (sv == "NO") so.freq_storage = false;
                else fail(bl.where + ": *FREQUENCY, STORAGE must be YES or NO");
            }
            int nev = 1;
            double fmin = 0.0, fmax = 0.0;
            if (!bl.rows.empty()) {
                auto w = split_row(bl.rows[0]);
                if (w.size() > 0 && !w[0].empty()) {
                    if (!is_int_sv(w[0])) fail(bl.where + ": *FREQUENCY number of eigenvalues must be an integer");
                    nev = (int)parse_u64_digits(w[0]);
                }
                if (w.size() > 1 && !w[1].empty()) fmin = parse_double(w[1], bl.where, bl.kw);
                if (w.size() > 2 && !w[2].empty()) fmax = parse_double(w[2], bl.where, bl.kw);
            }
            if (nev < 1) fail(bl.where + ": *FREQUENCY number of eigenvalues must be >= 1");
            so.freq_nev = nev;
            so.freq_fmin = fmin;
            so.freq_fmax = fmax;
        } else if (kw == "*CLOAD") {
            if (!in_step) fail(bl.where + ": *CLOAD outside a *STEP");
            std::string amp = upper(opt("AMPLITUDE"));
            auto &st = D.steps.back();
            if (has("OP")) {
                const std::string op = upper(opt("OP"));
                if (op != "MOD" && op != "NEW") fail(bl.where + ": *CLOAD, OP=" + op + " is not handled (supported: MOD, NEW)");
                if (op == "NEW") { st.clear(); D.step_opts.back().cload_op_new = true; }
            }
            for (std::string_view r : bl.rows) {
                auto w = split_sv(r, ',');
                if (w.size() < 3 || !is_int_sv(w[1])) fail(bl.where + ": *CLOAD row '" + std::string(r) + "' needs a node or set, a dof and a value");
                int dof = (int)parse_u64_digits(w[1]);
                if (dof < 1 || dof > (D.thin() ? 6 : 3)) fail(bl.where + ": *CLOAD on dof " + std::string(w[1]) + " is not handled");
                st.push_back({upper(w[0]), dof, parse_double(w[2], bl.where, bl.kw), amp});
            }
        } else if (kw == "*DLOAD") {
            if (!in_step) fail(bl.where + ": *DLOAD outside a *STEP");
            std::string amp = upper(opt("AMPLITUDE"));
            auto &dl = D.step_opts.back().dloads;
            if (has("OP")) {
                const std::string op = upper(opt("OP"));
                if (op != "MOD" && op != "NEW") fail(bl.where + ": *DLOAD, OP=" + op + " is not handled (supported: MOD, NEW)");
                if (op == "NEW") { dl.clear(); D.step_opts.back().dload_op_new = true; }
            }
            for (std::string_view r : bl.rows) {
                auto w = split_row(r);
                if (w.size() < 3) fail(bl.where + ": *DLOAD row '" + std::string(r) + "' needs element/elset, load type and magnitude");
                Deck::Dload item;
                item.target = upper(w[0]);
                item.type = upper(w[1]);
                item.val = parse_double(w[2], bl.where, bl.kw);
                item.amp = amp;
                if (item.type == "P1" || item.type == "P2" || item.type == "P3" || item.type == "P4") {
                    dl.push_back(std::move(item));
                } else if (item.type == "GRAV") {
                    if (w.size() < 6) fail(bl.where + ": *DLOAD, GRAV row '" + std::string(r) + "' needs magnitude and 3 direction components");
                    item.dir[0] = parse_double(w[3], bl.where, bl.kw);
                    item.dir[1] = parse_double(w[4], bl.where, bl.kw);
                    item.dir[2] = parse_double(w[5], bl.where, bl.kw);
                    double dn = std::sqrt(item.dir[0] * item.dir[0] + item.dir[1] * item.dir[1] + item.dir[2] * item.dir[2]);
                    if (dn > 0) { item.dir[0] /= dn; item.dir[1] /= dn; item.dir[2] /= dn; }
                    dl.push_back(std::move(item));
                } else if (item.type == "CENTRIF") {
                    if (w.size() < 7) fail(bl.where + ": *DLOAD, CENTRIF row '" + std::string(r) + "' needs the squared speed, a point and the direction of the axis");
                    w.resize(9);
                    for (int i = 0; i < 3; i++) {
                        item.org[i] = w[3 + i].empty() ? 0.0 : parse_double(w[3 + i], bl.where, bl.kw);
                        item.dir[i] = w[6 + i].empty() ? 0.0 : parse_double(w[6 + i], bl.where, bl.kw);
                    }
                    const double dn = std::sqrt(item.dir[0] * item.dir[0] + item.dir[1] * item.dir[1] + item.dir[2] * item.dir[2]);
                    if (!(dn > 0)) fail(bl.where + ": *DLOAD, CENTRIF row '" + std::string(r) + "': the axis direction is zero");
                    for (double &v : item.dir) v /= dn;
                    dl.push_back(std::move(item));
                } else {
                    fail(bl.where + ": *DLOAD type '" + item.type + "' is not handled (supported: P1..P4, GRAV, CENTRIF)");
                }
            }
        } else if (kw == "*MODEL CHANGE" || kw == "*MODELCHANGE") {
            // Switches elements on or off at the start of a step. Parameters: TYPE=ELEMENT with either REMOVE or
            // ADD[=STRAIN FREE | =WITH STRAIN]; data lines: element ids and elset names. build_model checks the targets.
            const std::string at = bl.where + ": *MODEL CHANGE";
            if (!in_step) fail(at + " belongs inside a step; put it after *STEP");
            auto squeeze = [](std::string_view s) { // upper case without blanks and tabs
                std::string t = upper(s);
                t.erase(std::remove_if(t.begin(), t.end(), [](char c) { return c == ' ' || c == '\t'; }), t.end());
                return t;
            };
            bool typed = false, adds = false, removes = false;
            Deck::ModelChange change;
            for (const auto &[name, value] : bl.opt) {
                const std::string p = squeeze(name), v = squeeze(value);
                if (p == "TYPE") {
                    if (v == "CONTACTPAIR") fail(at + " cannot switch contact pairs; fastsolve supports TYPE=ELEMENT only");
                    if (v != "ELEMENT") fail(at + " has TYPE='" + value + "'; the only supported type is ELEMENT");
                    typed = true;
                } else if (p == "ADD") {
                    if (!v.empty() && v != "STRAINFREE" && v != "WITHZEROSTRAIN" && v != "WITHSTRAIN")
                        fail(at + " has ADD='" + value + "'; write ADD, ADD=STRAIN FREE or ADD=WITH STRAIN");
                    adds = true;
                    change.strain_free = v != "WITHSTRAIN";
                } else if (p == "REMOVE") {
                    if (!v.empty()) fail(at + " has REMOVE='" + value + "'; REMOVE takes no value");
                    removes = true;
                } else if (p == "MECHSTRAINTORESIDUAL") {
                    fail(at + " does not support MECH STRAIN TO RESIDUAL in fastsolve");
                } else {
                    fail(at + " has an unknown parameter '" + name + "' (known: TYPE, ADD, REMOVE)");
                }
            }
            if (!typed) fail(at + " needs TYPE=ELEMENT");
            if (adds == removes)
                fail(at + (adds ? " asks for ADD and REMOVE at once; use one card for each" : " does not say what to do; give ADD or REMOVE"));
            change.add = adds;
            if (change.strain_free && !D.step_opts.back().nlgeom &&
                std::none_of(D.materials.begin(), D.materials.end(), [](const auto &m) { return m.has_plastic; }))
                fail(at + " adds elements strain-free, which has no meaning in a purely linear step; use ADD=WITH STRAIN, "
                          "put NLGEOM on *STEP, or give a material *PLASTIC data");
            for (std::string_view r : bl.rows)
                for (std::string_view t : split_sv(r, ','))
                    if (!t.empty()) change.targets.push_back(upper(t));
            if (change.targets.empty()) fail(at + " lists no elements; its data lines take element numbers and element set names");
            D.step_opts.back().model_changes.push_back(std::move(change));
        } else
            fail(bl.where + ": card " + kw + " is not handled");
    }
    if (D.nid.empty()) fail(job + ": no *NODE");
    if (D.conn.empty() && !D.thin()) fail(job + ": no *ELEMENT");
    if (!D.shell_sections.empty() && D.shell_eid.empty()) fail(D.shell_sections[0].where + ": *SHELL SECTION needs shell elements (S6); this model has none");
    if (!D.beam_profiles.empty() && D.beam_elems.empty()) fail(D.beam_profiles[0].where + ": *BEAM SECTION needs beam elements (B31, B32, B33); this model has none");
    if (!has_constit) fail(job + ": no *ELASTIC, *HYPERELASTIC or *CONDUCTIVITY");
    if (D.steps.empty()) fail(job + ": no *STEP");
    hold_rigid_bodies(D);
    return D;
}

// Helper for exact 12-char CalculiX FRD scientific format: "%12.5E" with 2-digit exponent when |exp| < 100;
// below 1e-99 zero, for the 12 characters have no room for the sign of a number with a 3-digit exponent.
void fmt_frd_e12(double v, char out[13])
{
    if (!std::isfinite(v) || std::fabs(v) < 1e-99) {
        std::memcpy(out, " 0.00000E+00", 12);
        out[12] = '\0';
        return;
    }
    char tmp[32];
    std::snprintf(tmp, sizeof(tmp), "%12.5E", v);
    // Normalize 3-digit Windows MSVCRT exponents (e.g. "E+001" -> "E+01") if encountered
    char *ep = std::strchr(tmp, 'E');
    if (ep && (ep[1] == '+' || ep[1] == '-') && ep[2] == '0' && ep[3] >= '0' && ep[4] >= '0' && ep[5] == '\0') {
        ep[2] = ep[3];
        ep[3] = ep[4];
        ep[4] = '\0';
    }
    const size_t len = std::strlen(tmp);
    if (len >= 12) {
        std::memcpy(out, tmp + (len - 12), 12);
    } else {
        const size_t pad = 12 - len;
        std::memset(out, ' ', pad);
        std::memcpy(out + pad, tmp, len);
    }
    out[12] = '\0';
}

std::vector<FrdStep> read_frd(const std::string &path)
{
    const std::string text = read_file(path);
    std::vector<FrdStep> steps;
    int name = 0; // 1 DISP, 2 STRESS, 3 NDTEMP, 4 FLUX
    double cur_time = 0.0;
    bool cur_has_time = false;
    int cur_pstep = 0;
    size_t pos = 0;
    char buf[16];
    while (pos < text.size()) {
        size_t e = text.find('\n', pos);
        if (e == std::string::npos) e = text.size();
        const char *l = text.data() + pos;
        size_t len = e - pos;
        pos = e + 1;
        if (len && l[len - 1] == '\r') len--;
        if (len >= 24 && std::memcmp(l + 2, "100CL", 5) == 0) {
            std::memcpy(buf, l + 12, 12);
            buf[12] = 0;
            char *end = nullptr;
            double tv = std::strtod(buf, &end);
            if (end != buf) { cur_time = tv; cur_has_time = true; }
            continue;
        }
        if (len >= 60 && std::memcmp(l, "    1PSTEP", 10) == 0) {
            std::memcpy(buf, l + 48, 12);
            buf[12] = 0;
            cur_pstep = std::atoi(buf);
            continue;
        }
        if (len < 3 || l[0] != ' ' || l[1] != '-') continue;
        if (l[2] == '4') {
            std::string nm(trim_sv(std::string_view(l + 3, std::min<size_t>(len - 3, 10))));
            nm = nm.substr(0, nm.find(' '));
            name = nm == "DISP" ? 1 : nm == "STRESS" ? 2 : nm == "NDTEMP" ? 3 : nm == "FLUX" ? 4 : 0;
            if (name == 1) {
                steps.emplace_back();
                steps.back().time = cur_time;
                steps.back().has_time = cur_has_time;
                steps.back().pstep = cur_pstep;
            } else if (name == 3) {
                if (steps.empty() || !steps.back().temp_id.empty() || !steps.back().disp_id.empty()) {
                    steps.emplace_back();
                    steps.back().time = cur_time;
                    steps.back().has_time = cur_has_time;
                    steps.back().pstep = cur_pstep;
                }
            } else if ((name == 2 || name == 4) && steps.empty()) {
                name = 0;
            }
        } else if (l[2] == '3') {
            name = 0;
        } else if (l[2] == '1' && name) {
            const int nc = (name == 1 || name == 4) ? 3 : (name == 2 ? 6 : 1);
            if (len < (size_t)(13 + 12 * nc)) fail(path + ": short result line");
            FrdStep &s = steps.back();
            std::memcpy(buf, l + 3, 10);
            buf[10] = 0;
            auto &ids = (name == 1) ? s.disp_id : (name == 2) ? s.stress_id : (name == 3) ? s.temp_id : s.flux_id;
            ids.push_back(std::atoll(buf));
            Vec &v = (name == 1) ? s.disp : (name == 2) ? s.stress : (name == 3) ? s.temp : s.flux;
            for (int i = 0; i < nc; i++) {
                std::memcpy(buf, l + 13 + 12 * i, 12);
                buf[12] = 0;
                v.push_back(std::atof(buf));
            }
        }
    }
    if (steps.empty()) fail(path + ": no DISP or NDTEMP block found");
    return steps;
}

} // namespace fs
