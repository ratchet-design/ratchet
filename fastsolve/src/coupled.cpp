#include "coupled.hpp"
#include "nl_surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>

namespace fs {

Deck heat_deck(const Deck &d)
{
    Deck h = d;
    // The heat takes the shape before the loads. Metal grows by a few tenths of a percent, rubber by enough to move the temperatures.
    for (const auto &mt : d.materials) if (mt.has_hyperelastic) refuse("heat with rubber: the heat flows through the deformed shape, and this solver takes the shape before the loads");
    for (const auto &so : d.step_opts) if (so.nlgeom) refuse("heat with large deflection: the heat flows through the deformed shape, and this solver takes the shape before the loads");
    for (auto &so : h.step_opts) {
        if (!so.coupled) fail("*UNCOUPLED TEMPERATURE-DISPLACEMENT together with another kind of step is not handled");
        if (so.has_temperature) fail("*TEMPERATURE in an *UNCOUPLED TEMPERATURE-DISPLACEMENT step is not handled");
        if (so.has_inherent || !so.model_changes.empty()) fail("*INHERENT STRAIN and *MODEL CHANGE in an *UNCOUPLED TEMPERATURE-DISPLACEMENT step are not handled");
        so.coupled = so.nlgeom = false;
        so.heat_transfer = true;
        so.dloads.clear();
        so.bound.erase(std::remove_if(so.bound.begin(), so.bound.end(), [](const Deck::Bound &b) { return b.b < 11; }), so.bound.end());
    }
    for (auto &c : h.steps) c.clear();
    h.rigid.clear();
    h.eq.clear();
    h.spring_elems.clear();
    h.spring_defs.clear();
    h.transforms.clear();
    return h;
}

bool follows_path(const Deck &d)
{
    for (const auto &mt : d.materials) if (mt.has_plastic || !mt.cyclic.empty()) return true;
    for (const auto &si : d.surface_interactions) if (si.has_friction && si.mu_fric > 0.0 && !d.contacts.empty()) return true;
    return false;
}

std::vector<HeatState> solve_heat(const Model &m, ThermalSolveOpts opt, StaticResults *res, bool states, bool path, const std::function<void(double)> &progress, ThermalSolveOut *out)
{
    std::vector<HeatState> st;
    const size_t ns = m.thermal_steps.size();
    double total = 0.0, lo = 1e300, hi = -1e300;
    for (const auto &ts : m.thermal_steps) total += ts.t_end;
    for (double v : m.T_init) { lo = std::min(lo, v); hi = std::max(hi, v); }
    Vec T_kept = m.T_init; // the last temperatures that became a state
    // A load turns round at a point of its table
    auto turns = [&](const Model::ThermalStepData &ts, double t) {
        for (const auto &a : m.amplitudes)
            for (const auto &p : a.pts)
                if (std::fabs((a.total_time ? p.first - ts.t0 : p.first) - t) <= 1e-9 * ts.t_end) return true;
        return false;
    };
    opt.on_increment = [&](int s, double t, int index, const Vec &T, const Vec &hfl) {
        const auto &ts = m.thermal_steps[(size_t)s];
        // The steps before a run over time only make its start temperatures
        const bool result = index >= 0 && ((size_t)s + 1 == ns || ts.steady_state), last = t >= ts.t_end * (1.0 - 1e-12);
        if (result && res) res->heat(s + 1, index, ts.steady_state ? 0.0 : ts.t0 + t, T, hfl);
        progress((ts.t0 + t) / total);
        if (!states) return;
        bool keep = result || (last && (size_t)s + 1 < ns);
        if (path && !keep) {
            double change = 0.0;
            for (size_t k = 0; k < T.size(); k++) {
                lo = std::min(lo, T[k]);
                hi = std::max(hi, T[k]);
                change = std::max(change, std::fabs(T[k] - T_kept[k]));
            }
            keep = change > 0.02 * (hi - lo) || turns(ts, t);
        }
        if (!keep) return;
        if (path) T_kept = T;
        st.push_back({(size_t)s, t, result, std::max(index, 0), last, T});
    };
    opt.keep_steps = false;
    ThermalSolveOut o = solve_thermal(m, opt);
    if (opt.verbose) std::fputs(o.precond_info.c_str(), stderr);
    if (out) *out = std::move(o);
    while (!st.empty() && !st.back().result) st.pop_back(); // nothing is asked for after the last result
    return st;
}

Deck stress_deck(Deck d, const std::vector<HeatState> &st)
{
    std::map<std::string, Model::Amplitude> amps;
    for (const auto &a : d.amplitudes) amps[a.name] = {a.name, a.total_time, a.pts};
    std::vector<double> t0(d.step_opts.size() + 1, 0.0);
    for (size_t s = 0; s < d.step_opts.size(); s++) t0[s + 1] = t0[s] + d.step_opts[s].t_end;
    std::vector<Deck::StepOpts> opts;
    std::vector<std::vector<Deck::Cload>> cloads;
    for (size_t i = 0; i < st.size(); i++) {
        const HeatState &h = st[i];
        Deck::StepOpts so = d.step_opts[h.step];
        std::vector<Deck::Cload> cl = d.steps[h.step];
        const bool first = i == 0 || st[i - 1].step != h.step;
        // The value of a load at the time of this state; its table is not used any more
        auto at = [&](double &v, std::string &amp, const char *what) {
            if (!amp.empty()) {
                const auto it = amps.find(amp);
                if (it == amps.end()) fail(std::string(what) + ": amplitude '" + amp + "' does not exist");
                v *= it->second.eval(h.t, t0[h.step]);
                amp.clear();
            } else if (!so.steady_state && !h.last && v != 0.0) {
                fail(std::string(what) + " without AMPLITUDE in an *UNCOUPLED TEMPERATURE-DISPLACEMENT step over time is not handled");
            }
        };
        std::vector<Deck::Bound> bound;
        for (Deck::Bound b : so.bound) {
            if (b.a > 6) continue; // the temperatures
            b.b = std::min(b.b, 6);
            at(b.val, b.amp, "*BOUNDARY");
            bound.push_back(std::move(b));
        }
        for (auto &c : cl) at(c.v, c.amp, "*CLOAD");
        for (auto &l : so.dloads) at(l.val, l.amp, "*DLOAD");
        so.bound = std::move(bound);
        if (!first) so.bc_op_new = so.cload_op_new = so.dload_op_new = false;
        if (!(so.steady_state && first && h.last)) { // the increments of the deck belong to the heat
            so.dt0 = so.t_end = so.dt_max = 1.0;
            so.dt_min = 1e-5;
        }
        so.coupled = so.steady_state = false;
        so.out_points.clear();
        so.cflux.clear();
        so.dflux.clear();
        so.film.clear();
        so.radiate.clear();
        so.has_temperature = true; // set_temperatures() has the values
        opts.push_back(std::move(so));
        cloads.push_back(std::move(cl));
    }
    d.step_opts = std::move(opts);
    d.steps = std::move(cloads);
    return d;
}

void set_temperatures(Model &m, std::vector<HeatState> &st)
{
    if (!m.has_temperature || m.step_data.size() != st.size()) fail("the steps of the stresses do not match the temperatures");
    for (size_t s = 0; s < st.size(); s++) m.step_data[s].T = std::move(st[s].T);
}

void HeatLoop::begin(const Model &heat, const std::vector<HeatState> &st, const std::vector<Vec> &gap_area)
{
    if (!pass) gap_area_ = gap_area;
    on_ = std::any_of(gap_area_.begin(), gap_area_.end(), [](const Vec &a) { return !a.empty(); });
    if (!on_) return;
    now_.clear();
    for (const auto &h : st) now_.push_back({h.step, h.t, nullptr});
    sinks_.assign(heat.thermal_steps.size(), {});
    for (size_t s = 0; s < sinks_.size(); s++) {
        const auto &ts = heat.thermal_steps[s];
        if (!ts.steady_state) continue; // over time a body needs no way out for its heat
        sinks_[s] = ts.fixed;
        auto face = [&](int elem, int f) { for (int a = 0; a < 6; a++) sinks_[s][(size_t)heat.tets[10 * (size_t)elem + (size_t)FS_TET10_FACE[f][a]]] = 1; };
        for (const auto &f : ts.film) face(f.elem, f.face);
        for (const auto &f : ts.rad) face(f.elem, f.face);
    }
}

void HeatLoop::touches(int state, std::vector<HeatLink> &&now)
{
    now.erase(std::remove_if(now.begin(), now.end(), [&](const HeatLink &l) { return gap_area_[(size_t)l.pair].empty(); }), now.end());
    if (state < 0) { first_ = std::move(now); return; }
    if (state > 0) { // the memory of one set for all states between which nothing opens or closes
        const auto &last = *now_[(size_t)state - 1].links;
        if (last.size() == now.size() && std::equal(now.begin(), now.end(), last.begin(), [](const HeatLink &a, const HeatLink &b) { return a.w == b.w && a.same_point(b); })) {
            now_[(size_t)state].links = now_[(size_t)state - 1].links;
            return;
        }
    }
    now_[(size_t)state].links = std::make_shared<const std::vector<HeatLink>>(std::move(now));
}

bool HeatLoop::settled(const Model &m)
{
    if (!on_) return true;
    const int NP = (int)gap_area_.size();
    double wrong = 0.0;
    int bad = 0;
    std::vector<HeatLinkState> next = now_;
    std::vector<std::map<Key, Swing>> swings(now_.size());
    if (!pass) {
        for (const auto &st : now_) {
            std::vector<Vec> left = gap_area_;
            for (const HeatLink &l : *st.links)
                for (int a = 0; a < l.ns; a++) left[(size_t)l.pair][(size_t)l.s[a]] -= l.w * l.Ns[a];
            for (int p = 0; p < NP; p++) {
                double all = 0.0, off = 0.0, touch = 0.0;
                for (double v : gap_area_[(size_t)p]) all += std::fabs(v);
                for (double v : left[(size_t)p]) off += std::fabs(v);
                for (const HeatLink &l : *st.links) if (l.pair == p) touch += l.w;
                if (off > wrong * std::max(all, touch)) { wrong = off / std::max(all, touch); bad = p; }
            }
        }
        if (wrong <= 0.002) return true;
        // The passes agree with each other, but on a plate that warps the temperatures are 5 % off a CalculiX run whose step
        // is repeated until it stands still. FS_HEAT_OPENS=1 solves it all the same.
        const char *e = std::getenv("FS_HEAT_OPENS");
        if (!e || !std::atoi(e)) refuse("heat across contact '" + m.surfaces[(size_t)m.contacts[(size_t)bad].slave_surf].name + "', which opens or closes as the parts deform");
    }
    auto key = [](const HeatLink &l) {
        Key k;
        k.fill(-1);
        k[0] = l.pair;
        for (int a = 0; a < l.ns; a++) k[(size_t)a + 1] = l.s[a];
        return k;
    };
    struct Change { double before = 0.0, now = 0.0, share = 1.0; };
    for (size_t i = 0; i < now_.size(); i++) {
        const HeatLinkState &st = now_[i];
        const bool steady = !sinks_[st.step].empty();
        if (i > 0 && !steady && st.links == now_[i - 1].links && !pass) { next[i].links = next[i - 1].links; continue; }
        // What this pass used at that time
        std::vector<HeatLink> before = pass ? std::vector<HeatLink>() : first_;
        const std::map<Key, Swing> *old = nullptr;
        if (pass) {
            const HeatLinksAt at = heat_links_at(used_, st.step, st.t, steady);
            for (HeatLink l : *at.a) { l.w *= at.a == at.b ? 1.0 : 1.0 - at.x; if (l.w > 0.0) before.push_back(l); }
            if (at.a != at.b) for (HeatLink l : *at.b) { l.w *= at.x; if (l.w > 0.0) before.push_back(l); }
            double near = 1e300;
            for (size_t k = 0; k < used_.size(); k++)
                if (used_[k].step == st.step && std::fabs(used_[k].t - st.t) < near) { near = std::fabs(used_[k].t - st.t); old = &swing_[k]; }
        }
        std::map<Key, Change> faces;
        std::vector<double> all((size_t)NP, 0.0), off((size_t)NP, 0.0);
        for (const HeatLink &l : before) faces[key(l)].before += l.w;
        for (const HeatLink &l : *st.links) faces[key(l)].now += l.w;
        for (auto &[k, c] : faces) {
            Swing sw;
            if (old) { const auto it = old->find(k); if (it != old->end()) sw = it->second; }
            const double d = c.now - c.before;
            const int way = std::fabs(d) <= 1e-9 * (c.now + c.before) ? 0 : d > 0.0 ? 1 : -1;
            if (pass && way) {
                if (way == -sw.way) { sw.share *= 0.5; sw.same = 0; }
                else if (way == sw.way && ++sw.same >= 2) sw.share = std::min(1.0, 2.0 * sw.share);
                sw.way = way;
            }
            c.share = pass ? sw.share : 1.0;
            if (pass) swings[i][k] = sw;
            all[(size_t)k[0]] += std::max(c.now, c.before);
            off[(size_t)k[0]] += c.share * std::fabs(d);
        }
        if (pass)
            for (int p = 0; p < NP; p++)
                if (off[(size_t)p] > wrong * all[(size_t)p]) { wrong = off[(size_t)p] / all[(size_t)p]; bad = p; }
        auto mixed = [&](double most) { // both sets, a point of both once
            std::map<Key, std::vector<HeatLink>> at;
            for (const HeatLink &l : before) {
                HeatLink k = l;
                k.w *= 1.0 - std::min(most, faces[key(l)].share);
                if (k.w > 1e-6 * l.w) at[key(l)].push_back(k);
            }
            for (const HeatLink &l : *st.links) {
                const double w = l.w * std::min(most, faces[key(l)].share);
                auto &v = at[key(l)];
                const auto it = std::find_if(v.begin(), v.end(), [&](const HeatLink &o) { return o.same_point(l); });
                if (it != v.end()) it->w += w;
                else { v.push_back(l); v.back().w = w; }
            }
            std::vector<HeatLink> o;
            for (const auto &x : at) o.insert(o.end(), x.second.begin(), x.second.end());
            return o;
        };
        std::vector<HeatLink> set = mixed(1.0);
        if (steady) { // no body may lose its only way out for the heat in one go: its temperature would have no answer
            std::vector<int> up((size_t)m.n_nodes);
            for (int k = 0; k < m.n_nodes; k++) up[(size_t)k] = k;
            auto root = [&](int a) { while (up[(size_t)a] != a) a = up[(size_t)a] = up[(size_t)up[(size_t)a]]; return a; };
            for (int e = 0; e < m.n_elems; e++)
                for (int a = 1; a < 10; a++) up[(size_t)root(m.tets[10 * (size_t)e + (size_t)a])] = root(m.tets[10 * (size_t)e]);
            for (const auto &t : m.ties)
                for (int a = 0; a < 6; a++) if (t.w[a] != 0.0) up[(size_t)root(t.master[a])] = root(t.slave);
            const std::vector<int> bodies = up;
            auto closed = [&](const std::vector<HeatLink> &links) {
                up = bodies;
                for (const HeatLink &l : links) up[(size_t)root(l.m[0])] = root(l.s[0]);
                std::vector<char> out((size_t)m.n_nodes, 0);
                for (int k = 0; k < m.n_nodes; k++) if (sinks_[st.step][(size_t)k]) out[(size_t)root(k)] = 1;
                for (int e = 0; e < m.n_elems; e++) if (!out[(size_t)root(m.tets[10 * (size_t)e])]) return false;
                return true;
            };
            if (!closed(set)) set = mixed(0.5);
        }
        next[i].links = std::make_shared<const std::vector<HeatLink>>(std::move(set));
    }
    if (pass && wrong <= 0.002) return true;
    if (pass >= 20) {
        if (wrong <= 0.01) return true;
        refuse("heat across contact '" + m.surfaces[(size_t)m.contacts[(size_t)bad].slave_surf].name + "', which opens or closes as the parts deform: where the parts touch did not settle");
    }
    used_ = std::move(next);
    swing_ = std::move(swings);
    pass++;
    return false;
}

std::vector<StaticResults::Slot> slots(const std::vector<HeatState> &st, const Model &heat)
{
    std::vector<StaticResults::Slot> v;
    for (const auto &h : st) {
        const auto &ts = heat.thermal_steps[h.step];
        v.push_back({(int)h.step + 1, h.index, ts.steady_state ? 0.0 : ts.t0 + h.t, h.result});
    }
    return v;
}

} // namespace fs
