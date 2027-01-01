// Where heat crosses the contacts: the points of the surfaces that touch, found by the contact of the stresses and
// used by the temperatures.
#pragma once
#include <memory>
#include <vector>

namespace fs {

struct HeatLink {
    int pair = 0;            // place in the order of the *CONTACT PAIR lines, from 0
    int ns = 0;              // nodes of the slave side, 1 or 6
    int s[6] = {}, m[6] = {}; // solver nodes
    double Ns[6] = {}, Nm[6] = {};
    double w = 0.0;          // area
    bool same_point(const HeatLink &o) const
    {
        if (pair != o.pair || ns != o.ns) return false;
        for (int a = 0; a < ns; a++) if (s[a] != o.s[a] || Ns[a] != o.Ns[a]) return false;
        for (int b = 0; b < 6; b++) if (m[b] != o.m[b] || Nm[b] != o.Nm[b]) return false;
        return true;
    }
};

using HeatLinks = std::shared_ptr<const std::vector<HeatLink>>;

struct HeatLinkState {
    size_t step = 0; // step of the deck, from 0
    double t = 0.0;  // time in that step
    HeatLinks links; // the same object as the state before when nothing changed
};

// The links at a time: share x of b, the rest of a. Between two states they change in a straight line.
struct HeatLinksAt {
    HeatLinks a, b;
    double x = 0.0;
};
inline HeatLinksAt heat_links_at(const std::vector<HeatLinkState> &st, size_t step, double t, bool steady)
{
    HeatLinksAt r;
    const HeatLinkState *before = nullptr, *after = nullptr;
    for (const auto &s : st) {
        if (s.step < step || (s.step == step && !steady && s.t <= t)) before = &s;
        else if (s.step == step && steady) after = &s; // the last one
        else if (s.step == step && !after) after = &s;
    }
    if (!after || steady || !before) r.a = r.b = (after ? after : before ? before : &st.front())->links;
    else {
        const double t0 = before->step == step ? before->t : 0.0;
        r.a = before->links;
        r.b = after->links;
        if (r.a != r.b) r.x = (t - t0) / (after->t - t0);
    }
    return r;
}

} // namespace fs
