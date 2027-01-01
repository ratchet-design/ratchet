// Temperatures and the stresses they cause from one deck (*UNCOUPLED TEMPERATURE-DISPLACEMENT). The movement does not
// act back on the temperatures, so the heat is solved first over all steps, and the stresses follow as static steps, one
// for each result time, with the loads and the moving supports at their value of that time.
#pragma once
#include "nonlinear.hpp"
#include "results.hpp"
#include "thermal.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <vector>

namespace fs {

struct HeatState {
    size_t step = 0;    // step of the deck, from 0
    double t = 0.0;     // time in that step
    bool result = false; // a result of the run; else only a state on the way there
    int index = 0;      // its number, 0 in a steady step
    bool last = false;  // the last state of its step
    Vec T;              // n_nodes, solver order
};

Deck heat_deck(const Deck &d);                                          // the steps of d as *HEAT TRANSFER steps
bool follows_path(const Deck &d);                                       // the stresses depend on the way to a state, not only on the state
// Solves the heat steps, writes temperature and heat flux to res (may be null) and returns the states the stresses need.
// path: also states between the result times. progress: the share that is done.
std::vector<HeatState> solve_heat(const Model &m, ThermalSolveOpts opt, StaticResults *res, bool states, bool path, const std::function<void(double)> &progress, ThermalSolveOut *out = nullptr);
Deck stress_deck(Deck d, const std::vector<HeatState> &st);             // one static step for each state
void set_temperatures(Model &m, std::vector<HeatState> &st);            // the temperatures of those steps (st gives them up)

// The temperatures need to know where the parts touch, and that follows from the stresses the temperatures cause. The
// first pass takes the undeformed parts. When the contacts then open or close, the whole run is solved again with the
// heat crossing where the parts touched, until both agree. A face whose contact goes to and fro moves by half of what
// it did before each time, so a point that opens when it is warm and closes when it is cold ends with a part of its area.
class HeatLoop {
public:
    int pass = 0;
    double t_start = 0.0; // of the first pass
    const std::vector<HeatLinkState> *used() const { return pass ? &used_ : nullptr; }
    void begin(const Model &heat, const std::vector<HeatState> &st, const std::vector<Vec> &gap_area); // the heat of this pass is solved
    bool on() const { return on_; }                                 // heat crosses a contact
    void touches(int state, std::vector<HeatLink> &&now);           // where the parts touch in this state; -1: undeformed
    bool settled(const Model &m);                                   // false: solve again; refuses when it does not get there
    // Each pass gets half of what the one before left of the progress; nobody knows how many there are
    void share(double &from, double &to) const { from = 100.0 - 100.0 * std::pow(0.5, pass); to = 100.0 - 50.0 * std::pow(0.5, pass); }

private:
    using Key = std::array<int, 8>; // a slave face, or a slave node: pair, nodes
    struct Swing { double share = 1.0; int way = 0, same = 0; };
    bool on_ = false;
    std::vector<Vec> gap_area_;
    std::vector<HeatLink> first_; // of the undeformed parts
    std::vector<HeatLinkState> used_, now_;
    std::vector<std::map<Key, Swing>> swing_; // one per state of used_
    std::vector<std::vector<char>> sinks_;    // steady step: nodes whose heat goes out; else empty
};
struct HeatAgain {}; // thrown by a pass that does not agree yet
std::vector<StaticResults::Slot> slots(const std::vector<HeatState> &st, const Model &heat); // where the result file has them

} // namespace fs
