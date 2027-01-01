#include "results.hpp"
#include "tet10_kernel.h"

#include <Eigen/Eigenvalues>
#include <omp.h>

namespace fs {

StaticResults::StaticResults(const Job &job, const Model &m, bool coupled) : job_(job), n_nodes_(m.n_nodes)
{
    static const char *known[] = {"displacement", "stress", "principal_stress", "reactions", "contact_pressure", "contact_force", "contact_gap", "untied_nodes", "strain", "plastic_strain", "velocity", "judged_stress", "judged_plastic_strain", "stress_sides"};
    static const char *modal[] = {"eigenvalues", "mode_shape", "participation", "effective_mass"};
    static const char *heat[] = {"temperature", "heat_flux"};
    const bool stresses = !m.is_thermal || coupled;
    for (const auto &f : job.must) {
        auto is = [&](const char *k) { return f == k; };
        const int n_modal = m.has_frequency ? 4 : m.has_buckle ? 2 : 0;
        if ((!stresses || std::none_of(std::begin(known), std::end(known), is)) && (!m.is_thermal || std::none_of(std::begin(heat), std::end(heat), is)) && std::none_of(modal, modal + n_modal, is))
            fail("the result field '" + f + "' is not written for a " + (m.is_thermal ? "heat" : m.has_frequency ? "modal" : m.has_buckle ? "buckling" : "static") + " run");
    }
    disp_ = job.wants("displacement");
    stress_ = job.wants("stress");
    principal_ = job.wants("principal_stress");
    forces_ = job.wants("reactions");
    strain_ = job.wants("strain");
    plastic_ = job.wants("plastic_strain");
    judged_stress_ = job.wants("judged_stress");
    judged_plastic_ = job.wants("judged_plastic_strain");
    velocity_ = job.wants("velocity") && m.has_dynamic;
    if (velocity_ != job.wants("velocity") && std::find(job.must.begin(), job.must.end(), "velocity") != job.must.end())
        fail("the result field 'velocity' needs a *DYNAMIC step");
    sides_ = job.wants("stress_sides");
    factors_ = job.wants("participation");
    masses_ = job.wants("effective_mass");
    temp_ = job.wants("temperature");
    flux_ = job.wants("heat_flux");
    file_ = std::make_unique<ResultFile>(job.result, m);
    if (!m.is_thermal) contacts(job, m);
}

void StaticResults::contacts(const Job &job, const Model &m)
{
    contact_ = !m.contacts.empty() && (job.wants("contact_pressure") || job.wants("contact_force") || job.wants("contact_gap"));
    if (!m.untied.empty()) file_->at("untied_nodes", 0, 0, 0, m.untied, {});
}

void StaticResults::go_on(const Model &m, std::vector<Slot> slots)
{
    if (!file_->same_nodes(m)) fail("the models of the temperatures and of the stresses have different nodes");
    contacts(job_, m);
    slots_ = std::move(slots);
}

void StaticResults::heat(int s, int index, double t, const Vec &T, const Vec &hfl)
{
    if (temp_) file_->nodal("temperature", s, index, 1, T, t);
    if (flux_) file_->nodal("heat_flux", s, index, 3, hfl, t, 1, false, true);
}

void StaticResults::step(int s, const Fields &x, int index, double t)
{
    if (!slots_.empty()) {
        const Slot &k = slots_[(size_t)s - 1];
        if (!k.write) return;
        s = k.step;
        index = k.index;
        t = k.t;
    }
    const Vec &stress = x.stress;
    const bool prof = std::getenv("FS_PROF") != nullptr;
    const double t0 = omp_get_wtime();
    auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: result %s at %.1f ms\n", what, 1e3 * (omp_get_wtime() - t0)); };
    if (disp_) file_->nodal("displacement", s, index, 3, x.u, t, 1, true);
    if (stress_) file_->nodal("stress", s, index, 6, stress, t, 1, false, true);
    lap("u, stress");
    if (sides_) {
        if (x.side_node.empty()) fail("the result field 'stress_sides' is written for static steps of shell and beam elements only");
        file_->at("stress_sides", s, index, 12, x.side_node, x.sides, t);
    }
    if (principal_) {
        Vec p(3 * (size_t)n_nodes_, 0.0);
#pragma omp parallel for schedule(static)
        for (int k = 0; k < n_nodes_; k++) principal_values(&stress[6 * (size_t)k], &p[3 * (size_t)k]);
        file_->nodal("principal_stress", s, index, 3, p, t, 1, false, true);
    }
    lap("principal");
    if (forces_) file_->nodal("reactions", s, index, 3, x.f, t, 1, true);
    lap("reactions");
    if (strain_ && !x.strain.empty()) file_->nodal("strain", s, index, 6, x.strain, t, 1, false, true);
    if (plastic_ && !x.eq_plastic.empty()) file_->nodal("plastic_strain", s, index, 1, x.eq_plastic, t, 1, false, true);
    // A model without *PLASTIC has one field for both
    if (judged_stress_) file_->nodal("judged_stress", s, index, 6, x.judged_stress.empty() ? stress : x.judged_stress, t, 1, false, true);
    if (judged_plastic_) file_->nodal("judged_plastic_strain", s, index, 1, x.judged_plastic.empty() ? Vec((size_t)n_nodes_, 0.0) : x.judged_plastic, t, 1, false, true);
    if (velocity_ && !x.velocity.empty()) file_->nodal("velocity", s, index, 3, x.velocity, t, 1, true);
    if (!contact_) return;
    for (const auto &c : x.contact) { // the pair is the index, so over time the value tells the records of the times apart
        file_->at("contact_pressure", s, c.pair + 1, 1, c.node, c.pressure, t);
        file_->at("contact_gap", s, c.pair + 1, 1, c.node, c.gap, t);
        file_->at("contact_force", s, c.pair + 1, 3, c.node, c.force, t);
    }
}

void StaticResults::increments(const NlSolveOut &r)
{
    std::vector<double> v;
    for (size_t s = 0; s < r.incs_per_step.size(); s++) {
        const size_t row = 4 * (slots_.empty() ? s : (size_t)slots_[s].step - 1); // several static steps may belong to one of the deck
        if (v.size() < row + 4) v.resize(row + 4, 0.0);
        v[row] += r.incs_per_step[s];
        v[row + 1] += r.newton_per_step[s];
        v[row + 2] += r.cutbacks_per_step[s];
        v[row + 3] = 1.0;
    }
    file_->table("increments", 4, v);
}

void StaticResults::modes(int s, const ModalOut &r, const std::function<void(size_t, Vec &)> &stress)
{
    auto rows = [](const std::vector<std::array<double, 6>> &a) {
        std::vector<double> v;
        for (const auto &x : a) v.insert(v.end(), x.begin(), x.end());
        return v;
    };
    file_->table("eigenvalues", 1, r.freq_hz);
    if (factors_) file_->table("participation", 6, rows(r.participation_factors));
    if (masses_) file_->table("effective_mass", 6, rows(r.effective_mass));
    Vec S;
    for (size_t k = 0; k < r.modes_u.size(); k++) {
        file_->nodal("mode_shape", s, (int)k + 1, 3, r.modes_u[k], r.freq_hz[k], 1, true);
        if (!stress_) continue;
        stress(k, S);
        file_->nodal("stress", s, (int)k + 1, 6, S, r.freq_hz[k], 1, false, true);
    }
}

void StaticResults::buckling(int s, const BuckleOut &r)
{
    file_->table("eigenvalues", 1, r.factors);
    for (size_t k = 0; k < r.modes_u.size(); k++) {
        double big = 0;
        for (double v : r.modes_u[k]) big = std::max(big, std::fabs(v));
        file_->nodal("mode_shape", s, (int)k + 1, 3, r.modes_u[k], r.factors[k], big > 0 ? 1 / big : 1);
    }
}

void principal_values(const double s[6], double p[3])
{
    Eigen::Matrix3d a;
    a << s[0], s[3], s[5], s[3], s[1], s[4], s[5], s[4], s[2];
    const Eigen::Vector3d w = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>().computeDirect(a, Eigen::EigenvaluesOnly).eigenvalues();
    for (int i = 0; i < 3; i++) p[i] = w[i];
}

} // namespace fs
