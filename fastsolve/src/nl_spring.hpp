// Spring ForceContributor for *ELEMENT, TYPE=SPRING1|SPRING2|SPRINGA and *SPRING[, NONLINEAR].
#pragma once
#include "fastsolve.hpp"
#include "nonlinear.hpp"
#include <map>
#include <string>
#include <vector>

namespace fs {

class SpringContributor : public ForceContributor {
public:
    explicit SpringContributor(const Model &m);

    void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) override;
    bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) override;
    void update_tangent(const Vec &u_nodes, double load_factor) override;
    void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const override;
    bool supports_f32_tangent() const override { return true; }
    bool apply_tangent_f32_4(const float *u4, float *f4) const override;
    void add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const override;
    void add_diag3(const Vec &u_nodes, double load_factor, Vec &diag3_nodes) const override;
    bool is_symmetric() const override { return true; }
    bool is_linear() const override;
    bool is_path_dependent() const override { return false; }

    bool has_coarse_coupling() const override { return !m_.springs.empty(); }
    uint64_t coarse_pattern_version() const override { return 1ULL; }
    void collect_coarse_pairs(const Coarse &co, std::vector<std::pair<int, int>> &pairs) const override;
    void assemble_coarse(const Coarse &co, bool spd_fallback,
                         const std::function<void(int, int, const double *)> &add_block) const override;

    bool fine_tangent_ready() const override { return true; }
    void node_blocks(const std::function<void(int, int, const double *)> &add) const override;
    bool packed_points(PackedTangent &t) const override;

    double force(size_t idx, const Vec &u_nodes) const; // of one spring at these displacements, tension positive

private:
    struct SpringCache {
        double kt = 0.0;
        double f_over_L = 0.0;
        double n[3] = {1.0, 0.0, 0.0};
    };

    void eval_spring_law(const Model::Spring &sp, double delta, double &F, double &kt) const;
    void eval_spring_state(size_t idx, const double *up, double &F, SpringCache &sc) const;

    const Model &m_;
    const std::vector<char> *sfix_ = nullptr;
    bool cur_nlgeom_ = false;
    bool has_springa_ = false;
    bool has_nonlinear_ = false;
    std::vector<double> L0_;
    std::vector<double> n0_;      // 3 per spring (unit axis for SPRINGA)
    std::vector<SpringCache> cache_;
};

// Summed axial force of the SPRINGA elements of each ELSET (the bolts), tension positive, at the end of a step.
std::map<std::string, double> springa_set_forces(const Model &m, int step, const Vec &u_nodes);

} // namespace fs
