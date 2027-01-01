// Matrix-free Linear Buckling (*BUCKLE) solver:
//   Stage 1: Tight linear preload solve retaining K and p-multigrid preconditioner M
//   Stage 2: Pulled-back geometric stiffness K_G(sigma_0) (24 doubles/elem) + exact tet4 coarse Mbar (6 doubles/elem)
//   Stage 3: Exact tet4 coarse warm-start + fine tet10 block-batched K-orthonormal LOBPCG,
//            or, where K itself could be factored, block Davidson with that factor (run_davidson)
#pragma once
#include "fastsolve.hpp"
#include "free_edges.hpp"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fs {

// The stiffness of the pressures of one step on faces of C3D10, which turn and grow with their faces (Hibbitt 1979): what they
// add to -K_G, so minus the stiffness, on the nodes. Symmetric: exact where the loaded faces close on themselves or their edge is
// held. At a free edge the true stiffness is not symmetric; there the part along the edge is left out, so the pressure on a flat
// end that tilts counts as one that keeps its direction.
struct PressureTerm {
    std::vector<int> node;       // the loaded nodes
    std::vector<int> row, col;   // col: nodes
    std::vector<float> v;        // 3 per block: y_a += v x u_b
    FreeEdges edges;             // not a cross product
    // base: displacement of the nodes the pressures act at, or none; fixed: the held dofs of the step, none: those of the model
    PressureTerm(const Model &m, const Model::StepData &sd, const Vec *base, const std::vector<char> *fixed = nullptr);
    void add(const double *u, double *y, double scale = 1.0) const;
};

// Matrix-free geometric stiffness operator K_G(sigma_0) (or -K_G when negate=true) on q-DOFs,
// with pulled-back per-GP 3x3 symmetric tensors and exact tet4 coarse Mbar.
struct KgOp : LinOp {
    const Model &m;
    std::vector<char> fixed;
    bool negate = false;
    bool has_compression = false;
    bool has_tension = false;
    bool direct = false; // no slaves, no transform, qn[k] == k
    int nt = 1;
    std::vector<int> nlo;
    std::vector<std::vector<int>> el_in, el_bd;
    std::vector<int> fix_dofs;

    struct KgCat {
        int n = 0, nb = 0;
        NoInitVec<int> cn;     // [40 * nb]: 3 * node, lane-interleaved per node a = 0..9
        NoInitVec<double> M;   // [96 * nb]: 24 * 4 doubles (6 per GP x 4 GPs, lane-interleaved)
        // K of the same elements, straight ones first: J^-1 and the weight times lambda and mu, 4 elements side by side
        int nb_straight = 0;
        NoInitVec<double> geo;
    };
    static constexpr int geo_straight = 11, geo_curved = 44; // values per element: at one or at all four Gauss points
    bool has_k = false;        // apply_columns also gives K
    std::vector<KgCat> cat;    // 2 * nt: [2*r] = inside, [2*r+1] = boundary
    NoInitVec<double> M_elem;  // [24 * n_elems] fallback for non-AVX2; freed after packing into cat when FS_HAVE_BATCH4
    NoInitVec<double> Mbar;    // [6 * n_elems] exact tet4 coarse pulled-back sum_{g=0..3} M_{e,g} (always +sigma_0)
    mutable Vec u_tmp, f_tmp;
    std::unique_ptr<PressureTerm> pressure; // set by solve_buckle; not in apply_columns

    // Build K_G(sigma_0) from preload nodal displacements u_preload (3 * n_nodes, global coords).
    // If mf_ref != nullptr, reuses its thread node-range partitioning (nlo, el_in, el_bd).
    // If u_base != nullptr (*STEP, PERTURBATION), computes linearized TL stress dS(F_base, u_preload).
    // with_k: keep the geometry for apply_columns with K (one isotropic material).
    // stress(e, gp), when given, sets the stress at the Gauss points of an element instead (not isotropic, or with eigenstrain).
    // keep_elem: M_elem stays (buckle_dev.hpp).
    KgOp(const Model &m_, const Vec &u_preload, const std::vector<char> &step_fixed,
         const MfOp *mf_ref = nullptr, bool negate_ = false, const Vec *u_base = nullptr,
         const std::function<void(int, double *)> &stress = nullptr, bool with_k = false, bool keep_elem = false);

    int size() const override { return m.nq(); }
    void apply(const Vec &x, Vec &y) const override;
    void apply_block(int nv, const Vec *X, Vec *Y) const;
    // gx = this x and, if kx is given, kx = K x in the same trip over the elements (has_k). For x that is zero on the fixed
    // dofs and has room for one value behind the last.
    void apply_columns(int nv, const double *const *x, double *const *kx, double *const *gx) const;
};

// The factor of the stiffness as a preconditioner, for a part on which the hierarchy fails. A part that only its equations
// hold gets springs, and then every solve meets the equations (up to 3000 rows). Null: too large, or singular even so.
// note: a line for the log.
std::unique_ptr<LinOp> stiffness_factor(const Model &m, std::string *note);

class NlSolidProblem;

struct BuckleOpts {
    std::function<void(NlSolidProblem &, int, const Vec &)> on_step; // the end of every step before the *BUCKLE step: its number from 0 and its q
    bool free_geometry = false;    // free Model::jinv / wdet once K and K_G hold their own geometry (main, single run)
    double eig_tol = 1e-5;         // scale-invariant residual tolerance: shapes to about that, factors to its square, sqrt(r' M r) / |theta|
    double preload_tol = 1e-7;     // preload linear solve tolerance (clamped <= so.tol)
    int max_eig_iters = 80;        // max fine LOBPCG iterations
    int coarse_max_iters = 20;     // max coarse tet4 warm-start LOBPCG iterations
    bool include_negative = false; // --buckle-negative: also search negative buckling factors (smallest |lambda|)
    bool verbose = false;
    bool device = false;           // --backend ocl: the hooks of buckle_dev.hpp, for a part they can do (FS_BUCKLE_OCL=0 never, 1 whatever its size)
};

struct BuckleOut {
    int nev_requested = 0;
    Vec q_preload;                 // preload displacement on q (perturbation disp if PERTURBATION)
    Vec u_preload;                 // preload nodal displacement (3 * n_nodes, solver order)
    Vec s_preload;                 // preload nodal stress (6 * n_nodes, solver order)
    std::vector<double> factors;   // buckling load factors lambda_k (sorted: positive ascending, or by |lambda| if include_negative)
    std::vector<Vec> modes_q;      // K-orthonormal mode shapes on q (phi^T K phi = 1)
    std::vector<Vec> modes_u;      // expanded nodal mode shapes (3 * n_nodes, solver order)
    std::vector<double> mode_res;  // final scale-invariant residual sqrt(r' M r) / |theta| per mode
    int preload_iters = 0;
    double preload_rel_res = 0.0;
    int coarse_iters = 0;
    int fine_iters = 0;
    bool pure_tension = false;
    bool pressure_turns = false;   // a pressure acts, and the factors take into account that it turns with the wall
    bool pressure_unclear = false; // a pressure acts, but its edge has no clear direction: it kept its direction in the factors
    std::string equations = "plain";
    std::string precond_info;
    double t_setup = 0.0;          // operator + preconditioner build
    double t_preload = 0.0;        // Stage 1 linear preload solve
    double t_kg_build = 0.0;       // Stage 2 pulled-back K_G + Mbar build
    double t_coarse_eig = 0.0;     // Stage 3a coarse tet4 warm-start
    double t_fine_eig = 0.0;       // Stage 3b fine tet10 LOBPCG + mode expansion
};

BuckleOut solve_buckle(const Model &m, const SolveOpts &so, const BuckleOpts &bo);

// The largest theta of G phi = theta K phi, K the tangent of step `step` (ctx, from solve_buckle_preload_general) or near it, under the
// *EQUATIONs, bolt locks and ties of that step. G: symmetric, no negative eigenvalues, zero on the fixed dofs (the mass matrix).
struct PencilModes {
    std::vector<double> theta, res; // descending; res as BuckleOut::mode_res
    std::vector<Vec> q;             // phi' K phi = 1
    int iters = 0;
    bool indefinite = false;        // K has a negative direction: no modes
    bool stalled = false;           // no mode came closer for many iterations
    std::vector<double> rigid;      // of each mode of a part that nothing holds: the share of its mass that moves as a rigid body
    double shift = 0.0;             // > 0: the part can move as a rigid body and K does not know it: theta belongs to K + shift G
    std::function<double(Vec)> energy; // about r' K^-1 r of a residual, without the forces of the constraints; lives as long as ctx
};
struct NlBuckleContext;
using BlockOp = std::function<void(int, const Vec *, Vec *)>;
PencilModes solve_pencil(const Model &m, int step, const NlBuckleContext &ctx, const LinOp &K, const BlockOp &G, int nev, double tol, int max_iters, bool verbose,
                         const std::vector<Vec> &rigid = {}, double soft = 0.0, double has = 0.0); // rigid: the rigid motions; those that K - has G holds by less than soft G are free. has: K contains has G

// How many of the rigid motions K resists by less than soft G. slight: it resists or helps none by more than a tenth of that; with
// soft G inside, K and its preconditioner are then good for all motions. A larger load can make the coarse stiffness indefinite.
int free_motions(const Model &m, int step, const NlBuckleContext &ctx, const LinOp &K, const BlockOp &G, const std::vector<Vec> &rigid, double soft, bool &slight);

// Write CalculiX-compatible .dat buckling factor table.
void write_buckle_dat(const std::string &path, const BuckleOut &out);

// Write CalculiX-compatible .frd file (mesh + preload 100CL 101 DISP/STRESS + modes 100CL 102+ DISP).
void write_buckle_frd(const std::string &path, const Model &m, const BuckleOut &out);

} // namespace fs
