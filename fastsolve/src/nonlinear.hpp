// Physics-agnostic nonlinear solver interface and Newton-Raphson + adaptive load-stepping driver.
#pragma once
#include "fastsolve.hpp"
#include "heat_links.hpp"
#include "krylov.hpp"
#include "spchol.hpp"
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace fs {

// A Newton iteration that went to NaN or Inf: its residual, or what it brings down (merit: with pressure unknowns the
// volume errors as well), is not finite.
inline bool newton_not_finite(double res_norm, double merit) { return !std::isfinite(res_norm) || !std::isfinite(merit); }
// appends v to arr unless it is there or arr is full
inline void push_unique(int v, int *arr, int &n, int cap)
{
    for (int i = 0; i < n; i++) if (arr[i] == v) return;
    if (n < cap) arr[n++] = v;
}

// appends the coarse solver nodes that solver node nd reads
inline void push_coarse_nodes(const Model &m, const Coarse &co, int nd, int *arr, int &n, int cap)
{
    const int fq = m.qn[nd];
    if (fq < 0) return;
    for (int c : {co.c1[fq], co.c2[fq]})
        if (c >= 0 && co.mc.qn[c] >= 0) push_unique(co.mc.qn[c], arr, n, cap);
}

// Contact values of one *CONTACT PAIR at its slave nodes. Only nodes with a master face opposite have a row.
struct ContactValues {
    int pair = 0;              // place in the order of the *CONTACT PAIR lines, from 0
    std::vector<int> node;     // solver node
    Vec pressure, gap, force;  // 1, 1 (negative: penetration) and 3 per row; force acts on the slave body
    Vec area;                  // 1 per row: the node's part of the area that touches
};

// The fine tangent as a sparse matrix for a factorization (nl_direct.hpp), in 3 x 3 blocks: both triangles, columns
// ascending. Values node by node, its three rows one after the other. Symmetric; a fixed dof keeps only a mean diagonal
// entry. In single precision for a factor in single precision: one number per entry of the matrix is all that stands
// beside the factor then.
struct FineMatrix {
    int n = 0;                  // rows, 3 per node
    std::vector<int> first;     // [nodes + 1] first row of a node, for SpChol
    std::vector<int> ptr, col;  // [nodes + 1] blocks of a node; their nodes. Empty with on_demand, which reads of_ptr, of_col
    const int *of_ptr = nullptr, *of_col = nullptr; // those of the problem, good until its pattern changes
    bool twice = false;         // values in double precision
    bool exact_couplings = false; // the whole tangent of the contact, also its unsymmetric part: the matrix is the operator, not a preconditioner
    NoInitVec<float> val;
    NoInitVec<double> val2;
    bool on_demand = false;     // the owner only factors: the pattern stays with the problem, and rows may stand in for the values where it can make them
    SpChol<float>::Rows rows;   // makes the values of one node; good until the tangent changes
    uint64_t pattern = 0;       // changes with ptr and col
    template <class T> bool factor(SpChol<T> &c, CholTeam team, int nt) const
    {
        const int *p = on_demand ? of_ptr : ptr.data(), *q = on_demand ? of_col : col.data();
        if (rows) return c.factor(first.data(), p, q, rows, 0.0, team, nt);
        return twice ? c.factor(first.data(), p, q, val2.data(), 0.0, team, nt)
                     : c.factor(first.data(), p, q, val.data(), 0.0, team, nt);
    }
    template <class T> void analyze(SpChol<T> &c, CholTeam team, int nt) const { c.analyze((int)first.size() - 1, first.data(), on_demand ? of_ptr : ptr.data(), on_demand ? of_col : col.data(), team, nt); }
    void drop_values() { NoInitVec<float>().swap(val); NoInitVec<double>().swap(val2); rows = nullptr; }
    // Leaves out the rows and columns of the fixed dofs, for good: nodes then have 0 to 3 rows. Returns the old rows of the
    // new ones, for SpChol::embed. Values in single precision, if there are any.
    std::vector<int> drop_fixed(const std::vector<char> &fixed);
};

// The last tangent without a matrix, as the float32 kernels of the host read it (nl_kernel.h): elements in blocks of eight
// lanes, vector v of block b at 8 (ns b + v). The arrays belong to the problem and change with its next tangent.
struct PackedTangent {
    enum Kind { LIN, SVK, NH, PL, PLS }; // small deflection; large; Neo-Hooke; plastic with large, with small deflection
    static int vectors(int kind, bool smoother) { static const int n[5][2] = {{0, 0}, {60, 9}, {68, 17}, {116, 29}, {54, 0}}; return n[kind][smoother]; }
    struct Group {
        int kind = LIN;
        bool curved = false;
        int n_el = 0, blocks = 0;                 // an element of two threads is in a group of each
        const int *elems = nullptr, *conn = nullptr; // [n_el]; [80 per block] 4 x node, ten rows of eight lanes
        const float *ji = nullptr, *wl = nullptr, *wm = nullptr; // LIN, SVK: 9, 1, 1 vectors, curved 36, 4, 4
        const float *st = nullptr, *st_sm = nullptr; // four Gauss points; their mean for the smoother (PLS: within st)
        const unsigned char *yields = nullptr;    // PLS, per block
    };
    std::vector<Group> groups;
    bool held = false; // in: the device has the element state of the last tangent it made; out: that is the one, and st, st_sm and yields are not filled
    uint64_t layout = 0; // changes with the elements and their places
    // Contact points of 6 + 6 nodes, slave and master, and what ContactContributor::apply_point needs of them in float32.
    // In blocks of 32 points: number v of n of point p at pt(p, n, v).
    static size_t pt(size_t p, size_t n, size_t v) { return 32 * (p / 32 * n + v) + p % 32; }
    static constexpr size_t STATE = 26, FRICTION = 31;
    size_t points = 0;
    bool friction = false;    // pt_fric has the points
    NoInitVec<int> pt_node;   // [12] -1: none
    // [26] Ns 0, place xi, eta on the master face 6, n 8, t0 11, t1 14, m00 m11 m12 m22 m13 m14 m24 g 17, flags 25: 1 with
    // the geometry terms, 2 friction, 4 it slid on the way
    NoInitVec<float> pt_state;
    // The force of a spring on node: k (u of node - u of other), by rows. Dof d of node goes with dof (d + shift) % 3 of other, -1: the ground
    struct Spring { int node, other, shift; float k[9]; };
    std::vector<Spring> springs;
    NoInitVec<float> pt_fric; // [31] Hi 0, mi 3, k 6, kt 9, scale 10, mu kn 11, wVn 12, direction 13, tau 16, wV 19, dum0 22, dum1 25, off 28
    void grow_points(size_t n, bool with_friction)
    {
        points += n;
        friction |= with_friction;
        const size_t full = (points + 31) / 32 * 32;
        pt_node.resize(12 * full); pt_state.resize(STATE * full);
        if (friction) pt_fric.resize(FRICTION * full);
    }
};

// The elements of a device that makes their forces and tangent from the displacements, and what it needs of the model. All
// return false when they cannot: the host does it then. residual() and tangent() start the work and come back, for the host
// to do something else until it takes the result.
struct NlElems {
    const Model *m = nullptr;
    const float *hist = nullptr; // 28 per element, plastic deformation and strain of its four points; null without plasticity
    uint64_t hist_ver = 0;
    bool nlgeom = false, loading = false; // loading: points on their yield surface go on yielding
    const double *start = nullptr; // displacements when the increment began, where the returns follow the strain from there
};
struct NonlinearProblem;
struct NlElemDevice {
    virtual ~NlElemDevice() = default;
    virtual bool residual(const NonlinearProblem &p, const NlElems &e, const double *u) = 0;
    // f: 3 per node, added to what is there or in its place. bad: an element is turned inside out, or has no stress there
    virtual bool forces(double *f, bool add, bool &bad) = 0;
    virtual bool tangent(const NonlinearProblem &p, const NlElems &e, const double *u) = 0; // it keeps it
    virtual void contact(const NonlinearProblem &p) = 0; // sends that of the tangent it has begun
    // diag3: the diagonal blocks, 6 per node (00, 11, 22, 01, 12, 02), added to what is there; without add also diag: their diagonal
    virtual bool diagonal(double *diag3, double *diag, bool add) = 0;
    virtual void forget() = 0; // the host has made a newer tangent
    // The history of e becomes that at the displacements u, version next. Only begun; history() gives it to the host
    virtual bool commit(const NonlinearProblem &p, const NlElems &e, const double *u, uint64_t next) = 0;
    virtual bool history(float *h) = 0; // false: it has none, the host makes it
    // Of that tangent, contact included, for all dofs
    virtual bool apply(const NonlinearProblem &p, const float *x, float *y) = 0;
    // The tet4 matrix of the elements in the lists, by blocks: e2b [16 per element] of its nodes a, b. ver changes with them
    virtual bool coarse(const std::vector<const std::vector<int> *> &elems, const int *e2b, uint64_t ver, size_t blocks, float *val) = 0;
};

// Contact points that went through their partner surface in an increment, and what is left in contact after it
struct ContactPassed {
    int points = 0;
    int pair = -1;      // the pair with the deepest of them
    double depth = 0.0; // how far behind the surface that one was
    int touching = 0;
    double force = 0.0;
    std::vector<int> pressed; // points under pressure, of each pair
};

// The friction of one contact pair in the last increment. The first four are sums over its points, weighted with the most
// friction each can hold.
struct FrictionPath {
    double limit = 0.0;  // the most friction can hold
    double used = 0.0;   // the friction it carries
    double slides = 0.0; // limit of the points that slide
    double off = 0.0;    // friction that is off because the sliding turned, see friction_turn
    double way = 0.0;    // off times the slip of the increment
    double moved = 0.0;  // the largest displacement of its points against the other side, not a sum
};

// Sums over the contact points of the last evaluation that carry pressure
struct ContactSums {
    int active = 0, slip = 0;
    double fn = 0.0, ft[3] = {0.0, 0.0, 0.0};
};
// The partner of every slave point, to take a start back
struct PairingSave {
    struct Pt { int cur_mf = -1, rim_moves = 0, left_mf = -1; bool in_range = false, past_rim = false, in_range_committed = false, holds_range = false, between = false; double past_range = 0.0; };
    int tangents = 0, committed = -1;
    std::vector<Pt> pts;
};
// What a committed increment leaves (--write-path)
struct PathRec {
    int step = 0, inc = 0; // step from 0, inc from 1
    double t = 0.0, t_end = 1.0, lambda = 0.0;
    int n_yielded = 0;
    double peeq_max = 0.0, peeq_l2 = 0.0, plastic_err = 0.0;
    ContactSums contact;
};

// Extension hook for composable force/tangent contributors (e.g., *TIE, contact, friction, springs).
struct ForceContributor {
    virtual ~ForceContributor() = default;
    // Step lifecycle notification
    virtual void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) {
        (void)step_idx; (void)nlgeom; (void)step_fixed;
    }
    // Evaluates force contribution on full nodal vector (3*n_nodes).
    // May add to f_int_nodes (e.g. tie/contact/spring) or f_ext_nodes (e.g. follower traction).
    // Returns false if evaluation fails (triggers cutback).
    virtual bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) = 0;
    // Optional tangent state refresh at accepted iterate u_nodes before apply_tangent/add_diag/assemble_coarse.
    virtual void update_tangent(const Vec &u_nodes, double load_factor) { (void)u_nodes; (void)load_factor; }
    bool on_card = false; // the graphics card applies the tangents to come: packed for the host only once it asks
    // Adds consistent tangent action (K_c * du_nodes) into y_nodes (where K_T = d(f_int - f_ext)/du).
    virtual void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const = 0;
    // Optional fast float32 tangent action in padded 4-float/node layout (u4[4*nd+0..2] -> f4[4*nd+0..2])
    // for inner V-cycle smoother & Lanczos.
    virtual bool supports_f32_tangent() const { return false; }
    virtual bool apply_tangent_f32_4(const float *u4, float *f4) const { (void)u4; (void)f4; return false; }
    // Adds diagonal entries of K_c into diag_nodes (3*n_nodes).
    virtual void add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const = 0;
    // Adds symmetric 3x3 nodal diagonal blocks (6 per node: 00,11,22,01,12,02) into diag3_nodes.
    virtual void add_diag3(const Vec &u_nodes, double load_factor, Vec &diag3_nodes) const {
        Vec d((size_t)(diag3_nodes.size() / 2), 0.0);
        add_diag(u_nodes, load_factor, d);
        const size_t nn = diag3_nodes.size() / 6;
        for (size_t p = 0; p < nn; p++) {
            diag3_nodes[6 * p + 0] += d[3 * p + 0];
            diag3_nodes[6 * p + 1] += d[3 * p + 1];
            diag3_nodes[6 * p + 2] += d[3 * p + 2];
        }
    }
    virtual bool is_symmetric() const { return true; }
    virtual bool is_linear() const { return false; }
    virtual bool is_path_dependent() const { return false; }
    // Optional Augmented Lagrangian outer update: returns true if multipliers were updated and re-solve is needed.
    virtual bool augment(const Vec &u_nodes, double u_ref, double tol) {
        (void)u_nodes; (void)u_ref; (void)tol; return false;
    }
    // Keep the contact pairing of u_nodes for the rest of the increment; false when nothing could still change it.
    virtual bool hold_pairing(const Vec &u_nodes) { (void)u_nodes; return false; }
    // Looks the contact partners up again where they were fixed before u_nodes was found. True when some have changed.
    virtual bool renew_pairing(const Vec &u_nodes) { (void)u_nodes; return false; }
    virtual int kept_at_rim() const { return 0; } // points that hold their partner a little past the rim in this increment
    // Points that went through the surface they should touch on the way from the start of the increment to u_nodes
    virtual void passed_through(const Vec &u_nodes, ContactPassed &out) { (void)u_nodes; (void)out; }
    virtual void count_touching(std::vector<int> &n) const { (void)n; }
    virtual void friction_pairs(std::vector<char> &p) const { (void)p; }
    // Newton stands where pairs with friction carry for the first time, still on the straight way that nothing held up. Keeps
    // where on it each of them touched: its friction counts the slip from there, not from the start of the increment. Returns
    // whether there is such a place.
    virtual bool friction_touches() { return false; }
    virtual void contact_sums(ContactSums &c) const { (void)c; }
    virtual void save_pairing(PairingSave &p) const { (void)p; }
    virtual void load_pairing(const PairingSave &p) { (void)p; }
    // The next evaluation looks for every partner anew: a start from NlSolveOpts::path_du may have moved far from the old ones
    virtual void reset_warm_contact_pairing() {}
    // Share of the friction, at the last evaluation, of points that touch since this increment and whose friction does not
    // follow their motion in it: there the size of the increment decides the answer.
    virtual double untimely_friction(bool since_touch) const { (void)since_touch; return 0.0; } // since_touch: only the motion after a point touched
    // From now on those points start without friction, and it follows only their motion in the increment they touch in
    virtual void friction_starts_here(bool on) { (void)on; }
    // Friction follows slip and pressure through the increment, not only what they are at its end
    virtual void friction_follows(bool on) { (void)on; }
    // While this is on they do not slide, whatever their friction can carry. Returns whether one carried more than it can.
    virtual bool friction_holds(bool on) { (void)on; return false; }
    virtual bool friction_lands() const { return false; } // points with friction came to touch in this increment, or none touches
    // Friction now against the friction at the start of this increment, summed over the points that touched there: below
    // zero the sliding has turned back.
    virtual double friction_along() const { return 0.0; }
    // Share of the friction that is off because the sliding turned within this increment: at its end the friction goes
    // against the whole slip of the increment, half the turn behind the slip of that moment. It halves with the increment.
    virtual double friction_turn() const { return 0.0; }
    virtual void friction_paths(std::vector<FrictionPath> &out) const { (void)out; } // appends one per contact pair, always in the same order
    virtual void commit() {}
    virtual void rollback() {}
    // Contact values at the converged displacement u_nodes, one entry per contact pair (results output)
    virtual void contact_values(const Vec &u_nodes, std::vector<ContactValues> &out) { (void)u_nodes; (void)out; }
    // The points that touch at u_nodes, pressed together or not: heat crosses there
    virtual void heat_links(const Vec &u_nodes, std::vector<HeatLink> &out) { (void)u_nodes; (void)out; }

    // Coarse-grid Galerkin coupling hooks (P^T K_c P on co.mc coarse q-nodes)
    virtual bool has_coarse_coupling() const { return false; }
    virtual uint64_t coarse_pattern_version() const { return 0; }
    virtual void collect_coarse_pairs(const Coarse &co, std::vector<std::pair<int, int>> &pairs) const {
        (void)co; (void)pairs;
    }
    virtual void assemble_coarse(const Coarse &co, bool spd_fallback,
                                 const std::function<void(int, int, const double *)> &add_block) const {
        (void)co; (void)spd_fallback; (void)add_block;
    }
    // The same in parts [from, to), which several threads may ask for at once. 0: only as a whole
    virtual int coarse_parts() const { return 0; }
    virtual void assemble_coarse_part(const Coarse &co, bool spd_fallback, int from, int to,
                                      const std::function<void(int, int, const double *)> &add_block) const {
        (void)co; (void)spd_fallback; (void)from; (void)to; (void)add_block;
    }
    // true: the last bits of the results do not matter, only the time
    virtual void allow_rounding(bool on) { (void)on; }
    // The same where the last bits do not matter: a block comes once for neighbouring parts that share it
    virtual void assemble_coarse_sums(const Coarse &co, bool spd_fallback, int from, int to,
                                      const std::function<void(int, int, const double *)> &add_block) const {
        assemble_coarse_part(co, spd_fallback, from, to, add_block);
    }

    // The share of the last tangent in a FineMatrix. true: the two functions below hold all of it that matters for a
    // preconditioner. add_elem_tangent adds to the 30 x 30 stiffness of element e and is called by several threads.
    virtual bool fine_tangent_ready() const { return false; }
    virtual void add_elem_tangent(int e, double *ke) const { (void)e; (void)ke; }
    // Blocks between nodes that need not share an element. The pairs stay the same as long as the pattern does.
    virtual void node_blocks(const std::function<void(int, int, const double *)> &add) const { (void)add; }
    // The same pairs with the whole tangent, for a matrix that stands in for the operator
    virtual void tangent_blocks(const std::function<void(int, int, const double *)> &add) const { node_blocks(add); }
    virtual bool node_blocks_move() const { return false; } // other pairs of nodes as the solution goes on
    // Adds its share to the points of t. false: that is not all of it
    virtual bool packed_points(PackedTangent &t) const { (void)t; return false; }
};

// The pressures of nearly incompressible elements as unknowns of the linear systems. With v = B du the change of volume
// of the elements and k their stiffness against it, K du = r with K = A + B'k B becomes
//     A du + B'p = r,   B du - p/k = 0,
// which a preconditioner of A alone solves in the same number of iterations however stiff the volume is: M. Benzi,
// G. H. Golub, J. Liesen, Numerical solution of saddle point problems, Acta Numerica 14 (2005), sect. 10. The geometric
// part of A takes the pressures of this linear system, not those of the displacements: A. Magisano, L. Leonetti,
// G. Garcea, Advantages of the mixed format in geometrically nonlinear analysis, Int. J. Numer. Methods Engrg. 109 (2017).
struct PressureUnknowns {
    virtual ~PressureUnknowns() = default;
    virtual int count() const = 0;
    // From the next tangent on: leave k out of it (true; a soft share stays in A), or keep all of it in
    virtual void hold(bool on) = 0;
    virtual void start() = 0;                               // an increment starts from the pressures of the last accepted one
    virtual void volume(const Vec &dq, Vec &v) const = 0;   // v = B dq
    virtual void force(const Vec &p, Vec &y, bool exact = false) const = 0; // y += B'p on the free dofs; exact: in 64 bits
    // Per pressure, of the last tangent: k without the share in A, the norm of its row of B, the estimate of B A^-1 B',
    // and pressure of the displacements minus the unknown
    virtual const Vec &stiffness() const = 0;
    virtual const Vec &row_norm() const = 0;
    virtual const Vec &schur() const = 0;
    virtual const Vec &gap() const = 0;
    // The solution of the linear system: dq with the prescribed displacements, p = k B dq - gap
    virtual void set_step(const Vec &dq, const Vec &p) = 0;
    // After the share alpha of that step, at the displacements of the last residual: y += B'(pressure of the displacements
    // - unknown) on the free dofs; returns the norm of the volume errors, as forces.
    virtual double mismatch(double alpha, Vec &y) const = 0;
    virtual void take(double alpha) = 0;                    // accept that share of the step
};

// The contact of a problem whose other forces are linear in the displacements (nl_reduced.hpp). Between two true
// evaluations each contact point slides on the plane that touches the other surface where the point was projected:
// normal, foot and shape values stay, clearance and slip follow the relative motion of the point (3 numbers per point).
struct ContactPart {
    virtual ~ContactPart() = default;
    virtual const std::vector<int> &contact_nodes() const = 0;
    // Every true evaluation records the planes while on, open points within reach included.
    virtual void record_planes(bool on) = 0;
    // The planes at the displacements u (evaluated there if the last evaluation was another); their number
    virtual int planes(const Vec &u) = 0;
    // Rows of the relative motion for the columns j0..j1 of U (3 rows per contact node). B: 3 rows per plane, stride cap
    virtual void plane_rows(const double *U, int wide, int cap, int j0, int j1, double *B) const = 0;
    // t = internal force on the relative motion v since the evaluation; keeps the state for the calls below
    virtual void plane_force(const double *v, double *t) = 0;
    virtual void plane_scatter(const double *t, Vec &f) const = 0; // t as nodal forces; sets the contact nodes alone
    // J += B' C B at the last plane_force. J: m x m by columns. secant: friction as force over slip, never overshoots.
    virtual void plane_tangent(const double *B, int cap, int m, double *J, bool secant) const = 0;
    // The points in contact and whether they stick or slide at the last plane_force, sorted
    virtual void plane_state(std::vector<uint64_t> &s) const = 0;
    virtual bool hold(const Vec &u) = 0;            // hold_pairing
    // The partners of the points and how often this increment has renewed them. A try that failed puts them back after the
    // rollback, which starts them over: Newton then goes on with the partners it had.
    struct Pairing {
        struct Pt { int face, moves, left; bool in_range, holds_range, between; };
        int tangents = 0;
        std::vector<Pt> pts;
    };
    virtual void pairing(Pairing &p) const = 0;
    virtual void set_pairing(const Pairing &p) = 0;
    virtual void keep_smoother(bool on) = 0;        // the float32 tangent stays that of the last update_tangent
};

// Abstract nonlinear FE problem decoupled from outer Newton / load-stepping / Krylov / AMG reuse.
struct NonlinearProblem {
    virtual ~NonlinearProblem() = default;
    virtual int nq() const = 0;
    virtual const Model &model() const = 0;

    // Step lifecycle
    virtual void begin_step(int step_idx) = 0;
    virtual void end_step(int step_idx) { (void)step_idx; }
    // The committed solution of a general (not perturbation) step, passed just before end_step.
    virtual void set_step_end_q(int step_idx, const Vec &q) { (void)step_idx; (void)q; }
    // The last system is solved: what only a tangent, a preconditioner or a solve needs may go. The results of the step
    // are still to be read; after that the problem is not used again.
    virtual void release_solve() {}
    // No new coarse matrix is expected: its pattern and the elements packed for it may go (asked again, they are built again)
    virtual void release_coarse() {}
    virtual void step_time_breakpoints(int step_idx, std::vector<double> &ts) const { (void)step_idx; ts.clear(); }
    virtual bool is_linear_step(int step_idx) const { (void)step_idx; return false; }
    virtual bool is_perturbation_step(int step_idx) const { (void)step_idx; return false; }
    // A *DYNAMIC step: its increments are the time steps of the integration, each solved to the full tolerance.
    virtual bool is_dynamic_step(int step_idx) const { (void)step_idx; return false; }
    // Before each try of an increment of such a step: its length, and whether it is the short first one. whole: the length
    // of the step a linear one is solved with as a whole.
    virtual void begin_increment(double dt, bool start, bool whole) { (void)dt; (void)start; (void)whole; }
    // For a linear *DYNAMIC step solved as a whole (nl_timebasis.hpp), after begin_step and update_tangent. The loads and
    // the motion of the fixed dofs from q0 on, as shapes and what scales them: -1 nothing, -2 the share of the step, else
    // an amplitude. False: the step has something that does not fit in there.
    virtual bool dynamic_shapes(const Vec &q0, std::vector<std::pair<int, Vec>> &loads, std::vector<std::pair<int, Vec>> &supports) {
        (void)q0; (void)loads; (void)supports; return false;
    }
    virtual void dynamic_apply(int part, const Vec &x, Vec &y) const { (void)part; (void)x; y.assign((size_t)nq(), 0.0); } // K x, M x, C x or the ties' share of K x (part 0 to 3) on the free dofs
    virtual bool dynamic_mass(int q, const double *const *x, double *const *y) const { (void)q; (void)x; (void)y; return false; } // y = M x for at most 8 columns, if there is a quick way
    virtual void stiffen_ties(double gain) { (void)gain; } // the springs of the ties 1 + gain times as stiff in assemble_fine_tangent
    virtual bool dynamic_ties() const { return false; } // there are ties with multipliers
    virtual int dynamic_damping(double &alpha) const { alpha = 0.0; return 0; } // 0: none, 1: C = alpha M, 2: any other
    virtual bool dynamic_mass_diag(Vec &d) const { (void)d; return false; }
    // Take displacement, velocity and acceleration at load_factor as the converged state; f_int: the forces of it
    // ties: the multipliers of the ties grow by what the gaps of these displacements give
    virtual void set_dynamic_state(const Vec &q, const Vec &v, const Vec &a, const Vec &ties, double load_factor, Vec &f_int) {
        (void)q; (void)v; (void)a; (void)ties; (void)load_factor; (void)f_int;
    }
    // For *STEP, PERTURBATION: incremental external load on q and incremental prescribed Dirichlet BCs on fixed DOFs.
    virtual void eval_perturbation_rhs(Vec &f_ext_pert, Vec &du_bc_pert) const {
        f_ext_pert.assign((size_t)nq(), 0.0);
        du_bc_pert.assign((size_t)nq(), 0.0);
    }
    // True for path-dependent physics (plasticity, frictional contact); false allows lighter intermediate continuation tol.
    virtual bool is_path_dependent() const { return false; }
    // Extra force scale for the relative residual of the current step (valid after begin_step), for loads that do not
    // appear in f_ext or as reactions, e.g. self-equilibrated eigenstrain (free thermal expansion). 0 = none.
    virtual double force_ref_norm() const { return 0.0; }

    // Apply prescribed Dirichlet displacements on fixed DOFs of q_total for load_factor in [0, 1]
    virtual void apply_dirichlet(double load_factor, Vec &q_total) const = 0;
    virtual const std::vector<char> &step_fixed() const = 0;
    virtual const std::vector<char> &supports() const { return step_fixed(); } // without the dofs that follow others

    // Optional exact linearized Dirichlet lifting: du_bc[i] = u_bc(i, load_factor) - q_total[i] on fixed DOFs (0 on free).
    // Returns max |du_bc|. Default returns 0 (no lifting needed).
    virtual double dirichlet_gap(double load_factor, const Vec &q_total, Vec &du_bc) const {
        (void)load_factor; (void)q_total; (void)du_bc; return 0.0;
    }
    // Evaluate K_T * dq_full on free DOFs without masking fixed DOFs of dq_full (for Dirichlet RHS lifting).
    virtual void apply_tangent_unmasked(const Vec &dq_full, Vec &y_free) const {
        (void)dq_full; y_free.assign((size_t)nq(), 0.0);
    }

    // Constraints the problem eliminates itself (u = T q; the dofs that follow are in step_fixed): sets them in dq, so
    // that q + dq meets the constraints.
    virtual void complete_increment(const Vec &q, Vec &dq) const { (void)q; (void)dq; }
    // Turns of rigid bodies as the solve gives them -> increments of their unknowns in q
    virtual void turn_increment(const Vec &q, const std::vector<char> &fixed, Vec &dq) const { (void)q; (void)fixed; (void)dq; }
    // The same constraints on the coarse dofs: rc <- T' rc and ec <- T ec.
    virtual void coarse_tie_restrict(Vec &rc) const { (void)rc; }
    virtual void coarse_tie_prolong(Vec &ec) const { (void)ec; }
    // The nodes these constraints tie, for who works with single rows of T'KT. ver: another number, other ties. False: none.
    virtual bool tied_nodes(TiedNodes &t) const { (void)t; return false; }
    virtual uint64_t tied_version() const { return 0; }
    virtual bool coarse_tied_nodes(TiedNodes &t) const { (void)t; return false; } // what the two coarse functions above work with
    // g'K g of the last apply_tangent_unmasked; negative when the problem does not know it
    virtual double lift_energy() const { return -1.0; }

    // Strict FP64 evaluation of f_int(q_total, state_committed -> state_trial) and f_ext(q_total, load_factor).
    // Returns false on inverted element (det(F) <= 0) or constitutive failure to trigger line-search / cutback.
    virtual bool eval_residual(const Vec &q_total, double load_factor, Vec &f_int, Vec &f_ext) = 0;

    // Update matrix-free tangent operator K_T(q_total, state_trial) and fine diagonal on q.
    virtual const LinOp &update_tangent(const Vec &q_total, double load_factor) = 0;
    // Mixed-integration-point tangent (see NlSolidProblem::mip): only its stress stiffness differs from the plain one, the
    // residual and the stresses stay exact. The step loop switches it on; set_tangent_ref gives the converged state.
    virtual void enable_mixed_tangent(bool on) { (void)on; }
    virtual bool mixed_tangent() const { return false; }
    virtual void set_tangent_ref(const Vec &q_committed) { (void)q_committed; }
    virtual const Vec &fine_diag() const = 0;
    // Optional symmetric 3x3 nodal diagonal blocks (6 per q-node: 00,11,22,01,12,02) for block-Jacobi smoothing.
    virtual const Vec *fine_diag3() const { return nullptr; }
    // Node displacements of the current tangent when they are finite (the rigid modes of the tangent turn with them)
    virtual const Vec *tangent_nodes() const { return nullptr; }
    virtual double mean_diag() const = 0;
    virtual bool tangent_is_symmetric() const { return true; }
    // Where pressure that turns with its surface is all that makes the tangent unsymmetric, take the symmetric part of its
    // stiffness instead: the rest comes from the rim of the loaded surface alone (see NlSolidProblem::load_skew).
    virtual void symmetric_loads(bool on) { (void)on; }
    // Size of the forces of dq that the symmetric part leaves out, 0 without one
    virtual double load_skew(const Vec &dq) const { (void)dq; return 0.0; }
    virtual bool has_extra_tangent() const { return !tangent_is_symmetric(); } // add_extra_tangent does something
    // True iff the float32 tangent kernels (apply_tangent_f32 / apply_tangent_f32_outer / pre1 / post1) are valid.
    virtual bool supports_f32_tangent() const { return false; }

    // Optional fast float32 tangent apply (y = K_T * x on free DOFs, 0 on fixed) for inner V-cycle smoothing.
    virtual bool apply_tangent_f32(const float *x, float *y) const { (void)x; (void)y; return false; }
    // Optional fused 2-barrier float32 outer Krylov apply (FP64 x -> FP32 K_T -> FP64 y + fixed identity + extra tangent).
    virtual bool apply_tangent_f32_outer(const Vec &x, Vec &y) const { (void)x; (void)y; return false; }
    // Optional additive extra tangent contribution (e.g., follower pressure loads) on free DOFs in FP64.
    virtual void add_extra_tangent(const Vec &dq, Vec &y) const { (void)dq; (void)y; }
    // Optional fused float32 degree-1 pre/post smoothers (eliminate redundant memory passes & spin barriers in V-cycle)
    virtual bool apply_pre1_f32(const double *r, const float *dinv3_f32, float w1, float *z32, float *res32) const {
        (void)r; (void)dinv3_f32; (void)w1; (void)z32; (void)res32; return false;
    }
    virtual bool apply_post1_f32(const double *r, const float *dinv3_f32, float w1, const Coarse &co, const Vec &ec,
                                 float *z32, double *z_out) const {
        (void)r; (void)dinv3_f32; (void)w1; (void)co; (void)ec; (void)z32; (void)z_out; return false;
    }

    // Assemble coarse tet4 Galerkin tangent on the fixed sparsity pattern of build_coarse(m)
    // so OrderedAmg::refresh() reuses aggregates, prolongators, and the symbolic factorization.
    // spd_fallback=true requests an SPD approximation (e.g. material stiffness only) when K_T is indefinite.
    virtual Csr assemble_coarse_tangent(const Coarse &co, bool spd_fallback = false) const = 0;
    // Optional direct float32 Bsr3 coarse tangent assembly for FastGeo OrderedAmg::refresh_bsr().
    virtual bool assemble_coarse_bsr_tangent(const Coarse &co, bool spd_fallback, Bsr3 &out) const {
        (void)co; (void)spd_fallback; (void)out; return false;
    }

    // The contact when it is the only thing nonlinear in the current step besides large displacements, else null; then
    // y = K dq of all the rest on the free dofs, u_nodes = the displacements of the nodes for dq.
    virtual ContactPart *contact_part() { return nullptr; }
    virtual double untimely_friction(bool since_touch = false) const { (void)since_touch; return 0.0; } // the largest of its force contributors
    virtual void friction_starts_here(bool on) { (void)on; } // for all of them
    virtual bool friction_holds(bool on) { (void)on; return false; }
    virtual bool friction_lands() const { return false; } // points with friction came to touch in this increment, or none touches
    virtual double friction_along() const { return 0.0; }    // the sum of its force contributors
    virtual double friction_turn() const { return 0.0; }     // the largest of its force contributors
    virtual void friction_paths(std::vector<FrictionPath> &out) const { out.clear(); }
    // Estimate of what the last committed increment added to the error of the stress, because the plastic strain follows
    // the direction of the stress at its end: rms over the points of plastic materials, as a share of their stress,
    // where those that have not yielded count at most nine times as much as those that have
    virtual double plastic_error() const { return 0.0; }
    bool wants_plastic_error = true; // false: nobody asks for that of the next commit
    // The same for the increment at hand, at its last residual: what plastic_error() says once it is committed
    virtual double trial_plastic_error() const { return 0.0; }
    // The returns follow the strain through the increment, so that a long one costs little accuracy
    virtual bool follows_strain() const { return false; }
    // As plastic_error(), against the stress of the points that have yielded so far
    virtual double yield_error() const { return 0.0; }
    // The next tangent, at the committed displacements, is that of points that go on yielding instead of the elastic one
    virtual void start_loading() {}
    virtual void apply_linear_part(const Vec &dq, Vec &y, Vec &u_nodes) const { (void)dq; (void)y; (void)u_nodes; }
    // The tangent of the last update_tangent again, where a residual since then has written over its state
    virtual void restore_tangent() {}
    // Gives back the vectors of the tangent operator; its next use sizes them anew.
    virtual void drop_operator_vectors() {}
    // The displacements of all nodes that apply_linear_part finds for dq
    virtual void linear_nodes(const Vec &dq, Vec &u_nodes) const { model().expand(dq, u_nodes); }
    // Forces on the nodes as forces on the free dofs; those of eliminated ties go to what they are tied to.
    virtual void gather_forces(Vec &f_nodes, Vec &f) const { (void)f_nodes; (void)f; }

    // The contact in the last tangent, apart from all the rest: u = the motion of its nodes for dq, then f = K u on the same
    // nodes, so that dq'K dq of the contact is u'f. false: it cannot be told apart, or there is none.
    virtual bool contact_motion(const double *dq, std::vector<float> &u) const { (void)dq; (void)u; return false; }
    virtual void contact_product(const std::vector<float> &u, std::vector<float> &f) const { (void)u; (void)f; }

    // 30 x 30 by rows, in mesh directions: what element e has in the last tangent. false: this problem has no such
    virtual bool has_element_tangent() const { return false; }
    virtual void element_tangent(int e, double *ke) const { (void)e; std::fill(ke, ke + 900, 0.0); }

    // The last tangent as a sparse matrix; with values == false only the pattern. false: this problem has none.
    virtual bool fine_tangent_ready() const { return false; }
    virtual bool assemble_fine_tangent(FineMatrix &A, bool values) const { (void)A; (void)values; return false; }
    virtual bool packed_tangent(PackedTangent &t) const { (void)t; return false; } // false: there is more to it than that holds
    virtual bool packed_elements(PackedTangent &t) const { (void)t; return false; } // the groups alone, without state and contact
    virtual void use_device(NlElemDevice *d) { (void)d; } // null: no longer
    virtual void drop_fine_pattern() const {} // it is not needed for a while: gives its memory back

    // The pressure unknowns, null without nearly incompressible elements
    virtual PressureUnknowns *pressures() { return nullptr; }

    // Per-Gauss-point (and contributor) state commit / rollback for cutbacks
    virtual void commit_state() = 0;
    virtual void rollback_state() = 0;

    // Optional Augmented Lagrangian outer constraint update (returns true if multipliers changed and polish solve is needed)
    virtual bool augment_constraints(const Vec &q_total, double tol) {
        (void)q_total; (void)tol; return false;
    }
    // Optional: look the contact partners up again at q_total (true: some changed)
    virtual bool renew_contact_pairing(const Vec &q_total) { (void)q_total; return false; }
    virtual int contact_kept_at_rim() const { return 0; }
    virtual ContactPassed contact_passed(const Vec &q_total) { (void)q_total; return {}; }
    // Optional: keep the contact pairing of q_total for the rest of the increment (false: it was kept already)
    virtual bool hold_contact_pairing(const Vec &q_total) { (void)q_total; return false; }
    // Per contact pair, the points within reach of their partner where the forces were asked for last
    virtual void contact_touching(std::vector<int> &n) const { n.clear(); }
    // Per contact pair with friction, there too: 0 nothing touches, 1 a point touches, 2 a point is pressed. Always 0 without friction
    virtual void friction_pairs(std::vector<char> &p) const { p.clear(); }
    virtual bool friction_touches() { return false; } // for all of them
    virtual ContactSums contact_sums() const { return {}; }
    virtual void save_pairing(std::vector<PairingSave> &p) const { p.clear(); }
    virtual void load_pairing(const std::vector<PairingSave> &p) { (void)p; }
    virtual void reset_warm_contact_pairing() {}
    virtual void plastic_sums(int &yielded, double &most, double &l2) const { yielded = 0; most = l2 = 0.0; }
    // Optional signal that coarse coupling sparsity pattern changed (triggers clean coarse rebuild)
    virtual bool coarse_pattern_changed() const { return false; }
    // Optional: version counter of the active element mask (changes on every birth / death).
    virtual uint64_t active_mask_version() const { return 0; }
    // Optional: the current step only births strain-free elements under unchanged loads and BCs, so the previous
    // equilibrium is an exact solution at it == 0 (the increment may converge at the regular tolerance).
    virtual bool is_zero_load_birth_step() const { return false; }
    // Optional: the problem is an elastic eigenstrain (inherent-strain) problem: no plasticity, hyperelasticity
    // or contact, so the Newton map is near-linear (SVK + diagonal eigenstrain).
    virtual bool is_elastic_eigenstrain() const { return false; }
    // Optional: called after an increment of the current step is cut back. Returns true if the problem changed
    // its residual definition for the retry (e.g. it switched a load path to a gentler, ramped variant).
    virtual bool on_increment_cutback() { return false; }
    // Optional: the next cutback would switch to a gentler load path (on_increment_cutback would return true), so a
    // stalling Newton iteration can cut back early instead of crawling on to max_newton.
    virtual bool cutback_has_fallback() const { return false; }

    // Post-processing: compute nodal Cauchy stress (6 per node, solver node order)
    virtual void compute_nodal_stress(const Vec &q_total, Vec &S_nodes) const = 0;
};

struct NlSolveOpts {
    double tol_f = 1e-6;             // relative force residual tolerance
    double tol_u = 1e-5;             // relative displacement increment tolerance
    int max_newton = 16;             // Newton iterations per increment before cutback
    int max_krylov = 500;            // Krylov iterations per linear solve
    int fgmres_restart = 40;
    int max_ls = 6;                  // max backtracking halvings in line search
    int refresh_krylov_thresh = 25;  // refresh coarse AMG when Krylov exceeds max(thresh, 2*base)
    double refresh_diag_drift = 0.25;// refresh coarse AMG at increment start if fine diag drift exceeds this
    int refresh_max_age = 8;         // max Newton steps before refreshing lagged coarse AMG
    bool verbose = false;
    const Coarse *coarse = nullptr;  // prebuilt build_coarse(model) to start from (--batch warm reuse); null: build it
    // Streamed step output: called once per *STEP right after end_step(s) with the step's converged q (the value
    // NlSolveOut::q would hold). The problem is then in its converged step-s state, so post-processing (expand,
    // nodal stress, writing) can run here instead of a begin_step replay after the solve.
    std::function<void(int, const Vec &)> on_step_end;
    // Called after every increment of a *DYNAMIC step with the step, the time in it, whether it is the last one and q.
    std::function<void(int, double, bool, const Vec &)> on_increment;
    bool balance = false;            // the support forces are read: a linear step leaves no net force and moment at the free dofs
    // Whether on_increment will use the q it gets (null: always); asked once before each call, with the same arguments.
    std::function<bool(int, double, bool)> wants_increment;
    std::function<double()> memory_left; // bytes that this run may still take; null: no limit is known
    bool keep_q = true;              // false: NlSolveOut::q stays empty (memory flat in the step count)
    bool last_use = false;           // the problem is not used after the last on_step_end: see release_solve()
    std::function<void(const PathRec &, const Vec &)> on_path; // after every committed increment of a static step
    // The way of a known path from one time of a step to another (step, from, to, length of the step), as a start for the
    // increment; false where the path does not tell
    std::function<bool(int, double, double, double, Vec &)> path_du;
    // The last time after `from` and not after `to` (step, from, to, far, length of the step) that the path knows itself, not from
    // a line between two others, or else the first one after `to` and not after `far`; 0: none
    std::function<double(int, double, double, double, double)> path_knows;
    // path_knows gives the first time after `from` and not after `far`: an increment ends on every time of the path, also
    // while the starts from it pause or are dropped
    bool path_every = false;
    // AM build in one solve (am_onesolve.hpp; also FS_NL_AM_ONESOLVE=1): linear layer offsets give the birth offsets, one
    // nonlinear solve the built part and its cut-off. am_fine_layers: layers of the fine band of an offset (0: 8)
    bool am_onesolve = false;
    int am_fine_layers = 0;
};

// A step whose friction depends on the path more than its increments follow it: more increments are needed to trust it
struct FrictionNote {
    int step = 0;      // from 1
    double turn = 0.0; // largest share of the friction that was off in an increment because the sliding turned
    double held = 0.0; // the friction in that increment against the most it can hold
};

struct NlSolveOut {
    std::vector<Vec> q;              // converged total displacement on q per *STEP
    std::vector<double> rel_res;     // final relative force residual per *STEP
    double floor_res = 0.0;          // largest residual taken as the answer because rounding let it fall no further (0: never)
    double open_res = 0.0;           // largest share of the forces left open by contact points that change partners for ever (0: never)
    int open_incs = 0;               // increments accepted that way
    std::vector<FrictionNote> friction_notes;
    std::vector<int> incs_per_step;
    std::vector<int> cutbacks_per_step;
    std::vector<int> newton_per_step;
    std::vector<int> krylov_per_step;
    int total_incs = 0;
    int total_cutbacks = 0;
    int rejects = 0, rejects_early = 0, reject_starts = 0; // increments thrown away for their error, before Newton had closed them; repeats that began from what was thrown away
    int touch_splits = 0, touch_false = 0; // increments solved again in four parts since a pair with friction came to carry in them; those of them at whose end such a pair does not carry
    int total_newton = 0;
    int total_krylov = 0;
    int precond_builds = 0;
    int precond_refreshes = 0;
    int precond_rebuilds = 0;
    int du_used_incs = 0, du_rejected_res = 0, du_rejected_div = 0; // starts from path_du: taken, refused, without a balance
    int du_pauses = 0;                                              // pauses after two that failed in a row
    int du_dropped_steps = 0;                                       // steps that went on without them after two cutbacks
    bool du_dropped = false;                                        // they failed after the second pause too: none was tried after them
    double t_residual = 0.0;
    double t_tangent = 0.0;
    double t_precond = 0.0;
    double t_krylov = 0.0;
    double t_total = 0.0;
    std::string equations = "plain";
    std::string precond_info;
};

// Run multi-step Newton-Raphson with adaptive load stepping, predictor, line search, cutback/rollback,
// and lagged p-multigrid + OrderedAmg::refresh() preconditioning.
NlSolveOut solve_nonlinear(NonlinearProblem &problem, const NlSolveOpts &opt = NlSolveOpts{});

// Retained general-path linear tangent + NlPmg preconditioner context for the eigensolve of a *BUCKLE step or a preloaded *FREQUENCY step.
struct NlBuckleContext {
    struct Impl;
    std::unique_ptr<Impl> impl;
    NlBuckleContext();
    ~NlBuckleContext();
    NlBuckleContext(NlBuckleContext &&) noexcept;
    NlBuckleContext &operator=(NlBuckleContext &&) noexcept;

    const LinOp &K() const;
    const LinOp &M() const;
    const std::vector<char> &fixed() const;
    bool has_equations() const;
    const Coarse &coarse() const;
    const OrderedAmg *coarse_amg() const;
    const Csr *coarse_K() const;
    std::string equations_label() const;
    // M becomes the factor of K, where that costs less than so many applications of M as it is. It keeps the *EQUATION rows by
    // itself. false: M is as it was. use_factor(0) takes the factor away again.
    bool use_factor(double instead_of) const;
};

struct NlBucklePreloadOut {
    Vec q_preload;             // displacement generating sigma_0 (perturbation disp if PERTURBATION, else total disp)
    Vec q_base;                // converged base displacement before PERTURBATION step (empty if not perturbation)
    bool is_perturbation = false;
    int preload_iters = 0;
    double preload_rel_res = 0.0;
    double t_setup = 0.0;
    double t_preload = 0.0;
    NlBuckleContext ctx;
};

// Solve all steps up to `buckle_step` and the linear preload of `buckle_step`, retaining K and NlPmg for LOBPCG.
// A *FREQUENCY step has no preload of its own: K is then the tangent at the end of the steps before it.
// on_step: called after each of the steps before `buckle_step`, as NlSolveOpts::on_step_end.
// amend: called with the tangent of `buckle_step` before its preconditioner is made; true: it has changed the problem.
NlBucklePreloadOut solve_buckle_preload_general(NonlinearProblem &problem, int buckle_step, double tol, int max_krylov, bool verbose,
                                                const std::function<void(int, const Vec &)> &on_step = {},
                                                const std::function<bool(const NlBuckleContext &)> &amend = {});

} // namespace fs
