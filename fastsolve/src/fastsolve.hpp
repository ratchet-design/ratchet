// fastsolve: linear elastic static solver for the engine's CalculiX tet10 decks. Shared declarations.
#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "spin.hpp"

namespace fs {

// Allocator that skips default zero-initialization on resize() so parallel loops first-touch pages across threads.
template <class T> struct NoInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAlloc<U>; };
    using std::allocator<T>::allocator;
    template <class U> void construct(U *p) noexcept(std::is_nothrow_default_constructible<U>::value) {
        if constexpr (!std::is_trivially_default_constructible<U>::value) ::new ((void *)p) U();
    }
    template <class U, class Arg, class... Args> void construct(U *p, Arg &&a, Args &&...args) {
        ::new ((void *)p) U(std::forward<Arg>(a), std::forward<Args>(args)...);
    }
};
template <class T> using NoInitVec = std::vector<T, NoInitAlloc<T>>;

using Vec = std::vector<double>;

// The axes of the nodes of a model with *TRANSFORM, 9 values each: columns e1, e2, e3, u = Q q. Few nodes are turned, those of
// a skew support: only they have values of their own, all others share the global axes. Read as if every node had its 9:
// &axes[9 * p] and axes.data() + 9 * p point to those of node p, never step from there to the next node.
class NodeAxes {
public:
    struct Ptr {
        const double *v = nullptr;
        const int *at = nullptr;
        Ptr(std::nullptr_t = nullptr) {}
        Ptr(const double *v_, const int *at_) : v(v_), at(at_) {}
        explicit operator bool() const { return at != nullptr; }
        const double *operator+(size_t i) const { return v + at[i / 9] + i % 9; }
    };
    void global(int n) { val_ = {1, 0, 0, 0, 1, 0, 0, 0, 1}; at_.assign((size_t)n, 0); }
    void release() { Vec().swap(val_); std::vector<int>().swap(at_); }
    Ptr data() const { return {val_.data(), at_.data()}; }
    const double &operator[](size_t i) const { return *(data() + i); }
    bool turned(size_t p) const { return at_[p] != 0; }
    double *own(size_t p) // to write the axes of node p; valid until the next call
    {
        if (!at_[p]) { at_[p] = (int)val_.size(); val_.resize(val_.size() + 9); }
        return &val_[(size_t)at_[p]];
    }

private:
    Vec val_;             // the global axes first
    std::vector<int> at_; // node -> its place in val_
};

// Inverse Jacobians, 9 values at each of the 4 Gauss points of an element. An element with straight sides has the same 9 at
// all of them and stores them once. Read as if all 36 were there: &jinv[36 * e] points to the 36 values of element e. For a
// straight one they are written out for the calling thread and stay valid until it has asked for 16 other elements.
// So: no step from one element into the next, at most 16 elements held at once, no such pointer handed to another thread.
class ElemJacobians {
public:
    // n elements; straight(e): may its values be stored once? Then at(e) is the place for 9 or 36 values.
    template <class F> void layout(int n, const F &straight)
    {
        static std::atomic<unsigned> count{0};
        id_ = ++count;
        off_.resize((size_t)n);
#pragma omp parallel for schedule(static) if (n > 4096)
        for (int e = 0; e < n; e++) off_[(size_t)e] = straight(e) ? 1 : 4;
        int sum = 0;
        for (int e = 0; e < n; e++) {
            const int k = off_[(size_t)e];
            off_[(size_t)e] = k == 1 ? ~sum : sum;
            sum += k;
        }
        val_.resize(9 * (size_t)sum);
    }
    bool straight(int e) const { return off_[(size_t)e] < 0; }
    double *at(int e) { return &val_[9 * (size_t)(straight(e) ? ~off_[(size_t)e] : off_[(size_t)e])]; }
    const double &operator[](size_t i) const
    {
        const int e = (int)(i / 36), k = (int)(i % 36), o = off_[(size_t)e];
        if (o >= 0) return val_[9 * (size_t)o + (size_t)k];
        struct Ring { unsigned id[16]; int elem[16], last; double v[16][36]; };
        static thread_local Ring r; // zero: no layout has id 0
        if (r.id[r.last] != id_ || r.elem[r.last] != e) {
            r.last = (r.last + 1) & 15;
            r.id[r.last] = id_;
            r.elem[r.last] = e;
            const double *from = &val_[9 * (size_t)~o];
            for (int g = 0; g < 4; g++) std::memcpy(r.v[r.last] + 9 * g, from, 9 * sizeof(double));
        }
        return r.v[r.last][k];
    }
    bool empty() const { return off_.empty(); }
    size_t size() const { return 36 * off_.size(); }
    void release() { NoInitVec<int>().swap(off_); NoInitVec<double>().swap(val_); }

private:
    NoInitVec<int> off_;    // where the values start, in steps of 9; ~ of it for a straight element
    NoInitVec<double> val_;
    unsigned id_ = 0;       // of the layout: a thread's copy of another model never fits
};

[[noreturn]] inline void fail(const std::string &msg) { throw std::runtime_error(msg); }

struct Refusal : std::runtime_error { using std::runtime_error::runtime_error; }; // a model that is not supported, found while solving
[[noreturn]] inline void refuse(const std::string &msg) { throw Refusal(msg); }

// Loops shorter than this run on one thread: starting a parallel region costs more than the loop.
enum { FS_PAR_MIN = 20000 };

// ---------------------------------------------------------------- backend interface
// Everything the Krylov loop touches goes through LinOp and the vector functions below. A GPU backend
// provides its own LinOp implementations (operator apply, smoother) and its own versions of the vector
// functions; the CPU versions here work on std::vector<double> with OpenMP.
struct LinOp {
    virtual ~LinOp() {}
    virtual int size() const = 0;
    virtual void apply(const Vec &x, Vec &y) const = 0; // y = A x (y is overwritten)
};

namespace blas {
inline double dot(const Vec &a, const Vec &b)
{
    const std::ptrdiff_t n = (std::ptrdiff_t)a.size();
    const double *pa = a.data(), *pb = b.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        return fsspin::preduce_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0;
            for (std::ptrdiff_t i = lo; i < hi; i++) s += pa[i] * pb[i];
            return s;
        });
    }
    double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) s += pa[i] * pb[i];
    return s;
}
inline double norm(const Vec &a) { return std::sqrt(dot(a, a)); }
inline void axpy(double al, const Vec &x, Vec &y) // y += al x
{
    const std::ptrdiff_t n = (std::ptrdiff_t)x.size();
    const double *px = x.data(); double *py = y.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) py[i] += al * px[i]; };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) py[i] += al * px[i];
}
inline void xpay(const Vec &x, double be, Vec &y) // y = x + be y
{
    const std::ptrdiff_t n = (std::ptrdiff_t)x.size();
    const double *px = x.data(); double *py = y.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) py[i] = px[i] + be * py[i]; };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) py[i] = px[i] + be * py[i];
}
} // namespace blas

// Largest eigenvalue of the m x m symmetric tridiagonal matrix (diagonal al >= 0, off-diagonal be): bisection on the count of eigenvalues below x
double tridiag_lmax(const double *al, const double *be, int m, int halvings);

// ---------------------------------------------------------------- deck
struct Deck {
    struct Amplitude {
        std::string name;
        bool total_time = false;                               // false = STEP TIME (default), true = TOTAL TIME
        std::vector<std::pair<double, double>> pts;            // (time, amplitude) pairs
    };
    struct Bound { std::string name; int a, b; double val = 0.0; bool has_val = false; std::string amp; bool hold = false; }; // node id or set name, first and last dof, optional prescribed value & amplitude; hold: FIXED
    struct Rigid { std::string nset; int64_t ref, rot; };
    struct Eq { std::vector<int64_t> node; std::vector<int> dof; Vec coef; };
    struct Cload { std::string name; int dof; double v; std::string amp; };
    struct Material {
        struct CondRow { double k[3] = {0.0, 0.0, 0.0}; double temp = 0.0; };
        // One row of an *ELASTIC table: E and nu (elastic_type 0), or D1111 D1122 D2222 D1133 D2233 D3333 and then D1212
        // D1313 D2323 (1) or D1112 D2212 D3312 D1212 D1113 D2213 D3313 D1213 D1313 D1123 D2223 D3323 D1223 D1323 D2323 (2)
        struct ElasticRow { double c[21] = {0.0}; double temp = 0.0; };
        std::string name;
        bool has_elastic = false;
        double E = 0, nu = 0;                                  // with a table: its isotropic average
        int elastic_type = 0;                                  // 0 isotropic, 1 orthotropic, 2 anisotropic
        std::vector<ElasticRow> elastic;                       // empty for one isotropic row
        bool has_density = false;
        double density = 0;
        double damp_alpha = 0, damp_beta = 0;                  // *DAMPING: C = alpha M + beta K, for *DYNAMIC
        bool has_plastic = false;
        // *PLASTIC and *CYCLIC HARDENING: one curve per temperature. KINEMATIC: the back stress is the curve less its first
        // value; COMBINED: so is it, and the size of the yield surface follows `cyclic`.
        enum Hardening { ISOTROPIC, KINEMATIC, COMBINED };
        struct Curve { double temp = 0.0; std::vector<std::pair<double, double>> pts; }; // (stress, equiv_plastic_strain)
        int hardening = ISOTROPIC;
        std::vector<Curve> curve, cyclic;
        bool has_hyperelastic = false;
        enum HyperLaw { NEO_HOOKE, MOONEY_RIVLIN, YEOH, OGDEN };
        int hyper_law = NEO_HOOKE;
        Vec hyp, hyp_D;                                    // the constants of the shear part in card order, and D1, D2, ...
        double C10 = 0, D1 = 0;                                // Neo-Hookean of the same initial stiffness
        bool has_conductivity = false;
        bool cond_ortho = false;
        std::vector<CondRow> conductivity;
        bool has_specific_heat = false;
        std::vector<std::pair<double, double>> specific_heat;  // (cp, temp)
        // *EXPANSION: secant coefficients, fastsolve order xx yy zz xy yz zx (tensor shear), one row per temperature
        struct ExpRow { double a[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; double temp = 0.0; };
        bool has_expansion = false;
        int exp_type = 0;                                      // 0 ISO, 1 ORTHO, 2 ANISO
        double exp_zero = 0.0;                                 // ZERO= reference temperature
        std::vector<ExpRow> expansion;
    };
    struct SolidSection { std::string elset, material, orientation; };
    // *ORIENTATION: rectangular = axis 1 along a, axis 2 in the plane of a and b; cylindrical = 1 radial, 2 around and 3
    // along the axis from point a to point b
    struct Orientation { std::string name; bool cylindrical = false; double a[3], b[3]; };
    struct Surface {
        std::string name;
        bool is_node = false;                                  // false = TYPE=ELEMENT (default), true = TYPE=NODE
        std::vector<std::pair<std::string, int>> elem_faces;   // (eid or elset, face 0..3 for S1..S4)
        std::vector<std::string> node_refs;                    // node id or nset name
        std::vector<double> node_weights;                      // parallel to node_refs when is_node; <= 0 means unspecified
    };
    struct Tie {
        std::string name;
        std::string slave_surf;
        std::string master_surf;
        double pos_tol = -1.0;                                 // <= 0 -> auto (2.5% of typical master face edge)
        bool adjust = true;                                    // ADJUST=YES default (CalculiX & Abaqus)
    };
    enum class PressureOverclosure : uint8_t { Hard = 0, Linear = 1, Exponential = 2 };
    struct SurfaceInteraction {
        std::string name;
        PressureOverclosure po_type = PressureOverclosure::Hard;
        double k_lin = 0.0;                                    // LINEAR: penalty stiffness K (stress / length)
        double sigma_inf = 0.0;                                // LINEAR: optional tension cut-off parameter
        double c0_lin = 0.0;                                   // LINEAR: optional clearance parameter
        double c0_exp = 0.0;                                   // EXPONENTIAL: clearance c0 (p(c0) = 0.01 * p0)
        double p0_exp = 0.0;                                   // EXPONENTIAL: pressure p0 at g = 0
        bool has_friction = false;                             // *FRICTION
        double mu_fric = 0.0;                                  // Coulomb friction coefficient mu >= 0
        double k_tan = 0.0;                                    // optional stick slope (stress / length); <= 0 -> auto
        struct GapCondRow { double h = 0.0, p = 0.0, temp = 0.0; };
        bool has_gap_conductance = false;                      // *GAP CONDUCTANCE
        std::vector<GapCondRow> gap_conductance;
    };
    struct Transform {
        std::string nset;
        bool cylindrical = false;                              // false = TYPE=R (default), true = TYPE=C
        double a[3] = {1.0, 0.0, 0.0};
        double b[3] = {0.0, 1.0, 0.0};
    };
    enum class SpringType : uint8_t { Spring1 = 1, Spring2 = 2, SpringA = 3 };
    struct SpringElem {
        int64_t eid = 0;
        SpringType type = SpringType::Spring1;
        int64_t n1 = 0, n2 = 0;
    };
    struct SpringDef {
        std::string elset, orientation;
        bool nonlinear = false;
        std::vector<std::string> rows;
        std::string where;
    };
    struct ContactPair {
        std::string interaction;
        std::string slave_surf;
        std::string master_surf;
        bool surface_to_surface = false;                       // false = NODE TO SURFACE (default), true = SURFACE TO SURFACE
        bool small_sliding = false;                            // SMALL SLIDING
        bool has_adjust_tol = false;
        double adjust_tol = -1.0;                              // ADJUST=<tol> (>= 0)
        std::string adjust_nset;                               // ADJUST=<nset>
    };
    struct Dload {
        std::string target;                                    // element id or elset name
        std::string type;                                      // P1..P4, GRAV, CENTRIF
        double val = 0;                                        // CENTRIF: the square of the angular speed
        double dir[3] = {0, 0, 0};                             // unit direction; CENTRIF: of the axis
        double org[3] = {0, 0, 0};                             // CENTRIF: a point of the axis
        std::string amp;
    };
    struct InitCond { std::string name; double val = 0.0; };
    struct Cflux { std::string name; double v = 0.0; std::string amp; };
    struct Dflux { std::string target; std::string type; double val = 0.0; std::string amp; };
    struct Film { std::string target; std::string type; double t_sink = 0.0; double h = 0.0; std::string amp; std::string film_amp; };
    struct Radiate { std::string target; std::string type; double t_sink = 0.0; double eps = 0.0; std::string amp; std::string rad_amp; };
    // One *MODEL CHANGE, TYPE=ELEMENT card. As in ccx, every listed element toggles between active and removed
    // (ADD and REMOVE do the same flip; ccx checks neither). ADD defaults to ADD=STRAIN FREE like ccx.
    // One *INHERENT STRAIN card: inline rows (element id or elset, fastsolve order xx yy zz xy yz zx, tensor
    // shear; 1 value = isotropic, 3 = diagonal) or a FSEIG001 binary file (FILE=, STEP= 1-based, 0 = automatic).
    struct InherentRow { std::string target; double e[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; };
    struct InherentCard {
        bool ramp = true;                  // RAMP=YES: reach the value linearly over the step; NO: at the step start
        std::string file;                  // FILE= (resolved against the deck that holds the card)
        int file_step = 0;                 // STEP=; 0: step 1 of a one-step file, else the structural step number
        std::vector<InherentRow> rows;
    };
    struct ModelChange {
        bool add = false;                  // ADD (else REMOVE)
        bool strain_free = false;          // ADD / ADD=STRAIN FREE: the element is born strain-free
        std::vector<std::string> targets;  // element ids and elset names, in card order
    };
    struct TimePoints { std::string name; bool total_time = false; std::vector<double> t; }; // *TIME POINTS
    struct StepOpts {
        bool nlgeom = false;
        bool dynamic = false;                                  // *DYNAMIC, implicit
        std::string out_points;                                // TIME POINTS= and FREQUENCY= of the *NODE FILE / *EL FILE cards
        int out_freq = 1;
        bool perturbation = false;
        bool direct = false;
        bool heat_transfer = false;
        bool coupled = false;                                  // *UNCOUPLED TEMPERATURE-DISPLACEMENT (coupled.hpp)
        bool steady_state = false;
        bool is_frequency = false;
        int freq_nev = 0;
        double freq_fmin = 0.0, freq_fmax = 0.0;
        bool freq_storage = false;
        bool is_buckle = false;
        int buckle_nev = 0;
        double buckle_acc = 0.0;
        int buckle_lanczos = 0;
        int buckle_maxiter = 0;
        int max_inc = 100;
        double dt0 = 1.0, t_end = 1.0, dt_min = 1e-5, dt_max = 1.0;
        double deltmx = 0.0;
        bool bc_op_new = false;
        bool cload_op_new = false, dload_op_new = false;   // *CLOAD / *DLOAD, OP=NEW in this step
        bool cflux_op_new = false, dflux_op_new = false, film_op_new = false, rad_op_new = false;
        std::vector<Bound> bound;
        std::vector<Dload> dloads;
        std::vector<Cflux> cflux;
        std::vector<Dflux> dflux;
        std::vector<Film> film;
        std::vector<Radiate> radiate;
        bool has_temperature = false;                          // a *TEMPERATURE card in this step
        bool temp_op_new = false;                              // OP=NEW: unlisted nodes go back to the initial temperature
        std::string temp_file;                                 // FILE=: ccx .frd (NDTEMP) or a fastsolve --write-t file
        int temp_bstep = 1;                                    // BSTEP=: step of that file to read
        std::vector<InitCond> temperature;                     // (node or nset, temperature) rows
        std::vector<ModelChange> model_changes;
        // *INHERENT STRAIN cards of this step, in deck order (OP=NEW drops the earlier ones of the step)
        bool has_inherent = false;
        bool inherent_op_new = false;                          // OP=NEW: unlisted elements go back to zero
        bool inherent_op_new_ramp = true;                      // RAMP= of that OP=NEW card (how the reset is applied)
        std::vector<InherentCard> inherent;
    };
    std::vector<int64_t> nid;                                  // node ids
    Vec X;                                                     // 3 per node
    std::vector<int64_t> eid;                                  // element ids (1 per element, matches conn)
    std::vector<int64_t> conn;                                 // 10 node ids per element, ccx order
    std::vector<SpringElem> spring_elems;                      // SPRING1 / SPRING2 / SPRINGA elements
    std::vector<SpringDef> spring_defs;                        // *SPRING definitions
    std::vector<Transform> transforms;                         // *TRANSFORM definitions
    bool rigid_held = false;                                   // hold_rigid_bodies has read every support on the nodes of the rigid bodies
    std::vector<int64_t> rigid_turned;                         // nodes of rigid bodies with a *TRANSFORM (hold_rigid_bodies)
    std::map<std::string, std::vector<int64_t>> nsets;
    std::map<std::string, std::vector<int64_t>> elsets;
    double E = 0, nu = 0;
    std::vector<Material> materials;
    std::vector<SolidSection> sections;
    std::vector<Orientation> orientations;
    std::vector<Amplitude> amplitudes;
    std::vector<TimePoints> time_points;
    std::vector<Surface> surfaces;
    std::vector<Tie> ties;
    std::vector<SurfaceInteraction> surface_interactions;
    std::vector<ContactPair> contacts;
    std::vector<Bound> bound;
    std::vector<Rigid> rigid;
    std::vector<Eq> eq;
    std::vector<std::vector<Cload>> steps;                     // the *CLOAD rows of each *STEP
    std::vector<StepOpts> step_opts;                           // per-*STEP options, step BCs and *DLOADs
    double abs_zero = 0.0;
    double stefan_boltzmann = 0.0;
    bool has_abs_zero = false;
    bool has_stefan_boltzmann = false;
    std::vector<InitCond> init_temp;
    std::vector<std::string> sources;                          // every file read: the deck, *INCLUDEs, *MESH BINARY (--batch reuse)
    // *ELEMENT, TYPE=S6 and *SHELL SECTION; offset in thicknesses, the nodes lie at (0.5 + offset) t above the bottom
    struct ShellSection { std::string elset, material, orientation, where; double thickness = 0, offset = 0; };
    std::vector<int64_t> shell_eid, shell_conn;                // element ids; 6 node ids per element: corners, then midsides 12 23 31
    std::vector<ShellSection> shell_sections;
    // *ELEMENT, TYPE=B31, B32 or B33 and *BEAM SECTION. An element with three nodes is kept as two with the same id.
    struct BeamElem { int64_t eid, a, b; bool slender, second; };                // slender: B33, no shear strain
    struct BeamProfile {
        std::string elset, material, where, shape;                               // RECT, CIRC, PIPE or BOX
        double a = 0, b = 0, wall = 0, dir[3] = {0, 0, -1}, off[2] = {0, 0};     // full widths; the offsets are in widths
    };
    std::vector<BeamElem> beam_elems;
    std::vector<BeamProfile> beam_profiles;
    bool thin() const { return !shell_eid.empty() || !beam_elems.empty(); }      // solved by thinwall.cpp
};
std::string read_file(const std::string &path); // all of it; fails when it cannot be opened
void hold_input(const std::string &path, std::string &&data); // --serve: these bytes came with the job, and the next read_file(path) takes them without opening the file
void drop_inputs(); // those that nobody took
Deck read_deck(const std::string &job); // follows *INCLUDE; fails on any card it does not know

struct FrdStep {
    std::vector<int64_t> disp_id, stress_id, temp_id, flux_id;
    Vec disp, stress, temp, flux; // 3, 6, 1, 3 values per node
    double time = 0.0;
    bool has_time = false;
    int pstep = 0;                // step number of the 1PSTEP header (0 when absent)
};
std::vector<FrdStep> read_frd(const std::string &path);
void fmt_frd_e12(double v, char out[13]); // one 12-character number of an .frd line

// ---------------------------------------------------------------- model
struct Csr : LinOp {
    int n = 0;
    std::vector<int> ptr;
    NoInitVec<int> col;
    NoInitVec<double> val;
    int size() const override { return n; }
    void apply(const Vec &x, Vec &y) const override;
};

struct Bsr3 {
    int n = 0, nb = 0;
    std::vector<std::ptrdiff_t> bptr; // [nb + 1]
    NoInitVec<int> bcol;              // [bptr[nb]]
    std::unique_ptr<float[]> bval;    // [9 * bptr[nb]], row-major 3x3 blocks
    NoInitVec<double> dinv;           // [n]
};

// A read-only 0/1 char mask that steps holding the same values share (a 100-step AM build would otherwise keep 100
// copies of each per-step mask). It reads as a const std::vector<char>; empty means "not set" as before.
// Assign a vector to set it, mut() to change it in place (copies first if shared), share_if_same() to point at
// another step's copy when the values match. pack() keeps it as one bit per entry: the next read writes the chars
// out again (thread safe), and drop() frees them once no reference from get() is in use any more.
class SharedMask {
    struct Block {
        mutable std::vector<char> v;
        std::vector<uint64_t> bits; // non-empty once packed
        size_t n = 0;
        mutable std::atomic<bool> live{true}; // v holds the values
        mutable std::mutex mx;
        explicit Block(std::vector<char> a) : v(std::move(a)), n(v.size()) {}
        const std::vector<char> &get() const
        {
            if (!live.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mx);
                if (!live.load(std::memory_order_relaxed)) {
                    v.resize(n);
                    for (size_t i = 0; i < n; i++) v[i] = (char)((bits[i >> 6] >> (i & 63)) & 1);
                    live.store(true, std::memory_order_release);
                }
            }
            return v;
        }
        void drop() const
        {
            if (bits.empty()) return;
            std::lock_guard<std::mutex> lk(mx);
            live.store(false, std::memory_order_release);
            std::vector<char>().swap(v);
        }
        void pack()
        {
            if (!bits.empty()) return;
            for (char c : v) if (c != 0 && c != 1) return;
            bits.assign((n + 63) / 64, 0);
            for (size_t i = 0; i < n; i++) if (v[i]) bits[i >> 6] |= (uint64_t)1 << (i & 63);
            drop();
        }
    };
    std::shared_ptr<Block> p_;
    static const std::vector<char> &none() { static const std::vector<char> e; return e; }
public:
    SharedMask() = default;
    SharedMask &operator=(std::vector<char> v)
    {
        if (v.empty()) p_.reset();
        else p_ = std::make_shared<Block>(std::move(v));
        return *this;
    }
    const std::vector<char> &get() const { return p_ ? p_->get() : none(); }
    operator const std::vector<char> &() const { return get(); }
    bool empty() const { return !p_; }
    size_t size() const { return p_ ? p_->n : 0; }
    char operator[](size_t i) const { return p_->get()[i]; }
    const char *data() const { return get().data(); }
    std::vector<char>::const_iterator begin() const { return get().begin(); }
    std::vector<char>::const_iterator end() const { return get().end(); }
    std::vector<char> &mut()
    {
        if (!p_ || p_.use_count() > 1 || !p_->bits.empty()) p_ = std::make_shared<Block>(get());
        return p_->v;
    }
    bool same_block(const SharedMask &o) const { return p_ == o.p_; }
    void share_if_same(const SharedMask &o) { if (p_ && o.p_ && p_ != o.p_ && get() == o.get()) p_ = o.p_; }
    void pack() { if (p_) p_->pack(); }
    void drop() const { if (p_) p_->drop(); }
};

// Nodes are renumbered along a space-filling curve (deck_pos gives the place in the deck) and the elements
// follow them, so a contiguous range of nodes is a compact piece of the part.
// The unknowns q are the 3 displacements of every node that is not a rigid body slave ("q-nodes"; a rigid
// body's reference and rotation node are q-nodes). u = T q gives all nodes: a slave moves as
// u = u_ref + theta x r. Fixed dofs stay in q with an identity row. A node no element uses is fixed.
struct Model {
    int n_nodes = 0, n_elems = 0, nq_nodes = 0;
    int npe = 10;                  // nodes per element: 10, or 4 for the coarse space of the p-multigrid
    std::vector<int64_t> nid;      // node -> id in the deck
    NoInitVec<int> deck_pos;       // node -> position in the deck's *NODE order
    NoInitVec<int> elem_order;     // solver element -> position in the deck's *ELEMENT order (for warm reuse)
    NoInitVec<int> ix;             // id in the deck -> node, -1 when absent
    Vec X;                         // 3 per node
    NoInitVec<int> tets;           // npe nodes per element (0-based)
    double E = 0, nu = 0, lam = 0, mu = 0;
    // A node of a rigid body: u = u_ref + theta x r. A solve with large deflection turns r with the body
    // (NlSolidProblem::set_levers); what is built from a Model outside of one sees the undeformed r.
    struct Slave { int ref_q, rot_q, node; mutable double r[3]; };
    std::vector<int> qn;           // node -> q-node, -1 for a slave
    std::vector<int> slave_of;     // node -> index in slaves, -1 otherwise
    std::vector<Slave> slaves;
    std::vector<int> keep;         // q-node -> node
    std::vector<char> is_rot;      // q-node is the rotation node of a rigid body
    std::vector<char> fixed;       // per q dof
    struct PilotEq { int q_dof; std::vector<std::pair<int, double>> terms; }; // eliminated zero-stiffness pilot dof
    std::vector<PilotEq> pilot_eq; // reverse order recovers pilot displacements in expand()
    std::vector<PilotEq> pilot_lock; // eliminated pilot dofs that some step fixes (a locked bolt)
    std::vector<char> unused_q;    // per q-node: 1 if unused by elements/rigid bodies (empty when none unused)
    std::vector<char> bc_fixed;    // *BOUNDARY-only fixed dofs (populated only when !unused_q.empty(), for warm reuse)
    std::vector<std::vector<std::pair<int, double>>> C; // *EQUATION rows on q, fixed dofs dropped
    std::vector<std::vector<std::pair<int, double>>> C_bc; // the dropped terms of the same rows (prescribed displacements)
    // *EQUATION rows with nodes no element uses: the force of the row is the sum of `from` times the forces there, `to` takes it
    struct RowForce { std::vector<std::pair<int, double>> from, to; };
    std::vector<RowForce> row_forces;
    std::vector<std::vector<std::pair<int, double>>> step_rows(int step) const; // C and the pilots this step locks
    std::vector<Vec> F;            // load on q, one per step
    ElemJacobians jinv;            // per element 36 values (see tet10_kernel.h)
    NoInitVec<double> wdet;        // per element 4
    Vec stiff;                     // stiffness factor per element, already in wdet (series.cpp); empty: 1 everywhere
    // Multi-material, non-zero BC, *DLOAD and nonlinear step metadata (empty/default on linear single-material fast path)
    struct MatProps {
        std::string name;
        // The stress law beyond the solid kernels, which then keep a simple law of the same initial stiffness (nl_law.hpp)
        enum Law { KERNEL, RUBBER, PLASTIC, ELASTIC };
        int law = KERNEL;
        bool one_pressure = false;                            // RUBBER: nearly incompressible, the pressure is a field of its own
        int hyper_law = Deck::Material::NEO_HOOKE;
        Vec hyp, hyp_D;
        int hardening = Deck::Material::ISOTROPIC;
        std::vector<Deck::Material::Curve> curve, cyclic;
        bool is_hyperelastic = false;
        bool has_plastic = false;
        bool has_density = false;
        double E = 0, nu = 0, lam = 0, mu = 0;
        int elastic_type = 0;
        std::vector<Deck::Material::ElasticRow> elastic;      // not isotropic or by temperature (elastic.hpp), else empty
        double density = 0;
        double damp_alpha = 0, damp_beta = 0;
        double C10 = 0, D1 = 0;
        std::vector<std::pair<double, double>> plastic;
        bool has_conductivity = false;
        bool cond_ortho = false;
        std::vector<Deck::Material::CondRow> conductivity;
        bool has_specific_heat = false;
        std::vector<std::pair<double, double>> specific_heat; // (cp, temp)
        bool has_expansion = false;
        int exp_type = 0;                                     // 0 ISO, 1 ORTHO, 2 ANISO
        double exp_zero = 0.0;
        std::vector<Deck::Material::ExpRow> expansion;        // fastsolve order xx yy zz xy yz zx
        void eval_alpha(double T, double a[6]) const {
            if (expansion.empty()) { for (int c = 0; c < 6; c++) a[c] = 0.0; return; }
            if (expansion.size() == 1 || T <= expansion.front().temp) { for (int c = 0; c < 6; c++) a[c] = expansion.front().a[c]; return; }
            if (T >= expansion.back().temp) { for (int c = 0; c < 6; c++) a[c] = expansion.back().a[c]; return; }
            for (size_t i = 0; i + 1 < expansion.size(); i++) {
                if (T <= expansion[i + 1].temp) {
                    const double dt = expansion[i + 1].temp - expansion[i].temp;
                    if (dt <= 0.0) { for (int c = 0; c < 6; c++) a[c] = expansion[i + 1].a[c]; return; }
                    const double r = (T - expansion[i].temp) / dt;
                    for (int c = 0; c < 6; c++) a[c] = expansion[i].a[c] + r * (expansion[i + 1].a[c] - expansion[i].a[c]);
                    return;
                }
            }
            for (int c = 0; c < 6; c++) a[c] = expansion.back().a[c];
        }
        // Thermal strain from T0 to T (ccx materialdata_me): alpha(T) (T - ZERO) - alpha(T0) (T0 - ZERO)
        void eval_eth(double T, double T0, double eth[6]) const {
            if (!has_expansion) { for (int c = 0; c < 6; c++) eth[c] = 0.0; return; }
            double a1[6], a0[6];
            eval_alpha(T, a1);
            eval_alpha(T0, a0);
            for (int c = 0; c < 6; c++) eth[c] = a1[c] * (T - exp_zero) - a0[c] * (T0 - exp_zero);
        }
        bool has_temp_cond() const { return conductivity.size() > 1; }
        bool has_temp_cp() const { return specific_heat.size() > 1; }
        void eval_k(double T, double k_out[3], double dk_dT[3]) const {
            if (conductivity.empty()) { k_out[0] = k_out[1] = k_out[2] = 0.0; dk_dT[0] = dk_dT[1] = dk_dT[2] = 0.0; return; }
            if (conductivity.size() == 1 || T <= conductivity.front().temp) {
                for (int c = 0; c < 3; c++) { k_out[c] = conductivity.front().k[c]; dk_dT[c] = 0.0; }
                return;
            }
            if (T >= conductivity.back().temp) {
                for (int c = 0; c < 3; c++) { k_out[c] = conductivity.back().k[c]; dk_dT[c] = 0.0; }
                return;
            }
            for (size_t i = 0; i + 1 < conductivity.size(); i++) {
                if (T <= conductivity[i + 1].temp) {
                    const double dt = conductivity[i + 1].temp - conductivity[i].temp;
                    if (dt <= 0.0) {
                        for (int c = 0; c < 3; c++) { k_out[c] = conductivity[i + 1].k[c]; dk_dT[c] = 0.0; }
                        return;
                    }
                    for (int c = 0; c < 3; c++) {
                        const double dk = (conductivity[i + 1].k[c] - conductivity[i].k[c]) / dt;
                        k_out[c] = conductivity[i].k[c] + (T - conductivity[i].temp) * dk;
                        dk_dT[c] = dk;
                    }
                    return;
                }
            }
            for (int c = 0; c < 3; c++) { k_out[c] = conductivity.back().k[c]; dk_dT[c] = 0.0; }
        }
        void eval_cp(double T, double &cp_out, double &dcp_dT) const {
            if (specific_heat.empty()) { cp_out = 0.0; dcp_dT = 0.0; return; }
            if (specific_heat.size() == 1 || T <= specific_heat.front().second) {
                cp_out = specific_heat.front().first; dcp_dT = 0.0; return;
            }
            if (T >= specific_heat.back().second) {
                cp_out = specific_heat.back().first; dcp_dT = 0.0; return;
            }
            for (size_t i = 0; i + 1 < specific_heat.size(); i++) {
                if (T <= specific_heat[i + 1].second) {
                    const double dt = specific_heat[i + 1].second - specific_heat[i].second;
                    if (dt <= 0.0) { cp_out = specific_heat[i + 1].first; dcp_dT = 0.0; return; }
                    dcp_dT = (specific_heat[i + 1].first - specific_heat[i].first) / dt;
                    cp_out = specific_heat[i].first + (T - specific_heat[i].second) * dcp_dT;
                    return;
                }
            }
            cp_out = specific_heat.back().first; dcp_dT = 0.0;
        }
    };
    struct Amplitude {
        std::string name;
        bool total_time = false;
        std::vector<std::pair<double, double>> pts;
        double eval(double t_step, double t_total_prev) const {
            if (pts.empty()) return 1.0;
            const double t = total_time ? (t_total_prev + t_step) : t_step;
            if (t <= pts.front().first) return pts.front().second;
            if (t >= pts.back().first) return pts.back().second;
            for (size_t i = 0; i + 1 < pts.size(); i++) {
                if (t <= pts[i + 1].first) {
                    const double dt = pts[i + 1].first - pts[i].first;
                    if (dt <= 0.0) return pts[i + 1].second;
                    return pts[i].second + ((t - pts[i].first) / dt) * (pts[i + 1].second - pts[i].second);
                }
            }
            return pts.back().second;
        }
    };
    struct FaceLoad { int elem; int face; double p; int amp = -1; }; // elem in solver order, face in 0..3 (P1..P4)
    // Body force per unit reference volume: the vector b, or with rot >= 0 (CENTRIF) b[0] = density x angular speed^2
    // times the arm from the axis rot_axes[rot]. key: the load (type, target, direction) it comes from, -1 if none
    struct GravLoad { int elem; double b[3]; int amp = -1; int key = -1; int rot = -1; };
    struct RotAxis { double org[3], dir[3]; };
    std::vector<RotAxis> rot_axes;
    struct SurfFace { int elem = -1; int face = 0; int nd[6] = {-1, -1, -1, -1, -1, -1}; };
    struct Surface {
        std::string name;
        bool is_node = false;
        std::vector<SurfFace> faces;      // non-empty when !is_node
        std::vector<int> nodes;           // sorted deduplicated solver node indices
        std::vector<double> node_weights; // parallel to nodes when explicit weights provided; <= 0 means auto
    };
    struct TiePair {
        int slave = -1;
        int master[6] = {-1, -1, -1, -1, -1, -1};
        double w[6] = {0, 0, 0, 0, 0, 0};
        uint8_t eq = 0; // bit d: dof d of the slave is the first term of an *EQUATION
        bool back = false; // the other way round: a node of the master face follows the slave face, in steps whose supports hold that
    };
    struct ContactPair {
        int slave_surf = -1;
        int master_surf = -1;
        Deck::PressureOverclosure po_type = Deck::PressureOverclosure::Hard;
        double k_lin = 0.0;
        double sigma_inf = 0.0;
        double c0_lin = 0.0;
        double c0_exp = 0.0;
        double p0_exp = 0.0;
        bool surface_to_surface = false;
        bool small_sliding = false;
        bool has_friction = false;
        double mu_fric = 0.0;
        double k_tan = 0.0;
        bool has_gap_conductance = false;
        std::vector<Deck::SurfaceInteraction::GapCondRow> gap_conductance;
    };
    struct Spring {
        Deck::SpringType type = Deck::SpringType::Spring1;
        int n1 = -1, n2 = -1;      // solver node indices (n2 = -1 for SPRING1)
        int d1 = 0, d2 = 0;        // 0-based global DOF (0..2) for SPRING1/SPRING2
        bool nonlinear = false;
        double k = 0.0;            // linear stiffness (or k(0+) for non-NLGEOM nonlinear spring)
        std::vector<std::pair<double, double>> table; // sorted by elongation: (delta, force)
        std::string set;           // ELSET of its *SPRING card
        double along[3] = {0.0, 0.0, 0.0}; // SPRINGA: a direction that never turns; 0, 0, 0: the line from n1 to n2
        bool kept() const { return along[0] != 0.0 || along[1] != 0.0 || along[2] != 0.0; }
    };
    struct StepData {
        bool nlgeom = false;
        bool dynamic = false;          // *DYNAMIC: implicit integration over time (nl_dynamic.hpp)
        std::vector<double> out_times; // its result times, from the start of the step; empty: every out_freq-th increment
        int out_freq = 1;
        bool perturbation = false;
        bool direct = false;
        bool is_frequency = false;
        int freq_nev = 0;
        double freq_fmin = 0.0, freq_fmax = 0.0;
        bool freq_storage = false;
        bool is_buckle = false;
        int buckle_nev = 0;
        double buckle_acc = 0.0;
        int max_inc = 100;
        double t0 = 0.0;           // cumulative total time before this step
        double dt0 = 1.0, t_end = 1.0, dt_min = 1e-5, dt_max = 1.0;
        bool has_step_bc = false;
        SharedMask fixed;          // populated when step changes fixed DOFs; else use Model::fixed
        Vec u_bc;                  // target prescribed displacement on q (empty if all zero)
        std::vector<int> u_bc_amp; // amplitude index per q dof (-1 = default linear ramp; empty when none)
        std::vector<std::pair<int, Vec>> amp_cloads; // (amplitude index, force vector on q) for *CLOAD, AMPLITUDE=
        std::vector<char> cload_has_amp;             // per q dof: 1 if driven by an amplitude *CLOAD in this step
        struct SlaveLoad { int slave, dof; double v; int amp; }; // global axes; amplitude -1: none
        std::vector<SlaveLoad> slave_loads;          // *CLOAD on nodes of rigid bodies that turn: the lever changes, so not in F
        std::vector<FaceLoad> face_loads;
        std::vector<GravLoad> grav_loads;
        Vec T;                     // nodal temperature at the end of the step, n_nodes (empty when no step has *TEMPERATURE)
        // Inherent (non-thermal) eigenstrain targets per element, fastsolve order xx yy zz xy yz zx, tensor shear.
        // elem is the solver element index (elem_order maps it to the deck *ELEMENT position). The value holds into
        // later steps. ramp: reach it linearly over the step; else it applies at the step start.
        struct ElemEigen { int elem = -1; double e[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; bool ramp = true; };
        std::vector<ElemEigen> elem_eigen;
        // *INHERENT STRAIN, OP=NEW: every element's target goes back to zero before elem_eigen is applied (the
        // reset follows elem_eigen_reset_ramp: ramped over the step, or at the step start).
        bool elem_eigen_reset = false;
        bool elem_eigen_reset_ramp = true;
        // *MODEL CHANGE, TYPE=ELEMENT. elem_active is the per-element mask in force during this step (solver
        // order; empty = every element active). A removed element adds no stiffness, internal force or load and
        // keeps its stress from the step it was removed in. hold marks the q dofs that only removed elements use
        // and no *BOUNDARY fixes: like ccx they stay at their displacement from the end of the previous step
        // (they are also set in fixed). added_* list the elements switched back on at the start of this step.
        SharedMask elem_active;
        // *BOUNDARY, FIXED dofs are held the same way.
        SharedMask hold;
        std::vector<int> lock;     // Model::pilot_lock entries this step holds at their value from the step before
        std::vector<int> added_strain_free;
        std::vector<int> added_with_strain;
    };
    struct BodyFlux { int elem = -1; double q = 0.0; int amp = -1; };
    struct SurfFlux { int elem = -1; int face = 0; double q = 0.0; int amp = -1; };
    struct FilmBC { int elem = -1; int face = 0; double t_sink = 0.0; double h = 0.0; int amp = -1; int film_amp = -1; };
    struct RadBC { int elem = -1; int face = 0; double t_sink = 0.0; double eps = 0.0; int amp = -1; int rad_amp = -1; };
    struct CfluxLoad { int node = -1; double q = 0.0; int amp = -1; };
    struct ThermalStepData {
        bool steady_state = false;
        bool direct = false;
        int max_inc = 100;
        double t0 = 0.0;
        double dt0 = 1.0, t_end = 1.0, dt_min = 1e-5, dt_max = 1.0;
        double deltmx = 0.0;
        std::vector<double> out_times; // the result times, from the start of the step; empty: its end
        std::vector<char> fixed;     // size n_nodes: 1 if DOF 11 Dirichlet fixed or unused node
        Vec T_bc;                    // size n_nodes: target prescribed temperature
        std::vector<int> T_bc_amp;   // size n_nodes: amplitude index (-1 = default)
        std::vector<CfluxLoad> cflux;
        std::vector<BodyFlux> body_flux;
        std::vector<SurfFlux> surf_flux;
        std::vector<FilmBC> film;
        std::vector<RadBC> rad;
    };
    bool single_material = true;
    bool linear_mats = false; // several linear isotropic materials that the OpenCL operator tells apart: no need for the general solver
    bool has_nlgeom = false;
    bool has_nonzero_bc = false;
    bool has_step_bc = false;
    bool has_dload = false;
    bool has_plastic = false;
    bool has_hyperelastic = false;
    bool has_amplitude = false;
    bool has_tie = false;
    bool has_contact = false;
    bool has_transform = false;
    bool has_spring = false;
    bool has_perturbation = false;
    bool is_thermal = false;
    bool has_temperature = false;  // some structural step has *TEMPERATURE (StepData::T filled)
    bool has_eigenstrain = false;  // thermal strain (*EXPANSION + *TEMPERATURE) or StepData::elem_eigen in the NL solver
    bool has_init_temp = false;
    double abs_zero = 0.0;
    double stefan_boltzmann = 0.0;
    bool has_stefan_boltzmann = false;
    Vec T_init;                    // size n_nodes (thermal decks, and structural decks with *TEMPERATURE)
    std::vector<ThermalStepData> thermal_steps;
    bool has_frequency = false;
    bool has_buckle = false;
    bool has_dynamic = false;
    NodeAxes node_Q;               // of the q-nodes, empty when !has_transform
    // A node held along one or two axes of a *TRANSFORM system, on the linear path: the vectors stay Cartesian and the
    // motion along the held axes is projected out, u = P u with P = I - sum e e' (Model::fixed is 0 there).
    struct Slip {
        int q;           // q-node
        double P[6];     // 00 11 22 01 02 12
        double Q[9];     // the axes, as node_Q
        uint8_t fix;     // bit i: axis i is held
        template <class T> void project(T *v) const
        {
            const double a = v[0], b = v[1], c = v[2];
            v[0] = (T)(P[0] * a + P[3] * b + P[4] * c);
            v[1] = (T)(P[3] * a + P[1] * b + P[5] * c);
            v[2] = (T)(P[4] * a + P[5] * b + P[2] * c);
        }
    };
    std::vector<Slip> slip;
    std::vector<Vec> base; // per step: the displacement on q the supports impose (prescribed values, a rigid body motion elsewhere), already taken off F; solve adds it
    // A step whose supports move against each other solves for a correction x of base with K x = f - K jump. That correction can
    // hold far more energy than the body does, so CG measures its error against |jump + x|^2 = jump'K jump + 2 f'x - x'K x.
    struct Lift { double jj = -1; Vec f; }; // jump'K jump (< 0: no such step) and the load f (empty: none)
    std::vector<Lift> lift;
    void slip_project(double *q) const { for (const Slip &s : slip) s.project(q + 3 * (size_t)s.q); }
    bool has_model_change = false; // some step has a *MODEL CHANGE mask (StepData::elem_active)
    std::vector<MatProps> materials;
    std::vector<Amplitude> amplitudes;
    std::vector<Surface> surfaces;
    std::vector<TiePair> ties;
    std::vector<int> untied; // slave nodes of a *TIE with no master face within its POSITION TOLERANCE
    std::vector<ContactPair> contacts;
    std::vector<Spring> springs;
    NoInitVec<int> elem_mat;       // solver elem -> material index (empty when single_material)
    std::vector<Deck::Orientation> orientations;
    // Of a model with *PLASTIC, for the largest values at Gauss points of each body (a *SOLID SECTION, named by its set):
    std::vector<std::string> bodies;
    std::vector<int> elem_body;    // empty with one body
    std::vector<int64_t> elem_id;  // solver elem -> number in the deck
    std::vector<int> elem_orient;  // solver elem -> orientation, -1 none (empty without *SOLID SECTION, ORIENTATION)
    bool has_aniso = false;        // some element has an orthotropic or temperature-dependent *ELASTIC (nl_aniso.hpp)
    bool has_law = false;          // some element has a MatProps::law
    bool has_spin_large = false;   // some step has *DLOAD, CENTRIF with large deflection
    std::vector<StepData> step_data;
    std::vector<std::string> input_files; // files build_model read: *INHERENT STRAIN / *TEMPERATURE FILE= (--batch reuse)
    inline void elem_lame(int e, double &elam, double &emu) const {
        if (single_material) { elam = lam; emu = mu; }
        else { const auto &mp = materials[elem_mat[e]]; elam = mp.lam; emu = mp.mu; }
    }
    inline double elem_rho(int e) const {
        return single_material ? materials[0].density : materials[elem_mat[e]].density;
    }
    bool needs_general_solver() const { return has_dload || needs_general_beyond_dload(); }
    bool needs_general_beyond_dload() const {
        return (!single_material && !(linear_mats && !has_frequency && !has_buckle && !is_thermal)) || needs_general_beyond_materials();
    }
    bool needs_general_beyond_materials() const { // and beyond *DLOAD
        return has_nlgeom || has_nonzero_bc || has_step_bc || has_hyperelastic || has_plastic || has_amplitude || has_tie || has_contact || has_transform || has_spring || has_perturbation || has_eigenstrain || has_model_change || has_aniso || has_law || has_dynamic;
    }
    int nq() const { return 3 * nq_nodes; }
    int n_free() const;
    int n_free_thermal() const {
        if (!is_thermal) return 0;
        if (thermal_steps.empty()) return n_nodes;
        int c = 0;
        for (char f : thermal_steps[0].fixed) c += !f;
        return c;
    }
    void expand(const Vec &q, Vec &u) const;   // u = T q   (3 n_nodes)
    void restrict(const Vec &u, Vec &q) const; // q = T' u
    // Nodal forces (global axes): the nodes of a rigid body act on its reference node, and with their levers of now on its
    // rotation node, where a support holds it; so do those of equations on nodes no element uses. Their own forces stay.
    void gather_bodies(Vec &F) const;
    Vec rigid_modes() const;                   // 6 rigid body modes on q, row-major (3 nq_nodes) x 6, zero on fixed dofs
};
Model build_model(const Deck &d, const Model *like = nullptr); // like: take that model's node order (--warm-deck, same mesh)
Csr assemble_tet10(const Model &m);                      // T' K T with the fixed dofs as identity rows (scaled)
void dead_loads(const Model &m, const Model::StepData &sd, Vec &f); // the *DLOAD loads of a step on the undeformed shape, 3 per node
void tet10_diag(const Model &m, Vec &d);                 // diagonal of T' K T (fixed dofs included, not replaced)
void nodal_stress(const Model &m, const Vec &u, Vec &S); // ccx's C3D10 rule; 6 per node: xx yy zz xy yz zx
// The same and the nodal forces K u of all steps in one pass; S, F: one per step, null where not wanted
void nodal_fields(const Model &m, const std::vector<const Vec *> &U, const std::vector<Vec *> &S, const std::vector<Vec *> &F);
// The same rule for a stress of any kind: at(e, ji, gp) gives it at the four Gauss points (24) of element e, ji its inverse Jacobians.
void nodal_stress(const Model &m, const std::function<void(int, const double *, double *)> &at, Vec &S);
double mises(const double *s);

// The tet4 space under the tet10 space: corner nodes only, a mid-side node is the mean of its two corners.
struct Coarse {
    Model mc;                      // npe = 4; its nodes are the corner nodes and the rigid bodies' two nodes
    NoInitVec<int> c1, c2;         // fine q-node -> coarse nodes: copy of c1 (c2 = -1), mean of c1 and c2, nothing (c1 = -1)
    std::vector<int> rptr;
    NoInitVec<int> rcol;           // coarse node -> fine q-nodes that read it
    NoInitVec<double> rw;          //                and their weights (1 or 0.5)
    Vec fine_Q;                    // the axes of fine Model::node_Q that are not the global ones, 9 per such node
    NoInitVec<int> fine_Q_at;      // fine q-node -> its place in fine_Q, -1: global axes; empty without a fine Model::has_transform
    mutable Vec uc;                // work: 3 per coarse node
    void prolong(const Vec &qc, Vec &qf) const;    // qf = P qc
    void prolong_add(const Vec &qc, const std::vector<int> &fix_dofs, Vec &z) const; // z += mask(P qc) in place
    void restrict_to(const Vec &rf, Vec &qc) const; // qc = P' rf
    void restrict_to_f(const float *rf, Vec &qc) const; // qc = P' rf (float32 fine residual)
};
Coarse build_coarse(const Model &m);
Csr assemble_coarse(const Model &m, const Coarse &c);    // sum over elements of P_e' K_e P_e, constraints as on the fine level
Bsr3 assemble_coarse_bsr(const Model &m, const Coarse &c); // direct 3x3 float32 BSR3 tet4 assembly for FastGeo (skips scalar CSR)

// ---------------------------------------------------------------- solvers
// Exported view of a two- or three-level tet4 AMG hierarchy so the OpenCL host can run the entire V-cycle
// (tet4 BSR32 + optional Level 1 CSR32 + optional coarsest dense inverse) on the device with zero host syncs.
struct OclTet4Level {
    int n = 0, nb = 0, nc = 0; // fine tet4 rows (3*nb), 3x3 block rows, coarsest rows
    const std::ptrdiff_t *bptr = nullptr; // [nb+1]
    const int *bcol = nullptr;            // [bptr[nb]]
    const float *bval = nullptr;          // [9 * bptr[nb]]
    const double *dinv = nullptr;         // [n]
    int degree = 0;
    const double *al = nullptr, *be = nullptr; // [degree]
    const std::ptrdiff_t *rptr = nullptr, *pptr = nullptr; // R0 [n1+1], P0 [n+1]
    const int *rcol = nullptr, *pcol = nullptr;
    const float *rval = nullptr, *pval = nullptr;
    // Optional Level 1 (when 3-level tet4 AMG: L0 -> L1 -> coarsest L2)
    bool has_l1 = false;
    int n1 = 0, deg1 = 0;
    const std::ptrdiff_t *a1ptr = nullptr, *r1ptr = nullptr, *p1ptr = nullptr;
    const int *a1col = nullptr, *r1col = nullptr, *p1col = nullptr;
    const float *a1val = nullptr, *r1val = nullptr, *p1val = nullptr;
    const double *dinv1 = nullptr, *al1 = nullptr, *be1 = nullptr;
    // Optional coarsest explicit dense inverse (nc x nc symmetric float32); if non-null, GPU runs coarsest on device!
    const float *dense_inv = nullptr;
    // Optional 3x3 block Cholesky factors of tet4 diagonal blocks (6 floats per block node)
    const float *L_tri = nullptr, *Li_tri = nullptr;
    bool rp_scaled_b3 = false;
    // Set while the levels below the first are still being built: waits for them and fills in the fields from nc on.
    // false: they could not be built.
    std::function<bool(OclTet4Level &)> finish;
};

// true around a Pmg build whose hierarchy is never refreshed nor exported (a single run): it drops its build-only arrays
// before the fine smoother is built (Amg::release_build), and the smoother frees the operator's 3x3 block diagonal
void set_pmg_single_use(bool on);
bool pmg_single_use();
// For a hierarchy built from blocks: unsmoothed aggregation from umin rows on, smoothed below; degree of the smoother on
// the matrix, 0: the default.
struct AmgSetup {
    double umin = 20000;
    int degree = 0;
    int dense_max = 100;    // up to how many rows the coarsest matrix is inverted as a dense one
    bool long_rule = false; // a long part gets few, smoothed aggregates
    bool long_grows = false; // and more of them on a finer mesh
    bool device_rows = false; // the host runs the cycle, but its first level goes to an OpenCL device as well (a buckling preload)
    bool or_default = false; // where this setup gives too many coarse rows: the default one on the same matrix
};
// The hierarchy of a FastGeo multigrid as it lies in memory, for a device that runs the cycle itself (ocl/ocl_nl.cpp).
// Good until the next refresh.
struct AmgDeviceView {
    int nb = 0, nc = 0, aggs = 0, k = 0, degree = 0;   // block rows, rows of the coarsest matrix, aggregates, most rows of one, smoothing steps
    const std::ptrdiff_t *bptr = nullptr;              // 3 x 3 blocks by rows
    const int *bcol = nullptr;
    const float *bval = nullptr;
    const float *Li = nullptr;                         // [6 per block row] inverse Cholesky factor of the diagonal blocks, or
    const double *dinv = nullptr;                      // one over the diagonal
    const double *al = nullptr, *be = nullptr;         // Chebyshev coefficients
    const std::ptrdiff_t *pptr = nullptr, *tptr = nullptr; // the prolongator: blocks of a node, and of an aggregate
    const int32_t *agg = nullptr, *tnode = nullptr, *tblk = nullptr, *base = nullptr, *nk = nullptr;
    const float *pval = nullptr;
    const float *dense = nullptr;                      // inverse of the coarsest matrix, or null: Amg::solve_coarsest
};
struct Amg : LinOp { // one V cycle of smoothed aggregation as a preconditioner
    struct Impl;
    std::unique_ptr<Impl> p;
    int n = 0;
    bool too_many = false; // not ok(): the aggregates made too many coarse rows, which other values do not change
    // B: near-nullspace, row-major n x ncols. singular: the matrix keeps a nullspace (no direct coarse solve).
    // Xn: 3 coordinates per node (A.n / 3 nodes, 3 dofs each) for the geometric aggregation hierarchy (FS_GEO).
    // on_coarse: optional work to run on the caller's thread while the coarsest factor runs on a helper thread.
    Amg(const Csr &A, const Vec &B, int ncols, bool singular, const Vec *Xn = nullptr, std::function<void(const OclTet4Level *)> on_coarse = nullptr, bool long_rule = false);
    Amg(Bsr3 &&A, const Vec &B, int ncols, bool singular, const Vec *Xn = nullptr, std::function<void(const OclTet4Level *)> on_coarse = nullptr, AmgSetup setup = {});
    ~Amg();
    int size() const override { return n; }
    void apply(const Vec &r, Vec &z) const override;
    void apply_block(int nv, const Vec *R, Vec *Z) const;
    bool refresh(const Csr &A, std::function<void(const OclTet4Level *)> on_coarse = nullptr); // new values on the same pattern, hierarchy and symbolic factor kept (warm mode 2); false: build a new one
    bool refresh_bsr(Bsr3 &&A, std::function<void(const OclTet4Level *)> on_coarse = nullptr);
    bool reshape_bsr(Bsr3 &&A, const Vec &B); // refresh_bsr with the rigid modes B of a deformed shape on the same aggregates; false: build a new one
    bool is_bsr() const;
    size_t release_build(); // single cold solve: free the arrays only the build, a refresh and export_ocl read; bytes freed
    void safe_smoother(); // after a V-cycle that was indefinite: twice the eigenvalue found, until the next refresh
    bool ok() const;
    size_t nnz() const;
    bool export_ocl(OclTet4Level &out) const;
    bool device_view(AmgDeviceView &v) const; // false: another kind of hierarchy, or its matrix is given back
    void solve_coarsest(const float *rhs, float *sol) const;
    void solve_coarsest_block(int nv, const float *rhs, float *sol) const; // FastGeo: columns one after the other
    std::string info() const;
    size_t bytes() const;
};

// The aggregation walks the matrix rows in order and its quality depends on that order, so the AMG gets the
// matrix renumbered node by node: tet10 corner nodes before mid-side nodes, tet4 nodes in deck order
// (FS_AMG_ORDER = solver | deck | corners overrides the choice).
struct OrderedAmg : LinOp {
    std::vector<int> perm;         // place in the AMG's order -> q-node
    std::unique_ptr<Amg> amg;
    std::string order;
    mutable Vec rp, zp;
    mutable std::vector<Vec> rp_b, zp_b;
    bool ident = false;            // perm is the identity: the AMG works on the caller's matrix and vectors
    OrderedAmg(const Csr &A, const Model &m, bool singular, std::function<void(const OclTet4Level *)> on_coarse = nullptr, bool long_rule = false);
    OrderedAmg(Bsr3 &&A, const Model &m, bool singular, std::function<void(const OclTet4Level *)> on_coarse = nullptr, AmgSetup setup = {});
    int size() const override { return amg->n; }
    void apply(const Vec &r, Vec &z) const override;
    void apply_block(int nv, const Vec *R, Vec *Z) const;
    bool refresh(const Csr &A, std::function<void(const OclTet4Level *)> on_coarse = nullptr);
    bool refresh_bsr(Bsr3 &&A, std::function<void(const OclTet4Level *)> on_coarse = nullptr);
    bool reshape_bsr(Bsr3 &&A, const Model &m); // the same with the rigid modes of m as it is now
    bool is_bsr() const { return ident && amg && amg->is_bsr(); }
    size_t release_build() { return amg ? amg->release_build() : 0; }
    bool ok() const { return amg && amg->ok(); }
    std::string info() const { return "AMG row order: " + order + "\n" + amg->info(); }
};

struct MfOp : LinOp { // matrix-free T' K T on q, fixed dofs as identity rows scaled by the mean diagonal
    const Model &m;
    NoInitVec<double> fm, diag;    // 1 on free dofs, 0 on fixed; scalar diag
    NoInitVec<double> diag3;       // 6-per-qnode sym 3x3 block diag [00,11,22,01,02,12]
    double mean = 0;
    int nt = 1;                    // node ranges: one per thread at construction
    std::vector<int> nlo;          // range t = nodes nlo[t] .. nlo[t+1]
    std::vector<std::vector<int>> el_in, el_bd; // elements with all nodes in range t; elements that only touch it
    std::vector<int> slave_nodes;  // the rigid bodies' slave nodes
    std::vector<int> fix_dofs, rb_qnodes; // fixed q-dofs and rigid ref/rot q-nodes (for fused V-cycle)
    std::vector<char> is_rb_qnode;
    double dN4[120];
    mutable NoInitVec<double> u, f;
    explicit MfOp(const Model &m, const MfOp *like = nullptr);
    ~MfOp() override; // drops the packed geometry, fixed dofs and runs this operator keeps in pmg.cpp's maps
    MfOp(const MfOp &) = delete;
    MfOp &operator=(const MfOp &) = delete;
    int size() const override { return m.nq(); }
    void apply(const Vec &x, Vec &y) const override;
    void apply_block(int nv, const Vec *X, Vec *Y) const;
    void apply_impl(const Vec &x, Vec &y, double *out_dot) const;
    double apply_dot(const Vec &x, Vec &y) const { double d = 0; apply_impl(x, y, &d); return d; }
    bool estimate_lmax_f8(const float *dinv32, const double *diag_in, const float *dinv3, const double *diag3_in, int lz, double &lam_out) const;
    bool apply_pre1_f8(const Vec &r, const float *dinv32, const float *dinv3, double w1, float *resf, Vec &rb_tmp) const;
    bool apply_post1_f8(const Vec &r, const float *dinv32, const float *dinv3, double w1, const Coarse *co, const Vec *ec, Vec &z, Vec &rb_tmp, double *out_rz = nullptr) const;
};
void set_mfop_skip_pack(bool on); // true when the OpenCL backend runs the fine operator on the device
bool mfop_skip_pack();
bool geo_three_on_blocks(); // such a hierarchy is built from the 3x3 blocks (OpenCL device), not from the scalar matrix
bool geo_three_levels(int n, bool singular); // three levels for a tet4 matrix of n rows (amg.cpp)
// set_mfop_compact(true) around an MfOp's construction: its direct float64 apply computes the element geometry from the
// node coordinates; mfop_release_geometry(A) then says whether A (and so the solve) no longer reads Model::jinv / wdet,
// which the caller may then free
void set_mfop_compact(bool on);
bool mfop_release_geometry(const MfOp &A);
// Warm design A after its solve, when B builds its own fine smoother (every warm mode but 1): A's operator keeps only
// its diagonal and thread ranges (B's operator copies them), A's Pmg only its tet4 map, hierarchy and lmax
void mfop_release_apply(const MfOp &A);
struct Pmg;
void pmg_release_fine(Pmg &P);

// Nodes that follow others exactly (u = T q): the free unknowns a tied node moves with, w per direction. Such a node may
// stand in its own terms, with the directions that are not tied.
struct TieTerm { int q = -1; double w[3] = {0, 0, 0}; };
struct TiedNodes {
    std::vector<int> id;                      // node -> place in terms, -1 without a tie
    std::vector<std::vector<TieTerm>> terms;
};

// Exact solves on the nodes of nearly flat elements, around a V cycle V:
//   (I - S A) for each patch, V, the same patches backwards: symmetric, and positive definite whenever V is.
// Point smoothing leaves the modes that sit in one flat element (stiffness ~ 1 / thickness across it) and tet4 cannot
// carry them, so a dozen of such elements in a mesh of 23 000 double the iterations. Multiplicative Schwarz on
// subdomains: B. Smith, P. Bjorstad, W. Gropp, Domain Decomposition (Cambridge 1996), ch. 1. Only rows of A near the
// patches are used, from the element matrices.
struct BadElements {
    struct Patch {
        std::vector<int> nodes, els;  // mesh nodes; the elements that touch them
        std::vector<int> dof;         // free unknowns: those of the patch first (np of them), then their neighbours
        std::vector<int> at;          // their places in rows
        int np = 0;
        // In float, and still symmetric and positive definite whatever the rounding: A_pp^-1 is taken as G'G, and the
        // steps use nothing else of A_pp.
        std::vector<float> G, B;      // the inverse of the Cholesky factor of A_pp, its rows one after the other (1, 2, 3 ...
                                      // numbers); (dof.size() - np) x np by rows: A from the patch to its neighbours
        size_t keep = 0;              // where its part of Work::own starts
    };
    struct Work { std::vector<double> r0, r1, y, z, t, own; };
    std::vector<Patch> patches;       // the worst element first
    std::vector<int> rows;            // the unknowns any patch reads or writes
    int n_bad = 0;
    bool chosen = false;
    std::vector<int> tied;            // the tied nodes of the patches' elements, and what they follow
    std::vector<std::vector<TieTerm>> tied_terms;
    // By the shape of the elements, the worst first up to a share of the work of the V cycle. ties: eliminated nodes; the
    // nodes they follow take their places, and an element belongs to those too.
    void choose(const Model &m, const TiedNodes *ties = nullptr);
    // ke(e, K): element matrix 30 x 30 by rows, in mesh directions. diag3: the 3 x 3 node blocks of the operator
    // (00 11 22 01 12 02 per q-node) when it has more than the elements (contact, springs). A small share is added; with a
    // large one the node leaves its patch: what the spring holds at its other end is not known here.
    void build(const Model &m, const char *fixed, const std::function<void(int, double *)> &ke, const double *diag3);
    void clear() { std::vector<Patch>().swap(patches); std::vector<int>().swap(rows); tied.clear(); tied_terms.clear(); }
    bool empty() const { return rows.empty(); }
    // z = 0, the patches in order; r becomes r - A z until after() puts it back
    void before(Vec &r, Work &w) const;
    // z = V (r - A z0) comes in, the whole result goes out; returns what r'z of it has more than (r - A z0)'V(r - A z0)
    double after(Vec &r, Vec &z, Work &w) const;
};
void set_mfop_lowprec(bool on);   // true to run MfOp::apply with 8-wide float32 AVX2 kernel (for F32CG)

struct Pmg : LinOp { // p-multigrid V cycle: Chebyshev-Jacobi on tet10, AMG V cycle on the tet4 Galerkin operator
    const MfOp &A;
    Coarse co;
    std::unique_ptr<Csr> Kc;
    std::unique_ptr<OrderedAmg> amg;
    NoInitVec<double> dinv;
    NoInitVec<float> dinv32;
    NoInitVec<float> dinv3;        // optional 6-per-qnode sym 3x3 inverse block [00,11,22,01,02,12] (empty => scalar)
    double lmax = 0, lmin = 0;
    int degree = 3, coarse_cycles = 1;
    mutable Vec r_, d_, t_, rc_, ec_, e_;
    mutable NoInitVec<float> res_f_;
    mutable std::vector<Vec> rc_b_, ec_b_;
    BadElements bad;
    mutable std::vector<BadElements::Work> bad_w_;
    bool refreshed = false;        // warm mode 2: the hierarchy came from `from` and took this operator's values
    Pmg(const MfOp &A, bool singular, Pmg *from = nullptr, int keep = 0, double tol = 1e-6,
        std::function<void(const Coarse &, const OclTet4Level *)> on_t4 = nullptr); // from: design A's Pmg, gives up its tet4 map and hierarchy; keep bit 1: A's tet4 values and factor too, bit 2: A's lmax, bit 4: OCL device fine level
    int size() const override { return A.size(); }
    void apply(const Vec &r, Vec &z) const override;
    void apply_impl(const Vec &r, Vec &z, double *out_rz) const;
    void apply_block(int nv, const Vec *R, Vec *Z, double *out_rz = nullptr) const;
    void vcycle(const Vec &r, Vec &z, double *out_rz) const;   // without the patches of bad
    void vcycle_block(int nv, const Vec *R, Vec *Z, double *out_rz) const;
    double apply_dot(const Vec &r, Vec &z) const { double d = 0; apply_impl(r, z, &d); return d; }
    void cheb(const Vec &b, Vec &x, bool zero_start) const;
    std::string info() const;
};

struct CgResult { int iters = 0; double rel_res = 0; bool converged = false, quit = false, exact = false; double seen = -1; }; // quit: left, not finished; exact: rel_res is that of x itself, not the carried one; seen: that of x itself, worked out by the device after the last step (< 0: not)
CgResult pcg(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter);
// A for a stiffness that leaves all rigid body motions free: they are taken out of its products, and here of b (see pcg_err in solve.cpp)
std::unique_ptr<LinOp> without_rigid(const LinOp &A, const Model &m, Vec &b);

struct SolveOpts {
    std::string method = "amg"; double tol = 1e-8; int maxiter = 5000; bool verbose = false; int bench = 0;
    bool balance = false;       // the support forces are read: after the iteration the free dofs are left without a net force and moment
    bool free_geometry = false; // pmg: free Model::jinv / wdet and every build-only array of the preconditioner (main, single run)
};
struct SolveOut {
    std::vector<Vec> q;          // per step
    std::vector<int> iters;
    std::vector<double> rel_res;
    std::string equations;       // plain | projected | rigid-mode equations
    double t_operator = 0, t_precond = 0, t_cg = 0;
    double t_apply = 0, t_precond_apply = 0, t_region = 0; // --bench: seconds per operator apply, per preconditioner apply, per empty parallel region
    std::string precond_info;
};
// --warm-deck: what a solve leaves in memory for the solve of a second design on the same mesh
struct WarmKeep {
    std::unique_ptr<LinOp> A, M; // design A's operator and preconditioner (M refers to A and to A's Model: keep both alive)
    bool rigid_mode = false;
    bool filled = false;
    bool repeat = false; // set before solve(): the kept operator, preconditioner and the Model's geometry stay whole for solve_warm_step
    double drift = 0;    // solve_warm_step on moved nodes: mean relative change of the fine diagonal, summed since the coarse values were made
};
SolveOut solve(const Model &m, const SolveOpts &o, WarmKeep *keep = nullptr);
// Design B on A's mesh. FS_WARM_MODE (default 0 = auto; 1 when the method is not pmg) 1: A's whole preconditioner, B's fine operator, rhs and constraint data,
// CG from A's solution; 2: A's aggregates, prolongators and symbolic factor with B's coarse values, numeric factor,
// fine diagonal and lmax; 3: the preconditioner is rebuilt for B, CG from A's solution; 4: B's fine smoother (operator,
// diagonal) on A's lmax and A's whole tet4 hierarchy; 0: 2 when the mean relative change of the fine
// diagonal is at least FS_WARM_DTHR (0.04), else 4. FS_WARM_LMAX=1: modes 2 and 4 estimate lmax again. note: what was kept and rebuilt.
SolveOut solve_warm(const Model &mb, const SolveOpts &o, const WarmKeep &keep, const std::vector<Vec> &qa, std::string &note);
// One more design on the kept mesh, any number of times (a series): keep must come from solve() with keep.repeat set, and
// it holds this step's operator and preconditioner afterwards. q_prev: the start of each step (in), its solution (out).
// warm_mode 0: auto (2 when the mean relative change of the fine diagonal is at least FS_WARM_DTHR, 0.04, else 4);
// 2: kept hierarchy with this design's coarse values (falls back to 3 when the refresh fails); 3: a new preconditioner;
// 4: kept tet4 values and coarse factor, this design's fine smoother. fixed_cycles 0: converged to o.tol; > 0: exactly that
// many preconditioned CG iterations (one V cycle each), no convergence asked. keep_lmax: modes 2 and 4 keep the kept lmax.
// m may be the kept Model with other stiffness factors, or another Model of the same mesh with moved nodes (--serve): both must
// be alive during the call, m as long as keep. Then mode 2 always estimates lmax again. After an exception keep is of no more use.
SolveOut solve_warm_step(const Model &m, const SolveOpts &o, WarmKeep &keep, std::vector<Vec> &q_prev, int warm_mode, int fixed_cycles, bool keep_lmax, std::string *note = nullptr);

} // namespace fs
