// When to factor the fine tangent, and its use as a preconditioner (see nl_direct.hpp)
#include "nl_direct.hpp"
#include "nl_surface.hpp"
#include "memtrack.hpp"
#include "spin.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>

#include <Eigen/Dense>

namespace fs {
namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// What the factor does in the time of one multigrid iteration, per unknown (measured on parts of 140,000 unknowns with 24 and
// 142 Gflop): the operations of the factorization, and beside them its entries, and those of one solution
constexpr double FLOPS = 1.6e4, ENTRIES = 16, SOLUTION = 130;
constexpr double MATRIX = 10;        // iterations: assembling the matrix
constexpr double ORDER = 15;         // iterations: its pattern and the ordering, on parts of 98,000 to 190,000 unknowns
constexpr double MAX_BYTES = 6e9;    // the factor
constexpr double WORTH = 45;         // iterations: solves shorter than this are no reason to look at the size of the factor

constexpr int LOOK = 10;             // iterations before the rate of the residual counts
constexpr size_t LONG_ROW = 40;      // terms: longer rows meet in a dense system instead of springs in the matrix
constexpr double WEAK = 1e-3;        // of the diagonal: the springs under a body that neither supports nor ties hold
constexpr double AHEAD = 2.0;        // how far it counts: times the iterations done. A factor takes three times the memory

double cost(double flops, double entries, double n) { return MATRIX + (flops / FLOPS + entries / ENTRIES) / std::max(1.0, n); }

// Flops and entries of the largest fronts of a factorization, without an ordering: nested dissection of the mesh with planes, always
// through the median along the axis that cuts the fewest nodes (A. George, Nested dissection of a regular finite element
// mesh, SIAM J. Numer. Anal. 10 (1973) 345-363). Only a few levels, which hold most of the flops. Couplings that do not
// come from an element are left out. A real ordering has smaller separators: the fronts count 0.74 of their width, which
// brings the flops of four parts to between 0.4 and 1.0 of the true ones. The largest pieces come first, and flops and entries
// only grow: whoever asks may stop as soon as they are too many, and go on later.
class Fronts {
public:
    explicit Fronts(const Model &m) : m_(m), cut_((size_t)m.n_nodes, 0), right_((size_t)m.n_nodes, 0), seen_((size_t)m.n_nodes, 0) {}
    double flops = 0.0, entries = 0.0;
    // The next piece. false: there is none left
    bool next()
    {
        if (!begun_) {
            begun_ = true;
            Piece all;
            all.el.resize((size_t)m_.n_elems);
            all.nd.reserve((size_t)m_.n_nodes);
            for (int e = 0; e < m_.n_elems; e++) all.el[(size_t)e] = e;
            stamp_++;
            for (int v : m_.tets) if (first(v)) all.nd.push_back(v);
            add(std::move(all));
        }
        if (left_.empty()) return false;
        const Piece p = std::move(left_.front());
        left_.pop_front();
        split(p.nd, p.el, p.level);
        return true;
    }

private:
    static constexpr int LEVELS = 5;
    struct Piece { std::vector<int> nd, el; int level = 0; };
    const Model &m_;
    std::deque<Piece> left_;
    bool begun_ = false;
    std::vector<char> cut_, right_; // in a separator already; on the far side of the plane
    std::vector<int> seen_;
    std::vector<double> x_;
    int stamp_ = 0;

    void add(Piece &&p) { if (p.level < LEVELS && p.nd.size() >= 100) left_.push_back(std::move(p)); }
    bool first(int v) { return seen_[(size_t)v] != stamp_ && (seen_[(size_t)v] = stamp_, true); }

    // Sides of the median plane of one axis. fn(v): a node next to the far side, on the near one
    template <class F> bool plane(const std::vector<int> &nd, const std::vector<int> &el, int axis, F &&fn)
    {
        x_.clear();
        for (int v : nd) x_.push_back(m_.X[3 * (size_t)v + (size_t)axis]);
        std::nth_element(x_.begin(), x_.begin() + (std::ptrdiff_t)(x_.size() / 2), x_.end());
        const double mid = x_[x_.size() / 2];
        size_t far = 0;
        for (int v : nd) far += (size_t)(right_[(size_t)v] = m_.X[3 * (size_t)v + (size_t)axis] >= mid);
        if (far == nd.size()) return false; // half of the nodes or more in the lowest plane
        stamp_++;
        for (int e : el) {
            const int *c = &m_.tets[10 * (size_t)e];
            bool l = false, r = false;
            for (int a = 0; a < 10; a++)
                if (!cut_[(size_t)c[a]]) (right_[(size_t)c[a]] ? r : l) = true;
            if (!l || !r) continue;
            for (int a = 0; a < 10; a++)
                if (!cut_[(size_t)c[a]] && !right_[(size_t)c[a]] && first(c[a])) fn(c[a]);
        }
        return true;
    }

    void split(const std::vector<int> &nd, const std::vector<int> &el, int level)
    {
        double b = 0.0; // rows of the front below its own: separators around this piece
        stamp_++;
        for (int e : el)
            for (int a = 0; a < 10; a++) {
                const int v = m_.tets[10 * (size_t)e + (size_t)a];
                if (cut_[(size_t)v] && first(v)) b += 3.0;
            }
        size_t least = nd.size();
        int axis = -1;
        for (int k = 0; k < 3; k++) {
            size_t s = 0;
            if (plane(nd, el, k, [&](int) { s++; }) && s < least) { least = s; axis = k; }
        }
        if (axis < 0) return;
        std::vector<int> sep;
        Piece half[2];
        plane(nd, el, axis, [&](int v) { sep.push_back(v); });
        for (int v : sep) cut_[(size_t)v] = 1;
        for (int v : nd) if (!cut_[(size_t)v]) half[(int)right_[(size_t)v]].nd.push_back(v);
        for (int e : el)
            for (int a = 0; a < 10; a++) {
                const size_t v = (size_t)m_.tets[10 * (size_t)e + (size_t)a];
                if (!cut_[v]) { half[(int)right_[v]].el.push_back(e); break; }
            }
        const double s = 0.74 * 3.0 * (double)sep.size();
        b *= 0.74;
        flops += s * s * s / 3.0 + s * s * b + s * b * b;
        entries += 0.5 * s * s + s * b;
        for (Piece &h : half) { h.level = level + 1; add(std::move(h)); }
    }
};

} // namespace

struct NlDirect::Look : Fronts { using Fronts::Fronts; };
NlDirect::~NlDirect() = default;

// The rows of ptr and col grow by the nodes of a row that share no element
template <class V> static void row_springs(FineMatrix &A, NoInitVec<V> FineMatrix::*val, const EquationRows &C, bool values, std::vector<int> &left)
{
    left.clear();
    const int nn = A.n / 3;
    std::vector<std::vector<int>> more((size_t)nn);
    std::vector<int> nd, use;
    for (size_t i = 0; i < C.size(); i++) {
        if (C[i].empty()) continue;
        if (C[i].size() > LONG_ROW) { left.push_back((int)i); continue; }
        use.push_back((int)i);
        nd.clear();
        for (const auto &t : C[i]) nd.push_back(t.first / 3);
        std::sort(nd.begin(), nd.end());
        nd.erase(std::unique(nd.begin(), nd.end()), nd.end());
        for (int a : nd) for (int b : nd) if (a != b) more[(size_t)a].push_back(b);
    }
    // place of dof c in row r
    auto at = [&](int r, int c) {
        const int b0 = A.ptr[(size_t)(r / 3)], b1 = A.ptr[(size_t)(r / 3) + 1];
        const int *lo = A.col.data() + b0, *hi = A.col.data() + b1, *p = std::lower_bound(lo, hi, c / 3);
        return p != hi && *p == c / 3 ? 9 * (std::ptrdiff_t)b0 + 3 * (std::ptrdiff_t)(b1 - b0) * (r % 3) + 3 * (p - lo) + c % 3 : (std::ptrdiff_t)-1;
    };
    bool grows = false;
    for (int p = 0; p < nn; p++) {
        auto &v = more[(size_t)p];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        v.erase(std::remove_if(v.begin(), v.end(), [&](int q) { return at(3 * p, 3 * q) >= 0; }), v.end());
        grows = grows || !v.empty();
    }
    if (grows) {
        FineMatrix B;
        B.n = A.n;
        B.twice = A.twice;
        B.first = A.first;
        B.ptr.assign((size_t)nn + 1, 0);
        for (int p = 0; p < nn; p++) B.ptr[(size_t)p + 1] = B.ptr[(size_t)p] + A.ptr[(size_t)p + 1] - A.ptr[(size_t)p] + (int)more[(size_t)p].size();
        B.col.resize((size_t)B.ptr[(size_t)nn]);
        if (values) (B.*val).assign(9 * B.col.size(), V(0));
        for (int p = 0; p < nn; p++) {
            const int a0 = A.ptr[(size_t)p], na = A.ptr[(size_t)p + 1] - a0, b0 = B.ptr[(size_t)p], nb = B.ptr[(size_t)p + 1] - b0;
            const auto &v = more[(size_t)p];
            for (int x = 0, k = 0, j = 0; x < nb; x++) {
                if (k < (int)v.size() && (j == na || v[(size_t)k] < A.col[(size_t)(a0 + j)])) { B.col[(size_t)(b0 + x)] = v[(size_t)k++]; continue; }
                B.col[(size_t)(b0 + x)] = A.col[(size_t)(a0 + j)];
                if (values)
                    for (int i = 0; i < 3; i++)
                        std::copy_n(&(A.*val)[9 * (size_t)a0 + 3 * (size_t)(i * na + j)], 3, &(B.*val)[9 * (size_t)b0 + 3 * (size_t)(i * nb + x)]);
                j++;
            }
        }
        B.pattern = 0;
        A = std::move(B);
    }
    if (!values) return;
    NoInitVec<V> &K = A.*val;
    std::vector<double> d((size_t)A.n);
    for (int r = 0; r < A.n; r++) d[(size_t)r] = K[(size_t)at(r, r)];
    // The springs of many rows can meet at one dof (the reference node of a coupling), a hundred thousand times as stiff there
    // as the part, and nearly all of it cancels in the factor. So every entry is summed in double precision and rounded once.
    std::vector<int> at_dof((size_t)A.n + 1, 0);
    for (int i : use) for (const auto &t : C[(size_t)i]) at_dof[(size_t)t.first + 1]++;
    for (int r = 0; r < A.n; r++) at_dof[(size_t)r + 1] += at_dof[(size_t)r];
    std::vector<std::pair<int, double>> of((size_t)at_dof[(size_t)A.n]); // the rows at a dof, and the spring times the coefficient there
    std::vector<int> next(at_dof.begin(), at_dof.end() - 1);
    for (int i : use) {
        double kd = 0.0, c2 = 0.0;
        for (const auto &t : C[(size_t)i]) { kd = std::max(kd, d[(size_t)t.first]); c2 = std::max(c2, t.second * t.second); }
        for (const auto &t : C[(size_t)i]) of[(size_t)next[(size_t)t.first]++] = {i, c2 > 0.0 ? 300.0 * kd / c2 * t.second : 0.0};
    }
    std::vector<std::pair<int, double>> sum;
    for (int r = 0; r < A.n; r++) {
        sum.clear();
        for (int k = at_dof[(size_t)r]; k < at_dof[(size_t)r + 1]; k++)
            for (const auto &t : C[(size_t)of[(size_t)k].first]) sum.push_back({t.first, of[(size_t)k].second * t.second});
        std::sort(sum.begin(), sum.end());
        for (size_t k = 0; k < sum.size();) {
            const int c = sum[k].first;
            V &to = K[(size_t)at(r, c)];
            double v = (double)to;
            for (; k < sum.size() && sum[k].first == c; k++) v += sum[k].second;
            to = (V)v;
        }
    }
}

void add_row_springs(FineMatrix &A, const EquationRows &C, bool values, std::vector<int> &left)
{
    if (A.twice) row_springs(A, &FineMatrix::val2, C, values, left);
    else row_springs(A, &FineMatrix::val, C, values, left);
}

NlDirect::NlDirect(bool trace) : trace_(trace)
{
    A_.on_demand = true;
    if (const char *s = std::getenv("FS_NL_DIRECT")) {
        on_ = std::atoi(s) != 0;
        force_ = std::atoi(s) == 1;
        dbl_ = std::atoi(s) == 2; // in double precision from the start
    }
    if (const char *s = std::getenv("FS_NL_DIRECT_AT")) limit_ = std::max(0.0, std::atof(s));
    if (const char *s = std::getenv("FS_NL_DIRECT_FORECAST")) wrong_ = std::max(0.0, std::atof(s));
}

double NlDirect::factor_cost() const
{
    return cost(flops_, entries_, A_.n);
}

double NlDirect::per_solution() const
{
    return (dbl_ ? 2.0 : 1.0) * entries_ / (SOLUTION * (double)std::max(1, A_.n));
}

double NlDirect::least_cost(double may)
{
    if (least_ >= 0.0) return least_;
    const Model &m = prob_->model();
    if (!look_) look_ = std::make_unique<Look>(m);
    const double n = 3.0 * (double)std::max(1, m.nq_nodes), t = now_s();
    auto so_far = [&] { return ORDER + cost(look_->flops, look_->entries, n) + solutions_ * look_->entries / (SOLUTION * n); };
    int pieces = 0;
    bool all = false;
    while (so_far() <= may && !(all = !look_->next())) pieces++;
    const double c = so_far();
    if (trace_ && (pieces || all)) std::fprintf(stderr, "  [D] largest fronts %.1f ms: %d pieces, %.1f M entries, %.1f Gflop, worth %s%.0f iterations\n",
                                                1e3 * (now_s() - t), pieces, 1e-6 * look_->entries, 1e-9 * look_->flops, all ? "" : "more than ", c);
    if (all) { least_ = c; look_.reset(); }
    return c;
}

void NlDirect::begin_solve(const NonlinearProblem &p, const std::vector<char> &fixed, const Vec &q, bool can, bool allowed, const EquationRows *rows, bool may_change, bool correction,
                           KrylovWorkspace &run, bool keep)
{
    run_ = &run;
    prob_ = &p;
    fixed_ = &fixed;
    rows_ = rows && !rows->empty() ? rows : nullptr;
    can_ = on_ && can && p.fine_tangent_ready();
    ok_ = can_ && (must_ || ((allowed || force_) && !given_up_));
    failed_ = now_ = left_ = false;
    fresh_ = have_ && again_;
    again_ = false;
    steady_ = !may_change;
    keep_ = keep;
    correction_ = correction;
    n_apply_ = n_other_ = n_solve_ = n_new_ = 0;
    whole_ = have_;
    q_ = &q; // rescue() may factor here even where the solve starts without the factor
    if (can_ && off_ > 0) { off_--; ok_ = can_ = have_ = false; return; }
    if (!ok_) return;
    if (have_ && (fixed_of_ != fixed || (rows_ ? rows_of_ != *rows_ : !rows_of_.empty()) || distance() >= 0.5 * far_)) factor();
    else if (!have_ && must_) factor();
    else if (!have_ && (steady_ || keep_) && !correction && (force_ || (longest_ >= bar_ && order(longest_, spent_) && (double)spent_ >= limit_ * factor_cost()))) factor();
}

double NlDirect::distance() const
{
    double s = 0.0;
    const Vec &q = *q_;
    for (size_t i = 0; i < q.size(); i++) s += (q[i] - q_of_[i]) * (q[i] - q_of_[i]);
    return std::sqrt(s);
}

void NlDirect::end_solve(bool compare)
{
    if (compare && n_other_ > 0 && !(steady_ && correction_)) last_ = have_ ? std::max(last_, n_other_) : n_other_;
    if (ok_ && !have_) {
        // A correction says nothing about the length of the next whole solve
        spent_ += n_other_;
        if (steady_ && !correction_) longest_ = n_other_;
        else longest_ = std::max(longest_, n_other_);
    } else if (compare && ok_ && whole_ && n_solve_ > 0) judge();
    ok_ = false;
}

bool NlDirect::rescue()
{
    if (left_) stay_ = true; // until there is a factor
    if (!can_ || !on_ || failed_) return false;
    if (have_ && fresh_) { // the rounding of the factor, then
        if (dbl_ || !steady_) return false;
        dbl_ = true;
    }
    if (trace_ && !left_) std::fprintf(stderr, "  [D] solve failed after %d iterations: factor\n", n_other_ + n_solve_);
    run_->drop_basis();
    if (!factor()) return false;
    stay_ = false;
    again_ = true;
    if (!left_ || rows_) must_ = true; // with equations it serves only as a must
    return true;
}

bool NlDirect::leave()
{
    if (!can_ || !on_ || failed_ || stay_ || correction_ || force_ || given_up_) return false;
    const double left = to_come();
    if (n_other_ < bar_ || left < 2.0 * limit_ * least_cost(limit_ > 0.0 ? left / (2.0 * limit_) : 1e300) || !order(left, left) || !on_) return false;
    const double c = factor_cost() + (rows_ ? ORDER : 0.0) + solutions_ * per_solution(); // the rows need an ordering of their own
    if (left < 2.0 * limit_ * c) return false;
    if (trace_) std::fprintf(stderr, "  [D] left after %d iterations, about %.0f to come: the factor costs %.0f\n", n_other_, left, c);
    n_other_ += (int)left; // what the factor is judged against
    return left_ = true;
}

// A solve all with the factor against the last one without it. A factorization serves later solves as well: those of the
// solves since the factor last paid may lose as much as one of them costs.
void NlDirect::judge()
{
    if (force_ || must_ || last_ == 0) return;
    solutions_ = n_solve_;
    const double used = n_solve_ * per_solution();
    balance_ = std::max(0.0, balance_ + used + n_new_ * factor_cost() - last_);
    if (used <= last_ && balance_ <= factor_cost()) return;
    if (trace_) std::fprintf(stderr, "  [D] factor dropped: %d solutions cost %.0f iterations, %d without it\n", n_solve_, used, last_);
    have_ = false;
    bar_ = std::max(2.0 * last_, 2.0 * bar_);
    balance_ = 0.0;
    spent_ = longest_ = 0;
}

// Ordering and size of the factor. false: there is no room for it.
template <class T> bool NlDirect::analyze(SpChol<T> &c, bool &ready)
{
    if (ready) return true;
    const double t = now_s();
    A_.analyze(c, CholTeam::spin, std::max(1, fsspin::threads()));
    flops_ = c.flops();
    entries_ = (double)c.nnz();
    ready = true;
    if (trace_) std::fprintf(stderr, "  [D] ordering %.0f ms: %d unknowns, %.1f M entries, %.1f Gflop, worth %.0f iterations\n",
                             1e3 * (now_s() - t), A_.n, 1e-6 * (double)c.nnz(), 1e-9 * flops_, factor_cost());
    if ((double)sizeof(T) * (double)c.nnz() > MAX_BYTES) on_ = ok_ = have_ = false;
    return on_;
}

template <class T> bool NlDirect::factor_as(SpChol<T> &c, bool &ready)
{
    return analyze(c, ready) && A_.factor(c, CholTeam::spin, std::max(1, fsspin::threads()));
}

// Pattern and ordering, once a solve is long enough. length: iterations of a solve; credit: those the factor is paid
// with. Not before the ordering itself and the largest fronts are paid.
bool NlDirect::order(double length, double credit)
{
    if ((f_ready_ || d_ready_) && flops_ > 0.0) return true;
    if (length < limit_ * WORTH || credit < limit_ * least_cost(limit_ > 0.0 ? credit / limit_ : 1e300)) return false;
    if (!A_.on_demand) { A_ = FineMatrix(); A_.on_demand = true; }
    if (!prob_->assemble_fine_tangent(A_, false)) { ok_ = false; return false; }
    pattern_ = A_.pattern;
    f_ready_ = d_ready_ = false;
    return analyze(f_, f_ready_);
}

// The factorization takes the most memory of all, and the vectors of a flexible solver are of no more use once it is
// there: the solver adds up its solution, frees them and calls again. false: it holds none worth that.
bool NlDirect::make_room()
{
    if (now_ || run_->held < 4) return false;
    now_ = run_->close = true;
    return true;
}

bool NlDirect::matrix(bool twice)
{
    if (!rows_) {
        if (!A_.on_demand) { A_ = FineMatrix(); A_.on_demand = true; f_ready_ = d_ready_ = false; ordered_.clear(); }
        long_.clear();
        A_.twice = twice;
        if (!prob_->assemble_fine_tangent(A_, true)) return false;
        hold_bodies();
        return true;
    }
    // The springs change the pattern: a matrix of its own. Its ordering stays good as long as the rows and the mesh do.
    A_ = FineMatrix();
    A_.twice = twice;
    if (!prob_->assemble_fine_tangent(A_, true)) return false;
    if (A_.pattern != bare_ || ordered_ != *rows_) { f_ready_ = d_ready_ = false; ordered_ = *rows_; }
    bare_ = A_.pattern;
    std::vector<int> left;
    add_row_springs(A_, *rows_, true, left);
    long_.clear();
    for (int i : left) long_.push_back((*rows_)[(size_t)i]);
    spring_.assign(long_.size(), 0.0);
    if (!left.empty()) hold_bodies();
    if (trace_) std::fprintf(stderr, "  [D] %zu equations, %zu of them long, %zu springs under bodies\n", rows_->size(), left.size(), long_.size() - left.size());
    return long_.size() <= 512;
}

// Three nodes far apart hold a body: the first in all directions, the second across the line between them, the third across the
// plane of the three. A body here is what elements connect: a contact may be open, and a bond takes springs under both sides as well.
// A node of a row that has no element stands on three springs of its own.
// Without equations the springs are weak ones, under every body that neither supports nor ties to a held one hold, and stay in: the matrix is only a
// preconditioner, and they change it in six directions per body.
void NlDirect::hold_bodies()
{
    const Model &m = prob_->model();
    const std::vector<char> &fx = *fixed_, &sup = prob_->supports();
    const int nn = A_.n / 3;
    std::vector<int> up((size_t)nn);
    for (int p = 0; p < nn; p++) up[(size_t)p] = p;
    auto root = [&](int p) {
        while (up[(size_t)p] != p) p = up[(size_t)p] = up[(size_t)up[(size_t)p]];
        return p;
    };
    for (size_t e = 0; e < m.tets.size(); e += 10) {
        int a = -1;
        for (size_t k = e; k < e + 10; k++) {
            const int p = m.qn[(size_t)m.tets[k]];
            if (p < 0) continue;
            const int b = root(p);
            if (a >= 0 && a != b) up[(size_t)b] = a;
            else a = b;
        }
    }
    std::vector<int> body((size_t)nn, -1); // of a root
    std::vector<std::vector<int>> nodes;   // of a body that a long row touches, those that are free in all directions
    auto take = [&](int p) {
        int &b = body[(size_t)root(p)];
        if (b < 0) { b = (int)nodes.size(); nodes.emplace_back(); }
    };
    auto X = [&](int p) { return Eigen::Vector3d(Eigen::Map<const Eigen::Vector3d>(&m.X[3 * (size_t)m.keep[(size_t)p]])); };
    const bool weak = !rows_;
    if (weak) {
        // Parts that a tie joins hold each other: one body
        for (const auto &t : m.ties) {
            if (!tie_directions(m, t, sup)) continue;
            for (int a = 0; a < 6; a++)
                if (const int p = t.w[a] != 0.0 ? m.qn[(size_t)t.master[a]] : -1; p >= 0) up[(size_t)root(p)] = root(m.qn[(size_t)t.slave]);
        }
        // The supports of a body against its six rigid motions, lengths in half its largest side
        typedef Eigen::Matrix<double, 6, 6> Mat6;
        std::vector<Eigen::Vector3d> lo((size_t)nn, Eigen::Vector3d::Constant(1e300)), hi((size_t)nn, Eigen::Vector3d::Constant(-1e300));
        for (int p = 0; p < nn; p++) {
            const size_t r = (size_t)root(p);
            lo[r] = lo[r].cwiseMin(X(p));
            hi[r] = hi[r].cwiseMax(X(p));
        }
        std::vector<int> of((size_t)nn, -1);
        std::vector<Mat6> G;
        for (int p = 0; p < nn; p++) {
            const size_t r = (size_t)root(p);
            const double len = 0.5 * (hi[r] - lo[r]).maxCoeff();
            for (int i = 0; i < 3; i++) {
                if (!sup[3 * (size_t)p + (size_t)i] || !(len > 0.0)) continue;
                if (of[r] < 0) { of[r] = (int)G.size(); G.push_back(Mat6::Zero()); }
                Eigen::Matrix<double, 6, 1> a;
                a << Eigen::Vector3d::Unit(i), ((X(p) - 0.5 * (lo[r] + hi[r])) / len).cross(Eigen::Vector3d::Unit(i));
                G[(size_t)of[r]] += a * a.transpose();
            }
        }
        std::vector<char> held(G.size());
        for (size_t k = 0; k < G.size(); k++) {
            const Eigen::SelfAdjointEigenSolver<Mat6> es(G[k], Eigen::EigenvaluesOnly);
            held[k] = es.eigenvalues()[0] > 1e-4 * es.eigenvalues()[5];
        }
        for (int p = 0; p < nn; p++) if (const int k = of[(size_t)root(p)]; k < 0 || !held[(size_t)k]) take(p);
        if (nodes.empty()) return;
    } else {
        for (const auto &r : long_) for (const auto &t : r) take(t.first / 3);
    }
    for (int p = 0; p < nn; p++)
        if (const int b = body[(size_t)root(p)]; b >= 0 && !fx[3 * (size_t)p] && !fx[3 * (size_t)p + 1] && !fx[3 * (size_t)p + 2]) nodes[(size_t)b].push_back(p);

    // entry (i, j) of the diagonal block of node p
    const int *ptr = A_.on_demand ? A_.of_ptr : A_.ptr.data(), *col = A_.on_demand ? A_.of_col : A_.col.data();
    auto block = [&](int p, int i, int j) -> size_t {
        const int b0 = ptr[p], nb = ptr[p + 1] - b0;
        const int at = (int)(std::lower_bound(col + b0, col + b0 + nb, p) - col) - b0;
        return 9 * (size_t)b0 + 3 * (size_t)(i * nb + at) + (size_t)j;
    };
    auto value = [&](size_t i) { return A_.twice ? A_.val2[i] : (double)A_.val[i]; };
    std::vector<std::pair<int, Eigen::Matrix3d>> more; // for a matrix whose rows are made when they are needed: node, block
    std::vector<int> place(A_.rows ? (size_t)nn : 0, -1);
    std::vector<double> row;
    auto diagonal = [&](int p) {
        if (!A_.rows) return (value(block(p, 0, 0)) + value(block(p, 1, 1)) + value(block(p, 2, 2))) / 3.0;
        row.resize(9 * (size_t)(ptr[p + 1] - ptr[p]));
        A_.rows(p, row.data(), place.data());
        const size_t b0 = 9 * (size_t)ptr[p];
        return (row[block(p, 0, 0) - b0] + row[block(p, 1, 1) - b0] + row[block(p, 2, 2) - b0]) / 3.0;
    };
    double mean = 0.0;
    if (!weak) for (int p = 0; p < nn; p++) mean += value(block(p, 0, 0)) / nn;
    auto spring = [&](int p, const Eigen::Vector3d &v) {
        double s = diagonal(p);
        if (!(s > 0.0)) s = mean;
        if (weak) s *= WEAK;
        else {
            long_.emplace_back();
            for (int i = 0; i < 3; i++) if (v[i] != 0.0) long_.back().push_back({3 * p + i, v[i]});
            spring_.push_back(s);
        }
        if (A_.rows) { more.emplace_back(p, s * v * v.transpose()); return; }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                if (A_.twice) A_.val2[block(p, i, j)] += s * v[i] * v[j];
                else A_.val[block(p, i, j)] += (float)(s * v[i] * v[j]);
            }
    };
    auto farthest = [&](const std::vector<int> &nd, auto &&d2) {
        int best = nd[0];
        double most = -1.0;
        for (int p : nd) if (const double d = d2(X(p)); d > most) { most = d; best = p; }
        return best;
    };
    for (const auto &nd : nodes) {
        if (nd.empty()) continue;
        Eigen::Vector3d mid = Eigen::Vector3d::Zero();
        for (int p : nd) mid += X(p) / (double)nd.size();
        const int a = farthest(nd, [&](const Eigen::Vector3d &x) { return (x - mid).squaredNorm(); });
        for (int i = 0; i < 3; i++) spring(a, Eigen::Vector3d::Unit(i));
        const Eigen::Vector3d xa = X(a);
        const int b = farthest(nd, [&](const Eigen::Vector3d &x) { return (x - xa).squaredNorm(); });
        const double len = (X(b) - xa).norm();
        if (!(len > 0.0)) continue;
        const Eigen::Vector3d u = (X(b) - xa) / len;
        const int c = farthest(nd, [&](const Eigen::Vector3d &x) { return (x - xa).cross(u).squaredNorm(); });
        Eigen::Vector3d w = u.cross(X(c) - xa);
        const bool flat = w.norm() > 1e-6 * len; // the three span a plane
        w = flat ? Eigen::Vector3d(w.normalized()) : u.unitOrthogonal();
        spring(b, w);
        spring(b, w.cross(u));
        if (flat) spring(c, w);
    }
    if (more.empty()) return;
    A_.rows = [made = std::move(A_.rows), more = std::move(more), ptr, col](int p, double *v, int *at) {
        made(p, v, at);
        for (const auto &m : more) {
            if (m.first != p) continue;
            const int b0 = ptr[p], nb = ptr[p + 1] - b0, k = (int)(std::lower_bound(col + b0, col + b0 + nb, p) - col) - b0;
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) v[3 * (i * nb + k) + j] += m.second(i, j);
        }
    };
}

void NlDirect::solve(const Vec &r, Vec &z)
{
    if (z.size() != r.size()) z.resize(r.size());
    const std::ptrdiff_t n = (std::ptrdiff_t)r.size();
    const int nt = std::max(1, fsspin::threads());
    if (in_double_) d_.solve(1, r.data(), n, z.data(), n, wd_, CholTeam::spin, nt);
    else f_.solve(1, r.data(), n, z.data(), n, wf_, CholTeam::spin, nt);
}

// S = C A^-1 C' of the long rows C and its inverse. Rows that say the same leave S singular: the pseudo inverse. A spring k along e,
// which is in A and not in the tangent, is a row too: its force is the unknown, so e'x = -force / k, and 1 / k comes off the diagonal.
// The factor is in double precision here, see factor().
bool NlDirect::meet_long_rows()
{
    const Eigen::Index m = (Eigen::Index)long_.size();
    long_inv_.clear();
    if (m == 0) return true;
    const size_t n = (size_t)A_.n;
    constexpr int WIDE = 16;
    const int nt = std::max(1, fsspin::threads());
    Eigen::MatrixXd S(m, m);
    std::vector<double> b, x;
    for (Eigen::Index j0 = 0; j0 < m; j0 += WIDE) {
        const int k = (int)std::min<Eigen::Index>(WIDE, m - j0);
        b.assign((size_t)k * n, 0.0);
        x.resize((size_t)k * n);
        for (int j = 0; j < k; j++)
            for (const auto &t : long_[(size_t)j0 + (size_t)j]) b[(size_t)j * n + (size_t)t.first] += t.second;
        d_.solve(k, b.data(), (std::ptrdiff_t)n, x.data(), (std::ptrdiff_t)n, wd_, CholTeam::spin, nt);
        for (int j = 0; j < k; j++)
            for (Eigen::Index i = 0; i < m; i++) {
                double s = 0.0;
                for (const auto &t : long_[(size_t)i]) s += t.second * x[(size_t)j * n + (size_t)t.first];
                S(i, j0 + j) = s;
            }
    }
    if (!S.allFinite()) return false;
    Eigen::VectorXd d(m);
    for (Eigen::Index i = 0; i < m; i++) {
        if (!(S(i, i) > 0.0)) return false;
        d[i] = 1.0 / std::sqrt(S(i, i));
        if (spring_[(size_t)i] > 0.0) S(i, i) -= 1.0 / spring_[(size_t)i];
    }
    const Eigen::MatrixXd D = d.asDiagonal() * (0.5 * (S + S.transpose())) * d.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(D);
    if (es.info() != Eigen::Success) return false;
    const Eigen::VectorXd &ev = es.eigenvalues();
    const double least = 1e-12 * ev.cwiseAbs().maxCoeff();
    Eigen::VectorXd inv(m);
    for (Eigen::Index i = 0; i < m; i++) inv[i] = std::fabs(ev[i]) > least ? 1.0 / ev[i] : 0.0;
    if (trace_) {
        std::fprintf(stderr, "  [D] dense system:");
        for (Eigen::Index i = 0; i < m; i++) std::fprintf(stderr, " %.0e", ev[i]);
        std::fprintf(stderr, "\n");
    }
    long_inv_.resize((size_t)(m * m));
    Eigen::Map<Eigen::MatrixXd>(long_inv_.data(), m, m) = d.asDiagonal() * es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose() * d.asDiagonal();
    return true;
}

// Values and factor of the current tangent
bool NlDirect::factor()
{
    have_ = now_ = false;
    const double t = now_s();
    const mem::Proc m0 = trace_ ? mem::proc() : mem::Proc();
    // Bodies on springs that the dense system takes out again: what is left of them is a small difference of large numbers, and in single
    // precision the preconditioner comes out indefinite
    if (rows_ && !dbl_) for (const auto &row : *rows_) if (row.size() > LONG_ROW) { dbl_ = true; break; }
    if (!matrix(dbl_)) { ok_ = false; return false; }
    if (A_.pattern != pattern_) { f_ready_ = d_ready_ = false; pattern_ = A_.pattern; }
    if (room) room();
    const double ta = now_s();
    const mem::Proc m1 = trace_ ? mem::proc() : mem::Proc();
    bool good = false;
    if (!dbl_) {
        good = factor_as(f_, f_ready_);
        if (!on_) return false;
    }
    const bool once = keep_ && !must_; // the solver does without it: one try, and it leaves nothing behind
    if (!good && (dbl_ || !once)) {
        // not positive definite, or only not in single precision
        f_ = SpChol<float>();
        f_ready_ = false;
        if (!A_.twice && !matrix(true)) { ok_ = false; return false; }
        good = factor_as(d_, d_ready_);
        if (!on_) return false;
        if (good) dbl_ = true;
    }
    in_double_ = dbl_;
    good = good && meet_long_rows();
    A_.drop_values();
    const double te = now_s();
    t_factor += te - t;
    n_factor++;
    n_new_++;
    if (trace_) std::fprintf(stderr, "  [D] matrix %.0f ms, factor %.0f ms in %s precision%s\n", 1e3 * (ta - t), 1e3 * (te - ta), dbl_ ? "double" : "single",
                             good ? "" : ": not positive definite");
    if (trace_) {
        const mem::Proc m2 = mem::proc();
        std::fprintf(stderr, "  [D] memory: %.0f MB, %.0f with the matrix, %.0f after the factorization, peak %.0f before it and %.0f after\n", m0.ws, m1.ws, m2.ws,
                     m1.peak_ws, m2.peak_ws);
    }
    if (!good) {
        failed_ = true;
        if (once) {
            given_up_ = true;
            f_ = SpChol<float>();
            d_ = SpChol<double>();
            A_ = FineMatrix();
            A_.on_demand = true;
            f_ready_ = d_ready_ = false;
            return false;
        }
        off_ = 1 << std::min(++fails_, 5);
        return false;
    }
    fails_ = 0;
    have_ = fresh_ = true;
    fixed_of_ = *fixed_;
    if (rows_) rows_of_ = *rows_;
    else rows_of_.clear();
    q_of_ = *q_;
    n_apply_ = 0;
    return true;
}

// The smallest residual so far, and the same rate for the rest of the way
double NlDirect::to_come()
{
    if (n_other_ == 0) { rel0_ = rel_min_ = run_->rel; return 0.0; }
    rel_min_ = std::min(rel_min_, run_->rel);
    if (n_other_ < LOOK || !(rel_min_ > 0.0) || !(run_->aim > 0.0)) return 0.0;
    const double gain = std::log(rel0_ / rel_min_), left = std::log(rel_min_ / run_->aim);
    return left <= 0.0 ? 0.0 : wrong_ * std::min(AHEAD * (n_other_ + (keep_ ? spent_ : 0)), n_other_ * left / std::max(gain, 1e-3));
}

bool NlDirect::apply(const Vec &r, Vec &z)
{
    if (run_ && run_->may_quit && !(ok_ && have_)) {
        if (leave()) return run_->quit = true;
        if (!ok_) n_other_++;
    }
    if (!ok_ || failed_) return false;
    if (run_->adding) {
        if (!have_) return false;
    } else if (now_) {
        if (!factor()) return false;
    } else if (!have_) {
        const double left = steady_ || force_ ? 0.0 : to_come();
        if (steady_ || (!force_ && (n_other_ < bar_ || !order(left, left) || left - solutions_ * per_solution() < limit_ * factor_cost()))) {
            n_other_++;
            return false;
        }
        if (trace_) std::fprintf(stderr, "  [D] factor after %d iterations, about %.0f to come\n", n_other_, left);
        if (make_room()) return true;
        if (!factor()) return false;
    } else if (steady_ || keep_) {
    } else if (!fresh_ && n_apply_ >= 6 && n_apply_ * per_solution() > limit_ * factor_cost()) {
        const double d = distance();
        if (d > 0.0) far_ = std::min(far_, d);
        if (make_room()) return true;
        if (!factor()) return false;
    } else if (fresh_ && n_apply_ >= 40 && !dbl_) {
        dbl_ = true;
        if (make_room()) return true;
        if (!factor()) return false;
    }
    n_apply_++;
    n_solve_++;
    solve(r, z);
    if (long_inv_.empty()) return true;
    // z = A^-1 (r - C' S^-1 C A^-1 r)
    const Eigen::Index m = (Eigen::Index)long_.size();
    Eigen::VectorXd c(m);
    for (Eigen::Index i = 0; i < m; i++) {
        double s = 0.0;
        for (const auto &t : long_[(size_t)i]) s += t.second * z[(size_t)t.first];
        c[i] = s;
    }
    const Eigen::VectorXd y = Eigen::Map<const Eigen::MatrixXd>(long_inv_.data(), m, m) * c;
    long_r_ = r;
    for (Eigen::Index i = 0; i < m; i++)
        for (const auto &t : long_[(size_t)i]) long_r_[(size_t)t.first] -= y[i] * t.second;
    solve(long_r_, z);
    return true;
}

} // namespace fs
