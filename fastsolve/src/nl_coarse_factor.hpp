// The coarse level of the nonlinear p-multigrid solved exactly, by a sparse Cholesky factor, where the algebraic
// multigrid cycle is what makes the Krylov solves long: slender parts that bend far, or that hang on their contact.
//
// When to change is the ski rental problem of nl_direct.hpp (Karlin, Manasse, Rudolph, Sleator, Algorithmica 3 (1988)):
// where the solves are long (LONG) or the deck sets many increments (MANY), keep the cycle until what the factor would have
// saved is as much as the ordering and a factorization cost, then factor.
// How many iterations a solve takes with the factor is a guess until it has been in use once, then it is what the run has
// counted. The solves with the factor are held against those before it: where they cost more, the cycle comes back and the
// next change has to earn twice as much. The rental problem does not know its end, a load path does: the
// solves still ahead, from the path so far, have to earn the factor and its memory. All of it is counted in iterations,
// with no clock: two runs decide alike. The preconditioner changes only between two solves.
//
// Linear steps where stiff bodies hang on much softer ones (hangs_on_soft) have it from the start, in double precision: the
// forces of such a body moving as a whole are smaller than what single precision rounds off its stiffness, and no smoothed
// aggregation level resolves the bodies. The iterations then no longer depend on the contrast.
//
// Decks with contact and yielding keep the cycle (not_unasked): both change the tangent all along the path, so the first
// solves with the factor do not tell what the later ones cost. FS_NL_COARSE_FACTOR=1 allows it there too, 0 forbids it
// everywhere.
#pragma once
#include "fastsolve.hpp"
#include "spchol.hpp"
#include "spin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace fs {

class CoarseFactor {
public:
    bool on = false;   // the factor is to be used from the next build on
    bool have = false; // it holds the values of a tangent
    bool trace = false;
    double set_increments = 0.0; // of this step, where the deck sets their length; 0 where the solver chooses it
    std::function<double()> memory_left; // NlSolveOpts::memory_left

    CoarseFactor()
    {
        if (const char *s = std::getenv("FS_NL_COARSE_FACTOR")) asked_ = std::atoi(s) != 0, off_ = !asked_;
    }

    void never() { off_ = true; }
    void not_unasked() { off_ = off_ || !asked_; } // off, unless FS_NL_COARSE_FACTOR=1
    void at_once(int fine) { on = at_once_ = true; fine_ = std::max(1, fine); } // fine: unknowns

    // Before an increment: the part of all steps that is done, and the increments that this step still takes at its length
    void progress(double done, double increments)
    {
        ahead_ = done > 0.0 && begun_ > 0.0 ? solves_ * std::max((1.0 - done) / done, increments / begun_) : 1e30;
        begun_++;
        since_ = 0.0;
    }

    void apply(const Vec &r, Vec &z) const
    {
        if (z.size() != r.size()) z.resize(r.size());
        const std::ptrdiff_t n = (std::ptrdiff_t)r.size();
        const int nt = std::max(1, fsspin::threads());
        if (at_once_) D_.solve(1, r.data(), n, z.data(), n, wd_, CholTeam::spin, nt);
        else L_.solve(1, r.data(), n, z.data(), n, w_, CholTeam::spin, nt);
    }

    // The symbolic factor of this pattern. false: larger than its solutions are worth, or than the memory left. No value
    // of the factor has a place yet, so the caller still has the cycle.
    bool plan(const Csr &K) { return at_once_ ? plan(K, D_) : plan(K, L_); }
    template <class S> bool plan(const Csr &K, SpChol<S> &L)
    {
        const int nt = std::max(1, fsspin::threads());
        const bool first = !have;
        if (K.ptr != ptr_ || K.col != col_) {
            have = false; // the values go with the pattern
            ptr_ = K.ptr;
            col_ = K.col;
            L.analyze(K.n, ptr_.data(), col_.data(), CholTeam::spin, nt);
            spent_ += ORDER * K.n / fine_;
            one_ = (L.flops() / FLOPS + (double)L.nnz() / ENTRIES) / fine_;
            solution_ = ((double)L.nnz() + ROW * K.n) / (SOLUTION * fine_);
            if (trace) std::fprintf(stderr, "  [C] coarse factor: %d rows, %.2f M entries, %.2f Gflop, one is worth %.2f iterations, a solution %.2f\n", K.n,
                                    1e-6 * (double)L.nnz(), 1e-9 * L.flops(), one(), solution());
            // its entries, and as much again for the update matrices of a factorization
            const double need = 2.0 * sizeof(S) * (double)L.nnz();
            if (const double left = memory_left ? memory_left() : need; left < need) {
                if (trace) std::fprintf(stderr, "  [C] no coarse factor: it takes %.0f MB, %.0f MB are left\n", 1e-6 * need, 1e-6 * left);
                off_ = true; // for the rest of the run
                return false;
            }
        }
        if (solution() > (at_once_ ? 4.0 : 1.0) * MOST) off_ = true; // at once: it leaves a tenth of the iterations, not half
        if (off_) return false;
        if (at_once_) return true;
        // Now the size is known. Solves that are too short for it, or too few: the next try waits for more
        if (first && !worth(one())) { bar_ *= 2.0; return false; }
        return true;
    }

    // The values, after plan(). false: not positive definite
    bool factor(const Csr &K)
    {
        const int nt = std::max(1, fsspin::threads());
        if (tried_) spent_ += one(); // the first one is paid, whether the next solves use it or not
        else spent_ = 0.0;
        tried_ = true;
        age_ = 0;
        own_its_ = own_digits_ = extra_ = held_ = 0.0;
        have = at_once_ ? D_.factor(ptr_.data(), col_.data(), K.val.data(), 0.0, CholTeam::spin, nt) : L_.factor(ptr_.data(), col_.data(), K.val.data(), 0.0, CholTeam::spin, nt);
        if (trace && have && !shown_) std::fprintf(stderr, "  [C] memory of the coarse factor: %.1f MB, its pattern %.1f MB\n", 1e-6 * (double)(at_once_ ? D_.bytes() : L_.bytes()), 4e-6 * (double)(ptr_.size() + col_.size()));
        shown_ = have;
        return have;
    }

    // The factor failed, or did not pay: back to the cycle
    void drop(const char *why)
    {
        if (trace) std::fprintf(stderr, "  [C] coarse factor dropped: %s\n", why);
        L_ = SpChol<float>();
        w_ = SpChol<float>::Work();
        D_ = SpChol<double>();
        wd_ = SpChol<double>::Work();
        at_once_ = false;
        std::vector<int>().swap(ptr_);
        NoInitVec<int>().swap(col_);
        on = have = false;
        if (tried_) bar_ *= 2.0;
        tried_ = false;
        restart();
    }

    // The values are of an earlier tangent, and the iterations that has cost would have paid for new ones: again the rental
    // problem. What solves need, digit for digit, beyond the first ones after the last factorization is put to its age. Where
    // the first ones were of a stiffer tangent already, that shows nothing; so new ones too once they are cheap beside the
    // iterations since.
    bool worn() const { return have && (extra_ >= one() || held_ >= RENEW * one()); }

    // After every whole solve of a nonlinear step. rel_res: what it left of the residual. coarse, fine: unknowns. true: the
    // preconditioner is to change.
    bool solved(int iters, double rel_res, int coarse, int fine)
    {
        fine_ = std::max(1, fine);
        solves_++;
        since_++;
        all_ += iters;
        if (off_ || at_once_ || on != have) return false; // the change is still to come
        const double digits = -std::log10(std::min(std::max(rel_res, 1e-16), 0.5));
        if (!on) {
            n_cycle_++;
            mean_ += (iters - mean_) / std::min(n_cycle_, LOOK);
            mean_digits_ += (digits - mean_digits_) / std::min(n_cycle_, LOOK);
            credit_ += std::max(0.0, saving(iters));
            // Before the ordering: the least that a factor of this many rows takes
            const double least = ORDER * coarse / fine_ + std::max(one_, LEAST * coarse / ENTRIES / fine_);
            if (n_cycle_ < LOOK || credit_ < bar_ * std::max(least, (double)EARN) || !worth(least)) return false;
            if (trace) std::fprintf(stderr, "  [C] coarse factor after %d solves, %.0f iterations each\n", n_cycle_, mean_);
            on = true;
            n_ = 0;
            its_ = digits_ = spent_ = 0.0;
            return true;
        }
        // All solves since the change: the renewals fall on some of them only
        n_++;
        its_ += iters;
        digits_ += digits;
        held_ += iters;
        if (usual_ > 0.0) extra_ = std::max(0.0, extra_ + iters - usual_ * digits);
        if (age_ < FRESH) {
            own_its_ += iters;
            own_digits_ += digits;
            if (++age_ == FRESH) usual_ = own_its_ / own_digits_;
        }
        if (n_ % LOOK) return false;
        // Only the first solves after the change tell the two apart, digit for digit: later ones are of another part of the
        // path. An exact solution does not need more iterations than the cycle; where it seems to, the path got harder.
        if (n_ == LOOK) with_ = std::min(1.0, its_ / digits_ * mean_digits_ / mean_);
        on = its_ * step() + spent_ <= its_ / with_;
        if (trace) std::fprintf(stderr, "  [C] %d solves with the factor: %.1f iterations each, %.1f a digit, %.2f of those before, renewals %.1f a solve%s\n", n_, its_ / n_, its_ / digits_, with_, spent_ / n_, on ? "" : ": too dear");
        return !on;
    }

private:
    // Per fine unknown in the time of one iteration: operations of a factorization and entries of it, as in nl_direct.cpp;
    // entries passed in a solution, where a row costs as much as ROW entries. Measured at 15.3 M and at 4.3 M entries.
    static constexpr double FLOPS = 1.6e4, ENTRIES = 16, SOLUTION = 225, ROW = 290;
    static constexpr double ORDER = 35;  // iterations on a mesh of as many unknowns: pattern and ordering
    static constexpr double MOST = 1.0;  // iterations that a solution may cost, which also bounds the memory
    static constexpr double LEAST = 100; // entries per row at least
    static constexpr double CYCLE = 0.45; // of an iteration: the cycle that the solution replaces
    static constexpr int SHORT = 8;      // iterations that a solve is taken to need with any coarse level, until counted
    static constexpr double HALF = 0.5;  // what the factor is taken to leave of the longer ones, until counted
    static constexpr int EARN = 20;      // iterations that have to be saved at least
    // Mean iterations of a solve from which the coarse level is taken to hold it up. An exact one leaves the 8 to 10 that the
    // fine level needs: solves of 12 to 14 became half as long, but with its renewals the run was no faster, or by a tenth,
    // for half as much memory again. Over the hundreds of solves of many set increments it does pay, and only there are they
    // known beforehand: a path whose lengths the solver chooses seems endless at its start.
    static constexpr int LONG = 30;
    static constexpr int MANY = 10;      // increments
    static constexpr int MIDDLE = 11;    // mean iterations from which it does so there: shorter ones leave nothing to save
    static constexpr int LOOK = 8;       // solves to judge by
    static constexpr int FRESH = 4;      // solves after a factorization that show what it can do
    static constexpr double RENEW = 8;   // factorizations' worth of iterations after which another one is a small part
    static constexpr double WORTH = 0.05; // of all iterations so far: the least that is worth the memory of a factor

    SpChol<float> L_;
    mutable SpChol<float>::Work w_;
    SpChol<double> D_; // in place of L_ with at_once()
    mutable SpChol<double>::Work wd_;
    bool at_once_ = false;
    std::vector<int> ptr_;
    NoInitVec<int> col_;
    bool asked_ = false, off_ = false, shown_ = false, tried_ = false;
    double fine_ = 1.0;
    int n_cycle_ = 0, n_ = 0;
    double mean_ = 0.0, credit_ = 0.0, its_ = 0.0, spent_ = 0.0, bar_ = 1.0;
    double with_ = 0.0; // iterations with the factor over those with the cycle, once counted
    double mean_digits_ = 0.0, digits_ = 0.0; // of the residual, for mean_ and its_
    // Iterations per digit of the first solves after a factorization, those solves so far, and all iterations beyond
    double usual_ = 0.0, own_its_ = 0.0, own_digits_ = 0.0, extra_ = 0.0;
    double held_ = 0.0; // iterations since the last factorization
    int age_ = 0;
    double one_ = 0.0, solution_ = 0.0; // see one() and solution(); 0 before the first ordering, kept without a factor
    double solves_ = 0.0, all_ = 0.0, begun_ = 0.0; // solves, their iterations, increments: of the whole run
    double ahead_ = 1e30, since_ = 0.0;             // solves to come, and those of this increment so far

    // In iterations: a factorization, a solution
    double one() const { return one_; }
    double solution() const { return solution_; }
    double step() const { return 1.0 - CYCLE + solution(); } // an iteration with the factor
    // What the factor saves in a solve of so many iterations, a renewal every LOOK solves counted in
    double saving(double iters) const
    {
        const double left = with_ > 0.0 ? with_ * iters : std::max(HALF * iters, (double)SHORT);
        return iters - left * step() - one() / LOOK;
    }
    // Do the solves ahead earn its cost and its memory? Where an increment takes longer than the path so far let expect:
    // as many solves again as it has had
    bool worth(double cost) const
    {
        return mean_ >= (set_increments >= MANY ? MIDDLE : LONG) && saving(mean_) * std::max(ahead_, since_) >= std::max(cost, WORTH * all_);
    }
    void restart() { n_cycle_ = n_ = 0; mean_ = mean_digits_ = credit_ = its_ = digits_ = spent_ = usual_ = 0.0; }
};

} // namespace fs
