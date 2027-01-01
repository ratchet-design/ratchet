// C++ unit test of the threads of the sparse Cholesky factorization (src/spchol.cpp): a factorization that fails while
// another thread is in the middle of a subtree. That thread leaves its subtree without the update matrix of its root, so
// nobody may start the front above it, not even a thread that looked at the stop flag just before it was set.
//
// The order of events is forced, not hoped for. This file compiles its own copy of spchol.cpp, in which the bell of the
// thread team is the one below; the product code has no hook. Three threads:
//   A  stops at the first node of the grid it is asked for, which lies in the first front of a subtree,
//   C  stops at the lone node, whose pivot is negative,
//   B  does all the rest. When nothing is left it looks at the stop flag, which is not set yet, and stops before it takes
//      a task. Now C goes on and fails, then A goes on and leaves its subtree. B goes on when A has offered the front
//      above (the bug: B takes it and reads a null pointer) or, if that does not happen, after a second.
#include "coarse_lu.hpp"
#include "spchol.hpp"
#include "spchol_order.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

enum Role { NONE, A, B, C };
struct Script {
    bool on = false;
    std::atomic<int> grid{-1};       // the node A stopped at
    std::atomic<bool> looked{false}; // B is past the stop flag
    std::atomic<int> rings{0};       // since then
    std::atomic<bool> late{false};   // somebody waited in vain for what must come
    std::atomic<int> nodes{0};       // that A was asked for, from the first one on
} script;
thread_local Role role = NONE;
thread_local bool idle = false;

template <class F> bool until(double seconds, F &&come)
{
    const auto t0 = std::chrono::steady_clock::now();
    while (!come()) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) return false;
        std::this_thread::yield();
    }
    return true;
}

struct ScriptBell : fsspin::Bell {
    unsigned heard() // between the look at the stop flag and the look for a task
    {
        if (script.on && idle && role == NONE) {
            role = B;
            script.looked = true;
            if (!until(20, [] { return script.rings >= 1; })) script.late = true;
            until(1, [] { return script.rings >= 2; });
        }
        if (!script.on && role == A) role = NONE; // the end of its subtree
        return fsspin::Bell::heard();
    }
    void ring()
    {
        if (script.looked) script.rings++;
        fsspin::Bell::ring();
    }
    void wait(unsigned heard)
    {
        if (script.on && role == NONE) idle = true; // and look again
        else fsspin::Bell::wait(heard);
    }
};

} // namespace

#define Bell ScriptBell
#include "../src/spchol.cpp"
#undef Bell

namespace {

void check(bool cond, const std::string &msg)
{
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void test_failure_beside_a_subtree()
{
    // a grid of G^3 nodes with 3 unknowns each, coupled with their neighbours, and one node alone
    const int G = 10, grid = G * G * G, lone = grid, nb = grid + 1;
    std::vector<int> first(1, 0), bp(1, 0), bc;
    for (int b = 0; b < nb; b++) {
        const int x = b % G, y = b / G % G, z = b / G / G;
        if (b == lone) bc.push_back(b);
        else for (int k = z - 1; k <= z + 1; k++) for (int j = y - 1; j <= y + 1; j++) for (int i = x - 1; i <= x + 1; i++)
            if (i >= 0 && j >= 0 && k >= 0 && i < G && j < G && k < G) bc.push_back(i + G * (j + G * k));
        bp.push_back((int)bc.size());
        first.push_back(3 * (b + 1));
    }
    double alone = 0;
    const fs::SpChol<float>::Rows rows = [&](int b, double *v, int *) {
        if (script.on && b == lone && role == NONE) {
            role = C;
            if (!until(20, [] { return script.looked.load(); })) script.late = true;
        }
        int none = -1;
        if (script.on && b != lone && role == NONE && script.grid.compare_exchange_strong(none, b)) {
            role = A;
            if (!until(20, [] { return script.rings >= 1; })) script.late = true;
        }
        if (!script.on && b == script.grid && role == NONE) role = A;
        if (role == A) script.nodes++;
        for (int d = 0; d < 3; d++) for (int q = bp[(size_t)b]; q < bp[(size_t)b + 1]; q++) for (int e = 0; e < 3; e++)
            *v++ = d != e ? 0. : bc[(size_t)q] != b ? -1. : b == lone ? alone : 30.;
    };

    fs::SpChol<float> L;
    L.analyze(nb, first.data(), bp.data(), bc.data());
    script.on = true;
    alone = -1;
    const bool accepted = L.factor(first.data(), bp.data(), bc.data(), rows, 0, fs::CholTeam::omp, 3);
    script.on = false;
    const int cut = script.nodes.exchange(0), rings = script.rings; // 1: the failure itself
    check(!accepted, "a matrix with a negative pivot is refused");
    check(L.bad_row() / 3 == lone, "the bad row is named");
    check(!script.late && script.looked && script.grid >= 0, "three threads in the order of the script");

    // The same factor object with good values, by one thread: the subtree of A has more nodes than A got to see above.
    role = NONE;
    alone = 1;
    check(L.factor(first.data(), bp.data(), bc.data(), rows), "good values are accepted afterwards");
    const int all = script.nodes;
    std::printf("  the failure cut a subtree short after %d of %d nodes, front above it offered: %s\n", cut, all, rings >= 2 ? "yes" : "no");
    check(cut > 0 && cut < all, "the failure cut a subtree short");
    check(rings == 1, "the front above a subtree that was cut short is not offered");
}

struct Csr { int nrows; std::vector<int> ptr, col; std::vector<double> val; };

void test_coarse_lu()
{
    // By hand: [2 1 0; 4 1 3; 0 2 5] x = [4; 15; 19] has x = [1; 2; 3]; unsymmetric, and its pivots have both signs.
    const Csr A{3, {0, 2, 5, 7}, {0, 1, 0, 1, 2, 1, 2}, {2, 1, 4, 1, 3, 2, 5}};
    std::vector<double> b{4, 15, 19}, x(3);
    fs::CoarseLu<double>{A}(b, x);
    for (int i = 0; i < 3; i++) check(std::abs(x[i] - (i + 1)) < 1e-12, "coarse LU of the matrix done by hand");

    // Two separate chains, 0-2-4 and 1-3, and a row alone: diagonal 2, neighbours -1, x = 1 everywhere, b the row sums.
    const Csr C{6, {0, 2, 4, 7, 9, 11, 12}, {0, 2, 1, 3, 0, 2, 4, 1, 3, 2, 4, 5}, {2, -1, 2, -1, -1, 2, -1, -1, 2, -1, 2, 2}};
    b = {1, 1, 0, 1, 1, 2};
    x.assign(6, 0);
    fs::CoarseLu<double>{C}(b, x);
    for (double v : x) check(std::abs(v - 1) < 1e-12, "coarse LU of a matrix in separate parts");

    bool thrown = false; // [1 1; 1 1]: the second pivot is zero
    try { fs::CoarseLu<double>{Csr{2, {0, 2, 4}, {0, 1, 0, 1}, {1, 1, 1, 1}}}; } catch (const std::runtime_error &) { thrown = true; }
    check(thrown, "coarse LU of a singular matrix throws");
}

} // namespace

int main()
{
    try {
        test_coarse_lu();
        test_failure_beside_a_subtree();
        std::printf("ALL CHOLESKY UNIT TESTS PASSED.\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
