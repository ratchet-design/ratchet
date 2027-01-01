// Driver of tests/test_r2_accuracy.py: native/fm_surf_bend.hpp on a flat (six == 0) and a turned (six < 0) straight tet.
// Their coefficients must be finite and marked invalid (under LEAST), never NaN, Inf or a sign-flipped "valid" ratio, and
// Bend::run must leave the middle nodes of such tets as they came. Prints one line per check: "<name> ok" or "<name> FAIL ...".
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>
#include "fm_surf_geom.hpp"
#define private public  // the test reads Bend::Loc
#include "fm_surf_bend.hpp"
#undef private

using fms::Bend;
using fms::V3;

static int fails = 0;
static void check(const char* name, bool ok, double v) {
    printf("%s %s", name, ok ? "ok\n" : "FAIL ");
    if (!ok) { printf("%g\n", v); ++fails; }
}

static void coefs_of(const char* name, const V3 (&p)[4], double off) {
    Bend::Loc q;
    for (int i = 0; i < 4; ++i) { q.p[i] = p[i]; for (int j = 0; j < 4; ++j) q.o[i][j] = V3{0, 0, 0}; }
    q.o[0][1] = q.o[1][0] = V3{0, 0, off};
    double B[20]; V3 G[20];
    q.coefs(B, G);
    bool fin = true; double bad = 0, lo = 1e300;
    for (int i = 0; i < 20; ++i) {
        fin &= std::isfinite(B[i]) && std::isfinite(G[i].x) && std::isfinite(G[i].y) && std::isfinite(G[i].z);
        if (!std::isfinite(B[i])) bad = B[i];
        lo = std::min(lo, B[i]);
    }
    char n1[64], n2[64];
    snprintf(n1, sizeof n1, "%s_finite", name); snprintf(n2, sizeof n2, "%s_invalid", name);
    check(n1, fin, bad);
    check(n2, lo < Bend::LEAST, lo);  // a NaN least also fails here
}

int main() {
    const V3 flat[4] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
    const V3 turned[4] = {{0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {0, 0, 1}};  // (1,0,0) and (0,1,0) swapped: six = -1
    coefs_of("flat", flat, 0.05);
    coefs_of("turned", turned, 0.05);
    {   // run(): two tets, every point on the surface, every side bent; neither may be touched
        const double X[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0,  /* flat */ 10, 0, 0, 10, 1, 0, 11, 0, 0, 10, 0, 1 /* turned */};
        const int32_t C[] = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<int32_t> ab;
        for (int t = 0; t < 2; ++t) for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) { ab.push_back(C[4 * t + i]); ab.push_back(C[4 * t + j]); }
        const int64_t nm = (int64_t)ab.size() / 2;
        std::vector<double> mid(3 * nm);
        for (int64_t j = 0; j < nm; ++j) for (int k = 0; k < 3; ++k) mid[3 * j + k] = 0.5 * (X[3 * ab[2 * j] + k] + X[3 * ab[2 * j + 1] + k]) + (k == 2 ? 0.3 : 0.0);
        const std::vector<double> before = mid;
        Bend b(8, 2, 8, nm, X, C, ab.data(), mid.data());
        b.run();
        bool fin = true, same = true;
        for (size_t i = 0; i < mid.size(); ++i) { fin &= std::isfinite(mid[i]); same &= mid[i] == before[i]; }
        check("run_finite", fin, 0);
        check("run_untouched", same, (double)b.stat[0]);
    }
    return fails ? 1 : 0;
}
