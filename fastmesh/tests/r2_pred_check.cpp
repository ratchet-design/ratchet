// Driver of tests/test_r2_accuracy.py: the filtered weighted in-sphere test of native/fm_tet_pred.h must give the sign of
// its exact stage. Five weighted points whose lifts lie on one hyperplane (the exact value is the tiny rest of the input
// roundings), with weights that make every lift l[i] negative. Prints the number of trials and of wrong signs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <immintrin.h>
#include "fm_tet_pred.h"

static int sgn(double v) { return (v > 0) - (v < 0); }

int main() {
    Arena ar;
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    int trials = 0, wrong = 0, neg = 0;
    for (int t = 0; t < 200000; ++t) {
        double P[5][4];
        // p a few units off a cluster of four points around c; lifts |x|^2 + w on the hyperplane a.x: w = a.x - |x|^2.
        // Then l[i] = |q_i - p|^2 + w_i - w_p = (q_i - p).(a - 2p), and a = 2p + e (e: from the cluster to p) makes every
        // l[i] negative while the five lifts stay on one hyperplane.
        double e[3] = {u(rng), u(rng), u(rng)};
        const double en = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) + 1e-300;
        for (double& v : e) v /= en;
        const double c[3] = {1000.0 * u(rng), 1000.0 * u(rng), 1000.0 * u(rng)};
        for (int i = 0; i < 4; ++i) for (int k = 0; k < 3; ++k) P[i][k] = c[k] + u(rng);
        for (int k = 0; k < 3; ++k) P[4][k] = c[k] + 5.0 * e[k];
        const double a[3] = {2 * P[4][0] + e[0], 2 * P[4][1] + e[1], 2 * P[4][2] + e[2]};
        for (int i = 0; i < 5; ++i)
            P[i][3] = a[0] * P[i][0] + a[1] * P[i][1] + a[2] * P[i][2] - (P[i][0] * P[i][0] + P[i][1] * P[i][1] + P[i][2] * P[i][2]);
        const double* q[4] = {P[0], P[1], P[2], P[3]};
        if (!(orient(ar, q[0], q[1], q[2], q[3]) > 0)) std::swap(q[0], q[1]);
        if (!(orient(ar, q[0], q[1], q[2], q[3]) > 0)) continue;
        bool all_neg = true;
        for (int i = 0; i < 4; ++i) {
            double l = 0;
            for (int k = 0; k < 3; ++k) l += (q[i][k] - P[4][k]) * (q[i][k] - P[4][k]);
            all_neg &= (l + (q[i][3] - P[4][3])) < 0;
        }
        neg += all_neg;
        const int f = sgn(insphere(ar, q, P[4]));
        const int x = sgn(insphere_exact(ar, q, P[4]));
        ++trials;
        wrong += (f != x);
    }
    printf("trials %d negative %d wrong %d\n", trials, neg, wrong);
    return 0;
}
