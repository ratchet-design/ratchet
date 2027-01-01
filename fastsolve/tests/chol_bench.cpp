// Times and checks of the sparse Cholesky factorization (spchol.hpp) on matrices of its own: boxes and thin plates of tet10
// or tet4 elements with elastic stiffness, and a sheet net with 9 unknowns per corner and 6 per midside node.
//   g++ -std=c++17 -O3 -march=x86-64-v3 -fopenmp -Isrc tests/chol_bench.cpp src/spchol.cpp -o chol_bench
//   chol_bench [-q] [case ...]      cases: tet10:18x18x18  tet4:26x26x26  sheet:110x110  grid:9x9x9 (one unknown per node)
//                              loose:18x18x18 (three separate grids, free nodes and one node coupled with a sixth of all)
// The exit code is 1 when a residual is large, 4 threads give other bits than 1, or a bad matrix is not refused.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <omp.h>
#include "spchol.hpp"
using namespace fs;

struct Mat { int n = 0; std::vector<int> ptr, col; std::vector<double> val; };

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// elements of nen nodes and their (3 nen)^2 stiffness -> CSR; fixed nodes get a stiff spring
static Mat assemble(int nn, int nen, const std::vector<int> &el, const std::vector<double> &xyz, const std::vector<char> &fixed)
{
    const int ne = (int)el.size() / nen;
    std::vector<int> cnt((size_t)nn + 1, 0), inc(el.size());
    for (int v : el) cnt[(size_t)v + 1]++;
    for (int i = 0; i < nn; i++) cnt[(size_t)i + 1] += cnt[(size_t)i];
    { std::vector<int> at(cnt.begin(), cnt.end() - 1); for (size_t k = 0; k < el.size(); k++) inc[(size_t)at[(size_t)el[k]]++] = (int)k / nen; }
    std::vector<int> np(1, 0), nc, mark((size_t)nn, -1);
    for (int i = 0; i < nn; i++) {
        const size_t b = nc.size();
        mark[(size_t)i] = i; nc.push_back(i);
        for (int k = cnt[(size_t)i]; k < cnt[(size_t)i + 1]; k++)
            for (int q = 0; q < nen; q++) { const int u = el[(size_t)inc[(size_t)k] * nen + q]; if (mark[(size_t)u] != i) { mark[(size_t)u] = i; nc.push_back(u); } }
        std::sort(nc.begin() + (std::ptrdiff_t)b, nc.end());
        np.push_back((int)nc.size());
    }
    Mat A;
    A.n = 3 * nn;
    A.ptr.assign(1, 0);
    for (int i = 0; i < nn; i++)
        for (int d = 0; d < 3; d++) {
            for (int k = np[(size_t)i]; k < np[(size_t)i + 1]; k++) for (int e = 0; e < 3; e++) A.col.push_back(3 * nc[(size_t)k] + e);
            A.ptr.push_back((int)A.col.size());
        }
    A.val.assign(A.col.size(), 0);
    const double E = 1, nu = 0.3, la = E * nu / ((1 + nu) * (1 - 2 * nu)), mu = E / (2 * (1 + nu));
    const double ga = 0.5854101966249685, gb = 0.1381966011250105;
    static const int ed[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
    for (int e = 0; e < ne; e++) {
        const int *v = &el[(size_t)e * nen];
        const double *x[4];
        for (int q = 0; q < 4; q++) x[q] = &xyz[3 * (size_t)v[q]];
        double J[3][3], g[4][3];
        for (int a = 0; a < 3; a++) for (int d = 0; d < 3; d++) J[a][d] = x[a + 1][d] - x[0][d];
        const double det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
        for (int a = 0; a < 3; a++) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            for (int d = 0; d < 3; d++) g[a + 1][d] = (J[b][(d + 1) % 3] * J[c][(d + 2) % 3] - J[b][(d + 2) % 3] * J[c][(d + 1) % 3]) / det;
        }
        for (int d = 0; d < 3; d++) g[0][d] = -g[1][d] - g[2][d] - g[3][d];
        double K[30][30] = {};
        const int ng = nen == 10 ? 4 : 1;
        for (int p = 0; p < ng; p++) {
            double L[4], G[10][3];
            for (int q = 0; q < 4; q++) L[q] = ng == 1 ? 0.25 : q == p ? ga : gb;
            for (int d = 0; d < 3; d++)
                if (nen == 4) for (int q = 0; q < 4; q++) G[q][d] = g[q][d];
                else {
                    for (int q = 0; q < 4; q++) G[q][d] = (4 * L[q] - 1) * g[q][d];
                    for (int q = 0; q < 6; q++) G[4 + q][d] = 4 * (L[ed[q][0]] * g[ed[q][1]][d] + L[ed[q][1]] * g[ed[q][0]][d]);
                }
            const double w = std::abs(det) / 6 / ng;
            for (int i = 0; i < nen; i++) for (int j = 0; j < nen; j++) {
                const double dot = G[i][0] * G[j][0] + G[i][1] * G[j][1] + G[i][2] * G[j][2];
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++)
                    K[3 * i + a][3 * j + b] += w * (la * G[i][a] * G[j][b] + mu * G[i][b] * G[j][a] + (a == b ? mu * dot : 0));
            }
        }
        for (int i = 0; i < nen; i++) for (int j = 0; j < nen; j++) {
            const int k = (int)(std::lower_bound(nc.begin() + np[(size_t)v[i]], nc.begin() + np[(size_t)v[i] + 1], v[j]) - nc.begin()) - np[(size_t)v[i]];
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) A.val[(size_t)A.ptr[3 * (size_t)v[i] + (size_t)a] + 3 * (size_t)k + (size_t)b] += K[3 * i + a][3 * j + b];
        }
    }
    for (int i = 0; i < nn; i++)
        if (fixed[(size_t)i])
            for (int r = 3 * i; r < 3 * i + 3; r++) for (int k = A.ptr[(size_t)r]; k < A.ptr[(size_t)r + 1]; k++) if (A.col[(size_t)k] == r) A.val[(size_t)k] += 100;
    return A;
}

static Mat tets(int nx, int ny, int nz, bool quad) // 6 tets per cell; the nodes in a random order
{
    const int s = quad ? 2 : 1, mx = s * nx + 1, my = s * ny + 1, mz = s * nz + 1, nn = mx * my * mz;
    std::vector<int> name((size_t)nn), el;
    for (int i = 0; i < nn; i++) name[(size_t)i] = i;
    uint32_t r = 7;
    for (int i = nn - 1; i > 0; i--) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; std::swap(name[(size_t)i], name[r % (uint32_t)(i + 1)]); }
    auto id = [&](int x, int y, int z) { return name[(size_t)(x + mx * (y + my * z))]; };
    std::vector<double> xyz(3 * (size_t)nn);
    std::vector<char> fixed((size_t)nn, 0);
    for (int z = 0; z < mz; z++) for (int y = 0; y < my; y++) for (int x = 0; x < mx; x++) {
        const int i = id(x, y, z);
        xyz[3 * (size_t)i] = (double)x / s; xyz[3 * (size_t)i + 1] = (double)y / s; xyz[3 * (size_t)i + 2] = (double)z / s;
        fixed[(size_t)i] = x == 0;
    }
    static const int pm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++)
        for (auto &p : pm) {
            int c[4][3] = {{s * x, s * y, s * z}};
            for (int q = 0; q < 3; q++) { for (int d = 0; d < 3; d++) c[q + 1][d] = c[q][d]; c[q + 1][p[q]] += s; }
            for (auto &a : c) el.push_back(id(a[0], a[1], a[2]));
            static const int ed[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
            if (quad) for (auto &e : ed) el.push_back(id((c[e[0]][0] + c[e[1]][0]) / 2, (c[e[0]][1] + c[e[1]][1]) / 2, (c[e[0]][2] + c[e[1]][2]) / 2));
        }
    return assemble(nn, quad ? 10 : 4, el, xyz, fixed);
}

static Mat sheet(int nx, int ny) // two 6-node triangles per cell, random values with a dominant diagonal
{
    const int mx = 2 * nx + 1, my = 2 * ny + 1, nn = mx * my;
    std::vector<std::vector<int>> nb((size_t)nn);
    for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++)
        for (int t = 0; t < 2; t++) {
            int v[6], k = 0;
            for (int b = 0; b < 3; b++) for (int a = 0; a + b < 3; a++) v[k++] = t ? 2 * x + 2 - a + mx * (2 * y + 2 - b) : 2 * x + a + mx * (2 * y + b);
            for (int a : v) for (int b : v) nb[(size_t)a].push_back(b);
        }
    std::vector<int> dof(1, 0);
    for (int i = 0; i < nn; i++) dof.push_back(dof.back() + (i % mx % 2 == 0 && i / mx % 2 == 0 ? 9 : 6));
    Mat A;
    A.n = dof.back();
    A.ptr.assign(1, 0);
    for (int i = 0; i < nn; i++) {
        auto &q = nb[(size_t)i];
        std::sort(q.begin(), q.end());
        q.erase(std::unique(q.begin(), q.end()), q.end());
        for (int r = dof[(size_t)i]; r < dof[(size_t)i + 1]; r++) {
            double sum = 0;
            size_t diag = 0;
            for (int j : q) for (int c = dof[(size_t)j]; c < dof[(size_t)j + 1]; c++) {
                const uint32_t lo = (uint32_t)std::min(r, c), hi = (uint32_t)std::max(r, c);
                uint32_t h = (lo * 73856093u) ^ (hi * 19349663u);
                h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
                const double v = c == r ? 0 : (double)h / 4294967296.0 - 0.5;
                if (c == r) diag = A.val.size();
                sum += std::abs(v);
                A.col.push_back(c); A.val.push_back(v);
            }
            A.val[diag] = 1.01 * sum;
            A.ptr.push_back((int)A.col.size());
        }
    }
    return A;
}

static Mat grid(int mx, int my, int mz) // one unknown per node, coupled with its 26 neighbours: a coarse heat matrix
{
    Mat A;
    A.n = mx * my * mz;
    A.ptr.assign(1, 0);
    for (int z = 0; z < mz; z++) for (int y = 0; y < my; y++) for (int x = 0; x < mx; x++) {
        for (int c = std::max(0, z - 1); c <= std::min(mz - 1, z + 1); c++)
            for (int b = std::max(0, y - 1); b <= std::min(my - 1, y + 1); b++)
                for (int a = std::max(0, x - 1); a <= std::min(mx - 1, x + 1); a++) {
                    A.col.push_back(a + mx * (b + my * c));
                    A.val.push_back(a == x && b == y && c == z ? 1.01 : -1.0 / 26);
                }
        A.ptr.push_back((int)A.col.size());
    }
    return A;
}

static Mat loose(int mx, int my, int mz)
{
    const Mat G = grid(mx, my, mz), H = grid(mx, my, 1);
    const int all = 2 * G.n + H.n + 50, hub = all, reach = all / 6;
    Mat A;
    A.n = all + 1;
    A.ptr.assign(1, 0);
    auto add = [&](const Mat &m) {
        const int at = (int)A.ptr.size() - 1;
        for (int i = 0; i < m.n; i++) {
            for (int k = m.ptr[(size_t)i]; k < m.ptr[(size_t)i + 1]; k++) { A.col.push_back(at + m.col[(size_t)k]); A.val.push_back(m.val[(size_t)k]); }
            if (at + i < reach) { A.col.push_back(hub); A.val.push_back(-1e-6); }
            A.ptr.push_back((int)A.col.size());
        }
    };
    add(G); add(H); add(G);
    for (int i = all - 50; i < all; i++) { A.col.push_back(i); A.val.push_back(1); A.ptr.push_back((int)A.col.size()); }
    for (int i = 0; i < reach; i++) { A.col.push_back(i); A.val.push_back(-1e-6); }
    A.col.push_back(hub); A.val.push_back(1);
    A.ptr.push_back((int)A.col.size());
    return A;
}

static Mat matrix(const std::string &name)
{
    int x = 1, y = 1, z = 1;
    sscanf(name.c_str() + name.find(':') + 1, "%dx%dx%d", &x, &y, &z);
    return name[0] == 'l' ? loose(x, y, z) : name[0] == 's' ? sheet(x, y) : name[0] == 'g' ? grid(x, y, z) : tets(x, y, z, name.compare(0, 5, "tet10") == 0);
}

static int errors = 0;
static bool quick = false; // -q: times of analyze() and factor(), one solve as the check
static void expect(bool ok, const char *what) { if (!ok) { printf("   ERROR: %s\n", what); errors++; } }

template <class T> static void run(const Mat &A, const char *name)
{
    const int n = A.n;
    std::vector<double> b((size_t)n * 16);
    for (size_t i = 0; i < b.size(); i++) b[i] = std::sin(1.0 + 0.37 * (double)(i % 100003));
    std::vector<double> ref[5];
    std::vector<float> piv;
    for (int nt : {1, 4}) {
        SpChol<T> L;
        double t = 0, ta = 1e9;
        for (int r = 0; r < (n < 5000 ? 20 : 1); r++) {
            t = now();
            L.analyze(n, A.ptr.data(), A.col.data(), CholTeam::omp, nt);
            ta = std::min(ta, now() - t);
        }
        double tf = 1e9, first = 0;
        bool ok = true;
        for (int r = 0; r < 4; r++) {
            t = now();
            ok = L.factor(A.ptr.data(), A.col.data(), A.val.data(), 0, CholTeam::omp, nt) && ok;
            const double d = now() - t;
            if (!r) first = d; else tf = std::min(tf, d);
        }
        expect(ok, "factor() refuses a positive definite matrix");
        printf("%-16s %-6s %dT  n %d  nnz(L) %.1f M  %.2f Gflop | analyze %.2f  factor %.2f (first %.2f, %.1f GF/s)  solve", name, sizeof(T) == 4 ? "float" : "double", nt,
               n, L.nnz() / 1e6, L.flops() / 1e9, ta, tf, first, L.flops() / tf / 1e6);
        std::vector<double> x(b.size());
        typename SpChol<T>::Work w;
        int c = 0;
        double worst = 0;
        for (int k : {1, 3, 8, 12, 16}) {
            if (quick && k > 1) break;
            double ts = 1e9;
            for (int r = 0; r < (quick ? 1 : 5); r++) {
                t = now();
                L.solve(k, b.data(), n, x.data(), n, w, CholTeam::omp, nt);
                ts = std::min(ts, now() - t);
            }
            printf(" %d: %.2f", k, ts);
            for (int j = 0; j < k; j++) {
                double rr = 0, bb = 0, xx = 0;
                for (int i = 0; i < n; i++) {
                    double s = b[(size_t)i + (size_t)j * n], q = std::abs(s);
                    bb = std::max(bb, q);
                    for (int p = A.ptr[(size_t)i]; p < A.ptr[(size_t)i + 1]; p++) s -= A.val[(size_t)p] * x[(size_t)A.col[(size_t)p] + (size_t)j * n];
                    rr = std::max(rr, std::abs(s));
                    xx = std::max(xx, std::abs(x[(size_t)i + (size_t)j * n]));
                }
                worst = std::max(worst, rr / (bb + xx)); // |A| is about 1
            }
            x.resize(b.size());
            std::vector<double> y(x.begin(), x.begin() + (std::ptrdiff_t)n * k);
            if (nt == 1) ref[c] = y;
            else if (!ref[c].empty()) expect(!std::memcmp(y.data(), ref[c].data(), y.size() * 8), "4 threads give other bits than 1");
            c++;
        }
        const double entries = (double)L.nnz() * sizeof(T);
        printf("  ms | residual %.1e  L %.0f MB, stored %.0f, peak %.0f = %.2f L\n", worst, entries / 1e6, L.bytes() / 1e6, L.peak() / 1e6, L.peak() / entries);
        fflush(stdout);
        expect(worst < (sizeof(T) == 4 ? 1e-3 : 1e-9), "large residual");
        const std::vector<float> &p = L.pivots();
        for (float q : p) if (!(q > 0 && q <= 1.001f)) { expect(false, "a pivot ratio outside (0, 1]"); break; }
        if (nt == 1) piv = p; else expect(piv == p, "4 threads give other pivots than 1");
        // a matrix that is not definite, then the good one again
        std::vector<double> v = A.val;
        const int bad = n / 3;
        for (int k = A.ptr[(size_t)bad]; k < A.ptr[(size_t)bad + 1]; k++) if (A.col[(size_t)k] == bad) v[(size_t)k] = -v[(size_t)k];
        expect(!L.factor(A.ptr.data(), A.col.data(), v.data(), 0, CholTeam::omp, nt), "factor() takes an indefinite matrix");
        expect(L.bad_row() >= 0 && L.pivots()[(size_t)L.bad_row()] <= 0, "bad_row() has no bad pivot");
        expect(L.factor(A.ptr.data(), A.col.data(), A.val.data(), 0, CholTeam::omp, nt), "factor() after a failed one");
        L.solve(1, b.data(), n, x.data(), n, w, CholTeam::omp, nt);
        expect(!std::memcmp(x.data(), ref[0].data(), (size_t)n * 8), "another answer after a failed factor()");
    }
    { // a pattern that is not symmetric: one row without its couplings
        const int bad = n / 3;
        std::vector<int> p(1, 0), c;
        for (int i = 0; i < n; i++) {
            for (int k = A.ptr[(size_t)i]; k < A.ptr[(size_t)i + 1]; k++) if (i != bad || A.col[(size_t)k] == i) c.push_back(A.col[(size_t)k]);
            p.push_back((int)c.size());
        }
        for (int nt : {1, 4}) {
            SpChol<T> L;
            bool refused = false;
            try { L.analyze(n, p.data(), c.data(), CholTeam::omp, nt); } catch (const std::exception &) { refused = true; }
            expect(refused, "analyze() takes a pattern that is not symmetric");
        }
    }
    // the same matrix in blocks
    std::vector<int> at, bp(1, 0), bc, of((size_t)n);
    for (int i = 0; i < n; i++) {
        const int len = A.ptr[(size_t)i + 1] - A.ptr[(size_t)i];
        if (!i || A.ptr[(size_t)i] - A.ptr[(size_t)i - 1] != len || std::memcmp(&A.col[(size_t)A.ptr[(size_t)i]], &A.col[(size_t)A.ptr[(size_t)i - 1]], (size_t)len * sizeof(int))) at.push_back(i);
        of[(size_t)i] = (int)at.size() - 1;
    }
    const int nb = (int)at.size();
    at.push_back(n);
    for (int g = 0; g < nb; g++) {
        for (int k = A.ptr[(size_t)at[(size_t)g]], e = A.ptr[(size_t)at[(size_t)g] + 1]; k < e; k += at[(size_t)bc.back() + 1] - at[(size_t)bc.back()]) bc.push_back(of[(size_t)A.col[(size_t)k]]);
        bp.push_back((int)bc.size());
    }
    SpChol<T> L;
    double t = now();
    L.analyze(nb, at.data(), bp.data(), bc.data(), CholTeam::omp, 4);
    const double ta = now() - t;
    bool ok = L.factor(at.data(), bp.data(), bc.data(), A.val.data(), 0, CholTeam::omp, 4);
    t = now();
    ok = L.factor(at.data(), bp.data(), bc.data(), A.val.data(), 0, CholTeam::omp, 4) && ok;
    const double tf = now() - t;
    expect(ok, "factor() refuses the matrix in blocks");
    typename SpChol<T>::Work w;
    std::vector<double> x((size_t)n);
    L.solve(1, b.data(), n, x.data(), n, w, CholTeam::omp, 4);
    double d = 0, m = 0;
    for (size_t i = 0; i < (size_t)n; i++) { d = std::max(d, std::abs(x[i] - ref[0][i])); m = std::max(m, std::abs(x[i])); }
    printf("%-16s %-6s 4T  in %d blocks: analyze %.1f  factor %.1f ms, solution off by %.1e\n", name, sizeof(T) == 4 ? "float" : "double", nb, ta, tf, d / m);
    expect(sizeof(T) == 4 || d < 1e-7 * m, "another answer from the matrix in blocks");
}

#ifndef FS_CHOL_TUNE
int main(int argc, char **argv)
{
    std::vector<std::string> cases(argv + 1, argv + argc);
    if (!cases.empty() && cases[0] == "-q") { quick = true; cases.erase(cases.begin()); }
    if (cases.empty()) cases = {"tet10:2x2x2", "tet10:1x1x1", "tet4:9x9x9", "sheet:12x9", "tet10:18x18x18", "tet10:75x75x1", "tet4:26x26x26", "sheet:110x110", "loose:18x18x18"};
    for (const std::string &c : cases) {
        const Mat A = matrix(c);
        run<float>(A, c.c_str());
        run<double>(A, c.c_str());
    }
    printf(errors ? "%d ERRORS\n" : "all right\n", errors);
    return errors != 0;
}
#endif
