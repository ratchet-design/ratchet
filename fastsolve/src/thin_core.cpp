#include "thin_core.hpp"

#include "simd.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <omp.h>
#include <type_traits>

#include "memtrack.hpp"

namespace fs::thin {

void lap(const char *what)
{
    static const bool on = std::getenv("FS_THIN_TIMES") != nullptr;
    if (!on) return;
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const auto p = mem::proc();
    std::fprintf(stderr, "  %-22s %7.1f ms  %6.0f MB now, %6.0f MB at most\n", what, 1e3 * std::chrono::duration<double>(now - last).count(), p.ws, p.peak_ws);
    last = now;
}

// ---------------------------------------------------------------- conditions
void Conditions::define(int i, Row r, double b)
{
    made_[(size_t)i] = (int)list_.size();
    list_.push_back({i, std::move(r), b});
}

// An expression only holds unknowns that were free when it was made, so those that lost their freedom since then are
// replaced in the order they were made.
Row Conditions::reduce(const Row &r, double &b) const
{
    std::map<int, double> free_part;
    std::map<int, double> todo; // by place in list_
    auto put = [&](int i, double a) {
        const int k = made_[(size_t)i];
        (k < 0 ? free_part[i] : todo[k]) += a;
    };
    for (const auto &t : r) put(t.first, t.second);
    while (!todo.empty()) {
        const auto it = todo.begin();
        const Made &m = list_[(size_t)it->first];
        const double a = it->second;
        todo.erase(it);
        b -= a * m.b;
        for (const auto &t : m.r) put(t.first, a * t.second);
    }
    Row o;
    for (const auto &t : free_part)
        if (t.second != 0) o.push_back(t);
    return o;
}

void Conditions::add(const Row &r, double b, int prefer, const std::string &what)
{
    double size = 0, part = std::fabs(b);
    for (const auto &t : r) size = std::max(size, std::fabs(t.second));
    double c = b;
    const Row f = reduce(r, c);
    part = std::max(part, std::fabs(c - b));
    double big = 0;
    int at = -1;
    for (size_t k = 0; k < f.size(); k++)
        if (std::fabs(f[k].second) > big) { big = std::fabs(f[k].second); at = (int)k; }
    if (!(big > 1e-9 * size)) {
        if (std::fabs(c) > 1e-6 * part) fail(what);
        return;
    }
    for (size_t k = 0; k < f.size(); k++)
        if (f[k].first == prefer && std::fabs(f[k].second) > 1e-3 * big) at = (int)k;
    Row e;
    const double p = f[(size_t)at].second;
    for (size_t k = 0; k < f.size(); k++)
        if ((int)k != at && std::fabs(f[k].second) > 1e-15 * big) e.push_back({f[k].first, -f[k].second / p});
    define(f[(size_t)at].first, std::move(e), c / p);
}

void Conditions::finish()
{
    // backwards: the later expressions are already in free unknowns only
    std::vector<Row> full(list_.size());
    Vec b(list_.size(), 0.0);
    std::map<int, double> acc;
    for (int k = (int)list_.size() - 1; k >= 0; k--) {
        const Made &m = list_[(size_t)k];
        acc.clear();
        b[(size_t)k] = m.b;
        for (const auto &t : m.r) {
            const int j = made_[(size_t)t.first];
            if (j < 0) { acc[t.first] += t.second; continue; }
            b[(size_t)k] += t.second * b[(size_t)j];
            for (const auto &s : full[(size_t)j]) acc[s.first] += t.second * s.second;
        }
        for (const auto &t : acc)
            if (t.second != 0) full[(size_t)k].push_back(t);
    }
    std::vector<int> q(n, -1);
    free_of.clear();
    free_of.reserve((size_t)n);
    for (int i = 0; i < n; i++)
        if (free(i)) { q[(size_t)i] = (int)free_of.size(); free_of.push_back(i); }
    nq = (int)free_of.size();
    ptr.resize((size_t)n + 1);
    ptr[0] = 0;
    for (int i = 0; i < n; i++) ptr[(size_t)i + 1] = ptr[(size_t)i] + (free(i) ? 1 : (int)full[(size_t)made_[(size_t)i]].size());
    col.resize((size_t)ptr[(size_t)n]);
    val.resize((size_t)ptr[(size_t)n]);
    u0.resize((size_t)n);
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (int i = 0; i < n; i++) {
        const int k = made_[(size_t)i];
        size_t o = (size_t)ptr[(size_t)i];
        u0[(size_t)i] = k < 0 ? 0.0 : b[(size_t)k];
        if (k < 0) { col[o] = q[(size_t)i]; val[o] = 1.0; }
        else
            for (const auto &t : full[(size_t)k]) { col[o] = q[(size_t)t.first]; val[o++] = t.second; }
    }
}

void Conditions::expand(const double *q, double *u, bool offset) const
{
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (int i = 0; i < n; i++) {
        double s = offset ? u0[(size_t)i] : 0.0;
        for (int k = ptr[(size_t)i]; k < ptr[(size_t)i + 1]; k++) s += val[(size_t)k] * q[col[(size_t)k]];
        u[i] = s;
    }
}

void Conditions::gather(const double *f, double *fq) const
{
    std::fill(fq, fq + nq, 0.0);
    for (int i = 0; i < n; i++)
        if (f[i] != 0)
            for (int k = ptr[(size_t)i]; k < ptr[(size_t)i + 1]; k++) fq[col[(size_t)k]] += val[(size_t)k] * f[i];
}

// ---------------------------------------------------------------- matrix
// y = the rows of block b times x; t takes the entries of x in its columns, side by side.
static void block_times(const Sym &A, const double *val, int b, const double *x, std::vector<double> &t, double *y)
{
    const int i0 = A.first[(size_t)b], rows = A.first[(size_t)b + 1] - i0, w = A.ptr[(size_t)i0 + 1] - A.ptr[(size_t)i0];
    if ((int)t.size() < w + 4) t.resize((size_t)w + 64);
    double *o = t.data();
    for (int k = A.bp[(size_t)b]; k < A.bp[(size_t)b + 1]; k++) {
        const int j = A.bc[(size_t)k];
        for (int i = A.first[(size_t)j]; i < A.first[(size_t)j + 1]; i++) *o++ = x[i];
    }
    const double *v = val + A.ptr[(size_t)i0], *s = t.data();
    int r = 0;
    for (; r + 3 <= rows; r += 3, v += 3 * (std::ptrdiff_t)w) {
        const double *v1 = v + w, *v2 = v1 + w;
        __m256d a[6];
        for (auto &q : a) q = _mm256_setzero_pd();
        int j = 0;
        for (; j + 8 <= w; j += 8) {
            const __m256d p = _mm256_loadu_pd(s + j), q = _mm256_loadu_pd(s + j + 4);
            a[0] = _mm256_fmadd_pd(_mm256_loadu_pd(v + j), p, a[0]);
            a[1] = _mm256_fmadd_pd(_mm256_loadu_pd(v1 + j), p, a[1]);
            a[2] = _mm256_fmadd_pd(_mm256_loadu_pd(v2 + j), p, a[2]);
            a[3] = _mm256_fmadd_pd(_mm256_loadu_pd(v + j + 4), q, a[3]);
            a[4] = _mm256_fmadd_pd(_mm256_loadu_pd(v1 + j + 4), q, a[4]);
            a[5] = _mm256_fmadd_pd(_mm256_loadu_pd(v2 + j + 4), q, a[5]);
        }
        double sum[3];
        for (int c = 0; c < 3; c++) {
            alignas(32) double e[4];
            _mm256_store_pd(e, _mm256_add_pd(a[c], a[c + 3]));
            sum[c] = e[0] + e[1] + e[2] + e[3];
        }
        for (; j < w; j++) { sum[0] += v[j] * s[j]; sum[1] += v1[j] * s[j]; sum[2] += v2[j] * s[j]; }
        for (int c = 0; c < 3; c++) y[r + c] = sum[c];
    }
    for (; r < rows; r++, v += w) {
        double sum = 0;
        for (int j = 0; j < w; j++) sum += v[j] * s[j];
        y[r] = sum;
    }
}

void Slim::apply(const double *x, double *y, int k) const
{
    constexpr int W = 4;
    NoInitVec<double> t;
    t.resize((size_t)n * W);
    for (int c0 = 0; c0 < k; c0 += W) { // four vectors at a time, side by side: one pass over the matrix
        const int w = std::min(W, k - c0);
        const double *xc = x + (size_t)c0 * (size_t)n;
        double *yc = y + (size_t)c0 * (size_t)n, *tp = t.data();
#pragma omp parallel if (n > 2000)
        {
#pragma omp for schedule(static)
            for (int i = 0; i < n; i++)
                for (int c = 0; c < W; c++) tp[W * (size_t)i + (size_t)c] = c < w ? xc[(size_t)c * (size_t)n + (size_t)i] : 0.0;
#pragma omp for schedule(static)
            for (int g = 0; g < (int)row.size() - 1; g++) {
                const int i0 = row[(size_t)g], rows = row[(size_t)g + 1] - i0;
                __m256d a[3] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
                if (rows == 3)
                    for (int q = ptr[(size_t)g]; q < ptr[(size_t)g + 1]; q++) {
                        const __m256d v = _mm256_broadcast_sd(&val[(size_t)q]);
                        const double *tq = tp + W * (size_t)col[(size_t)q];
                        a[0] = _mm256_fmadd_pd(v, _mm256_loadu_pd(tq), a[0]);
                        a[1] = _mm256_fmadd_pd(v, _mm256_loadu_pd(tq + W), a[1]);
                        a[2] = _mm256_fmadd_pd(v, _mm256_loadu_pd(tq + 2 * W), a[2]);
                    }
                else
                    for (int q = ptr[(size_t)g]; q < ptr[(size_t)g + 1]; q++)
                        a[0] = _mm256_fmadd_pd(_mm256_broadcast_sd(&val[(size_t)q]), _mm256_loadu_pd(tp + W * (size_t)col[(size_t)q]), a[0]);
                for (int r = 0; r < rows; r++) {
                    alignas(32) double o[W];
                    _mm256_store_pd(o, a[r]);
                    for (int c = 0; c < w; c++) yc[(size_t)c * (size_t)n + (size_t)(i0 + r)] = o[c];
                }
            }
        }
    }
}

void Sym::apply(const double *x, double *y) const
{
    if (!bc.empty()) {
#pragma omp parallel if (n > 2000)
        {
            std::vector<double> t;
#pragma omp for schedule(static)
            for (int b = 0; b < (int)first.size() - 1; b++) block_times(*this, val.data(), b, x, t, y + first[(size_t)b]);
        }
        return;
    }
#pragma omp parallel for schedule(static) if (n > 2000)
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int k = ptr[(size_t)i]; k < ptr[(size_t)i + 1]; k++) s += val[(size_t)k] * x[col[(size_t)k]];
        y[i] = s;
    }
}

void Sym::apply(const double *x, double *y, int k) const
{
    constexpr int W = 4;
    if (k < 2) { if (k == 1) apply(x, y); return; }
    NoInitVec<double> t;
    t.resize((size_t)n * W);
    for (int c0 = 0; c0 < k; c0 += W) { // four vectors at a time, side by side: one pass over the matrix
        const int w = std::min(W, k - c0);
        const double *xc = x + (size_t)c0 * (size_t)n;
        double *yc = y + (size_t)c0 * (size_t)n, *tp = t.data();
#pragma omp parallel if (n > 2000)
        {
#pragma omp for schedule(static)
            for (int i = 0; i < n; i++)
                for (int c = 0; c < W; c++) tp[W * (size_t)i + (size_t)c] = c < w ? xc[(size_t)c * (size_t)n + (size_t)i] : 0.0;
            if (!bc.empty()) {
                std::vector<double> s; // the entries of the vectors in the columns of a block, side by side
#pragma omp for schedule(static)
                for (int b = 0; b < (int)first.size() - 1; b++) {
                    const int i0 = first[(size_t)b], i1 = first[(size_t)b + 1], wide = ptr[(size_t)i0 + 1] - ptr[(size_t)i0];
                    if (s.size() < W * (size_t)wide) s.resize(W * (size_t)wide + 256);
                    double *o = s.data();
                    for (int q = bp[(size_t)b]; q < bp[(size_t)b + 1]; q++) {
                        const int j = bc[(size_t)q], len = W * (first[(size_t)j + 1] - first[(size_t)j]);
                        std::copy(tp + W * (size_t)first[(size_t)j], tp + W * (size_t)first[(size_t)j] + len, o);
                        o += len;
                    }
                    for (int i = i0; i < i1; i++) {
                        const double *v = val.data() + ptr[(size_t)i], *sp = s.data();
                        __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
                        int j = 0;
                        for (; j + 4 <= wide; j += 4) {
                            a0 = _mm256_fmadd_pd(_mm256_broadcast_sd(v + j), _mm256_loadu_pd(sp + W * j), a0);
                            a1 = _mm256_fmadd_pd(_mm256_broadcast_sd(v + j + 1), _mm256_loadu_pd(sp + W * j + 4), a1);
                            a2 = _mm256_fmadd_pd(_mm256_broadcast_sd(v + j + 2), _mm256_loadu_pd(sp + W * j + 8), a2);
                            a3 = _mm256_fmadd_pd(_mm256_broadcast_sd(v + j + 3), _mm256_loadu_pd(sp + W * j + 12), a3);
                        }
                        for (; j < wide; j++) a0 = _mm256_fmadd_pd(_mm256_broadcast_sd(v + j), _mm256_loadu_pd(sp + W * j), a0);
                        alignas(32) double r[W];
                        _mm256_store_pd(r, _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
                        for (int c = 0; c < w; c++) yc[(size_t)c * (size_t)n + (size_t)i] = r[c];
                    }
                }
            } else {
#pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                double r[W] = {0.0, 0.0, 0.0, 0.0};
                for (int q = ptr[(size_t)i]; q < ptr[(size_t)i + 1]; q++) {
                    const double v = val[(size_t)q], *tq = tp + W * (size_t)col[(size_t)q];
#pragma omp simd
                    for (int c = 0; c < W; c++) r[c] += v * tq[c];
                }
                for (int c = 0; c < w; c++) yc[(size_t)c * (size_t)n + (size_t)i] = r[c];
            }
            }
        }
    }
}

// The free unknowns element e touches, sorted.
static void touched(const Elements &el, const Conditions &c, int e, std::vector<int> &q)
{
    q.clear();
    const int *d = el.dofs(e);
    for (int a = 0; a < el.size(e); a++)
        for (int k = c.ptr[(size_t)d[a]]; k < c.ptr[(size_t)d[a] + 1]; k++) q.push_back(c.col[(size_t)k]);
    // mostly some ascending runs, one behind the other
    for (size_t i = 1; i < q.size(); i++) {
        const int v = q[i];
        size_t k = i;
        for (; k > 0 && q[k - 1] > v; k--) q[k] = q[k - 1];
        q[k] = v;
        if (i == 200) { std::sort(q.begin(), q.end()); break; }
    }
    q.erase(std::unique(q.begin(), q.end()), q.end());
}

void reduced_pattern(const Elements &el, const Conditions &c, Sym &A)
{
    const int ne = el.count(), n = c.nq;
    // Unknowns that follow each other and appear in the same elements have the same columns: they are one block. A block
    // begins where the list of some element begins, ends or jumps.
    std::vector<char> cut((size_t)n + 1, 0);
    std::vector<int> &block = A.block;
    block.resize((size_t)n);
    A.ep.assign((size_t)ne + 1, 0);
#pragma omp parallel
    {
        std::vector<int> t, size, mine;
        NoInitVec<int> q;
        q.reserve(el.dof.size() / (size_t)omp_get_num_threads() + 1000);
        auto mark = [&](int i) {
            char &o = cut[(size_t)i];
#pragma omp atomic write
            o = 1;
        };
        int from = ne;
#pragma omp for schedule(static)
        for (int e = 0; e < ne; e++) {
            from = std::min(from, e);
            touched(el, c, e, t);
            size.push_back((int)t.size());
            q.insert(q.end(), t.begin(), t.end());
            for (size_t k = 0; k < t.size(); k++) {
                if (k > 0 && t[k - 1] == t[k] - 1) continue;
                mark(t[k]);
                if (k > 0) mark(t[k - 1] + 1);
            }
            if (!t.empty()) mark(t.back() + 1);
        }
#pragma omp single
        {
            A.first.assign(1, 0);
            for (int i = 0; i < n; i++) {
                if (i > 0 && cut[(size_t)i]) A.first.push_back(i);
                block[(size_t)i] = (int)A.first.size() - 1;
            }
            if (n > 0) A.first.push_back(n);
        }
        size_t k = 0;
        for (size_t j = 0; j < size.size(); j++) {
            const size_t end = k + (size_t)size[j], had = mine.size();
            while (k < end) {
                const int b = block[(size_t)q[k]];
                mine.push_back(b);
                k += (size_t)(A.first[(size_t)b + 1] - A.first[(size_t)b]);
            }
            A.ep[(size_t)from + j + 1] = (int)(mine.size() - had);
        }
#pragma omp barrier
#pragma omp single
        {
            for (int e = 0; e < ne; e++) A.ep[(size_t)e + 1] += A.ep[(size_t)e];
            A.eb.resize((size_t)A.ep[(size_t)ne]);
        }
        if (!mine.empty()) std::copy(mine.begin(), mine.end(), A.eb.begin() + A.ep[(size_t)from]);
    }
    const int nb = (int)A.first.size() - 1;
    std::vector<int> &rp = A.rp, &re = A.re;
    rp.assign((size_t)nb + 1, 0);
    re.resize(A.eb.size());
    for (int b : A.eb) rp[(size_t)b + 1]++;
    for (int b = 0; b < nb; b++) rp[(size_t)b + 1] += rp[(size_t)b];
    {
        std::vector<int> at(rp.begin(), rp.end() - 1);
        for (int e = 0; e < ne; e++)
            for (int k = A.ep[(size_t)e]; k < A.ep[(size_t)e + 1]; k++) re[(size_t)at[(size_t)A.eb[(size_t)k]]++] = e;
    }
    // The order of the matrices: the sheet cut into 8 runs of elements should have few blocks between them, or the elements
    // are taken in the order in which they hang together.
    A.order.resize((size_t)ne);
    std::iota(A.order.begin(), A.order.end(), 0);
    int across = 0;
    for (int b = 0; b < nb; b++) {
        const int r0 = rp[(size_t)b], r1 = rp[(size_t)b + 1];
        across += r1 > r0 && re[(size_t)r0] / (ne / 8 + 1) != re[(size_t)r1 - 1] / (ne / 8 + 1);
    }
    if (across > nb / 20) {
        std::vector<char> in((size_t)ne, 0), done((size_t)nb, 0);
        size_t k = 0;
        A.order.clear();
        for (int s = 0; s < ne; s++) {
            if (in[(size_t)s]) continue;
            in[(size_t)s] = 1;
            A.order.push_back(s);
            for (; k < A.order.size(); k++) {
                const int e = A.order[k];
                for (int j = A.ep[(size_t)e]; j < A.ep[(size_t)e + 1]; j++) {
                    const int b = A.eb[(size_t)j];
                    if (done[(size_t)b]) continue;
                    done[(size_t)b] = 1;
                    for (int r = rp[(size_t)b]; r < rp[(size_t)b + 1]; r++)
                        if (!in[(size_t)re[(size_t)r]]) { in[(size_t)re[(size_t)r]] = 1; A.order.push_back(re[(size_t)r]); }
                }
            }
        }
    }
    // block columns
    A.bp.assign((size_t)nb + 1, 0);
    A.ptr.assign((size_t)n + 1, 0);
    std::vector<int> width((size_t)nb);
#pragma omp parallel
    {
        std::vector<int> mark((size_t)nb, -1), v, mine;
        mine.reserve((size_t)nb * 16 / (size_t)omp_get_num_threads() + 1000);
        int from = nb;
#pragma omp for schedule(static)
        for (int b = 0; b < nb; b++) {
            from = std::min(from, b);
            v.assign(1, b);
            mark[(size_t)b] = b;
            int w = A.first[(size_t)b + 1] - A.first[(size_t)b];
            for (int k = rp[(size_t)b]; k < rp[(size_t)b + 1]; k++)
                for (int j = A.ep[(size_t)re[(size_t)k]]; j < A.ep[(size_t)re[(size_t)k] + 1]; j++) {
                    const int o = A.eb[(size_t)j];
                    if (mark[(size_t)o] == b) continue;
                    mark[(size_t)o] = b;
                    v.push_back(o);
                    w += A.first[(size_t)o + 1] - A.first[(size_t)o];
                }
            std::sort(v.begin(), v.end());
            mine.insert(mine.end(), v.begin(), v.end());
            A.bp[(size_t)b + 1] = (int)v.size();
            width[(size_t)b] = w;
        }
#pragma omp single
        {
            long long total = 0;
            bool many = false;
            for (int b = 0; b < nb; b++) {
                A.bp[(size_t)b + 1] += A.bp[(size_t)b];
                for (int i = A.first[(size_t)b]; i < A.first[(size_t)b + 1]; i++) {
                    total += width[(size_t)b];
                    many |= total > 2000000000LL;
                    if (!many) A.ptr[(size_t)i + 1] = (int)total;
                }
            }
            A.n = many ? -1 : n;
            if (!many) {
                A.bc.resize((size_t)A.bp[(size_t)nb]);
                A.bo.resize((size_t)A.bp[(size_t)nb]);
            }
        }
        if (A.n >= 0) {
            const int base = A.bp[(size_t)from];
#pragma omp for schedule(static)
            for (int b = 0; b < nb; b++) { // the same share as above
                int w = 0;
                for (int k = A.bp[(size_t)b]; k < A.bp[(size_t)b + 1]; k++) {
                    const int j = A.bc[(size_t)k] = mine[(size_t)(k - base)];
                    A.bo[(size_t)k] = w;
                    w += A.first[(size_t)j + 1] - A.first[(size_t)j];
                }
            }
        }
    }
    if (A.n < 0) refuse("the model has too many shell or beam elements for this solver");
}

namespace {
struct Run { int from, block, off, len; }; // rows from .. of an element matrix belong to rows off .. of a block (its place in the element's list)

// Adds the matrix M (m wide, its part on and above the diagonal) to the rows of those of its blocks that mine() wants.
template <class F> void scatter(const Sym &A, const int *eb, int blocks, const double *M, int m, const std::vector<Run> &runs, double *val, F mine)
{
    int at[64];
    std::vector<int> more;
    int *off = at;
    if (blocks > 64) { more.resize((size_t)blocks); off = more.data(); }
    int last = -1;
    size_t row = 0, wide = 0;
    for (size_t i = 0; i < runs.size(); i++) {
        const Run &r = runs[i];
        const int b = eb[r.block];
        if (!mine(b)) continue;
        if (last != b) { // where the element's blocks begin in the rows of this one
            last = b;
            const int *bc = A.bc.data() + A.bp[(size_t)b], *end = A.bc.data() + A.bp[(size_t)b + 1];
            for (int j = A.half ? r.block : 0; j < blocks; j++) {
                if (blocks > 12) bc = std::lower_bound(bc, end, eb[j]);
                else while (*bc != eb[j]) bc++;
                off[j] = A.bo[(size_t)(bc - A.bc.data())];
            }
            const size_t i0 = (size_t)A.first[(size_t)b];
            row = (size_t)A.ptr[i0];
            wide = (size_t)A.ptr[i0 + 1] - row;
        }
        for (size_t j = 0; j < runs.size(); j++) {
            const Run &q = runs[j];
            if (A.half && q.block < r.block) continue;
            double *o = val + row + (size_t)r.off * wide + (size_t)(off[q.block] + q.off);
            if (j > i) {
                const double *s = M + (size_t)r.from * (size_t)m + (size_t)q.from;
                if (q.len == 3)
                    for (int a = 0; a < r.len; a++, o += wide, s += m) { o[0] += s[0]; o[1] += s[1]; o[2] += s[2]; }
                else
                    for (int a = 0; a < r.len; a++, o += wide, s += m)
                        for (int c = 0; c < q.len; c++) o[c] += s[c];
            } else if (j < i) {
                const double *s = M + (size_t)q.from * (size_t)m + (size_t)r.from;
                if (q.len == 3)
                    for (int a = 0; a < r.len; a++, o += wide) { o[0] += s[a]; o[1] += s[m + a]; o[2] += s[2 * m + a]; }
                else
                    for (int a = 0; a < r.len; a++, o += wide)
                        for (int c = 0; c < q.len; c++) o[c] += s[c * m + a];
            } else
                for (int a = 0; a < r.len; a++, o += wide)
                    for (int c = 0; c < r.len; c++) o[c] += M[(size_t)(r.from + std::min(a, c)) * (size_t)m + (size_t)(r.from + std::max(a, c))];
        }
    }
}
// The matrix of an element in free unknowns, m wide, its part on and above the diagonal, and which of its rows belong to which
// blocks
struct Reduced {
    Vec K, KT, r;
    std::vector<int> at, start;
    std::vector<Run> runs;
    const double *M = nullptr;
    int m = 0;
};
void reduced_element(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Sym &A, int e, Reduced &w)
{
    const int nd = el.size(e), *d = el.dofs(e), *eb = A.eb.data() + A.ep[(size_t)e], blocks = A.ep[(size_t)e + 1] - A.ep[(size_t)e];
    Vec &K = w.K, &KT = w.KT, &r = w.r;
    std::vector<int> &at = w.at, &start = w.start;
    std::vector<Run> &runs = w.runs;
    K.assign((size_t)nd * (size_t)nd, 0.0);
    matrix(e, K.data());
    auto local = [&](int b) {
        int i = 0;
        if (blocks > 12) return (int)(std::lower_bound(eb, eb + blocks, b) - eb);
        while (eb[i] != b) i++;
        return i;
    };
    bool plain = true; // every unknown is a free one or held
    runs.clear();
    int before = -2;
    for (int a = 0; a < nd && plain; a++) {
        const int t = c.ptr[(size_t)d[a]], len = c.ptr[(size_t)d[a] + 1] - t;
        if (len == 0) { before = -2; continue; }
        plain = len == 1 && c.val[(size_t)t] == 1;
        const int q = c.col[(size_t)t], b = A.block[(size_t)q];
        if (q == before + 1 && q > A.first[(size_t)b]) runs.back().len++;
        else runs.push_back({a, local(b), q - A.first[(size_t)b], 1});
        before = q;
    }
    w.M = K.data();
    w.m = nd;
    if (!plain) {
        start.assign(1, 0);
        runs.clear();
        for (int i = 0; i < blocks; i++) {
            const int len = A.first[(size_t)eb[i] + 1] - A.first[(size_t)eb[i]];
            runs.push_back({start.back(), i, 0, len});
            start.push_back(start.back() + len);
        }
        const int nr = start.back();
        at.clear();
        for (int a = 0; a < nd; a++)
            for (int t = c.ptr[(size_t)d[a]]; t < c.ptr[(size_t)d[a] + 1]; t++) {
                const int q = c.col[(size_t)t], b = A.block[(size_t)q];
                at.push_back(start[(size_t)local(b)] + q - A.first[(size_t)b]);
            }
        for (int i = 0; i < nd; i++)
            for (int j = 0; j < i; j++) K[(size_t)i * (size_t)nd + (size_t)j] = K[(size_t)j * (size_t)nd + (size_t)i];
        KT.assign((size_t)nd * (size_t)nr, 0.0);
        for (int i = 0; i < nd; i++) {
            const double *Ki = &K[(size_t)i * (size_t)nd];
            double *o = &KT[(size_t)i * (size_t)nr];
            for (int j = 0, p = 0; j < nd; j++)
                for (int t = c.ptr[(size_t)d[j]]; t < c.ptr[(size_t)d[j] + 1]; t++) o[at[(size_t)p++]] += Ki[j] * c.val[(size_t)t];
        }
        r.assign((size_t)nr * (size_t)nr, 0.0);
        for (int i = 0, p = 0; i < nd; i++)
            for (int t = c.ptr[(size_t)d[i]]; t < c.ptr[(size_t)d[i] + 1]; t++) {
                const double w = c.val[(size_t)t];
                double *o = &r[(size_t)at[(size_t)p++] * (size_t)nr];
                const double *s = &KT[(size_t)i * (size_t)nr];
                for (int j = 0; j < nr; j++) o[j] += w * s[j];
            }
        w.M = r.data();
        w.m = nr;
    }
}
} // namespace

void reduced_values(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Sym &A, NoInitVec<double> &val)
{
    val.resize(A.nnz());
    const int ne = el.count(), nb = (int)A.first.size() - 1;
    // Every thread has a run of elements. It adds their matrices to the blocks that no other run touches, and keeps those
    // with a block between two runs: these blocks are shared out afterwards. Each sum is taken in the order of the
    // elements, whatever the number of threads.
    struct Kept { int e, m; std::vector<Run> runs; size_t at; };
    std::vector<std::vector<Kept>> kept;
    std::vector<Vec> store;
    std::vector<int> cut;
    std::vector<int> owner; // of a block: its thread, -1 none yet, -2 several
    std::vector<char> begun; // of a block with one thread: its rows are set to zero when the first element comes to them
    auto zero = [&](int b) { std::fill(val.begin() + A.ptr[(size_t)A.first[(size_t)b]], val.begin() + A.ptr[(size_t)A.first[(size_t)b + 1]], 0.0); };
#pragma omp parallel
    {
        const int nt = omp_get_num_threads(), me = omp_get_thread_num();
#pragma omp single
        {
            kept.resize((size_t)nt);
            store.resize((size_t)nt);
            cut.resize((size_t)nt + 1);
            for (int t = 0; t <= nt; t++) cut[(size_t)t] = (int)((long long)ne * t / nt);
            owner.assign((size_t)nb, -1);
            begun.assign((size_t)nb, 0);
            for (int t = 0; t < nt; t++)
                for (int k = cut[(size_t)t]; k < cut[(size_t)t + 1]; k++) {
                    const int e = A.order[(size_t)k];
                    for (int j = A.ep[(size_t)e]; j < A.ep[(size_t)e + 1]; j++) {
                        int &o = owner[(size_t)A.eb[(size_t)j]];
                        o = o == -1 || o == t ? t : -2;
                    }
                }
        }
#pragma omp for schedule(static)
        for (int b = 0; b < nb; b++)
            if (owner[(size_t)b] < 0) zero(b);
        Reduced w;
        std::vector<Kept> &keep = kept[(size_t)me];
        Vec &mats = store[(size_t)me];
        for (int k = cut[(size_t)me]; k < cut[(size_t)me + 1]; k++) {
            const int e = A.order[(size_t)k], *eb = A.eb.data() + A.ep[(size_t)e], blocks = A.ep[(size_t)e + 1] - A.ep[(size_t)e];
            if (blocks == 0) continue;
            reduced_element(el, c, matrix, A, e, w);
            const double *M = w.M;
            const int m = w.m;
            const std::vector<Run> &runs = w.runs;
            scatter(A, eb, blocks, M, m, runs, val.data(), [&](int b) {
                if (owner[(size_t)b] != me) return false;
                if (!begun[(size_t)b]) { begun[(size_t)b] = 1; zero(b); }
                return true;
            });
            bool between = false;
            for (int i = 0; i < blocks; i++) between |= owner[(size_t)eb[i]] == -2;
            if (between) {
                keep.push_back({e, m, runs, mats.size()});
                mats.insert(mats.end(), M, M + (size_t)m * (size_t)m);
            }
        }
#pragma omp barrier
        for (int t = 0; t < nt; t++)
            for (const Kept &x : kept[(size_t)t])
                scatter(A, A.eb.data() + A.ep[(size_t)x.e], A.ep[(size_t)x.e + 1] - A.ep[(size_t)x.e], store[(size_t)t].data() + x.at, x.m, x.runs, val.data(),
                        [&](int b) { return owner[(size_t)b] == -2 && (b >> 4) % nt == me; });
    }
}

ElementRows::ElementRows(const Elements &el_, const Conditions &c_, const ElementMatrix &matrix_, const Sym &A_)
    : el(el_), c(c_), matrix(matrix_), A(A_), held((size_t)el_.count()), locks(new std::mutex[LOCKS])
{
    for (size_t e = 0; e < held.size(); e++) held[e].left = A.ep[e + 1] - A.ep[e];
}

void ElementRows::make(int e, double *P) const
{
    static thread_local Reduced w;
    static thread_local std::vector<int> pos;
    reduced_element(el, c, matrix, A, e, w);
    const int *eb = A.eb.data() + A.ep[(size_t)e], blocks = A.ep[(size_t)e + 1] - A.ep[(size_t)e];
    w.start.assign(1, 0);
    for (int i = 0; i < blocks; i++) w.start.push_back(w.start.back() + A.first[(size_t)eb[i] + 1] - A.first[(size_t)eb[i]]);
    pos.assign((size_t)w.m, -1);
    for (const Run &r : w.runs)
        for (int k = 0; k < r.len; k++) pos[(size_t)(r.from + k)] = w.start[(size_t)r.block] + r.off + k;
    std::fill(P, P + packed(w.start.back(), 0), 0.0);
    const size_t m = (size_t)w.m;
    for (size_t i = 0; i < w.runs.size(); i++)
        for (size_t j = i; j < w.runs.size(); j++) {
            const Run &r = w.runs[i], &q = w.runs[j];
            const int p0 = pos[(size_t)r.from], q0 = pos[(size_t)q.from];
            const double *s = w.M + (size_t)r.from * m + (size_t)q.from;
            if (p0 >= q0 + q.len) {
                for (int a = 0; a < r.len; a++, s += m) {
                    double *o = P + packed(p0 + a, q0);
                    for (int b = 0; b < q.len; b++) o[b] += s[b];
                }
            } else if (q0 >= p0 + r.len) {
                for (int b = 0; b < q.len; b++) {
                    double *o = P + packed(q0 + b, p0);
                    for (int a = 0; a < r.len; a++) o[a] += s[(size_t)a * m + (size_t)b];
                }
            } else // a run and itself, or two unknowns that are one free one
                for (int a = 0; a < r.len; a++)
                    for (int b = i == j ? a : 0; b < q.len; b++) {
                        const int x = p0 + a, y = q0 + b;
                        const double v = s[(size_t)a * m + (size_t)b];
                        P[x > y ? packed(x, y) : packed(y, x)] += x == y && r.from + a != q.from + b ? 2 * v : v;
                    }
        }
}

void ElementRows::row(int b, double *v)
{
    const size_t i0 = (size_t)A.first[(size_t)b], wide = (size_t)(A.ptr[i0 + 1] - A.ptr[i0]);
    const int rows = A.first[(size_t)b + 1] - (int)i0;
    std::fill(v, v + (size_t)rows * wide, 0.0);
    for (int k = A.rp[(size_t)b]; k < A.rp[(size_t)b + 1]; k++) { // the elements in their order: the sums are always the same
        const int e = A.re[(size_t)k], *eb = A.eb.data() + A.ep[(size_t)e], blocks = A.ep[(size_t)e + 1] - A.ep[(size_t)e];
        int own = 0, size = 0;
        for (int j = 0; j < blocks; j++) {
            if (eb[j] == b) own = size;
            size += A.first[(size_t)eb[j] + 1] - A.first[(size_t)eb[j]];
        }
        std::lock_guard<std::mutex> lk(locks[(size_t)e % LOCKS]);
        Held &h = held[(size_t)e];
        if (!h.P) {
            h.P.reset(new double[packed(size, 0)]);
            make(e, h.P.get());
        }
        const double *P = h.P.get();
        const int *bc = A.bc.data() + A.bp[(size_t)b], *end = A.bc.data() + A.bp[(size_t)b + 1];
        for (int j = 0, q = 0; j < blocks; j++) { // the block of the element's matrix in the rows of b and the columns of eb[j]
            if (blocks > 12) bc = std::lower_bound(bc, end, eb[j]);
            else while (*bc != eb[j]) bc++;
            const int len = A.first[(size_t)eb[j] + 1] - A.first[(size_t)eb[j]];
            double *o = v + A.bo[(size_t)(bc - A.bc.data())];
            for (int r = 0; r < rows; r++, o += wide) {
                const int p = own + r;
                if (q + len <= p + 1) {
                    const double *s = P + packed(p, q);
                    for (int x = 0; x < len; x++) o[x] += s[x];
                } else
                    for (int x = 0; x < len; x++) o[x] += q + x <= p ? P[packed(p, q + x)] : P[packed(q + x, p)];
            }
            q += len;
        }
        // Whoever asks for a row twice may let an element go early: then it is made again
        if (--h.left <= 0) h.P.reset();
    }
}

// F += K X for 8 columns, K full
static void times8(const double *K, int nd, const double *X, double *F)
{
    for (int i = 0; i < nd; i += 4) {
        const int rows = std::min(4, nd - i);
        __m256d s[4][2];
        for (int r = 0; r < 4; r++)
            for (int h = 0; h < 2; h++) s[r][h] = r < rows ? _mm256_loadu_pd(F + 8 * (i + r) + 4 * h) : _mm256_setzero_pd();
        const double *k[4];
        for (int r = 0; r < 4; r++) k[r] = K + (size_t)(i + std::min(r, rows - 1)) * (size_t)nd;
        for (int j = 0; j < nd; j++) {
            const __m256d a = _mm256_loadu_pd(X + 8 * j), b = _mm256_loadu_pd(X + 8 * j + 4);
            for (int r = 0; r < 4; r++) {
                const __m256d v = _mm256_broadcast_sd(k[r] + j);
                s[r][0] = _mm256_fmadd_pd(v, a, s[r][0]);
                s[r][1] = _mm256_fmadd_pd(v, b, s[r][1]);
            }
        }
        for (int r = 0; r < rows; r++) {
            _mm256_storeu_pd(F + 8 * (i + r), s[r][0]);
            _mm256_storeu_pd(F + 8 * (i + r) + 4, s[r][1]);
        }
    }
}

void add_times(double *K, int nd, const double *x, double *f, int k)
{
    for (int i = 1; i < nd; i++)
        for (int j = 0; j < i; j++) K[(size_t)i * (size_t)nd + (size_t)j] = K[(size_t)j * (size_t)nd + (size_t)i];
    if (k > 1) return times8(K, nd, x, f);
    for (int j = 0; j < nd; j++) {
        const double v = x[j], *Kj = K + (size_t)j * (size_t)nd;
        for (int i = 0; i < nd; i++) f[i] += Kj[i] * v;
    }
}

void element_times(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const ElementTimes &quick, const double *x, double *y, int k)
{
    constexpr int CHUNK = 1024; // elements whose forces are held at once
    const size_t nq = (size_t)c.nq, w = k == 1 ? 1 : ((size_t)k + 7) / 8 * 8;
    const int ne = el.count();
    Vec fe;
    std::vector<size_t> at((size_t)CHUNK + 1, 0);
#pragma omp parallel if (ne > 100)
    {
        Vec K, X, F;
#pragma omp for schedule(static)
        for (int q = 0; q < k; q++) std::fill(y + (size_t)q * nq, y + ((size_t)q + 1) * nq, 0.0);
        for (int e0 = 0; e0 < ne; e0 += CHUNK) {
            const int e1 = std::min(ne, e0 + CHUNK);
#pragma omp single
            {
                for (int e = e0; e < e1; e++) at[(size_t)(e - e0) + 1] = at[(size_t)(e - e0)] + (size_t)el.size(e);
                fe.resize(at[(size_t)(e1 - e0)] * w);
            }
#pragma omp for schedule(static)
            for (int e = e0; e < e1; e++) {
                const int nd = el.size(e), *d = el.dofs(e);
                double *o = &fe[at[(size_t)(e - e0)] * w]; // k forces of an unknown side by side, as in X; from 2 on in eights
                X.assign((size_t)nd * w, 0.0);
                for (int i = 0; i < nd; i++)
                    for (int t = c.ptr[(size_t)d[i]]; t < c.ptr[(size_t)d[i] + 1]; t++) {
                        const double *s = x + c.col[(size_t)t], v = c.val[(size_t)t];
                        for (int q = 0; q < k; q++) X[(size_t)(q / 8 * 8 * nd + (w == 1 ? i : 8 * i + q % 8))] += v * s[(size_t)q * nq];
                    }
                std::fill(o, o + (size_t)nd * w, 0.0);
                const int side = w == 1 ? 1 : 8;
                bool made = false;
                for (size_t g = 0; g < w; g += (size_t)side) {
                    const double *Xg = &X[g * (size_t)nd];
                    double *og = o + g * (size_t)nd;
                    if (!made && quick && quick(e, Xg, og, side)) continue;
                    if (!made) {
                        K.assign((size_t)nd * (size_t)nd, 0.0);
                        matrix(e, K.data());
                        made = true;
                    }
                    add_times(K.data(), nd, Xg, og, side);
                }
            }
#pragma omp for schedule(static)
            for (int q = 0; q < k; q++) { // in the order of the elements: the sums are always the same
                double *yq = y + (size_t)q * nq;
                for (int e = e0; e < e1; e++) {
                    const int nd = el.size(e), *d = el.dofs(e);
                    const double *o = &fe[at[(size_t)(e - e0)] * w] + (w == 1 ? 0 : q / 8 * 8 * nd + q % 8);
                    const int step = w == 1 ? 1 : 8;
                    for (int i = 0; i < nd; i++)
                        for (int t = c.ptr[(size_t)d[i]]; t < c.ptr[(size_t)d[i] + 1]; t++) yq[c.col[(size_t)t]] += c.val[(size_t)t] * o[step * i];
                }
            }
        }
    }
}

Slim element_slim(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Sym &A)
{
    Slim B;
    B.n = A.n;
    ElementRows of(el, c, matrix, A);
    // The blocks in the order in which the elements come to them, so that few elements are held at a time. Each thread takes a
    // run of them and writes a piece of its own.
    const int nb = (int)A.first.size() - 1;
    std::vector<int> list;
    list.reserve((size_t)nb);
    {
        std::vector<char> in((size_t)nb, 0);
        auto put = [&](int b) { if (!in[(size_t)b]) { in[(size_t)b] = 1; list.push_back(b); } };
        for (int e : A.order)
            for (int j = A.ep[(size_t)e]; j < A.ep[(size_t)e + 1]; j++) put(A.eb[(size_t)j]);
        for (int b = 0; b < nb; b++) put(b);
    }
    struct Piece { std::vector<int> row, len, col; std::vector<double> val; };
    std::vector<Piece> piece((size_t)std::max(1, omp_get_max_threads()));
    std::vector<int> g0((size_t)nb + 1, 0), e0((size_t)nb + 1, 0); // where the groups and the entries of a block begin
#pragma omp parallel num_threads((int)piece.size()) if (A.n > 2000)
    {
        std::vector<int> c[3];
        std::vector<double> v[3], all;
        const int me = omp_get_thread_num(), nt = omp_get_num_threads();
        Piece &p = piece[(size_t)me];
        const int k0 = (int)((long long)nb * me / nt), k1 = (int)((long long)nb * (me + 1) / nt);
        for (int k = k0; k < k1; k++) {
            const int b = list[(size_t)k], i0 = A.first[(size_t)b], i1 = A.first[(size_t)b + 1];
            const size_t wide = (size_t)(A.ptr[(size_t)i0 + 1] - A.ptr[(size_t)i0]), had = p.row.size(), used = p.col.size();
            if (all.size() < (size_t)(i1 - i0) * wide) all.resize((size_t)(i1 - i0) * wide);
            of.row(b, all.data());
            auto row = [&](int i, std::vector<int> &col, std::vector<double> &val) { // the entries of row i that are not zero
                col.clear();
                val.clear();
                const double *x = all.data() + (size_t)(i - i0) * wide;
                for (int q = A.bp[(size_t)b]; q < A.bp[(size_t)b + 1]; q++)
                    for (int j = A.first[(size_t)A.bc[(size_t)q]]; j < A.first[(size_t)A.bc[(size_t)q] + 1]; j++, x++)
                        if (*x != 0) { col.push_back(j); val.push_back(*x); }
            };
            for (int i = i0; i < i1;) {
                row(i, c[0], v[0]);
                int same = 1;
                for (; same < 3 && i + same < i1; same++) {
                    row(i + same, c[same], v[same]);
                    bool as = c[same].size() == c[0].size() && v[same] == v[0];
                    for (size_t j = 0; as && j < c[0].size(); j++) as = c[same][j] == c[0][j] + same;
                    if (!as) break;
                }
                if (same < 3) same = 1;
                p.row.push_back(i);
                p.len.push_back((int)c[0].size());
                p.col.insert(p.col.end(), c[0].begin(), c[0].end());
                p.val.insert(p.val.end(), v[0].begin(), v[0].end());
                i += same;
            }
            g0[(size_t)b + 1] = (int)(p.row.size() - had);
            e0[(size_t)b + 1] = (int)(p.col.size() - used);
        }
#pragma omp barrier
#pragma omp single
        {
            for (int b = 0; b < nb; b++) { g0[(size_t)b + 1] += g0[(size_t)b]; e0[(size_t)b + 1] += e0[(size_t)b]; }
            B.row.resize((size_t)g0.back() + 1, A.n);
            B.ptr.resize((size_t)g0.back() + 1);
            B.ptr.back() = e0.back();
            B.col.resize((size_t)e0.back());
            B.val.resize((size_t)e0.back());
        }
        size_t g = 0, used = 0;
        for (int k = k0; k < k1; k++) {
            const size_t b = (size_t)list[(size_t)k], n = (size_t)(e0[b + 1] - e0[b]);
            int at = e0[b];
            for (int r = g0[b]; r < g0[b + 1]; r++, g++) {
                B.row[(size_t)r] = p.row[g];
                B.ptr[(size_t)r] = at;
                at += p.len[g];
            }
            std::copy(p.col.data() + used, p.col.data() + used + n, B.col.data() + e0[b]);
            std::copy(p.val.data() + used, p.val.data() + used + n, B.val.data() + e0[b]);
            used += n;
        }
    }
    return B;
}

void element_forces(const Elements &el, const ElementMatrix &matrix, const Vec &u, Vec &f, const std::vector<int> *some)
{
    f.assign(u.size(), 0.0);
    const int ne = some ? (int)some->size() : el.count();
    std::vector<size_t> at((size_t)ne + 1, 0);
    for (int k = 0; k < ne; k++) at[(size_t)k + 1] = at[(size_t)k] + (size_t)el.size(some ? (*some)[(size_t)k] : k);
    Vec fe(at[(size_t)ne], 0.0);
#pragma omp parallel if (ne > 100)
    {
        Vec K;
#pragma omp for schedule(static)
        for (int k = 0; k < ne; k++) {
            const int e = some ? (*some)[(size_t)k] : k, nd = el.size(e), *d = el.dofs(e);
            K.assign((size_t)nd * (size_t)nd, 0.0);
            matrix(e, K.data());
            double *o = &fe[at[(size_t)k]];
            for (int i = 0; i < nd; i++)
                for (int j = 0; j < nd; j++) o[i] += K[(size_t)std::min(i, j) * (size_t)nd + (size_t)std::max(i, j)] * u[(size_t)d[j]];
        }
    }
    for (int k = 0; k < ne; k++) {
        const int e = some ? (*some)[(size_t)k] : k, nd = el.size(e), *d = el.dofs(e);
        for (int i = 0; i < nd; i++) f[(size_t)d[i]] += fe[at[(size_t)k] + (size_t)i];
    }
}

// ---------------------------------------------------------------- direct solution
static int team(int n) { return n < 3000 ? 1 : omp_get_max_threads(); }

size_t Direct::analyze(const Sym &A)
{
    const int nt = team(A.n);
    const CholTeam who = nt > 1 ? CholTeam::omp : CholTeam::one;
    auto go = [&](auto &chol) {
        if (A.first.empty()) chol.analyze(A.n, A.ptr.data(), A.col.data(), who, nt);
        else chol.analyze((int)A.first.size() - 1, A.first.data(), A.bp.data(), A.bc.data(), who, nt);
    };
    if (single) go(low_);
    else go(chol_);
    analyzed_ = true;
    low_done_ = single;
    an_ = A.n;
    return entries();
}

bool Direct::factor(const Sym &A, const NoInitVec<double> &val)
{
    a_ = &A;
    v_ = &val;
    proved_ = 1.0;
    gain_ = 0;
    mixed_ = false;
    d_.resize((size_t)A.n);
    int bad = 0;
    auto take = [&](int i, double v) {
        if (v > 0) d_[(size_t)i] = 1.0 / std::sqrt(v);
        return !(v > 0);
    };
    const bool blocks = !A.first.empty();
#pragma omp parallel for schedule(static) reduction(+ : bad) if (A.n > 2000)
    for (int i = 0; i < (blocks ? 0 : A.n); i++) {
        const int *b = A.col.data() + A.ptr[(size_t)i], *e = A.col.data() + A.ptr[(size_t)i + 1];
        bad += take(i, val[(size_t)(std::lower_bound(b, e, i) - A.col.data())]);
    }
#pragma omp parallel for schedule(static) reduction(+ : bad) if (A.n > 2000)
    for (int b = 0; b < (int)A.first.size() - 1; b++) {
        int left = 0; // values of a row before the block itself
        for (int k = A.bp[(size_t)b]; A.bc[(size_t)k] != b; k++) left += A.first[(size_t)A.bc[(size_t)k] + 1] - A.first[(size_t)A.bc[(size_t)k]];
        for (int i = A.first[(size_t)b]; i < A.first[(size_t)b + 1]; i++) bad += take(i, val[(size_t)A.ptr[(size_t)i] + (size_t)(left + i - A.first[(size_t)b])]);
    }
    if (bad) return false;
    lap("diagonal");
    if (!analyzed_ || an_ != A.n || low_done_ != single) analyze(A);
    lap("analyze");
    const int nt = team(A.n);
    const CholTeam who = nt > 1 ? CholTeam::omp : CholTeam::one;
    auto go = [&](auto &chol) {
        return blocks ? chol.factor(A.first.data(), A.bp.data(), A.bc.data(), val.data(), 0.0, who, nt)
                      : chol.factor(A.ptr.data(), A.col.data(), val.data(), 0.0, who, nt);
    };
    return single ? go(low_) : go(chol_);
}

bool Direct::factor(const Sym &A, const Elements &el, const Conditions &c, const ElementMatrix &matrix, const ElementTimes &quick)
{
    ElementRows of(el, c, matrix, A);
    const bool ok = factor(A, [&](int b, double *v, int *) { of.row(b, v); });
    times_ = [&el, &c, matrix, quick](const double *x, double *y, int k) { element_times(el, c, matrix, quick, x, y, k); };
    return ok;
}

bool Direct::factor_low(const Sym &A, const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Vec &more)
{
    single = true;
    const auto half = std::make_shared<HalfMatrix>(A);
    reduced_values(el, c, matrix, half->A, half->K);
    lap("half of the matrix");
    const bool ok = factor(A, [&](int b, double *v, int *) {
        half->row(A, b, v);
        const int i0 = A.first[(size_t)b], m = A.first[(size_t)b + 1] - i0;
        const size_t all = (size_t)(A.ptr[(size_t)i0 + 1] - A.ptr[(size_t)i0]), half_wide = (size_t)(half->A.ptr[(size_t)i0 + 1] - half->A.ptr[(size_t)i0]);
        for (int i = 0; i < m; i++) v[(size_t)i * all + (all - half_wide) + (size_t)i] += more[(size_t)(i0 + i)];
    });
    times_ = [half](const double *x, double *y, int k) { half->times(x, y, k); };
    return ok;
}

bool Direct::factor(const Sym &A, const SpChol<double>::Rows &rows)
{
    a_ = &A;
    v_ = nullptr;
    times_ = nullptr;
    proved_ = 1.0;
    gain_ = 0;
    mixed_ = false;
    d_.assign((size_t)A.n, 1.0);
    if (!analyzed_ || an_ != A.n || low_done_ != single) analyze(A);
    lap("analyze");
    const auto noted = [&](int b, double *v, int *room) { // and the diagonal on the way
        rows(b, v, room);
        int left = 0, wide = 0;
        for (int k = A.bp[(size_t)b]; k < A.bp[(size_t)b + 1]; k++) {
            const int g = A.bc[(size_t)k];
            if (g == b) left = wide;
            wide += A.first[(size_t)g + 1] - A.first[(size_t)g];
        }
        for (int i = 0; i < A.first[(size_t)b + 1] - A.first[(size_t)b]; i++) {
            const double x = v[(size_t)i * (size_t)wide + (size_t)(left + i)], d = x > 0.0 ? 1.0 / std::sqrt(x) : 1.0; // else: no pivot, factor() says so
#pragma omp atomic write
            d_[(size_t)(A.first[(size_t)b] + i)] = d; // two threads may ask for the same block
        }
    };
    const int nt = team(A.n);
    const CholTeam who = nt > 1 ? CholTeam::omp : CholTeam::one;
    if (single) return low_.factor(A.first.data(), A.bp.data(), A.bc.data(), SpChol<float>::Rows(noted), 0.0, who, nt);
    return chol_.factor(A.first.data(), A.bp.data(), A.bc.data(), SpChol<double>::Rows(noted), 0.0, who, nt);
}

// A vector of signs for the scaled matrix: no motion is normal to it.
void Direct::signs(double *b) const
{
    uint64_t s = 7;
    for (int i = 0; i < a_->n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        b[i] = (s >> 63 ? 1.0 : -1.0) / d_[(size_t)i];
    }
}

double Direct::slack()
{
    const Sym &A = *a_;
    const size_t n = (size_t)A.n;
    Vec b(n), y(n), e(n);
    signs(b.data());
    back(1, b.data(), y.data());
    times(y.data(), e.data());
    for (size_t i = 0; i < n; i++) e[i] = b[i] - e[i];
    back(1, e.data(), b.data());
    double sg = 0, sy = 0;
    for (size_t i = 0; i < n; i++) { const double w = 1 / (d_[i] * d_[i]); sg += b[i] * b[i] * w; sy += y[i] * y[i] * w; }
    const double s = std::sqrt(sg / sy);
    return s < 1e300 ? s : 1e300; // not a number: the factor is worth nothing
}

void Direct::times(const double *x, double *y, int k) const
{
    const Sym &A = *a_;
    if (!v_) {
        if (!times_) fail("thin parts: the factor was made without the matrix");
        times_(x, y, k);
        lap("  product");
        return;
    }
#pragma omp parallel if (A.n > 2000)
    {
        std::vector<double> t;
        for (int c = 0; c < k; c++)
#pragma omp for schedule(static)
            for (int b = 0; b < (int)A.first.size() - 1; b++) block_times(A, v_->data(), b, x + (size_t)c * (size_t)A.n, t, y + (size_t)c * (size_t)A.n + A.first[(size_t)b]);
    }
}

// A x = b by conjugate gradients, cycle(r, z, k) the preconditioner and times(x, y, k) the product with A for k columns, until the
// error is smaller than `enough` times the solution. A second column is solved for the random signs, and both take their step in the
// plane of both directions. The signs hold much of the softest movement of the part, of which the residual of the load shows next
// to nothing: without them the load ended with 0.4 % of the displacement missing on a sheet of 150,000 nodes. And a motion without
// stiffness does not let that column converge. false: more than `most` steps, or such a motion.
//   D. P. O'Leary, The block conjugate gradient algorithm and related methods, Linear Algebra Appl. 29 (1980)
//   Y. Notay, Flexible conjugate gradients, SIAM J. Sci. Comput. 22 (2000): the rounding of the factor differs from solve to solve
static bool two_columns(std::ptrdiff_t n, const Vec &signs, const double *b, double *x, double enough, int most, int &steps, double &last_error,
                        const std::function<void(const double *, double *, int)> &cycle, const std::function<void(const double *, double *, int)> &times,
                        const std::function<bool(const double *)> &enough_left)
{
    const size_t all = (size_t)n * 2;
    Vec r(all), z(all), p(all, 0.0), q(all, 0.0);
    std::copy(b, b + n, r.begin());
    std::copy(signs.begin(), signs.end(), r.begin() + n);
    std::fill(x, x + n, 0.0);
    double *r0 = r.data(), *r1 = r0 + n, *z0 = z.data(), *z1 = z0 + n, *p0 = p.data(), *p1 = p0 + n, *q0 = q.data(), *q1 = q0 + n;
    double g00 = 0, g01 = 0, g11 = 0, first = 0, energy = 0, moved = 1;
    // (g00 g01; g01 g11) y = (u, v), g00 and the rest of g11 > 0
    const auto plane = [&](double u, double v, double &y0, double &y1) {
        const double l = g01 / g00;
        y1 = (v - l * u) / (g11 - l * g01);
        y0 = u / g00 - l * y1;
    };
    for (steps = 0; steps <= most; steps++) {
        cycle(r.data(), z.data(), 2);
        double a = 0, d = 0, c00 = 0, c01 = 0, c10 = 0, c11 = 0;
#pragma omp parallel for schedule(static) reduction(+ : a, d, c00, c01, c10, c11) if (n > 2000)
        for (std::ptrdiff_t i = 0; i < n; i++) {
            a += r0[i] * z0[i], d += r1[i] * z1[i];
            c00 += q0[i] * z0[i], c10 += q1[i] * z0[i], c01 += q0[i] * z1[i], c11 += q1[i] * z1[i];
        }
        if (!(std::fabs(a) < 1e300) || !(std::fabs(d) < 1e300)) return false;
        if (steps == 0) first = d;
        last_error = energy > 0 ? std::sqrt(std::max(a, 0.0) / energy) : a == 0 ? 0.0 : 1.0;
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  step %d: load %.2e, moved %.2e, signs %.2e\n", steps, last_error, moved, std::sqrt(std::max(d, 0.0) / first));
        // a motion without stiffness keeps its share of the residual, about 1 / n of the square of its size or more
        if (last_error < enough && (moved < 3e-5 || a == 0) && d < 0.01 / (double)n * first && (!enough_left || enough_left(r0))) return true;
        if (d < 0 || a < -enough * enough * energy) return false;
        double b00 = 0, b10 = 0, b01 = 0, b11 = 0;
        if (steps) {
            plane(-c00, -c10, b00, b10);
            plane(-c01, -c11, b01, b11);
        }
#pragma omp parallel for schedule(static) if (n > 2000)
        for (std::ptrdiff_t i = 0; i < n; i++) {
            const double s = p0[i], t = p1[i];
            p0[i] = z0[i] + b00 * s + b10 * t;
            p1[i] = z1[i] + b01 * s + b11 * t;
        }
        times(p.data(), q.data(), 2);
        double u0 = 0, u1 = 0, v0 = 0, v1 = 0;
        g00 = g01 = g11 = 0;
#pragma omp parallel for schedule(static) reduction(+ : g00, g01, g11, u0, u1, v0, v1) if (n > 2000)
        for (std::ptrdiff_t i = 0; i < n; i++) {
            g00 += p0[i] * q0[i], g01 += p0[i] * q1[i], g11 += p1[i] * q1[i];
            u0 += p0[i] * r0[i], u1 += p1[i] * r0[i], v0 += p0[i] * r1[i], v1 += p1[i] * r1[i];
        }
        const bool idle = a == 0 && g00 == 0; // no load, or nothing left of it
        if (idle) g00 = 1, g01 = 0;
        if (!(g00 > 0) || !(g11 - g01 / g00 * g01 > 0)) return false;
        double x0, x1, y0, y1;
        plane(u0, u1, x0, x1);
        plane(v0, v1, y0, y1);
        energy += x0 * u0 + x1 * u1;
        double most_x = 0, most_step = 0;
#pragma omp parallel for schedule(static) reduction(max : most_x, most_step) if (n > 2000)
        for (std::ptrdiff_t i = 0; i < n; i++) {
            const double s = x0 * p0[i] + x1 * p1[i];
            x[i] += s;
            most_x = std::max(most_x, std::fabs(x[i])), most_step = std::max(most_step, std::fabs(s));
            r0[i] -= x0 * q0[i] + x1 * q1[i];
            r1[i] -= y0 * q0[i] + y1 * q1[i];
        }
        moved = most_x > 0 ? most_step / most_x : 0;
    }
    return false;
}

bool Direct::solve_low(const double *b, double *x, double enough, const std::function<bool(const double *)> &enough_left)
{
    Vec s((size_t)a_->n);
    signs(s.data());
    return two_columns(a_->n, s, b, x, enough, 40, low_steps, last_error, [&](const double *r, double *z, int k) { back(k, r, z); },
                       [&](const double *u, double *v, int k) { times(u, v, k); }, enough_left);
}

double Direct::weakest()
{
    const size_t n = (size_t)a_->n;
    Vec b(n), y(n);
    signs(b.data());
    double got = 1;
    for (int k = 0; k < 2; k++) {
        back(1, b.data(), y.data());
        double sb = 0, sy = 0;
        for (size_t i = 0; i < n; i++) { sb += b[i] * b[i] * d_[i] * d_[i]; sy += y[i] * y[i] / (d_[i] * d_[i]); }
        got = std::sqrt(sb / sy);
        if (k == 0) gain_ = 1 / got;
        for (size_t i = 0; i < n; i++) b[i] = y[i] / (std::sqrt(sy) * d_[i] * d_[i]);
    }
    return got;
}

double Direct::stretch(const double *b, const double *x, int nrhs) const
{
    const std::ptrdiff_t n = a_->n;
    double most = 0;
#pragma omp parallel for schedule(static) reduction(max : most) if (n > 2000)
    for (int c = 0; c < nrhs; c++) {
        double sb = 0, sx = 0;
        for (std::ptrdiff_t i = 0; i < n; i++) {
            const double u = b[c * n + i] * d_[(size_t)i], v = x[c * n + i] / d_[(size_t)i];
            sb += u * u;
            sx += v * v;
        }
        if (sb > 0) most = std::max(most, std::sqrt(sx / sb));
    }
    return most;
}

void Direct::back(int nrhs, const double *b, double *x)
{
    const int nt = team(a_->n);
    const CholTeam who = nt > 1 ? CholTeam::omp : CholTeam::one;
    if (!single) { chol_.solve(nrhs, b, a_->n, x, a_->n, w_, who, nt); return; }
    // Every column goes in with a size of about one: the numbers of a small residual would end below the smallest float
    const std::ptrdiff_t n = a_->n;
    std::vector<double> size((size_t)nrhs, 1.0);
#pragma omp parallel for schedule(static) if (n > 2000 && nrhs > 1)
    for (int c = 0; c < nrhs; c++) {
        const double *bc = b + c * n;
        double *xc = x + c * n, big = 0;
        for (std::ptrdiff_t i = 0; i < n; i++) big = std::max(big, std::fabs(bc[i]));
        int e = 0;
        if (big > 0 && big < 1e300) std::frexp(big, &e);
        size[(size_t)c] = std::ldexp(1.0, e); // a power of two: nothing is rounded
        const double s = std::ldexp(1.0, -e);
        for (std::ptrdiff_t i = 0; i < n; i++) xc[i] = s * bc[i];
    }
    low_.solve(nrhs, x, n, x, n, wl_, who, nt);
#pragma omp parallel for schedule(static) if (n > 2000 && nrhs > 1)
    for (int c = 0; c < nrhs; c++)
        for (std::ptrdiff_t i = 0; i < n; i++) x[c * n + i] *= size[(size_t)c];
}

double Direct::length(const double *x) const
{
    double s = 0;
    for (size_t i = 0; i < (size_t)a_->n; i++) { const double v = x[i] / d_[i]; s += v * v; }
    return std::sqrt(s);
}

void Direct::solve_quick(const double *b, double *x, int nrhs)
{
    if (proved_ > 2e-8 && !mixed_ && nrhs > 1 && !v_) {
        mixed_ = true;
        // A product by elements is dear: a combination of all columns with random signs proves the factor for the block
        const size_t n = (size_t)a_->n;
        Vec one(2 * n), scale((size_t)nrhs); // each column with the same length, in the unknowns of the scaled matrix
#pragma omp parallel for schedule(static) if (n > 2000)
        for (int c = 0; c < nrhs; c++) {
            double s = 0;
            for (size_t i = 0; i < n; i++) { const double v = b[(size_t)c * n + i] * d_[i]; s += v * v; }
            scale[(size_t)c] = s > 0 ? 1 / std::sqrt(s) : 0;
        }
#pragma omp parallel for schedule(static) if (n > 2000)
        for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)n; i++) {
            uint64_t s = 7;
            double sum = 0;
            for (int c = 0; c < nrhs; c++) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                sum += (s >> 63 ? scale[(size_t)c] : -scale[(size_t)c]) * b[(size_t)c * n + (size_t)i];
            }
            one[(size_t)i] = sum;
        }
        solve(one.data(), &one[n], 1, 2e-8);
        const double size = length(&one[n]);
        if (!(size > 0 && size < 1e300)) proved_ = 1.0; // it has proved nothing
    }
    if (proved_ > 2e-8) { solve(b, x, nrhs, 2e-8); return; }
    back(nrhs, b, x);
}

void Direct::back_with_signs(int nrhs, const double *b, Vec &y, double &weak)
{
    const size_t n = (size_t)a_->n;
    Vec r(n * (size_t)(nrhs + 1));
    y.resize(r.size());
    std::copy(b, b + n * (size_t)nrhs, r.begin());
    signs(&r[n * (size_t)nrhs]);
    back(nrhs + 1, r.data(), y.data());
    double s = 0;
    for (size_t i = 0; i < n; i++) { const double v = y[n * (size_t)nrhs + i] / d_[i]; s += v * v; }
    gain_ = std::sqrt(s / (double)n);
    // One vector shows a motion without stiffness as about 1e-16 times the root of n at worst; two steps tell it exactly
    weak = 1 / gain_ > 1e-9 ? 1 / gain_ : weakest();
}

void Direct::solve_rough(const double *b, double *x, int nrhs, double *weak)
{
    if (!weak) { back(nrhs, b, x); return; }
    Vec y;
    back_with_signs(nrhs, b, y, *weak);
    std::copy(y.begin(), y.begin() + (std::ptrdiff_t)((size_t)a_->n * (size_t)nrhs), x);
}

void Direct::solve(const double *b, double *x, int nrhs, double enough, double *weak)
{
    const Sym &A = *a_;
    const size_t n = (size_t)A.n;
    Vec y;
    if (weak) back_with_signs(nrhs, b, y, *weak);
    else {
        y.resize(n * (size_t)nrhs);
        back(nrhs, b, y.data());
    }
    Vec e(n * (size_t)nrhs), g; // refinement, measured in the unknowns of the scaled matrix
    last_error = 0;
    for (int pass = 0; pass < 4; pass++) {
        double guess = 0;
        times(y.data(), e.data(), nrhs);
        for (int c = 0; c < nrhs; c++) {
            const double *yc = &y[(size_t)c * n], *bc = b + (size_t)c * n;
            double *ec = &e[(size_t)c * n], se = 0, sy = 0;
#pragma omp parallel for schedule(static) reduction(+ : se, sy) if (n > 2000)
            for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)n; i++) {
                ec[i] = bc[i] - ec[i];
                double s = ec[i] * d_[(size_t)i];
                se += s * s;
                s = yc[i] / d_[(size_t)i];
                sy += s * s;
            }
            if (!(sy == 0)) guess = std::max(guess, std::sqrt(se / sy));
            if (!(sy < 1e300)) guess = 1e300;
        }
        // The residual is rounding, without a direction: its correction is larger by about what a random vector showed
        guess *= 10 * gain_;
        if (pass == 0 && gain_ > 0 && guess < enough) { last_error = proved_ = guess; break; }
        g.resize(n * (size_t)nrhs);
        back(nrhs, e.data(), g.data());
        double worst = 0;
        for (int c = 0; c < nrhs; c++) {
            double sg = 0, sy = 0;
            const double *gc = &g[(size_t)c * n];
            double *yc = &y[(size_t)c * n];
            for (size_t i = 0; i < n; i++) {
                const double w = 1 / (d_[i] * d_[i]);
                sg += gc[i] * gc[i] * w;
                sy += yc[i] * yc[i] * w;
                yc[i] += gc[i];
            }
            if (sy > 0) worst = std::max(worst, std::sqrt(sg / sy));
        }
        const bool better = pass == 0 || worst < 0.3 * last_error;
        last_error = pass == 0 ? worst : std::min(worst, last_error);
        if (pass == 0) proved_ = worst;
        if (!better || worst < enough) break;
    }
    std::copy(y.begin(), y.begin() + (std::ptrdiff_t)(n * (size_t)nrhs), x);
}

// ---------------------------------------------------------------- two levels
namespace {
// The rows 0 .. n - 1 that row(i, terms) lists; terms with the same column are added, tiny ones left out.
template <class Val, class F> void make_rows(int n, std::vector<int> &ptr, std::vector<int> &col, Val &val, const F &row)
{
    ptr.assign((size_t)n + 1, 0);
#pragma omp parallel if (n > 2000)
    {
        Row t;
        std::vector<int> cols;
        Vec vals;
        int from = n;
#pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            from = std::min(from, i);
            t.clear();
            row(i, t);
            std::sort(t.begin(), t.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            int had = 0;
            for (size_t k = 0; k < t.size();) {
                const int j = t[k].first;
                double v = 0;
                for (; k < t.size() && t[k].first == j; k++) v += t[k].second;
                if (std::fabs(v) < 1e-13) continue;
                cols.push_back(j);
                vals.push_back(v);
                had++;
            }
            ptr[(size_t)i + 1] = had;
        }
#pragma omp single
        {
            for (int i = 0; i < n; i++) ptr[(size_t)i + 1] += ptr[(size_t)i];
            col.resize((size_t)ptr[(size_t)n]);
            val.resize((size_t)ptr[(size_t)n]);
        }
        const size_t o = (size_t)ptr[(size_t)from];
        for (size_t k = 0; k < cols.size(); k++) {
            col[o + k] = cols[k];
            val[o + k] = (typename Val::value_type)vals[k];
        }
    }
}
// The pattern without the blocks below the diagonal
Sym upper(const Sym &A)
{
    const int nb = (int)A.first.size() - 1;
    Sym H;
    H.n = A.n;
    H.half = true;
    H.first = A.first;
    H.ep = A.ep;
    H.eb = A.eb;
    H.block = A.block;
    H.order = A.order;
    H.bp.assign((size_t)nb + 1, 0);
    H.ptr.assign((size_t)A.n + 1, 0);
    H.bc.reserve(A.bc.size() / 2 + (size_t)nb);
    H.bo.reserve(A.bc.size() / 2 + (size_t)nb);
    for (int b = 0; b < nb; b++) {
        const auto e = A.bc.begin() + A.bp[(size_t)b + 1];
        int w = 0;
        for (auto k = std::lower_bound(A.bc.begin() + A.bp[(size_t)b], e, b); k != e; ++k) {
            H.bc.push_back(*k);
            H.bo.push_back(w);
            w += A.first[(size_t)*k + 1] - A.first[(size_t)*k];
        }
        H.bp[(size_t)b + 1] = (int)H.bc.size();
        for (int i = A.first[(size_t)b]; i < A.first[(size_t)b + 1]; i++) H.ptr[(size_t)i + 1] = H.ptr[(size_t)i] + w;
    }
    return H;
}
// Block row b of such a half, times x, and its transpose without the diagonal block: both are added to y
void half_times(const Sym &A, const double *val, int b, const double *x, std::vector<double> &t, double *y)
{
    const int i0 = A.first[(size_t)b], m = A.first[(size_t)b + 1] - i0, w = A.ptr[(size_t)i0 + 1] - A.ptr[(size_t)i0];
    if ((int)t.size() < 2 * w) t.resize(2 * (size_t)w + 64);
    double *s = t.data(), *o = s + w;
    for (int k = A.bp[(size_t)b], i = 0; k < A.bp[(size_t)b + 1]; k++)
        for (int j = A.first[(size_t)A.bc[(size_t)k]]; j < A.first[(size_t)A.bc[(size_t)k] + 1]; j++) s[i++] = x[j];
    std::fill(o, o + w, 0.0);
    const double *v = val + A.ptr[(size_t)i0];
    int r = 0;
    for (; r + 3 <= m; r += 3, v += 3 * (std::ptrdiff_t)w) {
        const double *v1 = v + w, *v2 = v1 + w;
        double sum[3] = {0, 0, 0};
        int j = 0;
        for (; j < m; j++) { sum[0] += v[j] * s[j]; sum[1] += v1[j] * s[j]; sum[2] += v2[j] * s[j]; }
        const __m256d x0 = _mm256_set1_pd(s[r]), x1 = _mm256_set1_pd(s[r + 1]), x2 = _mm256_set1_pd(s[r + 2]);
        __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0;
        for (; j + 4 <= w; j += 4) {
            const __m256d p = _mm256_loadu_pd(s + j), k0 = _mm256_loadu_pd(v + j), k1 = _mm256_loadu_pd(v1 + j), k2 = _mm256_loadu_pd(v2 + j);
            a0 = _mm256_fmadd_pd(k0, p, a0);
            a1 = _mm256_fmadd_pd(k1, p, a1);
            a2 = _mm256_fmadd_pd(k2, p, a2);
            _mm256_storeu_pd(o + j, _mm256_fmadd_pd(k0, x0, _mm256_fmadd_pd(k1, x1, _mm256_fmadd_pd(k2, x2, _mm256_loadu_pd(o + j)))));
        }
        const __m256d *a[3] = {&a0, &a1, &a2};
        for (int c = 0; c < 3; c++) {
            alignas(32) double e[4];
            _mm256_store_pd(e, *a[c]);
            sum[c] += e[0] + e[1] + e[2] + e[3];
        }
        for (; j < w; j++) {
            sum[0] += v[j] * s[j]; sum[1] += v1[j] * s[j]; sum[2] += v2[j] * s[j];
            o[j] += v[j] * s[r] + v1[j] * s[r + 1] + v2[j] * s[r + 2];
        }
        for (int c = 0; c < 3; c++) o[r + c] = sum[c];
    }
    for (; r < m; r++, v += w) {
        double sum = 0;
        for (int j = 0; j < w; j++) sum += v[j] * s[j];
        for (int j = m; j < w; j++) o[j] += v[j] * s[r];
        o[r] = sum;
    }
    for (int k = A.bp[(size_t)b], i = 0; k < A.bp[(size_t)b + 1]; k++)
        for (int j = A.first[(size_t)A.bc[(size_t)k]]; j < A.first[(size_t)A.bc[(size_t)k] + 1]; j++) y[j] += o[i++];
}
void rows_times(const SparseRows &A, const double *x, double *y, bool add)
{
    const int n = (int)A.ptr.size() - 1;
#pragma omp parallel for schedule(static) if (n > 2000)
    for (int i = 0; i < n; i++) {
        double s = add ? y[i] : 0.0;
        for (int k = A.ptr[(size_t)i]; k < A.ptr[(size_t)i + 1]; k++) s += (double)A.val[(size_t)k] * x[A.col[(size_t)k]];
        y[i] = s;
    }
}
} // namespace

HalfMatrix::HalfMatrix(const Sym &whole) : A(upper(whole)) {}

void HalfMatrix::row(const Sym &whole, int b, double *v) const
{
    const int i0 = A.first[(size_t)b], m = A.first[(size_t)b + 1] - i0;
    const size_t all = (size_t)(whole.ptr[(size_t)i0 + 1] - whole.ptr[(size_t)i0]), wide = (size_t)(A.ptr[(size_t)i0 + 1] - A.ptr[(size_t)i0]);
    size_t at = 0;
    for (int k = whole.bp[(size_t)b]; whole.bc[(size_t)k] < b; k++) { // from the rows of the blocks before it
        const int g = whole.bc[(size_t)k], j0 = A.first[(size_t)g], n = A.first[(size_t)g + 1] - j0;
        const size_t p = (size_t)(std::lower_bound(A.bc.begin() + A.bp[(size_t)g], A.bc.begin() + A.bp[(size_t)g + 1], b) - A.bc.begin());
        for (int j = 0; j < n; j++) {
            const double *s = &K[(size_t)A.ptr[(size_t)(j0 + j)] + (size_t)A.bo[p]];
            for (int i = 0; i < m; i++) v[(size_t)i * all + at + (size_t)j] = s[i];
        }
        at += (size_t)n;
    }
    for (int i = 0; i < m; i++) std::copy_n(&K[(size_t)A.ptr[(size_t)(i0 + i)]], wide, v + (size_t)i * all + at);
}

void HalfMatrix::times(const double *x, double *y, int k) const
{
    // Every thread adds to a vector of its own, in stretches that it sets to zero when it first comes to them
    constexpr int SHIFT = 10;
    const size_t n = (size_t)A.n, pieces = (n >> SHIFT) + 1;
    std::vector<std::vector<char>> came;
#pragma omp parallel if (n > 2000)
    {
        const size_t me = (size_t)omp_get_thread_num(), nt = (size_t)omp_get_num_threads();
#pragma omp single
        {
            came.resize(nt);
            if (sums_.size() < nt) sums_.resize(nt);
        }
        if (sums_[me].size() < (size_t)k * n) sums_[me].resize((size_t)k * n);
        came[me].assign(pieces, 0);
        std::vector<double> t;
        std::vector<char> &mine = came[me];
        double *o = sums_[me].data();
        auto from = [&](size_t t) { // the same number of values for every thread
            return t == nt ? (int)A.first.size() - 1 : A.block[(size_t)(std::upper_bound(A.ptr.begin(), A.ptr.end() - 1, (int)((double)A.nnz() / (double)nt * (double)t)) - A.ptr.begin()) - 1];
        };
        for (int b = from(me), e = from(me + 1); b < e; b++) {
            for (int j = A.bp[(size_t)b]; j < A.bp[(size_t)b + 1]; j++) {
                const size_t g = (size_t)A.bc[(size_t)j];
                for (size_t p = (size_t)A.first[g] >> SHIFT; p <= (size_t)(A.first[g + 1] - 1) >> SHIFT; p++)
                    if (!mine[p]) {
                        mine[p] = 1;
                        for (int c = 0; c < k; c++) std::fill(o + (size_t)c * n + (p << SHIFT), o + (size_t)c * n + std::min(n, (p + 1) << SHIFT), 0.0);
                    }
            }
            for (int c = 0; c < k; c++) half_times(A, K.data(), b, x + (size_t)c * n, t, o + (size_t)c * n); // both while the row is at hand: the memory sets the pace
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (std::ptrdiff_t p = 0; p < (std::ptrdiff_t)pieces; p++)
            for (size_t c = 0; c < (size_t)k; c++) {
                const size_t lo = c * n + ((size_t)p << SHIFT), hi = c * n + std::min(n, ((size_t)p + 1) << SHIFT);
                std::fill(y + lo, y + hi, 0.0);
                for (size_t q = 0; q < nt; q++)
                    if (came[q][(size_t)p])
                        for (size_t i = lo; i < hi; i++) y[i] += sums_[q][i];
            }
    }
}

TwoLevel::TwoLevel(const Elements &el, const Conditions &c, const Sym &A, const ElementMatrix &matrix, const std::function<void(int, Row &)> &from)
    : H_(A)
{
    const int n = c.nq, nb = (int)A.first.size() - 1;
    std::vector<int> id((size_t)n);
#pragma omp parallel if (n > 2000)
    {
        Row t;
#pragma omp for schedule(static)
        for (int q = 0; q < n; q++) {
            t.clear();
            from(c.free_of[(size_t)q], t);
            id[(size_t)q] = t.empty() ? 0 : -1;
        }
    }
    int nc = 0;
    for (int &i : id)
        if (i == 0) i = nc++;
    make_rows(n, P_.ptr, P_.col, P_.val, [&](int q, Row &t) {
        if (id[(size_t)q] >= 0) { t.push_back({id[(size_t)q], 1.0}); return; }
        static thread_local Row w;
        w.clear();
        from(c.free_of[(size_t)q], w);
        for (const auto &j : w)
            for (int k = c.ptr[(size_t)j.first]; k < c.ptr[(size_t)j.first + 1]; k++)
                if (id[(size_t)c.col[(size_t)k]] >= 0) t.push_back({id[(size_t)c.col[(size_t)k]], j.second * c.val[(size_t)k]});
    });
    R_.ptr.assign((size_t)nc + 1, 0);
    for (int j : P_.col) R_.ptr[(size_t)j + 1]++;
    for (int i = 0; i < nc; i++) R_.ptr[(size_t)i + 1] += R_.ptr[(size_t)i];
    R_.col.resize(P_.col.size());
    R_.val.resize(P_.col.size());
    {
        std::vector<int> o(R_.ptr.begin(), R_.ptr.end() - 1);
        for (int i = 0; i < n; i++)
            for (int k = P_.ptr[(size_t)i]; k < P_.ptr[(size_t)i + 1]; k++) {
                const size_t to = (size_t)o[(size_t)P_.col[(size_t)k]]++;
                R_.col[to] = i;
                R_.val[to] = P_.val[(size_t)k];
            }
    }
    lap("levels: interpolation");

    // The coarse unknowns of every element, then its matrix in both sets of unknowns at once: it is dear to make
    const int ne = el.count();
    few_.ptr.assign((size_t)ne + 1, 0);
    std::vector<size_t> place((size_t)ne + 1, 0);
    NoInitVec<float> small; // on and above the diagonal, row by row
#pragma omp parallel if (ne > 100)
    {
        std::vector<int> t, mine;
        int first = ne;
#pragma omp for schedule(static)
        for (int e = 0; e < ne; e++) {
            first = std::min(first, e);
            t.clear();
            for (int a = 0; a < el.size(e); a++) {
                const size_t u = (size_t)el.dofs(e)[a];
                for (int k = c.ptr[u]; k < c.ptr[u + 1]; k++) t.insert(t.end(), P_.col.begin() + P_.ptr[(size_t)c.col[(size_t)k]], P_.col.begin() + P_.ptr[(size_t)c.col[(size_t)k] + 1]);
            }
            std::sort(t.begin(), t.end());
            t.erase(std::unique(t.begin(), t.end()), t.end());
            mine.insert(mine.end(), t.begin(), t.end());
            few_.ptr[(size_t)e + 1] = (int)t.size();
        }
#pragma omp single
        {
            for (size_t e = 0; e < (size_t)ne; e++) {
                const size_t m = (size_t)few_.ptr[e + 1];
                place[e + 1] = place[e] + m * (m + 1) / 2;
                few_.ptr[e + 1] += few_.ptr[e];
            }
            few_.dof.resize((size_t)few_.ptr[(size_t)ne]);
            small.resize(place[(size_t)ne]);
        }
        if (!mine.empty()) std::copy(mine.begin(), mine.end(), few_.dof.begin() + few_.ptr[(size_t)first]);
    }
    reduced_values(el, c, [&](int e, double *K) {
        matrix(e, K);
        const size_t nd = (size_t)el.size(e), m = (size_t)few_.size(e);
        if (m == 0) return;
        const int *cols = few_.dofs(e);
        struct Term { size_t j, s; double v; };
        static thread_local std::vector<Term> W; // unknown j of the element = sum of v times its coarse unknown s
        static thread_local Vec full, half, turned, out;
        W.clear();
        for (size_t j = 0; j < nd; j++) {
            const size_t u = (size_t)el.dofs(e)[j];
            for (int k = c.ptr[u]; k < c.ptr[u + 1]; k++)
                for (int i = P_.ptr[(size_t)c.col[(size_t)k]]; i < P_.ptr[(size_t)c.col[(size_t)k] + 1]; i++)
                    W.push_back({j, (size_t)(std::lower_bound(cols, cols + m, P_.col[(size_t)i]) - cols), c.val[(size_t)k] * (double)P_.val[(size_t)i]});
        }
        full.resize(nd * nd);
        for (size_t i = 0; i < nd; i++)
            for (size_t j = i; j < nd; j++) full[i * nd + j] = full[j * nd + i] = K[i * nd + j];
        half.assign(m * nd, 0.0); // W' K
        for (const Term &t : W) {
            const double *s = &full[t.j * nd];
            double *o = &half[t.s * nd];
            for (size_t i = 0; i < nd; i++) o[i] += t.v * s[i];
        }
        turned.resize(nd * m);
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < nd; j++) turned[j * m + i] = half[i * nd + j];
        out.assign(m * m, 0.0);
        for (const Term &t : W) {
            const double *s = &turned[t.j * m];
            double *o = &out[t.s * m];
            for (size_t i = 0; i < m; i++) o[i] += t.v * s[i];
        }
        float *o = &small[place[(size_t)e]];
        for (size_t i = 0; i < m; i++)
            for (size_t j = i; j < m; j++) *o++ = (float)out[i * m + j];
    }, H_.A, H_.K);
    lap("levels: matrix");
    at_.assign((size_t)nb + 1, 0);
    auto size = [&](int b) { return (size_t)(A.first[(size_t)b + 1] - A.first[(size_t)b]); };
    for (int b = 0; b < nb; b++) at_[(size_t)b + 1] = at_[(size_t)b] + size(b) * size(b);
    inv_.resize(at_[(size_t)nb]);
    signs_.resize((size_t)n);
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad) if (nb > 1000)
    for (int b = 0; b < nb; b++) {
        const Eigen::Index m = (Eigen::Index)size(b);
        const size_t i0 = (size_t)A.first[(size_t)b], wide = (size_t)(H_.A.ptr[i0 + 1] - H_.A.ptr[i0]);
        const Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> B(&H_.K[(size_t)H_.A.ptr[i0]], m, m, Eigen::OuterStride<>((Eigen::Index)wide));
        for (Eigen::Index i = 0; i < m; i++) signs_[i0 + (size_t)i] = std::sqrt(std::max(B(i, i), 0.0));
        const Eigen::LLT<Eigen::MatrixXd> f(B);
        if (f.info() != Eigen::Success) { bad++; continue; }
        const Eigen::MatrixXd X = f.solve(Eigen::MatrixXd::Identity(m, m));
        for (Eigen::Index i = 0; i < m; i++)
            for (Eigen::Index j = 0; j < m; j++) inv_[at_[(size_t)b] + (size_t)(i * m + j)] = (float)(0.5 * (X(i, j) + X(j, i)));
    }
    uint64_t s = 7;
    for (int i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        if (!(s >> 63)) signs_[(size_t)i] = -signs_[(size_t)i];
    }
    lap("levels: blocks");
    if (bad) return;
    all_ = Conditions(nc);
    all_.finish();
    reduced_pattern(few_, all_, Ac_);
    lap("levels: coarse pattern");
    coarse_.single = true;
    good = nc == 0 || coarse_.factor(Ac_, few_, all_, [&](int e, double *K) {
        const size_t m = (size_t)few_.size(e);
        const float *o = small.data() + place[(size_t)e];
        for (size_t i = 0; i < m; i++)
            for (size_t j = i; j < m; j++) K[i * m + j] = *o++;
    });
    rc_.resize(2 * (size_t)nc);
    xc_.resize(2 * (size_t)nc);
    lap("levels: coarse factor");
}

void TwoLevel::smooth(const double *r, double *z, int k) const
{
    const int nb = (int)H_.A.first.size() - 1;
#pragma omp parallel for schedule(static) if (nb > 1000)
    for (int b = 0; b < nb; b++) {
        const int i0 = H_.A.first[(size_t)b], m = H_.A.first[(size_t)b + 1] - i0;
        const float *B = &inv_[at_[(size_t)b]];
        for (int c = 0; c < k; c++) {
            const double *rb = r + (size_t)c * (size_t)H_.A.n + i0;
            double *zb = z + (size_t)c * (size_t)H_.A.n + i0;
            for (int i = 0; i < m; i++) {
                double s = 0;
                for (int j = 0; j < m; j++) s += (double)B[i * m + j] * rb[j];
                zb[i] += 0.5 * s;
            }
        }
    }
}

void TwoLevel::cycle(const double *r, double *z, int k)
{
    const size_t n = (size_t)H_.A.n, nc = (size_t)Ac_.n, all = n * (size_t)k;
    f_.resize(all);
#pragma omp parallel for schedule(static) if (n > 2000)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)all; i++) z[i] = 0;
    smooth(r, z, k);
    H_.times(z, f_.data(), k);
#pragma omp parallel for schedule(static) if (n > 2000)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)all; i++) f_[(size_t)i] = r[i] - f_[(size_t)i];
    if (nc > 0) {
        for (int c = 0; c < k; c++) rows_times(R_, &f_[(size_t)c * n], &rc_[(size_t)c * nc], false);
        coarse_.solve_rough(rc_.data(), xc_.data(), k);
        for (int c = 0; c < k; c++) rows_times(P_, &xc_[(size_t)c * nc], z + (size_t)c * n, true);
    }
    H_.times(z, f_.data(), k);
#pragma omp parallel for schedule(static) if (n > 2000)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)all; i++) f_[(size_t)i] = r[i] - f_[(size_t)i];
    smooth(f_.data(), z, k);
}

bool TwoLevel::solve(const double *b, double *x, double enough, const std::function<bool(const double *)> &enough_left)
{
    return two_columns(H_.A.n, signs_, b, x, enough, MOST, steps, last_error, [&](const double *r, double *z, int k) { cycle(r, z, k); },
                       [&](const double *u, double *v, int k) { H_.times(u, v, k); }, enough_left);
}

// ---------------------------------------------------------------- eigenpairs
namespace {
using Mat = Eigen::MatrixXd;
using Part = Eigen::Ref<const Mat, 0, Eigen::OuterStride<>>;

// Products of tall matrices, cut into pieces of rows. The pieces do not depend on the number of threads, nor do the sums.
int pieces(Eigen::Index n) { return (int)std::max<Eigen::Index>(1, std::min<Eigen::Index>(64, n / 2048)); }
template <class F> void by_rows(Eigen::Index n, const F &f)
{
    const int np = pieces(n);
#pragma omp parallel for schedule(static) if (np > 1)
    for (int p = 0; p < np; p++) f(p, n * p / np, n * (p + 1) / np - n * p / np);
}
// Tall matrices of the search and of the corrections. Their memory is NoInitVec's: Eigen's would come on top of what the
// factorization has left behind.
template <class T> struct Tall : Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> {
    using Base = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>;
    using Base::operator=;
    NoInitVec<T> a;
    Tall() : Base(nullptr, 0, 0) {}
    Tall(Eigen::Index n, Eigen::Index k) : Base(nullptr, 0, 0) { size(n, k); }
    Tall(const Tall &) = delete;
    Tall &operator=(const Tall &) = delete;
    void at(Eigen::Index n, Eigen::Index k) { new (static_cast<Base *>(this)) Base(a.data(), n, k); }
    void size(Eigen::Index n, Eigen::Index k) // the values are lost
    {
        if (a.size() < (size_t)n * (size_t)k) { NoInitVec<T>().swap(a); a.resize((size_t)n * (size_t)k); }
        at(n, k);
    }
    void widen(Eigen::Index k)
    {
        NoInitVec<T> b((size_t)this->rows() * (size_t)k);
        std::copy(a.begin(), a.begin() + std::min<std::ptrdiff_t>((std::ptrdiff_t)a.size(), (std::ptrdiff_t)b.size()), b.begin());
        a.swap(b);
        at(this->rows(), k);
    }
    void drop() { NoInitVec<T>().swap(a); at(0, 0); }
};
using PartF = Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
template <class F> void by_few_rows(Eigen::Index n, const F &f) // so few that a copy in double precision stays in the cache
{
    by_rows(n, [&](int p, Eigen::Index r, Eigen::Index nr) {
        for (Eigen::Index q = r; q < r + nr; q += 512) f(p, q, std::min<Eigen::Index>(512, r + nr - q));
    });
}

Mat cross(const Part &A, const Part &B) // A' B
{
    std::vector<Mat> part((size_t)pieces(A.rows()));
    by_rows(A.rows(), [&](int p, Eigen::Index r, Eigen::Index nr) { part[(size_t)p].noalias() = A.middleRows(r, nr).transpose() * B.middleRows(r, nr); });
    for (size_t p = 1; p < part.size(); p++) part[0] += part[p];
    return part[0];
}
void times(const Part &A, const Mat &Q, Eigen::Ref<Mat, 0, Eigen::OuterStride<>> Y) // Y = A Q
{
    by_rows(A.rows(), [&](int, Eigen::Index r, Eigen::Index nr) { Y.middleRows(r, nr).noalias() = A.middleRows(r, nr) * Q; });
}
void take_out(const Part &V, const Mat &h, Eigen::Ref<Mat, 0, Eigen::OuterStride<>> W) // W -= V h
{
    by_rows(V.rows(), [&](int, Eigen::Index r, Eigen::Index nr) { W.middleRows(r, nr).noalias() -= V.middleRows(r, nr) * h; });
}
// The same with a basis in single precision; the sums are in double precision
Mat cross(const PartF &A, const Part &B)
{
    std::vector<Mat> part((size_t)pieces(A.rows()), Mat::Zero(A.cols(), B.cols()));
    by_few_rows(A.rows(), [&](int p, Eigen::Index r, Eigen::Index nr) {
        const Mat a = A.middleRows(r, nr).cast<double>();
        part[(size_t)p].noalias() += a.transpose() * B.middleRows(r, nr);
    });
    for (size_t p = 1; p < part.size(); p++) part[0] += part[p];
    return part[0];
}
void times(const PartF &A, const Mat &Q, Eigen::Ref<Mat, 0, Eigen::OuterStride<>> Y)
{
    by_few_rows(A.rows(), [&](int, Eigen::Index r, Eigen::Index nr) {
        const Mat a = A.middleRows(r, nr).cast<double>();
        Y.middleRows(r, nr).noalias() = a * Q;
    });
}
void take_out(const PartF &V, const Mat &h, Eigen::Ref<Mat, 0, Eigen::OuterStride<>> W)
{
    by_few_rows(V.rows(), [&](int, Eigen::Index r, Eigen::Index nr) {
        const Mat v = V.middleRows(r, nr).cast<double>();
        W.middleRows(r, nr).noalias() -= v * h;
    });
}
// Z = Z Q + E P in place, the first columns of each; E may be null
void turn(Tall<double> &Z, const Mat &Q, const Tall<double> *E = nullptr, const Mat *P = nullptr)
{
    by_rows(Z.rows(), [&](int, Eigen::Index r, Eigen::Index nr) {
        Mat y = Z.block(r, 0, nr, Q.rows()) * Q;
        if (E) y.noalias() += E->block(r, 0, nr, P->rows()) * *P;
        Z.block(r, 0, nr, Q.cols()) = y;
    });
}
double noise_at(uint64_t k) // between -1 and 1, SplitMix64
{
    k = (k + 1) * 0x9E3779B97F4A7C15ull;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBull;
    return (double)((k ^ (k >> 31)) >> 11) * 0x1p-52 - 1.0;
}
} // namespace

// Corrects the pairs of a search whose solves were rough: the residuals with the true A, through the rough solve, widen the
// basis, and the pairs of the projection on both take the place of the old ones. One step makes the error of the shapes
// smaller by about the error of the solves. res: the last step, of the first k pairs. Returns the number of steps.
// What the step before added to the pairs that are still open widens the basis too, where a pass of the solve has room.
//   A. V. Knyazev, Toward the optimal preconditioned eigensolver, SIAM J. Sci. Comput. 23 (2001)
static int correct(const Pencil &p, Tall<double> &X, Vec &theta, int k, bool both_signs, double tol, Vec &res)
{
    const int n = (int)X.rows(), wide = (int)X.cols();
    Tall<double> AX(n, wide), GX(n, wide), D(n, wide), AD(n, wide), GD(n, wide);
    p.A(X.data(), AX.data(), wide);
    p.G(X.data(), GX.data(), wide);
    // Y = the pairs of the projection with the Gram matrix one and G = H, the first `wide` of them
    auto pairs = [&](Mat H) {
        H = 0.5 * (H + H.transpose()).eval();
        const Eigen::SelfAdjointEigenSolver<Mat> es(H);
        const auto &t = es.eigenvalues();
        std::vector<int> o((size_t)H.rows());
        for (int j = 0; j < (int)o.size(); j++) o[(size_t)j] = j;
        std::sort(o.begin(), o.end(), [&](int a, int b) { return both_signs ? std::fabs(t[a]) > std::fabs(t[b]) : t[a] > t[b]; });
        Mat Y(H.rows(), wide);
        for (int j = 0; j < wide; j++) { Y.col(j) = es.eigenvectors().col(o[(size_t)j]); theta[(size_t)j] = t[o[(size_t)j]]; }
        return Y;
    };
    // S scaled so that S' A S = 1, the directions that say nothing new left out
    auto unit = [](const Mat &S, double least) {
        const int m = (int)S.rows();
        Vec u((size_t)m);
        double big = 0;
        for (int j = 0; j < m; j++) big = std::max(big, S(j, j));
        for (int j = 0; j < m; j++) u[(size_t)j] = S(j, j) > 1e-20 * big ? 1 / std::sqrt(S(j, j)) : 0;
        Mat T = 0.5 * (S + S.transpose());
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) T(i, j) *= u[(size_t)i] * u[(size_t)j];
        const Eigen::SelfAdjointEigenSolver<Mat> es(T);
        std::vector<int> keep;
        for (int j = m - 1; j >= 0; j--)
            if (es.eigenvalues()[j] > least) keep.push_back(j);
        Mat Q(m, (int)keep.size());
        for (int j = 0; j < (int)keep.size(); j++)
            for (int i = 0; i < m; i++) Q(i, j) = u[(size_t)i] * es.eigenvectors()(i, keep[(size_t)j]) / std::sqrt(es.eigenvalues()[keep[(size_t)j]]);
        return Q;
    };
    {
        const Mat Q = unit(cross(X, AX), 1e-14);
        if ((int)Q.cols() < wide) fail("the search for the modes lost a direction");
        const Mat Y = Q * pairs(Q.transpose() * cross(X, GX) * Q);
        turn(X, Y);
        turn(AX, Y);
        turn(GX, Y);
    }
    Vec before((size_t)wide, 0.0);
    std::vector<int> open((size_t)wide); // the pairs still to be corrected: at first all, then those asked for that are not good yet
    for (int j = 0; j < wide; j++) open[(size_t)j] = j;
    res.assign((size_t)k, 0.0);
    int steps = 0, old = 0; // old: the columns of D from the step before, they come first
    while (steps < 12) {
        steps++;
        const int no = (int)open.size(), all = old + no;
        const double small = 1e-10 * std::fabs(theta[0]);
        by_rows(n, [&](int, Eigen::Index r, Eigen::Index nr) {
            for (int o = 0; o < no; o++) {
                const int j = open[(size_t)o];
                if (std::fabs(theta[(size_t)j]) > small) AD.col(old + o).segment(r, nr) = GX.col(j).segment(r, nr) / theta[(size_t)j] - AX.col(j).segment(r, nr);
                else AD.col(old + o).segment(r, nr).setZero();
            }
        });
        p.solve_A(AD.col(old).data(), D.col(old).data(), no); // AD: the residuals, until A D takes their place
        lap(" correction: solve");
        // Good: what the next step would find, as much smaller as this one was, is below tol. The first: than the error itself
        std::vector<int> next;
        double worst = 0;
        bool stuck = true; // rounding
        for (int o = 0; o < no; o++) {
            const int j = open[(size_t)o];
            if (j >= k) continue;
            const double e = res[(size_t)j] = std::sqrt(std::max(0.0, D.col(old + o).dot(AD.col(old + o)))), was = before[(size_t)j];
            worst = std::max(worst, e);
            if (e * std::min(was > 0 ? e / was : std::max(e, 0.05), 1.0) < tol) continue;
            next.push_back(j);
            stuck = stuck && was > 0 && e > 0.7 * was && e < 10 * tol;
            before[(size_t)j] = e;
        }
        p.A(D.col(old).data(), AD.col(old).data(), no);
        p.G(D.col(old).data(), GD.col(old).data(), no);
        for (int pass = 0; pass < 2; pass++) {
            const Mat h = cross(X, AD.leftCols(all));
            take_out(X, h, D.leftCols(all));
            take_out(AX, h, AD.leftCols(all));
            take_out(GX, h, GD.leftCols(all));
        }
        lap(" correction: K, M");
        const Mat Q = unit(cross(D.leftCols(all), AD.leftCols(all)), 1e-12);
        const int add = (int)Q.cols();
        if (add == 0) break;
        turn(D, Q);
        turn(AD, Q);
        turn(GD, Q);
        Mat H(wide + add, wide + add);
        H.topLeftCorner(wide, wide) = cross(X, GX);
        H.topRightCorner(wide, add) = cross(X, GD.leftCols(add));
        H.bottomLeftCorner(add, wide) = H.topRightCorner(wide, add).transpose();
        H.bottomRightCorner(add, add) = cross(D.leftCols(add), GD.leftCols(add));
        const Mat Y = pairs(H), Y1 = Y.topRows(wide), Y2 = Y.bottomRows(add);
        turn(X, Y1, &D, &Y2);
        turn(AX, Y1, &AD, &Y2);
        turn(GX, Y1, &GD, &Y2);
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  correction %d: %.2e, %d vectors\n", steps, worst, no);
        if (next.empty() || stuck) break;
        open = next;
        old = std::min((int)open.size(), wide - (int)open.size());
        Mat last(add, old);
        for (int j = 0; j < old; j++) last.col(j) = Y2.col(open[open.size() - 1 - (size_t)j]);
        if (old > 0) { turn(D, last); turn(AD, last); turn(GD, last); }
    }
    if (*std::max_element(res.begin(), res.end()) > 0.01 && steps == 12) fail("the modes did not converge");
    return steps;
}

// The last step of a search. X: the pairs found, x' A x = 1, the first k of them asked for. exact: the errors of the solves do not show
static void finish(const Pencil &p, Tall<double> &X, Pairs &out, int k, bool both_signs, double tol, double noise, bool exact)
{
    // The basis carries the errors of the quick solves. Where they show, inverse iteration with accurate ones and the
    // projection on its result, whose matrices follow from A W = G X alone, take them out again.
    const auto &fine = p.solve_fine ? p.solve_fine : p.solve_A;
    const int n = p.n, wide = (int)X.cols();
    Tall<double> W, AW;
    if (p.definite && exact) {
        // The basis has not seen A, nor what lies in the null space of G. The pairs are A^-1 G of vectors in the basis, which has
        // no part there; that and all else is tested with products that are new: A^-1 G (sum of x / theta) against the sum of x,
        // with random signs and every x at length one, or the slowest motions would hide the others. off is the root of the
        // mean square of the single errors
        Tall<double> s(n, 1), g(n, 1), z(n, 1);
        Mat with(k, 1), by(k, 1);
        double may = tol * tol, off = 0, size = 0; // one pair may be as far off as tol, and all as far as their residuals
        for (int j = 0; j < k; j++) {
            const double length = X.col(j).norm();
            with(j, 0) = (noise_at((uint64_t)j) < 0 ? -1 : 1) / std::max(length, 1e-300);
            by(j, 0) = with(j, 0) / out.theta[(size_t)j];
            may += out.res[(size_t)j] * out.res[(size_t)j];
        }
        times(X.leftCols(k), by, s);
        p.G(s.data(), g.data(), 1);
        fine(g.data(), z.data(), 1);
        times(X.leftCols(k), with, s);
        for (int i = 0; i < n; i++) { const double d = z(i, 0) - s(i, 0); off += d * d; size += s(i, 0) * s(i, 0); }
        off = std::sqrt(off / std::max(size, 1e-300));
        may /= k;
        exact = off < 3 * std::sqrt(may);
        if (std::getenv("FS_THIN_TIMES")) std::fprintf(stderr, "  true residual %.1e, by the recurrence %.1e\n", off, std::sqrt(may));
        lap(" search: true residual");
    }
    for (int pass = 0; pass < 4 && !exact; pass++) {
        out.polish++;
        AW.size(n, wide);
        p.G(X.data(), AW.data(), wide);
        W.size(n, wide);
        fine(AW.data(), W.data(), wide);
        out.res.assign((size_t)k, 0.0);
        double worst = 0;
        for (int j = 0; j < wide; j++) {
            const double t = out.theta[(size_t)j];
            if (t == 0) continue;
            W.col(j) /= t;
            AW.col(j) /= t;
            if (j < k) worst = std::max(worst, out.res[(size_t)j] = (W.col(j) - X.col(j)).norm() / X.col(j).norm());
        }
        Tall<double> GW;
        Mat P = cross(W, AW);
        GW.size(n, wide);
        p.G(W.data(), GW.data(), wide);
        Mat Q = cross(W, GW);
        P = 0.5 * (P + P.transpose()).eval();
        Q = 0.5 * (Q + Q.transpose()).eval();
        const Eigen::GeneralizedSelfAdjointEigenSolver<Mat> gs(Q, P);
        if (gs.info() != Eigen::Success) break; // pairs with theta = 0: they stay as they are
        const auto &t = gs.eigenvalues();
        std::vector<int> o((size_t)wide);
        for (int j = 0; j < wide; j++) o[(size_t)j] = j;
        std::sort(o.begin(), o.end(), [&](int a, int b) { return both_signs ? std::fabs(t[a]) > std::fabs(t[b]) : t[a] > t[b]; });
        Mat Z(wide, wide);
        for (int j = 0; j < wide; j++) {
            Z.col(j) = gs.eigenvectors().col(o[(size_t)j]);
            out.theta[(size_t)j] = t[o[(size_t)j]];
        }
        times(W, Z, X);
        if (worst < std::max(1e-5, 10 * tol)) break; // it was that much before this pass
    }
    out.noise = noise;
    out.theta.resize((size_t)k);
    for (int j = 0; j < k; j++) out.x.emplace_back(X.col(j).data(), X.col(j).data() + n);
}

// The search for G that is never negative (a mass), A^-1 G with the scalar product of G. Only V is kept, and G V of the last two
// blocks: a new block is large along those two alone. What is left along all others is measured with a fresh product G W.
//   R. G. Grimes, J. G. Lewis, H. D. Simon, SIAM J. Matrix Anal. Appl. 15 (1994)
//   B. Nour-Omid, B. N. Parlett, T. Ericsson, P. S. Jensen, How to implement the spectral transformation, Math. Comp. 48 (1987)
static Pairs search_definite(const Pencil &p, int count, double tol, int max_dim)
{
    const int n = p.n;
    max_dim = std::min(max_dim, n);
    count = std::min(count, n);
    Pairs out;
    if (count < 1) return out;
    // a pass over the factor takes 4 vectors, the threads share out the passes
    const int nb = std::min({p.block > 0 ? p.block : count <= 4 ? 4 : count <= 8 ? 8 : 12, n, max_dim});
    Tall<double> V(n, std::min(max_dim, count * 2 + 5 * nb) + nb); // V' G V = 1. A new block is made in its place behind the others
    Mat H = Mat::Zero(V.cols(), V.cols());                         // V' G A^-1 G V
    int m = 0;                                                     // columns of V in use
    struct Block { Tall<double> G; int at = 0, k = 0; } last, before; // G V of the last two blocks
    Tall<double> U; // G W, then G V of the new block
    Mat slip;       // the product kept of the last block is G (V_last + V slip), V all blocks before it

    auto times_G = [&](int at, int k, Tall<double> &Y) {
        Y.size(n, k);
        p.G(V.col(at).data(), Y.data(), k);
    };
    auto room = [&](int k) {
        if (m + k <= V.cols()) return;
        const int nc = std::max(m + k, std::min(max_dim + nb, (int)V.cols() * 3 / 2));
        V.widen(nc);
        Mat H2 = Mat::Zero(nc, nc);
        H2.topLeftCorner(H.rows(), H.cols()) = H;
        H = H2;
    };
    // Makes the k columns W behind V orthonormal, to V as well. Returns how many are new; W = V C + V_new R. fresh: W is not
    // A^-1 G V of the last block
    auto append = [&](int k, bool fresh, Mat &C, Mat &R) {
        auto W = V.middleCols(m, k);
        C = Mat::Zero(m, k);
        if (!fresh) {
            const Mat a = cross(last.G.leftCols(last.k), W);
            const Mat b = before.k > 0 ? cross(before.G.leftCols(before.k), W) : Mat(0, k);
            take_out(V.middleCols(last.at, last.k), a, W);
            if (before.k > 0) take_out(V.middleCols(before.at, before.k), b, W);
            C.middleRows(last.at, last.k) = a;
            if (before.k > 0) C.middleRows(before.at, before.k) = b;
        }
        Vec unit((size_t)k, 0.0); // the scale of each column
        Mat S, h;                 // S: W' G W
        Eigen::SelfAdjointEigenSolver<Mat> es;
        std::vector<int> keep;
        for (int pass = 0; pass < 3; pass++) {
            times_G(m, k, U);
            if (m > 0) {
                h = cross(V.leftCols(m), U);
                take_out(V.leftCols(m), h, W);
                C += h;
            }
            S = cross(W, U);
            S = 0.5 * (S + S.transpose()).eval();
            double big = 0;
            for (int j = 0; j < k; j++) big = std::max(big, unit[(size_t)j] = std::sqrt(std::max(0.0, S(j, j)) + C.col(j).squaredNorm()));
            for (double &u : unit) u = u > 1e-11 * big ? 1.0 / u : 0.0;
            Mat T = S;
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++) T(i, j) *= unit[(size_t)i] * unit[(size_t)j];
            es.compute(T);
            keep.clear();
            for (int j = k - 1; j >= 0; j--)
                if (es.eigenvalues()[j] > 1e-15) keep.push_back(j);
            // This pass took out next to nothing, so what it leaves is rounding over the length that remains, 1e-10 at most: it
            // does not add up from step to step. A block that was not near orthogonal before takes a second one
            if (m == 0 || keep.empty() || (es.eigenvalues()[keep.back()] > 1e-12 && (pass > 0 || !fresh))) break;
        }
        const int add = (int)std::min<size_t>(keep.size(), (size_t)std::max(0, max_dim - m));
        Mat Q(k, add);
        for (int j = 0; j < add; j++)
            for (int i = 0; i < k; i++) Q(i, j) = unit[(size_t)i] * es.eigenvectors()(i, keep[(size_t)j]) / std::sqrt(es.eigenvalues()[keep[(size_t)j]]);
        R = Q.transpose() * S;
        if (add == 0) return 0;
        // U is still G W of before the pass: what the pass took out, over the length that remains, is its error. It is known, and
        // the next step takes it out of C: noise 1e-14 instead of 3e-9 there
        slip = m > 0 ? Mat(h * Q) : Mat(0, add);
        const bool stale = m > 0 && slip.colwise().norm().maxCoeff() > 1e-8;
        if (stale) slip.setZero();
        by_rows(n, [&](int, Eigen::Index r, Eigen::Index nr) {
            Mat y = V.block(r, m, nr, k) * Q;
            V.block(r, m, nr, add) = y;
            if (stale) return;
            y.noalias() = U.block(r, 0, nr, k) * Q;
            U.block(r, 0, nr, add) = y;
        });
        if (stale) times_G(m, add, U);
        return add;
    };
    // The new block, whose product is in U, becomes the last one
    auto turn_over = [&](int at, int k) {
        std::swap(before.at, last.at);
        std::swap(before.k, last.k);
        before.G.a.swap(last.G.a);
        last.G.a.swap(U.a);
        last.at = at;
        last.k = k;
        if (before.k > 0) before.G.at(n, before.k);
        last.G.at(n, k);
        U.at(0, 0);
    };
    Mat link; // R of the step that made the last block
    uint64_t drawn = 0;
    auto start = [&](int k) { // new directions in the range of A^-1 G
        room(k);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < k; j++)
            for (int i = 0; i < n; i++) V(i, m + j) = noise_at(drawn + (uint64_t)j * (uint64_t)n + (uint64_t)i);
        drawn += (uint64_t)k * (uint64_t)n;
        Tall<double> B;
        times_G(m, k, B);
        p.solve_A(B.data(), V.col(m).data(), k);
        B.drop();
        Mat C, R;
        const int add = append(k, true, C, R);
        link = Mat();
        if (add > 0) { turn_over(m, add); m += add; }
        return add;
    };
    double noise = 0;
    bool told = false;
    if (start(nb) == 0) { out.complete = true; return out; } // G = 0
    lap(" search: start");
    Mat C, R;
    Eigen::SelfAdjointEigenSolver<Mat> es;
    std::vector<int> order;
    for (;;) {
        out.steps++;
        const int m0 = m, first = last.at, cur = last.k;
        room(cur);
        p.solve_A(last.G.data(), V.col(m0).data(), cur);
        lap(" search: solve");
        const Mat was = slip;
        const int add = append(cur, false, C, R);
        if (first > 0) { // A^-1 G V = V H + V_last link, the link from the block before the last alone
            C.topRows(first) -= H.topLeftCorner(first, first) * was;
            if (link.size() > 0) C.middleRows(first, cur) -= link * was.middleRows(before.at, before.k);
        }
        link = R;
        lap(" search: orthogonal");
        // A^-1 G V of the last block is orthogonal to all blocks but its neighbours and V' G A^-1 G V is symmetric, up to the
        // errors of the solves: below them no residual can fall
        if (before.k > 0 && before.at > 0) noise = std::max(noise, C.topRows(before.at).colwise().norm().maxCoeff());
        noise = std::max(noise, (C.middleRows(first, cur) - C.middleRows(first, cur).transpose()).colwise().norm().maxCoeff());
        H.block(0, first, m0, cur) = C;
        H.block(first, 0, cur, m0) = C.transpose();
        es.compute(H.topLeftCorner(m0, m0));
        const auto &th = es.eigenvalues();
        order.resize((size_t)m0);
        for (int i = 0; i < m0; i++) order[(size_t)i] = m0 - 1 - i; // the largest first
        // residual of a Ritz pair in the norm of G: |R y_last|. With the step of inverse iteration below, the error in the norm of
        // A is no larger
        int good = 0;
        const double top = std::fabs(th[order[0]]);
        auto left = [&](int i) { return add > 0 ? (R * es.eigenvectors().col(i).segment(first, cur)).norm() : 0.0; };
        if (p.soft && !told && m0 > 1 && std::fabs(th[order[1]]) < 1e-2 * top && left(order[0]) < 1e-4 * top) {
            told = true;
            Tall<double> x(n, 1);
            times(V.leftCols(m0), es.eigenvectors().col(order[0]) * std::sqrt(top), x);
            p.soft(x.data());
        }
        for (int k = 0; k < std::min(count, m0); k++) {
            const int i = order[(size_t)k];
            const double size = std::max(std::fabs(th[i]), 1e-12 * top);
            const double r = left(i), rounding = std::min(4 * noise, 1e-6 * size);
            if (r > std::max(tol * size, rounding)) break;
            // What two pairs still lack mixes them, by r r2 / size over the distance of their values: at most 2e-4. Values that
            // agree to 1e-7 are one, with any two vectors of their plane
            if (k + 1 < m0) {
                const double apart = std::fabs(th[i] - th[order[(size_t)k + 1]]);
                if (apart > 1e-7 * size && r * left(order[(size_t)k + 1]) > std::max(2e-4 * apart * size, rounding * rounding)) break;
            }
            good++;
        }
        // The two that follow must have taken shape as well: a pair that is still on its way could belong before them
        bool done = good >= count && m0 >= std::min(n, count + 2);
        for (int k = count; done && k < std::min(count + 2, m0); k++)
            done = left(order[(size_t)k]) <= 0.1 * std::max(std::fabs(th[order[(size_t)k]]), 1e-3 * std::fabs(th[order[(size_t)count - 1]]));
        if (done || m0 >= max_dim || (add == 0 && m0 >= n)) {
            const int k = std::min(count, done ? count : good);
            out.complete = done || (add == 0 && good >= std::min(count, m0));
            if (k == 0) return out;
            int wide = std::min(m0, k + 4); // the neighbours help the last ones to converge
            while (wide > k && std::fabs(th[order[(size_t)wide - 1]]) < 1e-10 * top) wide--;
            Mat Y(m0, wide);
            for (int j = 0; j < wide; j++) {
                Y.col(j) = es.eigenvectors().col(order[(size_t)j]);
                out.theta.push_back(th[order[(size_t)j]]);
            }
            U.drop(), last.G.drop(), before.G.drop();
            // A^-1 G X = X theta + V_new R Y_last: a step of inverse iteration that has been paid for already. x' A x = 1
            Mat T = Mat::Zero(m0 + add, wide);
            out.res.assign((size_t)k, 0.0);
            for (int j = 0; j < wide; j++) {
                const double t = std::fabs(out.theta[(size_t)j]);
                T.col(j).head(m0) = Y.col(j);
                if (add > 0 && t > 1e-10 * top) T.col(j).tail(add) = R * Y.col(j).segment(first, cur) / out.theta[(size_t)j];
                const double r = T.col(j).tail(add).norm();
                if (j < k) out.res[(size_t)j] = r;
                T.col(j) *= std::sqrt(std::max(t, 1e-10 * top) / (1.0 + r * r));
            }
            Tall<double> X(n, wide);
            times(V.leftCols(m0 + add), T, X);
            V.drop();
            finish(p, X, out, k, false, tol, noise / std::max(top, 1e-300), done && noise <= tol * std::fabs(out.theta[(size_t)k - 1]));
            return out;
        }
        if (add > 0) { turn_over(m0, add); m = m0 + add; }
        else if (start(std::min(nb, max_dim - m0)) == 0) max_dim = m0; // an invariant subspace: nothing else is in the range of G
    }
}

// T: the precision of the basis. Single does for a search whose pairs are corrected at the end.
template <class T> static Pairs search(const Pencil &p, int count, bool both_signs, double tol, int max_dim)
{
    const double wanted = tol;
    if (p.A) tol = std::max(tol, 2e-2); // the error of a shape at which the search ends: the corrections do the rest
    const int n = p.n;
    max_dim = std::min(max_dim, n);
    count = std::min(count, n);
    Pairs out;
    if (count < 1) return out;
    // a pass over the factor takes 4 vectors, the threads share out the passes
    const int nb = std::min({p.block > 0 ? p.block : count <= 4 ? 4 : count <= 8 ? 8 : 12, n, max_dim});
    Tall<T> V(n, std::min(max_dim, count * 2 + 6 * nb)), AV(n, V.cols()); // V' A V = 1
    Mat H = Mat::Zero(V.cols(), V.cols());                          // V' G V
    int m = 0; // columns of V in use
    double tilt[2] = {1e-15, 1e-15}; // of the last two blocks: how far they are from orthogonal to the blocks before them, at most

    // Appends the part of (W, AW) that is new. Returns the number of new columns; R: W = V C + V_new R
    auto append = [&](Tall<double> &W, Tall<double> &AW, Mat *C, Mat *R) {
        const int k = (int)W.cols();
        Vec unit((size_t)k, 0.0); // the scale of each column
        double big = 0;
        for (int j = 0; j < k; j++) big = std::max(big, unit[(size_t)j] = std::sqrt(std::max(0.0, W.col(j).dot(AW.col(j)))));
        for (double &u : unit) u = u > 1e-11 * big ? 1.0 / u : 0.0;
        if (C) *C = Mat::Zero(m, k);
        Eigen::SelfAdjointEigenSolver<Mat> es;
        std::vector<int> keep;
        Mat inner; // W' A W
        for (int pass = 0; pass < 2; pass++) {
            if (m > 0) {
                const Mat h = cross(V.leftCols(m), AW);
                take_out(V.leftCols(m), h, W);
                take_out(AV.leftCols(m), h, AW);
                if (C) *C += h;
            }
            Mat S = cross(W, AW);
            inner = S;
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++) S(i, j) *= unit[(size_t)i] * unit[(size_t)j];
            S = 0.5 * (S + S.transpose()).eval();
            es.compute(S);
            keep.clear();
            for (int j = k - 1; j >= 0; j--)
                if (es.eigenvalues()[j] > 1e-15) keep.push_back(j); // W and AW agree to the accuracy of the solves, about 1e-9
            // what is left of the old directions is rounding over the length that remains. The pass below takes out a little
            if (m == 0 || keep.empty() || es.eigenvalues()[keep.back()] > 1e-12) break;
        }
        const int add = std::min((int)keep.size(), max_dim - m);
        if (m + add > V.cols()) {
            const int nc = std::min(max_dim, std::max(m + add, (int)V.cols() * 3 / 2));
            V.widen(nc);
            AV.widen(nc);
            Mat H2 = Mat::Zero(nc, nc);
            H2.topLeftCorner(H.rows(), H.cols()) = H;
            H = H2;
        }
        Mat Q(k, add);
        for (int j = 0; j < add; j++)
            for (int i = 0; i < k; i++) Q(i, j) = unit[(size_t)i] * es.eigenvectors()(i, keep[(size_t)j]) / std::sqrt(es.eigenvalues()[keep[(size_t)j]]);
        if constexpr (std::is_same_v<T, double>) {
            if (add > 0) {
                times(W, Q, V.middleCols(m, add));
                times(AW, Q, AV.middleCols(m, add));
                // The division by a small number brings old directions back. A block has large products with the last two alone,
                // so what is left of the old directions in those two, over that number, bounds what is left in this one. Above
                // 1e-9, the error of the solves, once more; without the bound it would grow by that number at every step.
                //   H. D. Simon, The Lanczos algorithm with partial reorthogonalization, Math. Comp. 42 (1984)
                double left = std::max(tilt[0], tilt[1]) / std::sqrt(es.eigenvalues()[keep[(size_t)add - 1]]);
                if (m > 0 && left > 1e-9) {
                    left = 1e-15;
                    const Mat h = cross(V.leftCols(m), AV.middleCols(m, add));
                    take_out(V.leftCols(m), h, V.middleCols(m, add));
                    take_out(AV.leftCols(m), h, AV.middleCols(m, add));
                }
                tilt[0] = tilt[1];
                tilt[1] = m > 0 ? left : 1e-15;
            }
            if (R) *R = Q.transpose() * inner;
        } else {
            if (R) *R = Q.transpose() * inner;
            if (add > 0) {
                turn(W, Q);
                turn(AW, Q);
                if (m > 0) {
                    const Mat h = cross(V.leftCols(m), AW.leftCols(add));
                    take_out(V.leftCols(m), h, W.leftCols(add));
                    take_out(AV.leftCols(m), h, AW.leftCols(add));
                }
                by_rows(n, [&](int, Eigen::Index r, Eigen::Index nr) {
                    V.block(r, m, nr, add) = W.block(r, 0, nr, add).template cast<T>();
                    AV.block(r, m, nr, add) = AW.block(r, 0, nr, add).template cast<T>();
                });
            }
        }
        return add;
    };
    auto times_G = [&](const Part &X, Tall<double> &Y) {
        Y.size(n, X.cols());
        p.G(X.data(), Y.data(), (int)X.cols());
    };
    uint64_t drawn = 0;
    auto start = [&](int k) { // new directions in the range of A^-1 G
        Tall<double> W(n, k), AW;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < k; j++)
            for (int i = 0; i < n; i++) W(i, j) = noise_at(drawn + (uint64_t)j * (uint64_t)n + (uint64_t)i);
        drawn += (uint64_t)k * (uint64_t)n;
        times_G(W, AW);
        p.solve_A(AW.data(), W.data(), k);
        return append(W, AW, nullptr, nullptr);
    };
    int cur = start(nb);
    lap(" search: start");
    int first = 0, before = 0; // the last block: columns first .. first + cur; the one before it starts at `before`
    double noise = 0;
    bool told = false;
    if (cur == 0) { out.complete = true; return out; } // G = 0
    m = cur;
    Tall<double> W, AW;
    Mat C, R;
    Eigen::SelfAdjointEigenSolver<Mat> es;
    std::vector<int> order;
    for (;;) {
        out.steps++;
        W.size(n, cur);
        if constexpr (std::is_same_v<T, double>) times_G(V.middleCols(first, cur), AW); // A W = G V
        else {
            by_rows(n, [&](int, Eigen::Index r, Eigen::Index nr) { W.middleRows(r, nr) = V.block(r, first, nr, cur).template cast<double>(); });
            times_G(W, AW);
        }
        p.solve_A(AW.data(), W.data(), cur);
        lap(" search: solve");
        const int m0 = m;
        const int add = append(W, AW, &C, &R);
        lap(" search: orthogonal");
        // G V of the last block is A-orthogonal to all blocks but its neighbours and V' G V is symmetric, up to the errors of
        // the solves: below them no residual can fall
        if (before > 0) noise = std::max(noise, C.topRows(before).colwise().norm().maxCoeff());
        noise = std::max(noise, (C.middleRows(first, cur) - C.middleRows(first, cur).transpose()).colwise().norm().maxCoeff());
        H.block(0, first, m0, cur) = C;
        H.block(first, 0, cur, m0) = C.transpose();
        es.compute(H.topLeftCorner(m0, m0));
        order.resize((size_t)m0);
        for (int i = 0; i < m0; i++) order[(size_t)i] = i;
        const auto &th = es.eigenvalues();
        std::sort(order.begin(), order.end(), [&](int a, int b) { return both_signs ? std::fabs(th[a]) > std::fabs(th[b]) : th[a] > th[b]; });
        // residual of a Ritz pair in the norm of A: |R y_last|
        int good = 0;
        const double top = std::fabs(th[order[0]]);
        auto left = [&](int i) { return add > 0 ? (R * es.eigenvectors().col(i).segment(first, cur)).norm() : 0.0; };
        if (p.soft && !told && m0 > 1 && std::fabs(th[order[1]]) < 1e-2 * top && left(order[0]) < 1e-4 * top) {
            told = true;
            Tall<double> x(n, 1);
            times(V.leftCols(m0), es.eigenvectors().col(order[0]), x);
            p.soft(x.data());
        }
        for (int k = 0; k < std::min(count, m0); k++) {
            const int i = order[(size_t)k];
            const double size = std::max(std::fabs(th[i]), 1e-12 * top);
            if (left(i) > std::max(tol * size, std::min(4 * noise, 1e-6 * size))) break;
            good++;
        }
        // The two that follow must have taken shape as well: a pair that is still on its way could belong before them
        bool done = good >= count && m0 >= std::min(n, count + 2);
        for (int k = count; done && k < std::min(count + 2, m0); k++)
            done = left(order[(size_t)k]) <= 0.1 * std::max(std::fabs(th[order[(size_t)k]]), 1e-3 * std::fabs(th[order[(size_t)count - 1]]));
        if (done || m0 >= max_dim || (add == 0 && m0 >= n)) {
            const int k = std::min(count, done ? count : good);
            out.complete = done || (add == 0 && good >= std::min(count, m0));
            if (k == 0) return out;
            int wide = std::min(m0, p.A ? (k + 5) / 4 * 4 : k + 4); // the neighbours help the last ones to converge; a pass over a rough factor takes 4 or 8
            while (wide > k && std::fabs(th[order[(size_t)wide - 1]]) < 1e-10 * top) wide--;
            Mat Y(m0, wide);
            for (int j = 0; j < wide; j++) {
                Y.col(j) = es.eigenvectors().col(order[(size_t)j]);
                out.theta.push_back(th[order[(size_t)j]]);
            }
            Tall<double> X(n, wide);
            times(V.leftCols(m0), Y, X);
            // A^-1 G X = X theta + V_new R Y_last: a step of inverse iteration that has been paid for already
            out.res.assign((size_t)k, 0.0);
            if (add > 0) {
                Mat Z = R * Y.middleRows(first, cur);
                Vec len((size_t)wide, 1.0);
                for (int j = 0; j < wide; j++) {
                    const double t = std::fabs(out.theta[(size_t)j]);
                    if (t > 1e-10 * top) Z.col(j) /= out.theta[(size_t)j];
                    else Z.col(j).setZero();
                    const double r = Z.col(j).norm();
                    if (j < k) out.res[(size_t)j] = r;
                    len[(size_t)j] = 1.0 / std::sqrt(1.0 + r * r);
                }
                take_out(V.middleCols(m0, add), -Z, X);
                for (int j = 0; j < wide; j++) X.col(j) *= len[(size_t)j];
            }
            if (p.A) {
                V.drop(), AV.drop(), W.drop(), AW.drop(); // the corrections hold as much again
                out.polish = correct(p, X, out.theta, k, both_signs, wanted, out.res);
                out.noise = noise / std::max(top, 1e-300);
                out.theta.resize((size_t)k);
                for (int j = 0; j < k; j++) out.x.emplace_back(X.col(j).data(), X.col(j).data() + n);
                return out;
            }
            finish(p, X, out, k, both_signs, tol, noise / std::max(top, 1e-300), done && noise <= tol * std::fabs(out.theta[(size_t)k - 1]));
            return out;
        }
        before = first;
        if (add > 0) {
            first = m0;
            cur = add;
            m = m0 + add;
        } else { // an invariant subspace: go on with new directions
            const int k = start(std::min(nb, max_dim - m0));
            if (k == 0) max_dim = m0; // nothing else is in the range of G
            else { first = m0; cur = k; m = m0 + k; continue; }
            first = m0 - cur;
        }
    }
}

Pairs largest_pairs(const Pencil &p, int count, bool both_signs, double tol, int max_dim)
{
    if (p.definite && !p.A && !both_signs) return search_definite(p, count, tol, max_dim);
    return p.A ? search<float>(p, count, both_signs, tol, max_dim) : search<double>(p, count, both_signs, tol, max_dim);
}

} // namespace fs::thin
