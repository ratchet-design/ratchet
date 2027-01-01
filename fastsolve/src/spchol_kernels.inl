// The dense kernels of the sparse Cholesky factorization for one vector width. spchol.cpp includes this file once per
// instruction set, inside a namespace that defines Simd<T>::S; every function here is compiled for that set, so nothing in
// it may be called before the processor was asked (no lambdas either: they would not get the set).

// C(:, 0:N) = A B^T (OP 0), C -= A B^T (1) or C = -A B^T (2) for the columns c[0..N), A: MV vectors x k, B: N x k with
// column stride sb. C is loaded first and reduced term by term. Summing the product up on its own and
// subtracting it once is more accurate, but in float it refused thin plates of tet10 that are positive definite (pivots came
// out below the true ones instead of above, tests/chol_bench.cpp tet10:60x60x1).
template <class T, int N, int MV, int OP>
inline void mm(int k, const T *a, std::ptrdiff_t la, const T *b, std::ptrdiff_t sb, T *const *c)
{
    typedef typename Simd<T>::S S;
    typedef typename S::V V;
    constexpr int W = S::W;
    constexpr bool SUB = OP != 0;
#define FS_ROW(j) \
    if constexpr (OP == 2 && j < N) { \
        _mm_prefetch((const char *)c[j], _MM_HINT_T0); \
        _mm_prefetch((const char *)(c[j] + MV * W - 1), _MM_HINT_T0); \
    } \
    V c0##j = OP == 1 && j < N ? S::load(c[j < N ? j : 0]) : S::zero(); \
    V c1##j = OP == 1 && j < N && MV > 1 ? S::load(c[j < N ? j : 0] + W) : S::zero();
    FS_ROW(0) FS_ROW(1) FS_ROW(2) FS_ROW(3) FS_ROW(4) FS_ROW(5)
#undef FS_ROW
    for (int p = 0; p < k; p++, a += la, b += sb) {
        const V a0 = S::load(a), a1 = MV > 1 ? S::load(a + W) : a0;
#define FS_ROW(j) \
        if constexpr (j < N) { \
            const V t = S::bc(b + j); \
            c0##j = SUB ? S::fnma(a0, t, c0##j) : S::fma(a0, t, c0##j); \
            if constexpr (MV > 1) c1##j = SUB ? S::fnma(a1, t, c1##j) : S::fma(a1, t, c1##j); \
        }
        FS_ROW(0) FS_ROW(1) FS_ROW(2) FS_ROW(3) FS_ROW(4) FS_ROW(5)
#undef FS_ROW
    }
#define FS_ROW(j) \
    if constexpr (j < N) { \
        S::store(c[j], c0##j); \
        if constexpr (MV > 1) S::store(c[j] + W, c1##j); \
    }
    FS_ROW(0) FS_ROW(1) FS_ROW(2) FS_ROW(3) FS_ROW(4) FS_ROW(5)
#undef FS_ROW
}

// X L^T = C - A B^T for MV vectors of rows and N columns: C at c is overwritten by X. t: the N x N lower triangle L with
// inverted diagonal. m: the lanes of the last vector that belong to the rows. The others keep their values (EDGE = keep:
// they are written back; untouched: they are not even written, another thread may be at work there).
template <class T, int N, int MV, int EDGE>
inline void mmtr(int k, const T *a, std::ptrdiff_t la, const T *b, std::ptrdiff_t sb, T *c, std::ptrdiff_t lc, const T *t,
                 std::ptrdiff_t lt, const typename Simd<T>::S::M *m)
{
    typedef typename Simd<T>::S S;
    typedef typename S::V V;
    constexpr int W = S::W;
#define FS_ROW(j) \
    V c0##j = j < N ? S::load(c + (j < N ? j : 0) * lc) : S::zero(), c1##j = j < N && MV > 1 ? S::load(c + (j < N ? j : 0) * lc + W) : S::zero();
    FS_ROW(0) FS_ROW(1) FS_ROW(2) FS_ROW(3) FS_ROW(4) FS_ROW(5)
#undef FS_ROW
    for (int p = 0; p < k; p++, a += la, b += sb) {
        const V a0 = S::load(a), a1 = MV > 1 ? S::load(a + W) : a0;
#define FS_ROW(j) \
        if constexpr (j < N) { \
            const V u = S::bc(b + j); \
            c0##j = S::fnma(a0, u, c0##j); \
            if constexpr (MV > 1) c1##j = S::fnma(a1, u, c1##j); \
        }
        FS_ROW(0) FS_ROW(1) FS_ROW(2) FS_ROW(3) FS_ROW(4) FS_ROW(5)
#undef FS_ROW
    }
#define FS_DIV(j) \
    if constexpr (j < N) { \
        const V u = S::bc(t + j + j * lt); \
        c0##j = S::mul(c0##j, u); \
        if constexpr (MV > 1) c1##j = S::mul(c1##j, u); \
    }
#define FS_ELIM(i, j) \
    if constexpr (i < N) { \
        const V u = S::bc(t + i + j * lt); \
        c0##i = S::fnma(c0##j, u, c0##i); \
        if constexpr (MV > 1) c1##i = S::fnma(c1##j, u, c1##i); \
    }
    FS_DIV(0) FS_ELIM(1, 0) FS_ELIM(2, 0) FS_ELIM(3, 0) FS_ELIM(4, 0) FS_ELIM(5, 0)
    FS_DIV(1) FS_ELIM(2, 1) FS_ELIM(3, 1) FS_ELIM(4, 1) FS_ELIM(5, 1)
    FS_DIV(2) FS_ELIM(3, 2) FS_ELIM(4, 2) FS_ELIM(5, 2)
    FS_DIV(3) FS_ELIM(4, 3) FS_ELIM(5, 3)
    FS_DIV(4) FS_ELIM(5, 4)
    FS_DIV(5)
#undef FS_DIV
#undef FS_ELIM
#define FS_ROW(j) \
    if constexpr (j < N) { \
        T *q = c + j * lc; \
        T *const e = MV > 1 ? q + W : q; \
        const V z = MV > 1 ? c1##j : c0##j; \
        if constexpr (MV > 1) S::store(q, c0##j); \
        if (!m) S::store(e, z); \
        else if constexpr (EDGE == untouched) S::store(e, z, *m); \
        else S::store(e, S::blend(S::load(e), z, *m)); \
    }
    FS_ROW(0) FS_ROW(1) FS_ROW(2) FS_ROW(3) FS_ROW(4) FS_ROW(5)
#undef FS_ROW
}

template <class T> using MmFn = void (*)(int, const T *, std::ptrdiff_t, const T *, std::ptrdiff_t, T *const *);
template <class T, int MV, int OP> MmFn<T> mm_fn(int nc)
{
    static const MmFn<T> f[NR] = {mm<T, 1, MV, OP>, mm<T, 2, MV, OP>, mm<T, 3, MV, OP>,
                                  mm<T, 4, MV, OP>, mm<T, 5, MV, OP>, mm<T, 6, MV, OP>};
    return f[nc - 1];
}
template <class T>
using MmtrFn = void (*)(int, const T *, std::ptrdiff_t, const T *, std::ptrdiff_t, T *, std::ptrdiff_t, const T *,
                        std::ptrdiff_t, const typename Simd<T>::S::M *);
template <class T, int MV, int EDGE> MmtrFn<T> mmtr_fn(int nc)
{
    static const MmtrFn<T> f[NR] = {mmtr<T, 1, MV, EDGE>, mmtr<T, 2, MV, EDGE>, mmtr<T, 3, MV, EDGE>,
                                    mmtr<T, 4, MV, EDGE>, mmtr<T, 5, MV, EDGE>, mmtr<T, 6, MV, EDGE>};
    return f[nc - 1];
}

// L L^T of the leading nc x nc lower triangle (nc <= NR), diagonal inverted. -1, or the column whose pivot is not
// positive; the pivot is left in its place.
template <class T> inline int potrf_tile(int nc, T *a, std::ptrdiff_t la)
{
    for (int j = 0; j < nc; j++) {
        T d = a[j + j * la];
        for (int p = 0; p < j; p++) d -= a[j + p * la] * a[j + p * la];
        if (!(d > 0)) { a[j + j * la] = d; return j; }
        const T inv = 1 / std::sqrt(d);
        a[j + j * la] = inv;
        for (int i = j + 1; i < nc; i++) {
            T v = a[i + j * la];
            for (int p = 0; p < j; p++) v -= a[i + p * la] * a[j + p * la];
            a[i + j * la] = v * inv;
        }
    }
    return -1;
}

// Rows [r0, r1) of X L^T = A for the panel at a, whose first w rows hold L. b: L's rows in slivers of NR (pack_tri).
template <class T, int EDGE = keep> void trsm_rows(T *a, std::ptrdiff_t la, int w, int r0, int r1, const T *b)
{
    typedef typename Simd<T>::S S;
    constexpr int W = S::W, MR = 2 * W;
    for (int r = r0; r < r1; r += MR) {
        const int left = r1 - r, mv = left > W ? 2 : 1, tail = left - (mv - 1) * W;
        typename S::M m{}, *mp = nullptr;
        if (tail < W) { m = S::mask(tail); mp = &m; }
        const T *bj = b;
        for (int j = 0; j < w; j += NR) {
            const int nc = std::min(NR, w - j);
            T *t = a + j + j * la;
            if (mv == 2 && nc == NR) mmtr<T, NR, 2, EDGE>(j, a + r, la, bj, NR, a + r + j * la, la, t, la, mp);
            else (mv == 2 ? mmtr_fn<T, 2, EDGE>(nc) : mmtr_fn<T, 1, EDGE>(nc))(j, a + r, la, bj, NR, a + r + j * la, la, t, la, mp);
            bj += NR * j;
        }
    }
}

template <class T> void pack_tri(const T *a, std::ptrdiff_t la, int w, T *b)
{
    for (int j = 0; j < w; j += NR) {
        const int nc = std::min(NR, w - j);
        for (int p = 0; p < j; p++, b += NR)
            for (int q = 0; q < nc; q++) b[q] = a[j + q + p * la];
    }
}

// The same of the triangle in the columns [c0, c0 + w); c0: a multiple of the slab.
template <class T> void pack_tri(const T *a, const CholSlabs &g, int c0, int w, T *b)
{
    for (int j = 0; j < w; j += NR) {
        const int nc = std::min(NR, w - j);
        for (int h = 0; h < j; h += g.nb) {
            const std::ptrdiff_t la = g.ld(c0 + h);
            const T *v = a + g.at(c0 + h) + c0 + j;
            for (int p = h, e = std::min(j, h + g.nb); p < e; p++, v += la, b += NR)
                for (int q = 0; q < nc; q++) b[q] = v[q];
        }
    }
}

// L L^T of the leading w x w lower triangle of a panel; the answer is that of potrf_tile
template <class T, int EDGE = keep> int potrf_block(T *a, std::ptrdiff_t la, int w)
{
    constexpr int W = Simd<T>::S::W, MR = 2 * W, TV = (NR + W - 1) / W;
    T tmp[NR * TV * W];
    T *tc[NR];
    for (int q = 0; q < NR; q++) tc[q] = tmp + q * TV * W;
    for (int j = 0; j < w; j += NR) {
        const int nc = std::min(NR, w - j);
        T *d = a + j + j * la;
        if (j) {
            mm_fn<T, TV, 0>(nc)(j, a + j, la, a + j, la, tc);
            for (int q = 0; q < nc; q++)
                for (int i = q; i < nc; i++) d[i + q * la] -= tc[q][i];
        }
        const int bad = potrf_tile(nc, d, la);
        if (bad >= 0) return j + bad;
        for (int r = j + nc; r < w; r += MR) { // only behind a full tile
            const int left = w - r, mv = left > W ? 2 : 1, tail = left - (mv - 1) * W;
            typename Simd<T>::S::M m{}, *mp = nullptr;
            if (tail < W) { m = Simd<T>::S::mask(tail); mp = &m; }
            if (mv == 2) mmtr<T, NR, 2, EDGE>(j, a + r, la, a + j, la, a + r + j * la, la, d, la, mp);
            else mmtr<T, NR, 1, EDGE>(j, a + r, la, a + j, la, a + r + j * la, la, d, la, mp);
        }
    }
    return -1;
}

// Rows [0, nc) of a (leading dimension la) as the factor B of a product: slivers of NR rows, zeros behind the last row.
template <class T> void pack_b(const T *a, std::ptrdiff_t la, int nc, int k, T *b)
{
    for (int j = 0; j < nc; j += NR, a += NR) {
        const int q1 = std::min(NR, nc - j);
        const T *p = a;
        if (q1 == NR)
            for (int i = 0; i < k; i++, p += la, b += NR) { b[0] = p[0]; b[1] = p[1]; b[2] = p[2]; b[3] = p[3]; b[4] = p[4]; b[5] = p[5]; }
        else
            for (int i = 0; i < k; i++, p += la, b += NR)
                for (int q = 0; q < NR; q++) b[q] = q < q1 ? p[q] : 0;
    }
}

// The same as the factor A: slivers of MR rows.
template <class T> void pack_a(const T *a, std::ptrdiff_t la, int nr, int k, T *b)
{
    typedef typename Simd<T>::S S;
    constexpr int W = S::W, MR = 2 * W;
    for (int i = 0; i < nr; i += MR, a += MR) {
        const int q1 = std::min(MR, nr - i);
        const T *p = a;
        if (q1 == MR)
            for (int j = 0; j < k; j++, p += la, b += MR) { S::store(b, S::load(p)); S::store(b + W, S::load(p + W)); }
        else
            for (int j = 0; j < k; j++, p += la, b += MR)
                for (int q = 0; q < MR; q++) b[q] = q < q1 ? p[q] : 0;
    }
}

// C -= A B^T, or C = -A B^T (fresh), for the tile nr x nc at row r0 and column c0 of slabs, from two packed factors; nothing outside of it is touched. lower: a
// tile on the diagonal, whose part above it is not wanted.
template <class T>
void update_tile(T *c, const CholSlabs &g, int r0, int c0, int nr, int nc, bool lower, const T *a, const T *b, int k, bool fresh)
{
    constexpr int W = Simd<T>::S::W, MR = 2 * W, MC = sizeof(T) == 8 ? 96 : 192; // so many rows of a stay in the L2 cache
    alignas(64) T tmp[NR * MR + W]; // a masked load reads up to W further
    T *cc[NR], *tc[NR];
    for (int q = 0; q < NR; q++) tc[q] = tmp + q * MR;
    for (int i0 = 0; i0 < nr; i0 += MC)
    for (int j = 0, i1 = std::min(nr, i0 + MC); j < (lower ? std::min(nc, i1) : nc); j += NR) {
        const int q1 = std::min(NR, nc - j);
        const T *bj = b + (size_t)j * k;
        const std::ptrdiff_t lc = g.ld(c0 + j); // NR divides a slab
        T *const cj = c + g.at(c0 + j) + r0;
        for (int i = lower ? std::max(i0, j / MR * MR) : i0; i < i1; i += MR) {
            for (int q = 0; q < q1; q++) cc[q] = cj + i + q * lc;
            if (i + MR <= nr) {
                if (q1 < NR) (fresh ? mm_fn<T, 2, 2>(q1) : mm_fn<T, 2, 1>(q1))(k, a + (size_t)i * k, MR, bj, NR, cc);
                else if (fresh) mm<T, NR, 2, 2>(k, a + (size_t)i * k, MR, bj, NR, cc);
                else mm<T, NR, 2, 1>(k, a + (size_t)i * k, MR, bj, NR, cc);
                continue;
            }
            mm_fn<T, 2, 0>(q1)(k, a + (size_t)i * k, MR, bj, NR, tc);
            for (int q = 0; q < q1; q++) for (int r = i; r < nr; r++) cc[q][r - i] = (fresh ? 0 : cc[q][r - i]) - tc[q][r - i];
        }
    }
}

// X L^T = A for the m rows from row x0 on in the columns [c0, c0 + w) of slabs, with the triangle L in the rows c0 .. c0 + w of
// the same columns. c0: a multiple of the slab, tri: pack_tri of L. The answer goes to x and to pa: slivers of MR
// rows x w one after the other, zeros behind the last row. It is solved in pa, where the rows of a sliver are contiguous.
// shared: nothing behind row m is written, another thread may be at work there.
template <class T>
void solve_rows(T *a, const CholSlabs &g, int x0, int c0, int w, int m, const T *tri, T *pa, bool shared)
{
    typedef typename Simd<T>::S S;
    constexpr int W = S::W, MR = 2 * W, ROWS = 96 / MR * MR;
    const int step = w <= 192 ? w : BLOCK; // blocks of columns whose share of tri stays in the L2 cache
    for (int r0 = 0; r0 < m; r0 += ROWS) {
        const int r1 = std::min(m, r0 + ROWS);
        for (int h = 0; h < w; h += g.nb) {
            const std::ptrdiff_t la = g.ld(c0 + h);
            const T *x = a + g.at(c0 + h) + x0;
            const int e = std::min(w, h + g.nb);
            for (int r = r0; r < r1; r += MR) {
                const T *q = x + r;
                T *p = pa + (size_t)r * w + (size_t)h * MR;
                const int left = m - r;
                if (left >= MR)
                    for (int j = h; j < e; j++, q += la, p += MR) {
                        _mm_prefetch((const char *)(q + MR), _MM_HINT_T0);
                        S::store(p, S::load(q));
                        S::store(p + W, S::load(q + W));
                    }
                else
                    for (int j = h; j < e; j++, q += la, p += MR)
                        for (int i = 0; i < MR; i++) p[i] = i < left ? q[i] : 0;
            }
        }
        for (int c = 0; c < w; c += step)
            for (int r = r0; r < r1; r += MR) {
                T *p = pa + (size_t)r * w;
                for (int j = c, e = std::min(w, c + step); j < e; j += NR) {
                    const int nc = std::min(NR, w - j);
                    const T *b = tri + (std::ptrdiff_t)j * (j - NR) / 2, *t = a + g.at(c0 + j) + c0 + j;
                    const std::ptrdiff_t la = g.ld(c0 + j);
                    if (m - r <= W) mmtr_fn<T, 1, keep>(nc)(j, p, MR, b, NR, p + (std::ptrdiff_t)j * MR, MR, t, la, nullptr);
                    else if (nc == NR) mmtr<T, NR, 2, keep>(j, p, MR, b, NR, p + (std::ptrdiff_t)j * MR, MR, t, la, nullptr);
                    else mmtr_fn<T, 2, keep>(nc)(j, p, MR, b, NR, p + (std::ptrdiff_t)j * MR, MR, t, la, nullptr);
                }
            }
        for (int h = 0; h < w; h += g.nb) {
            const std::ptrdiff_t la = g.ld(c0 + h);
            T *x = a + g.at(c0 + h) + x0;
            const int e = std::min(w, h + g.nb);
            for (int r = r0; r < r1; r += MR) {
                T *q = x + r;
                const T *p = pa + (size_t)r * w + (size_t)h * MR;
                if (shared && m - r < MR) for (int j = h; j < e; j++, q += la, p += MR) for (int i = 0; i < m - r; i++) q[i] = p[i];
                else if (m - r > W) for (int j = h; j < e; j++, q += la, p += MR) { S::store(q, S::load(p)); S::store(q + W, S::load(p + W)); }
                else for (int j = h; j < e; j++, q += la, p += MR) S::store(q, S::load(p));
            }
        }
    }
}

// The rows [j0, j1) of pa (solve_rows) as the factor B of a product: slivers of NR rows. N: rows of a sliver that lie in
// the first of the two slivers of pa it takes part in.
template <class T, int N> void repack(int k, const T *x, const T *y, T *b)
{
    constexpr int MR = 2 * Simd<T>::S::W;
    for (int p = 0; p < k; p++, x += MR, y += MR, b += NR) {
        for (int q = 0; q < N; q++) b[q] = x[q];
        for (int q = N; q < NR; q++) b[q] = y[q - N];
    }
}
template <class T> void pack_b_of_a(const T *pa, int m, int w, int j0, int j1, T *b)
{
    typedef void (*Fn)(int, const T *, const T *, T *);
    static const Fn f[NR] = {repack<T, 1>, repack<T, 2>, repack<T, 3>, repack<T, 4>, repack<T, 5>, repack<T, 6>};
    constexpr int MR = 2 * Simd<T>::S::W;
    for (int j = j0; j < j1; j += NR, b += (size_t)NR * w) {
        const int i = j / MR * MR;
        const T *x = pa + (size_t)i * w;
        f[std::min(NR, i + MR - j) - 1](w, x + (j - i), i + MR < m ? x + (size_t)MR * w : x, b); // no rows there: any numbers
    }
}

// C = -A B^T (k0 = 0) or C -= A B^T on and below the diagonal of an m x m matrix, for its rows [i0, i1) and columns
// [j0, j1) and the columns [k0, k1) of the factors. pa: solve_rows, pb: pack_b_of_a of [j0, j1). i0 is a multiple of MR, i1
// too or m. The strips also write a few entries above the diagonal and behind row m.
template <class T>
void update_block(T *c, std::ptrdiff_t lc, int m, int i0, int i1, int j0, int j1, const T *pa, const T *pb, int w, int k0, int k1)
{
    constexpr int W = Simd<T>::S::W, MR = 2 * W;
    T *cc[NR];
    for (int j = j0; j < j1; j += NR) {
        const int q1 = std::min(NR, j1 - j);
        const T *b = pb + (size_t)(j - j0) * w + (size_t)k0 * NR;
        for (int i = std::max(i0, j / MR * MR); i < i1; i += MR) {
            for (int q = 0; q < q1; q++) cc[q] = c + i + (j + q) * lc;
            const T *a = pa + (size_t)i * w + (size_t)k0 * MR;
            if (m - i <= W) (k0 ? mm_fn<T, 1, 1>(q1) : mm_fn<T, 1, 2>(q1))(k1 - k0, a, MR, b, NR, cc);
            else if (q1 < NR) (k0 ? mm_fn<T, 2, 1>(q1) : mm_fn<T, 2, 2>(q1))(k1 - k0, a, MR, b, NR, cc);
            else if (k0) mm<T, NR, 2, 1>(k1 - k0, a, MR, b, NR, cc);
            else mm<T, NR, 2, 2>(k1 - k0, a, MR, b, NR, cc);
        }
    }
}

template <class T> CholKernels<T> table()
{
    return {Simd<T>::S::W, potrf_block<T, keep>, trsm_rows<T, keep>, potrf_block<T, untouched>, trsm_rows<T, untouched>,
            pack_a<T>, update_tile<T>, solve_rows<T>, pack_b_of_a<T>, update_block<T>};
}
