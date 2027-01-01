// Kernels of the solves with a sparse factor (spchol.cpp), for right-hand sides that lie side by side: n: Z -= L C,
// t: C -= L^T Z, tri_n and tri_t: the triangle with inverted diagonal. L: m x k, column-major; a row of C and Z holds V numbers.
//
// L comes from memory, and its columns are too short for the processor to see a pattern. A sweep reads it from one end to the
// other, eight columns at a time: the kernels ask for the next eight while they work at these. The same result as without.

constexpr int AHEAD = 8; // columns
template <int G, class T> static inline void fetch(const T *l, std::ptrdiff_t ll, int i) // G columns, once per line of the cache
{
    if (i & (64 / (int)sizeof(T) - 1)) return;
#pragma GCC unroll 8
    for (int g = 0; g < G; g++) _mm_prefetch((const char *)(l + g * ll), _MM_HINT_T0);
}

template <class T> struct OneRhs {
    typedef typename Simd<T>::S S;
    typedef typename S::V Vec;
    static constexpr int V = 1, W = S::W;
    template <int G> static inline void ng(int m, const T *l, std::ptrdiff_t ll, const T *c, T *z)
    {
        Vec cc[G];
#pragma GCC unroll 8
        for (int q = 0; q < G; q++) cc[q] = S::bc(c + q);
        int i = 0;
        for (; i + W <= m; i += W) {
            fetch<G>(l + i + AHEAD * ll, ll, i);
            Vec v = S::load(z + i);
#pragma GCC unroll 8
            for (int q = 0; q < G; q++) v = S::fnma(S::load(l + q * ll + i), cc[q], v);
            S::store(z + i, v);
        }
        for (; i < m; i++) { // rounded as in the vectors: where the rows are split does not matter
            T v = z[i];
            for (int q = 0; q < G; q++) v = std::fma(-l[q * ll + i], c[q], v);
            z[i] = v;
        }
    }
    template <int G> static inline void tg(int m, const T *l, std::ptrdiff_t ll, const T *z, T *c)
    {
        Vec a[G];
#pragma GCC unroll 8
        for (int q = 0; q < G; q++) a[q] = S::zero();
        int i = 0;
        for (; i + W <= m; i += W) {
            fetch<G>(l + i - AHEAD * ll, ll, i);
            const Vec v = S::load(z + i);
#pragma GCC unroll 8
            for (int q = 0; q < G; q++) a[q] = S::fma(S::load(l + q * ll + i), v, a[q]);
        }
        if (i < m) { // the lanes behind row m count as zero
            const Vec mk = S::mask(m - i), v = S::band(S::load(z + i), mk);
#pragma GCC unroll 8
            for (int q = 0; q < G; q++) a[q] = S::fma(S::band(S::load(l + q * ll + i), mk), v, a[q]);
        }
        for (int q = 0; q < G; q++) {
            alignas(32) T t[W];
            S::store(t, a[q]);
            T s = 0;
            for (int k = 0; k < W; k++) s += t[k];
            c[q] -= s;
        }
    }
    static void n(int m, const T *l, std::ptrdiff_t ll, int k, const T *c, T *z)
    {
        int j = 0;
        if (m <= 0) return;
        for (; j + 8 <= k; j += 8) ng<8>(m, l + j * ll, ll, c + j, z);
        for (; j + 4 <= k; j += 4) ng<4>(m, l + j * ll, ll, c + j, z);
        for (; j < k; j++) ng<1>(m, l + j * ll, ll, c + j, z);
    }
    static void t(int m, const T *l, std::ptrdiff_t ll, int k, const T *z, T *c) // the last columns first
    {
        int j = k;
        if (m <= 0) return;
        while (j & 3) j--, tg<1>(m, l + j * ll, ll, z, c + j);
        if (j & 4) j -= 4, tg<4>(m, l + j * ll, ll, z, c + j);
        while (j > 0) j -= 8, tg<8>(m, l + j * ll, ll, z, c + j);
    }
    static void row(T *y, const T *x, T f) { *y -= f * *x; }
    static void scale(T *y, T f) { *y *= f; }
    static void add(T *y, const T *x) { *y += *x; }
    static void corner_n(int g, const T *t, std::ptrdiff_t ll, T *y) // the triangle of g <= 8 columns
    {
        for (int q = 0; q < g; q++) {
            for (int p = 0; p < q; p++) row(y + q, y + p, t[q + p * ll]);
            scale(y + q, t[q + q * ll]);
        }
    }
    static void corner_t(int g, const T *t, std::ptrdiff_t ll, T *y)
    {
        for (int q = g - 1; q >= 0; q--) {
            for (int p = q + 1; p < g; p++) row(y + q, y + p, t[p + q * ll]);
            scale(y + q, t[q + q * ll]);
        }
    }
};

template <class T, class S_, int NV> struct WideRhs { // NV vectors per row
    typedef S_ S;
    typedef typename S::V Vec;
    static constexpr int W = S::W, V = NV * W, R = 8 / NV;
    template <int H, int G> static inline void ng(const T *l, std::ptrdiff_t ll, const T *c, T *z) // H rows, G columns
    {
        Vec a[H * NV];
#pragma GCC unroll 8
        for (int q = 0; q < H * NV; q++) a[q] = S::load(z + q * W);
#pragma GCC unroll 8
        for (int g = 0; g < G; g++) {
            Vec x[NV];
#pragma GCC unroll 8
            for (int v = 0; v < NV; v++) x[v] = S::load(c + (g * NV + v) * W);
#pragma GCC unroll 8
            for (int h = 0; h < H; h++) {
                const Vec b = S::bc(l + h + g * ll);
#pragma GCC unroll 8
                for (int v = 0; v < NV; v++) a[h * NV + v] = S::fnma(b, x[v], a[h * NV + v]);
            }
        }
#pragma GCC unroll 8
        for (int q = 0; q < H * NV; q++) S::store(z + q * W, a[q]);
    }
    template <int H> static inline void tg(int m, const T *l, std::ptrdiff_t ll, const T *z, T *c) // H columns
    {
        Vec a[H * NV];
#pragma GCC unroll 8
        for (int q = 0; q < H * NV; q++) a[q] = S::load(c + q * W);
        for (int i = 0; i < m; i++, l++, z += V) {
            fetch<H>(l - AHEAD * ll, ll, i);
            Vec x[NV];
#pragma GCC unroll 8
            for (int v = 0; v < NV; v++) x[v] = S::load(z + v * W);
#pragma GCC unroll 8
            for (int h = 0; h < H; h++) {
                const Vec b = S::bc(l + h * ll);
#pragma GCC unroll 8
                for (int v = 0; v < NV; v++) a[h * NV + v] = S::fnma(b, x[v], a[h * NV + v]);
            }
        }
#pragma GCC unroll 8
        for (int q = 0; q < H * NV; q++) S::store(c + q * W, a[q]);
    }
    template <int G> static void ngs(int m, const T *l, std::ptrdiff_t ll, const T *c, T *z)
    {
        int i = 0;
        for (; i + R <= m; i += R) {
            fetch<G>(l + i + AHEAD * ll, ll, i);
            ng<R, G>(l + i, ll, c, z + i * V);
        }
        // a row alone waits for each of its G steps: the rows left over go together too
        if constexpr (R > 4) if (i + 4 <= m) { ng<4, G>(l + i, ll, c, z + i * V); i += 4; }
        if constexpr (R > 2) if (i + 2 <= m) { ng<2, G>(l + i, ll, c, z + i * V); i += 2; }
        if (i < m) ng<1, G>(l + i, ll, c, z + i * V);
    }
    static void n(int m, const T *l, std::ptrdiff_t ll, int k, const T *c, T *z)
    {
        if (m <= 0) return;
        for (; k >= 8; k -= 8, l += 8 * ll, c += 8 * V) ngs<8>(m, l, ll, c, z);
        switch (k) {
        case 1: ngs<1>(m, l, ll, c, z); break;
        case 2: ngs<2>(m, l, ll, c, z); break;
        case 3: ngs<3>(m, l, ll, c, z); break;
        case 4: ngs<4>(m, l, ll, c, z); break;
        case 5: ngs<5>(m, l, ll, c, z); break;
        case 6: ngs<6>(m, l, ll, c, z); break;
        case 7: ngs<7>(m, l, ll, c, z); break;
        default: break;
        }
    }
    static void t(int m, const T *l, std::ptrdiff_t ll, int k, const T *z, T *c) // the last columns first
    {
        int j = k;
        if (m <= 0) return;
        if (j & 1) j -= 1, tg<1>(m, l + j * ll, ll, z, c + j * V);
        if constexpr (R > 2) if (j & 2) j -= 2, tg<2>(m, l + j * ll, ll, z, c + j * V);
        if constexpr (R > 4) if (j & 4) j -= 4, tg<4>(m, l + j * ll, ll, z, c + j * V);
        while (j > 0) j -= R, tg<R>(m, l + j * ll, ll, z, c + j * V);
    }
    static void add(T *y, const T *x) { for (int v = 0; v < V; v += W) S::store(y + v, S::add(S::load(y + v), S::load(x + v))); }
    // The triangle of G columns: a finished row goes into all the others at once.
    template <int G> static void cn(const T *t, std::ptrdiff_t ll, T *y)
    {
        Vec a[G * NV];
#pragma GCC unroll 16
        for (int q = 0; q < G * NV; q++) a[q] = S::load(y + q * W);
#pragma GCC unroll 8
        for (int p = 0; p < G; p++) {
            const Vec d = S::bc(t + p + p * ll);
#pragma GCC unroll 8
            for (int v = 0; v < NV; v++) { a[p * NV + v] = S::mul(d, a[p * NV + v]); S::store(y + (p * NV + v) * W, a[p * NV + v]); }
#pragma GCC unroll 8
            for (int q = p + 1; q < G; q++) {
                const Vec b = S::bc(t + q + p * ll);
#pragma GCC unroll 8
                for (int v = 0; v < NV; v++) a[q * NV + v] = S::fnma(b, a[p * NV + v], a[q * NV + v]);
            }
        }
    }
    template <int G> static void ct(const T *t, std::ptrdiff_t ll, T *y)
    {
        Vec a[G * NV];
#pragma GCC unroll 16
        for (int q = 0; q < G * NV; q++) a[q] = S::load(y + q * W);
#pragma GCC unroll 8
        for (int p = G - 1; p >= 0; p--) {
            const Vec d = S::bc(t + p + p * ll);
#pragma GCC unroll 8
            for (int v = 0; v < NV; v++) { a[p * NV + v] = S::mul(d, a[p * NV + v]); S::store(y + (p * NV + v) * W, a[p * NV + v]); }
#pragma GCC unroll 8
            for (int q = 0; q < p; q++) {
                const Vec b = S::bc(t + p + q * ll);
#pragma GCC unroll 8
                for (int v = 0; v < NV; v++) a[q * NV + v] = S::fnma(b, a[p * NV + v], a[q * NV + v]);
            }
        }
    }
    static void corner_n(int g, const T *t, std::ptrdiff_t ll, T *y)
    {
        switch (g) {
        case 1: cn<1>(t, ll, y); break;
        case 2: cn<2>(t, ll, y); break;
        case 3: cn<3>(t, ll, y); break;
        case 4: cn<4>(t, ll, y); break;
        case 5: cn<5>(t, ll, y); break;
        case 6: cn<6>(t, ll, y); break;
        case 7: cn<7>(t, ll, y); break;
        default: cn<8>(t, ll, y); break;
        }
    }
    static void corner_t(int g, const T *t, std::ptrdiff_t ll, T *y)
    {
        switch (g) {
        case 1: ct<1>(t, ll, y); break;
        case 2: ct<2>(t, ll, y); break;
        case 3: ct<3>(t, ll, y); break;
        case 4: ct<4>(t, ll, y); break;
        case 5: ct<5>(t, ll, y); break;
        case 6: ct<6>(t, ll, y); break;
        case 7: ct<7>(t, ll, y); break;
        default: ct<8>(t, ll, y); break;
        }
    }
};

template <class O, class T> static void tri_n(int k, const T *l, std::ptrdiff_t ll, T *c) // C = L^-1 C
{
    constexpr int V = O::V;
    for (int j = 0; j < k; j += 8) {
        const int g = std::min(8, k - j);
        const T *t = l + j + j * ll;
        T *y = c + j * V;
        O::corner_n(g, t, ll, y);
        O::n(k - j - g, t + g, ll, g, y, y + g * V);
    }
}
template <class O, class T> static void tri_t(int k, const T *l, std::ptrdiff_t ll, T *c) // C = L^-T C
{
    constexpr int V = O::V;
    for (int j = (k - 1) / 8 * 8; j >= 0; j -= 8) {
        const int g = std::min(8, k - j);
        const T *t = l + j + j * ll;
        T *y = c + j * V;
        O::t(k - j - g, t + g, ll, g, y + g * V, y);
        O::corner_t(g, t, ll, y);
    }
}
