// fastmesh/native/fm_tet_refine.h - points for the inside of the bodies (a part of fm_tet.cpp).
//
// Own code, written from these papers:
//  - Points on the Voronoi segment behind a finished face, so that the mesh grows in layers from the surface:
//    S. Rebay, "Efficient unstructured mesh generation by means of Delaunay triangulation and Bowyer-Watson algorithm",
//    Journal of Computational Physics 106 (1993); D. Engwirda, "Locally-optimal Delaunay-refinement and
//    optimisation-based mesh generation", PhD thesis, University of Sydney (2014).
//  - Cavities that stop at the given faces and shrink until they are star-shaped: P. L. George and H. Borouchaki,
//    "Delaunay Triangulation and Meshing" (1998).
//
// A tet is done when its circumradius is at most `grain` times the wanted size at its corners. The wanted size inside is
// the linear interpolation of the sizes at the corners of the tet that a new point falls into, so it grades smoothly
// from one side of the surface to the other.

struct Field {  // wanted size on a regular grid, smallest corner first, x fastest
    const double* v = nullptr;
    double lo[3], d;
    int32_t n[3];
    double at(const double* p) const {
        double g[3];
        int32_t i[3];
        for (int k = 0; k < 3; ++k) {
            double q = std::min(std::max((p[k] - lo[k]) / d, 0.0), double(n[k] - 1));
            i[k] = std::min(int32_t(q), std::max(n[k] - 2, 0));
            g[k] = q - i[k];
        }
        double s = 0;
        for (int c = 0; c < 8; ++c) {
            double f = 1;
            size_t o = 0, st = 1;
            for (int k = 0; k < 3; ++k) { const int b = c >> k & 1; f *= b ? g[k] : 1 - g[k]; o += st * size_t(std::min(i[k] + b, n[k] - 1)); st *= size_t(n[k]); }
            if (f > 0) s += f * v[o];
        }
        return s;
    }
};

struct Refine {
    Mesh& m;
    Work& w;
    double grain = 1.1;    // largest circumradius over wanted size
    double reach = 1.15;   // wanted edge length over wanted size
    double apart = 0.8;    // smallest distance between a new point and the others over wanted size
    double hmax = 1e300;
    const Field* field = nullptr;
    Buf<float> rq;         // circumradius over the allowed one, for every tet
    std::vector<int32_t> act, nxt;
    bool blocked = false;  // the last try came to a wall between two blocks

    Refine(Mesh& m_, Work& w_) : m(m_), w(w_) {}

    double wanted(const Tet& T) const {
        double c[4];
        for (int k = 0; k < 4; ++k) c[k] = 0.25 * (m.pt(T.v[0])[k] + m.pt(T.v[1])[k] + m.pt(T.v[2])[k] + m.pt(T.v[3])[k]);
        return std::min(std::min(c[3], hmax), field ? field->at(c) : 1e300);
    }
    int need(int32_t t) const {  // about how many tets will fill the place of this one
        const Tet& T = m.t[t];
        const double *a = m.pt(T.v[0]), *b = m.pt(T.v[1]), *c = m.pt(T.v[2]), *d = m.pt(T.v[3]), h = wanted(T);
        double u[3], v[3], z[3], g[3];
        for (int k = 0; k < 3; ++k) { u[k] = b[k] - a[k]; v[k] = c[k] - a[k]; z[k] = d[k] - a[k]; }
        cross(u, v, g);
        return int(std::min(1e6, dot(g, z) / (h * h * h)));
    }
    void rate(int32_t t) {
        double c[3];
        const double r = sqrt(ball(m, m.t[t], c)) / (grain * wanted(m.t[t]));
        rq[t] = r < 1e30 ? float(r) : 1e30f;
    }
    bool front(int32_t t, int f) const { const int32_t n = m.t[t].n[f]; return n < 0 ? !blocks(n) : (m.fl[t] >> f & 1) || rq[n >> 2] <= 1; }

    // The cavity of the point x from the tet t0 that has it in its ball. False when the point has no good place: too near
    // to another point or to a given face, or not to be seen from all sides. Sets the wanted size of the point.
    bool dig_at(int32_t p, int32_t t0) {
        double* X = m.x.p + 4 * size_t(p);
        const __m256d P = _mm256_load_pd(X);
        double near2 = 1e300, h = -1;
        w.cav.n = w.seen.n = 0;
        w.cav.push(t0);
        m.fl[t0] |= CAV;
        int32_t home = -1;
        for (size_t i = 0; i < w.cav.n && !blocked; ++i) {
            const int32_t t = w.cav[i];
            const Tet& T = m.t[t];
            for (int f = -1; f < 4; ++f) {
                int32_t u = t;
                if (f >= 0) {
                    if (m.fl[t] >> f & 1) { blocked |= blocks(T.n[f]); continue; }
                    u = T.n[f] >> 2;
                    if (m.fl[u] & (CAV | SEEN)) continue;
                } else if (i) continue;
                const Four q = four(m.x.p, m.t[u].v, P);
                if (f >= 0 && !(hsum(_mm256_mul_pd(q.s, q.l)) > q.bi)) { m.fl[u] |= SEEN; w.seen.push(u); continue; }
                if (f >= 0) { m.fl[u] |= CAV; w.cav.push(u); }
                alignas(32) double l[4], s[4];
                _mm256_store_pd(l, q.l);
                near2 = std::min(near2, std::min(std::min(l[0], l[1]), std::min(l[2], l[3])));
                if (home < 0 && !_mm256_movemask_pd(_mm256_cmp_pd(q.s, _mm256_set1_pd(-q.bo), _CMP_LT_OQ))) {
                    home = u;
                    _mm256_store_pd(s, _mm256_max_pd(q.s, _mm256_setzero_pd()));
                    h = 0;
                    for (int k = 0; k < 4; ++k) h += s[k] * m.pt(m.t[u].v[k])[3];
                    h /= s[0] + s[1] + s[2] + s[3];
                }
            }
        }
        for (size_t i = 0; i < w.seen.n; ++i) m.fl[w.seen[i]] &= uint8_t(~SEEN);
        bool ok = home >= 0 && !blocked;
        if (ok) {
            h = std::min(h, hmax);
            if (field) h = std::min(h, field->at(X));
            X[3] = h;
            ok = near2 >= apart * apart * h * h;
        }
        if (ok) ok = shape(p, home, h);
        for (size_t i = 0; i < w.cav.n; ++i) m.fl[w.cav[i]] &= uint8_t(~CAV);
        return ok;
    }
    // Lists the faces of the cavity; tets with a face that the point sees badly leave it. The tet home stays.
    bool shape(int32_t p, int32_t home, double h) {
        const double* X = m.pt(p);
        for (int pass = 0; pass < 6; ++pass) {
            bool again = false;
            w.bnd.n = 0;
            for (size_t i = 0; i < w.cav.n; ++i) {
                const int32_t t = w.cav[i];
                if (!(m.fl[t] & CAV)) continue;
                const Tet& T = m.t[t];
                for (int f = 0; f < 4; ++f) {
                    const bool con = m.fl[t] >> f & 1;
                    if (!con && (m.fl[T.n[f] >> 2] & CAV)) continue;
                    const int32_t a = T.v[FV[f][0]], b = T.v[FV[f][1]], c = T.v[FV[f][2]];
                    const double *A = m.pt(a), *B = m.pt(b), *C = m.pt(c);
                    double u[3], v[3], x[3], g[3];
                    for (int k = 0; k < 3; ++k) { u[k] = B[k] - A[k]; v[k] = C[k] - A[k]; x[k] = X[k] - A[k]; }
                    cross(u, v, g);
                    const double hi = dot(g, x), g2 = dot(g, g), least = con ? 0.3 * h : 0.02 * h;
                    if (hi > 0 && hi * hi > least * least * g2) { w.bnd.push({a, b, c, T.n[f], uint8_t(con)}); continue; }
                    if (con || t == home) { if (con && hi <= 0 && t != home) { m.fl[t] &= uint8_t(~CAV); again = true; break; } return false; }
                    m.fl[t] &= uint8_t(~CAV);
                    again = true;
                    break;
                }
            }
            if (!again) { if (pass) settle(home); return true; }
            // what is no longer joined to the home tet through its faces leaves too
            settle(home);
        }
        return false;
    }
    // Keeps the part of the cavity that is joined to home, in the list too.
    void settle(int32_t home) {
        w.st.n = 0;
        w.st.push(home);
        m.fl[home] |= SEEN;
        for (size_t i = 0; i < w.st.n; ++i) {
            const int32_t t = w.st[i];
            for (int f = 0; f < 4; ++f) {
                if (m.fl[t] >> f & 1) continue;
                const int32_t u = m.t[t].n[f] >> 2;
                if ((m.fl[u] & CAV) && !(m.fl[u] & SEEN)) { m.fl[u] |= SEEN; w.st.push(u); }
            }
        }
        for (size_t i = 0; i < w.cav.n; ++i) if (!(m.fl[w.cav[i]] & SEEN)) m.fl[w.cav[i]] &= uint8_t(~CAV);
        for (size_t i = 0; i < w.st.n; ++i) m.fl[w.st[i]] &= uint8_t(~SEEN);
        w.cav.swap(w.st);
    }
    // A free point that the cavity would swallow?
    bool swallows() {
        for (size_t i = 0; i < w.bnd.n; ++i) w.loc[w.bnd[i].a] = w.loc[w.bnd[i].b] = w.loc[w.bnd[i].c] = 0;
        bool any = false;
        for (size_t i = 0; i < w.cav.n; ++i) for (int k = 0; k < 4; ++k) any |= w.loc[m.t[w.cav[i]].v[k]] < 0;
        for (size_t i = 0; i < w.bnd.n; ++i) w.loc[w.bnd[i].a] = w.loc[w.bnd[i].b] = w.loc[w.bnd[i].c] = -1;
        return any;
    }
    bool put(const double* x, int32_t t) {
        const int32_t p = m.add_point(x[0], x[1], x[2], 0);
        w.points(m.vt.n);
        if (!dig_at(p, t) || swallows()) { --m.vt.n; m.x.n -= 4; return false; }
        fill(m, w, p);
        rq.resize(m.t.n);
        for (size_t i = 0; i < w.nw.n; ++i) { rate(w.nw[i]); if (rq[w.nw[i]] > 1) nxt.push_back(w.nw[i]); }
        return true;
    }
    // One new point for the tet t, behind one of its finished faces.
    bool split(int32_t t) {
        const Tet T = m.t[t];
        double c[3];
        const double r2 = ball(m, T, c), *o = m.pt(T.v[0]);
        for (int k = 0; k < 3; ++k) c[k] += o[k];
        struct Try { double x[3], rank; } tr[4];
        int nt = 0;
        for (int f = 0; f < 4; ++f) {
            if (!front(t, f)) continue;
            const double *A = m.pt(T.v[FV[f][0]]), *B = m.pt(T.v[FV[f][1]]), *C = m.pt(T.v[FV[f][2]]);
            double u[3], v[3], g[3], d[3];
            for (int k = 0; k < 3; ++k) { u[k] = B[k] - A[k]; v[k] = C[k] - A[k]; d[k] = c[k] - A[k]; }
            cross(u, v, g);
            const double gl = sqrt(dot(g, g)), away = dot(d, g) / gl, rf2 = std::max(r2 - away * away, 0.0);  // the ball's centre stands `away` over the face
            if (away <= 0) continue;
            const double L = reach * (A[3] + B[3] + C[3]) / 3, H = std::min(away, sqrt(std::max(L * L - rf2, 0.4 * L * L)));
            for (int k = 0; k < 3; ++k) tr[nt].x[k] = c[k] - (away - H) * g[k] / gl;
            tr[nt].rank = -rf2 / (L * L);
            ++nt;
        }
        if (!nt) { memcpy(tr[0].x, c, sizeof c); tr[0].rank = 0; nt = 1; }
        blocked = false;
        for (int i = 0; i < nt && !blocked; ++i) {
            int b = i;
            for (int j = i + 1; j < nt; ++j) if (tr[j].rank > tr[b].rank) b = j;
            std::swap(tr[i], tr[b]);
            if (put(tr[i].x, t)) return true;
        }
        return false;
    }
    // A few points far from each other and from the surface, so that no tet is longer than a few of the wanted sizes.
    void sow(double wide) {
        const double g = grain, a = apart;
        grain = wide; apart = 0.9 * wide;
        rq.resize(m.t.n);
        act.clear();
        for (size_t t = 0; t < m.t.n; ++t) {
            rq[t] = 0;
            if (m.fl[t] & DEAD) continue;
            rate(int32_t(t));
            if (rq[t] > 1) act.push_back(int32_t(t));
        }
        while (!act.empty()) {
            nxt.clear();
            for (int32_t t : act) {
                if ((m.fl[t] & DEAD) || rq[t] <= 1) continue;
                double c[3];
                ball(m, m.t[t], c);
                for (int k = 0; k < 3; ++k) c[k] += m.pt(m.t[t].v[0])[k];
                if (!put(c, t)) rq[t] = 1;
            }
            act.swap(nxt);
        }
        grain = g; apart = a;
    }
    // Fills the mesh. With again, only the tets marked with WAIT need points. Leaves that mark on tets that have to wait
    // because of a wall, and returns about how many tets those will become.
    int64_t run(bool again = false) {
        bool wait = false;
        rq.resize(m.t.n);
        act.clear();
        for (size_t t = 0; t < m.t.n; ++t) {
            rq[t] = 0;
            if ((m.fl[t] & DEAD) || (again && !(m.fl[t] & WAIT))) continue;
            m.fl[t] &= uint8_t(~WAIT);
            rate(int32_t(t));
            if (rq[t] > 1) act.push_back(int32_t(t));
        }
        auto done = [&](int32_t t) { 
            if (split(t)) return;
            if (!blocked) { rq[t] = 1; return; }  // when nothing fits it stays as it is
            for (size_t i = 0; i < w.cav.n; ++i) if (rq[w.cav[i]] > 1) m.fl[w.cav[i]] |= WAIT;  // a try from its neighbours would end at the same wall
            wait = true;
        };
        while (!act.empty()) {
            nxt.clear();
            int64_t did = 0;
            for (int32_t t : act) {
                if ((m.fl[t] & (DEAD | WAIT)) || rq[t] <= 1) continue;
                bool f = false;
                for (int k = 0; k < 4; ++k) f |= front(t, k);
                if (!f) { nxt.push_back(t); continue; }
                ++did;
                done(t);
            }
            if (!did) for (int32_t t : act) {
                if ((m.fl[t] & (DEAD | WAIT)) || rq[t] <= 1) continue;
                if (wait) m.fl[t] |= WAIT; else done(t);
            }
            act.swap(nxt);
        }
        int64_t n = 0;
        for (size_t t = 0; t < m.t.n; ++t) if (m.fl[t] & WAIT) n += 1 + need(int32_t(t));
        return n;
    }
};
