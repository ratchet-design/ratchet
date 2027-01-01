/*
 * dfm_native.c — Native C11 SAH-BVH ray tracer & geometry kernels for Ratchet DFM (app/dfm.py).
 * GPL-3.0-or-later. Zero external runtime dependencies (standard C11 + math.h only).
 *
 * Build (Windows, MinGW/UCRT64 gcc; plain scalar C, no CPU-specific flags):
 *   gcc -O3 -DNDEBUG -std=c11 -fno-math-errno -fno-trapping-math -shared -static -static-libgcc -o dfm_native_<hash>.dll dfm_native.c -lm
 * Build (Linux/macOS):
 *   gcc -O3 -DNDEBUG -std=c11 -fno-math-errno -fno-trapping-math -shared -fPIC -o libdfm_native_<hash>.so dfm_native.c -lm
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define DFM_API __declspec(dllexport)
#else
#define DFM_API __attribute__((visibility("default")))
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    float bmin[3];
    float bmax[3];
    int32_t first; /* leaf: start index in tris[]; internal: left child index (right = left + 1) */
    int32_t count; /* > 0 => leaf with count triangles; 0 => internal node */
} BvhNode;

typedef struct {
    double v0[3];
    double e1[3];
    double e2[3];
    int64_t orig_idx;
} TriData;

typedef struct {
    BvhNode *nodes;
    int32_t n_nodes;
    TriData *tris;
    double *nrm; /* original-order unit outward normals (3 per triangle) */
} DfmMesh;

typedef struct {
    float bmin[3];
    float bmax[3];
    float cen[3];
    int32_t idx;
} BuildTri;

static inline float flt_lo(double x) {  /* a float a little below x; past the float range it saturates, never NaN */
    if (!(x > -FLT_MAX)) return -INFINITY;
    if (x > FLT_MAX) return FLT_MAX;
    float f = (float)x;
    return f - fabsf(f) * 2.5e-7f - 1e-30f;
}

static inline float flt_hi(double x) {  /* a float a little above x; past the float range it saturates, never NaN */
    if (!(x < FLT_MAX)) return INFINITY;
    if (x < -FLT_MAX) return -FLT_MAX;
    float f = (float)x;
    return f + fabsf(f) * 2.5e-7f + 1e-30f;
}

static inline double min3(double a, double b, double c) {
    double m = a < b ? a : b;
    return m < c ? m : c;
}

static inline double max3(double a, double b, double c) {
    double m = a > b ? a : b;
    return m > c ? m : c;
}

static inline void aabb_grow_boxf(float bmin[3], float bmax[3], const float lo[3], const float hi[3]) {
    for (int a = 0; a < 3; a++) {
        if (lo[a] < bmin[a]) bmin[a] = lo[a];
        if (hi[a] > bmax[a]) bmax[a] = hi[a];
    }
}

static inline void aabb_grow_ptf(float bmin[3], float bmax[3], const float p[3]) {
    for (int a = 0; a < 3; a++) {
        if (p[a] < bmin[a]) bmin[a] = p[a];
        if (p[a] > bmax[a]) bmax[a] = p[a];
    }
}

static inline float aabb_half_areaf(const float lo[3], const float hi[3]) {
    float dx = hi[0] - lo[0];
    float dy = hi[1] - lo[1];
    float dz = hi[2] - lo[2];
    if (dx < 0.0f || dy < 0.0f || dz < 0.0f) return 0.0f;
    return dx * dy + dy * dz + dz * dx;
}

enum { SAH_BINS = 8, MAX_LEAF = 4, MAX_DEPTH = 60 };

typedef struct {
    int32_t node_idx;
    int32_t first;
    int32_t count;
    int32_t depth;
} BuildTask;

static int build_bvh(DfmMesh *m, BuildTri *bt, int32_t nT, const double *V, const int64_t *T) {  /* 0: out of memory */
    if (nT > (INT32_MAX - 2) / 2) return 0;  /* the node count 2 nT + 2 must fit an int32 index */
    int32_t cap = 2 * nT + 2;
    m->nodes = (BvhNode *)malloc((size_t)cap * sizeof(BvhNode));
    m->tris = (TriData *)malloc((size_t)nT * sizeof(TriData));
    if (!m->nodes || !m->tris) {
        free(m->nodes);
        free(m->tris);
        m->nodes = NULL;
        m->tris = NULL;
        m->n_nodes = 0;
        return 0;
    }

    BuildTask stack[128];
    int sp = 0;
    m->n_nodes = 1;
    stack[sp++] = (BuildTask){0, 0, nT, 0};

    while (sp > 0) {
        BuildTask task = stack[--sp];
        BvhNode *nd = &m->nodes[task.node_idx];

        float bmin[3] = {INFINITY, INFINITY, INFINITY};
        float bmax[3] = {-INFINITY, -INFINITY, -INFINITY};
        float cmin[3] = {INFINITY, INFINITY, INFINITY};
        float cmax[3] = {-INFINITY, -INFINITY, -INFINITY};

        for (int32_t i = task.first; i < task.first + task.count; i++) {
            aabb_grow_boxf(bmin, bmax, bt[i].bmin, bt[i].bmax);
            aabb_grow_ptf(cmin, cmax, bt[i].cen);
        }
        for (int a = 0; a < 3; a++) {
            nd->bmin[a] = bmin[a];
            nd->bmax[a] = bmax[a];
        }

        if (task.count <= MAX_LEAF || task.depth >= MAX_DEPTH) {
            nd->first = task.first;
            nd->count = task.count;
            continue;
        }

        /* 8-bin SAH split across all 3 axes (compact float32 bounds already conservatively rounded) */
        float parent_area = aabb_half_areaf(bmin, bmax);
        float best_cost = (float)task.count * parent_area;
        int best_axis = -1;
        float best_split = 0.0f;

        for (int axis = 0; axis < 3; axis++) {
            float ext = cmax[axis] - cmin[axis];
            if (ext <= 1e-6f) continue;

            float bin_lo[SAH_BINS][3], bin_hi[SAH_BINS][3];
            int32_t bin_cnt[SAH_BINS];
            for (int b = 0; b < SAH_BINS; b++) {
                bin_cnt[b] = 0;
                bin_lo[b][0] = bin_lo[b][1] = bin_lo[b][2] = INFINITY;
                bin_hi[b][0] = bin_hi[b][1] = bin_hi[b][2] = -INFINITY;
            }
            float scale = (float)SAH_BINS / ext;
            for (int32_t i = task.first; i < task.first + task.count; i++) {
                int b = (int)((bt[i].cen[axis] - cmin[axis]) * scale);
                if (b < 0) b = 0;
                if (b >= SAH_BINS) b = SAH_BINS - 1;
                bin_cnt[b]++;
                aabb_grow_boxf(bin_lo[b], bin_hi[b], bt[i].bmin, bt[i].bmax);
            }

            float left_area[SAH_BINS - 1], right_area[SAH_BINS - 1];
            int32_t left_cnt[SAH_BINS - 1], right_cnt[SAH_BINS - 1];

            float cur_lo[3] = {INFINITY, INFINITY, INFINITY};
            float cur_hi[3] = {-INFINITY, -INFINITY, -INFINITY};
            int32_t cur_cnt = 0;
            for (int b = 0; b < SAH_BINS - 1; b++) {
                if (bin_cnt[b] > 0) {
                    cur_cnt += bin_cnt[b];
                    aabb_grow_boxf(cur_lo, cur_hi, bin_lo[b], bin_hi[b]);
                }
                left_cnt[b] = cur_cnt;
                left_area[b] = cur_cnt > 0 ? aabb_half_areaf(cur_lo, cur_hi) : 0.0f;
            }

            cur_lo[0] = cur_lo[1] = cur_lo[2] = INFINITY;
            cur_hi[0] = cur_hi[1] = cur_hi[2] = -INFINITY;
            cur_cnt = 0;
            for (int b = SAH_BINS - 1; b > 0; b--) {
                if (bin_cnt[b] > 0) {
                    cur_cnt += bin_cnt[b];
                    aabb_grow_boxf(cur_lo, cur_hi, bin_lo[b], bin_hi[b]);
                }
                right_cnt[b - 1] = cur_cnt;
                right_area[b - 1] = cur_cnt > 0 ? aabb_half_areaf(cur_lo, cur_hi) : 0.0f;
            }

            for (int b = 0; b < SAH_BINS - 1; b++) {
                if (left_cnt[b] == 0 || right_cnt[b] == 0) continue;
                float cost = 0.25f * parent_area + (float)left_cnt[b] * left_area[b] + (float)right_cnt[b] * right_area[b];
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = cmin[axis] + (float)(b + 1) * (ext / (float)SAH_BINS);
                }
            }
        }

        int32_t mid = task.first;
        if (best_axis >= 0) {
            int32_t i = task.first;
            int32_t j = task.first + task.count - 1;
            while (i <= j) {
                if (bt[i].cen[best_axis] < best_split) {
                    i++;
                } else {
                    BuildTri tmp = bt[i];
                    bt[i] = bt[j];
                    bt[j] = tmp;
                    j--;
                }
            }
            mid = i;
        }
        int full_cap = m->n_nodes > cap - 2;  /* never write past the node array */
        if (mid == task.first || mid == task.first + task.count || full_cap) {
            if (task.count <= 16 || full_cap) {
                nd->first = task.first;
                nd->count = task.count;
                continue;
            }
            mid = task.first + task.count / 2;
        }

        int32_t left_idx = m->n_nodes;
        m->n_nodes += 2;
        nd->first = left_idx;
        nd->count = 0;

        int32_t left_n = mid - task.first;
        int32_t right_n = task.first + task.count - mid;
        /* Push larger child first so smaller child is processed first (bounds stack depth) */
        if (left_n >= right_n) {
            stack[sp++] = (BuildTask){left_idx, task.first, left_n, task.depth + 1};
            stack[sp++] = (BuildTask){left_idx + 1, mid, right_n, task.depth + 1};
        } else {
            stack[sp++] = (BuildTask){left_idx + 1, mid, right_n, task.depth + 1};
            stack[sp++] = (BuildTask){left_idx, task.first, left_n, task.depth + 1};
        }
    }

    /* Pack triangles into leaf-contiguous TriData array */
    for (int32_t i = 0; i < nT; i++) {
        int32_t oi = bt[i].idx;
        int64_t i0 = T[3 * (int64_t)oi + 0];
        int64_t i1 = T[3 * (int64_t)oi + 1];
        int64_t i2 = T[3 * (int64_t)oi + 2];
        const double *p0 = &V[3 * i0];
        const double *p1 = &V[3 * i1];
        const double *p2 = &V[3 * i2];
        TriData *td = &m->tris[i];
        td->v0[0] = p0[0]; td->v0[1] = p0[1]; td->v0[2] = p0[2];
        td->e1[0] = p1[0] - p0[0]; td->e1[1] = p1[1] - p0[1]; td->e1[2] = p1[2] - p0[2];
        td->e2[0] = p2[0] - p0[0]; td->e2[1] = p2[1] - p0[1]; td->e2[2] = p2[2] - p0[2];
        td->orig_idx = (int64_t)oi;
    }
    return 1;
}

DFM_API DfmMesh *dfm_mesh_build(
    const double *V, int32_t nV,
    int64_t *T, int32_t nT,
    double *out_nrm, double *out_area, double *out_cen, int32_t *out_flipped
) {
    if (!out_flipped || nV < 0 || nT < 0) return NULL;
    *out_flipped = 0;
    if (nT > 0 && (nV <= 0 || !V || !T || !out_nrm || !out_area || !out_cen)) return NULL;
    for (int64_t k = 0; k < 3 * (int64_t)nT; k++)  /* a corner index outside V would read past the vertex array */
        if (T[k] < 0 || T[k] >= nV) return NULL;
    DfmMesh *m = (DfmMesh *)calloc(1, sizeof(DfmMesh));
    if (!m) return NULL;
    if (nV <= 0 || nT <= 0) return m;

    double ref[3] = {0.0, 0.0, 0.0};
    for (int32_t i = 0; i < nV; i++) {
        ref[0] += V[3 * i + 0];
        ref[1] += V[3 * i + 1];
        ref[2] += V[3 * i + 2];
    }
    double inv_nV = 1.0 / (double)nV;
    ref[0] *= inv_nV; ref[1] *= inv_nV; ref[2] *= inv_nV;

    BuildTri *bt = (BuildTri *)malloc((size_t)nT * sizeof(BuildTri));
    m->nrm = (double *)malloc((size_t)nT * 3 * sizeof(double));
    if (!bt || !m->nrm) {
        free(bt);
        free(m->nrm);
        free(m);
        return NULL;
    }

    double vol_acc = 0.0;
    for (int32_t i = 0; i < nT; i++) {
        int64_t i0 = T[3 * (int64_t)i + 0];
        int64_t i1 = T[3 * (int64_t)i + 1];
        int64_t i2 = T[3 * (int64_t)i + 2];
        const double *p0 = &V[3 * i0];
        const double *p1 = &V[3 * i1];
        const double *p2 = &V[3 * i2];

        double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
        double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
        double cx = e1y * e2z - e1z * e2y;
        double cy = e1z * e2x - e1x * e2z;
        double cz = e1x * e2y - e1y * e2x;
        double cnorm = sqrt(cx * cx + cy * cy + cz * cz);
        double area = 0.5 * cnorm;
        double denom = cnorm > 1e-30 ? cnorm : 1e-30;
        double nx = cx / denom, ny = cy / denom, nz = cz / denom;
        double mx = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
        double my = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
        double mz = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);

        out_area[i] = area;
        out_nrm[3 * i + 0] = nx; out_nrm[3 * i + 1] = ny; out_nrm[3 * i + 2] = nz;
        out_cen[3 * i + 0] = mx; out_cen[3 * i + 1] = my; out_cen[3 * i + 2] = mz;

        vol_acc += ((mx - ref[0]) * nx + (my - ref[1]) * ny + (mz - ref[2]) * nz) * area;

        double x0 = min3(p0[0], p1[0], p2[0]), x1 = max3(p0[0], p1[0], p2[0]);
        double y0 = min3(p0[1], p1[1], p2[1]), y1 = max3(p0[1], p1[1], p2[1]);
        double z0 = min3(p0[2], p1[2], p2[2]), z1 = max3(p0[2], p1[2], p2[2]);
        bt[i].bmin[0] = flt_lo(x0); bt[i].bmin[1] = flt_lo(y0); bt[i].bmin[2] = flt_lo(z0);
        bt[i].bmax[0] = flt_hi(x1); bt[i].bmax[1] = flt_hi(y1); bt[i].bmax[2] = flt_hi(z1);
        bt[i].cen[0] = (float)(0.5 * (x0 + x1));
        bt[i].cen[1] = (float)(0.5 * (y0 + y1));
        bt[i].cen[2] = (float)(0.5 * (z0 + z1));
        bt[i].idx = i;
    }

    if (vol_acc < 0.0) {
        *out_flipped = 1;
        for (int32_t i = 0; i < nT; i++) {
            out_nrm[3 * i + 0] = -out_nrm[3 * i + 0];
            out_nrm[3 * i + 1] = -out_nrm[3 * i + 1];
            out_nrm[3 * i + 2] = -out_nrm[3 * i + 2];
            int64_t tmp = T[3 * (int64_t)i + 1];
            T[3 * (int64_t)i + 1] = T[3 * (int64_t)i + 2];
            T[3 * (int64_t)i + 2] = tmp;
        }
    }

    memcpy(m->nrm, out_nrm, (size_t)nT * 3 * sizeof(double));
    int ok = build_bvh(m, bt, nT, V, T);
    free(bt);
    if (!ok) {  /* no BVH: every ray would miss and the part would look clean */
        free(m->nrm);
        free(m);
        return NULL;
    }
    return m;
}

DFM_API void dfm_mesh_free(DfmMesh *m) {
    if (!m) return;
    free(m->nodes);
    free(m->tris);
    free(m->nrm);
    free(m);
}

static inline int aabb_hit(
    const BvhNode *nd,
    const double o[3],
    const double inv_d[3],
    const int is_zero[3],
    double tmax,
    double *t_near_out
) {
    double tmin = 0.0;
    for (int a = 0; a < 3; a++) {
        if (is_zero[a]) {
            if (o[a] < (double)nd->bmin[a] || o[a] > (double)nd->bmax[a]) return 0;
        } else {
            double t1 = ((double)nd->bmin[a] - o[a]) * inv_d[a];
            double t2 = ((double)nd->bmax[a] - o[a]) * inv_d[a];
            double lo = t1 < t2 ? t1 : t2;
            double hi = t1 < t2 ? t2 : t1;
            if (lo > tmin) tmin = lo;
            if (hi < tmax) tmax = hi;
            if (tmin > tmax) return 0;
        }
    }
    *t_near_out = tmin;
    return 1;
}

/* distance along d where the ray meets the triangle; -1: it misses (callers take only distances above 1e-5) */
static inline double ray_tri(const TriData *td, const double o[3], const double d[3]) {
    double px = d[1] * td->e2[2] - d[2] * td->e2[1];
    double py = d[2] * td->e2[0] - d[0] * td->e2[2];
    double pz = d[0] * td->e2[1] - d[1] * td->e2[0];
    double det = td->e1[0] * px + td->e1[1] * py + td->e1[2] * pz;
    if (fabs(det) <= 1e-12) return -1.0;
    double inv = 1.0 / det;
    double wx = o[0] - td->v0[0];
    double wy = o[1] - td->v0[1];
    double wz = o[2] - td->v0[2];
    double u = (wx * px + wy * py + wz * pz) * inv;
    if (u < -1e-9 || u > 1.0 + 2e-9) return -1.0;
    double qx = wy * td->e1[2] - wz * td->e1[1];
    double qy = wz * td->e1[0] - wx * td->e1[2];
    double qz = wx * td->e1[1] - wy * td->e1[0];
    double v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
    if (v < -1e-9 || (u + v) > 1.0 + 1e-9) return -1.0;
    return (td->e2[0] * qx + td->e2[1] * qy + td->e2[2] * qz) * inv;
}

static inline void ray_closest_one(
    const DfmMesh *m,
    const double o[3],
    const double d_in[3],
    double *out_dist,
    int64_t *out_hit
) {
    double dlen = sqrt(d_in[0] * d_in[0] + d_in[1] * d_in[1] + d_in[2] * d_in[2]);
    if (dlen <= 1e-12 || m->n_nodes == 0) {
        *out_dist = INFINITY;
        *out_hit = -1;
        return;
    }
    double inv_len = 1.0 / dlen;
    double d[3] = {d_in[0] * inv_len, d_in[1] * inv_len, d_in[2] * inv_len};
    double inv_d[3];
    int is_zero[3];
    for (int a = 0; a < 3; a++) {
        is_zero[a] = (fabs(d[a]) < 1e-300);
        inv_d[a] = is_zero[a] ? 0.0 : (1.0 / d[a]);
    }

    double best_t = INFINITY;
    int64_t best_hit = -1;

    double root_t;
    if (!aabb_hit(&m->nodes[0], o, inv_d, is_zero, best_t, &root_t)) {
        *out_dist = INFINITY;
        *out_hit = -1;
        return;
    }

    int32_t stack[64];
    double stack_t[64];
    int sp = 0;
    stack[sp] = 0;
    stack_t[sp] = root_t;
    sp++;

    while (sp > 0) {
        sp--;
        if (stack_t[sp] > best_t) continue;
        const BvhNode *nd = &m->nodes[stack[sp]];
        if (nd->count > 0) {
            const TriData *td = &m->tris[nd->first];
            for (int32_t k = 0; k < nd->count; k++, td++) {
                double tt = ray_tri(td, o, d);
                if (tt > 1e-5 && (tt < best_t || (tt == best_t && td->orig_idx < best_hit))) {
                    best_t = tt;
                    best_hit = td->orig_idx;
                }
            }
        } else {
            int32_t l = nd->first;
            int32_t r = l + 1;
            double tl, tr;
            int hl = aabb_hit(&m->nodes[l], o, inv_d, is_zero, best_t, &tl);
            int hr = aabb_hit(&m->nodes[r], o, inv_d, is_zero, best_t, &tr);
            if (hl && hr) {
                if (tl <= tr) {
                    stack[sp] = r; stack_t[sp] = tr; sp++;
                    stack[sp] = l; stack_t[sp] = tl; sp++;
                } else {
                    stack[sp] = l; stack_t[sp] = tl; sp++;
                    stack[sp] = r; stack_t[sp] = tr; sp++;
                }
            } else if (hl) {
                stack[sp] = l; stack_t[sp] = tl; sp++;
            } else if (hr) {
                stack[sp] = r; stack_t[sp] = tr; sp++;
            }
        }
    }

    *out_dist = (best_hit >= 0) ? (best_t * inv_len) : INFINITY;
    *out_hit = best_hit;
}

static inline uint8_t ray_any_unit(const DfmMesh *m, const double o[3], const double d[3]) {
    if (m->n_nodes == 0) return 0;
    double inv_d[3];
    int is_zero[3];
    for (int a = 0; a < 3; a++) {
        is_zero[a] = (fabs(d[a]) < 1e-300);
        inv_d[a] = is_zero[a] ? 0.0 : (1.0 / d[a]);
    }
    double root_t;
    if (!aabb_hit(&m->nodes[0], o, inv_d, is_zero, INFINITY, &root_t)) return 0;

    int32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        const BvhNode *nd = &m->nodes[stack[--sp]];
        if (nd->count > 0) {
            const TriData *td = &m->tris[nd->first];
            for (int32_t k = 0; k < nd->count; k++, td++) {
                double tt = ray_tri(td, o, d);
                if (tt > 1e-5) return 1;
            }
        } else {
            int32_t l = nd->first;
            int32_t r = l + 1;
            double tl, tr;
            int hl = aabb_hit(&m->nodes[l], o, inv_d, is_zero, INFINITY, &tl);
            int hr = aabb_hit(&m->nodes[r], o, inv_d, is_zero, INFINITY, &tr);
            if (hl && hr) {
                if (tl <= tr) {
                    stack[sp++] = r;
                    stack[sp++] = l;
                } else {
                    stack[sp++] = l;
                    stack[sp++] = r;
                }
            } else if (hl) {
                stack[sp++] = l;
            } else if (hr) {
                stack[sp++] = r;
            }
        }
    }
    return 0;
}

DFM_API void dfm_ray_closest(
    const DfmMesh *m,
    const double *O,
    const double *D,
    int32_t n_rays,
    double *out_dist,
    int64_t *out_hit
) {
    for (int32_t i = 0; i < n_rays; i++) {
        ray_closest_one(m, &O[3 * (int64_t)i], &D[3 * (int64_t)i], &out_dist[i], &out_hit[i]);
    }
}

DFM_API void dfm_ray_any(
    const DfmMesh *m,
    const double *O,
    const double *D,
    int32_t n_rays,
    uint8_t *out_hit
) {
    for (int32_t i = 0; i < n_rays; i++) {
        const double *d_in = &D[3 * (int64_t)i];
        double dlen = sqrt(d_in[0] * d_in[0] + d_in[1] * d_in[1] + d_in[2] * d_in[2]);
        if (dlen <= 1e-12) {
            out_hit[i] = 0;
            continue;
        }
        double inv_len = 1.0 / dlen;
        double du[3] = {d_in[0] * inv_len, d_in[1] * inv_len, d_in[2] * inv_len};
        out_hit[i] = ray_any_unit(m, &O[3 * (int64_t)i], du);
    }
}

DFM_API void dfm_inside(const DfmMesh *m, const double *P, int32_t n_pts, uint8_t *out_in) {
    static const double raw_dirs[3][3] = {
        {0.31, 0.53, 0.79},
        {-0.71, 0.29, 0.64},
        {0.45, -0.83, 0.33},
    };
    double dirs[3][3];
    for (int k = 0; k < 3; k++) {
        double ln = sqrt(raw_dirs[k][0] * raw_dirs[k][0] + raw_dirs[k][1] * raw_dirs[k][1] + raw_dirs[k][2] * raw_dirs[k][2]);
        dirs[k][0] = raw_dirs[k][0] / ln;
        dirs[k][1] = raw_dirs[k][1] / ln;
        dirs[k][2] = raw_dirs[k][2] / ln;
    }
    for (int32_t i = 0; i < n_pts; i++) {
        int votes = 0;
        const double *pt = &P[3 * (int64_t)i];
        for (int k = 0; k < 3; k++) {
            double dist;
            int64_t h;
            ray_closest_one(m, pt, dirs[k], &dist, &h);
            if (h >= 0) {
                const double *nr = &m->nrm[3 * h];
                if (nr[0] * dirs[k][0] + nr[1] * dirs[k][1] + nr[2] * dirs[k][2] > 0.0) {
                    votes++;
                }
            }
            if (votes >= 2 || (k == 1 && votes == 0)) break; /* early exit when outcome is decided */
        }
        out_in[i] = (votes >= 2) ? 1 : 0;
    }
}

DFM_API void dfm_cnc_reach(
    const DfmMesh *m,
    const double *P,
    const double *N,
    int32_t nP,
    const double *D,
    int32_t nD,
    uint8_t *out_reach
) {
    if (nP <= 0 || nD <= 0 || !m || !P || !N || !D || !out_reach) return;  /* a negative count would wrap the memset size */
    memset(out_reach, 0, (size_t)nP * (size_t)nD);
    for (int32_t j = 0; j < nD; j++) {
        const double *dj = &D[3 * (int64_t)j];
        double dlen = sqrt(dj[0] * dj[0] + dj[1] * dj[1] + dj[2] * dj[2]);
        if (dlen <= 1e-12) continue;
        double du[3] = {dj[0] / dlen, dj[1] / dlen, dj[2] / dlen};
        for (int32_t i = 0; i < nP; i++) {
            const double *ni = &N[3 * (int64_t)i];
            if (ni[0] * du[0] + ni[1] * du[1] + ni[2] * du[2] <= -1e-3) continue;
            const double *pi = &P[3 * (int64_t)i];
            double o[3] = {pi[0] + 0.02 * ni[0], pi[1] + 0.02 * ni[1], pi[2] + 0.02 * ni[2]};
            if (!ray_any_unit(m, o, du)) {
                out_reach[(int64_t)i * nD + j] = 1;
            }
        }
    }
}

typedef struct {
    double a0, a1;
} AngIv;

static int cmp_ang_iv(const void *pa, const void *pb) {
    const AngIv *x = (const AngIv *)pa;
    const AngIv *y = (const AngIv *)pb;
    if (x->a0 < y->a0) return -1;
    if (x->a0 > y->a0) return 1;
    if (x->a1 < y->a1) return -1;
    if (x->a1 > y->a1) return 1;
    return 0;
}

DFM_API int32_t dfm_cyl_full(
    const double *tris, /* (n_tri, 3, 3) */
    int32_t n_tri,
    const double *o,
    const double *d,
    const double *u1,
    const double *u2,
    double lo,
    double hi
) {
    /* 1: full circle, 0: not full, -1: out of memory (the caller must not read that as "not full") */
    if (n_tri <= 0 || !tris || !o || !d || !u1 || !u2) return 0;
    double len = hi - lo;
    const double fracs[3] = {0.5, 0.25, 0.75};
    const double two_pi = 2.0 * M_PI;

    AngIv *ivs = (AngIv *)malloc((size_t)(2 * (int64_t)n_tri + 2) * sizeof(AngIv));
    if (!ivs) return -1;

    int32_t full = 0;
    for (int f = 0; f < 3 && !full; f++) {
        double zs = lo + fracs[f] * len;
        int32_t niv = 0;
        for (int32_t k = 0; k < n_tri; k++) {
            const double *p0 = &tris[9 * (int64_t)k + 0];
            const double *p1 = &tris[9 * (int64_t)k + 3];
            const double *p2 = &tris[9 * (int64_t)k + 6];
            double z0 = p0[0] * d[0] + p0[1] * d[1] + p0[2] * d[2];
            double z1 = p1[0] * d[0] + p1[1] * d[1] + p1[2] * d[2];
            double z2 = p2[0] * d[0] + p2[1] * d[1] + p2[2] * d[2];
            double tlo = min3(z0, z1, z2);
            double thi = max3(z0, z1, z2);
            if (tlo > zs + 1e-3 || thi < zs - 1e-3) continue;

            double ang[3];
            const double *pts[3] = {p0, p1, p2};
            int on_axis = 0;
            for (int v = 0; v < 3; v++) {
                double rx = pts[v][0] - o[0];
                double ry = pts[v][1] - o[1];
                double rz = pts[v][2] - o[2];
                double x = rx * u1[0] + ry * u1[1] + rz * u1[2];
                double y = rx * u2[0] + ry * u2[1] + rz * u2[2];
                if (x * x + y * y < 1e-18) on_axis = 1;
                double a = atan2(y, x);
                if (a < 0.0) a += two_pi;
                ang[v] = a;
            }
            if (on_axis) continue;  /* a corner on the axis has no angle */
            /* Sort 3 doubles */
            if (ang[0] > ang[1]) { double t = ang[0]; ang[0] = ang[1]; ang[1] = t; }
            if (ang[1] > ang[2]) { double t = ang[1]; ang[1] = ang[2]; ang[2] = t; }
            if (ang[0] > ang[1]) { double t = ang[0]; ang[0] = ang[1]; ang[1] = t; }

            double g0 = ang[1] - ang[0];
            double g1 = ang[2] - ang[1];
            double g2 = ang[0] + two_pi - ang[2];
            int bi = 0;
            double gmax = g0;
            if (g1 > gmax) { gmax = g1; bi = 1; }
            if (g2 > gmax) { gmax = g2; bi = 2; }
            if (gmax < M_PI) continue;  /* it wraps the axis: a cap or degenerate triangle, not part of the wall */
            double a0 = ang[(bi + 1) % 3];
            double a1 = ang[bi];
            if (a0 <= a1) {
                ivs[niv++] = (AngIv){a0, a1};
            } else {
                ivs[niv++] = (AngIv){a0, two_pi};
                ivs[niv++] = (AngIv){0.0, a1};
            }
        }
        if (niv == 0) continue;
        qsort(ivs, (size_t)niv, sizeof(AngIv), cmp_ang_iv);
        /* covered angle = union of the triangle spans; a gap between spans never counts as covered */
        double cur0 = ivs[0].a0, cur1 = ivs[0].a1, cov = 0.0;
        for (int32_t k = 1; k < niv; k++) {
            if (ivs[k].a0 <= cur1 + 1e-9) {
                if (ivs[k].a1 > cur1) cur1 = ivs[k].a1;
            } else {
                cov += cur1 - cur0;
                cur0 = ivs[k].a0;
                cur1 = ivs[k].a1;
            }
        }
        cov += cur1 - cur0;
        if (cov >= two_pi - 0.17) full = 1;
    }

    free(ivs);
    return full;
}
