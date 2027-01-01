/* Edge-case harness for dfm_native.c: bad counts and indices, and cylinder coverage that has gaps. Prints one line per case. */
#include <stdio.h>
#include "../dfm_native.c"

static void ring(double *t, int n, double span, double r) {  /* n wall triangles spread around the z axis, each span rad wide */
    for (int k = 0; k < n; k++) {
        double a0 = 2.0 * M_PI * k / n, a1 = a0 + span;
        double p[9] = {r * cos(a0), r * sin(a0), 0, r * cos(a1), r * sin(a1), 0, r * cos(a0), r * sin(a0), 1};
        memcpy(&t[9 * k], p, sizeof p);
    }
}

int main(void) {
    double V[12] = {0,0,0, 1,0,0, 0,1,0, 0,0,1};
    int64_t T[12] = {0,2,1, 0,1,3, 0,3,2, 1,2,3};
    int64_t bad[12] = {0,2,1, 0,1,3, 0,3,2, 1,2,9};
    double nrm[12], area[4], cen[12]; int32_t fl = 0;
    printf("badindex %s\n", dfm_mesh_build(V, 4, bad, 4, nrm, area, cen, &fl) ? "mesh" : "null");
    printf("negcount %s\n", dfm_mesh_build(V, -1, T, 4, nrm, area, cen, &fl) ? "mesh" : "null");
    DfmMesh *m = dfm_mesh_build(V, 4, T, 4, nrm, area, cen, &fl);
    uint8_t out[4] = {7, 7, 7, 7};
    double P[3] = {0.2, 0.2, 0.2}, N[3] = {0, 0, 1}, D[3] = {0, 0, 1};
    dfm_cnc_reach(m, P, N, -1, D, 1, out);
    dfm_cnc_reach(m, P, N, 1, D, -5, out);
    printf("negreach %d\n", out[0]);  /* untouched: 7 */
    dfm_mesh_free(m);
    printf("flt %d %d\n", isnan(flt_lo(1e300)) ? 1 : 0, isnan(flt_hi(-1e300)) ? 1 : 0);

    static double t[9 * 160];
    double o[3] = {0, 0, 0}, d[3] = {0, 0, 1}, u1[3] = {1, 0, 0}, u2[3] = {0, 1, 0};
    ring(t, 160, 0.01, 5.0);  /* slivers 0.01 wide, 0.039 apart: mostly empty */
    printf("sparse %d\n", dfm_cyl_full(t, 160, o, d, u1, u2, 0.0, 1.0));
    ring(t, 64, 2.0 * M_PI / 64, 5.0);  /* touching spans: a full hole */
    printf("dense %d\n", dfm_cyl_full(t, 64, o, d, u1, u2, 0.0, 1.0));
    double cap[9] = {1, 0, 0.5, -0.5, 0.9, 0.5, -0.5, -0.9, 0.5};  /* one triangle around the axis: a cap, not a wall */
    printf("cap %d\n", dfm_cyl_full(cap, 1, o, d, u1, u2, 0.0, 1.0));
    return 0;
}
