/* OOM harness for dfm_native.c: malloc call number FAIL_AT (counted from 1) returns NULL; prints "null" or "mesh <n_nodes>". */
#include <stdio.h>
#include <stdlib.h>
static int calls = 0, fail_at = 0;
static void *oom_malloc(size_t n) { return ++calls == fail_at ? NULL : malloc(n); }
#define malloc oom_malloc
#include "../dfm_native.c"
#undef malloc
int main(int argc, char **argv) {
    fail_at = argc > 1 ? atoi(argv[1]) : 0;
    double V[12] = {0,0,0, 1,0,0, 0,1,0, 0,0,1};
    int64_t T[12] = {0,2,1, 0,1,3, 0,3,2, 1,2,3};
    double nrm[12], area[4], cen[12]; int32_t fl = 0;
    DfmMesh *m = dfm_mesh_build(V, 4, T, 4, nrm, area, cen, &fl);
    if (!m) { printf("null\n"); return 0; }
    printf("mesh %d %s\n", (int)m->n_nodes, m->nodes && m->tris ? "bvh" : "nobvh");
    dfm_mesh_free(m);
    return 0;
}
