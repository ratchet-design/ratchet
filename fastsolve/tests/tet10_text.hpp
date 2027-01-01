// C3D10 element lines for the decks the unit tests write. Nodes sit on a grid with two steps per hexahedron, so midsides have numbers too.
#pragma once
#include <ostream>
#include <utility>

// Kuhn's 6 tets of the cube [0,2]^3: all 27 nodes, conforming across the x faces
inline constexpr int KUHN[6][4][3] = {
    {{0,0,0}, {2,0,0}, {2,2,0}, {2,2,2}},
    {{0,0,0}, {2,0,0}, {2,0,2}, {2,2,2}},
    {{0,0,0}, {0,2,0}, {2,2,0}, {2,2,2}},
    {{0,0,0}, {0,2,0}, {0,2,2}, {2,2,2}},
    {{0,0,0}, {0,0,2}, {2,0,2}, {2,2,2}},
    {{0,0,0}, {0,0,2}, {0,2,2}, {2,2,2}}
};

// One element with its corners at the grid points p; swaps corners 2 and 3 where the volume is negative.
// nid(i, j, k): node number; pos(i, j, k, x): coordinates
template <class Nid, class Pos>
void put_tet10(std::ostream &ss, int eid, int (&p)[4][3], const Nid &nid, const Pos &pos)
{
    double x[4][3];
    for (int a = 0; a < 4; a++) pos(p[a][0], p[a][1], p[a][2], x[a]);
    double e[3][3];
    for (int a = 0; a < 3; a++)
        for (int c = 0; c < 3; c++) e[a][c] = x[a + 1][c] - x[0][c];
    const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
    if (det < 0) std::swap(p[1], p[2]);
    ss << eid;
    for (int a = 0; a < 4; a++) ss << ", " << nid(p[a][0], p[a][1], p[a][2]);
    static const int MID[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};
    for (const auto &m : MID) ss << ", " << nid((p[m[0]][0] + p[m[1]][0]) / 2, (p[m[0]][1] + p[m[1]][1]) / 2, (p[m[0]][2] + p[m[1]][2]) / 2);
    ss << "\n";
}

// Elements 1, 2, ... of a block of nx x ny x nz hexahedra, 5 tets each
template <class Nid, class Pos>
void put_block5(std::ostream &ss, int nx, int ny, int nz, const Nid &nid, const Pos &pos)
{
    static const int T[2][5][4][3] = {
        {{{0,0,0}, {2,0,0}, {2,2,0}, {2,0,2}}, {{0,0,0}, {2,2,0}, {0,2,0}, {0,2,2}}, {{0,0,0}, {0,0,2}, {2,0,2}, {0,2,2}},
         {{2,2,0}, {2,0,2}, {2,2,2}, {0,2,2}}, {{0,0,0}, {2,2,0}, {2,0,2}, {0,2,2}}},
        {{{0,0,0}, {2,0,0}, {0,2,0}, {0,0,2}}, {{2,0,0}, {2,2,0}, {0,2,0}, {2,2,2}}, {{2,0,0}, {0,0,2}, {2,0,2}, {2,2,2}},
         {{0,2,0}, {0,0,2}, {2,2,2}, {0,2,2}}, {{2,0,0}, {0,2,0}, {0,0,2}, {2,2,2}}}};
    int eid = 0;
    for (int ix = 0; ix < nx; ix++)
        for (int iy = 0; iy < ny; iy++)
            for (int iz = 0; iz < nz; iz++)
                for (const auto &t : T[(ix + iy + iz) % 2]) {
                    int p[4][3];
                    for (int a = 0; a < 4; a++) { p[a][0] = 2 * ix + t[a][0]; p[a][1] = 2 * iy + t[a][1]; p[a][2] = 2 * iz + t[a][2]; }
                    put_tet10(ss, ++eid, p, nid, pos);
                }
}
