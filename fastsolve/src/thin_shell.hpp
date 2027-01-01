// The six-node shell element (S6). As in the CalculiX manual (6.2.14 and *SHELL SECTION) the triangle becomes a wedge of
// 15 nodes: bottom, middle and top at the corners, bottom and top at the midsides, integrated at 3 x 3 points. The
// unknowns here are the mean m and half the difference d of bottom and top, and at the corners the deviation c of the
// middle: u = sum phi_k (m_k + z d_k) + sum L_i (1 - z^2) c_i. It is the same field as with nodal values, but keeps its
// digits when the shell is thin.
// A thin wedge locks. With growing edge / thickness (5 to 10) the strains go over to assumed fields:
//   P.-S. Lee, K.-J. Bathe, Development of MITC isotropic triangular shell finite elements, Computers & Structures 82
//   (2004): MITC6, the version "a" of the transverse shear strains and its in-plane strains
// with two changes. The strain through the thickness is interpolated between its values at the six nodes: a line that
// only turns is not stretched. And the in-plane strains keep the mean over the element that the displacements give:
// without it the uniform stress of a curved shell under pressure is not in balance with its load, and a cylinder of
// R / t = 1000 comes out several times too soft. The mean is taken of the strains in length and angle (balance()).
#pragma once

namespace fs::thin {

struct ShellShape {
    double m[6][3], d[6][3]; // middle of bottom and top, half of top - bottom; corners, then midsides 01 12 20
    double blend;            // 0 = the plain wedge, 1 = the assumed strains
};

enum { SHELL_DOF = 45, SHELL_PAD = 48 }; // unknowns: m0..m5, d0..d5, c0..c2 with 3 components each

void shell_places(const ShellShape &s, double x[9][3], double n[9][3]); // where the nine points are, and the unit normal of the sheet there
double shell_blend(double longest_edge, double thickness);
// The elastic law of an element: E and nu, or the stiffness (6 x 6, global axes) at each of the nine points.
struct ShellLaw { double E, nu; const double (*C)[36] = nullptr; };

bool shell_volumes(const ShellShape &s, double dv[9]); // the volume of each point; false: turned inside out
// 45 x 45, only on and above the diagonal. With displacements u the strains are the change of the Green-Lagrange strains
// of the shell that has moved by u.
void shell_stiffness(const ShellShape &s, const ShellLaw &law, double *K, const double *u = nullptr);
// f += K v without the matrix, for a third of its time; shell_times8: 8 vectors, the values of an unknown side by side
void shell_times(const ShellShape &s, const ShellLaw &law, const double *v, double *f, const double *u = nullptr);
void shell_times8(const ShellShape &s, const ShellLaw &law, const double *v, double *f, const double *u = nullptr);
void shell_mass(const ShellShape &s, double density, double *M);           // 45 x 45, consistent
// point = 3 * level + place; moved: the displacements that were there before u
void shell_stress(const ShellShape &s, const ShellLaw &law, const double *u, double S[9][6], const double *moved = nullptr);
void shell_geometric(const ShellShape &s, const double S[9][6], double *K); // 45 x 45, of the stresses S

// The stiffness of a pressure on the face z = -1 or 1 that stays normal to it, at the displacements u: symmetric part.
void shell_follower(const ShellShape &s, double z, double pressure, const double *u, double *K); // 45 x 45
// K -= the integral of u.s u along an edge of the face z (from corner `side` to the next): N and s at its Gauss points (free_edges.hpp)
void shell_follower_edge(int side, double z, const double N[3][3], const float s[3][6], double *K);

// The values N of the shape functions at a point (r, s, z) and their derivatives dN with respect to r, s and z.
void shell_field(double r, double s, double z, double N[15], double dN[15][3]);
extern const double SHELL_TRI6[6][3]; // r, s, weight: exact to degree 4
extern const double SHELL_LINE3[3][2];

} // namespace fs::thin
