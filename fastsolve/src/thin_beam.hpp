// A straight beam between two nodes with a constant section, exact for loads at its ends and for an even load.
//   Shear-flexible beams (B31, B32): Timoshenko's theory. The deflection is cubic and the rotation quadratic, tied together
//   so that the shear strain is constant; nothing locks and the end forces are exact:
//     Z. Friedman, J. B. Kosmatka, An improved two-node Timoshenko beam finite element, Computers & Structures 47 (1993)
//   with the shear coefficients of
//     G. R. Cowper, The shear coefficient in Timoshenko's beam theory, J. Appl. Mech. 33 (1966)
//   Slender beams (B33): Euler and Bernoulli, the same functions without shear strain.
//   Torsion is Saint-Venant's with free warping; a rectangle and an ellipse use the exact solutions, a box the formulas of
//   Bredt: S. P. Timoshenko, J. N. Goodier, Theory of Elasticity (1970), ch. 10.
// Local axes: x along the beam, y = the section's direction 1, z = its direction 2 = x cross y. The unknowns of an element
// are the translation of node a, its rotation, then the same of node b, in global axes.
#pragma once
#include <cmath>
#include <vector>

namespace fs::thin {

inline void cross(const double *a, const double *b, double *c)
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double unit(double *v) // v /= |v|, returns |v|
{
    const double l = std::sqrt(dot(v, v));
    if (l > 0)
        for (int c = 0; c < 3; c++) v[c] /= l;
    return l;
}

struct BeamSection {
    enum Kind { RECT, CIRC, PIPE, BOX } kind = RECT;
    double a = 0, b = 0, wall = 0; // full widths along y and z; wall thickness
    // filled by finish()
    double A = 0, Iy = 0, Iz = 0, J = 0, ky = 0, kz = 0; // Iy = integral of z^2 (bending about y), Iz = integral of y^2
    double turn = 0;                                     // largest shear stress of a unit torque
    void finish(double poisson);
    double nu = 0;
    struct Spot { double y, z, ty, tz; };                // points where a rectangle is looked at, shear stress of a unit torque
    std::vector<Spot> spots;
};

struct BeamShape {
    double R[3][3];   // the local axes in rows
    double L = 0;
    double o[3] = {}; // from the nodes to the axis of the section, global
    const BeamSection *s = nullptr;
    bool slender = false;
};

// Forces in a cross-section: normal force, shear forces along y and z, torque about x, and the first moments of the normal
// stress, my = integral of sigma y and mz = integral of sigma z. Of both ends of an element.
struct BeamForces { double n = 0, vy = 0, vz = 0, t = 0, my = 0, mz = 0; };

enum { BEAM_DOF = 12 };
// false: the direction is parallel to the beam or the beam has no length
bool beam_shape(const double *xa, const double *xb, const double *dir, double off_y, double off_z, BeamShape &s);
BeamShape beam_moved(const BeamShape &s, const double *xa, const double *xb, const double *u); // after the displacements u
void beam_stiffness(const BeamShape &s, double E, double nu, double *K);
// of a mass that only counts with W (3 x 3, symmetric, global): the unit matrix for the mass matrix
void beam_mass(const BeamShape &s, double density, const double *W, double *M);
// q: force per length at both ends, linear between them; c: moment per length. Global axes, adds to f.
void beam_load(const BeamShape &s, const double *qa, const double *qb, const double *c, double *f);
// f: what the nodes put on the element (K u minus the loads along it), global
void beam_forces(const BeamShape &s, const double *f, BeamForces &a, BeamForces &b);
void beam_geometric(const BeamShape &s, const BeamForces &a, const BeamForces &b, double *K);
// the stiffness of an even load q (force per length, global) that turns with the beam: symmetric part
// ends: the load keeps its direction where nothing goes on beside it: along the sides (it does not turn with a twist), and at both
// ends by K += u.P u, P = ends[0 or 1], global and symmetric
void beam_follower(const BeamShape &s, const double *q, double *K, const double (*ends)[9] = nullptr);
// The first moments of what the beam's end puts on its node, P_ij = integral of t_i r_j over the section, global.
void beam_pull(const BeamShape &s, const BeamForces &f, bool end_b, double P[9]);
// The stress tensor (xx yy zz xy yz zx, global) of the point of the section with the largest von Mises stress. A slender
// beam takes the usual sum of frame programs: the largest normal and the largest torsional stress, no shear force.
void beam_stress(const BeamShape &s, const BeamForces &f, double S[6]);

} // namespace fs::thin
