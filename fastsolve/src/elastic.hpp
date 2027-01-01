// *ELASTIC beyond one isotropic pair: TYPE=ENGINEERING CONSTANTS, ORTHO and ANISO, constants that change with temperature,
// and the material axes of *ORIENTATION. Stress and strain order: xx yy zz xy yz zx.
#pragma once
#include "fastsolve.hpp"
#include <string>

namespace fs {

// Reads the numbers v of an *ELASTIC card into mat: the table, and in E and nu its isotropic average (the only values
// when the card has one isotropic row, which then leaves the table empty).
void read_elastic_table(Deck::Material &mat, const std::string &type, const Vec &v, const std::string &where);
// Stiffness (6 x 6, engineering shear strain, material axes) at temperature T. The constants are linear between the rows
// of the table and hold outside them.
void material_matrix(const Model::MatProps &mp, double T, double C[36]);
// Rows of R: the material axes at Gauss point g of element e. False when the element has no *ORIENTATION.
bool material_axes(const Model &m, int e, int g, double R[9]);
// Rows of R: the axes of an *ORIENTATION at the place x.
void orientation_axes(const Deck::Orientation &o, const double x[3], double R[9]);
// material_matrix at Gauss point g of element e, turned into global axes.
void global_stiffness(const Model &m, int e, int g, double T, double C[36]);
// C := Q' C Q, where Q takes the engineering strain e to R e R' (rows of R: the axes C is given in).
void turn_stiffness(const double R[9], double C[36]);
// Turns a strain tensor given in the material axes of Gauss point g of element e into global axes.
void strain_to_global(const Model &m, int e, int g, double e6[6]);

} // namespace fs
