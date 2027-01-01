// Dedicated 1-DOF steady-state and transient thermal FEA solver for CalculiX C3D10 decks.
// Supports *CONDUCTIVITY (ISO/ORTHO, k(T)), *SPECIFIC HEAT (cp(T)), *PHYSICAL CONSTANTS,
// *INITIAL CONDITIONS, *HEAT TRANSFER (STEADY STATE, transient, DIRECT, DELTMX),
// *BOUNDARY (DOF 11), *CFLUX, *DFLUX (BF, S1..S4, S), *FILM, *RADIATE, *TIE, *GAP CONDUCTANCE,
// multi-step chaining, scalar p-multigrid (C3D10 -> C3D4 -> sparse Cholesky), and HFL nodal flux recovery.
#pragma once
#include "fastsolve.hpp"
#include "heat_links.hpp"
#include <functional>
#include <string>
#include <vector>

namespace fs {

struct ThermalSolveOpts {
    double tol = 1e-6;          // relative residual tolerance
    double tol_T = 1e-6;        // relative temperature increment tolerance for nonlinear Newton
    int max_newton = 20;        // max Newton iterations per increment before cutback
    int max_krylov = 500;       // max Krylov iterations per linear solve
    int fgmres_restart = 40;    // FGMRES restart dimension (for nonsymmetric k(T) tangents)
    int max_ls = 6;             // max backtracking halvings in line search
    bool verbose = false;
    bool device = false;        // the GPU was asked for: a large part's symmetric solves run there where the program is built with one
    // Streamed step output: called once per *STEP when the step has converged, with its nodal T (n_nodes) and HFL
    // (3*n_nodes), both in solver node order. keep_steps = false: ThermalSolveOut::T and hfl stay empty and one
    // step's T and HFL live at a time (memory flat in the step count).
    std::function<void(int, const Vec &, const Vec &)> on_step_end;
    bool keep_steps = true;
    // Called after every increment: step, time in the step, the number of the result time it is (Model::ThermalStepData::
    // out_times, from 1; the end of a step without them is number 1, of a steady step 0; -1: none), T and HFL (at a
    // result time only).
    std::function<void(int, double, int, const Vec &, const Vec &)> on_increment;
    // Where heat crosses the contacts over the run; null: where the surfaces lie on each other in the undeformed parts
    const std::vector<HeatLinkState> *links = nullptr;
    bool free_geometry = false; // replace Model::jinv by a compact copy after the setup (main, single run)
};

struct ThermalSolveOut {
    std::vector<Vec> T;                // converged nodal temperatures per *STEP (solver node order, size n_nodes)
    std::vector<Vec> hfl;              // nodal heat flux q = -k grad T per *STEP (3*n_nodes, solver node order)
    std::vector<double> rel_res;       // final relative residual per *STEP
    std::vector<int> incs_per_step;
    std::vector<int> cutbacks_per_step;
    std::vector<int> newton_per_step;
    std::vector<int> krylov_per_step;
    int total_incs = 0;
    int total_cutbacks = 0;
    int total_newton = 0;
    int total_krylov = 0;
    int precond_builds = 0;
    int precond_refreshes = 0;
    int precond_rebuilds = 0;
    bool any_nonlinear = false;
    bool all_steady = true;
    double t_residual = 0.0;
    double t_tangent = 0.0;
    double t_precond = 0.0;
    double t_krylov = 0.0;
    double t_hfl = 0.0;
    double t_total = 0.0;
    std::string precond_info;
    std::vector<Vec> gap_area;         // per contact with *GAP CONDUCTANCE (empty for the others): each slave node's part of the area that heat crosses
};

// Solve all *HEAT TRANSFER steps of a thermal Model and compute nodal HFL heat flux per step.
ThermalSolveOut solve_thermal(const Model &m, const ThermalSolveOpts &opt = ThermalSolveOpts{});

// Diagnostic / unit-test API: evaluate free-DOF residual r = f_int(T) - f_ext, exact tangent apply J*v,
// and optional Galerkin coarse exactness max|P^T A_sym P - A_coarse| at given state (T, T_prev, t_step, dt).
// Uses T_bc(t_step) on fixed nodes; set dt <= 0 for steady state.
void thermal_debug_eval(const Model &m, int step_idx, const Vec &T, const Vec &T_prev,
                        double t_step, double dt, Vec &res_out, const Vec *v_in = nullptr,
                        Vec *Jv_out = nullptr, double *galerkin_max_err = nullptr);

} // namespace fs
