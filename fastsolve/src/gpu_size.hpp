// When the GPU program (ocl/) gives a part to the card: by its size and by whether the driver is open. Opening it takes 0.7 s or more
// once per process, nearly all of it in clCreateCommandQueue, so a process for one job needs a much larger part than --serve and --batch.
#pragma once
#include "fastsolve.hpp"
#include <cstdlib>

namespace fs {
// Set by ocl/ocl.cpp; null in a program without a GPU
inline bool (*gpu_plan)(const Deck &d) = nullptr; // before the model of d is built: starts the driver now if d will need it. true: a linear part for the card
inline bool (*gpu_open)() = nullptr;              // the driver is open: using it costs next to nothing

namespace gpu_size {
struct Least { double cold, warm; };                   // unknowns: the driver has yet to start, it is open
// Measured on a Ryzen 9 6900HS with a Radeon RX 6700S, 8 threads, blocks and beams of C3D10
constexpr Least LINEAR{2.5e6, 25000};                  // FS_OCL_MIN
constexpr Least MODAL{600000, 60000};
constexpr Least MODAL_WORK{6e6, 3e5};                  // unknowns times modes
constexpr Least BUCKLE{1e6, 100000};                   // FS_BUCKLE_OCL_MIN
constexpr Least HEAT{2.5e6, 100000};                   // FS_THERMAL_OCL_MIN, nodes
constexpr Least NONLINEAR{900000, 80000};              // FS_NL_GPU_MIN, only with FS_NL_GPU=1
constexpr Least PLASTIC{150000, 20000};                // the same variable: many more iterations for the size
constexpr Least WARMED{300000, 45000};                 // the same variable, yielding under temperatures: many short solves, most of the time is the host's
constexpr Least CONTACT{300000, 20000};                // FS_NL_GPU_MIN_CONTACT, or FS_NL_GPU_MIN

inline double now(const Least &l) { return gpu_open && gpu_open() ? l.warm : l.cold; }
inline bool set(const char *name) { const char *e = std::getenv(name); return e && *e; }
inline double least(const char *name, const Least &l) { return set(name) ? std::atof(std::getenv(name)) : now(l); }

inline bool linear(double nq) { return nq >= least("FS_OCL_MIN", LINEAR); }
// asked: --backend ocl. FS_MODAL_OCL, FS_BUCKLE_OCL, FS_THERMAL_OCL: 0 never, 1 at any size
inline bool modal(double nq, double modes, bool asked)
{
    if (set("FS_MODAL_OCL") && std::atof(std::getenv("FS_MODAL_OCL")) >= 0.0) return std::atof(std::getenv("FS_MODAL_OCL")) > 0.0;
    return asked && nq >= now(MODAL) && nq * modes >= now(MODAL_WORK);
}
inline bool buckle(double nq)
{
    const double how = set("FS_BUCKLE_OCL") ? std::atof(std::getenv("FS_BUCKLE_OCL")) : -1.0;
    return how != 0.0 && (how == 1.0 || nq >= least("FS_BUCKLE_OCL_MIN", BUCKLE));
}
inline bool heat(double nodes, bool asked)
{
    if (set("FS_THERMAL_OCL")) return std::atoi(std::getenv("FS_THERMAL_OCL")) > 0;
    return asked && nodes >= least("FS_THERMAL_OCL_MIN", HEAT);
}
// warmed: the model has temperatures, given or from a heat step
inline bool nonlinear(double nq, bool contact, bool plastic, bool warmed)
{
    if (!set("FS_NL_GPU") || std::atoi(std::getenv("FS_NL_GPU")) == 0) return false;
    const char *own = contact && set("FS_NL_GPU_MIN_CONTACT") ? "FS_NL_GPU_MIN_CONTACT" : "FS_NL_GPU_MIN";
    return nq >= least(own, warmed && (contact || plastic) ? WARMED : contact ? CONTACT : plastic ? PLASTIC : NONLINEAR);
}
} // namespace gpu_size
} // namespace fs
