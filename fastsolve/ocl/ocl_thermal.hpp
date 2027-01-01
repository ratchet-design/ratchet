#pragma once
// The symmetric solves of the heat solver (ThermalProblem::solve_sym_f32_ir in src/thermal_pre.cpp) on an OpenCL GPU: conjugate gradients in
// float32 with the diagonal or the p-multigrid cycle, corrected against the residual in float64. Mesh, values and vectors stay on the device.
// Linking ocl_thermal.cpp hooks it in (fs::thermal_parts::thermal_dev_maker). FS_THERMAL_OCL=0 never uses it, 1 at any size; without it, it
// runs with --backend ocl from FS_THERMAL_OCL_MIN nodes on (gpu_size.hpp). FS_THERMAL_KERNELS: the directory of thermal.cl.
// The levels below the corner nodes stay on the CPU, and so do the solves whose matrix is not symmetric (conductivity that depends on the
// temperature, unless Newton drops that part).
#include "thermal_dev.hpp"

namespace fs {
std::unique_ptr<thermal_parts::ThermalDev> make_ocl_thermal(const thermal_parts::ThermalProblem &p); // null, with a message: no GPU
}
