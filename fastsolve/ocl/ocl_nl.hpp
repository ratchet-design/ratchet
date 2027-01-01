// NlGpuSolver in OpenCL. Linking ocl_nl.cpp is enough: it registers itself in nl_gpu_factory. On with FS_NL_GPU=1.
#pragma once
#include "nl_gpu.hpp"

namespace fs {
std::unique_ptr<NlGpuSolver> make_ocl_nl_solver(); // null without a device that has float64
}
