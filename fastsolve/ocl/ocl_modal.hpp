#pragma once
// The modal iteration (src/modal.cpp) on an OpenCL GPU. X and all sums in float64, V-cycle in float32. fast: W, P, K and M in float32
// too, for GPUs whose float64 is slow.
// Linking ocl_modal.cpp hooks it in (fs::modal_parts::modal_dev_maker); FS_MODAL_OCL=0 never uses it, 1 at any size.
// FS_MODAL_KERNELS: the directory of tet10_modal.cl.
#include "modal_dev.hpp"

namespace fs {
// The device, context and queue of the program (ocl.cpp), null when it has none: every solver works on them, since the first queue costs the
// driver 0.7 s or more. ocl_shared opens them when nobody has yet, and waits for them.
struct OclShared { void *device = nullptr, *context = nullptr, *queue = nullptr; };
inline OclShared (*ocl_shared)() = nullptr;
inline void (*ocl_taken)() = nullptr; // a solver of this job works on the device, for the report
std::unique_ptr<modal_parts::ModalDev> make_ocl_modal(const modal_parts::ModalFineOp &fine, int cols, bool fast, bool verbose);
}
