// The modal iteration on an OpenCL GPU. Kernels: kernels/tet10_modal.cl. See ocl_modal.hpp.
#include "ocl_modal_dev.hpp"

using namespace fs;
using namespace fs::modal_parts;

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
using namespace fs::ocl_dev;

std::unique_ptr<ModalDev> fs::make_ocl_modal(const ModalFineOp &fine, int cols, bool fast, bool verbose)
{
    return std::unique_ptr<ModalDev>(new OclModal(fine, cols, fast, verbose));
}
#else
std::unique_ptr<ModalDev> fs::make_ocl_modal(const ModalFineOp &, int, bool, bool) { throw ModalDevError("OpenCL: built without AVX"); }
#endif

namespace {
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
void warm() { static std::future<void> f = std::async(std::launch::async, [] { try { gpu(); } catch (const ModalDevError &) {} }); }
bool is_open() { return gpu_place().opened; }
std::unique_ptr<CholHelp> chol_help()
{
    Gpu &g = gpu_place();
    if (!g.opened || !g.err.empty() || env_num("FS_MODAL_GPU_CHOL", 1.0) == 0.0) return nullptr;
    try { return std::unique_ptr<CholHelp>(new OclChol(g)); }
    catch (const CholHelpError &) { return nullptr; }
}
const bool hooked = (modal_dev_maker = &fs::make_ocl_modal, modal_dev_warm = &warm, modal_dev_open = &is_open, modal_dev_chol = &chol_help, true);
#else
const bool hooked = (modal_dev_maker = &fs::make_ocl_modal, true);
#endif
}
