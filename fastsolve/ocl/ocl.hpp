// fastsolve_ocl: full native OpenCL GPU solver (float64 outer CG + float32 tet10 & tet4 AMG V-cycle on device).
#pragma once
#include "fastsolve.hpp"
#include "helper.hpp"

namespace fs {
// Once per job, before its deck is read: the job wants the device. Whether it gets it is decided by the size of the part (gpu_plan, ocl.cpp), which
// also opens the driver and turns the packing of the CPU operator off
void ocl_enable(bool want);
void ocl_open();          // --serve, --batch: opens the driver before the first job. The programs of the static solve wait for one that needs them
void ocl_need();          // the preload of a buckling job goes to OclPmg and ocl_cg
void ocl_nl_start();      // ocl_nl.cpp: loads the programs of the nonlinear solver in the background, once
void ocl_nl_join();       // ocl_nl.cpp: join its background thread before Global tears down
double ocl_t_wait();      // seconds setup stood waiting for device init (subtracted from t_setup, credited to t_init)
double ocl_t_init();      // total OpenCL context + binary-cache init seconds
double ocl_device_mb();   // most device memory this job held at once, MB; below 0 when the solve ran without the device

struct OclDev;

// Base constructed BEFORE Pmg so fine-level GPU upload, device geometry (tet10_geo), and GPU lmax power iteration
// run in parallel with CPU build_coarse + assemble_coarse + GeoAgg + Cholesky.
struct OclFront {
    std::unique_ptr<OclDev> dv;
    Helper th;
    std::string err;
    double lmax_dev = 0, lmin_dev = 0;
    double t_start_s = 0, t_driver_s = 0, t_front_work_s = 0; // t_driver_s: what the front thread waited for the driver
    bool reused_dv = false;
    bool joined = false;
    bool pre_uploaded = false;
    OclFront(const MfOp &A, Pmg *from, int keep = 0);
    ~OclFront();
    void join();
    void join_and_account();
    void upload_cold_co_t4(const Coarse &co, const OclTet4Level *tl, bool want_t4);
    void upload_warm_t4(const Coarse &co, const OclTet4Level *tl);
};

struct OclPmg : OclFront, Pmg {
    std::string note;
    OclPmg(const MfOp &A, bool singular, Pmg *from = nullptr, int keep = 0, double tol = 1e-6);
    ~OclPmg();
    void apply(const Vec &r, Vec &z) const override;
    // hides that of Pmg, which runs the host cycle: the host arrays it needs are not built here
    double apply_dot(const Vec &r, Vec &z) const { apply(r, z); return blas::dot(r, z); }
    std::string info() const { return Pmg::info() + note + "\n"; }
};

void ocl_cg_keep(bool on);
bool ocl_cg(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter, double etol, int delay, bool verbose, CgResult &res);
bool ocl_warm_cg(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter, double etol, int delay, bool verbose, double rtol_e, double utol, CgResult &res);
} // namespace fs
