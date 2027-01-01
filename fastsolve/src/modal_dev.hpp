#pragma once
// A processor other than the CPU that carries the steps of the modal iteration (modal.cpp). The blocks live in its memory; only the
// small matrices, the residual on the coarse mesh and the results cross over. The plain build knows none: the maker stays null.
#include "modal_parts.hpp"
#include <stdexcept>

namespace fs {
namespace modal_parts {

struct ModalDevError : std::runtime_error { using std::runtime_error::runtime_error; };

struct ModalDev {
    // K, M: the products of X or of W, whichever apply_km() was last asked for
    enum Block { X = 0, W, P, K, M, BLOCKS };
    virtual ~ModalDev() {}
    virtual int room() const = 0; // columns of its blocks
    // The factor of the coarse mesh is there: it goes to the device in the background, and both stay as they are until ready().
    // Null before the factor changes: waits until nothing reads it any more
    virtual void factor(const CoarseModalData &cm, const CoarseChol *chol) = 0;
    // After factor(): E = (coarse matrix)^-1 B there. false: the factor is not on the device, or not yet (wait: rather than that, waits)
    virtual bool coarse_solve(const CoarseModalData &cm, const Eigen::MatrixXd &B, Eigen::MatrixXd &E, bool wait) = 0;
    virtual void prepare(const CoarseModalData &cm, const ModalPrecond &pre) = 0; // what the CPU has to do for the smoother; once
    // After prepare(): waits for the build in the background and takes over the smoother. Throws ModalDevError; the blocks and all below
    // need it
    virtual void ready() = 0;
    // After ready(): from here on apply_km() gives K of the part under the load that has moved it by u, as ModalFineOp::add_preload().
    // soft: density tensor of the spin softening of each element, or empty. false: not on this device, the CPU has to take the steps
    virtual bool attach_preload(const Vec &, const std::vector<double> &) { return false; }
    // X = the motions Xc of the coarse mesh on the fine one. settle: with smooth_x0_midside()
    virtual void start(const Eigen::MatrixXd &Xc, bool settle) = 0;
    virtual void settle(const std::vector<int> &still) = 0; // smooth_x0_midside() on the X that is there, except for these columns
    virtual int cols(Block b) const = 0;
    virtual void set_cols(Block b, int k) = 0;       // forgets the last columns
    virtual void put(Block b, const AlignedMat &A) = 0;
    virtual void get(Block b, AlignedMat &A) = 0;
    virtual void apply_km(Block v) = 0;
    // As svqb_rr_fused() on X, M, K. -1: too near to dependent for the short way, the blocks are as they were
    virtual int svqb_rr(Eigen::VectorXd &lam) = 0;
    // |K x|^2, |M x|^2, |K x - lam M x|^2 of each column of X
    virtual void norms(const Eigen::VectorXd &lam, double *k2, double *m2, double *r2) = 0;
    // W = B^-1 (K - lam M) of the columns act; nrm2: |w|^2
    virtual void precond(const int *act, const double *lam, int k, std::vector<double> &nrm2) = 0;
    // The columns of W named in src, times scale (0: as they are)
    virtual void compact_w(const std::vector<int> &src, const std::vector<double> &scale) = 0;
    // As fused_w_gram(); K and M are those of W.
    virtual void w_gram(const int *pcols, int np, Eigen::MatrixXd &A, Eigen::MatrixXd &C, Eigen::MatrixXd &G) = 0;
    virtual void gram(Block a, Block b, Eigen::MatrixXd &G) = 0; // G = a' b
    virtual void w_add_x(const Eigen::MatrixXd &C, std::vector<double> &nrm2) = 0; // W += X C
    // As fused_rr_update_pair(); a null matrix counts as zero. K and M are lost.
    virtual void update(const Eigen::MatrixXd &CX, const Eigen::MatrixXd *CXw, const Eigen::MatrixXd *CPw, const Eigen::MatrixXd *CXp,
                        const Eigen::MatrixXd *CPp, const Eigen::MatrixXd *CPx, const int *pcols, int np, int n_new_p,
                        const int *p_of, const double *p_scale) = 0;
    // Up to eight columns side by side in float32, 24 a node (NodeLanes); col < 0: zero
    // lanes() returns at once; every out is filled when lanes_there() returns. Other work may come in between
    virtual void lanes(const Block *b, const int *col, float *out) = 0;
    virtual void lanes_there() = 0;
    // true: X as it is now starts on its way to the host, and the next get(X) takes that. false: it is not wanted after all, before X changes
    virtual void get_soon(bool want) = 0;
    virtual void finish() = 0; // waits; for the times of FS_MODAL_PROF
    virtual std::string name() const = 0;
};

// Starts to open the device and to load the elements in the background, and returns at once; what fails comes out of ready(): the CPU goes
// on alone. cols: the widest block. fast: float32 will do for the products, about seven digits of the values; for a demand near the default
// 1e-6. Reads the model and fine.fix_dofs until ready(), so fine must live longer than the device.
typedef std::unique_ptr<ModalDev> (*ModalDevMaker)(const ModalFineOp &fine, int cols, bool fast, bool verbose);
extern ModalDevMaker modal_dev_maker;
extern bool (*modal_dev_open)(); // the driver has started, or will never
extern void (*modal_dev_warm)(); // starts to open the device on a thread of its own, which takes a driver up to 2 s; errors come from ready()
// Large fronts of the coarse factor on the device, while it is open; null: not now. FS_MODAL_GPU_CHOL=0 turns it off
extern std::unique_ptr<CholHelp> (*modal_dev_chol)();

} // namespace modal_parts
} // namespace fs
