#pragma once
// The device side of the block eigen solvers on an OpenCL GPU: the context and its programs, buffers, the coarse factor and the block
// iteration on K and M (OclModal). ocl_modal.cpp hooks it in for natural frequencies, ocl_buckle.cpp builds the buckling pencil on it.
// Kernels: kernels/tet10_modal.cl.
#include "ocl_api.hpp"

#include "ocl_build.hpp"
#include "ocl_modal.hpp"
#include "quant_pack.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
namespace fs {
namespace ocl_dev { // inline: one GPU for every file that includes this
using namespace fs::modal_parts;

constexpr int WG = 64;     // work-group of every kernel, elements of a cluster, rows of a slice
constexpr int KM_COLS = 8; // columns of one pass over the elements
constexpr int CHOL_SLAB = 48, TREE_PANEL = 8 * CHOL_SLAB, TREE_ROWS = 512; // of the coarse factor: columns of a slab of the CPU, columns solved in one step, rows of a piece

inline void ck(cl_int e, const char *what)
{
    if (e != CL_SUCCESS) throw ModalDevError(std::string("OpenCL: ") + what + " failed (" + std::to_string(e) + ")");
}

inline std::string dinfo(cl_device_id d, cl_device_info what)
{
    size_t n = 0;
    if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::string s(n, 0);
    clGetDeviceInfo(d, what, n, &s[0], nullptr);
    while (!s.empty() && (s.back() == 0 || s.back() == ' ')) s.pop_back();
    return s;
}

// One context for all solves of the process; that of the static solver where it opens one, since a second takes the driver as long again
struct Gpu {
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program p8 = nullptr, p4 = nullptr, curved = nullptr, tree = nullptr; // eight vectors side by side, four; the curved elements
    cl_program loaded[2] = {nullptr, nullptr}; // straight, curved elements of a part under load: made with the first one
    std::string name, err;
    std::atomic<bool> opened{false}; // or failed

    // The GPU with float64: one of its own before one that shares the host's memory, then the most memory
    void pick()
    {
        cl_uint np = 0;
        if (!has_opencl() || clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || !np) return;
        std::vector<cl_platform_id> ps(np);
        clGetPlatformIDs(np, ps.data(), nullptr);
        int best = -1;
        cl_ulong most = 0;
        for (auto p : ps) {
            cl_uint nd = 0;
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || !nd) continue;
            std::vector<cl_device_id> ds(nd);
            clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, ds.data(), nullptr);
            for (auto d : ds) {
                if ((" " + dinfo(d, CL_DEVICE_EXTENSIONS) + " ").find(" cl_khr_fp64 ") == std::string::npos) continue;
                cl_bool shared = CL_TRUE;
                cl_ulong mem = 0;
                clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof shared, &shared, nullptr);
                clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, nullptr);
                const int own = shared ? 0 : 1;
                if (own > best || (own == best && mem > most)) { dev = d; best = own; most = mem; }
            }
        }
    }

    cl_program build(const std::string &src, const std::string &opts, const std::string &cache)
    {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : src + '\0' + opts + '\0' + dinfo(dev, CL_DEVICE_NAME) + '|' + dinfo(dev, CL_DEVICE_VERSION) + '|' + dinfo(dev, CL_DRIVER_VERSION)) { h ^= c; h *= 1099511628211ull; }
        char file[40];
        std::snprintf(file, sizeof file, "/%016llx.clbin", (unsigned long long)h);
        cl_int e = 0, st = 0;
        std::ifstream f(cache + file, std::ios::binary);
        if (f) {
            std::stringstream s;
            s << f.rdbuf();
            const std::string bin = s.str();
            const unsigned char *bp = (const unsigned char *)bin.data();
            const size_t len = bin.size();
            cl_program p = clCreateProgramWithBinary(ctx, 1, &dev, &len, &bp, &st, &e);
            if (e == CL_SUCCESS && st == CL_SUCCESS && clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr) == CL_SUCCESS) return p;
            if (p) clReleaseProgram(p);
        }
        const char *sp = src.c_str();
        const size_t sl = src.size();
        cl_program p = clCreateProgramWithSource(ctx, 1, &sp, &sl, &e);
        ck(e, "clCreateProgramWithSource");
        if (clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr) != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, 0);
            clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
            clReleaseProgram(p);
            throw ModalDevError("OpenCL: a kernel file does not build (" + opts + "):\n" + log);
        }
        size_t len = 0;
        clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof len, &len, nullptr);
        std::vector<unsigned char> bin(len);
        unsigned char *bp = bin.data();
        if (len && clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr) == CL_SUCCESS)
            keep_binary(cache + file, bin);
        return p;
    }

    std::string cache; // directory of the built programs

    // The text of a kernel file
    static std::string source(const char *file)
    {
        const std::string ed = exe_dir();
        const char *kd = std::getenv("FS_MODAL_KERNELS");
        std::string looked;
        std::ifstream f;
        for (const std::string &d : kd && *kd ? std::vector<std::string>{kd} : std::vector<std::string>{ed + "/../kernels", ed + "/kernels"}) {
            f.open(d + "/" + file, std::ios::binary);
            if (f) break;
            f.clear();
            looked += (looked.empty() ? "" : " or ") + d;
        }
        if (!f.is_open()) throw ModalDevError(std::string("OpenCL: no ") + file + " in " + looked);
        std::stringstream s;
        s << f.rdbuf();
        return s.str();
    }

    void init()
    {
        const std::string src = source("tet10_modal.cl");
        const char *cd = std::getenv("FS_OCL_CACHE");
        cache = cd ? cd : exe_dir() + "/clcache";
        std::error_code ec;
        std::filesystem::create_directories(cache, ec);
        const OclShared o_ = ocl_shared ? ocl_shared() : OclShared();
        if (o_.queue) {
            dev = (cl_device_id)o_.device; ctx = (cl_context)o_.context; q = (cl_command_queue)o_.queue;
            clRetainContext(ctx); // for good: the static solver gives its own back when its programs do not build
            clRetainCommandQueue(q);
        }
        else {
            pick();
            if (!dev) throw ModalDevError("OpenCL: no GPU with float64 (cl_khr_fp64)");
            cl_int e = 0;
            ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
            ck(e, "clCreateContext");
            q = clCreateCommandQueue(ctx, dev, 0, &e);
            ck(e, "clCreateCommandQueue");
        }
        const std::string o = "-cl-std=CL1.2 -DPNC=" + std::to_string(KM_COLS);
        at_once({[&] { p8 = build(src, o + " -DNV=8", cache); },
                 [&] { p4 = build(src, o + " -DNV=4", cache); },
                 [&] { curved = build(src, o + " -DNV=8 -DCURVED", cache); },
                 [&] { tree = build(src, o + " -DTREE -DSLAB=" + std::to_string(CHOL_SLAB) + " -DROWS=" + std::to_string(TREE_ROWS), cache); }});
        name = dinfo(dev, 0x4038 /* CL_DEVICE_BOARD_NAME_AMD */);
        if (name.empty()) name = dinfo(dev, CL_DEVICE_NAME);
    }
    void need_loaded() // from one thread at a time, as every solve
    {
        if (loaded[1]) return;
        const std::string src = source("tet10_modal.cl"), o = "-cl-std=CL1.2 -DPNC=" + std::to_string(KM_COLS) + " -DNV=8 -DLOADED";
        cl_program c = nullptr;
        at_once({[&] { if (!loaded[0]) loaded[0] = build(src, o, cache); }, [&] { c = build(src, o + " -DCURVED", cache); }});
        loaded[1] = c;
    }
};

inline Gpu &gpu_place() { static Gpu g; return g; }
inline Gpu &gpu() // open, or throws
{
    Gpu &g = gpu_place();
    static std::once_flag once;
    std::call_once(once, [&g] { try { g.init(); } catch (const ModalDevError &e) { g.err = e.what(); } g.opened = true; });
    if (!g.err.empty()) throw ModalDevError(g.err);
    if (ocl_taken) ocl_taken();
    return g;
}

struct Buf {
    cl_mem m = nullptr;
    size_t bytes = 0;
    Buf() {}
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    ~Buf() { if (m) clReleaseMemObject(m); }
    void swap(Buf &o) { std::swap(m, o.m); std::swap(bytes, o.bytes); }
};

struct Ker {
    cl_kernel k = nullptr;
    Ker() {}
    Ker(const Ker &) = delete;
    Ker &operator=(const Ker &) = delete;
    ~Ker() { if (k) clReleaseKernel(k); }
    void make(cl_program p, const char *name) { if (k) clReleaseKernel(k); cl_int e = 0; k = clCreateKernel(p, name, &e); ck(e, name); }
};
struct Local { size_t bytes; };

template <class F> void par(int n, const F &f, int least = 256) // f(lo, hi)
{
    auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { if (hi > lo) f((int)lo, (int)hi); };
    if (fsspin::threads() > 1 && n > least) fsspin::prange(n, part);
    else f(0, n);
}
// For the build in the background: threads of its own, since the team of the CPU has work to do meanwhile
template <class F> void few(int threads, int n, const F &f) // f(lo, hi)
{
    std::vector<std::future<void>> w;
    for (int t = 1; t < threads; t++) w.push_back(std::async(std::launch::async, [&f, t, threads, n] { f((int)((long long)n * t / threads), (int)((long long)n * (t + 1) / threads)); }));
    f(0, n / threads);
    for (auto &x : w) x.get();
}
// How many: the setup of the CPU runs beside the build, so half of what it may use, but three where it has them
inline int own_threads()
{
    const int all = std::max(omp_get_max_threads(), fsspin::threads()); // OpenMP is down to one while the team spins
    return std::min({all, std::max(3, all / 2), 8});
}
inline int up(int n, int k) { return (n + k - 1) / k * k; }

// The update matrices of the large fronts of the coarse factor: the rows below a front go over as soon as a tile column of them is solved,
// and the GPU has done most of the work when the last one comes
struct OclChol final : CholHelp {
    struct Piece { cl_uint v[8]; };       // Q of c_syrk
    struct Job {
        int m = 0, w = 0, next = 0, have = 0; // have: columns of A that are there
        CholSlabs own{1, 0}, at{1, 0};        // the slabs of the CPU's C; of C here
        int off = 0;                          // row and column 0 of the front in C here
        Buf A, C, Q, H;                       // H: memory of the host, mapped at `h`
        float *h = nullptr;
        std::ptrdiff_t h0 = 0;                // what of C lies at h[0]
        std::vector<Piece> piece;
        size_t soon = 0;                      // the pieces before this one hold the columns of the next front
        cl_uint rest[3] = {0, 0, 0};          // columns, sliver, place in A of the launches that end() still has to make; or 0
        bool busy = false;
    };
    static constexpr size_t MOST = 1024; // pieces a launch: below 1 ms
    Gpu &g;
    cl_command_queue q = nullptr, back = nullptr; // their own, the build of the steps may still be loading; back: only reads
    Ker k;
    std::mutex mu;                       // jobs, the arguments of k
    std::vector<std::unique_ptr<Job>> jobs;
    size_t room = 0, total = 0;

    static void ok(cl_int e, const char *what) { if (e != CL_SUCCESS) throw CholHelpError("OpenCL error " + std::to_string((int)e) + " in " + what); }
    explicit OclChol(Gpu &g_) : g(g_)
    {
        least = env_num("FS_MODAL_GPU_CHOL_MIN", 2.5e9);
        enough = 20 * least; // 0.1 s of the CPU
        split = (int)env_num("FS_MODAL_GPU_CHOL_SPLIT", 960);
    }
    ~OclChol() override { quiet(); if (q) clReleaseCommandQueue(q); if (back) clReleaseCommandQueue(back); }

    void open() // with the first large front: the queues alone cost a job 40 ms
    {
        cl_ulong mem = 0;
        clGetDeviceInfo(g.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, nullptr);
        room = (size_t)(mem / 8);
        try { k.make(g.tree, "c_syrk"); } catch (const ModalDevError &e) { throw CholHelpError(e.what()); }
        cl_int e = 0;
        q = clCreateCommandQueue(g.ctx, g.dev, 0, &e);
        if (e == CL_SUCCESS) back = clCreateCommandQueue(g.ctx, g.dev, 0, &e);
        ok(e, "clCreateCommandQueue");
    }

    void fit(Buf &b, size_t bytes)
    {
        if (b.bytes >= bytes) return;
        { Buf old; b.swap(old); total -= old.bytes; }
        cl_int e = 0;
        b.m = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
        ok(e, "clCreateBuffer");
        b.bytes = bytes;
        total += bytes;
    }
    int begin(int m, int w, const CholSlabs &own, int next, int after) override
    {
        const size_t a = 4 * (size_t)up(m, 64) * (size_t)w, c = 4 * own.size(m);
        if (after < 0 && (double)w * m * m < least) return -1;
        std::lock_guard<std::mutex> lock(mu);
        if (!back) open();
        int at = after;
        if (after < 0) {
            for (int i = 0; i < (int)jobs.size(); i++) if (!jobs[(size_t)i]->busy && (at < 0 || jobs[(size_t)i]->C.bytes > jobs[(size_t)at]->C.bytes)) at = i;
            const size_t have = at < 0 ? 0 : jobs[(size_t)at]->A.bytes + jobs[(size_t)at]->C.bytes;
            if (total - have + std::max(a + c, have) > room) return -1;
            if (at < 0) { at = (int)jobs.size(); jobs.emplace_back(new Job); }
        }
        Job &j = *jobs[(size_t)at];
        if (after < 0) { j.at = own; j.off = 0; }
        else j.off += j.next; // the rest of the C of the front before
        j.m = m; j.w = w; j.own = own; j.have = 0; j.rest[0] = 0;
        j.next = next > 0 && (double)next * (m - next) * (m - next) >= least ? next : 0;
        j.piece.clear();
        j.soon = 0;
        const int nb = j.at.nb, d = j.off;
        for (int y = 0; y < m; y += 64)
            for (int lo = y, hi; lo < std::min(m, y + 64); lo = hi) { // the columns of one slab
                hi = std::min({m, y + 64, ((lo + d) / nb + 1) * nb - d});
                if (lo < j.next) j.soon = j.piece.size() + (size_t)((m - y + 63) / 64);
                const cl_uint ld = (cl_uint)j.at.ld(lo + d), base = (cl_uint)(j.at.at(lo + d) + d) - (cl_uint)(lo - y) * ld; // of row 0, column y
                for (int r = y; r < m; r += 64) j.piece.push_back({{base + (cl_uint)r, ld, (cl_uint)r, (cl_uint)y, (cl_uint)lo, (cl_uint)hi, 0, 0}});
            }
        fit(j.A, a); fit(j.Q, sizeof(Piece) * j.piece.size());
        j.busy = true;
        if (after < 0) {
            fit(j.C, c);
            const cl_float zero = 0;
            ok(clEnqueueFillBuffer(q, j.C.m, &zero, sizeof zero, 0, c, 0, nullptr, nullptr), "clEnqueueFillBuffer");
        }
        ok(clEnqueueWriteBuffer(q, j.Q.m, CL_FALSE, 0, sizeof(Piece) * j.piece.size(), j.piece.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer");
        ok(clFlush(q), "clFlush");
        return at;
    }
    Job &job(int i) { std::lock_guard<std::mutex> lock(mu); return *jobs[(size_t)i]; }
    void launch(Job &j, const cl_uint *v, size_t lo, size_t hi) // under mu; v: as Job::rest
    {
        const cl_uint num[] = {(cl_uint)j.m, v[0], v[1], v[2]};
        const Buf *b[] = {&j.Q, &j.A, &j.C};
        for (cl_uint x = 0; x < 3; x++) ok(clSetKernelArg(k.k, x, sizeof(cl_mem), &b[x]->m), "clSetKernelArg");
        for (cl_uint x = 0; x < 4; x++) ok(clSetKernelArg(k.k, 4 + x, sizeof(cl_uint), &num[x]), "clSetKernelArg");
        for (size_t p = lo; p < hi; p += MOST) {
            const cl_uint p0 = (cl_uint)p;
            const size_t loc = WG, glo = std::min(MOST, hi - p) * WG;
            ok(clSetKernelArg(k.k, 3, sizeof p0, &p0), "clSetKernelArg");
            ok(clEnqueueNDRangeKernel(q, k.k, 1, nullptr, &glo, &loc, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
        }
        ok(clFlush(q), "clFlush");
    }
    void columns(int i, int c, int kw, int mr, const float *a) override
    {
        Job &j = job(i);
        const size_t at = (size_t)up(j.m, mr) * (size_t)c;
        ok(clEnqueueWriteBuffer(q, j.A.m, CL_FALSE, 4 * at, 4 * (size_t)up(j.m, mr) * (size_t)kw, a, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
        std::lock_guard<std::mutex> lock(mu);
        const cl_uint v[] = {(cl_uint)kw, (cl_uint)mr, (cl_uint)at};
        const bool wait = (j.have += kw) == j.w && j.next; // the CPU waits for the columns of the next front
        launch(j, v, 0, wait ? j.soon : j.piece.size());
        if (wait) std::copy(v, v + 3, j.rest);
    }
    void host(Job &j, size_t bytes)
    {
        if (j.H.bytes >= bytes) return;
        { Buf old; j.H.swap(old); }           // unmapped with it
        cl_int e = 0;
        j.H.m = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &e);
        ok(e, "clCreateBuffer");
        j.H.bytes = bytes;
        j.h = (float *)clEnqueueMapBuffer(back, j.H.m, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, bytes, 0, nullptr, nullptr, &e);
        ok(e, "clEnqueueMapBuffer");
    }
    bool end(int i, float *C) override
    {
        Job &j = job(i);
        const bool direct = !j.off && !j.next;
        const int nb = j.at.nb, m0 = j.off + j.m, lo = j.off / nb * nb, hi = j.next ? ((j.off + j.next - 1) / nb + 1) * nb : m0;
        j.h0 = j.at.at(lo) + lo;
        const size_t len = (hi < m0 ? (size_t)(j.at.at(hi) + hi) : j.at.size(m0)) - (size_t)j.h0;
        if (!direct) host(j, 4 * len);
        struct Event { cl_event e = nullptr; ~Event() { if (e) clReleaseEvent(e); } } made, here;
        if (!j.next) {
            ok(clEnqueueMarkerWithWaitList(q, 0, nullptr, &made.e), "clEnqueueMarkerWithWaitList");
            ok(clFlush(q), "clFlush");
        }
        ok(clEnqueueReadBuffer(j.next ? q : back, j.C.m, CL_FALSE, 4 * (size_t)j.h0, 4 * len, direct ? C : j.h, made.e ? 1 : 0, made.e ? &made.e : nullptr, &here.e), "clEnqueueReadBuffer");
        if (j.rest[0]) {
            std::lock_guard<std::mutex> lock(mu);
            launch(j, j.rest, j.soon, j.piece.size());
        }
        ok(clFlush(j.next ? q : back), "clFlush");
        ok(clWaitForEvents(1, &here.e), "clWaitForEvents");
        return direct;
    }
    void fetch(int i, int c0, int c1, int r0, int r1, float *C) override
    {
        const Job &j = job(i);
        const int n = j.next ? j.next : j.m;
        for (int c = c0; c < c1; c++) {
            const int r = std::max(r0, c);
            float *const y = C + j.own.at(c);
            if (c < n) { const float *x = j.h - j.h0 + j.at.at(j.off + c) + j.off; std::copy(x + r, x + r1, y + r); }
            else std::fill(y + r, y + r1, 0.f);
        }
    }
    bool drop(int i) override
    {
        std::lock_guard<std::mutex> lock(mu);
        return jobs[(size_t)i]->busy = jobs[(size_t)i]->next > 0;
    }
    void quiet() override
    {
        if (q) clFinish(q);
        if (back) clFinish(back);
        for (auto &j : jobs) j->busy = false;
    }
};

struct OclModal : ModalDev {
    Gpu &g;
    const ModalFineOp &fine;
    const ModalPrecond *pre = nullptr;     // from ready() on, and cm
    const CoarseModalData *cm = nullptr;
    const int n, N, ld;     // rows, nodes, columns of a row in memory
    int nc = 0;             // rows of the coarse mesh
    const bool fast;        // the steps in float32: W, P, K and M are that, X stays float64 with a float32 copy beside it
    const size_t num;       // bytes of a number of W, P, K and M
    const bool timed, verbose;
    const int own;          // threads of the build
    int strip, ns;          // rows of a strip, strips: what one item of a product sums up
    int nx[BLOCKS] = {};
    Buf bl[BLOCKS], xh, xn, xm; // fast: X in float32, room for the next X and for its float32
    size_t total = 0;

    // elements
    int n_clu = 0, n_aff = 0; // clusters, those of straight elements first
    int most = 0, Nu = 0;     // nodes of the largest cluster, of all
    Buf conn, un_, lc_, v1, v2, geo_a, geo_c, lm, uptr, lptr, list, part_km, cptr, copy, held;
    std::vector<int> order;   // element at each place of the clusters, -1: none
    bool loaded = false;      // K is that of the part under its preload
    int spins = 0;
    Buf ub, soft;
    // products
    Buf part, red, tiles, co1, co2, co3, from, scale, ints, vals;
    // smoother and coarse mesh
    std::vector<unsigned char> cl; // color of each node
    bool colored = false;
    std::vector<int> color; // where the rows of each color start
    Buf row, sptr, slen, col, a8, a1, dg, t, rptr, rcol, rw, pars, rc, ec, lan;
    std::vector<std::unique_ptr<Buf>> z, r;
    std::vector<float> host_c;
    std::vector<cl_event> lan_read; // the lanes on their way to the host
    cl_event x_read = nullptr;      // X on its way there
    NoInitVec<double> x_host;

    Ker k_aff, k_cur, k_nodes, k_gram, k_reduce, k_norms, k_norm1, k_lin, k_newx, k_pick, k_lanes, k_narrow, k_col, k_colx, k_linx;
    struct Smooth { Ker pack, fwd, bwd, res, down, up, out, sfwd, sbwd, in, all, mid; } sm[2]; // 0: eight vectors, 1: four

    // The factor of the coarse mesh on the GPU: kernels t_*
    struct Tree {
        struct Panel { cl_uint c, first, w, h, x, l0, a, k, s, pad[3]; };
        bool on = false;
        std::vector<std::array<int, 14>> steps; // first piece and number of pieces of each of the seven kernels
        Buf piece, F, gptr, gidx, perm, S, L, C, T, U, back, at;
        Ker sum, inv, down, get, up, red, inv_t, out;
    } tr;

    std::vector<std::shared_ptr<void>> keep; // what the GPU may still be reading
    double t_elem = 0;
    std::future<void> work; // the build
    std::promise<void> painted; // the colors are there, or will never be
    double need = 0, room_mem = 0, most_buf = 0; // memory: of the blocks and the smoother, left beside them, of one buffer

    // ---------------------------------------------------------------- plumbing
    void alloc(Buf &b, size_t bytes, const void *src = nullptr)
    {
        cl_int e = 0;
        bytes = std::max<size_t>(bytes, 64);
        b.m = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
        ck(e, "clCreateBuffer");
        b.bytes = bytes;
        total += bytes;
        if (src) ck(clEnqueueWriteBuffer(g.q, b.m, CL_FALSE, 0, bytes, src, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
        else { const cl_uint zero = 0; ck(clEnqueueFillBuffer(g.q, b.m, &zero, sizeof zero, 0, bytes / 4 * 4, 0, nullptr, nullptr), "clEnqueueFillBuffer"); }
    }
    // Returns before the copy is done: v stays in `keep`
    template <class V> void load(Buf &b, V v)
    {
        if (v.size() * sizeof(v[0]) < 64) v.resize(64 / sizeof(v[0]));
        auto p = std::make_shared<V>(std::move(v));
        keep.push_back(p);
        alloc(b, p->size() * sizeof((*p)[0]), p->data());
        ck(clFlush(g.q), "clFlush");
    }
    void write(Buf &b, const void *p, size_t bytes) { if (bytes) ck(clEnqueueWriteBuffer(g.q, b.m, CL_TRUE, 0, bytes, p, 0, nullptr, nullptr), "clEnqueueWriteBuffer"); }
    void read(Buf &b, void *p, size_t bytes)
    {
        if (bytes) ck(clEnqueueReadBuffer(g.q, b.m, CL_TRUE, 0, bytes, p, 0, nullptr, nullptr), "clEnqueueReadBuffer");
        if (bytes) keep.clear(); // the queue keeps the order: all before is done
    }

    static void arg(cl_kernel k, cl_uint i, const Buf &b) { ck(clSetKernelArg(k, i, sizeof(cl_mem), &b.m), "clSetKernelArg"); }
    static void arg(cl_kernel k, cl_uint i, const Local &l) { ck(clSetKernelArg(k, i, l.bytes, nullptr), "clSetKernelArg"); }
    static void arg(cl_kernel k, cl_uint i, int v) { ck(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg"); }
    static void arg(cl_kernel k, cl_uint i, const cl_int8 &v) { ck(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg"); }
    template <class... A> void run(Ker &k, size_t items, const A &...a)
    {
        cl_uint i = 0;
        (arg(k.k, i++, a), ...);
        go(k, items);
    }
    void go(Ker &k, size_t items)
    {
        if (!items) return;
        const size_t loc = WG, glo = (items + WG - 1) / WG * WG;
        ck(clEnqueueNDRangeKernel(g.q, k.k, 1, nullptr, &glo, &loc, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
    }
    void finish() override { ck(clFinish(g.q), "clFinish"); }
    void done() { if (timed) ck(clFinish(g.q), "clFinish"); }

    // ---------------------------------------------------------------- setup
    // Returns at once. The driver, the memory and the elements come in the background, while the CPU sees to the coarse mesh; ready() waits
    // for them. fine.m and fine.fix_dofs stay as they are until then.
    OclModal(const ModalFineOp &fine_, int cols, bool fast_, bool verbose_)
        : g(gpu_place()), fine(fine_), n(fine_.n), N(fine_.N), ld(up(cols, 4)), fast(fast_), num(fast_ ? 4 : 8), timed(env_num("FS_MODAL_PROF", 0.0) != 0.0), verbose(verbose_),
          own(fine_.E < 20000 ? 1 : own_threads())
    {
        strip = std::max(512, (n + 511) / 512);
        ns = (n + strip - 1) / strip;
        work = std::async(std::launch::async, [this] {
            struct End { OclModal &o; bool told = false; void tell() { if (!told) o.painted.set_value(); told = true; } ~End() { tell(); } } end{*this};
            build([&] { end.tell(); });
        });
    }
    ~OclModal() override
    {
        if (work.valid()) work.wait();
        if (g.q) clFinish(g.q);
        for (cl_event e : lan_read) clReleaseEvent(e);
        if (x_read) clReleaseEvent(x_read);
    }
    int room() const override { return ld; }

    void prepare(const CoarseModalData &cm_, const ModalPrecond &pre_) override
    {
        const double t0 = now_s();
        cm = &cm_;
        pre = &pre_;
        if (!pre->gs.ok || !pre->ln.ok) throw ModalDevError("OpenCL: this part has no node blocks to smooth with");
        nc = cm->co.mc.nq();
        painted.get_future().wait();
        if (colored) sort_smoother(); // otherwise the build has failed, and ready() says so
        t_sort = now_s() - t0;
    }
    void ready() override
    {
        const double t1 = now_s();
        try { work.get(); }
        catch (const std::bad_alloc &) { throw ModalDevError("OpenCL: the host has no memory left for the build"); }
        const double t2 = now_s();
        put_smoother();
        if (verbose)
            std::fprintf(stderr, "  modal: %s, steps in float%d, %.0f MB, %d colors; build %.0f ms beside the CPU, waited %.0f ms, smoother %.0f ms\n", g.name.c_str(), fast ? 32 : 64,
                         (double)total / 1048576.0, (int)color.size() - 1, 1e3 * t_elem, 1e3 * (t2 - t1), 1e3 * (now_s() - t2 + t_sort));
    }

    template <class Told> void build(const Told &colors_there)
    {
        const double t0 = now_s();
        double tl = t0;
        auto lap = [&](const char *what) { if (timed) { const double now = now_s(); std::fprintf(stderr, "  gpu build: %s %.1f ms\n", what, 1e3 * (now - tl)); tl = now; } };
        pack_elements(lap);
        paint();
        lap("colors");
        colors_there();
        gpu();
        lap("driver");
        // A driver may page what does not fit, and that is slower than the CPU: refuse first
        cl_ulong mem = 0, one = 0;
        clGetDeviceInfo(g.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, nullptr);
        clGetDeviceInfo(g.dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof one, &one, nullptr);
        const double block = 8.0 * n * ld;
        need = 5.0 * block + 1500.0 * fine.E + 1100.0 * N + 32.0 * n * (ld / 8 + 1) * 2;
        room_mem = 0.9 * (double)mem - need;
        most_buf = (double)one;
        if (room_mem < 0 || block > (double)one)
            throw ModalDevError("OpenCL: " + std::to_string((long long)(need / 1048576.0)) + " MB do not fit on " + g.name);
        const std::string f = fast ? "_f" : "";
        auto make = [&](Ker &k, cl_program p, const char *what) { k.make(p, (what + f).c_str()); };
        make(k_aff, g.p8, "km_elems"); make(k_cur, g.curved, "km_elems"); make(k_nodes, g.p8, "km_nodes");
        make(k_gram, g.p8, "gram"); make(k_norms, g.p8, "norms"); make(k_norm1, g.p8, "norm1"); k_reduce.make(g.p8, "reduce");
        make(k_lin, g.p8, "lincomb"); make(k_newx, g.p8, "new_x"); make(k_pick, g.p8, "pick"); make(k_lanes, g.p8, "lanes8");
        k_narrow.make(g.p8, "narrow"); k_col.make(g.p8, "columns"); k_colx.make(g.p8, "columns_x"); k_linx.make(g.p8, "lincomb");
        for (int i = 0; i < 2; i++) {
            cl_program p = i ? g.p4 : g.p8;
            Smooth &s = sm[i];
            make(s.pack, p, "pack_r"); s.fwd.make(p, "gs_fwd"); s.bwd.make(p, "gs_bwd"); s.res.make(p, "gs_res");
            s.down.make(p, "restrict_c"); s.up.make(p, "prolong"); make(s.out, p, "unpack_z");
            s.sfwd.make(p, "settle_fwd"); s.sbwd.make(p, "settle_bwd"); s.in.make(p, "pack_x"); s.all.make(p, "unpack_z"); s.mid.make(p, "unpack_mid");
        }
        const size_t all = (size_t)n * (size_t)ld;
        for (int b = 0; b < BLOCKS; b++) alloc(bl[b], (b == X ? 8 : num) * all);
        if (fast) { alloc(xn, 8 * all); alloc(xh, 4 * all); alloc(xm, 4 * all); for (Buf *b : {&v1, &v2}) alloc(*b, 4 * (size_t)KM_COLS * (size_t)n); }
        const size_t nt = (size_t)(ld / 4) * (size_t)(ld / 4);
        alloc(part, 128 * nt * (size_t)ns);
        alloc(red, 128 * nt * 6);
        alloc(tiles, 8 * nt * 6);
        alloc(co1, 8 * 3 * (size_t)ld * (size_t)ld);
        alloc(co2, 8 * 3 * (size_t)ld * (size_t)ld);
        alloc(co3, 8 * (size_t)ld * (size_t)ld);
        for (Buf *b : {&from, &scale, &ints, &vals}) alloc(*b, 8 * (size_t)ld);
        const size_t v = 32 * (size_t)n;
        alloc(t, v); alloc(lan, v);
        for (int i = 0; i < (ld + 7) / 8; i++) { z.emplace_back(new Buf); alloc(*z.back(), v); r.emplace_back(new Buf); alloc(*r.back(), v); }
        lap("memory");
        load_elements();
        ck(clFinish(g.q), "build");
        keep.clear();
        lap("upload");
        t_elem = now_s() - t0;
    }

    // Colors: nodes of one color share no element. Each node takes the first that none of its elements has seen, in the order of the nodes
    void paint()
    {
        const Model &m = fine.m;
        const size_t E = (size_t)fine.E;
        std::vector<int> at((size_t)N + 1, 0), el(10 * E);
        for (size_t i = 0; i < 10 * E; i++) at[(size_t)m.tets[i] + 1]++;
        for (int i = 0; i < N; i++) at[(size_t)i + 1] += at[(size_t)i];
        {
            std::vector<int> f(at.begin(), at.end() - 1);
            for (size_t i = 0; i < 10 * E; i++) el[(size_t)f[(size_t)m.tets[i]]++] = (int)(i / 10);
        }
        std::vector<uint64_t> seen_(2 * E, 0);
        cl.assign((size_t)N, 0);
        for (int i = 0; i < N; i++) {
            uint64_t u[2] = {0, 0};
            const int a = at[(size_t)i], b = at[(size_t)i + 1];
            for (int q = a; q < b; q++) { const uint64_t *s = &seen_[2 * (size_t)el[(size_t)q]]; u[0] |= s[0]; u[1] |= s[1]; }
            const int c = ~u[0] ? __builtin_ctzll(~u[0]) : ~u[1] ? 64 + __builtin_ctzll(~u[1]) : 128;
            if (c == 128) throw ModalDevError("OpenCL: a node has too many neighbours");
            for (int q = a; q < b; q++) seen_[2 * (size_t)el[(size_t)q] + (size_t)(c >> 6)] |= 1ull << (c & 63);
            cl[(size_t)i] = (unsigned char)c;
        }
        colored = true;
    }

    struct Packed { // the elements on the host, until they are uploaded
        std::vector<unsigned char> hd;
        NoInitVec<int> cn;
        NoInitVec<double> ga, gc, mat;
        std::vector<int> up_, lp, cp, cy, u;
        std::vector<unsigned short> ls;
        NoInitVec<unsigned short> lc;
    } pk;

    template <class Lap> void pack_elements(const Lap &lap)
    {
        const Model &m = fine.m;
        const int E = fine.E;
        std::vector<unsigned char> &hd = pk.hd;
        hd.assign((size_t)N, 0);
        for (int i : fine.fix_dofs) hd[(size_t)(i / 3)] |= (unsigned char)(1 << (i % 3));
        // Elements along a space-filling curve: 64 in a row share many nodes
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (int i = 0; i < N; i++) for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], m.X[3 * (size_t)i + (size_t)d]); hi[d] = std::max(hi[d], m.X[3 * (size_t)i + (size_t)d]); }
        const double size = std::max(1e-300, std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2])));
        const double aff_tol = env_num("FS_KERN_AFFINE_TOL", 1e-7);
        std::vector<std::pair<uint64_t, int>> key((size_t)E);
        few(own, E, [&](int a, int b) {
            for (int e = a; e < b; e++) {
                uint64_t k = 0;
                for (int d = 0; d < 3; d++) {
                    double x = 0;
                    for (int c = 0; c < 4; c++) x += m.X[3 * (size_t)m.tets[10 * (size_t)e + (size_t)c] + (size_t)d];
                    const uint64_t i = (uint64_t)std::min(1048575.0, std::max(0.0, (0.25 * x - lo[d]) / size * 1048575.0));
                    for (int s = 0; s < 20; s++) k |= (i >> s & 1) << (3 * s + d);
                }
                const double *J = &m.jinv[36 * (size_t)e], *wd = &m.wdet[4 * (size_t)e];
                double s = 0, dj = 0, dw = 0;
                for (int i = 0; i < 9; i++) s = std::max(s, std::fabs(J[i]));
                for (int q = 1; q < 4; q++) {
                    dw = std::max(dw, std::fabs(wd[q] - wd[0]));
                    for (int i = 0; i < 9; i++) dj = std::max(dj, std::fabs(J[9 * q + i] - J[i]));
                }
                const bool straight = dj <= aff_tol * s && dw <= aff_tol * std::fabs(wd[0]);
                key[(size_t)e] = {k | (straight ? 0 : 1ull << 63), e};
            }
            std::sort(key.begin() + a, key.begin() + b);
        });
        auto cut = [&](int t) { return key.begin() + (std::ptrdiff_t)((long long)E * std::min(t, own) / own); };
        for (int s = 1; s < own; s *= 2) { // the pieces that few() has sorted, two and two
            const int pairs = (own + s - 1) / (2 * s);
            few(pairs, pairs, [&](int a, int b) { for (int t = 2 * s * a; t < 2 * s * b; t += 2 * s) std::inplace_merge(cut(t), cut(t + s), cut(t + 2 * s)); });
        }
        lap("sort");
        int Ea = 0;
        while (Ea < E && !(key[(size_t)Ea].first >> 63)) Ea++;
        n_aff = (Ea + WG - 1) / WG;
        n_clu = n_aff + (E - Ea + WG - 1) / WG;
        auto elem = [&](int c, int l) { // of cluster c, its place l; -1: none
            const int i = c < n_aff ? c * WG + l : Ea + (c - n_aff) * WG + l;
            return i < (c < n_aff ? Ea : E) ? key[(size_t)i].second : -1;
        };
        NoInitVec<int> &cn = pk.cn;
        NoInitVec<double> &ga = pk.ga, &gc = pk.gc, &mat = pk.mat;
        cn.resize(640 * (size_t)n_clu);
        order.resize(WG * (size_t)n_clu);
        mat.resize(192 * (size_t)n_clu);
        ga.resize(640 * (size_t)n_aff);
        gc.resize(2560 * (size_t)(n_clu - n_aff));
        std::vector<int> &up_ = pk.up_, &lp = pk.lp, &cp = pk.cp, &cy = pk.cy, &u = pk.u;
        up_.assign((size_t)n_clu + 1, 0);
        NoInitVec<int> un, ul;        // unique nodes of each cluster, where their entries start; 640 places each
        NoInitVec<unsigned short> li; // 16 * element + corner
        un.resize(640 * (size_t)n_clu); ul.resize(640 * (size_t)n_clu); li.resize(640 * (size_t)n_clu);
        std::vector<int> cnt((size_t)n_clu, 0);
        NoInitVec<unsigned short> &lc = pk.lc;
        if (fast) lc.resize(640 * (size_t)n_clu);
        few(own, n_clu, [&](int a, int b) {
            std::vector<std::pair<int, int>> v;
            for (int c = a; c < b; c++) {
                v.clear();
                int *co = &cn[640 * (size_t)c];
                double *mt = &mat[192 * (size_t)c];
                const bool str = c < n_aff;
                double *ge = str ? &ga[640 * (size_t)c] : &gc[2560 * (size_t)(c - n_aff)];
                for (int l = 0; l < WG; l++) {
                    const int e = order[WG * (size_t)c + (size_t)l] = elem(c, l);
                    for (int k = 0; k < 10; k++) {
                        co[64 * k + l] = e < 0 ? -1 : m.tets[10 * (size_t)e + (size_t)k];
                        if (e >= 0) v.push_back({co[64 * k + l], 16 * l + k});
                    }
                    for (int q = 0; q < (str ? 1 : 4); q++) {
                        for (int k = 0; k < 9; k++) ge[(10 * q + k) * 64 + l] = e < 0 ? 0.0 : m.jinv[36 * (size_t)e + (size_t)(9 * q + k)];
                        ge[(10 * q + 9) * 64 + l] = e < 0 ? 0.0 : m.wdet[4 * (size_t)e + (size_t)q];
                    }
                    double lam = 0, mu = 0;
                    if (e >= 0) m.elem_lame(e, lam, mu);
                    mt[l] = lam; mt[64 + l] = mu; mt[128 + l] = e < 0 ? 0.0 : m.elem_rho(e);
                }
                std::sort(v.begin(), v.end());
                int k = 0;
                for (size_t i = 0; i < v.size(); i++) {
                    if (!i || v[i].first != v[i - 1].first) { un[640 * (size_t)c + (size_t)k] = v[i].first; ul[640 * (size_t)c + (size_t)k++] = (int)i; }
                    li[640 * (size_t)c + i] = (unsigned short)v[i].second;
                }
                if (fast) { // the places of the corners among the nodes of the cluster
                    unsigned short *lo_ = &lc[640 * (size_t)c];
                    std::fill(lo_, lo_ + 640, (unsigned short)0xffff);
                    int u = -1;
                    for (size_t i = 0; i < v.size(); i++) {
                        if (!i || v[i].first != v[i - 1].first) u++;
                        lo_[64 * (v[i].second & 15) + (v[i].second >> 4)] = (unsigned short)u;
                    }
                }
                up_[(size_t)c + 1] = k;
                cnt[(size_t)c] = (int)v.size();
            }
        });
        lap("clusters");
        std::vector<int> at0((size_t)n_clu + 1, 0);
        for (int c = 0; c < n_clu; c++) { most = std::max(most, up_[(size_t)c + 1]); up_[(size_t)c + 1] += up_[(size_t)c]; at0[(size_t)c + 1] = at0[(size_t)c] + cnt[(size_t)c]; }
        const int U = Nu = up_[(size_t)n_clu];
        lp.resize((size_t)U + 1); cp.assign((size_t)N + 1, 0); cy.resize((size_t)U); u.resize((size_t)U);
        std::vector<unsigned short> &ls = pk.ls;
        ls.resize((size_t)at0[(size_t)n_clu]);
        few(own, n_clu, [&](int a, int b) {
            for (int c = a; c < b; c++) {
                const size_t at = 640 * (size_t)c;
                const int s = up_[(size_t)c], k = up_[(size_t)c + 1] - s;
                for (int i = 0; i < k; i++) lp[(size_t)(s + i)] = at0[(size_t)c] + ul[at + (size_t)i];
                std::copy_n(un.data() + at, k, u.begin() + s);
                std::copy_n(li.data() + at, cnt[(size_t)c], ls.begin() + at0[(size_t)c]);
            }
        });
        lp[(size_t)U] = at0[(size_t)n_clu];
        for (int k = 0; k < U; k++) cp[(size_t)u[(size_t)k] + 1]++;
        for (int i = 0; i < N; i++) cp[(size_t)i + 1] += cp[(size_t)i];
        {
            std::vector<int> f(cp.begin(), cp.end() - 1);
            for (int k = 0; k < U; k++) cy[(size_t)f[(size_t)u[(size_t)k]]++] = k;
        }
        lap("lists");
    }

    void load_elements()
    {
        load(held, std::move(pk.hd));
        if (fast) {
            auto narrow = [&](Buf &b, NoInitVec<double> &v) {
                NoInitVec<float> w;
                w.resize(v.size());
                few(own, (int)(v.size() / 64), [&](int lo_, int hi_) { for (size_t i = 64 * (size_t)lo_; i < 64 * (size_t)hi_; i++) w[i] = (float)v[i]; });
                load(b, std::move(w));
            };
            load(un_, std::move(pk.u)); load(lc_, std::move(pk.lc)); narrow(geo_a, pk.ga); narrow(geo_c, pk.gc); narrow(lm, pk.mat);
        } else {
            // 20 bytes an element instead of 40. The places without an element repeat a node of the last one: their stiffness is zero
            for (int c : {n_aff - 1, n_clu - 1})
                for (int i = 0; c >= 0 && i < 640; i++) if (int *at = &pk.cn[640 * (size_t)c + (size_t)i]; *at < 0) *at = i > 0 ? at[-1] : 0;
            qpack::PatchConn16 p;
            // No team: it would spin beside the CPU's, and on Windows a thread that ends with OpenMP state damages the heap (helper.hpp)
            qpack::pack_conn16((size_t)n_clu * WG, 10, pk.cn.data(), p, false);
            load(conn, std::move(p.a)); load(geo_a, std::move(pk.ga)); load(geo_c, std::move(pk.gc)); load(lm, std::move(pk.mat));
        }
        load(uptr, std::move(pk.up_)); load(lptr, std::move(pk.lp)); load(list, std::move(pk.ls)); load(cptr, std::move(pk.cp)); load(copy, std::move(pk.cy));
        pk = Packed();
        alloc(part_km, 6 * num * (size_t)KM_COLS * (size_t)Nu);
    }

    struct { // the smoother on the host, until it is uploaded
        std::vector<int> rows;
        std::vector<unsigned> pt, ln;
        NoInitVec<int> cc;
        NoInitVec<int16_t> A, A1;
        std::vector<float> D;
    } o;
    double t_sort = 0;
    void sort_smoother()
    {
        // The rows of the CPU's smoother in another order: nodes of one color share no element and are worked on at once
        const NodeGs &gs = pre->gs;
        std::vector<std::pair<int, int>> at((size_t)N, {-1, 0}); // thread's part and row of each node
        for (size_t p = 0; p < gs.pt.size(); p++) for (size_t i = 0; i < gs.pt[p].row.size(); i++) at[(size_t)gs.pt[p].row[i]] = {(int)p, (int)i};
        double tl = now_s();
        auto lap = [&](const char *what) { if (timed) { const double now = now_s(); std::fprintf(stderr, "  gpu smoother: %s %.1f ms\n", what, 1e3 * (now - tl)); tl = now; } };
        const int nc_ = 1 + (int)*std::max_element(cl.begin(), cl.end());
        std::vector<int> count((size_t)nc_, 0);
        for (int i = 0; i < N; i++) if (at[(size_t)i].first >= 0) count[cl[(size_t)i]]++; // a node that the smoother leaves out has no row
        // Rows of like length to a slice, but near each other
        color.assign((size_t)nc_ + 1, 0);
        for (int c = 0; c < nc_; c++) color[(size_t)c + 1] = color[(size_t)c] + up(count[(size_t)c], WG);
        const int R = color[(size_t)nc_], S = R / WG;
        std::vector<int> &rows = o.rows, fill(color.begin(), color.end() - 1);
        rows.assign((size_t)R, -1);
        for (int i = 0; i < N; i++) if (at[(size_t)i].first >= 0) rows[(size_t)fill[cl[(size_t)i]]++] = i;
        std::vector<int> low((size_t)N, 0), high((size_t)N, 0);
        par(N, [&](int a, int b) {
            for (int i = a; i < b; i++) {
                if (at[(size_t)i].first < 0) continue;
                const NodeGs::Part &p = gs.pt[(size_t)at[(size_t)i].first];
                const size_t r0 = 2 * (size_t)at[(size_t)i].second;
                for (int q = p.at[r0]; q < p.at[r0 + 2]; q++) (cl[(size_t)(p.col[(size_t)q] / 24)] < cl[(size_t)i] ? low : high)[(size_t)i]++;
            }
        });
        lap("count");
        std::vector<std::pair<int, int>> piece;
        for (int c = 0; c < nc_; c++)
            for (int w = color[(size_t)c], b = w + count[(size_t)c]; w < b; w += 32 * WG) piece.push_back({w, std::min(b, w + 32 * WG)});
        par((int)piece.size(), [&](int p0, int p1) {
            for (int q = p0; q < p1; q++)
                std::sort(rows.begin() + piece[(size_t)q].first, rows.begin() + piece[(size_t)q].second, [&](int x, int y) {
                    if (low[(size_t)x] != low[(size_t)y]) return low[(size_t)x] < low[(size_t)y];
                    if (high[(size_t)x] != high[(size_t)y]) return high[(size_t)x] < high[(size_t)y];
                    return x < y;
                });
        }, 1);
        lap("sort");
        std::vector<unsigned> &pt = o.pt, &ln = o.ln;
        pt.assign(2 * (size_t)S, 0); ln.assign(2 * (size_t)S, 0);
        size_t nz = 0;
        for (int s = 0; s < S; s++)
            for (int h = 0; h < 2; h++) {
                int w = 0;
                for (int l = 0; l < WG; l++) if (const int i = rows[(size_t)(s * WG + l)]; i >= 0) w = std::max(w, (h ? high : low)[(size_t)i]);
                pt[2 * (size_t)s + (size_t)h] = (unsigned)nz;
                ln[2 * (size_t)s + (size_t)h] = (unsigned)w;
                nz += (size_t)w * WG;
            }
        if (nz > 0xffffffffull) throw ModalDevError("OpenCL: the smoother is too large");
        NoInitVec<int> &cc = o.cc;
        NoInitVec<int16_t> &A = o.A, &A1 = o.A1;
        std::vector<float> &D = o.D;
        D.assign(8 * (size_t)R, 0.0f);
        cc.resize(nz); A.resize(8 * nz); A1.resize(nz);
        par(S, [&](int s0, int s1) {
            for (int s = s0; s < s1; s++)
                for (int l = 0; l < WG; l++) {
                    const int i = rows[(size_t)(s * WG + l)];
                    int k[2] = {0, 0};
                    auto put1 = [&](int h, int c, const int16_t *a) {
                        const size_t q = pt[2 * (size_t)s + (size_t)h] + (size_t)WG * (size_t)k[h]++ + (size_t)l;
                        cc[q] = c;
                        for (int x = 0; x < 8; x++) A[8 * q + (size_t)x] = a ? a[x] : (int16_t)0;
                        A1[q] = a ? a[8] : (int16_t)0;
                    };
                    if (i >= 0) {
                        const NodeGs::Part &p = gs.pt[(size_t)at[(size_t)i].first];
                        const size_t rr = (size_t)at[(size_t)i].second;
                        for (int q = p.at[2 * rr]; q < p.at[2 * rr + 2]; q++) {
                            const int c = p.col[(size_t)q] / 24;
                            put1(cl[(size_t)c] < cl[(size_t)i] ? 0 : 1, c, &p.a[9 * (size_t)q]);
                        }
                        float *d = &D[8 * (size_t)(s * WG + l)];
                        for (int x = 0; x < 6; x++) d[x] = p.d[6 * rr + (size_t)x];
                        d[6] = p.unit[rr];
                    }
                    for (int h = 0; h < 2; h++) while (k[h] < (int)ln[2 * (size_t)s + (size_t)h]) put1(h, i < 0 ? 0 : i, nullptr);
                }
        });
        lap("fill");
    }
    void put_smoother()
    {
        load(row, std::move(o.rows)); load(sptr, std::move(o.pt)); load(slen, std::move(o.ln)); load(col, std::move(o.cc)); load(a8, std::move(o.A)); load(a1, std::move(o.A1)); load(dg, std::move(o.D));
        const int cn = cm->co.mc.n_nodes;
        std::vector<int> pp(2 * (size_t)N);
        for (int i = 0; i < N; i++) { pp[2 * (size_t)i] = cm->co.c1[(size_t)i]; pp[2 * (size_t)i + 1] = cm->co.c2[(size_t)i]; }
        std::vector<float> w((size_t)cm->co.rptr[(size_t)cn]);
        for (size_t i = 0; i < w.size(); i++) w[i] = (float)cm->co.rw[i];
        load(pars, std::move(pp)); load(rptr, cm->co.rptr); load(rcol, cm->co.rcol); load(rw, std::move(w));
        coarse_room();
    }
    void coarse_room() // the blocks of the coarse mesh, once
    {
        if (rc.m && ec.m) return;
        host_c.resize(8 * (size_t)((ld + 7) / 8) * (size_t)nc);
        if (!rc.m) alloc(rc, 4 * host_c.size());
        if (!ec.m) alloc(ec, 4 * host_c.size());
    }

    void factor(const CoarseModalData &cm_, const CoarseChol *chol) override
    {
        if (tr.on || !chol) { // the factor is about to change
            if (work.valid()) work.wait();
            drop_tree();
        }
        if (!chol || !chol->ok || !chol->is_f32 || env_num("FS_MODAL_OCL_CHOL", 1.0) == 0.0) return;
        work = std::async(std::launch::async, [this, &cm_, chol, before = std::move(work)]() mutable {
            struct End { std::future<void> &f; ~End() { if (f.valid()) f.wait(); } } end{before};
            bool built = false;
            try { put_tree(cm_, chol->L32.fronts(), [&] { if (before.valid()) before.get(); built = true; }); }
            catch (const ModalDevError &e) { // the coarse solve stays on the CPU, the rest goes on; not without the build
                if (!built) throw;
                drop_tree();
                if (verbose) std::fprintf(stderr, "  modal: the coarse solve stays on the CPU: %s\n", e.what());
            }
        });
    }
    bool coarse_solve(const CoarseModalData &cm_, const Eigen::MatrixXd &B, Eigen::MatrixXd &E, bool wait) override
    {
        const int k = (int)B.cols(), ng = (k + 7) / 8;
        if (!work.valid() || k > up(ld, 8) || (!wait && work.wait_for(std::chrono::seconds(0)) != std::future_status::ready)) return false;
        work.wait(); // from here on the queue is ours; what went wrong comes out of ready()
        if (!tr.on) return false;
        try {
            cm = &cm_;
            nc = cm->co.mc.nq();
            coarse_room();
            put_coarse(B, k, 0, ng, rc);
            for (int g0 = 0; g0 < ng; g0 += 2) tree_solve(k, g0);
            read(ec, host_c.data(), 4 * in_groups(k, 0, ng));
        } catch (const ModalDevError &e) { // the CPU solves; the queue may still read host_c
            clFinish(g.q);
            if (verbose) std::fprintf(stderr, "  modal: a coarse solve goes back to the CPU: %s\n", e.what());
            return false;
        }
        E.resize(nc, k);
        from_host_c(E, 0, k, k);
        return true;
    }
    void drop_tree()
    {
        tr.on = false;
        if (g.q) clFinish(g.q);
        for (Buf *b : {&tr.piece, &tr.F, &tr.gptr, &tr.gidx, &tr.perm, &tr.S, &tr.L, &tr.C, &tr.T, &tr.U, &tr.back, &tr.at}) {
            Buf old;
            b->swap(old);
            total -= old.bytes;
        }
    }

    template <class Wait> void put_tree(const CoarseModalData &cm_, const SpChol<float>::Fronts &f, const Wait &device)
    {
        if (f.slab != CHOL_SLAB) return device();
        double tl = now_s();
        auto lap = [&](const char *what) { if (timed) { const double now = now_s(); std::fprintf(stderr, "  gpu tree: %s %.1f ms\n", what, 1e3 * (now - tl)); tl = now; } };
        const int P = TREE_PANEL, np = f.np;
        auto width = [&](int s) { return f.first[s + 1] - f.first[s]; };
        auto height = [&](int s) { return (int)(f.rp[s + 1] - f.rp[s]); };
        std::vector<int> c((size_t)np + 1, 0), st((size_t)np, 0), p0((size_t)np + 1, 0);
        std::vector<Tree::Panel> F;
        size_t ns_ = 0;
        int most_ = 0;
        for (int s = 0; s < np; s++) {
            const int w = width(s), h = height(s), q = (w + P - 1) / P;
            c[(size_t)s + 1] = c[(size_t)s] + h;
            p0[(size_t)s + 1] = p0[(size_t)s] + q;
            for (int a = 0; a < w; a += P) {
                const int k = std::min(P, w - a);
                F.push_back({(cl_uint)c[(size_t)s], (cl_uint)f.first[s], (cl_uint)w, (cl_uint)h, (cl_uint)f.xp[s], (cl_uint)f.ld[s], (cl_uint)a, (cl_uint)k, (cl_uint)ns_, {0, 0, 0}});
                ns_ += (size_t)k * (size_t)k;
            }
            most_ = std::max(most_, st[(size_t)s] + q);
            if (f.par[s] >= 0) st[(size_t)f.par[s]] = std::max(st[(size_t)f.par[s]], st[(size_t)s] + q);
        }
        const int H = c[(size_t)np];
        if (f.nx > 0xffffffffull || ns_ > 0xffffffffull) return device();
        // Which rows of the fronts below add to a row, and where a row below a front has its solution
        std::vector<int> gp((size_t)H + 1, 0), gi, back((size_t)H, -1), of((size_t)f.n);
        for (int s = 0; s < np; s++) for (int j = f.first[s]; j < f.first[s + 1]; j++) of[(size_t)j] = c[(size_t)s] + j - f.first[s];
        auto kids = [&](auto &&go_) {
            for (int s = 0; s < np; s++) {
                if (f.par[s] < 0) continue;
                const int w = width(s), m = height(s) - w, to = c[(size_t)f.par[s]];
                const int *rel = f.rel + (f.rp[s] - f.first[s]);
                for (int i = 0; i < m; i++) go_(to + rel[i], c[(size_t)s] + w + i);
            }
        };
        kids([&](int to, int) { gp[(size_t)to + 1]++; });
        for (int i = 0; i < H; i++) gp[(size_t)i + 1] += gp[(size_t)i];
        gi.resize((size_t)gp[(size_t)H]);
        { std::vector<int> fl(gp.begin(), gp.end() - 1); kids([&](int to, int from_) { gi[(size_t)fl[(size_t)to]++] = from_; }); }
        for (int s = 0; s < np; s++) for (int i = width(s); i < height(s); i++) back[(size_t)(c[(size_t)s] + i)] = of[(size_t)f.rows[f.rp[s] + i]];
        std::vector<int> pm((size_t)f.n), at((size_t)f.n);
        for (int j = 0; j < f.n; j++) { const int q = f.perm[j]; const bool h = cm_.fixed_c[(size_t)q]; pm[(size_t)j] = h ? -1 : q; at[(size_t)q] = h ? -1 : of[(size_t)j]; }
        // Pieces of 64 rows, step by step
        std::vector<std::vector<std::pair<int, int>>> todo((size_t)most_);
        for (int s = 0; s < np; s++) for (int q = p0[(size_t)s]; q < p0[(size_t)s + 1]; q++) todo[(size_t)(st[(size_t)s] + q - p0[(size_t)s])].push_back({s, q});
        std::vector<cl_uint4> pc;
        tr.steps.assign((size_t)most_, {});
        int slots = 0;
        for (int t_ = 0; t_ < most_; t_++)
            for (int w = 0; w < 7; w++) {
                tr.steps[(size_t)t_][2 * (size_t)w] = (int)pc.size();
                int slot = 0;
                for (const auto &sq : todo[(size_t)t_]) {
                    const int q = sq.second;
                    const Tree::Panel &p = F[(size_t)q];
                    const int e = (int)(p.a + p.k), h = (int)p.h;
                    auto add = [&](int lo, int y, int z) { cl_uint4 x; x.s[0] = (cl_uint)q; x.s[1] = (cl_uint)lo; x.s[2] = (cl_uint)y; x.s[3] = (cl_uint)z; pc.push_back(x); };
                    auto cut = [&](int lo, int hi) { for (; lo < hi; lo += WG) add(lo, 0, 0); };
                    const int parts = (h - e + TREE_ROWS - 1) / TREE_ROWS;
                    if (w == 0 && p.a == 0) cut(0, h);
                    if (w == 1 || w == 6) cut(0, (int)p.k);
                    if (w == 2) cut(e, h);
                    if (w == 3 && e == (int)p.w) cut((int)p.w, h);
                    if (w == 4) for (int lo = 0; lo < (int)p.k; lo += WG) for (int y = 0; y < parts; y++) add(lo, e + y * TREE_ROWS, parts > 1 ? ++slot : 0);
                    if (w == 5 && parts > 1) for (int lo = 0; lo < (int)p.k; lo += WG, slot += parts) add(lo, slot, parts);
                }
                slots = std::max(slots, slot);
                tr.steps[(size_t)t_][2 * (size_t)w + 1] = (int)pc.size() - tr.steps[(size_t)t_][2 * (size_t)w];
            }
        lap("lists");
        NoInitVec<float> S;
        S.resize(ns_);
        std::atomic<int> next{0};
        few(own, own, [&](int, int) {
            Eigen::MatrixXf A, X_;
            for (int q; (q = next.fetch_add(1)) < (int)F.size();) {
                const Tree::Panel &p = F[(size_t)q];
                const CholSlabs sl{f.slab, (std::ptrdiff_t)p.l0};
                const int k = (int)p.k;
                A.setZero(k, k);
                for (int j = 0; j < k; j++) {
                    const float *x = f.x + p.x + sl.at((int)p.a + j) + p.a;
                    A(j, j) = 1.0f / x[j];
                    for (int i = j + 1; i < k; i++) A(i, j) = x[i];
                }
                X_.setIdentity(k, k);
                A.triangularView<Eigen::Lower>().solveInPlace(X_);
                float *o = S.data() + p.s;
                for (int j = 0; j < k; j++) for (int i = j; i < k; i++) o[(size_t)j * (size_t)k + (size_t)i] = o[(size_t)i * (size_t)k + (size_t)j] = X_(i, j);
            }
        });
        lap("inverse");
        device(); // the build is over: the memory that is left is known
        lap("device");
        if (tr.C.m) drop_tree();
        const double u_bytes = 64.0 * 64 * slots;
        if (4.0 * (double)f.nx > most_buf || u_bytes > most_buf || 4.0 * (double)(f.nx + ns_) + 140.0 * H + u_bytes > room_mem) return;
        if (timed) std::fprintf(stderr, "  gpu tree: %d fronts, %zu panels, %d steps, %zu pieces, %d rows, L %.0f MB, S %.0f MB\n", np, F.size(), most_, pc.size(), H, f.nx / 262144.0, ns_ / 262144.0);
        load(tr.piece, std::move(pc)); load(tr.F, std::move(F)); load(tr.gptr, std::move(gp)); load(tr.gidx, std::move(gi)); load(tr.perm, std::move(pm));
        load(tr.S, std::move(S)); load(tr.back, std::move(back)); load(tr.at, std::move(at));
        alloc(tr.C, 64 * (size_t)H); alloc(tr.T, 64 * (size_t)H); alloc(tr.U, 64 * 64 * (size_t)slots);
        alloc(tr.L, 4 * f.nx, f.x);
        tr.sum.make(g.tree, "t_sum"); tr.inv.make(g.tree, "t_inv"); tr.down.make(g.tree, "t_down"); tr.get.make(g.tree, "t_get");
        tr.up.make(g.tree, "t_up"); tr.red.make(g.tree, "t_red"); tr.inv_t.make(g.tree, "t_inv_t"); tr.out.make(g.tree, "t_out");
        ck(clFlush(g.q), "clFlush");
        done();
        lap("upload");
        tr.on = true;
    }
    // ec = (coarse matrix)^-1 rc for the groups g0 and g0 + 1 of k columns
    void tree_solve(int k, int g0)
    {
        const int v0 = four(k, g0) ? 4 : 8, g1 = g0 + 1, v1 = 8 * g1 >= k ? 0 : four(k, g1) ? 4 : 8;
        const int a0 = (int)at_group(g0), a1_ = v1 ? (int)at_group(g1) : 0;
        for (size_t i = 0; i < tr.steps.size(); i++) {
            const auto &s = tr.steps[i];
            run(tr.sum, (size_t)s[1] * WG, tr.piece, tr.F, tr.gptr, tr.gidx, tr.perm, rc, tr.C, s[0], a0, v0, a1_, v1);
            run(tr.inv, (size_t)s[3] * WG, tr.piece, tr.F, tr.S, tr.C, tr.T, s[2]);
            run(tr.down, (size_t)s[5] * WG, tr.piece, tr.F, tr.L, tr.C, tr.T, s[4]);
        }
        for (size_t i = tr.steps.size(); i-- > 0;) {
            const auto &s = tr.steps[i];
            run(tr.get, (size_t)s[7] * WG, tr.piece, tr.F, tr.back, tr.C, s[6]);
            run(tr.up, (size_t)s[9] * WG, tr.piece, tr.F, tr.L, tr.C, tr.T, tr.U, s[8]);
            run(tr.red, (size_t)s[11] * WG, tr.piece, tr.F, tr.T, tr.U, s[10]);
            run(tr.inv_t, (size_t)s[13] * WG, tr.piece, tr.F, tr.S, tr.C, tr.T, s[12]);
        }
        run(tr.out, (size_t)nc, tr.at, tr.C, ec, nc, a0, v0, a1_, v1);
    }

    // ---------------------------------------------------------------- blocks
    std::string name() const override { return g.name; }
    int cols(Block b) const override { return nx[b]; }
    void set_cols(Block b, int k) override { nx[b] = k; }

    void put(Block b, const AlignedMat &A) override
    {
        const int k = (int)A.cols();
        if (k > ld) throw ModalDevError("OpenCL: a block is too wide");
        nx[b] = k;
        if (!k) return;
        if (fast && b != X) send<float>(b, A); else send<double>(b, A);
        if (b == X) new_x();
    }
    template <class T> void send(Block b, const AlignedMat &A)
    {
        const int k = nx[b];
        NoInitVec<T> s;
        s.resize((size_t)n * (size_t)ld);
        par(n, [&](int lo, int hi) {
            for (int a = lo; a < hi; a += 512) {
                const int e = std::min(hi, a + 512);
                for (int c = 0; c < ld; c++) { const double *x = c < k ? A.col_ptr(c) : nullptr; for (int i = a; i < e; i++) s[(size_t)i * (size_t)ld + (size_t)c] = x ? (T)x[i] : (T)0; }
            }
        });
        write(bl[b], s.data(), sizeof(T) * s.size());
    }

    void get(Block b, AlignedMat &A) override
    {
        A.resize(n, nx[b]);
        if (!nx[b]) return;
        if (b == X && x_read) {
            x_wait();
            spread(x_host.data(), nx[b], A);
            NoInitVec<double>().swap(x_host);
            return;
        }
        if (fast && b != X) fetch<float>(b, A); else fetch<double>(b, A);
    }
    void get_soon(bool want) override
    {
        x_wait();
        if (!want) return;
        x_host.resize((size_t)n * (size_t)ld);
        ck(clEnqueueReadBuffer(g.q, bl[X].m, CL_FALSE, 0, 8 * x_host.size(), x_host.data(), 0, nullptr, &x_read), "clEnqueueReadBuffer");
        ck(clFlush(g.q), "clFlush");
    }
    void x_wait()
    {
        if (!x_read) return;
        const cl_int r = clWaitForEvents(1, &x_read);
        clReleaseEvent(x_read);
        x_read = nullptr;
        ck(r, "clWaitForEvents");
    }
    template <class T> void fetch(Block b, AlignedMat &A)
    {
        NoInitVec<T> s;
        s.resize((size_t)n * (size_t)ld);
        read(bl[b], s.data(), sizeof(T) * s.size());
        spread(s.data(), nx[b], A);
    }
    template <class T> void spread(const T *s, int k, AlignedMat &A)
    {
        par(n, [&](int lo, int hi) {
            for (int a = lo; a < hi; a += 512) {
                const int e = std::min(hi, a + 512);
                for (int c = 0; c < k; c++) { double *x = A.col_ptr(c); for (int i = a; i < e; i++) x[i] = (double)s[(size_t)i * (size_t)ld + (size_t)c]; }
            }
        });
    }
    void new_x() { if (fast) run(k_narrow, (size_t)n * (size_t)ld, bl[X], xh, n * ld); }
    const Buf &seen(Block b) const { return fast && b == X ? xh : bl[b]; } // as the products read it

    bool attach_preload(const Vec &u, const std::vector<double> &T) override
    {
        try {
            g.need_loaded();
            const std::string f = fast ? "km_elems_f" : "km_elems";
            k_aff.make(g.loaded[0], f.c_str()); k_cur.make(g.loaded[1], f.c_str());
            load(ub, std::vector<double>(u.begin(), u.begin() + n));
            spins = !T.empty();
            auto put = [&](auto zero) {
                std::vector<decltype(zero)> s(spins ? 6 * order.size() : 16, zero);
                for (size_t i = 0; spins && i < order.size(); i++) {
                    const int e = order[i];
                    const double rho = e < 0 ? 0.0 : fine.m.elem_rho(e); // the mass forces have it already
                    for (size_t k = 0; rho > 0.0 && k < 6; k++) s[(i / WG * 6 + k) * WG + i % WG] = (decltype(zero))(T[6 * (size_t)e + k] / rho);
                }
                load(soft, std::move(s));
            };
            if (fast) put(0.0f); else put(0.0);
            finish();
            keep.clear();
            loaded = true;
        } catch (const ModalDevError &e) {
            clFinish(g.q); // nothing reads the host's memory any more
            std::fprintf(stderr, "modal: no preload on the device: %s\n", e.what());
            return false;
        }
        if (verbose) std::fprintf(stderr, "  modal: the device has the stiffness under the preload, %s%s\n", fast ? "float32" : "float64", spins ? ", with spin softening" : "");
        return true;
    }

    void apply_km(Block v) override
    {
        auto elems = [&](Ker &k, int clusters, const auto &...a) {
            if (loaded) run(k, (size_t)clusters * WG, a..., ub, soft, spins);
            else run(k, (size_t)clusters * WG, a...);
        };
        const int k = nx[v];
        nx[K] = nx[M] = k;
        const Local fl{num * 60 * WG}, lv{4 * 6 * (size_t)std::max(1, most)};
        for (int c0 = 0; c0 < k; c0 += KM_COLS) {
            const int w = std::min(KM_COLS, k - c0);
            if (fast) {
                const int two = v == X;
                if (two) run(k_colx, (size_t)n * (size_t)w, bl[v], v1, v2, n, ld, c0, w);
                else run(k_col, (size_t)n * (size_t)w, bl[v], v1, n, ld, c0, w);
                elems(k_aff, n_aff, v1, v2, two, un_, lc_, geo_a, lm, uptr, lptr, list, part_km, 0, n, Nu, w, fl, lv);
                elems(k_cur, n_clu - n_aff, v1, v2, two, un_, lc_, geo_c, lm, uptr, lptr, list, part_km, n_aff, n, Nu, w, fl, lv);
                run(k_nodes, (size_t)N * (size_t)w, part_km, cptr, copy, held, bl[K], bl[M], N, ld, c0, w, Nu);
            } else {
                elems(k_aff, n_aff, bl[v], conn, geo_a, lm, uptr, lptr, list, part_km, 0, ld, c0, w, fl);
                elems(k_cur, n_clu - n_aff, bl[v], conn, geo_c, lm, uptr, lptr, list, part_km, n_aff, ld, c0, w, fl);
                run(k_nodes, (size_t)N * (size_t)w, part_km, cptr, copy, held, bl[K], bl[M], N, ld, c0, w);
            }
        }
        done();
    }

    // ---------------------------------------------------------------- products
    struct Pair { Block a, b; bool sym; };
    void grams(const std::vector<Pair> &ps, std::vector<Eigen::MatrixXd> &G)
    {
        std::vector<int> tl;
        std::vector<int> first;
        for (const Pair &p : ps) {
            first.push_back((int)tl.size() / 2);
            for (int i = 0; i < nx[p.a]; i += 4) for (int j = p.sym ? i : 0; j < nx[p.b]; j += 4) { tl.push_back(i); tl.push_back(j); }
        }
        first.push_back((int)tl.size() / 2);
        write(tiles, tl.data(), 4 * tl.size());
        for (size_t i = 0; i < ps.size(); i++) {
            const int nt = first[i + 1] - first[i];
            if (!nt) continue;
            run(k_gram, (size_t)ns * (size_t)nt, seen(ps[i].a), seen(ps[i].b), tiles, part, n, ld, strip, nt, first[i], ns * nt);
            run(k_reduce, 16 * (size_t)nt, part, red, 16 * nt, ns, 16 * first[i]);
        }
        std::vector<double> v(8 * tl.size());
        read(red, v.data(), 8 * v.size());
        G.resize(ps.size());
        for (size_t i = 0; i < ps.size(); i++) {
            const int na = nx[ps[i].a], nb = nx[ps[i].b];
            G[i].resize(na, nb);
            for (int q = first[i]; q < first[i + 1]; q++)
                for (int c = 0; c < 4; c++)
                    for (int a = 0; a < 4; a++) {
                        const int x = tl[2 * (size_t)q] + a, y = tl[2 * (size_t)q + 1] + c;
                        if (x >= na || y >= nb) continue;
                        G[i](x, y) = v[16 * (size_t)q + (size_t)(4 * c + a)];
                        if (ps[i].sym) G[i](y, x) = G[i](x, y);
                    }
        }
    }
    void gram(Block a, Block b, Eigen::MatrixXd &G) override
    {
        std::vector<Eigen::MatrixXd> g1;
        grams({{a, b, false}}, g1);
        G = g1[0];
    }
    void w_gram(const int *pcols, int np, Eigen::MatrixXd &A, Eigen::MatrixXd &C, Eigen::MatrixXd &G) override
    {
        const int x = nx[X], w = nx[W];
        std::vector<Pair> ps = {{X, K, false}, {X, M, false}, {W, K, true}, {W, M, true}};
        if (np > 0) { ps.push_back({P, K, false}); ps.push_back({P, M, false}); }
        std::vector<Eigen::MatrixXd> v;
        if (w > 0) grams(ps, v);
        else v.assign(6, Eigen::MatrixXd(std::max(x, nx[P]), 0));
        A.resize(x + np, 2 * w);
        A.topLeftCorner(x, w) = v[0].topRows(x);
        A.topRightCorner(x, w) = v[1].topRows(x);
        for (int j = 0; j < np; j++) { A.block(x + j, 0, 1, w) = v[4].row(pcols[j]); A.block(x + j, w, 1, w) = v[5].row(pcols[j]); }
        if (w > 0) { C = v[2]; G = v[3]; } else { C.resize(0, 0); G.resize(0, 0); }
    }
    void norms(const Eigen::VectorXd &lam, double *k2, double *m2, double *r2) override
    {
        const int k = nx[X];
        write(vals, lam.data(), 8 * (size_t)k);
        run(k_norms, (size_t)ns * (size_t)k, bl[K], bl[M], vals, part, n, ld, strip, k, ns * k);
        run(k_reduce, 3 * (size_t)k, part, red, 3 * k, ns, 0);
        std::vector<double> v(3 * (size_t)k);
        read(red, v.data(), 8 * v.size());
        for (int c = 0; c < k; c++) { k2[c] = v[3 * (size_t)c]; m2[c] = v[3 * (size_t)c + 1]; r2[c] = v[3 * (size_t)c + 2]; }
    }
    void w_norms(std::vector<double> &nrm2)
    {
        const int k = nx[W];
        nrm2.assign((size_t)k, 0.0);
        run(k_norm1, (size_t)ns * (size_t)k, bl[W], part, n, ld, strip, k, ns * k);
        run(k_reduce, (size_t)k, part, red, k, ns, 0);
        read(red, nrm2.data(), 8 * (size_t)k);
    }

    // ---------------------------------------------------------------- linear combinations
    // The coefficients of up to three blocks below each other, rows of `lc`; pick: the rows of c belong to these columns of a block of `full`
    static void lay(std::vector<double> &o, const Eigen::MatrixXd *c, int full, int lc, const int *pick = nullptr)
    {
        const size_t at = o.size();
        o.resize(at + (size_t)full * (size_t)lc, 0.0);
        if (c) for (int i = 0; i < (int)c->rows(); i++) for (int j = 0; j < (int)c->cols(); j++) o[at + (size_t)(pick ? pick[i] : i) * (size_t)lc + (size_t)j] = (*c)(i, j);
    }

    // Returns at once: what the GPU still does before it need not end first
    void write_soon(Buf &b, const void *p, size_t bytes)
    {
        if (!bytes) return;
        auto v = std::make_shared<std::vector<char>>((const char *)p, (const char *)p + bytes);
        keep.push_back(v);
        ck(clEnqueueWriteBuffer(g.q, b.m, CL_FALSE, 0, bytes, v->data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }
    void coef(Buf &b, const std::vector<double> &c) // as wide as the blocks they are for
    {
        if (!fast) { write_soon(b, c.data(), 8 * c.size()); return; }
        const std::vector<float> f(c.begin(), c.end());
        write_soon(b, f.data(), 4 * f.size());
    }

    int svqb_rr(Eigen::VectorXd &lam) override
    {
        // The short way of svqb_rr_fused()
        const int m = nx[X];
        std::vector<Eigen::MatrixXd> v;
        grams({{X, M, true}, {X, K, true}}, v);
        const Eigen::MatrixXd &G = v[0], &H0 = v[1];
        const double drop = 1e-10;
        const double dmax = G.diagonal().maxCoeff();
        std::vector<int> alive;
        if (dmax > 0.0) for (int i = 0; i < m; i++) if (G(i, i) > drop * dmax) alive.push_back(i);
        if (alive.empty()) return -1;
        const int ma = (int)alive.size();
        Eigen::VectorXd is(ma);
        Eigen::MatrixXd Gs(ma, ma);
        for (int i = 0; i < ma; i++) is(i) = 1.0 / std::sqrt(G(alive[(size_t)i], alive[(size_t)i]));
        for (int i = 0; i < ma; i++) for (int j = 0; j < ma; j++) Gs(i, j) = G(alive[(size_t)i], alive[(size_t)j]) * is(i) * is(j);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Gs);
        if (es.info() != Eigen::Success) return -1;
        const auto &ev = es.eigenvalues();
        const double emax = ev.maxCoeff();
        int keep = 0;
        double least = emax;
        for (int i = 0; i < ma; i++) if (ev(i) > drop * emax) { keep++; least = std::min(least, ev(i)); }
        if (!keep || !(least >= 1e-4 * emax)) return -1;
        Eigen::MatrixXd T = Eigen::MatrixXd::Zero(m, keep);
        int c = 0;
        for (int i = 0; i < ma; i++) {
            if (!(ev(i) > drop * emax)) continue;
            for (int q = 0; q < ma; q++) T(alive[(size_t)q], c) = is(q) * es.eigenvectors()(q, i) / std::sqrt(ev(i));
            c++;
        }
        Eigen::MatrixXd H = T.transpose() * (H0 * T);
        H = 0.5 * (H + H.transpose()).eval();
        es.compute(H);
        if (es.info() != Eigen::Success) return -1;
        const Eigen::MatrixXd Q = T * es.eigenvectors();
        lam = es.eigenvalues();
        const int lc = up(keep, 4);
        std::vector<double> co;
        lay(co, &Q, m, lc);
        coef(co1, co);
        if (fast) {
            write(co2, co.data(), 8 * co.size());
            run(k_linx, (size_t)n * (size_t)(lc / 4), xn, bl[X], bl[X], bl[X], co2, n, ld, lc, m, 0, 0, 0);
            bl[X].swap(xn);
            nx[X] = keep;
            new_x();
        }
        for (Block b : {X, K, M}) { // W is free here
            if (fast && b == X) continue;
            run(k_lin, (size_t)n * (size_t)(lc / 4), bl[W], bl[b], bl[b], bl[b], co1, n, ld, lc, m, 0, 0, 0);
            bl[b].swap(bl[W]);
            nx[b] = keep;
        }
        nx[W] = 0;
        done();
        return keep;
    }

    void w_add_x(const Eigen::MatrixXd &C, std::vector<double> &nrm2) override
    {
        const int lc = up(nx[W], 4);
        std::vector<double> co;
        lay(co, &C, nx[X], lc);
        coef(co1, co);
        run(k_lin, (size_t)n * (size_t)(lc / 4), bl[W], seen(X), seen(X), seen(X), co1, n, ld, lc, nx[X], 0, 0, 1);
        w_norms(nrm2);
    }

    void compact_w(const std::vector<int> &src, const std::vector<double> &sc) override
    {
        std::vector<double> s(sc);
        for (double &x : s) if (x == 0.0) x = 1.0;
        const int k = (int)src.size();
        write(ints, src.data(), 4 * src.size());
        write(vals, s.data(), 8 * s.size());
        run(k_pick, (size_t)n * (size_t)k, bl[K], bl[W], ints, vals, n, ld, k); // K X has done its work
        bl[W].swap(bl[K]);
        nx[W] = k;
    }

    void update(const Eigen::MatrixXd &CX, const Eigen::MatrixXd *CXw, const Eigen::MatrixXd *CPw, const Eigen::MatrixXd *CXp, const Eigen::MatrixXd *CPp,
                const Eigen::MatrixXd *CPx, const int *pcols, int np, int n_new_p, const int *p_of, const double *p_scale) override
    {
        const int x = nx[X], w = nx[W], p = np > 0 ? nx[P] : 0, lx = up((int)CX.cols(), 4);
        std::vector<double> co;
        lay(co, &CX, x, lx);
        lay(co, CXw, w, lx);
        lay(co, CXp, p, lx, pcols);
        std::vector<int> fr((size_t)lx, n_new_p > 0 ? 0 : -1); // the spare columns: nothing to do
        std::vector<double> sc((size_t)lx, 0.0);
        for (int c = 0; c < (int)CX.cols(); c++) {
            fr[(size_t)c] = p_of && n_new_p > 0 ? p_of[c] : -1;
            if (fr[(size_t)c] >= 0) {
                sc[(size_t)c] = p_scale[c];
                for (int i = x; i < x + w + p; i++) co[(size_t)i * (size_t)lx + (size_t)c] = 0.0;
            }
        }
        coef(co2, co);
        if (fast) write_soon(co3, co.data(), 8 * (size_t)x * (size_t)lx);
        write_soon(from, fr.data(), 4 * fr.size());
        coef(scale, sc);
        if (n_new_p > 0) {
            const int lp = up(n_new_p, 4);
            co.clear();
            lay(co, CPw, w, lp);
            lay(co, CPp, p, lp, pcols);
            lay(co, CPx, CPx ? x : 0, lp);
            coef(co1, co);
            run(k_lin, (size_t)n * (size_t)(lp / 4), bl[K], bl[W], bl[P], seen(X), co1, n, ld, lp, w, p, CPx ? x : 0, 0);
        }
        if (fast) run(k_newx, (size_t)n * (size_t)(lx / 4), xn, xm, bl[X], xh, bl[K], bl[W], bl[P], co3, co2, from, scale, n, ld, lx, x, w, p);
        else run(k_newx, (size_t)n * (size_t)(lx / 4), bl[M], bl[X], bl[K], bl[W], bl[P], co2, from, scale, n, ld, lx, x, w, p);
        bl[X].swap(fast ? xn : bl[M]);
        xh.swap(xm);
        bl[P].swap(bl[K]);
        nx[X] = (int)CX.cols();
        nx[P] = n_new_p;
        nx[W] = 0;
        done();
    }

    void lanes(const Block *b, const int *c, float *out) override
    {
        cl_int8 which, at;
        for (int v = 0; v < 8; v++) { which.s[v] = c[v] < 0 ? -1 : b[v] == W ? 1 : 0; at.s[v] = std::max(0, c[v]); }
        run(k_lanes, (size_t)n, seen(X), bl[W], lan, which, at, n, ld);
        cl_event e = nullptr;
        ck(clEnqueueReadBuffer(g.q, lan.m, CL_FALSE, 0, 32 * (size_t)n, out, 0, nullptr, &e), "clEnqueueReadBuffer");
        lan_read.push_back(e);
        ck(clFlush(g.q), "clFlush");
    }
    void lanes_there() override
    {
        if (lan_read.empty()) return;
        clFlush(g.q); // what came after the lanes goes on
        const cl_int r = clWaitForEvents((cl_uint)lan_read.size(), lan_read.data());
        for (cl_event e : lan_read) clReleaseEvent(e);
        lan_read.clear();
        ck(r, "clWaitForEvents");
    }

    template <class... A> void sweep(Ker &k, bool back, const A &...a) // the last argument is the first row of the color
    {
        const int nc_ = (int)color.size() - 1;
        cl_uint i = 0;
        (arg(k.k, i++, a), ...);
        for (int q = 0; q < nc_; q++) {
            const int c = back ? nc_ - 1 - q : q;
            arg(k.k, i - 1, color[(size_t)c]);
            go(k, (size_t)(color[(size_t)c + 1] - color[(size_t)c]));
        }
    }

    // ---------------------------------------------------------------- the first block
    void settle_group(int i, bool four)
    {
        Smooth &s = sm[four];
        Buf &zi = *z[(size_t)i];
        sweep(s.sfwd, false, row, sptr, slen, col, a8, a1, dg, zi, pars, t, 0);
        sweep(s.sbwd, true, row, sptr, slen, col, a8, a1, dg, zi, pars, t, 0);
    }
    void start(const Eigen::MatrixXd &Xc, bool with_settle) override
    {
        const int k = (int)Xc.cols();
        if (k > ld) throw ModalDevError("OpenCL: a block is too wide");
        put_coarse(Xc, k, 0, (k + 7) / 8, ec);
        for (int i = 0; 8 * i < k; i++) {
            const bool f = four(k, i);
            Smooth &s = sm[f];
            const cl_uint zero = 0;
            ck(clEnqueueFillBuffer(g.q, z[(size_t)i]->m, &zero, sizeof zero, 0, z[(size_t)i]->bytes / 4 * 4, 0, nullptr, nullptr), "clEnqueueFillBuffer");
            run(s.up, (size_t)N, pars, held, ec, *z[(size_t)i], N, (f ? 2 : 1) * i * nc);
            if (with_settle) settle_group(i, f);
            run(s.all, (size_t)n, *z[(size_t)i], bl[X], n, ld, 8 * i, k);
        }
        nx[X] = k;
        new_x();
        done();
    }
    void settle(const std::vector<int> &still) override
    {
        const int k = nx[X];
        std::vector<int> no((size_t)ld, 0);
        for (int c : still) no[(size_t)c] = 1;
        write(ints, no.data(), 4 * no.size());
        for (int i = 0; 8 * i < k; i++) {
            const bool f = four(k, i);
            Smooth &s = sm[f];
            run(s.in, (size_t)n, bl[X], *z[(size_t)i], n, ld, 8 * i);
            settle_group(i, f);
            run(s.mid, (size_t)n, *z[(size_t)i], bl[X], pars, ints, n, ld, 8 * i, k);
        }
        new_x();
        done();
    }

    // ---------------------------------------------------------------- preconditioner
    static bool four(int k, int i) { return k - 8 * i <= 4; } // the last group of k columns: four will do
    // Groups g0 to g1 of k columns in host_c: where they start and how many numbers they are
    size_t at_group(int g0) const { return 8 * (size_t)g0 * (size_t)nc; }
    size_t in_groups(int k, int g0, int g1) const { return width(std::min(k, 8 * g1)) * (size_t)nc - at_group(g0); }
    // Columns j0 to j1 of k in host_c
    void from_host_c(Eigen::MatrixXd &E, int j0, int j1, int k)
    {
        const char *fc = cm->fixed_c.data();
        par(nc, [&](int from_, int to) {
            for (int lo = from_; lo < to; lo += 256)
                for (int j = j0, hi = std::min(to, lo + 256); j < j1; j++) {
                    const int v = four(k, j / 8) ? 4 : 8;
                    const float *a = host_c.data() + at_group(j / 8) + (size_t)(j % 8);
                    double *o = E.col(j).data();
                    for (int i = lo; i < hi; i++) o[i] = fc[i] ? 0.0 : (double)a[(size_t)i * (size_t)v];
                }
        });
    }
    // The motions E of the coarse mesh go to the GPU, columns 8 g0 to 8 g1. host_c stays in use until the queue is done with it
    void put_coarse(const Eigen::MatrixXd &E, int k, int g0, int g1, Buf &to_)
    {
        const char *fc = cm->fixed_c.data();
        const int j1 = up(std::min(k, 8 * g1), 4);
        par(nc, [&](int from_, int to) {
            for (int lo = from_; lo < to; lo += 256) // both sides of a piece fit in the cache
                for (int j = 8 * g0, hi = std::min(to, lo + 256); j < j1; j++) {
                    const int v = four(k, j / 8) ? 4 : 8;
                    float *a = host_c.data() + at_group(j / 8) + (size_t)(j % 8);
                    const double *o = j < k ? E.col(j).data() : nullptr;
                    for (int i = lo; i < hi; i++) a[(size_t)i * (size_t)v] = !o || fc[i] ? 0.0f : (float)o[i];
                }
        });
        ck(clEnqueueWriteBuffer(g.q, to_.m, CL_FALSE, 4 * at_group(g0), 4 * in_groups(k, g0, g1), host_c.data() + at_group(g0), 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }

    // The coarse mesh is solved with its factor on the GPU; where that does not fit, on the CPU, sixteen columns at a time as its factor
    // likes them best, while the GPU smooths the others
    void precond(const int *act, const double *lam, int k, std::vector<double> &nrm2) override
    {
        const int ng = (k + 7) / 8, cn = cm->co.mc.n_nodes, some = tr.on ? 2 : std::max(1, (int)env_num("FS_MODAL_OCL_GROUPS", 2));
        std::vector<double> ev((size_t)k);
        for (int j = 0; j < k; j++) ev[(size_t)j] = lam[act[j]];
        write(ints, act, 4 * (size_t)k);
        write(vals, ev.data(), 8 * (size_t)k);
        double t0 = 0, t1 = 0;
        ModalProf *pf = timed ? pre->prof : nullptr;
        auto lap = [&](double ModalProf::*what) { if (pf) { done(); t1 = now_s(); if (what) pf->*what += t1 - t0; t0 = t1; } };
        lap(nullptr);
        struct Events { // of the copies to the host
            std::vector<cl_event> e;
            ~Events() { for (cl_event x : e) if (x) { clWaitForEvents(1, &x); clReleaseEvent(x); } }
        } got;
        for (int g0 = 0; g0 < ng; g0 += some) {
            const int g1 = std::min(ng, g0 + some);
            for (int i = g0; i < g1; i++) {
                Smooth &s = sm[four(k, i)];
                Buf &zi = *z[(size_t)i], &ri = *r[(size_t)i];
                run(s.pack, (size_t)n, bl[K], bl[M], ri, ints, vals, n, ld, 8 * i, k);
                sweep(s.fwd, false, row, sptr, slen, col, a8, a1, dg, zi, ri, 0);
                lap(&ModalProf::pre_smooth);
                run(s.res, (size_t)color.back(), row, sptr, slen, col, a8, a1, dg, zi, t);
                lap(&ModalProf::pre_res);
                run(s.down, (size_t)cn, rptr, rcol, rw, t, rc, cn, (four(k, i) ? 2 : 1) * i * nc);
                lap(&ModalProf::pre_restrict);
            }
            if (tr.on) continue;
            got.e.push_back(nullptr);
            ck(clEnqueueReadBuffer(g.q, rc.m, CL_FALSE, 4 * at_group(g0), 4 * in_groups(k, g0, g1), host_c.data() + at_group(g0), 0, nullptr, &got.e.back()), "clEnqueueReadBuffer");
            ck(clFlush(g.q), "clFlush");
        }
        pre->Rc_ws.resize(nc, k);
        for (int g0 = 0, part_ = 0; g0 < ng; g0 += some, part_++) {
            const int g1 = std::min(ng, g0 + some), j0 = 8 * g0, j1 = std::min(k, 8 * g1);
            if (tr.on) {
                tree_solve(k, g0);
                lap(&ModalProf::pre_coarse);
            } else {
                ck(clWaitForEvents(1, &got.e[(size_t)part_]), "clWaitForEvents");
                from_host_c(pre->Rc_ws, j0, j1, k);
                lap(&ModalProf::pre_restrict);
                pre->coarse_solve(j1 - j0, j0);
                lap(&ModalProf::pre_coarse);
                put_coarse(pre->Ec_ws, k, g0, g1, ec);
                lap(&ModalProf::pre_prolong);
            }
            for (int i = g0; i < g1; i++) {
                Smooth &s = sm[four(k, i)];
                Buf &zi = *z[(size_t)i], &ri = *r[(size_t)i];
                run(s.up, (size_t)N, pars, held, ec, zi, N, (four(k, i) ? 2 : 1) * i * nc);
                lap(&ModalProf::pre_prolong);
                sweep(s.bwd, true, row, sptr, slen, col, a8, a1, dg, zi, ri, 0);
                run(s.out, (size_t)n, zi, bl[W], n, ld, 8 * i, k);
                lap(&ModalProf::pre_smooth);
            }
            ck(clFlush(g.q), "clFlush");
        }
        nx[W] = k;
        w_norms(nrm2);
        lap(&ModalProf::pre_smooth);
        if (pf) pf->pre_cols += k;
    }
    // floats a row of the coarse mesh: groups of eight, the last one of four where that is enough
    static size_t width(int k) { return (size_t)up(k, 4); }
};

} // namespace ocl_dev
} // namespace fs
#endif
