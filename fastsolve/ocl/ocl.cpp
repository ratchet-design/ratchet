// Native OpenCL GPU solver (fastsolve_ocl):
// - Setup: OpenCL context/program init overlaps deck read & model build; fine-level GPU buffers, device tet10_geo
//   (float64 + float32), and GPU power-iteration lmax run on a background thread beside CPU tet4 assembly + GeoAgg + Cholesky.
// - V-cycle: tet10 Chebyshev smoothing (float32), tet10<->tet4 transfer, AND tet4 3x3-block CSR AMG level (float32)
//   run on the OpenCL device. Only the small coarsest Cholesky solve (<= ~8500 floats) crosses PCIe.
// - Outer CG: float64 on the OpenCL device (cg.cl + tet10_apply.cl -DUSE_DOUBLE), working on all decks including
//   singular rigid-mode equation decks (zero float32 drift, zero restarts). The 64-byte scalar read overlaps the
//   coarsest solve's sync for a single blocking read per iteration.
#include "ocl_api.hpp"
#include "ocl.hpp"
#include "ocl_build.hpp"
#include "ocl_modal.hpp"
#include "gpu_size.hpp"
#include "memtrack.hpp"
#include "quant_pack.hpp"
#include "tet10_kernel.h"

#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <unordered_map>
#ifdef _WIN32
#include <windows.h>
#endif

namespace fs {
namespace {
using clk = std::chrono::steady_clock;
double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

// FS_OCL_AMG_Q8: which tet4 AMG levels the device keeps in packed integer blocks. "l1" (default) the second level as int8
// (10M dofs: GPU time -37 %, 690 MB less, same iterations), "l0" the first level with 11 bits per entry (saves 27 % of that
// matrix but costs iterations: 15 instead of 13 at 1M dofs, so slower; 7 bits diverge), 1 both, 0 none.
bool amg_q8(int level)
{
    const char *e = std::getenv("FS_OCL_AMG_Q8");
    const std::string v = e ? e : "l1";
    return v == "1" || v == (level ? "l1" : "l0");
}

// Element connectivity as uint16 offsets per 64-element patch, 20 bytes per element instead of 40. FS_OCL_CONN16=0: int32.
bool conn16()
{
    const char *e = std::getenv("FS_OCL_CONN16");
    return !e || std::atoi(e) != 0;
}

struct Global {
    bool want = false;                // the job asked for this backend
    bool on = false;                  // and its linear systems are solved on the device: decided by the size of the part (gpu_plan)
    std::atomic<bool> used{false};    // some solver of this job works on the device
    bool none = false;                // there is no usable GPU for it
    bool kprof = false;
    fs::Helper th;
    std::mutex mu_th;                 // of begun and th
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program p_apply = nullptr, p_apply64 = nullptr, p_mg = nullptr, p_cg = nullptr, p_q = nullptr, p_q64 = nullptr;
    cl_program p_mm = nullptr, p_mm64 = nullptr; // p_apply / p_apply64 for several materials, built with the first such model (mm_programs)
    std::string kdir, cache, devkey;
    double t_init = 0, t_wait = 0;
    std::string err, device;
    std::mutex mu;                    // of opened
    std::condition_variable told;
    bool opened = false;              // the queue is there, or will never be
    std::atomic<bool> begun{false};   // the init thread runs or has run: once for all jobs of a process, again after one that failed
    std::atomic<bool> done{false};    // it has nothing left to do
    std::atomic<bool> modal{false};   // the modal solver asked for the queue: programs of the static solve only if one comes
    bool ahead = true;                // the init thread builds these programs; without it the first static job does
    bool made = false;                // these programs: asked for by the init thread, or by the front thread after it has joined that one
    // device memory ledger: every buffer goes through make_buf (and the pinned host buffer), is released in ~OclDev
    std::atomic<long long> dev_live{0}, dev_peak{0};
    std::atomic<long long> pin_live{0}, pin_peak{0}; // CL_MEM_ALLOC_HOST_PTR buffers: host memory, not in the budget
    size_t lws = 64; // OclDev::run: work-group size (FS_OCL_LWS, 0 = the driver's choice)
    unsigned long long dev_total = 0, dev_budget = 0, dev_max_alloc = 0; // bytes; budget = FS_OCL_VRAM_MB or 90 % of CL_DEVICE_GLOBAL_MEM_SIZE
    ~Global() { ocl_nl_join(); if (th.joinable()) th.join(); }
} g;

std::string dinfo(cl_device_id d, cl_device_info what)
{
    size_t n = 0;
    if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::string s(n, 0);
    clGetDeviceInfo(d, what, n, &s[0], nullptr);
    while (!s.empty() && (s.back() == 0 || s.back() == ' ')) s.pop_back();
    return s;
}

// the device has this extension in CL_DEVICE_EXTENSIONS (a list of names split by spaces)
bool has_ext(cl_device_id d, const char *x)
{
    std::istringstream in(dinfo(d, CL_DEVICE_EXTENSIONS));
    for (std::string w; in >> w;)
        if (w == x) return true;
    return false;
}

// The GPU the solve runs on: a discrete one before one that shares the host memory, then the most memory. The outer CG
// and the setup kernels are float64, so a GPU without cl_khr_fp64 (some Intel iGPUs, Apple) is never picked.
cl_device_id pick_gpu()
{
    cl_uint np = 0;
    if (!has_opencl() || clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || !np) return nullptr;
    std::vector<cl_platform_id> plats(np);
    clGetPlatformIDs(np, plats.data(), nullptr);
    cl_device_id best = nullptr;
    cl_ulong bestmem = 0;
    int bestdisc = -1;
    for (auto p : plats) {
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || !nd) continue;
        std::vector<cl_device_id> ds(nd);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, ds.data(), nullptr);
        for (auto d : ds) {
            if (!has_ext(d, "cl_khr_fp64")) continue;
            cl_bool uni = CL_TRUE;
            cl_ulong mem = 0;
            clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof uni, &uni, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, nullptr);
            const int disc = uni ? 0 : 1;
            if (disc > bestdisc || (disc == bestdisc && mem > bestmem)) { best = d; bestdisc = disc; bestmem = mem; }
        }
    }
    return best;
}

uint64_t fnv(const std::string &s)
{
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

// Runs on several threads at once (one program each): errors go to err, not to g.err.
cl_program build_prog(const std::string &file, const std::string &opts, const std::string &cache, const std::string &devkey, std::string &err)
{
    std::ifstream sf(file, std::ios::binary);
    if (!sf) { err = "cannot open " + file + " (FS_OCL_KERNELS = the folder of the .cl files)"; return nullptr; }
    std::stringstream ss;
    ss << sf.rdbuf();
    const std::string src = ss.str();
    char name[64];
    std::snprintf(name, sizeof name, "%016llx.clbin", (unsigned long long)fnv(src + '\0' + opts + '\0' + devkey));
    const std::string path = cache + "/" + name;
    cl_int e = 0;
    {
        std::ifstream f(path, std::ios::binary);
        if (f) {
            std::stringstream s;
            s << f.rdbuf();
            const std::string bin = s.str();
            const unsigned char *bp = (const unsigned char *)bin.data();
            size_t len = bin.size();
            cl_int st = 0;
            cl_program p = clCreateProgramWithBinary(g.ctx, 1, &g.dev, &len, &bp, &st, &e);
            if (e == CL_SUCCESS && st == CL_SUCCESS && clBuildProgram(p, 1, &g.dev, std::getenv("FS_OCL_BIN_NOOPT") ? nullptr : opts.c_str(), nullptr, nullptr) == CL_SUCCESS) return p;
            if (p) clReleaseProgram(p);
        }
    }
    const char *sp = src.c_str();
    size_t sl = src.size();
    cl_program p = clCreateProgramWithSource(g.ctx, 1, &sp, &sl, &e);
    if (e) { err = "clCreateProgramWithSource failed"; return nullptr; }
    e = clBuildProgram(p, 1, &g.dev, opts.c_str(), nullptr, nullptr);
    if (e) {
        size_t n = 0;
        clGetProgramBuildInfo(p, g.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, 0);
        clGetProgramBuildInfo(p, g.dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
        err = "OpenCL build of " + file + " (" + opts + ") failed:\n" + log;
        clReleaseProgram(p);
        return nullptr;
    }
    size_t len = 0;
    clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof len, &len, nullptr);
    std::vector<unsigned char> bin(len);
    unsigned char *bp = bin.data();
    clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr);
    keep_binary(path, bin);
    return p;
}

// FS_OCL_OPTS: more compiler options for every program, such as -cl-mad-enable.
std::string more_opts()
{
    const char *e = std::getenv("FS_OCL_OPTS");
    return e && *e ? std::string(" ") + e : "";
}

// The options of tet10_apply.cl: the kernels for one and for several materials read the same connectivity.
std::string apply_opts(bool dbl)
{
    return std::string("-cl-std=CL1.2 -DGN2 -DGEO_IDX") + (dbl ? " -DUSE_DOUBLE" : "") + (conn16() ? " -DCONN16" : "") + more_opts();
}

// The element kernels for several materials (after init_cl; the time belongs to the start of OpenCL).
void mm_programs(std::string &err)
{
    std::string e32, e64;
    fs::Helper t;
    if (!g.p_mm) t = fs::Helper([&]() { g.p_mm = build_prog(g.kdir + "/tet10_apply.cl", apply_opts(false) + " -DMULTI_MAT", g.cache, g.devkey, e32); });
    if (!g.p_mm64) g.p_mm64 = build_prog(g.kdir + "/tet10_apply.cl", apply_opts(true) + " -DMULTI_MAT", g.cache, g.devkey, e64);
    if (t.joinable()) t.join();
    err = !e32.empty() ? e32 : e64;
}

// Everything an init_cl that failed part way has left behind, so that the next job starts it again (the modal solver, the only
// one that may hold the context and the queue then, has references of its own).
void release_cl()
{
    for (cl_program *p : {&g.p_apply, &g.p_apply64, &g.p_mg, &g.p_cg, &g.p_q, &g.p_q64, &g.p_mm, &g.p_mm64})
        if (*p) { clReleaseProgram(*p); *p = nullptr; }
    g.err.clear();
    g.made = false;
    if (g.q) return; // keep an open context/queue alive so shared_queue() callers never race with release
    if (g.ctx) { clReleaseContext(g.ctx); g.ctx = nullptr; }
    std::lock_guard<std::mutex> lk(g.mu);
    g.begun = false;
    g.opened = false;
    g.done = false;
}

// FS_OCL_SG=1 (no gain on RDNA2, off by default): the sums over a work-group in q.cl with the subgroup hardware
// (work_group_reduce_add). Empty: off, or the device has none.
std::string sg_opts(cl_device_id d)
{
    const char *e = std::getenv("FS_OCL_SG");
    if (!e || std::atoi(e) == 0 || !has_ext(d, "cl_khr_subgroups")) return "";
    const std::string v = dinfo(d, CL_DEVICE_OPENCL_C_VERSION); // "OpenCL C 2.0 ..."
    return v.find(" 3.") != std::string::npos ? " -cl-std=CL3.0 -DUSE_SG" : v.find(" 2.") != std::string::npos ? " -cl-std=CL2.0 -DUSE_SG" : "";
}

void programs() // of the static solve
{
    g.made = true;
    const auto t0 = clk::now();
    const char *kd = std::getenv("FS_OCL_KERNELS"), *cd = std::getenv("FS_OCL_CACHE");
    const std::string ed = exe_dir(), kdir = g.kdir = kd ? kd : kernel_dir("tet10_apply.cl"), qcl = kernel_dir("q.cl") + "/q.cl", cache = g.cache = cd ? cd : ed + "/clcache";
#ifdef _WIN32
    CreateDirectoryA(cache.c_str(), nullptr);
#else
    std::error_code ec;
    std::filesystem::create_directories(cache, ec);
#endif
    const std::string devkey = g.devkey = dinfo(g.dev, CL_DEVICE_NAME) + "|" + dinfo(g.dev, CL_DEVICE_VERSION) + "|" + dinfo(g.dev, CL_DRIVER_VERSION);
    const std::string sg = sg_opts(g.dev);
    const struct { cl_program *p; std::string file, opts; } job[6] = {
        {&g.p_apply, kdir + "/tet10_apply.cl", apply_opts(false)},
        {&g.p_apply64, kdir + "/tet10_apply.cl", apply_opts(true)},
        {&g.p_mg, kdir + "/mg.cl", "-cl-std=CL1.2" + more_opts()},
        {&g.p_cg, kdir + "/cg.cl", "-cl-std=CL1.2" + more_opts()},
        {&g.p_q, qcl, std::string("-cl-std=CL1.2") + (amg_q8(0) ? " -DT4_Q8" : "") + more_opts()},
        {&g.p_q64, qcl, "-cl-std=CL1.2 -DUSE_DOUBLE" + more_opts()}};
    std::string errs[6];
    const char *pe = std::getenv("FS_OCL_INIT_PAR");
    const bool par = !pe || std::atoi(pe) != 0;
    std::vector<fs::Helper> ths;
    for (int i = 0; i < 6; i++) {
        auto one = [&, i]() {
            if (i == 5 && !sg.empty()) { // the sums with subgroups; a driver that refuses them gets the plain program
                *job[i].p = build_prog(job[i].file, "-DUSE_DOUBLE" + sg + more_opts(), cache, devkey, errs[i]);
                if (*job[i].p) return;
                if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: no subgroup sums: %s\n", errs[i].c_str());
                errs[i].clear();
            }
            *job[i].p = build_prog(job[i].file, job[i].opts, cache, devkey, errs[i]);
        };
        if (par && i < 5) ths.emplace_back(one);
        else one();
    }
    for (auto &t : ths) t.join();
    for (const std::string &e1 : errs)
        if (!e1.empty() && g.err.empty()) g.err = e1;
    if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: ocl init: programs %.1f ms\n", 1e3 * secs(t0));
}

void init_cl()
{
    const auto t0 = clk::now();
    struct Opened {
        void tell() { std::lock_guard<std::mutex> lk(g.mu); g.opened = true; g.told.notify_all(); }
        ~Opened() { tell(); g.done = true; }
    } opened;
    cl_int e = 0;
    const char *prof = std::getenv("FS_PROF");
    auto last = t0;
    const auto took = [&] { const auto t = clk::now(); const double ms = 1e3 * std::chrono::duration<double>(t - last).count(); last = t; return ms; };
    if (!g.dev) g.dev = pick_gpu();
    const double ms_pick = took();
    if (!g.dev) { g.err = "no OpenCL GPU with float64 (cl_khr_fp64) found"; return; }
    {
        cl_ulong tot = 0, mx = 0;
        clGetDeviceInfo(g.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof tot, &tot, nullptr);
        clGetDeviceInfo(g.dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof mx, &mx, nullptr);
        g.dev_total = tot;
        g.dev_max_alloc = mx;
        if (const char *w = std::getenv("FS_OCL_LWS")) g.lws = (size_t)std::max(0, std::atoi(w));
        size_t wmax = 0;
        if (clGetDeviceInfo(g.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof wmax, &wmax, nullptr) == CL_SUCCESS && wmax) g.lws = std::min(g.lws, wmax);
        const char *vb = std::getenv("FS_OCL_VRAM_MB");
        g.dev_budget = vb && std::atof(vb) > 0 ? (unsigned long long)(std::atof(vb) * 1048576.0) : (unsigned long long)((double)tot * 0.90);
    }
    g.ctx = clCreateContext(nullptr, 1, &g.dev, nullptr, nullptr, &e);
    if (e) { g.err = "clCreateContext failed"; return; }
    const double ms_ctx = took();
    g.kprof = std::getenv("FS_OCL_KPROF") != nullptr;
    g.q = clCreateCommandQueue(g.ctx, g.dev, g.kprof ? CL_QUEUE_PROFILING_ENABLE : 0, &e);
    if (e) { g.q = nullptr; g.err = "clCreateCommandQueue failed"; return; }
    const double ms_q = took();
    g.device = dinfo(g.dev, 0x4038 /* CL_DEVICE_BOARD_NAME_AMD */);
    if (g.device.empty()) g.device = dinfo(g.dev, CL_DEVICE_NAME);
    opened.tell();
    if (prof) std::fprintf(stderr, "prof: ocl init: context %.1f ms (find the device %.1f, clCreateContext %.1f, clCreateCommandQueue %.1f)\n", 1e3 * secs(t0), ms_pick, ms_ctx, ms_q);
    if (g.ahead && !g.modal) programs();
    g.t_init = secs(t0);
}

void dev_add(long long n)
{
    const long long c = g.dev_live.fetch_add(n) + n;
    long long pk = g.dev_peak.load();
    while (c > pk && !g.dev_peak.compare_exchange_weak(pk, c)) {}
}

// Refuse a buffer the device cannot hold before the driver is asked: a clear error instead of a failed or silently
// paged allocation (the driver may still page past the budget; the budget is 90 % of the device memory by default).
void dev_check(size_t sz)
{
    char msg[400];
    if (g.dev_max_alloc && sz > g.dev_max_alloc) {
        std::snprintf(msg, sizeof msg, "--backend ocl: the model needs a single %.0f MB device buffer, the device allows %.0f MB per buffer (%s); use --backend cpu for this model",
                      (double)sz / 1048576.0, (double)g.dev_max_alloc / 1048576.0, g.device.c_str());
        fail(msg);
    }
    if (g.dev_budget && (unsigned long long)g.dev_live.load() + sz > g.dev_budget) {
        std::snprintf(msg, sizeof msg, "--backend ocl: the model does not fit in device memory: %.0f MB already allocated + %.0f MB next buffer > %.0f MB budget (device %s, %.0f MB; FS_OCL_VRAM_MB sets the budget); use --backend cpu for this model",
                      (double)g.dev_live.load() / 1048576.0, (double)sz / 1048576.0, (double)g.dev_budget / 1048576.0, g.device.c_str(), (double)g.dev_total / 1048576.0);
        fail(msg);
    }
}

void dev_release(cl_mem b)
{
    size_t sz = 0;
    cl_mem_flags fl = 0;
    if (clGetMemObjectInfo(b, CL_MEM_SIZE, sizeof sz, &sz, nullptr) == CL_SUCCESS) {
        if (clGetMemObjectInfo(b, CL_MEM_FLAGS, sizeof fl, &fl, nullptr) == CL_SUCCESS && (fl & CL_MEM_ALLOC_HOST_PTR)) g.pin_live.fetch_sub((long long)sz);
        else dev_add(-(long long)sz);
    }
    clReleaseMemObject(b);
}

cl_mem make_buf(size_t bytes, const void *p, std::vector<cl_mem> &owned, bool &bad)
{
    cl_int e = 0;
    const size_t sz = std::max<size_t>(bytes, 8);
    dev_check(sz);
    cl_mem b = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sz, nullptr, &e);
    if (e) { bad = true; return nullptr; }
    dev_add((long long)sz);
    owned.push_back(b);
    if (p && bytes > 0 && clEnqueueWriteBuffer(g.q, b, CL_FALSE, 0, bytes, p, 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
    return b;
}

template <class T> std::vector<int32_t> narrow32(const T *p, size_t n)
{
    std::vector<int32_t> v(n);
#pragma omp parallel for schedule(static) if (n > 20000)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)n; i++) v[i] = (int32_t)p[i];
    return v;
}

// First slot of every SELL-32 chunk of the n rows of ptr, `skip` entries of a row left out. A row of more than `most`
// entries takes one slot (a mark) and goes to `lrows`.
std::vector<int32_t> sell_chunks(const std::vector<int32_t> &ptr, size_t n, int most, int skip, std::vector<int32_t> &lrows)
{
    const std::ptrdiff_t nc = (std::ptrdiff_t)((n + 31) / 32);
    std::vector<int32_t> cptr((size_t)nc + 1, 0);
    bool any = false;
#pragma omp parallel for schedule(static) reduction(|| : any) if (n > 20000)
    for (std::ptrdiff_t c = 0; c < nc; c++) {
        int32_t mx = 0;
        for (size_t i = 32 * (size_t)c; i < std::min(n, 32 * (size_t)c + 32); i++) {
            const int32_t len = ptr[i + 1] - ptr[i] - skip;
            any = any || len > most;
            mx = std::max(mx, len > most ? 1 : len);
        }
        cptr[c + 1] = mx;
    }
    for (std::ptrdiff_t c = 0; c < nc; c++) cptr[c + 1] += cptr[c];
    for (size_t i = 0; any && i < n; i++) if (ptr[i + 1] - ptr[i] - skip > most) lrows.push_back((int32_t)i);
    return cptr;
}

cl_kernel make_ker(cl_program prg, const char *name, std::vector<cl_kernel> &owned, bool &bad)
{
    cl_int e = 0;
    cl_kernel k = clCreateKernel(prg, name, &e);
    if (e) { bad = true; return nullptr; }
    owned.push_back(k);
    return k;
}

struct RigidMapDev {
    bool ident = true;
    size_t N = 0, Q = 0, R = 0, S = 0;
    cl_mem map = nullptr, sref = nullptr, srot = nullptr, snode = nullptr, keep = nullptr, xptr = nullptr, xs = nullptr, isrot = nullptr;
    cl_mem rj = nullptr, rslot = nullptr;
    cl_mem sr32 = nullptr, u32 = nullptr, y32 = nullptr;
    cl_mem sr64 = nullptr, u64 = nullptr, y64 = nullptr;
    struct Host { // the tables on the host: they need no device, so OclFront makes them while the driver starts
        std::vector<int32_t> mp, sf, st, sn, xp, ir, xsv, rjv, rsv;
        std::vector<float> srf;
        std::vector<double> srd;
    };
    void build(const Model &m, bool need64, std::vector<cl_mem> &owned, bool &bad)
    {
        Host h;
        host(m, h);
        upload(m, h, need64, owned, bad);
    }
    void host(const Model &m, Host &h)
    {
        N = (size_t)m.n_nodes;
        Q = (size_t)m.nq_nodes;
        ident = m.slaves.empty() && m.nq() == 3 * m.n_nodes;
        for (size_t k = 0; k < N && ident; k++) ident = m.qn[k] == (int)k;
        if (ident) return;
        S = m.slaves.size();
        auto &[mp, sf, st, sn, xp, ir, xsv, rjv, rsv, srf, srd] = h;
        mp.resize(N); sf.resize(S + 1); st.resize(S + 1); sn.assign(S + 1, 0); xp.assign(Q + 1, 0); ir.resize(Q);
        srf.assign(3 * S + 3, 0.0f);
        srd.assign(3 * S + 3, 0.0);
        for (size_t k = 0; k < N; k++) {
            mp[k] = m.qn[k] >= 0 ? m.qn[k] : -(m.slave_of[k] + 1);
            if (m.qn[k] < 0) sn[m.slave_of[k]] = (int32_t)k;
        }
        for (size_t s = 0; s < S; s++) {
            sf[s] = m.slaves[s].ref_q;
            st[s] = m.slaves[s].rot_q;
            for (int i = 0; i < 3; i++) {
                srf[3 * s + i] = (float)m.slaves[s].r[i];
                srd[3 * s + i] = m.slaves[s].r[i];
            }
            xp[sf[s] + 1]++;
            xp[st[s] + 1]++;
        }
        for (size_t j = 0; j < Q; j++) { ir[j] = m.is_rot[j] ? 1 : 0; xp[j + 1] += xp[j]; }
        xsv.resize(2 * S + 1);
        std::vector<int32_t> at(xp.begin(), xp.end() - 1);
        for (size_t s = 0; s < S; s++) { xsv[at[sf[s]]++] = (int32_t)s; xsv[at[st[s]]++] = (int32_t)s; }
        rsv.assign(Q, -1);
        for (size_t j = 0; j < Q; j++)
            if (xp[j + 1] > xp[j]) { rsv[j] = (int32_t)rjv.size(); rjv.push_back((int32_t)j); }
        R = rjv.size();
        rjv.push_back(0);
    }
    void upload(const Model &m, const Host &h, bool need64, std::vector<cl_mem> &owned, bool &bad)
    {
        if (ident) return;
        const auto &[mp, sf, st, sn, xp, ir, xsv, rjv, rsv, srf, srd] = h;
        map = make_buf(4 * N, mp.data(), owned, bad);
        sref = make_buf(4 * sf.size(), sf.data(), owned, bad);
        srot = make_buf(4 * st.size(), st.data(), owned, bad);
        snode = make_buf(4 * sn.size(), sn.data(), owned, bad);
        keep = make_buf(4 * Q, m.keep.data(), owned, bad);
        xptr = make_buf(4 * (Q + 1), xp.data(), owned, bad);
        xs = make_buf(4 * xsv.size(), xsv.data(), owned, bad);
        isrot = make_buf(4 * Q, ir.data(), owned, bad);
        rj = make_buf(4 * rjv.size(), rjv.data(), owned, bad);
        rslot = make_buf(4 * Q, rsv.data(), owned, bad);
        sr32 = make_buf(4 * srf.size(), srf.data(), owned, bad);
        if (need64) {
            sr64 = make_buf(8 * srd.size(), srd.data(), owned, bad);
            u64 = make_buf(24 * N, nullptr, owned, bad);
            y64 = make_buf(24 * N, nullptr, owned, bad);
            // the expanded vectors are scratch: a float64 apply writes and reads u64 / y64 in one go and never runs
            // inside a V-cycle, so the float32 views share the memory (only u64 / y64 are in `owned`)
            u32 = u64;
            y32 = y64;
        } else {
            u32 = make_buf(12 * N, nullptr, owned, bad);
            y32 = make_buf(12 * N, nullptr, owned, bad);
        }
        clFinish(g.q); // h may go out of scope
    }
};
} // namespace

static void cg_forget();

// Opens the driver on a thread of its own, once. programs: those of the static solve too, for a job that will need them
static void start_cl(bool programs)
{
    std::lock_guard<std::mutex> lk(g.mu_th);
    if (g.begun) return;
    g.begun = true;
    g.ahead = programs;
    g.th = fs::Helper(init_cl);
}
static void join_cl()
{
    std::lock_guard<std::mutex> lk(g.mu_th);
    if (g.th.joinable()) g.th.join();
}
static bool is_open() // with a queue
{
    std::lock_guard<std::mutex> lk(g.mu);
    return g.opened && g.q;
}
static bool no_gpu() // looked for and not found
{
    std::lock_guard<std::mutex> lk(g.mu);
    return g.opened && !g.dev;
}

static OclShared shared_queue()
{
    g.modal = true;
    start_cl(false);
    std::unique_lock<std::mutex> lk(g.mu);
    g.told.wait(lk, [] { return g.opened; });
    return OclShared{g.dev, g.q ? g.ctx : nullptr, g.q};
}

// What the job of this deck will need, before its model is built: the driver then opens while the host builds it. A deck that turns out to be
// something else costs a start for nothing, or one a little later (shared_queue, ocl_nl.cpp).
static bool plan(const Deck &d)
{
    g.on = false;
    set_mfop_skip_pack(false);
    if (!g.want) return false;
    bool heat = false, coupled = false, warmed = false, modes = false, buckle = false, general = !d.contacts.empty() || !d.ties.empty() || !d.spring_elems.empty() || !d.transforms.empty();
    bool plastic = false;
    int nev = 0;
    for (const auto &s : d.step_opts) {
        heat = heat || s.heat_transfer || s.coupled;
        coupled = coupled || s.coupled;
        warmed = warmed || s.coupled || s.has_temperature;
        modes = modes || s.is_frequency;
        nev = std::max(nev, s.freq_nev);
        buckle = buckle || s.is_buckle;
        general = general || s.nlgeom || s.dynamic || s.perturbation || s.has_temperature || s.has_inherent || !s.model_changes.empty();
    }
    for (const auto &m : d.materials) {
        plastic = plastic || m.has_plastic;
        general = general || m.has_plastic || m.has_hyperelastic || m.elastic_type != 0 || m.elastic.size() > 1;
    }
    const double nodes = (double)d.nid.size(), nq = 3.0 * nodes;
    if (heat && gpu_size::heat(nodes, true)) start_cl(false);
    if (modes && gpu_size::modal(nq, nev, true)) start_cl(false);
    if (buckle && gpu_size::buckle(nq)) start_cl(true); // the load before it is solved with the static programs
    if (((coupled || !heat) && !modes && !buckle && (general || coupled)) && gpu_size::nonlinear(nq, !d.contacts.empty(), plastic, warmed)) { start_cl(false); ocl_nl_start(); }
    if (heat || modes || buckle || general || !gpu_size::linear(nq)) return false;
    // Only a GPU with float64 can run the device CG, and the CPU packs its operator while the model is built: that there is one has to be known
    // here. The search takes some 50 ms; the queue and the programs, the slow part, stay on their own thread.
    if (no_gpu() || (!g.begun && !(g.dev = pick_gpu()))) {
        std::fprintf(stderr, "--backend ocl: no OpenCL GPU with float64 (cl_khr_fp64), the solve runs on the CPU\n");
        g.none = true;
        return false;
    }
    g.on = g.used = true;
    set_mfop_skip_pack(true);
    start_cl(true);
    return true;
}
[[maybe_unused]] static const bool hooked = (gpu_plan = &plan, gpu_open = &is_open, true);

void ocl_need() { g.on = g.used = true; }

void ocl_open()
{
    ocl_shared = shared_queue;
    start_cl(false);
    if (const char *e = std::getenv("FS_NL_GPU"); e && std::atoi(e) != 0) ocl_nl_start();
}

void ocl_enable(bool want)
{
    // --serve / --batch: this runs once per job. The context, the queue and the programs of the job before are kept (they are most of the
    // start-up time of a run); only the numbers that belong to one job start again.
    cg_forget();
    g.t_wait = 0;
    g.dev_peak = g.dev_live.load();
    g.pin_peak = g.pin_live.load();
    if (g.done) { // else the driver is still starting, or never began: this job reads its model meanwhile, and the start counts as its own
        join_cl();
        g.t_init = 0;
        if (!g.err.empty()) release_cl(); // the job before failed in init_cl: start from nothing
    }
    g.want = want;
    g.on = g.used = g.none = false;
    set_mfop_skip_pack(false);
    ocl_shared = want ? shared_queue : nullptr;
    ocl_taken = [] { g.used = true; };
    // The "mem" block of the run JSON gets the device ledger (memtrack.hpp), also when the CPU did this part because it is small: used = false.
    // Without the block no usable GPU was found.
    fs::mem::ext_json() = []() {
        if (!g.want || g.none || no_gpu()) return std::string();
        auto mb = [](double v) { return fs::mem::fnum(v / 1048576.0); };
        std::string dn; // JSON-escaped device name (a driver string may hold quotes, backslashes or control bytes)
        if (is_open())
            for (unsigned char c : g.device) {
                if (c == '"' || c == '\\') { dn += '\\'; dn += (char)c; }
                else if (c < 0x20) { char u[8]; std::snprintf(u, sizeof u, "\\u%04x", c); dn += u; }
                else dn += (char)c;
            }
        return std::string("\"device\": {\"name\": \"") + dn + "\", \"used\": " + (g.used ? "true" : "false") + ", \"total_mb\": " + mb((double)g.dev_total) +
               ", \"budget_mb\": " + mb((double)g.dev_budget) + ", \"live_mb\": " + mb((double)g.dev_live.load()) + ", \"peak_mb\": " + mb((double)g.dev_peak.load()) +
               ", \"pinned_peak_mb\": " + mb((double)g.pin_peak.load()) + "}";
    };
    if (want) fs::mem::dev_live_fn() = []() { return (double)g.dev_live.load() / 1048576.0; };
    else fs::mem::dev_live_fn() = nullptr;
}
double ocl_t_wait() { return g.t_wait; }
double ocl_t_init()
{
    if (!g.used) return 0.0; // the driver may still be opening for the jobs after this one
    join_cl();
    return g.t_init;
}

double ocl_device_mb() { return !g.want || g.none || no_gpu() ? -1.0 : (double)g.dev_peak.load() / 1048576.0; }

// The transfer to the tet4 level and the device AMG below it, with the buffers and kernels they own: OclDev::drop_coarse
// takes all of it back at once.
struct OclCoarse {
    std::vector<cl_mem> co_bufs;
    std::vector<cl_kernel> co_kers;

    // Tet10 <-> tet4 transfer on device
    size_t ncn = 0;
    cl_mem crp = nullptr, crc = nullptr, crw = nullptr, cc1 = nullptr, cc2 = nullptr, ucd = nullptr;
    cl_kernel krs = nullptr, kpr = nullptr, kpr_exp = nullptr;
    std::vector<float> hc;

    // Device tet4 AMG (SELL-32 BSR32/FP16 Level 0 + optional Level 1 SELL-32 CSR32 + optional coarsest dense inverse)
    bool t4dev = false, t4_has_l1 = false, t4_dense_dev = false, t4_fused_long = false, t4_b3 = false, t4_rp_scaled_b3 = false;
    RigidMapDev crm;
    size_t n4 = 0, nb4 = 0, t4_nchunk = 0, t4_nlong = 0, n1_4 = 0, l1_nchunk = 0, l1_nlong = 0, nc4 = 0;
    int t4deg = 0, t4deg1 = 0, t4_l1_cyc = 3;
    std::vector<float> t4al, t4be, t4al1, t4be1;
    std::vector<int32_t> t4_lrows_h; // rows with more than max_l0 blocks
    cl_mem t4_bptr = nullptr, t4_bcol = nullptr, t4_bval = nullptr, t4_lptr = nullptr, t4_lcol = nullptr, t4_lval = nullptr, t4_cptr = nullptr, t4_scol = nullptr, t4_sval = nullptr, t4_lrows = nullptr;
    cl_mem t4_sd_inv = nullptr, t4_sd = nullptr, t4_cmask = nullptr, t4_L = nullptr, t4_Li = nullptr;
    cl_mem t4_rptr = nullptr, t4_rcol = nullptr, t4_rval = nullptr;
    cl_mem t4_pptr = nullptr, t4_pcol = nullptr, t4_pval = nullptr;
    cl_mem t4_x = nullptr, t4_x2 = nullptr, t4_r = nullptr, t4_p = nullptr, t4_t = nullptr;
    cl_mem l1_aptr = nullptr, l1_acol = nullptr, l1_aval = nullptr, l1_cptr = nullptr, l1_scol = nullptr, l1_sval = nullptr, l1_lrows = nullptr, l1_dinv = nullptr;
    cl_mem l1_rptr = nullptr, l1_rcol = nullptr, l1_rval = nullptr, l1_pptr = nullptr, l1_pcol = nullptr, l1_pval = nullptr;
    bool l1_q8 = false;              // level 1 as 6x6 int8 blocks in the scaled space (quant_pack.hpp): l1_sdi = 1/sqrt(a_ii), l1_sd its inverse
    qpack::BlockQ8 l1q;              // its pattern; the packed arrays only live until they are uploaded
    cl_mem l1_scl = nullptr, l1_rmeta = nullptr, l1_lo = nullptr, l1_sd = nullptr, l1_sdi = nullptr, l1_x = nullptr;
    cl_kernel k_l1_upd = nullptr, k_l1_in = nullptr, k_l1_out = nullptr;
    cl_mem l1_f = nullptr, l1_u = nullptr, l1_u2 = nullptr, l1_p = nullptr, l1_t = nullptr;
    cl_mem c_f = nullptr, c_u = nullptr, c_dinv = nullptr;
    cl_kernel k_t4_pack = nullptr, k_t4_sstep = nullptr, k_t4_sres = nullptr;
    cl_kernel k_t4_R = nullptr, k_t4_Padd = nullptr, k_t4_mcopy_out = nullptr;
    cl_kernel k_t4_cexp = nullptr;
    cl_kernel k_t4_ent_id = nullptr, k_t4_ent_rb = nullptr, k_t4_prol_s = nullptr, k_t4_prol_exp_rb = nullptr;
    cl_kernel k_l1_pack = nullptr, k_l1_zero = nullptr, k_l1_step = nullptr, k_l1_lstep = nullptr, k_l1_res = nullptr, k_l1_lres = nullptr, k_l1_R = nullptr, k_l1_Padd = nullptr;
    cl_kernel k_c_dense = nullptr;
    std::vector<float> h_cf, h_cu;
};

struct OclDev : OclCoarse {
    std::vector<cl_mem> owned_bufs;
    std::vector<cl_kernel> owned_kers;
    bool bad = false;
    size_t N = 0, E = 0, n = 0;

    // Fine level (tet10) shared + float32 V-cycle + float64 outer CG
    RigidMapDev rm;
    bool use_fe16 = true, use_b3 = true;
    cl_mem tets = nullptr, ptr = nullptr, inc = nullptr, Xd = nullptr, dinv = nullptr, d_fix = nullptr;
    cl_mem diag3 = nullptr, dinv3 = nullptr;
    cl_mem geo32_aff = nullptr, is_aff32 = nullptr, is_aff64 = nullptr;
    cl_mem x = nullptr, r = nullptr, d = nullptr, fe32 = nullptr, fe16 = nullptr, wsum = nullptr;
    cl_mem geo_lo = nullptr, fe64 = nullptr;
    size_t fe_bytes = 0; // size of the element-force scratch buffer fe64
    size_t scr_off = 0;  // see scr_up
    size_t fe_part = 0;  // elements per pass of the 240-byte element data (float64 forces, 3x3 diagonal blocks): E, or half of E
    // Gauss points 1-3 of curved elements only, as float32 deltas from the one-point entry (tet10_apply.cl GEO_IDX):
    // gdel[30*gidx[e] ..], gidx[e] = slot, or -1 for a float64-affine element; shared by the float64 and float32 kernels
    cl_mem gidx = nullptr, gdel = nullptr;
    size_t geo_cap = 0;
    std::vector<int32_t> gidx_h;
    std::vector<unsigned char> aff_h;
    cl_kernel kf = nullptr, kf_f32 = nullptr, kc = nullptr, ksd = nullptr, kzero = nullptr, kadd = nullptr;
    cl_kernel kexp = nullptr, kg = nullptr, k_gcrb = nullptr, k_rfcb = nullptr, k_gcrb_exp = nullptr, k_rfcb_exp = nullptr, k_gm32rb = nullptr, k_rfm32 = nullptr;
    cl_kernel k_pre1_id = nullptr, k_pre2_id = nullptr, k_pre_rb = nullptr;
    cl_kernel k_gpre1 = nullptr, k_gpre1_rb = nullptr, k_rfpre1 = nullptr;
    cl_kernel k_post64 = nullptr, k_post64_rb = nullptr, k_rfpost64 = nullptr;
    cl_kernel k_exp64_32 = nullptr, k_gm32_64 = nullptr, k_gm32_64_rb = nullptr, k_rfm32_64 = nullptr;
    cl_mem stiff = nullptr; // float64 stiffness factor per element, or a single 1.0 (stiff_all: one per element)
    bool stiff_all = false;
    // Several materials: mat = material of each element (one byte), stiff = mu of a material / mu0, lamt32 / lamt64 = lam of a
    // material * mu0 / its mu, mu0 = Model::mu. Null with one material.
    cl_mem mat = nullptr, lamt32 = nullptr, lamt64 = nullptr;
    cl_mem geo_miss = nullptr; // 1 int, see compute_geo_and_diag
    cl_int geo_miss_h = 0;
    cl_kernel kgeo = nullptr, kdg = nullptr, kgd = nullptr, kdi = nullptr;
    std::vector<int32_t> rj_host, rb_elems, rb_q2slot;
    std::vector<char> rb_is_q;
    std::vector<float> rb_dinv, rb_dinv3, rb_diag3; // sources of the non-blocking writes in compute_geo_and_diag
    std::vector<uint8_t> fixb;

    // Float64 outer CG buffers & kernels
    enum { G1 = 4096, G2 = 64 };
    const bool red_tree = !std::getenv("FS_OCL_RED_TREE") || std::atoi(std::getenv("FS_OCL_RED_TREE")) != 0; // red2: 64 items in a tree, or one item
    bool cg_ready = false, wg_small = false;
    int cgmode = 0;
    cl_mem cx64 = nullptr, cr64 = nullptr, cp64 = nullptr, cz64 = nullptr, cap64 = nullptr, cb64 = nullptr;
    cl_mem sc = nullptr, part1 = nullptr, part2 = nullptr, lz = nullptr;
    cl_kernel k_mask_d = nullptr;
    cl_kernel k_to_f_p = nullptr, k_gn32 = nullptr, k_cg_resid = nullptr, k_warm_xr = nullptr;
    cl_kernel k_kf64 = nullptr, k_kg64 = nullptr, k_exp64 = nullptr, k_gm64rb = nullptr, k_rfm64 = nullptr;
    cl_kernel k_dot_pAp = nullptr;
    cl_kernel k_red1 = nullptr, k_red2_1 = nullptr, k_red2_2 = nullptr, k_red2_3 = nullptr, k_red2_5 = nullptr, k_red2_1e = nullptr, k_red2_rz = nullptr;
    cl_kernel k_xpay = nullptr, k_xpay_f32 = nullptr;
    cl_kernel k_dwg_rz = nullptr, k_dwg_pAp = nullptr, k_dwg_pp = nullptr, k_uwg = nullptr;
    cl_kernel k_lz_init = nullptr, k_lz_init_done = nullptr, k_lz_dot = nullptr, k_lz_al = nullptr, k_lz_step = nullptr, k_lz_be = nullptr;
    double h_sc[8] = {0};

    // Host staging buffer
    cl_mem pin = nullptr;
    float *hb = nullptr;
    std::vector<float> hbv;

    // Callbacks & profiling
    std::function<bool()> midcheck;
    bool aborted = false;
    int ncyc = 0;
    double t_pre = 0, t_coarse = 0, t_post = 0;
    std::vector<std::pair<cl_kernel, cl_event>> kprof_ev; // each holds a reference to its kernel
    std::unordered_map<cl_kernel, size_t> ker_wg; // CL_KERNEL_WORK_GROUP_SIZE of the kernels run() has seen

    // Release one owned buffer before ~OclDev (ledger-exact: dev_release subtracts its size) and null the handle.
    // OpenCL keeps the object alive until queued commands that use it are done, so no clFinish is needed.
    void drop(cl_mem &b)
    {
        if (!b) return;
        for (std::vector<cl_mem> *o : {&owned_bufs, &co_bufs}) {
            auto it = std::find(o->begin(), o->end(), b);
            if (it != o->end()) o->erase(it);
        }
        dev_release(b);
        b = nullptr;
    }

    // Back to the state before upload_cold_co_t4: the hierarchy it uploaded is not the one the solve will use.
    void drop_coarse()
    {
        for (cl_kernel k : co_kers) { ker_wg.erase(k); clReleaseKernel(k); }
        for (cl_mem b : co_bufs) dev_release(b);
        static_cast<OclCoarse &>(*this) = OclCoarse();
    }

    // Setup-only uploads go into free space of the element-force scratch buffer fe64 (nothing in there outlives an apply),
    // as sub-buffers from scr_off on; what does not fit gets its own temporary buffer. The host array must live until the
    // next clFinish. scr_drop releases either kind.
    cl_mem scr_up(size_t bytes, const void *p, std::vector<cl_mem> &owned)
    {
        const size_t o = (scr_off + 4095) & ~(size_t)4095;
        if (!fe64 || !bytes || o + bytes > fe_bytes) return make_buf(bytes, p, owned, bad);
        cl_int e = 0;
        const cl_buffer_region reg = {o, bytes};
        cl_mem b = clCreateSubBuffer(fe64, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &e);
        if (e) return make_buf(bytes, p, owned, bad);
        scr_off = o + bytes;
        if (clEnqueueWriteBuffer(g.q, b, CL_FALSE, 0, bytes, p, 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
        return b;
    }
    void scr_drop(cl_mem &b)
    {
        auto in = [&](const std::vector<cl_mem> &o) { return std::find(o.begin(), o.end(), b) != o.end(); };
        if (b && !in(owned_bufs) && !in(co_bufs)) { clReleaseMemObject(b); b = nullptr; }
        else drop(b);
    }

    // The tet4 BSR (bptr, bcol, bval) is only read by the SELL-32 pack; the rows that are too long for SELL-32 keep a
    // compact copy (t4_lptr has an empty range for every other row).
    void t4_src_up(const std::vector<int32_t> &bp, const OclTet4Level *tl)
    {
        const size_t nz = std::max<size_t>(1, (size_t)tl->bptr[tl->nb]);
        scr_off = 0;
        t4_bval = scr_up(36 * nz, tl->bval, co_bufs);
        t4_bcol = scr_up(4 * nz, tl->bcol, co_bufs);
        t4_bptr = scr_up(4 * bp.size(), bp.data(), co_bufs);
    }
    void t4_src_drop()
    {
        scr_drop(t4_bptr);
        scr_drop(t4_bcol);
        scr_drop(t4_bval);
    }
    // The material of a warm start's design B in the kernels that were made for design A
    void set_lame(const Model &m)
    {
        const float l = (float)m.lam, u = (float)m.mu;
        for (cl_kernel k : {kf, kf_f32, kdg})
            if (k) { clSetKernelArg(k, 0, 4, &l); clSetKernelArg(k, 1, 4, &u); }
        if (k_kf64) { clSetKernelArg(k_kf64, 0, 8, &m.lam); clSetKernelArg(k_kf64, 1, 8, &m.mu); }
    }
    // The reference and rotation nodes of the rigid bodies (rj, closed by one 0) and the elements that touch a rigid body.
    void rigid_elems(const Model &m, const std::vector<int32_t> &rj)
    {
        rj_host.assign(rj.begin(), rj.end() - 1);
        rb_is_q.assign((size_t)m.nq_nodes, 0);
        rb_q2slot.assign((size_t)m.nq_nodes, -1);
        for (size_t sl = 0; sl < rj_host.size(); sl++) { rb_is_q[rj_host[sl]] = 1; rb_q2slot[rj_host[sl]] = (int32_t)sl; }
        std::vector<std::vector<int32_t>> part((size_t)omp_get_max_threads());
#pragma omp parallel
        {
            std::vector<int32_t> &mine = part[(size_t)omp_get_thread_num()];
#pragma omp for schedule(static) // each thread has one range, in the order of the threads: the list stays sorted
            for (std::ptrdiff_t e = 0; e < (std::ptrdiff_t)E; e++) {
                const int *c = &m.tets[10 * (size_t)e];
                for (int a = 0; a < 10; a++) {
                    const int q = m.qn[c[a]];
                    if (q < 0 || rb_is_q[q]) { mine.push_back((int32_t)e); break; }
                }
            }
        }
        rb_elems.clear();
        for (const auto &v : part) rb_elems.insert(rb_elems.end(), v.begin(), v.end());
    }
    // Node coordinates for tet10_geo_split, in the scratch buffer: call before every compute_geo_and_diag.
    void upload_X(const Model &m)
    {
        scr_off = 0;
        Xd = scr_up(24 * N, m.X.data(), owned_bufs);
        clSetKernelArg(kgeo, 1, sizeof(cl_mem), &Xd);
    }
    // Level 1 for the int8 kernels: scales and block values (host arrays alive until the next clFinish).
    static bool l1_scales(const OclTet4Level *tl, std::vector<float> &sdi, std::vector<float> &sd)
    {
        const std::ptrdiff_t n = tl->n1;
        sdi.resize((size_t)n); sd.resize((size_t)n);
        bool ok = true;
#pragma omp parallel for schedule(static) reduction(&& : ok)
        for (std::ptrdiff_t i = 0; i < n; i++) {
            const double di = tl->dinv1[i];
            sdi[i] = di > 0 ? (float)std::sqrt(di) : 0.0f;
            sd[i] = sdi[i] > 0 ? 1.0f / sdi[i] : 0.0f;
            double a = 0;
            for (std::ptrdiff_t k = tl->a1ptr[i]; k < tl->a1ptr[i + 1]; k++) if (tl->a1col[k] == i) a += tl->a1val[k];
            ok = ok && (di == 0 || std::fabs(a * di - 1) < 1e-4); // the kernels take the scaled diagonal as 1
        }
        return ok;
    }
    void t4_long_vals(const OclTet4Level *tl, std::vector<float> &lval) const
    {
        lval.clear();
        for (int32_t I : t4_lrows_h) lval.insert(lval.end(), tl->bval + 9 * (size_t)tl->bptr[I], tl->bval + 9 * (size_t)tl->bptr[I + 1]);
    }

    ~OclDev()
    {
        if (g.kprof && !kprof_ev.empty()) {
            clFinish(g.q);
            struct Stat { double ms = 0; int cnt = 0; };
            std::map<std::string, Stat> st;
            double tot_ms = 0;
            for (auto &kv : kprof_ev) {
                cl_ulong t0 = 0, t1 = 0;
                clGetEventProfilingInfo(kv.second, CL_PROFILING_COMMAND_START, sizeof t0, &t0, nullptr);
                clGetEventProfilingInfo(kv.second, CL_PROFILING_COMMAND_END, sizeof t1, &t1, nullptr);
                char nm[128] = {0};
                clGetKernelInfo(kv.first, CL_KERNEL_FUNCTION_NAME, sizeof nm, nm, nullptr);
                cl_program prg = nullptr;
                clGetKernelInfo(kv.first, CL_KERNEL_PROGRAM, sizeof prg, &prg, nullptr);
                std::string key(nm);
                if (prg == g.p_apply64 || prg == g.p_mm64 || prg == g.p_q64) key += "_f64";
                const double ms = (t1 >= t0) ? 1e-6 * (double)(t1 - t0) : 0.0;
                st[key].ms += ms; st[key].cnt++; tot_ms += ms;
                clReleaseEvent(kv.second);
                clReleaseKernel(kv.first);
            }
            std::vector<std::pair<double, std::pair<std::string, int>>> rows;
            for (auto &kv : st) rows.push_back({kv.second.ms, {kv.first, kv.second.cnt}});
            std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            std::fprintf(stderr, "kprof: total GPU kernel time %.2f ms (%zu launches)\n", tot_ms, kprof_ev.size());
            for (auto &r : rows)
                std::fprintf(stderr, "  %-24s %7.2f ms  (%4d calls, %6.1f us/call)\n",
                             r.second.first.c_str(), r.first, r.second.second, 1e3 * r.first / std::max(1, r.second.second));
        }
        if (pin && hb) clEnqueueUnmapMemObject(g.q, pin, hb, 0, nullptr, nullptr);
        drop_coarse();
        for (cl_kernel k : owned_kers) if (k) clReleaseKernel(k);
        for (cl_mem b : owned_bufs) if (b) dev_release(b);
    }

    void launch(cl_kernel k, size_t gsz, size_t off, const size_t *lsz)
    {
        cl_event ev = nullptr;
        if (clEnqueueNDRangeKernel(g.q, k, 1, off ? &off : nullptr, &gsz, lsz, 0, nullptr, g.kprof ? &ev : nullptr) != CL_SUCCESS) bad = true;
        else if (g.kprof && ev) { clRetainKernel(k); kprof_ev.push_back({k, ev}); }
    }

    // gsz items of a kernel without a work-group size of its own. Left to itself the driver takes a divisor of gsz, and a
    // count like the prime 73597 then runs in groups of ONE item (NVIDIA A16: 2.5x the solve time). So the bulk goes in
    // groups of g.lws (or of the most this kernel allows on this device) and the rest in one short group.
    void run(cl_kernel k, size_t gsz, size_t off = 0)
    {
        if (!g.lws || gsz < 4096 || gsz % g.lws == 0) { launch(k, gsz, off, nullptr); return; }
        size_t &wg = ker_wg[k];
        if (!wg && (clGetKernelWorkGroupInfo(k, g.dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, nullptr) != CL_SUCCESS || !wg)) wg = g.lws;
        const size_t lws = std::min(g.lws, wg), rest = gsz % lws, bulk = gsz - rest;
        launch(k, bulk, off, &lws);
        if (!rest) return;
        launch(k, rest, off + bulk, &rest);
    }

    // Element kernel ke in passes of fe_part elements, each followed by its node gather kg (arguments ia, ia + 1 = first
    // element and number of elements when there is more than one pass). Argument ie of ke = first element, 0 at the start.
    void run_parts(cl_kernel ke, cl_uint ie, cl_kernel kga, cl_uint ia)
    {
        if (fe_part >= E) { run(ke, E); run(kga, N); return; }
        for (size_t e0 = 0; e0 < E; e0 += fe_part) {
            const size_t ne = std::min(fe_part, E - e0);
            const cl_int a = (cl_int)e0, b = (cl_int)ne;
            clSetKernelArg(ke, ie, 4, &a);
            run(ke, ne, e0);
            clSetKernelArg(kga, ia, 4, &a); clSetKernelArg(kga, ia + 1, 4, &b);
            run(kga, N);
        }
    }

    void run_l(cl_kernel k, size_t gsz, size_t lsz)
    {
        cl_event ev = nullptr;
        if (clEnqueueNDRangeKernel(g.q, k, 1, nullptr, &gsz, &lsz, 0, nullptr, g.kprof ? &ev : nullptr) != CL_SUCCESS) bad = true;
        else if (g.kprof && ev) { clRetainKernel(k); kprof_ev.push_back({k, ev}); }
    }

    // Last step of a sum: the G2 partial sums into the device scalars.
    void red2(cl_kernel k)
    {
        if (red_tree) run_l(k, G2, G2);
        else run(k, 1);
    }

    void dot_rz()
    {
        if (wg_small) run_l(k_dwg_rz, 256, 256);
        else { run_l(k_dwg_rz, 4096, 64); red2(k_red2_rz); }
    }
    void dot_pAp_energy()
    {
        if (wg_small) run_l(k_dwg_pAp, 256, 256);
        else { run_l(k_dwg_pAp, 4096, 64); red2(k_red2_1e); }
    }
    void dot_pp()
    {
        if (wg_small) run_l(k_dwg_pp, 256, 256);
        else { run_l(k_dwg_pp, 4096, 64); red2(k_red2_5); }
    }
    void cg_upd()
    {
        if (wg_small) run_l(k_uwg, 256, 256);
        else { run_l(k_uwg, 4096, 64); red2(k_red2_2); }
    }

    void elem_force32(cl_mem u_in)
    {
        clSetKernelArg(kf, 6, sizeof(cl_mem), &u_in);
        run(kf, E);
    }

    void step_f32_body(float c1, float c2, bool do_exp, bool next_exp = false)
    {
        if (rm.ident) {
            elem_force32(d);
            clSetKernelArg(kc, 0, 4, &c1);
            clSetKernelArg(kc, 1, 4, &c2);
            run(kc, N);
        } else {
            if (do_exp) run(kexp, N);
            elem_force32(rm.u32);
            if (next_exp && k_rfcb_exp) {
                clSetKernelArg(k_gcrb_exp, 0, 4, &c1);
                clSetKernelArg(k_gcrb_exp, 1, 4, &c2);
                run(k_gcrb_exp, N);
                clSetKernelArg(k_rfcb_exp, 0, 4, &c1);
                clSetKernelArg(k_rfcb_exp, 1, 4, &c2);
                run_l(k_rfcb_exp, 256, 256);
            } else {
                clSetKernelArg(k_gcrb, 0, 4, &c1);
                clSetKernelArg(k_gcrb, 1, 4, &c2);
                run(k_gcrb, N);
                if (rm.R) {
                    clSetKernelArg(k_rfcb, 0, 4, &c1);
                    clSetKernelArg(k_rfcb, 1, 4, &c2);
                    run_l(k_rfcb, rm.R * 256, 256);
                }
            }
        }
    }

    void step_f32(float c1, float c2) { step_f32_body(c1, c2, true, false); }

    void post_f64_gather(float c1p1, float c2)
    {
        if (rm.ident) {
            clSetKernelArg(k_post64, 0, 4, &c1p1);
            clSetKernelArg(k_post64, 1, 4, &c2);
            run(k_post64, N);
        } else {
            clSetKernelArg(k_post64_rb, 0, 4, &c1p1);
            clSetKernelArg(k_post64_rb, 1, 4, &c2);
            run(k_post64_rb, N);
            if (rm.R) {
                clSetKernelArg(k_rfpost64, 0, 4, &c1p1);
                clSetKernelArg(k_rfpost64, 1, 4, &c2);
                run_l(k_rfpost64, rm.R * 256, 256);
            }
        }
    }

    // Float32 masked operator apply: D.r = mask A_f32 (mask D.d)
    void apply32()
    {
        if (!rm.ident) run(kexp, N);
        elem_force32(rm.ident ? d : rm.u32);
        if (rm.ident) run(k_gn32, N);
        else {
            run(k_gm32rb, N);
            if (rm.R) run_l(k_rfm32, rm.R * 256, 256);
        }
    }

    // Fused outer-CG float32 apply: D.cap64 = mask A_f32 (mask D.cp64) — always uses full float32 fe32 for clean CG conjugacy
    void apply32_f64_io(bool d_ready = false)
    {
        cl_kernel kfe = kf_f32 ? kf_f32 : kf;
        if (rm.ident) {
            if (!d_ready) run(k_to_f_p, n);
            clSetKernelArg(kfe, 6, sizeof(cl_mem), &d);
            run(kfe, E);
            run(k_gm32_64, N);
        } else {
            run(k_exp64_32, N);
            clSetKernelArg(kfe, 6, sizeof(cl_mem), &rm.u32);
            run(kfe, E);
            run(k_gm32_64_rb, N);
            if (rm.R) run_l(k_rfm32_64, rm.R * 256, 256);
        }
    }

    // Float64 operator apply: out_vec = A in_vec (branch-free affine/curved split)
    void apply64(cl_mem in_vec, cl_mem out_vec)
    {
        if (rm.ident) {
            clSetKernelArg(k_kf64, 6, sizeof(cl_mem), &in_vec);
            clSetKernelArg(k_kg64, 4, sizeof(cl_mem), &out_vec);
            run_parts(k_kf64, 10, k_kg64, 5);
        } else {
            clSetKernelArg(k_exp64, 5, sizeof(cl_mem), &in_vec);
            run(k_exp64, N);
            clSetKernelArg(k_kf64, 6, sizeof(cl_mem), &rm.u64);
            clSetKernelArg(k_gm64rb, 7, sizeof(cl_mem), &out_vec);
            run_parts(k_kf64, 10, k_gm64rb, 8);
            if (rm.R) {
                clSetKernelArg(k_rfm64, 9, sizeof(cl_mem), &out_vec);
                run_l(k_rfm64, rm.R * 256, 256);
            }
        }
    }

    // One CG iteration after the preconditioner. f32: A p in float.
    void cg_step(bool f32)
    {
        dot_rz(); // r'z -> sc[3] = beta, sc[0] = rz_new
        // p = z + sc[3]*p; Ap = A p (fused xpay+to_f32 when ident && f32)
        if (f32 && rm.ident) {
            run(k_xpay_f32, n);
            apply32_f64_io(true);
        } else {
            run(k_xpay, n);
            if (f32) apply32_f64_io(false);
            else apply64(cp64, cap64);
        }
        dot_pAp_energy(); // p'Ap -> sc[1] + fused energy update -> sc[4,6,7]
        cg_upd();         // x += a p; r -= a Ap; r'r -> sc[2]
    }

    // Recompute gdel and the affine geometry and dinv on the device; rigid ref/rot diagonals computed
    // on the host thread over only slave-touching elements while the GPU runs geo+diag.
    void bind_geo()
    {
        clSetKernelArg(kgeo, 2, sizeof(cl_mem), &gdel);
        if (kf) clSetKernelArg(kf, 4, sizeof(cl_mem), &gdel);
        if (kf_f32) clSetKernelArg(kf_f32, 4, sizeof(cl_mem), &gdel);
        if (k_kf64) clSetKernelArg(k_kf64, 4, sizeof(cl_mem), &gdel);
        if (kdg) clSetKernelArg(kdg, 2, sizeof(cl_mem), &gdel);
    }

    // reuse_slots (warm update): one geometry pass with the delta slots of the last design and no wait. After the next wait
    // for the queue, geo_miss_h != 0 means that an element without a slot has become curved: call again without reuse_slots.
    void compute_geo_and_diag(const Model &m, bool reuse_slots = false)
    {
        // Stiffness factor of each element (a series, series.cpp): it scales the Gauss weight, as Model::wdet on the CPU.
        // Without factors the kernel reads the one 1.0 for every element (stride 0).
        // With several materials (never a series) stiff is the table that OclFront filled.
        const cl_int fstep = m.stiff.empty() ? 0 : 1;
        static const double one = 1.0;
        if (stiff && fstep && !stiff_all) drop(stiff);
        if (!stiff) {
            stiff_all = fstep != 0;
            stiff = make_buf(stiff_all ? 8 * E : 8, stiff_all ? m.stiff.data() : &one, owned_bufs, bad);
        } else if (fstep && clEnqueueWriteBuffer(g.q, stiff, CL_FALSE, 0, 8 * E, m.stiff.data(), 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
        clSetKernelArg(kgeo, 10, sizeof(cl_mem), &stiff);
        clSetKernelArg(kgeo, 11, sizeof fstep, &fstep);
        auto diag = [&]() {
            cl_kernel kga = rm.ident ? kgd : kg;
            if (use_b3) run_parts(kdg, 7, kga, 4);
            else { run(kdg, E); run(kga, N); }
            run(kdi, rm.ident && !use_b3 ? n : rm.Q);
        };
        const bool one_pass = reuse_slots && gdel && gidx_h.size() == E;
        if (one_pass) {
            const cl_int both = 2;
            clSetKernelArg(kgeo, 8, sizeof both, &both);
            run(kgeo, E);
            diag();
            if (clEnqueueReadBuffer(g.q, geo_miss, CL_FALSE, 0, 4, &geo_miss_h, 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
        } else {
            geo_miss_h = 0;
            if (clEnqueueWriteBuffer(g.q, geo_miss, CL_FALSE, 0, 4, &geo_miss_h, 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
            // pass 0: one-point geometry + affinity flags; then every element that is not affine in float64 gets a slot
            // in the delta buffer gdel (re-sized only when a warm update has more curved elements than fit). The float32
            // affinity test is looser, so a float32-curved element is float64-curved too and has a slot.
            cl_int md = 0;
            clSetKernelArg(kgeo, 8, sizeof md, &md);
            run(kgeo, E);
            aff_h.resize(E);
            if (clEnqueueReadBuffer(g.q, is_aff64, CL_TRUE, 0, E, aff_h.data(), 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
            bool chg = gidx_h.size() != E;
            gidx_h.resize(E);
            // When nearly all elements are curved (rounded node coordinates do that), every element gets a slot: a shape
            // change then never needs new slots.
            const bool all = 10 * (size_t)std::count(aff_h.begin(), aff_h.end(), 0) >= 9 * E;
            int32_t nc = 0;
            for (size_t e = 0; e < E; e++) {
                const int32_t sl = aff_h[e] && !all ? -1 : nc++;
                if (gidx_h[e] != sl) { gidx_h[e] = sl; chg = true; }
            }
            if (!gdel || (size_t)nc > geo_cap) {
                drop(gdel);
                geo_cap = std::max<size_t>(std::min(E, (size_t)nc + (size_t)nc / 16), 1);
                gdel = make_buf(120 * geo_cap, nullptr, owned_bufs, bad);
                bind_geo();
            }
            if (chg && clEnqueueWriteBuffer(g.q, gidx, CL_FALSE, 0, 4 * E, gidx_h.data(), 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
            md = 1;
            clSetKernelArg(kgeo, 8, sizeof md, &md);
            run(kgeo, E);
            diag();
        }
        // Compute exact rigid-body ref/rot diagonal entries on this host thread in parallel with GPU work above
        if (!rm.ident && rm.R > 0 && !rb_elems.empty()) {
            const int nslots = (int)rj_host.size();
            std::vector<double> rbd(3 * (size_t)nslots, 0.0);
            double dN4[120], xe[30], ji_e[36], wd_e[4], G[30];
            fs_tet10_ref_grads4(dN4);
            for (int32_t e : rb_elems) {
                double lam, mu;
                m.elem_lame(e, lam, mu);
                const double lm = lam + mu;
                const int *c = &m.tets[10 * (size_t)e];
                int slots[10], nsl = 0;
                for (int a = 0; a < 10; a++) {
                    const int nd = c[a], qn = m.qn[nd];
                    const double *xp = &m.X[3 * (size_t)nd];
                    xe[3 * a] = xp[0]; xe[3 * a + 1] = xp[1]; xe[3 * a + 2] = xp[2];
                    auto add_sl = [&](int sl) {
                        if (sl < 0) return;
                        for (int z = 0; z < nsl; z++) if (slots[z] == sl) return;
                        slots[nsl++] = sl;
                    };
                    if (qn < 0) {
                        const auto &s = m.slaves[m.slave_of[nd]];
                        add_sl(rb_q2slot[s.ref_q]); add_sl(rb_q2slot[s.rot_q]);
                    } else if (rb_is_q[qn]) {
                        add_sl(rb_q2slot[qn]);
                    }
                }
                fs_tet10_geom_t(dN4, xe, ji_e, wd_e);
                for (int g_pt = 0; g_pt < 4; g_pt++) {
                    const double *dN = dN4 + 30 * g_pt, *ji = ji_e + 9 * g_pt, w = wd_e[g_pt] * (fstep ? m.stiff[(size_t)e] : 1.0);
                    for (int a = 0; a < 10; a++)
                        for (int i = 0; i < 3; i++)
                            G[3 * a + i] = dN[3 * a] * ji[i] + dN[3 * a + 1] * ji[3 + i] + dN[3 * a + 2] * ji[6 + i];
                    for (int z = 0; z < nsl; z++) {
                        const int sl = slots[z], qnode = rj_host[sl];
                        if (!m.is_rot[qnode]) {
                            double S[3] = {0, 0, 0};
                            for (int a = 0; a < 10; a++) {
                                const int nd = c[a], qn = m.qn[nd];
                                const bool hit = (qn == qnode) || (qn < 0 && m.slaves[m.slave_of[nd]].ref_q == qnode);
                                if (hit) { S[0] += G[3 * a]; S[1] += G[3 * a + 1]; S[2] += G[3 * a + 2]; }
                            }
                            const double gg = mu * (S[0] * S[0] + S[1] * S[1] + S[2] * S[2]);
                            rbd[3 * sl + 0] += w * (lm * S[0] * S[0] + gg);
                            rbd[3 * sl + 1] += w * (lm * S[1] * S[1] + gg);
                            rbd[3 * sl + 2] += w * (lm * S[2] * S[2] + gg);
                        } else {
                            double M[3][3] = {{0}};
                            for (int a = 0; a < 10; a++) {
                                const int nd = c[a];
                                if (m.qn[nd] >= 0) continue;
                                const auto &s = m.slaves[m.slave_of[nd]];
                                if (s.rot_q != qnode) continue;
                                for (int cc = 0; cc < 3; cc++)
                                    for (int mm = 0; mm < 3; mm++) M[cc][mm] += s.r[cc] * G[3 * a + mm];
                            }
                            auto energy = [&](const double H[3][3]) {
                                const double tr = H[0][0] + H[1][1] + H[2][2];
                                const double d2 = H[0][0]*H[0][0] + H[1][1]*H[1][1] + H[2][2]*H[2][2];
                                const double s01 = H[0][1] + H[1][0], s02 = H[0][2] + H[2][0], s12 = H[1][2] + H[2][1];
                                return w * (lam * tr * tr + mu * (2.0 * d2 + s01 * s01 + s02 * s02 + s12 * s12));
                            };
                            { double H[3][3] = {{0,0,0}, {M[2][0],M[2][1],M[2][2]}, {-M[1][0],-M[1][1],-M[1][2]}}; rbd[3 * sl + 0] += energy(H); }
                            { double H[3][3] = {{-M[2][0],-M[2][1],-M[2][2]}, {0,0,0}, {M[0][0],M[0][1],M[0][2]}}; rbd[3 * sl + 1] += energy(H); }
                            { double H[3][3] = {{M[1][0],M[1][1],M[1][2]}, {-M[0][0],-M[0][1],-M[0][2]}, {0,0,0}}; rbd[3 * sl + 2] += energy(H); }
                        }
                    }
                }
            }
            rb_dinv.resize(3 * (size_t)nslots);
            rb_dinv3.assign(use_b3 ? 6 * (size_t)nslots : 0, 0.0f);
            rb_diag3.assign(use_b3 ? 6 * (size_t)nslots : 0, 0.0f);
            for (int sl = 0; sl < nslots; sl++) {
                const size_t p0 = 3 * (size_t)rj_host[sl];
                for (int i = 0; i < 3; i++) {
                    const bool okd = !fixb[p0 + i] && (rbd[3 * sl + i] > 0.0);
                    rb_dinv[3 * sl + i] = okd ? (float)(1.0 / rbd[3 * sl + i]) : 0.0f;
                    if (use_b3) {
                        rb_dinv3[6 * sl + i] = rb_dinv[3 * sl + i];
                        rb_diag3[6 * sl + i] = okd ? (float)rbd[3 * sl + i] : 0.0f;
                    }
                }
                if (clEnqueueWriteBuffer(g.q, dinv, CL_FALSE, 4 * p0, 12, &rb_dinv[3 * sl], 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
                if (use_b3) {
                    if (clEnqueueWriteBuffer(g.q, dinv3, CL_FALSE, 8 * p0, 24, &rb_dinv3[6 * sl], 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
                    if (clEnqueueWriteBuffer(g.q, diag3, CL_FALSE, 8 * p0, 24, &rb_diag3[6 * sl], 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
                }
            }
        }
    }

    // Zero-sync GPU Lanczos (default 6 steps on D^-1 A in D inner product; FS_OCL_LANCZOS sets their number, 1 to 8).
    void estimate_lmax_gpu(double &lmax_out, double &lmin_out)
    {
        const int n_lz = std::getenv("FS_OCL_LANCZOS") ? std::max(1, std::min(8, std::atoi(std::getenv("FS_OCL_LANCZOS")))) : 6;
        if (wg_small) {
            run_l(k_lz_init, 256, 256);
            for (int k = 0; k < n_lz; k++) {
                apply32();
                const cl_int ki = (cl_int)k;
                clSetKernelArg(k_lz_dot, 1, 4, &ki);
                run_l(k_lz_dot, 256, 256);
                if (k + 1 < n_lz) {
                    clSetKernelArg(k_lz_step, 1, 4, &ki);
                    run_l(k_lz_step, 256, 256);
                }
            }
        } else {
            run_l(k_lz_init, 4096, 64);
            run(k_lz_init_done, 1);
            for (int k = 0; k < n_lz; k++) {
                apply32();
                run_l(k_lz_dot, 4096, 64);
                const cl_int ki = (cl_int)k;
                clSetKernelArg(k_lz_al, 0, 4, &ki);
                run(k_lz_al, 1);
                if (k + 1 < n_lz) {
                    clSetKernelArg(k_lz_step, 1, 4, &ki);
                    run_l(k_lz_step, 4096, 64);
                    run(k_lz_be, 1);
                }
            }
        }
        double h_lz[20] = {0};
        if (clEnqueueReadBuffer(g.q, lz, CL_TRUE, 0, 160, h_lz, 0, nullptr, nullptr) != CL_SUCCESS) bad = true;
        double al[8], be[8];
        int m = 0;
        for (int k = 0; k < n_lz; k++) {
            if (k > 0 && !(h_lz[12 + k - 1] > 0.0)) break;
            al[m] = h_lz[4 + k];
            if (k > 0) be[m - 1] = h_lz[12 + k - 1];
            m++;
        }
        double lo_e = 0.0, hi_e = 0.0;
        for (int i = 0; i < m; i++) {
            lo_e = std::max(lo_e, al[i]);
            hi_e = std::max(hi_e, al[i] + (i ? std::fabs(be[i - 1]) : 0.0) + (i + 1 < m ? std::fabs(be[i]) : 0.0));
        }
        for (int it = 0; it < 60 && m > 0; it++) {
            const double xm = 0.5 * (lo_e + hi_e);
            int below = 0; double dv = 1.0;
            for (int i = 0; i < m; i++) {
                dv = al[i] - xm - (i ? be[i - 1] * be[i - 1] / dv : 0.0);
                if (dv == 0.0) dv = 1e-300;
                below += dv < 0.0;
            }
            if (below == m) hi_e = xm; else lo_e = xm;
        }
        const double lam = (m > 0 && hi_e > 0.0) ? 0.5 * (lo_e + hi_e) : 3.2;
        const double hi = std::getenv("FS_PMG_HIGHER") ? std::atof(std::getenv("FS_PMG_HIGHER")) : 1.15;
        const double lo = std::getenv("FS_PMG_LOWER") ? std::atof(std::getenv("FS_PMG_LOWER")) : 0.1;
        lmax_out = hi * lam;
        lmin_out = lo * lmax_out;
        if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: ocl gpu lmax %.6g (%d lanczos steps)\n", lam, m);
    }
};

// ---------------------------------------------------------------- OclFront (parallel with CPU tet4 setup)
OclFront::OclFront(const MfOp &A, Pmg *from, int keep)
{
    if (!g.on) return;
    const Model &m = A.m;
    const bool need_lmax = !(from && (keep & 2) && from->lmax > 0);
    t_start_s = std::chrono::duration<double>(clk::now().time_since_epoch()).count();
    OclPmg *ofrom = dynamic_cast<OclPmg *>(from);
    if (ofrom && ofrom->dv && ofrom->dv->N == (size_t)m.n_nodes && ofrom->dv->E == (size_t)m.n_elems && ofrom->dv->n == (size_t)m.nq() && !ofrom->dv->mat && m.single_material) {
        // Warm update: reuse design A's device buffers & kernels; upload only X (and rigid r vectors) and recompute geo+diag on GPU
        dv = std::move(ofrom->dv);
        reused_dv = true;
        th = Helper([this, &m, need_lmax]() {
            try {
                const auto tf0 = clk::now();
                OclDev &D = *dv;
                D.set_lame(m);
                std::vector<float> srf; // alive until the wait at the end of the pass below
                std::vector<double> srd;
                if (!D.rm.ident && !m.slaves.empty()) {
                    const size_t S = m.slaves.size();
                    srf.assign(3 * S + 3, 0.0f);
                    srd.assign(3 * S + 3, 0.0);
                    for (size_t s = 0; s < S; s++)
                        for (int i = 0; i < 3; i++) { srf[3 * s + i] = (float)m.slaves[s].r[i]; srd[3 * s + i] = m.slaves[s].r[i]; }
                    if (clEnqueueWriteBuffer(g.q, D.rm.sr32, CL_FALSE, 0, 4 * srf.size(), srf.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
                    if (clEnqueueWriteBuffer(g.q, D.rm.sr64, CL_FALSE, 0, 8 * srd.size(), srd.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
                }
                for (int pass = 0; pass < 2; pass++) {
                    D.upload_X(m);
                    D.compute_geo_and_diag(m, pass == 0);
                    D.scr_drop(D.Xd);
                    if (need_lmax && !D.bad) D.estimate_lmax_gpu(lmax_dev, lmin_dev);
                    else clFinish(g.q);
                    if (!D.geo_miss_h) break;
                }
                t_front_work_s = secs(tf0);
            } catch (const std::exception &ex) { err = ex.what(); }
        });
        return;
    }
    dv.reset(new OclDev);
    th = Helper([this, &m, need_lmax]() {
        try {
            // What needs no device comes first: the driver is still starting (its queue takes 0.6 to 0.9 s)
            const auto th0 = clk::now();
            OclDev &D = *dv;
            const size_t N = (size_t)m.n_nodes, E = (size_t)m.n_elems, n = (size_t)m.nq();
            D.N = N; D.E = E; D.n = n;
            D.fixb.resize(n);
#pragma omp parallel for schedule(static)
            for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)n; i++) D.fixb[i] = m.fixed[i] ? 1 : 0;
            qpack::PatchConn16 pc; // the upload does not block: alive until compute_geo_and_diag has waited for the queue
            const auto t_pc = clk::now();
            if (conn16()) qpack::pack_conn16(E, 10, m.tets.data(), pc);
            const double ms_pc = 1e3 * secs(t_pc);
            RigidMapDev::Host rh;
            D.rm.host(m, rh);
            if (!D.rm.ident && D.rm.R > 0) D.rigid_elems(m, rh.rjv);
            const double host_s = secs(th0);
            join_cl();
            const bool multi = !m.single_material;
            if (g.err.empty() && !g.made) { // the init thread has left them out
                const auto tp = clk::now();
                programs();
                g.t_init += secs(tp);
            }
            if (multi && g.err.empty()) mm_programs(g.err);
            const auto tf0 = clk::now();
            t_driver_s = secs(th0) - host_s;
            if (!g.err.empty()) { err = "--backend ocl: " + g.err; return; }
            const cl_program p_el = multi ? g.p_mm : g.p_apply, p_el64 = multi ? g.p_mm64 : g.p_apply64; // the kernels that read the material
            auto buf = [&](size_t bytes, const void *p) { return make_buf(bytes, p, D.owned_bufs, D.bad); };
            auto ker = [&](cl_program prg, const char *nm) { return make_ker(prg, nm, D.owned_kers, D.bad); };

            // Build node-element incidence directly on GPU (saves ~22 ms serial CPU + 21.5 MB PCIe on 1M DOF)
            D.use_fe16 = (E >= 50000) && (!std::getenv("FS_OCL_FE16") || std::atoi(std::getenv("FS_OCL_FE16")) != 0);
            D.use_b3 = !std::getenv("FS_BLOCK_JACOBI") || std::atoi(std::getenv("FS_BLOCK_JACOBI")) != 0;
            const bool gpu_inc = (E >= 4000) && (!std::getenv("FS_OCL_GPU_INC") || std::atoi(std::getenv("FS_OCL_GPU_INC")) != 0);
            if (conn16()) {
                D.tets = buf(pc.bytes(), pc.a.data());
                if (std::getenv("FS_PROF"))
                    std::fprintf(stderr, "prof: uint16 connectivity: %zu patches, %zu wide, %.1f MB instead of %.1f, packed in %.1f ms\n", pc.npatch, pc.nwide,
                                 (double)pc.bytes() / 1048576.0, 40.0 * (double)E / 1048576.0, ms_pc);
            } else D.tets = buf(40 * E, m.tets.data());
            D.x = buf(4 * n, nullptr);
            D.r = buf(4 * n, nullptr);
            D.d = buf(4 * n, nullptr);
            std::vector<int32_t> ptr, inc; // inc: the elements at each node, packed e << 4 | a
            if (gpu_inc) {
                D.ptr = buf(4 * (N + 1), nullptr);
                D.inc = buf(40 * E, nullptr);
                D.wsum = buf(1024, nullptr);
                const cl_int zero_i = 0, n10 = (cl_int)(10 * E), plen = (cl_int)(N + 1), Ei = (cl_int)E;
                const cl_int chunk = (cl_int)(((N + 1) + 65535) / 65536);
                if (clEnqueueFillBuffer(g.q, D.ptr, &zero_i, 4, 0, 4 * (N + 1), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
                cl_kernel kcnt = ker(g.p_apply, "inc_count");
                clSetKernelArg(kcnt, 0, 4, &n10); clSetKernelArg(kcnt, 1, sizeof(cl_mem), &D.tets); clSetKernelArg(kcnt, 2, sizeof(cl_mem), &D.ptr);
                D.run(kcnt, 10 * E);
                cl_kernel ks1 = ker(g.p_apply, "inc_scan1");
                clSetKernelArg(ks1, 0, 4, &plen); clSetKernelArg(ks1, 1, 4, &chunk); clSetKernelArg(ks1, 2, sizeof(cl_mem), &D.ptr); clSetKernelArg(ks1, 3, sizeof(cl_mem), &D.wsum);
                D.run_l(ks1, 65536, 256);
                cl_kernel ks2 = ker(g.p_apply, "inc_scan2");
                clSetKernelArg(ks2, 0, sizeof(cl_mem), &D.wsum);
                D.run_l(ks2, 256, 256);
                cl_kernel ks3 = ker(g.p_apply, "inc_scan3");
                clSetKernelArg(ks3, 0, 4, &plen); clSetKernelArg(ks3, 1, 4, &chunk); clSetKernelArg(ks3, 2, sizeof(cl_mem), &D.ptr); clSetKernelArg(ks3, 3, sizeof(cl_mem), &D.wsum); clSetKernelArg(ks3, 4, sizeof(cl_mem), &D.x);
                D.run_l(ks3, 65536, 256);
                cl_kernel ksc = ker(g.p_apply, "inc_scatter");
                clSetKernelArg(ksc, 0, 4, &Ei); clSetKernelArg(ksc, 1, sizeof(cl_mem), &D.tets);
                clSetKernelArg(ksc, 2, sizeof(cl_mem), &D.x); clSetKernelArg(ksc, 3, sizeof(cl_mem), &D.inc);
                D.run(ksc, E);
            } else {
                ptr.assign(N + 1, 0); inc.resize(10 * E);
                for (size_t k = 0; k < 10 * E; k++) ptr[m.tets[k] + 1]++;
                for (size_t k = 0; k < N; k++) ptr[k + 1] += ptr[k];
                std::vector<int32_t> at(ptr.begin(), ptr.end() - 1);
                for (size_t e = 0; e < E; e++)
                    for (int a = 0; a < 10; a++) inc[at[m.tets[10 * e + (size_t)a]]++] = ((int32_t)e << 4) | a;
                D.ptr = buf(4 * (N + 1), ptr.data());
                D.inc = buf(40 * E, inc.data());
            }
            D.dinv = buf(4 * n, nullptr);
            if (D.use_b3) {
                D.diag3 = buf(8 * n, nullptr);
                D.dinv3 = buf(8 * n, nullptr);
            }
            D.d_fix = buf(n, D.fixb.data());
            D.gidx = buf(4 * E, nullptr); // gdel is sized to the curved elements in compute_geo_and_diag
            D.geo_lo = buf(40 * E, nullptr); // geo32_aff + geo_lo = the float64 one-point geometry
            D.geo32_aff = buf(40 * E, nullptr);
            D.is_aff32 = buf(E, nullptr);
            D.is_aff64 = buf(E, nullptr);
            // one element-force scratch buffer aliased as fe64 / fe32 / fe16: every writer kernel is followed
            // directly by its own gather on the one in-order queue, so nothing has to survive in one view while another
            // is written; only fe64 is in owned_bufs (the aliases must not be released twice)
            // float32 forces need 120 bytes an element; float64 forces and the 3x3 diagonal blocks need 240, so a larger model
            // runs those in two passes over half of the elements, unless the memory of one pass is small beside what is free
            const char *fp1 = std::getenv("FS_OCL_FE_ONE"); // share of the free budget that one pass may take (0: always split)
            const double free_b = (double)g.dev_budget - (double)g.dev_live.load();
            const bool one = 240.0 * (double)E <= (fp1 ? std::atof(fp1) : 0.05) * free_b && (!g.dev_max_alloc || 240 * E <= g.dev_max_alloc);
            D.fe_part = E > 40000 && !one ? (E + 1) / 2 : E;
            D.fe_bytes = std::max<size_t>(120 * E, 240 * D.fe_part);
            D.fe64 = buf(D.fe_bytes, nullptr);
            D.fe32 = D.fe64;
            if (D.use_fe16) D.fe16 = D.fe64;

            // Rigid body map (both float32 and float64) + cached slave-touching element list for fast host rigid diag
            D.rm.upload(m, rh, true, D.owned_bufs, D.bad);

            // Geometry + diagonal kernels (kept on OclDev for zero-alloc warm-deck reuse)
            const float lamf = (float)m.lam, muf = (float)m.mu;
            std::vector<uint8_t> mat_h; // these four: alive until the queue was waited for (compute_geo_and_diag)
            std::vector<double> mu_r, l64;
            std::vector<float> l32;
            if (multi) {
                std::vector<int> at(m.materials.size(), -1);
                mat_h.resize(E);
                for (size_t e = 0; e < E; e++) {
                    int &k = at[(size_t)m.elem_mat[e]];
                    if (k < 0) {
                        const auto &mp = m.materials[(size_t)m.elem_mat[e]];
                        k = (int)mu_r.size();
                        mu_r.push_back(mp.mu / m.mu);
                        l64.push_back(mp.lam * (m.mu / mp.mu));
                        l32.push_back((float)l64.back());
                    }
                    mat_h[e] = (uint8_t)k;
                }
                D.mat = buf(E, mat_h.data());
                D.stiff = buf(8 * mu_r.size(), mu_r.data());
                D.lamt64 = buf(8 * l64.size(), l64.data());
                D.lamt32 = buf(4 * l32.size(), l32.data());
            }
            auto mat_args = [&](cl_kernel k, cl_uint first, cl_mem tab) { // the last arguments under MULTI_MAT
                if (!multi) return;
                clSetKernelArg(k, first, sizeof(cl_mem), &D.mat);
                clSetKernelArg(k, first + 1, sizeof(cl_mem), &tab);
            };
            D.kgeo = ker(p_el64, "tet10_geo_split");
            if (multi) clSetKernelArg(D.kgeo, 12, sizeof(cl_mem), &D.mat);
            clSetKernelArg(D.kgeo, 0, sizeof(cl_mem), &D.tets);
            clSetKernelArg(D.kgeo, 2, sizeof(cl_mem), &D.gdel);
            clSetKernelArg(D.kgeo, 3, sizeof(cl_mem), &D.geo_lo);
            clSetKernelArg(D.kgeo, 4, sizeof(cl_mem), &D.geo32_aff);
            clSetKernelArg(D.kgeo, 5, sizeof(cl_mem), &D.is_aff32);
            clSetKernelArg(D.kgeo, 6, sizeof(cl_mem), &D.is_aff64);
            clSetKernelArg(D.kgeo, 7, sizeof(cl_mem), &D.gidx);
            D.geo_miss = buf(4, nullptr);
            clSetKernelArg(D.kgeo, 9, sizeof(cl_mem), &D.geo_miss);

            // Contiguous Morton-ordered affine-aware float32 element force + V-cycle kernels (64B int16 fe16 when use_fe16)
            cl_mem f_fe = D.use_fe16 ? D.fe16 : D.fe32;
            const cl_int e_first = 0; // of the element kernels that can run in passes (run_parts)
            auto make_kf = [&](const char *name, cl_mem *fe) {
                cl_kernel k = ker(p_el, name);
                clSetKernelArg(k, 0, 4, &lamf); clSetKernelArg(k, 1, 4, &muf);
                clSetKernelArg(k, 2, sizeof(cl_mem), &D.tets); clSetKernelArg(k, 3, sizeof(cl_mem), &D.geo32_aff);
                clSetKernelArg(k, 4, sizeof(cl_mem), &D.gdel); clSetKernelArg(k, 5, sizeof(cl_mem), &D.is_aff32);
                clSetKernelArg(k, 6, sizeof(cl_mem), D.rm.ident ? &D.d : &D.rm.u32);
                clSetKernelArg(k, 7, sizeof(cl_mem), fe);
                clSetKernelArg(k, 8, sizeof(cl_mem), &D.gidx);
                if (fe != &D.fe16) clSetKernelArg(k, 9, 4, &e_first);
                mat_args(k, fe == &D.fe16 ? 9 : 10, D.lamt32);
                return k;
            };
            D.kf = make_kf(D.use_fe16 ? "tet10_elem_force_aff_i16" : "tet10_elem_force_aff", D.use_fe16 ? &D.fe16 : &D.fe32);
            if (D.use_fe16) D.kf_f32 = make_kf("tet10_elem_force_aff", &D.fe32);
            cl_mem d_sm = D.use_b3 ? D.dinv3 : D.dinv;
            D.kc = ker(g.p_apply, D.use_b3 ? (D.use_fe16 ? "node_gather_cheb_i16_b3" : "node_gather_cheb_b3")
                                           : (D.use_fe16 ? "node_gather_cheb_i16" : "node_gather_cheb"));
            D.ksd = ker(g.p_apply, D.use_b3 ? "scaled_dinv_b3" : "scaled_dinv");
            D.kzero = ker(g.p_apply, "zero");
            D.kadd = ker(g.p_mg, "add");
            clSetKernelArg(D.kc, 2, sizeof(cl_mem), &D.ptr); clSetKernelArg(D.kc, 3, sizeof(cl_mem), &D.inc);
            clSetKernelArg(D.kc, 4, sizeof(cl_mem), &f_fe); clSetKernelArg(D.kc, 5, sizeof(cl_mem), &d_sm);
            clSetKernelArg(D.kc, 6, sizeof(cl_mem), &D.x); clSetKernelArg(D.kc, 7, sizeof(cl_mem), &D.r); clSetKernelArg(D.kc, 8, sizeof(cl_mem), &D.d);
            clSetKernelArg(D.ksd, 1, sizeof(cl_mem), &d_sm); clSetKernelArg(D.ksd, 2, sizeof(cl_mem), &D.r); clSetKernelArg(D.ksd, 3, sizeof(cl_mem), &D.d);
            clSetKernelArg(D.kzero, 0, sizeof(cl_mem), &D.x);
            clSetKernelArg(D.kadd, 0, sizeof(cl_mem), &D.d); clSetKernelArg(D.kadd, 1, sizeof(cl_mem), &D.x);
            D.kdg = ker(p_el, D.use_b3 ? "tet10_elem_diag3" : "tet10_elem_diag");
            clSetKernelArg(D.kdg, 0, 4, &lamf); clSetKernelArg(D.kdg, 1, 4, &muf);
            clSetKernelArg(D.kdg, 2, sizeof(cl_mem), &D.gdel); clSetKernelArg(D.kdg, 3, sizeof(cl_mem), D.use_b3 ? &D.fe64 : &D.fe32);
            clSetKernelArg(D.kdg, 4, sizeof(cl_mem), &D.geo32_aff); clSetKernelArg(D.kdg, 5, sizeof(cl_mem), &D.is_aff32);
            clSetKernelArg(D.kdg, 6, sizeof(cl_mem), &D.gidx);
            if (D.use_b3) clSetKernelArg(D.kdg, 7, 4, &e_first);
            mat_args(D.kdg, D.use_b3 ? 8 : 7, D.lamt32);
            if (D.rm.ident) {
                D.k_gn32 = ker(g.p_q, D.use_fe16 ? "node_gather_mask_i16" : "node_gather_mask");
                cl_mem ga[5] = {D.ptr, D.inc, f_fe, D.dinv, D.r};
                for (int i = 0; i < 5; i++) clSetKernelArg(D.k_gn32, i, sizeof(cl_mem), &ga[i]);
                D.k_gpre1 = ker(g.p_q, D.use_fe16 ? "node_gather_pre1_i16" : "node_gather_pre1");
                for (int i = 0; i < 5; i++) clSetKernelArg(D.k_gpre1, i, sizeof(cl_mem), &ga[i]);
                if (D.use_b3) {
                    D.kgd = ker(g.p_apply, D.fe_part < E ? "node_gather6_part" : "node_gather6");
                    cl_mem gda[4] = {D.ptr, D.inc, D.fe64, D.diag3};
                    for (int i = 0; i < 4; i++) clSetKernelArg(D.kgd, i, sizeof(cl_mem), &gda[i]);
                    D.kdi = ker(g.p_q64, "diag3_to_dinv3_id");
                    clSetKernelArg(D.kdi, 0, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.kdi, 1, sizeof(cl_mem), &D.diag3);
                    clSetKernelArg(D.kdi, 2, sizeof(cl_mem), &D.dinv3);
                    clSetKernelArg(D.kdi, 3, sizeof(cl_mem), &D.dinv);
                } else {
                    D.kgd = ker(g.p_apply, "node_gather");
                    cl_mem gda[4] = {D.ptr, D.inc, D.fe32, D.r};
                    for (int i = 0; i < 4; i++) clSetKernelArg(D.kgd, i, sizeof(cl_mem), &gda[i]);
                    D.kdi = ker(g.p_q, "diag_to_dinv_id");
                    clSetKernelArg(D.kdi, 0, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.kdi, 1, sizeof(cl_mem), &D.r);
                    clSetKernelArg(D.kdi, 2, sizeof(cl_mem), &D.dinv);
                }
            } else {
                D.kexp = ker(g.p_q, "expand_q");
                D.kg = ker(g.p_apply, !D.use_b3 ? "node_gather" : D.fe_part < E ? "node_gather6_part" : "node_gather6");
                D.k_gcrb = ker(g.p_q, D.use_b3 ? (D.use_fe16 ? "node_gather_cheb_rb_i16_b3" : "node_gather_cheb_rb_b3")
                                               : (D.use_fe16 ? "node_gather_cheb_rb_i16" : "node_gather_cheb_rb"));
                D.k_rfcb = ker(g.p_q, "rigid_finish_cheb");
                D.k_gm32rb = ker(g.p_q, D.use_fe16 ? "node_gather_mask_rb_i16" : "node_gather_mask_rb");
                D.k_rfm32 = ker(g.p_q, "rigid_finish_mask");
                D.k_gpre1_rb = ker(g.p_q, D.use_fe16 ? "node_gather_pre1_rb_i16" : "node_gather_pre1_rb");
                D.k_rfpre1 = ker(g.p_q, "rigid_finish_pre1");
                cl_mem ea[7] = {D.rm.map, D.rm.sref, D.rm.srot, D.rm.sr32, D.dinv, D.d, D.rm.u32};
                for (int i = 0; i < 7; i++) clSetKernelArg(D.kexp, i, sizeof(cl_mem), &ea[i]);
                cl_mem ga[4] = {D.ptr, D.inc, D.use_b3 ? D.fe64 : D.fe32, D.use_b3 ? D.rm.y64 : D.rm.y32};
                for (int i = 0; i < 4; i++) clSetKernelArg(D.kg, i, sizeof(cl_mem), &ga[i]);
                cl_mem gc[10] = {D.ptr, D.inc, f_fe, D.rm.map, D.rm.rslot, d_sm, D.rm.y32, D.x, D.r, D.d};
                for (int i = 0; i < 10; i++) clSetKernelArg(D.k_gcrb, 2 + i, sizeof(cl_mem), &gc[i]);
                cl_mem rf[12] = {D.rm.rj, D.rm.keep, D.rm.xptr, D.rm.xs, D.rm.isrot, D.rm.snode, D.rm.sr32, D.rm.y32, D.dinv, D.x, D.r, D.d};
                for (int i = 0; i < 12; i++) clSetKernelArg(D.k_rfcb, 2 + i, sizeof(cl_mem), &rf[i]);
                if (D.rm.R > 0 && D.rm.R <= 16) {
                    D.k_gcrb_exp = ker(g.p_q, D.use_b3 ? (D.use_fe16 ? "node_gather_cheb_rb_exp_i16_b3" : "node_gather_cheb_rb_exp_b3")
                                                       : (D.use_fe16 ? "node_gather_cheb_rb_exp_i16" : "node_gather_cheb_rb_exp"));
                    for (int i = 0; i < 10; i++) clSetKernelArg(D.k_gcrb_exp, 2 + i, sizeof(cl_mem), &gc[i]);
                    clSetKernelArg(D.k_gcrb_exp, 12, sizeof(cl_mem), &D.rm.u32);
                    D.k_rfcb_exp = ker(g.p_q, "rigid_finish_cheb_exp");
                    const cl_int rRi = (cl_int)D.rm.R, rSi = (cl_int)D.rm.S;
                    clSetKernelArg(D.k_rfcb_exp, 2, 4, &rRi);
                    clSetKernelArg(D.k_rfcb_exp, 3, 4, &rSi);
                    cl_mem rfe[15] = {D.rm.rj, D.rm.keep, D.rm.xptr, D.rm.xs, D.rm.isrot, D.rm.snode, D.rm.sref, D.rm.srot,
                                      D.rm.sr32, D.rm.y32, D.dinv, D.x, D.r, D.d, D.rm.u32};
                    for (int i = 0; i < 15; i++) clSetKernelArg(D.k_rfcb_exp, 4 + i, sizeof(cl_mem), &rfe[i]);
                }
                cl_mem gm[8] = {D.ptr, D.inc, f_fe, D.rm.map, D.rm.rslot, D.dinv, D.rm.y32, D.r};
                for (int i = 0; i < 8; i++) {
                    clSetKernelArg(D.k_gm32rb, i, sizeof(cl_mem), &gm[i]);
                    clSetKernelArg(D.k_gpre1_rb, i, sizeof(cl_mem), &gm[i]);
                }
                cl_mem fm[10] = {D.rm.rj, D.rm.keep, D.rm.xptr, D.rm.xs, D.rm.isrot, D.rm.snode, D.rm.sr32, D.rm.y32, D.dinv, D.r};
                for (int i = 0; i < 10; i++) {
                    clSetKernelArg(D.k_rfm32, i, sizeof(cl_mem), &fm[i]);
                    clSetKernelArg(D.k_rfpre1, i, sizeof(cl_mem), &fm[i]);
                }
                if (D.use_b3) {
                    D.kdi = ker(g.p_q64, "diag3_to_dinv3");
                    clSetKernelArg(D.kdi, 0, sizeof(cl_mem), &D.rm.keep);
                    clSetKernelArg(D.kdi, 1, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.kdi, 2, sizeof(cl_mem), &D.rm.y64);
                    clSetKernelArg(D.kdi, 3, sizeof(cl_mem), &D.diag3);
                    clSetKernelArg(D.kdi, 4, sizeof(cl_mem), &D.dinv3);
                    clSetKernelArg(D.kdi, 5, sizeof(cl_mem), &D.dinv);
                } else {
                    D.kdi = ker(g.p_q, "diag_to_dinv");
                    clSetKernelArg(D.kdi, 0, sizeof(cl_mem), &D.rm.keep);
                    clSetKernelArg(D.kdi, 1, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.kdi, 2, sizeof(cl_mem), &D.rm.y32);
                    clSetKernelArg(D.kdi, 3, sizeof(cl_mem), &D.dinv);
                }
            }
            D.upload_X(m);
            D.compute_geo_and_diag(m);
            D.scr_drop(D.Xd);

            // Float64 outer CG buffers & kernels (always built: works on plain AND singular models)
            D.cx64 = buf(8 * n, nullptr);
            D.cr64 = buf(8 * n, nullptr);
            D.cp64 = buf(8 * n, nullptr);
            // cz64 and cap64 share one vector: z is dead once p = z + beta p is formed, Ap is dead after the x/r
            // update and the residual replacement, and no kernel takes both (only cz64 is in owned_bufs)
            // diag3 has the same size and is only read by the setup (dinv3, Lanczos), before CG writes z
            D.cz64 = D.use_b3 ? D.diag3 : buf(8 * n, nullptr);
            D.cap64 = D.cz64;
            D.cb64 = buf(8 * n, nullptr);
            D.sc = buf(64, nullptr);
            D.part1 = buf(8 * (size_t)OclDev::G1, nullptr);
            D.part2 = buf(8 * (size_t)OclDev::G2, nullptr);
            D.lz = buf(160, nullptr);
            D.k_to_f_p = ker(g.p_q64, "to_float_mask");
            D.k_mask_d = ker(g.p_q64, "mask_d64");
            D.k_warm_xr = ker(g.p_q64, "warm_scale_xr");
            const double lamd = m.lam, mud = m.mu;
            D.k_kf64 = ker(p_el64, "tet10_elem_force_aff");
            mat_args(D.k_kf64, 11, D.lamt64);
            clSetKernelArg(D.k_kf64, 0, 8, &lamd); clSetKernelArg(D.k_kf64, 1, 8, &mud);
            clSetKernelArg(D.k_kf64, 2, sizeof(cl_mem), &D.tets); clSetKernelArg(D.k_kf64, 3, sizeof(cl_mem), &D.geo32_aff);
            clSetKernelArg(D.k_kf64, 4, sizeof(cl_mem), &D.gdel); clSetKernelArg(D.k_kf64, 5, sizeof(cl_mem), &D.is_aff64);
            clSetKernelArg(D.k_kf64, 6, sizeof(cl_mem), D.rm.ident ? &D.cp64 : &D.rm.u64);
            clSetKernelArg(D.k_kf64, 7, sizeof(cl_mem), &D.fe64);
            clSetKernelArg(D.k_kf64, 8, sizeof(cl_mem), &D.gidx);
            clSetKernelArg(D.k_kf64, 9, sizeof(cl_mem), &D.geo_lo);
            clSetKernelArg(D.k_kf64, 10, 4, &e_first);
            if (D.rm.ident) {
                D.k_kg64 = ker(g.p_q64, D.fe_part < E ? "node_gather_mask_part" : "node_gather_mask");
                cl_mem ga[5] = {D.ptr, D.inc, D.fe64, D.dinv, D.cap64};
                for (int i = 0; i < 5; i++) clSetKernelArg(D.k_kg64, i, sizeof(cl_mem), &ga[i]);
                D.k_pre1_id = ker(g.p_q64, D.use_b3 ? "pre_init_deg1_id_b3" : "pre_init_deg1_id");
                clSetKernelArg(D.k_pre1_id, 1, sizeof(cl_mem), &d_sm);
                clSetKernelArg(D.k_pre1_id, 2, sizeof(cl_mem), &D.cr64);
                clSetKernelArg(D.k_pre1_id, 3, sizeof(cl_mem), &D.r);
                clSetKernelArg(D.k_pre1_id, 4, sizeof(cl_mem), &D.x);
                D.k_pre2_id = ker(g.p_q64, D.use_b3 ? "pre_init_deg2_id_b3" : "pre_init_deg2_id");
                clSetKernelArg(D.k_pre2_id, 1, sizeof(cl_mem), &d_sm);
                clSetKernelArg(D.k_pre2_id, 2, sizeof(cl_mem), &D.cr64);
                clSetKernelArg(D.k_pre2_id, 3, sizeof(cl_mem), &D.r);
                clSetKernelArg(D.k_pre2_id, 4, sizeof(cl_mem), &D.x);
                clSetKernelArg(D.k_pre2_id, 5, sizeof(cl_mem), &D.d);
                D.k_post64 = ker(g.p_q64, D.use_b3 ? (D.use_fe16 ? "node_gather_post_f64_i16_b3" : "node_gather_post_f64_b3")
                                                   : (D.use_fe16 ? "node_gather_post_f64_i16" : "node_gather_post_f64"));
                cl_mem pa64[8] = {D.ptr, D.inc, f_fe, d_sm, D.x, D.r, D.d, D.cz64};
                for (int i = 0; i < 8; i++) clSetKernelArg(D.k_post64, 2 + i, sizeof(cl_mem), &pa64[i]);
                D.k_gm32_64 = ker(g.p_q64, "node_gather_mask_f32_to_f64");
                cl_mem g3264[5] = {D.ptr, D.inc, D.fe32, D.dinv, D.cap64};
                for (int i = 0; i < 5; i++) clSetKernelArg(D.k_gm32_64, i, sizeof(cl_mem), &g3264[i]);
            } else {
                D.k_exp64 = ker(g.p_q64, "expand_q");
                D.k_gm64rb = ker(g.p_q64, D.fe_part < E ? "node_gather_mask_rb_part" : "node_gather_mask_rb");
                D.k_rfm64 = ker(g.p_q64, "rigid_finish_mask");
                D.k_pre_rb = ker(g.p_q64, D.use_b3 ? "pre_init_exp_rb_b3" : "pre_init_exp_rb");
                D.k_post64_rb = ker(g.p_q64, D.use_b3 ? (D.use_fe16 ? "node_gather_post_f64_rb_i16_b3" : "node_gather_post_f64_rb_b3")
                                                      : (D.use_fe16 ? "node_gather_post_f64_rb_i16" : "node_gather_post_f64_rb"));
                D.k_rfpost64 = ker(g.p_q64, "rigid_finish_post_f64");
                D.k_exp64_32 = ker(g.p_q64, "expand_q_f64_to_f32");
                D.k_gm32_64_rb = ker(g.p_q64, "node_gather_mask_f32_to_f64_rb");
                D.k_rfm32_64 = ker(g.p_q64, "rigid_finish_mask_f32_to_f64");
                cl_mem ea[7] = {D.rm.map, D.rm.sref, D.rm.srot, D.rm.sr64, D.dinv, D.cp64, D.rm.u64};
                for (int i = 0; i < 7; i++) clSetKernelArg(D.k_exp64, i, sizeof(cl_mem), &ea[i]);
                cl_mem gm[8] = {D.ptr, D.inc, D.fe64, D.rm.map, D.rm.rslot, D.dinv, D.rm.y64, D.cap64};
                for (int i = 0; i < 8; i++) clSetKernelArg(D.k_gm64rb, i, sizeof(cl_mem), &gm[i]);
                cl_mem fm[10] = {D.rm.rj, D.rm.keep, D.rm.xptr, D.rm.xs, D.rm.isrot, D.rm.snode, D.rm.sr64, D.rm.y64, D.dinv, D.cap64};
                for (int i = 0; i < 10; i++) clSetKernelArg(D.k_rfm64, i, sizeof(cl_mem), &fm[i]);
                if (D.use_b3) {
                    cl_mem pre[11] = {D.rm.map, D.rm.sref, D.rm.srot, D.rm.sr32, D.dinv, D.dinv3, D.cr64, D.r, D.x, D.d, D.rm.u32};
                    for (int i = 0; i < 11; i++) clSetKernelArg(D.k_pre_rb, 2 + i, sizeof(cl_mem), &pre[i]);
                } else {
                    cl_mem pre[10] = {D.rm.map, D.rm.sref, D.rm.srot, D.rm.sr32, D.dinv, D.cr64, D.r, D.x, D.d, D.rm.u32};
                    for (int i = 0; i < 10; i++) clSetKernelArg(D.k_pre_rb, 2 + i, sizeof(cl_mem), &pre[i]);
                }
                cl_mem po[11] = {D.ptr, D.inc, f_fe, D.rm.map, D.rm.rslot, d_sm, D.rm.y32, D.x, D.r, D.d, D.cz64};
                for (int i = 0; i < 11; i++) clSetKernelArg(D.k_post64_rb, 2 + i, sizeof(cl_mem), &po[i]);
                cl_mem rpo[13] = {D.rm.rj, D.rm.keep, D.rm.xptr, D.rm.xs, D.rm.isrot, D.rm.snode, D.rm.sr32, D.rm.y32, D.dinv, D.x, D.r, D.d, D.cz64};
                for (int i = 0; i < 13; i++) clSetKernelArg(D.k_rfpost64, 2 + i, sizeof(cl_mem), &rpo[i]);
                cl_mem e63[7] = {D.rm.map, D.rm.sref, D.rm.srot, D.rm.sr32, D.dinv, D.cp64, D.rm.u32};
                for (int i = 0; i < 7; i++) clSetKernelArg(D.k_exp64_32, i, sizeof(cl_mem), &e63[i]);
                cl_mem gm36[8] = {D.ptr, D.inc, D.fe32, D.rm.map, D.rm.rslot, D.dinv, D.rm.y32, D.cap64};
                for (int i = 0; i < 8; i++) clSetKernelArg(D.k_gm32_64_rb, i, sizeof(cl_mem), &gm36[i]);
                cl_mem fm36[10] = {D.rm.rj, D.rm.keep, D.rm.xptr, D.rm.xs, D.rm.isrot, D.rm.snode, D.rm.sr32, D.rm.y32, D.dinv, D.cap64};
                for (int i = 0; i < 10; i++) clSetKernelArg(D.k_rfm32_64, i, sizeof(cl_mem), &fm36[i]);
            }
            clSetKernelArg(D.k_to_f_p, 0, sizeof(cl_mem), &D.dinv);
            clSetKernelArg(D.k_to_f_p, 1, sizeof(cl_mem), &D.cp64);
            clSetKernelArg(D.k_to_f_p, 2, sizeof(cl_mem), &D.d);
            clSetKernelArg(D.k_mask_d, 0, sizeof(cl_mem), &D.dinv);

            const cl_int nn = (cl_int)n, G1 = OclDev::G1, G2 = OclDev::G2;
            D.k_dot_pAp = ker(g.p_cg, "dot_part");
            clSetKernelArg(D.k_dot_pAp, 0, 4, &nn); clSetKernelArg(D.k_dot_pAp, 1, 4, &G1);
            clSetKernelArg(D.k_dot_pAp, 2, sizeof(cl_mem), &D.cp64); clSetKernelArg(D.k_dot_pAp, 3, sizeof(cl_mem), &D.cap64);
            clSetKernelArg(D.k_dot_pAp, 4, sizeof(cl_mem), &D.part1);
            D.k_red1 = ker(g.p_cg, "reduce_stage");
            clSetKernelArg(D.k_red1, 0, 4, &G1); clSetKernelArg(D.k_red1, 1, 4, &G2);
            clSetKernelArg(D.k_red1, 2, sizeof(cl_mem), &D.part1); clSetKernelArg(D.k_red1, 3, sizeof(cl_mem), &D.part2);
            auto make_rf = [&](int slot) {
                cl_kernel k = ker(D.red_tree ? g.p_q64 : g.p_cg, D.red_tree ? "reduce_tree" : "reduce_final");
                cl_int sl = slot;
                clSetKernelArg(k, 0, 4, &G2); clSetKernelArg(k, 1, 4, &sl);
                clSetKernelArg(k, 2, sizeof(cl_mem), &D.part2); clSetKernelArg(k, 3, sizeof(cl_mem), &D.sc);
                return k;
            };
            D.k_red2_1 = make_rf(1); D.k_red2_2 = make_rf(2); D.k_red2_3 = make_rf(3); D.k_red2_5 = make_rf(5);
            D.k_red2_1e = ker(g.p_q64, D.red_tree ? "reduce_tree_energy" : "reduce_final_energy");
            clSetKernelArg(D.k_red2_1e, 0, 4, &G2);
            clSetKernelArg(D.k_red2_1e, 1, sizeof(cl_mem), &D.part2);
            clSetKernelArg(D.k_red2_1e, 2, sizeof(cl_mem), &D.sc);
            D.k_red2_rz = ker(g.p_q64, D.red_tree ? "reduce_tree_rz" : "reduce_final_rz");
            clSetKernelArg(D.k_red2_rz, 0, 4, &G2);
            clSetKernelArg(D.k_red2_rz, 1, sizeof(cl_mem), &D.part2);
            clSetKernelArg(D.k_red2_rz, 2, sizeof(cl_mem), &D.sc);
            const size_t wg_thr = std::getenv("FS_OCL_WG_SMALL") ? (size_t)std::atoll(std::getenv("FS_OCL_WG_SMALL")) : 65536;
            D.wg_small = (n <= wg_thr);
            const cl_int Qi = (cl_int)D.rm.Q;
            if (D.wg_small) {
                if (D.use_b3) {
                    D.k_lz_init = ker(g.p_q64, "lanczos_init_wg1_b3");
                    clSetKernelArg(D.k_lz_init, 0, 4, &Qi); clSetKernelArg(D.k_lz_init, 1, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.k_lz_init, 2, sizeof(cl_mem), &D.dinv); clSetKernelArg(D.k_lz_init, 3, sizeof(cl_mem), &D.diag3);
                    clSetKernelArg(D.k_lz_init, 4, sizeof(cl_mem), &D.d); clSetKernelArg(D.k_lz_init, 5, sizeof(cl_mem), &D.x);
                    clSetKernelArg(D.k_lz_init, 6, sizeof(cl_mem), &D.lz);
                    D.k_lz_step = ker(g.p_q64, "lanczos_step_be_wg1_b3");
                    clSetKernelArg(D.k_lz_step, 0, 4, &Qi); clSetKernelArg(D.k_lz_step, 2, sizeof(cl_mem), &D.dinv3);
                    clSetKernelArg(D.k_lz_step, 3, sizeof(cl_mem), &D.diag3); clSetKernelArg(D.k_lz_step, 4, sizeof(cl_mem), &D.r);
                    clSetKernelArg(D.k_lz_step, 5, sizeof(cl_mem), &D.d); clSetKernelArg(D.k_lz_step, 6, sizeof(cl_mem), &D.x);
                    clSetKernelArg(D.k_lz_step, 7, sizeof(cl_mem), &D.lz);
                } else {
                    D.k_lz_init = ker(g.p_q64, "lanczos_init_wg1");
                    clSetKernelArg(D.k_lz_init, 0, 4, &nn); clSetKernelArg(D.k_lz_init, 1, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.k_lz_init, 2, sizeof(cl_mem), &D.dinv); clSetKernelArg(D.k_lz_init, 3, sizeof(cl_mem), &D.d);
                    clSetKernelArg(D.k_lz_init, 4, sizeof(cl_mem), &D.x); clSetKernelArg(D.k_lz_init, 5, sizeof(cl_mem), &D.lz);
                    D.k_lz_step = ker(g.p_q64, "lanczos_step_be_wg1");
                    clSetKernelArg(D.k_lz_step, 0, 4, &nn); clSetKernelArg(D.k_lz_step, 2, sizeof(cl_mem), &D.dinv);
                    clSetKernelArg(D.k_lz_step, 3, sizeof(cl_mem), &D.r); clSetKernelArg(D.k_lz_step, 4, sizeof(cl_mem), &D.d);
                    clSetKernelArg(D.k_lz_step, 5, sizeof(cl_mem), &D.x); clSetKernelArg(D.k_lz_step, 6, sizeof(cl_mem), &D.lz);
                }
                D.k_lz_dot = ker(g.p_q64, "lanczos_dot_al_wg1");
                clSetKernelArg(D.k_lz_dot, 0, 4, &nn); clSetKernelArg(D.k_lz_dot, 2, sizeof(cl_mem), &D.r);
                clSetKernelArg(D.k_lz_dot, 3, sizeof(cl_mem), &D.d); clSetKernelArg(D.k_lz_dot, 4, sizeof(cl_mem), &D.lz);
            } else {
                if (D.use_b3) {
                    D.k_lz_init = ker(g.p_q64, "lanczos_init_b3");
                    clSetKernelArg(D.k_lz_init, 0, 4, &Qi); clSetKernelArg(D.k_lz_init, 1, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.k_lz_init, 2, sizeof(cl_mem), &D.dinv); clSetKernelArg(D.k_lz_init, 3, sizeof(cl_mem), &D.diag3);
                    clSetKernelArg(D.k_lz_init, 4, sizeof(cl_mem), &D.d); clSetKernelArg(D.k_lz_init, 5, sizeof(cl_mem), &D.x);
                    clSetKernelArg(D.k_lz_init, 6, sizeof(cl_mem), &D.part2);
                    D.k_lz_step = ker(g.p_q64, "lanczos_step_b3");
                    clSetKernelArg(D.k_lz_step, 0, 4, &Qi); clSetKernelArg(D.k_lz_step, 2, sizeof(cl_mem), &D.dinv3);
                    clSetKernelArg(D.k_lz_step, 3, sizeof(cl_mem), &D.diag3); clSetKernelArg(D.k_lz_step, 4, sizeof(cl_mem), &D.r);
                    clSetKernelArg(D.k_lz_step, 5, sizeof(cl_mem), &D.d); clSetKernelArg(D.k_lz_step, 6, sizeof(cl_mem), &D.x);
                    clSetKernelArg(D.k_lz_step, 7, sizeof(cl_mem), &D.lz); clSetKernelArg(D.k_lz_step, 8, sizeof(cl_mem), &D.part2);
                } else {
                    D.k_lz_init = ker(g.p_q64, "lanczos_init");
                    clSetKernelArg(D.k_lz_init, 0, 4, &nn); clSetKernelArg(D.k_lz_init, 1, sizeof(cl_mem), &D.d_fix);
                    clSetKernelArg(D.k_lz_init, 2, sizeof(cl_mem), &D.dinv); clSetKernelArg(D.k_lz_init, 3, sizeof(cl_mem), &D.d);
                    clSetKernelArg(D.k_lz_init, 4, sizeof(cl_mem), &D.x); clSetKernelArg(D.k_lz_init, 5, sizeof(cl_mem), &D.part2);
                    D.k_lz_step = ker(g.p_q64, "lanczos_step");
                    clSetKernelArg(D.k_lz_step, 0, 4, &nn); clSetKernelArg(D.k_lz_step, 2, sizeof(cl_mem), &D.dinv);
                    clSetKernelArg(D.k_lz_step, 3, sizeof(cl_mem), &D.r); clSetKernelArg(D.k_lz_step, 4, sizeof(cl_mem), &D.d);
                    clSetKernelArg(D.k_lz_step, 5, sizeof(cl_mem), &D.x); clSetKernelArg(D.k_lz_step, 6, sizeof(cl_mem), &D.lz);
                    clSetKernelArg(D.k_lz_step, 7, sizeof(cl_mem), &D.part2);
                }
                D.k_lz_init_done = ker(g.p_q64, "lanczos_init_done");
                clSetKernelArg(D.k_lz_init_done, 0, 4, &G2); clSetKernelArg(D.k_lz_init_done, 1, sizeof(cl_mem), &D.part2); clSetKernelArg(D.k_lz_init_done, 2, sizeof(cl_mem), &D.lz);
                D.k_lz_dot = ker(g.p_q64, "lanczos_dot");
                clSetKernelArg(D.k_lz_dot, 0, 4, &nn); clSetKernelArg(D.k_lz_dot, 1, sizeof(cl_mem), &D.r);
                clSetKernelArg(D.k_lz_dot, 2, sizeof(cl_mem), &D.d); clSetKernelArg(D.k_lz_dot, 3, sizeof(cl_mem), &D.part2);
                D.k_lz_al = ker(g.p_q64, "lanczos_set_alpha");
                clSetKernelArg(D.k_lz_al, 1, 4, &G2); clSetKernelArg(D.k_lz_al, 2, sizeof(cl_mem), &D.part2); clSetKernelArg(D.k_lz_al, 3, sizeof(cl_mem), &D.lz);
                D.k_lz_be = ker(g.p_q64, "lanczos_set_beta");
                clSetKernelArg(D.k_lz_be, 0, 4, &G2); clSetKernelArg(D.k_lz_be, 1, sizeof(cl_mem), &D.part2); clSetKernelArg(D.k_lz_be, 2, sizeof(cl_mem), &D.lz);
            }
            if (D.wg_small) {
                const cl_int sl1 = 1, sl3 = 3, sl5 = 5;
                D.k_dwg_rz = ker(g.p_q64, "dot_wg1");
                clSetKernelArg(D.k_dwg_rz, 0, 4, &nn); clSetKernelArg(D.k_dwg_rz, 1, 4, &sl3);
                clSetKernelArg(D.k_dwg_rz, 2, sizeof(cl_mem), &D.cr64); clSetKernelArg(D.k_dwg_rz, 3, sizeof(cl_mem), &D.cz64);
                clSetKernelArg(D.k_dwg_rz, 4, sizeof(cl_mem), &D.sc);
                D.k_dwg_pAp = ker(g.p_q64, "dot_wg1");
                clSetKernelArg(D.k_dwg_pAp, 0, 4, &nn); clSetKernelArg(D.k_dwg_pAp, 1, 4, &sl1);
                clSetKernelArg(D.k_dwg_pAp, 2, sizeof(cl_mem), &D.cp64); clSetKernelArg(D.k_dwg_pAp, 3, sizeof(cl_mem), &D.cap64);
                clSetKernelArg(D.k_dwg_pAp, 4, sizeof(cl_mem), &D.sc);
                D.k_dwg_pp = ker(g.p_q64, "dot_wg1");
                clSetKernelArg(D.k_dwg_pp, 0, 4, &nn); clSetKernelArg(D.k_dwg_pp, 1, 4, &sl5);
                clSetKernelArg(D.k_dwg_pp, 2, sizeof(cl_mem), &D.cp64); clSetKernelArg(D.k_dwg_pp, 3, sizeof(cl_mem), &D.cp64);
                clSetKernelArg(D.k_dwg_pp, 4, sizeof(cl_mem), &D.sc);
                D.k_uwg = ker(g.p_q64, "cg_upd_wg1");
                clSetKernelArg(D.k_uwg, 0, 4, &nn); clSetKernelArg(D.k_uwg, 1, sizeof(cl_mem), &D.sc);
                clSetKernelArg(D.k_uwg, 2, sizeof(cl_mem), &D.cp64); clSetKernelArg(D.k_uwg, 3, sizeof(cl_mem), &D.cap64);
                clSetKernelArg(D.k_uwg, 4, sizeof(cl_mem), &D.cx64); clSetKernelArg(D.k_uwg, 5, sizeof(cl_mem), &D.cr64);
                clSetKernelArg(D.k_uwg, 6, sizeof(cl_mem), &D.sc);
            } else {
                D.k_dwg_rz = ker(g.p_q64, "dot_wg2");
                clSetKernelArg(D.k_dwg_rz, 0, 4, &nn); clSetKernelArg(D.k_dwg_rz, 1, sizeof(cl_mem), &D.cr64);
                clSetKernelArg(D.k_dwg_rz, 2, sizeof(cl_mem), &D.cz64); clSetKernelArg(D.k_dwg_rz, 3, sizeof(cl_mem), &D.part2);
                D.k_dwg_pAp = ker(g.p_q64, "dot_wg2");
                clSetKernelArg(D.k_dwg_pAp, 0, 4, &nn); clSetKernelArg(D.k_dwg_pAp, 1, sizeof(cl_mem), &D.cp64);
                clSetKernelArg(D.k_dwg_pAp, 2, sizeof(cl_mem), &D.cap64); clSetKernelArg(D.k_dwg_pAp, 3, sizeof(cl_mem), &D.part2);
                D.k_dwg_pp = ker(g.p_q64, "dot_wg2");
                clSetKernelArg(D.k_dwg_pp, 0, 4, &nn); clSetKernelArg(D.k_dwg_pp, 1, sizeof(cl_mem), &D.cp64);
                clSetKernelArg(D.k_dwg_pp, 2, sizeof(cl_mem), &D.cp64); clSetKernelArg(D.k_dwg_pp, 3, sizeof(cl_mem), &D.part2);
                D.k_uwg = ker(g.p_q64, "cg_upd_wg2");
                clSetKernelArg(D.k_uwg, 0, 4, &nn); clSetKernelArg(D.k_uwg, 1, sizeof(cl_mem), &D.sc);
                clSetKernelArg(D.k_uwg, 2, sizeof(cl_mem), &D.cp64); clSetKernelArg(D.k_uwg, 3, sizeof(cl_mem), &D.cap64);
                clSetKernelArg(D.k_uwg, 4, sizeof(cl_mem), &D.cx64); clSetKernelArg(D.k_uwg, 5, sizeof(cl_mem), &D.cr64);
                clSetKernelArg(D.k_uwg, 6, sizeof(cl_mem), &D.part2);
            }
            clSetKernelArg(D.k_warm_xr, 0, 4, &nn); clSetKernelArg(D.k_warm_xr, 1, 4, &G1);
            clSetKernelArg(D.k_warm_xr, 3, sizeof(cl_mem), &D.cb64); clSetKernelArg(D.k_warm_xr, 4, sizeof(cl_mem), &D.cap64);
            clSetKernelArg(D.k_warm_xr, 5, sizeof(cl_mem), &D.cx64); clSetKernelArg(D.k_warm_xr, 6, sizeof(cl_mem), &D.cr64);
            clSetKernelArg(D.k_warm_xr, 7, sizeof(cl_mem), &D.part1);
            D.k_xpay = ker(g.p_q64, "cg_xpay_b");
            clSetKernelArg(D.k_xpay, 0, sizeof(cl_mem), &D.sc); clSetKernelArg(D.k_xpay, 1, sizeof(cl_mem), &D.cz64);
            clSetKernelArg(D.k_xpay, 2, sizeof(cl_mem), &D.cp64);
            if (D.rm.ident) {
                D.k_xpay_f32 = ker(g.p_q64, "cg_xpay_to_f32");
                clSetKernelArg(D.k_xpay_f32, 0, sizeof(cl_mem), &D.sc); clSetKernelArg(D.k_xpay_f32, 1, sizeof(cl_mem), &D.cz64);
                clSetKernelArg(D.k_xpay_f32, 2, sizeof(cl_mem), &D.dinv); clSetKernelArg(D.k_xpay_f32, 3, sizeof(cl_mem), &D.cp64);
                clSetKernelArg(D.k_xpay_f32, 4, sizeof(cl_mem), &D.d);
            }
            D.k_cg_resid = ker(g.p_cg, "cg_resid");
            clSetKernelArg(D.k_cg_resid, 0, 4, &nn); clSetKernelArg(D.k_cg_resid, 1, 4, &G1);
            clSetKernelArg(D.k_cg_resid, 2, sizeof(cl_mem), &D.cb64); clSetKernelArg(D.k_cg_resid, 3, sizeof(cl_mem), &D.cap64);
            clSetKernelArg(D.k_cg_resid, 4, sizeof(cl_mem), &D.cr64); clSetKernelArg(D.k_cg_resid, 5, sizeof(cl_mem), &D.part1);
            D.cg_ready = !std::getenv("FS_OCL_CG") || std::atoi(std::getenv("FS_OCL_CG")) != 0;

            // GPU lmax estimate: zero-sync 6-step Lanczos on D^-1 A
            if (need_lmax && !D.bad) D.estimate_lmax_gpu(lmax_dev, lmin_dev);
            else clFinish(g.q);
            if (!D.cg_ready && !std::getenv("FS_OCL_NOPIN")) {
                cl_int e = 0;
                D.pin = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 4 * n, nullptr, &e);
                if (!e) {
                    {
                        const long long c = g.pin_live.fetch_add((long long)(4 * n)) + (long long)(4 * n);
                        long long pk = g.pin_peak.load();
                        while (c > pk && !g.pin_peak.compare_exchange_weak(pk, c)) {}
                    }
                    D.owned_bufs.push_back(D.pin);
                    D.hb = (float *)clEnqueueMapBuffer(g.q, D.pin, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, 4 * n, 0, nullptr, nullptr, &e);
                }
                if (e) D.hb = nullptr;
            }
            if (!D.cg_ready && !D.hb) { D.hbv.resize(n); D.hb = D.hbv.data(); }
            t_front_work_s = host_s + secs(tf0);
        } catch (const std::exception &ex) {
            err = ex.what();
        }
    });
}

void OclFront::join()
{
    if (th.joinable()) th.join();
}

OclFront::~OclFront()
{
    join();
}

void OclFront::join_and_account()
{
    if (joined) return;
    joined = true;
    const double t_before = std::chrono::duration<double>(clk::now().time_since_epoch()).count() - t_start_s;
    join();
    const double t_after = std::chrono::duration<double>(clk::now().time_since_epoch()).count() - t_start_s;
    if (!reused_dv) g.t_wait += std::min(t_driver_s, std::max(0.0, t_after - std::max(t_before, t_front_work_s)));
    if (std::getenv("FS_PROF"))
        std::fprintf(stderr, "prof: ocl front=%.1f ms, before_join=%.1f ms, after_join=%.1f ms\n",
                     1e3 * t_front_work_s, 1e3 * t_before, 1e3 * t_after);
}

void OclFront::upload_warm_t4(const Coarse &co, const OclTet4Level *tl)
{
    join_and_account();
    if (!err.empty() || !dv || dv->bad || !tl) return;
    OclDev &D = *dv;
    if (!D.t4dev || tl->nb != (int)D.nb4 || tl->nc != (int)D.nc4 || tl->has_l1 != D.t4_has_l1 || D.t4_b3 != (tl->Li_tri != nullptr)) return;
    D.t4deg = tl->degree;
    D.t4al.assign(tl->al, tl->al + tl->degree);
    D.t4be.assign(tl->be, tl->be + tl->degree);
    std::vector<float> sdi, sd, srf, d1, sdi1, sd1; // host sources of the non-blocking writes (alive until the clFinish below)
    if (D.t4_b3) {
        if (clEnqueueWriteBuffer(g.q, D.t4_L, CL_FALSE, 0, 24 * D.nb4, tl->L_tri, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        if (clEnqueueWriteBuffer(g.q, D.t4_Li, CL_FALSE, 0, 24 * D.nb4, tl->Li_tri, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        if (D.t4_rp_scaled_b3) {
            const size_t nnzr = (size_t)tl->rptr[tl->n1], nnzp = (size_t)tl->pptr[tl->n];
            if (clEnqueueWriteBuffer(g.q, D.t4_rval, CL_FALSE, 0, 4 * std::max<size_t>(1, nnzr), tl->rval, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            if (clEnqueueWriteBuffer(g.q, D.t4_pval, CL_FALSE, 0, 4 * std::max<size_t>(1, nnzp), tl->pval, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        }
    } else {
        sdi.resize(D.n4); sd.resize(D.n4);
        for (size_t i = 0; i < D.n4; i++) {
            const float d4 = (float)tl->dinv[i];
            sdi[i] = d4 > 0.0f ? std::sqrt(d4) : 0.0f;
            sd[i] = sdi[i] > 0.0f ? (1.0f / sdi[i]) : 0.0f;
        }
        if (clEnqueueWriteBuffer(g.q, D.t4_sd_inv, CL_FALSE, 0, 4 * D.n4, sdi.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        if (clEnqueueWriteBuffer(g.q, D.t4_sd, CL_FALSE, 0, 4 * D.n4, sd.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    }
    if (!D.crm.ident && !co.mc.slaves.empty()) {
        const size_t S = co.mc.slaves.size();
        srf.assign(3 * S + 3, 0.0f);
        for (size_t s = 0; s < S; s++)
            for (int i = 0; i < 3; i++) srf[3 * s + i] = (float)co.mc.slaves[s].r[i];
        if (clEnqueueWriteBuffer(g.q, D.crm.sr32, CL_FALSE, 0, 4 * srf.size(), srf.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    }
    // the BSR source was freed after the cold pack: bring it back as a temporary
    std::vector<int32_t> bp = narrow32(tl->bptr, D.nb4 + 1), a1p; // host sources of the temporaries (alive until the clFinish below)
    std::vector<float> lval;
    D.t4_src_up(bp, tl);
    clSetKernelArg(D.k_t4_pack, 2, sizeof(cl_mem), &D.t4_bptr);
    clSetKernelArg(D.k_t4_pack, 3, sizeof(cl_mem), &D.t4_bcol);
    clSetKernelArg(D.k_t4_pack, 4, sizeof(cl_mem), &D.t4_bval);
    if (D.t4_nlong) {
        D.t4_long_vals(tl, lval);
        if (clEnqueueWriteBuffer(g.q, D.t4_lval, CL_FALSE, 0, 4 * lval.size(), lval.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    }
    D.run(D.k_t4_pack, D.t4_nchunk * 32);
    D.t4_src_drop();
    if (D.t4_has_l1) {
        const size_t nza1 = (size_t)tl->a1ptr[tl->n1];
        D.t4deg1 = tl->deg1;
        D.t4al1.assign(tl->al1, tl->al1 + tl->deg1);
        D.t4be1.assign(tl->be1, tl->be1 + tl->deg1);
        if (D.l1_q8) {
            if (!D.l1_scales(tl, sdi1, sd1)) D.bad = true;
            qpack::fill_block_q8(tl->a1ptr, tl->a1col, tl->a1val, sdi1.data(), D.l1q);
            if (clEnqueueWriteBuffer(g.q, D.l1_sdi, CL_FALSE, 0, 4 * D.n1_4, sdi1.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            if (clEnqueueWriteBuffer(g.q, D.l1_sd, CL_FALSE, 0, 4 * D.n1_4, sd1.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            if (clEnqueueWriteBuffer(g.q, D.l1_scol, CL_FALSE, 0, 4 * D.l1q.col.size(), D.l1q.col.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            if (clEnqueueWriteBuffer(g.q, D.l1_scl, CL_FALSE, 0, 2 * D.l1q.scl.size(), D.l1q.scl.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            if (clEnqueueWriteBuffer(g.q, D.l1_sval, CL_FALSE, 0, 4 * D.l1q.val.size(), D.l1q.val.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            if (clEnqueueWriteBuffer(g.q, D.l1_lo, CL_FALSE, 0, 4 * D.l1q.lo.size(), D.l1q.lo.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        } else {
            d1.resize(D.n1_4);
            for (size_t i = 0; i < D.n1_4; i++) d1[i] = (float)tl->dinv1[i];
            if (clEnqueueWriteBuffer(g.q, D.l1_dinv, CL_FALSE, 0, 4 * D.n1_4, d1.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            const bool l1_tmp = !D.l1_aval;
            if (l1_tmp) {
                a1p.resize(D.n1_4 + 1);
                for (size_t i = 0; i <= D.n1_4; i++) a1p[i] = (int32_t)tl->a1ptr[i];
                D.scr_off = 0;
                D.l1_aptr = D.scr_up(4 * a1p.size(), a1p.data(), D.co_bufs);
                D.l1_acol = D.scr_up(4 * std::max<size_t>(1, nza1), tl->a1col, D.co_bufs);
                D.l1_aval = D.scr_up(4 * std::max<size_t>(1, nza1), tl->a1val, D.co_bufs);
                clSetKernelArg(D.k_l1_pack, 2, sizeof(cl_mem), &D.l1_aptr);
                clSetKernelArg(D.k_l1_pack, 3, sizeof(cl_mem), &D.l1_acol);
                clSetKernelArg(D.k_l1_pack, 4, sizeof(cl_mem), &D.l1_aval);
            } else if (clEnqueueWriteBuffer(g.q, D.l1_aval, CL_FALSE, 0, 4 * std::max<size_t>(1, nza1), tl->a1val, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            D.run(D.k_l1_pack, D.l1_nchunk * 32);
            if (l1_tmp) { D.scr_drop(D.l1_aptr); D.scr_drop(D.l1_acol); D.scr_drop(D.l1_aval); }
        }
    }
    if (D.t4_dense_dev && tl->dense_inv) {
        if (clEnqueueWriteBuffer(g.q, D.c_dinv, CL_FALSE, 0, 4 * D.nc4 * D.nc4, tl->dense_inv, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    }
    if (clFinish(g.q)) D.bad = true; // wait for async make_buf writes before local vectors leave scope
    D.l1q.drop_values();
    pre_uploaded = true;
}

void OclFront::upload_cold_co_t4(const Coarse &co, const OclTet4Level *tl, bool want_t4)
{
    OclTet4Level full; // tl with the levels that are built while the first one is uploaded
    join_and_account();
    if (!err.empty() || !dv || dv->bad) return;
    OclDev &D = *dv;
    D.drop_coarse(); // an upload of another hierarchy may have come before this one
    auto buf = [&](size_t bytes, const void *p) { return make_buf(bytes, p, D.co_bufs, D.bad); };
    auto ker = [&](cl_program prg, const char *nm) { return make_ker(prg, nm, D.co_kers, D.bad); };

    // Tet10 <-> tet4 transfer on device
    D.ncn = (size_t)co.mc.n_nodes;
    NoInitVec<float> rwf(co.rw.size());
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)rwf.size(); i++) rwf[i] = (float)co.rw[i];
    D.hc.resize(3 * D.ncn);
    D.crp = buf(4 * co.rptr.size(), co.rptr.data());
    D.crc = buf(4 * std::max<size_t>(1, co.rcol.size()), co.rcol.data());
    D.crw = buf(4 * std::max<size_t>(1, rwf.size()), rwf.data());
    D.cc1 = buf(4 * co.c1.size(), co.c1.data());
    D.cc2 = buf(4 * co.c2.size(), co.c2.data());
    D.ucd = buf(12 * D.ncn, nullptr);
    D.krs = ker(g.p_q, "coarse_restrict");
    D.kpr = ker(g.p_q, "coarse_prolong");
    cl_mem ra[5] = {D.crp, D.crc, D.crw, D.r, D.ucd};
    for (int i = 0; i < 5; i++) clSetKernelArg(D.krs, i, sizeof(cl_mem), &ra[i]);
    cl_mem pa[5] = {D.cc1, D.cc2, D.ucd, D.dinv, D.d};
    for (int i = 0; i < 5; i++) clSetKernelArg(D.kpr, i, sizeof(cl_mem), &pa[i]);
    if (!D.rm.ident) {
        D.kpr_exp = ker(g.p_q, "coarse_prolong_exp_rb");
        cl_mem pe[10] = {D.rm.map, D.rm.sref, D.rm.srot, D.rm.sr32, D.cc1, D.cc2, D.ucd, D.dinv, D.d, D.rm.u32};
        for (int i = 0; i < 10; i++) clSetKernelArg(D.kpr_exp, i, sizeof(cl_mem), &pe[i]);
    }

    // Put tet4 AMG (SELL-32 Level 0 + optional Level 1 CSR32 + optional coarsest dense inverse) on device
    if (want_t4 && tl && tl->nb > 0 && tl->nc > 0) {
        D.t4dev = true;
        D.n4 = (size_t)tl->n;
        D.nb4 = (size_t)tl->nb;
        D.n1_4 = (size_t)tl->n1;
        D.t4deg = tl->degree;
        D.t4al.assign(tl->al, tl->al + tl->degree);
        D.t4be.assign(tl->be, tl->be + tl->degree);
        D.t4_has_l1 = tl->has_l1;
        const char *l1ce = std::getenv("FS_L1_CYCLES");
        D.t4_l1_cyc = l1ce ? std::max(1, std::atoi(l1ce)) : 3;

        const size_t nnzr = (size_t)tl->rptr[tl->n1];
        const size_t nnzp = (size_t)tl->pptr[tl->n];
        const std::vector<int32_t> bp = narrow32(tl->bptr, D.nb4 + 1), rp = narrow32(tl->rptr, D.n1_4 + 1), pp = narrow32(tl->pptr, D.n4 + 1);
        // SELL-32 chunk offsets with long-row split (default max_l0 = 64; FS_OCL_MAX_L0 overrides)
        // The half values need no cl_khr_fp16: vload_half and vstore_half are core OpenCL C (NVIDIA does not list the extension).
        D.t4_b3 = tl->Li_tri != nullptr && tl->L_tri != nullptr;
        D.t4_rp_scaled_b3 = D.t4_b3 && tl->rp_scaled_b3;
        D.t4_nchunk = (D.nb4 + 31) / 32;
        const cl_int max_l0 = std::getenv("FS_OCL_MAX_L0") ? std::atoi(std::getenv("FS_OCL_MAX_L0")) : 64;
        std::vector<int32_t> lrows0;
        const std::vector<int32_t> cptr = sell_chunks(bp, D.nb4, max_l0, D.t4_b3 ? 1 : 0, lrows0);
        D.t4_nlong = lrows0.size();
        const size_t tot_slots = std::max<size_t>(1, (size_t)cptr[D.t4_nchunk]);
        std::vector<float> sdi, sd, cm(D.n4);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)D.n4; i++) cm[i] = co.mc.fixed[i] ? 0.0f : 1.0f;
        if (!D.t4_b3) {
            sdi.resize(D.n4); sd.resize(D.n4);
            for (size_t i = 0; i < D.n4; i++) {
                const float d4 = (float)tl->dinv[i];
                sdi[i] = d4 > 0.0f ? std::sqrt(d4) : 0.0f;
                sd[i] = sdi[i] > 0.0f ? (1.0f / sdi[i]) : 0.0f;
            }
        }
        D.t4_src_up(bp, tl);
        std::vector<int32_t> lptr, lcol;
        std::vector<float> lval;
        if (D.t4_nlong) {
            D.t4_lrows_h = lrows0;
            lptr.assign(bp.size(), 0);
            for (int32_t I : lrows0) {
                lptr[I + 1] = bp[I + 1] - bp[I];
                lcol.insert(lcol.end(), tl->bcol + bp[I], tl->bcol + bp[I + 1]);
            }
            for (size_t i = 0; i < D.nb4; i++) lptr[i + 1] += lptr[i];
            D.t4_long_vals(tl, lval);
            D.t4_lptr = buf(4 * lptr.size(), lptr.data());
            D.t4_lcol = buf(4 * lcol.size(), lcol.data());
            D.t4_lval = buf(4 * lval.size(), lval.data());
        }
        D.t4_cptr = buf(4 * cptr.size(), cptr.data());
        const bool t4_q8 = amg_q8(0); // T4_Q8 in q.cl: row scales in t4_scol, codes and block columns in t4_sval
        if (t4_q8 && D.nb4 >= (size_t)1 << 24) fail("--backend ocl: FS_OCL_AMG_Q8 on the first level holds at most 16.7 million nodes");
        D.t4_scol = buf(t4_q8 ? 12 * D.nb4 : 128 * tot_slots, nullptr);
        D.t4_sval = buf((t4_q8 ? 512 : 576) * tot_slots, nullptr);
        if (D.t4_nlong) D.t4_lrows = buf(4 * D.t4_nlong, lrows0.data());
        if (D.t4_b3) {
            D.t4_L = buf(24 * D.nb4, tl->L_tri);
            D.t4_Li = buf(24 * D.nb4, tl->Li_tri);
        } else {
            D.t4_sd_inv = buf(4 * D.n4, sdi.data());
            D.t4_sd = buf(4 * D.n4, sd.data());
        }
        D.t4_cmask = buf(4 * D.n4, cm.data());
        D.t4_rptr = buf(4 * rp.size(), rp.data());
        D.t4_rcol = buf(4 * std::max<size_t>(1, nnzr), tl->rcol);
        D.t4_rval = buf(4 * std::max<size_t>(1, nnzr), tl->rval);
        D.t4_pptr = buf(4 * pp.size(), pp.data());
        D.t4_pcol = buf(4 * std::max<size_t>(1, nnzp), tl->pcol);
        D.t4_pval = buf(4 * std::max<size_t>(1, nnzp), tl->pval);
        D.t4_x = buf(4 * D.n4, nullptr);
        D.t4_x2 = buf(4 * D.n4, nullptr);
        D.t4_r = buf(4 * D.n4, nullptr);
        D.t4_p = buf(4 * D.n4, nullptr);
        D.t4_t = buf(4 * D.n4, nullptr);

        const cl_int nb4i = (cl_int)D.nb4;
        cl_mem t4_sdi = D.t4_b3 ? D.t4_Li : D.t4_sd_inv;
        cl_mem t4_sdl = D.t4_b3 ? D.t4_L : D.t4_sd;
        const cl_int apply_L = D.t4_rp_scaled_b3 ? 0 : 1;
        D.k_t4_pack = ker(g.p_q, t4_q8 ? (D.t4_b3 ? "bsr3_to_sell32_q8_b3" : "bsr3_to_sell32_q8") : D.t4_b3 ? "bsr3_to_sell32_h_b3" : "bsr3_to_sell32_h");
        clSetKernelArg(D.k_t4_pack, 0, 4, &nb4i);
        clSetKernelArg(D.k_t4_pack, 1, 4, &max_l0);
        clSetKernelArg(D.k_t4_pack, 2, sizeof(cl_mem), &D.t4_bptr);
        clSetKernelArg(D.k_t4_pack, 3, sizeof(cl_mem), &D.t4_bcol);
        clSetKernelArg(D.k_t4_pack, 4, sizeof(cl_mem), &D.t4_bval);
        clSetKernelArg(D.k_t4_pack, 5, sizeof(cl_mem), &t4_sdi);
        clSetKernelArg(D.k_t4_pack, 6, sizeof(cl_mem), &D.t4_cptr);
        clSetKernelArg(D.k_t4_pack, 7, sizeof(cl_mem), &D.t4_scol);
        clSetKernelArg(D.k_t4_pack, 8, sizeof(cl_mem), &D.t4_sval);
        D.run(D.k_t4_pack, D.t4_nchunk * 32);
        D.t4_src_drop();

        D.crm.build(co.mc, false, D.co_bufs, D.bad);
        D.t4_fused_long = (D.t4_nlong > 0);
        D.k_t4_R = ker(g.p_mg, "csr_matvec");
        D.k_t4_Padd = ker(g.p_q, D.t4_b3 ? (D.t4_rp_scaled_b3 ? "csr_mv_add" : "csr_mv_add_b3") : "csr_mv_add_s");
        if (D.t4_fused_long) {
            const cl_int n_sell_wgs = (cl_int)((D.t4_nchunk + 1) / 2);
            D.k_t4_sstep = ker(g.p_q, D.t4_b3 ? "sell32h_cheb_step_pp_all_b3" : "sell32h_cheb_step_pp_all");
            clSetKernelArg(D.k_t4_sstep, 0, 4, &nb4i);
            clSetKernelArg(D.k_t4_sstep, 3, 4, &n_sell_wgs);
            clSetKernelArg(D.k_t4_sstep, 4, sizeof(cl_mem), &D.t4_cptr);
            clSetKernelArg(D.k_t4_sstep, 5, sizeof(cl_mem), &D.t4_scol);
            clSetKernelArg(D.k_t4_sstep, 6, sizeof(cl_mem), &D.t4_sval);
            clSetKernelArg(D.k_t4_sstep, 7, sizeof(cl_mem), &D.t4_r);
            clSetKernelArg(D.k_t4_sstep, 9, sizeof(cl_mem), &D.t4_p);
            clSetKernelArg(D.k_t4_sstep, 11, sizeof(cl_mem), &D.t4_lrows);
            clSetKernelArg(D.k_t4_sstep, 12, sizeof(cl_mem), &D.t4_lptr);
            clSetKernelArg(D.k_t4_sstep, 13, sizeof(cl_mem), &D.t4_lcol);
            clSetKernelArg(D.k_t4_sstep, 14, sizeof(cl_mem), &D.t4_lval);
            clSetKernelArg(D.k_t4_sstep, 15, sizeof(cl_mem), &t4_sdi);
            D.k_t4_sres = ker(g.p_q, D.t4_b3 ? "sell32h_res_all_b3" : "sell32h_res_all");
            clSetKernelArg(D.k_t4_sres, 0, 4, &nb4i);
            clSetKernelArg(D.k_t4_sres, 1, 4, &n_sell_wgs);
            clSetKernelArg(D.k_t4_sres, 2, sizeof(cl_mem), &D.t4_cptr);
            clSetKernelArg(D.k_t4_sres, 3, sizeof(cl_mem), &D.t4_scol);
            clSetKernelArg(D.k_t4_sres, 4, sizeof(cl_mem), &D.t4_sval);
            clSetKernelArg(D.k_t4_sres, 5, sizeof(cl_mem), &t4_sdl);
            clSetKernelArg(D.k_t4_sres, 6, sizeof(cl_mem), &D.t4_r);
            clSetKernelArg(D.k_t4_sres, 8, sizeof(cl_mem), &D.t4_t);
            clSetKernelArg(D.k_t4_sres, 9, sizeof(cl_mem), &D.t4_lrows);
            clSetKernelArg(D.k_t4_sres, 10, sizeof(cl_mem), &D.t4_lptr);
            clSetKernelArg(D.k_t4_sres, 11, sizeof(cl_mem), &D.t4_lcol);
            clSetKernelArg(D.k_t4_sres, 12, sizeof(cl_mem), &D.t4_lval);
            clSetKernelArg(D.k_t4_sres, 13, sizeof(cl_mem), &t4_sdi);
            if (D.t4_b3) clSetKernelArg(D.k_t4_sres, 14, 4, &apply_L);
        } else {
            D.k_t4_sstep = ker(g.p_q, D.t4_b3 ? "sell32h_cheb_step_pp_b3" : "sell32h_cheb_step_pp");
            D.k_t4_sres = ker(g.p_q, D.t4_b3 ? "sell32h_res_b3" : "sell32h_res");
            clSetKernelArg(D.k_t4_sstep, 0, 4, &nb4i);
            clSetKernelArg(D.k_t4_sstep, 3, sizeof(cl_mem), &D.t4_cptr);
            clSetKernelArg(D.k_t4_sstep, 4, sizeof(cl_mem), &D.t4_scol);
            clSetKernelArg(D.k_t4_sstep, 5, sizeof(cl_mem), &D.t4_sval);
            clSetKernelArg(D.k_t4_sstep, 6, sizeof(cl_mem), &D.t4_r);
            clSetKernelArg(D.k_t4_sstep, 8, sizeof(cl_mem), &D.t4_p);
            clSetKernelArg(D.k_t4_sres, 0, 4, &nb4i);
            clSetKernelArg(D.k_t4_sres, 1, sizeof(cl_mem), &D.t4_cptr);
            clSetKernelArg(D.k_t4_sres, 2, sizeof(cl_mem), &D.t4_scol);
            clSetKernelArg(D.k_t4_sres, 3, sizeof(cl_mem), &D.t4_sval);
            clSetKernelArg(D.k_t4_sres, 4, sizeof(cl_mem), &t4_sdl);
            clSetKernelArg(D.k_t4_sres, 5, sizeof(cl_mem), &D.t4_r);
            clSetKernelArg(D.k_t4_sres, 7, sizeof(cl_mem), &D.t4_t);
            if (D.t4_b3) clSetKernelArg(D.k_t4_sres, 8, 4, &apply_L);
        }

        if (tl->finish) {
            if (clFlush(g.q) != CL_SUCCESS) D.bad = true;
            full = *tl;
            if (!tl->finish(full)) { // the caller finds another hierarchy and uploads that one
                if (clFinish(g.q)) D.bad = true;
                D.drop_coarse();
                return;
            }
            tl = &full;
        }
        D.nc4 = (size_t)tl->nc;
        const bool allow_dense = !std::getenv("FS_OCL_DENSE") || std::atoi(std::getenv("FS_OCL_DENSE")) != 0;
        D.t4_dense_dev = allow_dense && (tl->dense_inv != nullptr);
        D.c_f = buf(4 * D.nc4, nullptr);
        D.c_u = buf(4 * D.nc4, nullptr);
        D.h_cf.resize(D.nc4);
        D.h_cu.resize(D.nc4);
        if (D.t4_has_l1) {
            D.t4deg1 = tl->deg1;
            D.t4al1.assign(tl->al1, tl->al1 + tl->deg1);
            D.t4be1.assign(tl->be1, tl->be1 + tl->deg1);
            const size_t nza1 = (size_t)tl->a1ptr[tl->n1], nzr1 = (size_t)tl->r1ptr[tl->nc], nzp1 = (size_t)tl->p1ptr[tl->n1];
            const std::vector<int32_t> r1p = narrow32(tl->r1ptr, D.nc4 + 1), p1p = narrow32(tl->p1ptr, D.n1_4 + 1);
            std::vector<float> sdi1, sd1;
            const auto tq8 = clk::now();
            D.l1_q8 = amg_q8(1) && qpack::plan_block_q8(D.n1_4, tl->a1ptr, tl->a1col, D.l1q) && D.l1_scales(tl, sdi1, sd1);
            if (D.l1_q8) {
                qpack::fill_block_q8(tl->a1ptr, tl->a1col, tl->a1val, sdi1.data(), D.l1q);
                if (std::getenv("FS_PROF"))
                    std::fprintf(stderr, "prof: level 1 as int8 blocks: %zu groups of %zu rows, %zu blocks (%.0f %% full), %zu slots * 32 (%.0f %% padding), longest %d, %.1f MB, packed in %.1f ms\n",
                                 D.l1q.nbr, D.n1_4, D.l1q.blocks, 100.0 * (double)nza1 / (36.0 * (double)D.l1q.blocks), D.l1q.slots,
                                 100.0 * (32.0 * (double)D.l1q.slots / (double)D.l1q.blocks - 1), D.l1q.cptr[D.l1q.nchunk] - D.l1q.cptr[D.l1q.nchunk - 1],
                                 (double)D.l1q.bytes() / 1048576.0, 1e3 * secs(tq8));
            }
            const std::vector<float> zero1(D.n1_4 + 8, 0.0f); // the block kernels read a few entries past the end
            const cl_int max_l1 = std::getenv("FS_OCL_MAX_L1") ? std::atoi(std::getenv("FS_OCL_MAX_L1")) : 512, n1i = (cl_int)D.n1_4;
            D.l1_nchunk = D.l1_q8 ? D.l1q.nchunk : (D.n1_4 + 31) / 32;
            std::vector<int32_t> a1p, cptr1(1, 0), lrows1; // the scalar format
            if (!D.l1_q8) {
                a1p = narrow32(tl->a1ptr, D.n1_4 + 1);
                cptr1 = sell_chunks(a1p, D.n1_4, max_l1, 0, lrows1);
            }
            D.l1_nlong = lrows1.size();
            const size_t tot1 = std::max<size_t>(1, (size_t)cptr1.back());
            std::vector<float> d1(D.n1_4);
            for (size_t i = 0; i < D.n1_4; i++) d1[i] = (float)tl->dinv1[i];
            // only the SELL32 pack and the long-row kernels read the CSR: a scratch copy unless there are long rows
            auto l1b = [&](size_t bytes, const void *p) { return D.l1_nlong ? buf(bytes, p) : D.scr_up(bytes, p, D.co_bufs); };
            D.scr_off = 0;
            if (D.l1_q8) {
                D.l1_cptr = buf(4 * D.l1q.cptr.size(), D.l1q.cptr.data());
                D.l1_scol = buf(4 * D.l1q.col.size(), D.l1q.col.data());
                D.l1_sval = buf(4 * D.l1q.val.size(), D.l1q.val.data());
                D.l1_lo = buf(4 * D.l1q.lo.size(), D.l1q.lo.data());
                D.l1_x = buf(4 * D.n1_4, nullptr);
                D.l1_scl = buf(2 * D.l1q.scl.size(), D.l1q.scl.data());
                D.l1_rmeta = buf(4 * D.l1q.rmeta.size(), D.l1q.rmeta.data());
                D.l1_sd = buf(4 * D.n1_4, sd1.data());
                D.l1_sdi = buf(4 * D.n1_4, sdi1.data());
            } else {
                D.l1_aptr = l1b(4 * a1p.size(), a1p.data());
                D.l1_acol = l1b(4 * std::max<size_t>(1, nza1), tl->a1col);
                D.l1_aval = l1b(4 * std::max<size_t>(1, nza1), tl->a1val);
                D.l1_cptr = buf(4 * cptr1.size(), cptr1.data());
                D.l1_scol = buf(128 * tot1, nullptr);
                D.l1_sval = buf(128 * tot1, nullptr);
                if (D.l1_nlong) D.l1_lrows = buf(4 * D.l1_nlong, lrows1.data());
                D.l1_dinv = buf(4 * D.n1_4, d1.data());
            }
            D.l1_rptr = buf(4 * r1p.size(), r1p.data());
            D.l1_rcol = buf(4 * std::max<size_t>(1, nzr1), tl->r1col);
            D.l1_rval = buf(4 * std::max<size_t>(1, nzr1), tl->r1val);
            D.l1_pptr = buf(4 * p1p.size(), p1p.data());
            D.l1_pcol = buf(4 * std::max<size_t>(1, nzp1), tl->p1col);
            D.l1_pval = buf(4 * std::max<size_t>(1, nzp1), tl->p1val);
            D.l1_f = buf(4 * D.n1_4, nullptr);
            D.l1_u = buf(4 * zero1.size(), zero1.data());
            D.l1_u2 = buf(4 * zero1.size(), zero1.data());
            D.l1_p = buf(4 * D.n1_4, nullptr);
            D.l1_t = buf(4 * D.n1_4, nullptr);
            D.k_l1_R = ker(g.p_mg, "csr_matvec");
            if (D.l1_q8) {
                const cl_int nbri = (cl_int)D.l1q.nbr;
                D.k_l1_in = ker(g.p_q, "vec_scale");
                clSetKernelArg(D.k_l1_in, 0, sizeof(cl_mem), &D.l1_sdi);
                clSetKernelArg(D.k_l1_in, 1, sizeof(cl_mem), &D.l1_f);
                D.k_l1_zero = ker(g.p_q, "vec_zero_start");
                D.k_l1_step = ker(g.p_q, "q8b6_step");
                D.k_l1_upd = ker(g.p_q, "q8b6_update");
                D.k_l1_Padd = ker(g.p_q, "csr_mv_s");
                D.k_l1_out = ker(g.p_q, "vec_add_scale");
                cl_mem ma[5] = {D.l1_cptr, D.l1_scol, D.l1_sval, D.l1_scl, D.l1_rmeta};
                clSetKernelArg(D.k_l1_step, 0, 4, &nbri);
                clSetKernelArg(D.k_l1_upd, 0, 4, &nbri);
                for (int i = 0; i < 5; i++) {
                    clSetKernelArg(D.k_l1_step, 3 + i, sizeof(cl_mem), &ma[i]);
                    clSetKernelArg(D.k_l1_upd, 1 + i, sizeof(cl_mem), &ma[i]);
                }
                clSetKernelArg(D.k_l1_step, 8, sizeof(cl_mem), &D.l1_f);
                clSetKernelArg(D.k_l1_step, 9, sizeof(cl_mem), &D.l1_p);
                cl_mem ua[5] = {D.l1_lo, D.l1_sd, D.l1_f, D.l1_x, D.l1_t};
                for (int i = 0; i < 5; i++) clSetKernelArg(D.k_l1_upd, 6 + i, sizeof(cl_mem), &ua[i]);
                clSetKernelArg(D.k_l1_zero, 1, sizeof(cl_mem), &D.l1_f);
                clSetKernelArg(D.k_l1_zero, 2, sizeof(cl_mem), &D.l1_p);
                clSetKernelArg(D.k_l1_out, 0, sizeof(cl_mem), &D.l1_sdi);
                clSetKernelArg(D.k_l1_out, 1, sizeof(cl_mem), &D.l1_x);
            } else {
                D.k_l1_pack = ker(g.p_q, "csr_to_sell32");
                clSetKernelArg(D.k_l1_pack, 0, 4, &n1i);
                clSetKernelArg(D.k_l1_pack, 1, 4, &max_l1);
                clSetKernelArg(D.k_l1_pack, 2, sizeof(cl_mem), &D.l1_aptr);
                clSetKernelArg(D.k_l1_pack, 3, sizeof(cl_mem), &D.l1_acol);
                clSetKernelArg(D.k_l1_pack, 4, sizeof(cl_mem), &D.l1_aval);
                clSetKernelArg(D.k_l1_pack, 5, sizeof(cl_mem), &D.l1_cptr);
                clSetKernelArg(D.k_l1_pack, 6, sizeof(cl_mem), &D.l1_scol);
                clSetKernelArg(D.k_l1_pack, 7, sizeof(cl_mem), &D.l1_sval);
                D.run(D.k_l1_pack, D.l1_nchunk * 32);
                D.k_l1_zero = ker(g.p_q, "bsr3_zero_start");
                D.k_l1_step = ker(g.p_q, "csr_sell32_cheb_step_pp");
                D.k_l1_res = ker(g.p_q, "csr_sell32_res");
                D.k_l1_Padd = ker(g.p_q, "csr_mv_add");
                clSetKernelArg(D.k_l1_zero, 1, sizeof(cl_mem), &D.l1_dinv);
                clSetKernelArg(D.k_l1_zero, 2, sizeof(cl_mem), &D.l1_f);
                clSetKernelArg(D.k_l1_zero, 3, sizeof(cl_mem), &D.l1_p);
                clSetKernelArg(D.k_l1_zero, 4, sizeof(cl_mem), &D.l1_u);
                clSetKernelArg(D.k_l1_step, 0, 4, &n1i);
                clSetKernelArg(D.k_l1_step, 3, sizeof(cl_mem), &D.l1_cptr);
                clSetKernelArg(D.k_l1_step, 4, sizeof(cl_mem), &D.l1_scol);
                clSetKernelArg(D.k_l1_step, 5, sizeof(cl_mem), &D.l1_sval);
                clSetKernelArg(D.k_l1_step, 6, sizeof(cl_mem), &D.l1_dinv);
                clSetKernelArg(D.k_l1_step, 7, sizeof(cl_mem), &D.l1_f);
                clSetKernelArg(D.k_l1_step, 9, sizeof(cl_mem), &D.l1_p);
                clSetKernelArg(D.k_l1_res, 0, 4, &n1i);
                clSetKernelArg(D.k_l1_res, 1, sizeof(cl_mem), &D.l1_cptr);
                clSetKernelArg(D.k_l1_res, 2, sizeof(cl_mem), &D.l1_scol);
                clSetKernelArg(D.k_l1_res, 3, sizeof(cl_mem), &D.l1_sval);
                clSetKernelArg(D.k_l1_res, 4, sizeof(cl_mem), &D.l1_f);
                clSetKernelArg(D.k_l1_res, 6, sizeof(cl_mem), &D.l1_t);
                if (D.l1_nlong) {
                    D.k_l1_lstep = ker(g.p_q, "csr_long_cheb_step_pp");
                    clSetKernelArg(D.k_l1_lstep, 2, sizeof(cl_mem), &D.l1_lrows);
                    clSetKernelArg(D.k_l1_lstep, 3, sizeof(cl_mem), &D.l1_aptr);
                    clSetKernelArg(D.k_l1_lstep, 4, sizeof(cl_mem), &D.l1_acol);
                    clSetKernelArg(D.k_l1_lstep, 5, sizeof(cl_mem), &D.l1_aval);
                    clSetKernelArg(D.k_l1_lstep, 6, sizeof(cl_mem), &D.l1_dinv);
                    clSetKernelArg(D.k_l1_lstep, 7, sizeof(cl_mem), &D.l1_f);
                    clSetKernelArg(D.k_l1_lstep, 9, sizeof(cl_mem), &D.l1_p);
                    D.k_l1_lres = ker(g.p_q, "csr_long_res");
                    clSetKernelArg(D.k_l1_lres, 0, sizeof(cl_mem), &D.l1_lrows);
                    clSetKernelArg(D.k_l1_lres, 1, sizeof(cl_mem), &D.l1_aptr);
                    clSetKernelArg(D.k_l1_lres, 2, sizeof(cl_mem), &D.l1_acol);
                    clSetKernelArg(D.k_l1_lres, 3, sizeof(cl_mem), &D.l1_aval);
                    clSetKernelArg(D.k_l1_lres, 4, sizeof(cl_mem), &D.l1_f);
                    clSetKernelArg(D.k_l1_lres, 6, sizeof(cl_mem), &D.l1_t);
                }
            }
            clSetKernelArg(D.k_l1_R, 0, sizeof(cl_mem), &D.l1_rptr);
            clSetKernelArg(D.k_l1_R, 1, sizeof(cl_mem), &D.l1_rcol);
            clSetKernelArg(D.k_l1_R, 2, sizeof(cl_mem), &D.l1_rval);
            clSetKernelArg(D.k_l1_R, 3, sizeof(cl_mem), &D.l1_t);
            clSetKernelArg(D.k_l1_R, 4, sizeof(cl_mem), &D.c_f);
            clSetKernelArg(D.k_l1_Padd, 0, sizeof(cl_mem), &D.l1_pptr);
            clSetKernelArg(D.k_l1_Padd, 1, sizeof(cl_mem), &D.l1_pcol);
            clSetKernelArg(D.k_l1_Padd, 2, sizeof(cl_mem), &D.l1_pval);
            if (D.l1_q8) clSetKernelArg(D.k_l1_Padd, 3, sizeof(cl_mem), &D.l1_sd);
            clSetKernelArg(D.k_l1_Padd, D.l1_q8 ? 4 : 3, sizeof(cl_mem), &D.c_u);
            if (clFinish(g.q)) D.bad = true; // drain async writes before L1 local vectors leave scope
            D.l1q.drop_values();
        }
        if (D.t4_dense_dev) {
            D.c_dinv = buf(4 * D.nc4 * D.nc4, tl->dense_inv);
            D.k_c_dense = ker(g.p_q, "dense_mv_sym");
            const cl_int nci = (cl_int)D.nc4;
            clSetKernelArg(D.k_c_dense, 0, 4, &nci);
            clSetKernelArg(D.k_c_dense, 1, sizeof(cl_mem), &D.c_dinv);
            clSetKernelArg(D.k_c_dense, 2, sizeof(cl_mem), &D.c_f);
            clSetKernelArg(D.k_c_dense, 3, sizeof(cl_mem), &D.c_u);
        }
        clSetKernelArg(D.k_t4_R, 0, sizeof(cl_mem), &D.t4_rptr);
        clSetKernelArg(D.k_t4_R, 1, sizeof(cl_mem), &D.t4_rcol);
        clSetKernelArg(D.k_t4_R, 2, sizeof(cl_mem), &D.t4_rval);
        clSetKernelArg(D.k_t4_R, 3, sizeof(cl_mem), &D.t4_t);
        clSetKernelArg(D.k_t4_R, 4, sizeof(cl_mem), D.t4_has_l1 ? &D.l1_f : &D.c_f);
        clSetKernelArg(D.k_t4_Padd, 0, sizeof(cl_mem), &D.t4_pptr);
        clSetKernelArg(D.k_t4_Padd, 1, sizeof(cl_mem), &D.t4_pcol);
        clSetKernelArg(D.k_t4_Padd, 2, sizeof(cl_mem), &D.t4_pval);
        if (!D.t4_rp_scaled_b3) clSetKernelArg(D.k_t4_Padd, 3, sizeof(cl_mem), D.t4_b3 ? &D.t4_L : &D.t4_sd);
        if (D.crm.ident) {
            D.k_t4_ent_id = ker(g.p_q, D.t4_b3 ? "coarse_restrict_t4_zero_s_b3" : "coarse_restrict_t4_zero_s");
            cl_mem ea[9] = {D.crp, D.crc, D.crw, D.r, D.t4_cmask, t4_sdi, D.t4_r, D.t4_p, D.t4_x};
            for (int i = 0; i < 9; i++) clSetKernelArg(D.k_t4_ent_id, 1 + i, sizeof(cl_mem), &ea[i]);
            if (D.rm.ident) {
                D.k_t4_prol_s = ker(g.p_q, D.t4_b3 ? "coarse_prolong_s_b3" : "coarse_prolong_s");
                clSetKernelArg(D.k_t4_prol_s, 0, sizeof(cl_mem), &D.cc1);
                clSetKernelArg(D.k_t4_prol_s, 1, sizeof(cl_mem), &D.cc2);
                clSetKernelArg(D.k_t4_prol_s, 2, sizeof(cl_mem), &D.t4_cmask);
                clSetKernelArg(D.k_t4_prol_s, 3, sizeof(cl_mem), &t4_sdi);
                clSetKernelArg(D.k_t4_prol_s, 5, sizeof(cl_mem), &D.dinv);
                clSetKernelArg(D.k_t4_prol_s, 6, sizeof(cl_mem), &D.d);
            } else {
                D.k_t4_mcopy_out = ker(g.p_q, D.t4_b3 ? "scale_mask_copy_f32_b3" : "scale_mask_copy_f32");
                clSetKernelArg(D.k_t4_mcopy_out, 0, sizeof(cl_mem), &D.t4_cmask);
                clSetKernelArg(D.k_t4_mcopy_out, 1, sizeof(cl_mem), &t4_sdi);
                clSetKernelArg(D.k_t4_mcopy_out, 3, sizeof(cl_mem), &D.ucd);
            }
        } else {
            const cl_int cQi = (cl_int)D.crm.Q, n_q_wgs = (cl_int)((D.crm.Q + 63) / 64);
            D.k_t4_ent_rb = ker(g.p_q, D.t4_b3 ? "restrict_q_t4_zero_s_all_b3" : "restrict_q_t4_zero_s_all");
            clSetKernelArg(D.k_t4_ent_rb, 0, 4, &cQi);
            clSetKernelArg(D.k_t4_ent_rb, 1, 4, &n_q_wgs);
            cl_mem ra[14] = {D.crm.keep, D.crm.rslot, D.crm.rj, D.crm.xptr, D.crm.xs, D.crm.isrot, D.crm.snode,
                             D.crm.sr32, D.ucd, D.t4_cmask, t4_sdi, D.t4_r, D.t4_p, D.t4_x};
            for (int i = 0; i < 14; i++) clSetKernelArg(D.k_t4_ent_rb, 3 + i, sizeof(cl_mem), &ra[i]);
            if (!D.rm.ident) {
                D.k_t4_prol_exp_rb = ker(g.p_q, D.t4_b3 ? "coarse_prolong_exp_s_rb_b3" : "coarse_prolong_exp_s_rb");
                cl_mem pe[16] = {D.rm.map, D.rm.sref, D.rm.srot, D.rm.sr32, D.cc1, D.cc2,
                                 D.crm.map, D.crm.sref, D.crm.srot, D.crm.sr32, D.t4_cmask, t4_sdi,
                                 D.t4_x, D.dinv, D.d, D.rm.u32};
                for (int i = 0; i < 16; i++) clSetKernelArg(D.k_t4_prol_exp_rb, i, sizeof(cl_mem), &pe[i]);
            } else {
                D.k_t4_cexp = ker(g.p_q, D.t4_b3 ? "expand_q_s_b3" : "expand_q_s");
                cl_mem ea[8] = {D.crm.map, D.crm.sref, D.crm.srot, D.crm.sr32, D.t4_cmask, t4_sdi, D.t4_x, D.ucd};
                for (int i = 0; i < 8; i++) clSetKernelArg(D.k_t4_cexp, i, sizeof(cl_mem), &ea[i]);
            }
        }
        // the level-1 CSR copy is only read by the SELL32 pack (and by the long-row kernels):
        // free them here, a warm update uploads them again as temporaries
        if (D.t4_has_l1 && !D.l1_q8 && !D.l1_nlong) { D.scr_drop(D.l1_aptr); D.scr_drop(D.l1_acol); D.scr_drop(D.l1_aval); }
        if (clFinish(g.q)) D.bad = true; // wait for async make_buf writes before bp/rp/pp/cptr/sdi/sd/cm leave scope!
    } else {
        if (clFinish(g.q)) D.bad = true; // wait for rwf write before leaving scope
    }
    pre_uploaded = true;
}

// ---------------------------------------------------------------- OclPmg
OclPmg::~OclPmg()
{
    if (dv && std::getenv("FS_PROF") && dv->ncyc)
        std::fprintf(stderr, "prof: ocl V cycles %d, each: pre+gpu %.3f ms, coarsest %.3f ms, post %.3f ms (t4dev=%d)\n",
                     dv->ncyc, 1e3 * dv->t_pre / dv->ncyc, 1e3 * dv->t_coarse / dv->ncyc, 1e3 * dv->t_post / dv->ncyc, dv->t4dev ? 1 : 0);
}

OclPmg::OclPmg(const MfOp &A_, bool singular, Pmg *from, int keep, double tol)
    : OclFront(A_, from, keep),
      Pmg(A_, singular, from, keep | (g.on ? 4 : 0), tol,
          g.on ? std::function<void(const Coarse &, const OclTet4Level *)>([this, keep](const Coarse &c, const OclTet4Level *tl) {
              const char *pe = std::getenv("FS_OCL_PREUP");
              if (pe && std::atoi(pe) == 0) return;
              const bool want_t4 = !std::getenv("FS_OCL_T4DEV") || std::atoi(std::getenv("FS_OCL_T4DEV")) != 0;
              if (reused_dv) {
                  if (!(keep & 1)) upload_warm_t4(c, tl);
              } else {
                  upload_cold_co_t4(c, tl, want_t4);
              }
          }) : nullptr)
{
    if (!g.on) return;
    join_and_account();
    if (!err.empty()) fail(err);
    OclDev &D = *dv;
    if (D.bad) fail("--backend ocl: fine setup failed");
    if (lmax_dev > 0) { lmax = lmax_dev; lmin = lmin_dev; }
    const bool allow_dense = !std::getenv("FS_OCL_DENSE") || std::atoi(std::getenv("FS_OCL_DENSE")) != 0;
    const bool want_t4 = !std::getenv("FS_OCL_T4DEV") || std::atoi(std::getenv("FS_OCL_T4DEV")) != 0;
    if (reused_dv) {
        if (!(keep & 1)) { // Warm mode 2: update refreshed tet4 SELL-32, Level 1 CSR32, and coarsest dense inverse in place
            OclTet4Level tl;
            const bool have_tl = D.t4dev && refreshed && amg && amg->ident && amg->amg && amg->amg->export_ocl(tl) &&
                                 tl.nb == (int)D.nb4 && tl.nc == (int)D.nc4 && tl.has_l1 == D.t4_has_l1 && D.t4_b3 == (tl.Li_tri != nullptr);
            if (have_tl) {
                if (!pre_uploaded) {
                    upload_warm_t4(co, &tl);
                } else if (D.t4_dense_dev && tl.dense_inv) {
                    if (clEnqueueWriteBuffer(g.q, D.c_dinv, CL_FALSE, 0, 4 * D.nc4 * D.nc4, tl.dense_inv, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
                }
                if (clFinish(g.q)) D.bad = true;
            } else if (D.t4dev) {
                D.t4dev = false; // rebuilt hierarchy: host tet4 fallback
            }
        }
        if (D.bad) fail("--backend ocl: warm upload failed");
        note = "ocl warm: reused device buffers" + std::string(D.t4dev ? (D.t4_dense_dev ? " + full-GPU tet4 AMG" : " + tet4 SELL32 AMG") : "") + " on " + g.device;
        return;
    }
    OclTet4Level tl;
    const bool have_tl = want_t4 && coarse_cycles == 1 && amg && amg->ident && amg->amg && amg->amg->export_ocl(tl) && tl.nb > 0 && tl.nc > 0;
    const bool pre_ok = pre_uploaded && (!D.t4dev || (have_tl && tl.nb == (int)D.nb4 && tl.nc == (int)D.nc4 && tl.has_l1 == D.t4_has_l1 && D.t4_b3 == (tl.Li_tri != nullptr)));
    if (!pre_ok) {
        upload_cold_co_t4(co, have_tl ? &tl : nullptr, want_t4);
    } else if (D.t4dev && !D.t4_dense_dev && allow_dense && have_tl && tl.dense_inv) {
        D.t4_dense_dev = true;
        D.c_dinv = make_buf(4 * D.nc4 * D.nc4, tl.dense_inv, D.co_bufs, D.bad);
        D.k_c_dense = make_ker(g.p_q, "dense_mv_sym", D.co_kers, D.bad);
        const cl_int nci = (cl_int)D.nc4;
        clSetKernelArg(D.k_c_dense, 0, 4, &nci);
        clSetKernelArg(D.k_c_dense, 1, sizeof(cl_mem), &D.c_dinv);
        clSetKernelArg(D.k_c_dense, 2, sizeof(cl_mem), &D.c_f);
        clSetKernelArg(D.k_c_dense, 3, sizeof(cl_mem), &D.c_u);
    }
    if (clFinish(g.q) || D.bad) fail("--backend ocl: upload failed");
    note = "ocl: tet10 + " + std::string(D.t4dev ? (D.t4_dense_dev ? (D.t4_has_l1 ? "full-GPU 3L tet4 AMG" : "full-GPU 2L tet4 AMG") : "tet4 SELL32 AMG") : "host direct tet4") +
           " (Chebyshev deg " + std::to_string(degree) + ", float32 V-cycle) + float64 CG on " + g.device;
}

void OclPmg::apply(const Vec &rv, Vec &z) const
{
    if (!dv) { Pmg::apply(rv, z); return; }
    OclDev &D = *dv;
    const std::ptrdiff_t n = (std::ptrdiff_t)D.n, nc = co.mc.nq();
    const std::vector<char> &cfix = co.mc.fixed;
    const double theta = 0.5 * (lmax + lmin), delta = 0.5 * (lmax - lmin), sigma = theta / delta;
    if (!D.cgmode) {
        if (!D.hb) { D.hbv.resize(D.n); D.hb = D.hbv.data(); }
        z.resize(n);
    }
    float *hb = D.hb;
    auto tp = clk::now();

    // 1. Load fine RHS into D.r (float32) & tet10 pre-smoothing (fused in cgmode!)
    const float it = (float)(1.0 / theta);
    double rho = 1.0 / sigma;
    if (D.cgmode) {
        if (degree == 1) {
            if (D.rm.ident) {
                clSetKernelArg(D.k_pre1_id, 0, 4, &it);
                D.run(D.k_pre1_id, D.use_b3 ? D.rm.Q : (size_t)n);
                D.elem_force32(D.x);
                D.run(D.k_gpre1, D.N);
            } else {
                const cl_int deg1 = 1;
                clSetKernelArg(D.k_pre_rb, 0, 4, &it);
                clSetKernelArg(D.k_pre_rb, 1, 4, &deg1);
                D.run(D.k_pre_rb, D.N);
                D.elem_force32(D.rm.u32);
                D.run(D.k_gpre1_rb, D.N);
                if (D.rm.R) D.run_l(D.k_rfpre1, D.rm.R * 256, 256);
            }
        } else {
            if (D.rm.ident) {
                clSetKernelArg(D.k_pre2_id, 0, 4, &it);
                D.run(D.k_pre2_id, D.use_b3 ? D.rm.Q : (size_t)n);
                for (int k = 1; k < degree; k++) {
                    const double rn = 1.0 / (2 * sigma - rho);
                    D.step_f32((float)(rn * rho), (float)(2 * rn / delta));
                    rho = rn;
                }
                D.step_f32(0.0f, 0.0f);
            } else {
                const cl_int deg1 = 0;
                clSetKernelArg(D.k_pre_rb, 0, 4, &it);
                clSetKernelArg(D.k_pre_rb, 1, 4, &deg1);
                D.run(D.k_pre_rb, D.N);
                for (int k = 1; k < degree; k++) {
                    const double rn = 1.0 / (2 * sigma - rho);
                    D.step_f32_body((float)(rn * rho), (float)(2 * rn / delta), (k > 1) && !D.k_rfcb_exp, true);
                    rho = rn;
                }
                D.step_f32_body(0.0f, 0.0f, !D.k_rfcb_exp, false);
            }
        }
    } else {
        for (std::ptrdiff_t i = 0; i < n; i++) hb[i] = (float)rv[i];
        if (clEnqueueWriteBuffer(g.q, D.r, CL_FALSE, 0, 4 * (size_t)n, hb, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        clSetKernelArg(D.ksd, 0, 4, &it);
        D.run(D.ksd, D.use_b3 ? D.rm.Q : (size_t)n);
        D.run(D.kzero, (size_t)n);
        for (int k = 1; k < degree; k++) {
            const double rn = 1.0 / (2 * sigma - rho);
            D.step_f32((float)(rn * rho), (float)(2 * rn / delta));
            rho = rn;
        }
        D.step_f32(0.0f, 0.0f);
    }
    // 2. Tet4 level (SELL-32 device AMG + optional Level 1 + optional device dense inverse, OR host direct Cholesky)
    const int flush_mode = std::getenv("FS_OCL_FLUSH") ? std::atoi(std::getenv("FS_OCL_FLUSH")) : 2;
    bool did_prol = false;
    if (D.t4dev) {
        const float a0 = D.t4al[0];
        if (D.k_t4_ent_id) {
            clSetKernelArg(D.k_t4_ent_id, 0, 4, &a0);
            D.run(D.k_t4_ent_id, D.ncn);
        } else {
            D.run(D.krs, D.ncn);
            clSetKernelArg(D.k_t4_ent_rb, 2, 4, &a0);
            const size_t n_q_wgs = (D.crm.Q + 63) / 64;
            D.run_l(D.k_t4_ent_rb, (n_q_wgs + D.crm.R) * 64, 64);
        }
        // Tet4 Level 0 pre-smoothing (SELL-32 FP16 ping-pong + fused long rows)
        const size_t gsz4 = D.t4_nchunk * 32;
        const size_t gsz4_all = ((D.t4_nchunk + 1) / 2 + D.t4_nlong) * 64;
        cl_mem xcur = D.t4_x, xnxt = D.t4_x2;
        auto run_t4_step = [&](float ak, float bk) {
            clSetKernelArg(D.k_t4_sstep, 1, 4, &ak);
            clSetKernelArg(D.k_t4_sstep, 2, 4, &bk);
            if (D.t4_fused_long) {
                clSetKernelArg(D.k_t4_sstep, 8, sizeof(cl_mem), &xcur);
                clSetKernelArg(D.k_t4_sstep, 10, sizeof(cl_mem), &xnxt);
                D.run_l(D.k_t4_sstep, gsz4_all, 64);
            } else {
                clSetKernelArg(D.k_t4_sstep, 7, sizeof(cl_mem), &xcur);
                clSetKernelArg(D.k_t4_sstep, 9, sizeof(cl_mem), &xnxt);
                D.run(D.k_t4_sstep, gsz4);
            }
            std::swap(xcur, xnxt);
        };
        for (int k = 1; k < D.t4deg; k++) run_t4_step(D.t4al[k], D.t4be[k]);
        // Residual + R0 -> l1_f (3-level) or c_f (2-level)
        if (D.t4_fused_long) {
            clSetKernelArg(D.k_t4_sres, 7, sizeof(cl_mem), &xcur);
            D.run_l(D.k_t4_sres, gsz4_all, 64);
        } else {
            clSetKernelArg(D.k_t4_sres, 6, sizeof(cl_mem), &xcur);
            D.run(D.k_t4_sres, gsz4);
        }
        D.run(D.k_t4_R, D.n1_4);

        auto run_coarsest = [&]() {
            if (D.t4_dense_dev) {
                const size_t gszc = ((D.nc4 + 63) / 64) * 64;
                D.run(D.k_c_dense, gszc);
            } else {
                const cl_int re = clEnqueueReadBuffer(g.q, D.c_f, CL_TRUE, 0, 4 * D.nc4, D.h_cf.data(), 0, nullptr, nullptr);
                if (re != CL_SUCCESS) { D.bad = true; fail("--backend ocl: clEnqueueReadBuffer(c_f) failed (" + std::to_string(re) + ")"); }
                D.t_pre += secs(tp); tp = clk::now();
                if (D.cgmode && D.midcheck && D.midcheck()) { D.aborted = true; return false; }
                amg->amg->solve_coarsest(D.h_cf.data(), D.h_cu.data());
                D.t_coarse += secs(tp); tp = clk::now();
                if (clEnqueueWriteBuffer(g.q, D.c_u, CL_FALSE, 0, 4 * D.nc4, D.h_cu.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
                if (flush_mode >= 2) clFlush(g.q);
            }
            return true;
        };

        cl_mem u1_out = D.c_u;
        if (!D.t4_has_l1) {
            if (!run_coarsest()) return;
        } else if (D.l1_q8) {
            // The same cycle in residual form: l1_f holds the scaled residual, l1_x the solution so far, and every smoothing
            // starts from a zero correction d, which takes the int8 matrix; see q8b6_step in q.cl.
            const size_t gsz1 = D.l1_nchunk * 32;
            cl_mem d = D.l1_u, d2 = D.l1_u2;
            bool have_x = false;
            auto smooth = [&]() {
                clSetKernelArg(D.k_l1_zero, 0, 4, &D.t4al1[0]);
                clSetKernelArg(D.k_l1_zero, 3, sizeof(cl_mem), &d);
                D.run(D.k_l1_zero, D.n1_4);
                for (int k = 1; k < D.t4deg1; k++) {
                    clSetKernelArg(D.k_l1_step, 1, 4, &D.t4al1[k]);
                    clSetKernelArg(D.k_l1_step, 2, 4, &D.t4be1[k]);
                    clSetKernelArg(D.k_l1_step, 10, sizeof(cl_mem), &d);
                    clSetKernelArg(D.k_l1_step, 11, sizeof(cl_mem), &d2);
                    D.run(D.k_l1_step, gsz1);
                    std::swap(d, d2);
                }
            };
            auto update = [&]() {
                const float keep = have_x ? 1.0f : 0.0f;
                clSetKernelArg(D.k_l1_upd, 11, 4, &keep);
                clSetKernelArg(D.k_l1_upd, 12, sizeof(cl_mem), &d);
                D.run(D.k_l1_upd, gsz1);
                have_x = true;
            };
            D.run(D.k_l1_in, D.n1_4);
            for (int cy = 0; cy < D.t4_l1_cyc; cy++) {
                smooth();
                update();
                D.run(D.k_l1_R, D.nc4);
                if (!run_coarsest()) return;
                clSetKernelArg(D.k_l1_Padd, 5, sizeof(cl_mem), &d);
                D.run(D.k_l1_Padd, D.n1_4);
                update();
                smooth();
                if (cy + 1 < D.t4_l1_cyc) update();
            }
            clSetKernelArg(D.k_l1_out, 2, sizeof(cl_mem), &d);
            D.run(D.k_l1_out, D.n1_4);
            u1_out = d;
        } else {
            const size_t gsz1 = D.l1_nchunk * 32;
            cl_mem c1 = D.l1_u, n1b = D.l1_u2;
            auto run_l1_step = [&](float ak, float bk) {
                clSetKernelArg(D.k_l1_step, 1, 4, &ak);
                clSetKernelArg(D.k_l1_step, 2, 4, &bk);
                clSetKernelArg(D.k_l1_step, 8, sizeof(cl_mem), &c1);
                clSetKernelArg(D.k_l1_step, 10, sizeof(cl_mem), &n1b);
                D.run(D.k_l1_step, gsz1);
                if (D.l1_nlong) {
                    clSetKernelArg(D.k_l1_lstep, 0, 4, &ak);
                    clSetKernelArg(D.k_l1_lstep, 1, 4, &bk);
                    clSetKernelArg(D.k_l1_lstep, 8, sizeof(cl_mem), &c1);
                    clSetKernelArg(D.k_l1_lstep, 10, sizeof(cl_mem), &n1b);
                    D.run_l(D.k_l1_lstep, D.l1_nlong * 256, 256);
                }
                std::swap(c1, n1b);
            };
            for (int cy = 0; cy < D.t4_l1_cyc; cy++) {
                if (cy == 0) {
                    const float a10 = D.t4al1[0];
                    clSetKernelArg(D.k_l1_zero, 0, 4, &a10);
                    D.run(D.k_l1_zero, D.n1_4);
                    for (int k = 1; k < D.t4deg1; k++) run_l1_step(D.t4al1[k], D.t4be1[k]);
                } else {
                    for (int k = 0; k < D.t4deg1; k++) run_l1_step(D.t4al1[k], D.t4be1[k]);
                }
                clSetKernelArg(D.k_l1_res, 5, sizeof(cl_mem), &c1);
                D.run(D.k_l1_res, gsz1);
                if (D.l1_nlong) {
                    clSetKernelArg(D.k_l1_lres, 5, sizeof(cl_mem), &c1);
                    D.run_l(D.k_l1_lres, D.l1_nlong * 256, 256);
                }
                D.run(D.k_l1_R, D.nc4);
                if (!run_coarsest()) return;
                clSetKernelArg(D.k_l1_Padd, 4, sizeof(cl_mem), &c1);
                D.run(D.k_l1_Padd, D.n1_4);
                for (int k = 0; k < D.t4deg1; k++) run_l1_step(D.t4al1[k], D.t4be1[k]);
            }
            u1_out = c1;
        }
        // Prolongation P0 + tet4 Level 0 post-smoothing (SELL-32 FP16 ping-pong + fused long rows)
        if (!D.t4_rp_scaled_b3) {
            clSetKernelArg(D.k_t4_Padd, 4, sizeof(cl_mem), &u1_out);
            clSetKernelArg(D.k_t4_Padd, 5, sizeof(cl_mem), &xcur);
            D.run(D.k_t4_Padd, D.t4_b3 ? D.nb4 : D.n4);
        } else {
            clSetKernelArg(D.k_t4_Padd, 3, sizeof(cl_mem), &u1_out);
            clSetKernelArg(D.k_t4_Padd, 4, sizeof(cl_mem), &xcur);
            D.run(D.k_t4_Padd, D.n4);
        }
        for (int k = 0; k < D.t4deg; k++) run_t4_step(D.t4al[k], D.t4be[k]);
        if (D.k_t4_prol_s) {
            clSetKernelArg(D.k_t4_prol_s, 4, sizeof(cl_mem), &xcur);
            D.run(D.k_t4_prol_s, D.rm.Q);
            did_prol = true;
        } else if (D.k_t4_prol_exp_rb) {
            clSetKernelArg(D.k_t4_prol_exp_rb, 12, sizeof(cl_mem), &xcur);
            D.run(D.k_t4_prol_exp_rb, D.N);
            did_prol = true;
        } else if (D.crm.ident) {
            clSetKernelArg(D.k_t4_mcopy_out, 2, sizeof(cl_mem), &xcur);
            D.run(D.k_t4_mcopy_out, D.t4_b3 ? D.nb4 : D.n4);
        } else {
            clSetKernelArg(D.k_t4_cexp, 6, sizeof(cl_mem), &xcur);
            D.run(D.k_t4_cexp, D.ncn);
        }
    } else {
        D.run(D.krs, D.ncn);
        if (clEnqueueReadBuffer(g.q, D.ucd, CL_TRUE, 0, 12 * D.ncn, D.hc.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        D.t_pre += secs(tp); tp = clk::now();
        if (D.cgmode && D.midcheck && D.midcheck()) { D.aborted = true; return; }
        const std::ptrdiff_t n3 = (std::ptrdiff_t)(3 * D.ncn);
        co.uc.resize((size_t)n3);
        for (std::ptrdiff_t i = 0; i < n3; i++) co.uc[i] = (double)D.hc[i];
        co.mc.restrict(co.uc, rc_);
        for (std::ptrdiff_t i = 0; i < nc; i++)
            if (cfix[i]) rc_[i] = 0;
        amg->apply(rc_, ec_);
        for (int c = 1; c < coarse_cycles; c++) {
            Vec kc(nc), dc(nc);
            Kc->apply(ec_, kc);
            for (std::ptrdiff_t i = 0; i < nc; i++) kc[i] = rc_[i] - kc[i];
            amg->apply(kc, dc);
            for (std::ptrdiff_t i = 0; i < nc; i++) ec_[i] += dc[i];
        }
        for (std::ptrdiff_t i = 0; i < nc; i++)
            if (cfix[i]) ec_[i] = 0;
        co.mc.expand(ec_, co.uc);
        for (std::ptrdiff_t i = 0; i < n3; i++) D.hc[i] = (float)co.uc[i];
        D.t_coarse += secs(tp); tp = clk::now();
        if (clEnqueueWriteBuffer(g.q, D.ucd, CL_FALSE, 0, 12 * D.ncn, D.hc.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    }

    // 3. Tet10 post-smoothing on device (fused prolong+expand and final gather->cz64 in cgmode!)
    if (!did_prol) {
        if (D.rm.ident) D.run(D.kpr, D.rm.Q);
        else D.run(D.kpr_exp, D.N);
    }
    if (D.cgmode) {
        if (degree == 1) {
            D.elem_force32(D.rm.ident ? D.d : D.rm.u32);
            D.post_f64_gather(1.0f, it);
        } else {
            D.step_f32_body(0.0f, it, false, true);
            rho = 1.0 / sigma;
            for (int k = 1; k < degree; k++) {
                const double rn = 1.0 / (2 * sigma - rho);
                const float c1 = (float)(rn * rho), c2 = (float)(2 * rn / delta);
                if (k + 1 == degree) {
                    if (!D.rm.ident && !D.k_rfcb_exp) D.run(D.kexp, D.N);
                    D.elem_force32(D.rm.ident ? D.d : D.rm.u32);
                    D.post_f64_gather(1.0f + c1, c2);
                } else {
                    D.step_f32_body(c1, c2, !D.k_rfcb_exp, true);
                }
                rho = rn;
            }
        }
        D.t_post += secs(tp);
        D.ncyc++;
        return;
    }
    D.step_f32_body(0.0f, it, false);
    rho = 1.0 / sigma;
    for (int k = 1; k < degree; k++) {
        const double rn = 1.0 / (2 * sigma - rho);
        D.step_f32((float)(rn * rho), (float)(2 * rn / delta));
        rho = rn;
    }
    D.run(D.kadd, (size_t)n);
    if (clEnqueueReadBuffer(g.q, D.x, CL_TRUE, 0, 4 * (size_t)n, hb, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    if (D.bad) fail("--backend ocl: an OpenCL call failed in the V cycle");
    for (std::ptrdiff_t i = 0; i < n; i++) z[i] = (double)hb[i];
    D.t_post += secs(tp);
    D.ncyc++;
}

// ---------------------------------------------------------------- Float64 device outer CG
static bool cg_keep = false;
static const LinOp *cg_hA = nullptr;
static std::vector<Vec> cg_hB, cg_hX;
static double cg_hres = 0;
static void cg_forget() { cg_hA = nullptr; cg_hB.clear(); cg_hX.clear(); cg_hres = 0; } // a later job may reuse the address of A
void ocl_cg_keep(bool on) { cg_keep = on; }

// Reads x back with ||b - A x|| / ||b|| of that x, for the last look at the answer (EndCheck in solve.cpp): one apply here.
// The sum of squares is not clipped at 0: a NaN has to stay one, or that look would take it for a perfect answer.
static double read_x(OclDev &D, const Vec &b, bool b_up, double bn, Vec &x)
{
    const size_t n = D.n;
    if (!b_up) {
        if (clEnqueueWriteBuffer(g.q, D.cb64, CL_FALSE, 0, 8 * n, b.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        clSetKernelArg(D.k_mask_d, 1, sizeof(cl_mem), &D.cb64);
        D.run(D.k_mask_d, n);
    }
    D.apply64(D.cx64, D.cap64);
    D.run(D.k_cg_resid, OclDev::G1);
    D.run(D.k_red1, OclDev::G2);
    D.red2(D.k_red2_2);
    double r2 = 0;
    if (clEnqueueReadBuffer(g.q, D.sc, CL_FALSE, 16, 8, &r2, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    if (clEnqueueReadBuffer(g.q, D.cx64, CL_TRUE, 0, 8 * n, x.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    return std::sqrt(r2) / bn;
}

// r = b - A x in float64 in place of the recurrence; returns |r| / |b|. Where the float32 products had led the recurrence astray (a
// slender part in bending: 25 times below it) the last direction means nothing to the new residual, and beta would keep it for
// hundreds of steps: the next step starts afresh. seen: |r| / |b| of the recurrence.
static double replace_residual(OclDev &D, double bn, double seen)
{
    const double zero = 0.0;
    D.apply64(D.cx64, D.cap64);
    D.run(D.k_cg_resid, OclDev::G1);
    D.run(D.k_red1, OclDev::G2);
    D.red2(D.k_red2_2);
    double r2 = 0;
    if (clEnqueueReadBuffer(g.q, D.sc, CL_TRUE, 16, 8, &r2, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    const double rt = std::sqrt(r2) / bn;
    if (!(rt <= 2.0 * seen) && clEnqueueFillBuffer(g.q, D.cp64, &zero, 8, 0, 8 * D.n, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    return rt;
}

bool ocl_cg(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter, double etol, int delay, bool verbose, CgResult &res)
{
    const OclPmg *pm = dynamic_cast<const OclPmg *>(&M);
    if (!pm || !pm->dv || !pm->dv->cg_ready || (const LinOp *)&pm->A != &A) return false;
    OclDev &D = *pm->dv;
    const std::ptrdiff_t n = (std::ptrdiff_t)D.n;
    res = CgResult();
    const double bn = blas::norm(b);
    if (bn == 0) { x.assign(n, 0.0); res.converged = true; return true; }

    Vec rb; // start residual b - A x0, only built on a warm start (otherwise r0 = b is uploaded straight from b)
    double norm2 = 0;
    bool has_x0 = false;
    if (cg_hA != &A) { cg_hA = &A; cg_hB.clear(); cg_hX.clear(); cg_hres = 0; }
    if (cg_keep && !cg_hX.empty() && (std::ptrdiff_t)cg_hX[0].size() == n) {
        const int k = (int)cg_hX.size();
        std::vector<double> Gm((size_t)k * k), c(k);
        for (int i = 0; i < k; i++) {
            double s = 0;
            for (std::ptrdiff_t t = 0; t < n; t++) s += cg_hX[i][t] * b[t];
            c[i] = s;
            for (int j = 0; j < k; j++) {
                double v = 0;
                for (std::ptrdiff_t t = 0; t < n; t++) v += cg_hX[i][t] * cg_hB[j][t];
                Gm[(size_t)i * k + j] = v;
            }
        }
        for (int i = 0; i < k; i++)
            for (int j = i + 1; j < k; j++)
                Gm[(size_t)i * k + j] = Gm[(size_t)j * k + i] = 0.5 * (Gm[(size_t)i * k + j] + Gm[(size_t)j * k + i]);
        bool okp = true;
        double dmax = 0;
        for (int i = 0; i < k; i++) dmax = std::max(dmax, Gm[(size_t)i * k + i]);
        for (int i = 0; i < k && okp; i++) {
            const double pv = Gm[(size_t)i * k + i];
            if (!(pv > 1e-10 * dmax)) { okp = false; break; }
            for (int r = i + 1; r < k; r++) {
                const double f = Gm[(size_t)r * k + i] / pv;
                for (int j = i; j < k; j++) Gm[(size_t)r * k + j] -= f * Gm[(size_t)i * k + j];
                c[r] -= f * c[i];
            }
        }
        if (okp) {
            x.assign(n, 0.0);
            for (int i = k - 1; i >= 0; i--) {
                for (int j = i + 1; j < k; j++) c[i] -= Gm[(size_t)i * k + j] * c[j];
                c[i] /= Gm[(size_t)i * k + i];
            }
            for (int j = 0; j < k; j++)
                for (std::ptrdiff_t t = 0; t < n; t++) x[t] += c[j] * cg_hX[j][t];
            // Compute Ax = A x on the device in float64
            Vec Ax(n);
            if (clEnqueueWriteBuffer(g.q, D.cp64, CL_FALSE, 0, 8 * (size_t)n, x.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            D.apply64(D.cp64, D.cap64);
            if (clEnqueueReadBuffer(g.q, D.cap64, CL_TRUE, 0, 8 * (size_t)n, Ax.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
            double s = 0, e2 = 0;
            for (std::ptrdiff_t t = 0; t < n; t++) { Ax[t] = b[t] - Ax[t]; s += Ax[t] * Ax[t]; e2 += x[t] * b[t]; }
            rb.swap(Ax);
            res.rel_res = std::sqrt(s) / bn;
            norm2 = std::max(e2, 0.0);
            has_x0 = true;
            if (verbose) std::fprintf(stderr, "  ocl cg64: start from %d earlier step(s), rel res %.3e\n", k, res.rel_res);
            if (res.rel_res <= std::max(tol, 2.0 * cg_hres)) {
                res.converged = true;
                res.seen = res.rel_res;
                cg_hB.push_back(b); cg_hX.push_back(x);
                return true;
            }
        }
    }

    // Initialize device float64 CG state: b -> cb64, r = rb, x = x0 (or 0), p = 0, sc = {1, 0, 0, 0, norm2, 0, 0, 0}
    // Non-blocking scheduled FP32->FP64 CG (FS_OCL_F32_SWITCH, default 1e-3; 0 = pure FP64): run fast float32 apply32
    // while rel_res > sw_tol, then switch cleanly in-flight to exact float64 apply64 + non-blocking residual replacement.
    const char *swv = std::getenv("FS_OCL_F32_SWITCH");
    const double sw_tol = (tol >= 1e-8) ? (swv ? std::atof(swv) : 1e-3) : 0.0;
    bool in_f32 = (sw_tol > 0.0) && (!has_x0 || res.rel_res > sw_tol);
    const bool b_up = in_f32; // b itself is on the device
    const double zero_d = 0.0;
    double sc0[8] = {1.0, 0.0, 0.0, 0.0, norm2, 0.0, 0.0, 0.0};
    if (in_f32) {
        if (clEnqueueWriteBuffer(g.q, D.cb64, CL_FALSE, 0, 8 * (size_t)n, b.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        clSetKernelArg(D.k_mask_d, 1, sizeof(cl_mem), &D.cb64);
        D.run(D.k_mask_d, (size_t)n);
    }
    if (in_f32 && rb.empty()) { // r = b, which is there already
        if (clEnqueueCopyBuffer(g.q, D.cb64, D.cr64, 0, 0, 8 * (size_t)n, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    } else {
        if (clEnqueueWriteBuffer(g.q, D.cr64, CL_FALSE, 0, 8 * (size_t)n, (rb.empty() ? b : rb).data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
        clSetKernelArg(D.k_mask_d, 1, sizeof(cl_mem), &D.cr64);
        D.run(D.k_mask_d, (size_t)n);
    }
    if (has_x0) {
        if (clEnqueueWriteBuffer(g.q, D.cx64, CL_FALSE, 0, 8 * (size_t)n, x.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    } else {
        if (clEnqueueFillBuffer(g.q, D.cx64, &zero_d, 8, 0, 8 * (size_t)n, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    }
    if (clEnqueueFillBuffer(g.q, D.cp64, &zero_d, 8, 0, 8 * (size_t)n, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    if (clEnqueueWriteBuffer(g.q, D.sc, CL_FALSE, 0, 64, sc0, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;

    const char *rmv = std::getenv("FS_CG_RMIN");
    const bool rmin_rule = !(rmv && std::atoi(rmv) == 0);
    std::vector<double> gv, togo; // togo: natural log of how far each iteration was above its limit (energy or residual)
    double rmin = has_x0 ? res.rel_res : 1e300;
    int it = 0, stop = 0;
    // As in pcg_err: a residual that has not halved in that many iterations (thin parts, nearly incompressible material) will not
    // reach the limit. The solve ends with quit set and x as far as it got, and the caller goes on with a factor. 0: never.
    const char *sev = std::getenv("FS_CG_STILL");
    const int still = sev ? std::atoi(sev) : 100, STILL = 3; // stop == STILL: left, not finished
    double half = has_x0 ? res.rel_res : 1.0;
    int half_at = 0;
    bool pending = false, need_resid_sync = false, just_replaced = false, rejected = false, defer_verify = false;
    Vec dummy;
    D.cgmode = 1;
    D.midcheck = [&]() -> bool {
        if (!pending) return false;
        pending = false;
        const double pAp = D.h_sc[1];
        const double rr = std::sqrt(std::max(0.0, D.h_sc[2]));
        if (!(pAp > 0)) {
            if (rr <= tol * bn || stop != 0) {
                if (stop == 0) stop = 1;
                gv.push_back(0.0);
                res.iters = it;
                res.rel_res = rr / bn;
                return true;
            }
            fail("conjugate gradient (ocl64): operator or preconditioner is not positive definite (p'Ap = " + std::to_string(pAp) + ")");
        }
        const double n2 = D.h_sc[4];
        gv.push_back(D.h_sc[7]);
        res.iters = it;
        res.rel_res = rr / bn;
        if (just_replaced) { rmin = res.rel_res; just_replaced = false; }
        double est2 = -1;
        if (etol > 0 && it > delay) {
            est2 = 0;
            for (int j = it - delay; j < it; j++) est2 += gv[j];
        }
        if (est2 > 0 && n2 > 0) togo.push_back(0.5 * std::log(est2 / (etol * etol * n2)));
        else if (etol <= 0 && tol > 0 && rr > 0) togo.push_back(std::log(res.rel_res / tol));
        if (verbose)
            std::fprintf(stderr, "  it %d (ocl%s): rel res %.3e, energy err est (it-%d) %.3e\n",
                         it, in_f32 ? "32" : "64", res.rel_res, delay, (est2 >= 0 && n2 > 0) ? std::sqrt(est2 / n2) : -1.0);
        if (in_f32 && res.rel_res <= sw_tol) {
            in_f32 = false;
            need_resid_sync = true; // non-blocking residual replacement at end of this iteration: zero wasted V-cycle!
        }
        if (res.rel_res <= tol) stop = 1;
        else if (est2 >= 0 && n2 > 0 && est2 <= etol * etol * n2 && (!rmin_rule || res.rel_res < rmin)) stop = 2;
        if (!defer_verify && stop != 0 && (in_f32 || need_resid_sync)) {
            in_f32 = false;
            need_resid_sync = false;
            const double rt = replace_residual(D, bn, res.rel_res);
            if (rt <= std::max(tol, 2.0 * res.rel_res)) { res.rel_res = res.seen = rt; return true; }
            res.rel_res = rt; rmin = rt; stop = 0; rejected = true;
            return true;
        }
        rmin = std::min(rmin, res.rel_res);
        if (res.rel_res <= 0.5 * half) { half = res.rel_res; half_at = it; }
        else if (stop == 0 && still > 0 && it - half_at >= still) stop = STILL;
        return stop != 0;
    };

    const bool all_gpu = D.t4dev && D.t4_dense_dev;
    const bool use_batch = all_gpu && n >= 3000 && (!std::getenv("FS_OCL_BATCH") || std::atoi(std::getenv("FS_OCL_BATCH")) != 0);
    cl_event sc_ev = nullptr;
    if (use_batch) {
        const int b0 = std::getenv("FS_OCL_B0") ? std::max(1, std::atoi(std::getenv("FS_OCL_B0"))) : 6;
        const int bk = std::getenv("FS_OCL_BK") ? std::max(1, std::atoi(std::getenv("FS_OCL_BK"))) : 0;
        // Iterations sent before the next look at the result: as many as the last steps say are still needed, so that none
        // run past the limit (a look costs the GPU a fraction of an iteration). FS_OCL_BK: a fixed number instead.
        auto ahead = [&]() {
            const int k = (int)togo.size() - 1, m = std::min(3, k);
            const double rate = m > 0 ? (togo[k - m] - togo[k]) / m : 0.0;
            return rate > 0 ? std::min(4, std::max(1, (int)(togo[k] / rate))) : 2;
        };
        double h_sc_b[16][8];
        while (it < maxiter && stop == 0) {
            int bsz;
            if (it == 0) bsz = !has_x0 ? b0 : (res.rel_res > 1e-2 ? 2 : 1);
            else if (!bk) bsz = ahead();
            else bsz = (res.rel_res > 5e-4) ? std::max(bk, 3) : (res.rel_res > 5e-5 ? bk : 1);
            bsz = std::min(bsz, std::min(16, maxiter - it));
            const bool batch_f32 = in_f32;
            for (int k = 0; k < bsz; k++) {
                pm->apply(dummy, dummy);
                D.cg_step(batch_f32);
                if (clEnqueueReadBuffer(g.q, D.sc, CL_FALSE, 0, 64, h_sc_b[k], 0, nullptr, (k + 1 == bsz) ? &sc_ev : nullptr) != CL_SUCCESS) D.bad = true;
            }
            clFlush(g.q);
            x.resize(n); // new memory is cleared page by page: while the GPU works
            if (sc_ev) { clWaitForEvents(1, &sc_ev); clReleaseEvent(sc_ev); sc_ev = nullptr; }
            defer_verify = true;
            for (int k = 0; k < bsz; k++) {
                std::memcpy(D.h_sc, h_sc_b[k], 64);
                it++;
                pending = true;
                D.midcheck();
            }
            defer_verify = false;
            if (stop != 0 && stop != STILL && (batch_f32 || need_resid_sync)) {
                in_f32 = false;
                need_resid_sync = false;
                const double rt = replace_residual(D, bn, res.rel_res);
                if (rt <= std::max(tol, 2.0 * res.rel_res)) { res.rel_res = res.seen = rt; break; }
                res.rel_res = rt; rmin = rt; stop = 0;
                continue;
            }
            if (stop != 0) break;
            if (need_resid_sync) {
                replace_residual(D, bn, res.rel_res);
                need_resid_sync = false;
                just_replaced = true;
            }
        }
    } else while (it < maxiter) {
        D.aborted = false;
        pm->apply(dummy, dummy); // z -> cz64; checks previous iteration's h_sc at coarsest sync (or non-blocking when all_gpu)
        if (all_gpu && sc_ev) {
            clFlush(g.q);
            clWaitForEvents(1, &sc_ev);
            clReleaseEvent(sc_ev);
            sc_ev = nullptr;
            if (D.midcheck()) D.aborted = true;
        }
        if (D.aborted) {
            if (rejected) { rejected = false; continue; }
            break;
        }
        D.cg_step(in_f32);
        if (need_resid_sync) {
            replace_residual(D, bn, res.rel_res);
            need_resid_sync = false;
            just_replaced = true;
        }
        // Non-blocking read of sc[8] (overlaps next iteration's V-cycle!)
        if (clEnqueueReadBuffer(g.q, D.sc, CL_FALSE, 0, 64, D.h_sc, 0, nullptr, all_gpu ? &sc_ev : nullptr) != CL_SUCCESS) D.bad = true;
        if (all_gpu || (!std::getenv("FS_OCL_FLUSH") || std::atoi(std::getenv("FS_OCL_FLUSH")) >= 1)) clFlush(g.q);
        x.resize(n);
        it++;
        pending = true;
    }
    x.resize(n);
    if (sc_ev) { clWaitForEvents(1, &sc_ev); clReleaseEvent(sc_ev); sc_ev = nullptr; }
    if (res.seen < 0) res.seen = read_x(D, b, b_up, bn, x);
    else if (clEnqueueReadBuffer(g.q, D.cx64, CL_TRUE, 0, 8 * (size_t)n, x.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    if (D.bad) fail("--backend ocl: an OpenCL call failed in device float64 CG");
    D.midcheck(); // checks the last iteration if loop hit maxiter
    D.cgmode = 0;
    D.midcheck = nullptr;
    res.quit = stop == STILL;
    res.converged = stop != 0 && !res.quit;
    if (cg_keep && res.converged) {
        cg_hB.push_back(b);
        cg_hX.push_back(x);
        cg_hres = std::max(cg_hres, res.rel_res);
    }
    return true;
}

bool ocl_warm_cg(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, double tol, int maxiter, double etol, int delay, bool verbose, double rtol_e, double utol, CgResult &res)
{
    const OclPmg *pm = dynamic_cast<const OclPmg *>(&M);
    if (!pm || !pm->dv || !pm->dv->cg_ready || (const LinOp *)&pm->A != &A) return false;
    OclDev &D = *pm->dv;
    const size_t n = D.n;
    res = CgResult();
    double bn2 = 0;
    for (size_t i = 0; i < n; i++) bn2 += b[i] * b[i];
    const double bn = std::sqrt(bn2);
    if (bn == 0) { x.assign(n, 0.0); res.converged = true; return true; }

    // Upload b -> cb64, x0 -> cx64, mask fixed DOFs, compute exact float64 Ap = A x0 on device
    if (clEnqueueWriteBuffer(g.q, D.cb64, CL_FALSE, 0, 8 * n, b.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    clSetKernelArg(D.k_mask_d, 1, sizeof(cl_mem), &D.cb64);
    D.run(D.k_mask_d, n);
    if (clEnqueueWriteBuffer(g.q, D.cx64, CL_FALSE, 0, 8 * n, x.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    clSetKernelArg(D.k_mask_d, 1, sizeof(cl_mem), &D.cx64);
    D.run(D.k_mask_d, n);
    D.apply64(D.cx64, D.cap64);

    // Compute xb -> sc[3], xAx -> sc[1], xx0 -> sc[5] on device
    clSetKernelArg(D.k_dot_pAp, 2, sizeof(cl_mem), &D.cx64);
    clSetKernelArg(D.k_dot_pAp, 3, sizeof(cl_mem), &D.cb64);
    D.run(D.k_dot_pAp, OclDev::G1); D.run(D.k_red1, OclDev::G2); D.red2(D.k_red2_3);
    clSetKernelArg(D.k_dot_pAp, 3, sizeof(cl_mem), &D.cap64);
    D.run(D.k_dot_pAp, OclDev::G1); D.run(D.k_red1, OclDev::G2); D.red2(D.k_red2_1);
    clSetKernelArg(D.k_dot_pAp, 3, sizeof(cl_mem), &D.cx64);
    D.run(D.k_dot_pAp, OclDev::G1); D.run(D.k_red1, OclDev::G2); D.red2(D.k_red2_5);
    // Restore k_dot_pAp args
    clSetKernelArg(D.k_dot_pAp, 2, sizeof(cl_mem), &D.cp64);
    clSetKernelArg(D.k_dot_pAp, 3, sizeof(cl_mem), &D.cap64);
    double si[8] = {0};
    if (clEnqueueReadBuffer(g.q, D.sc, CL_TRUE, 0, 64, si, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    const char *scenv = std::getenv("FS_WARM_SCALE");
    const double xb = si[3], xAx = si[1], xx0 = si[5];
    const double c = (scenv && std::atoi(scenv) == 0) || !(xAx > 0) || !(xb > 0) ? 1.0 : xb / xAx;
    const double xn0 = std::fabs(c) * std::sqrt(std::max(0.0, xx0));

    // x *= c, r = b - c * Ap, ||r||^2 -> sc[2]
    clSetKernelArg(D.k_warm_xr, 2, 8, &c);
    D.run(D.k_warm_xr, OclDev::G1); D.run(D.k_red1, OclDev::G2); D.red2(D.k_red2_2);
    double r0_2 = 0;
    if (clEnqueueReadBuffer(g.q, D.sc, CL_TRUE, 16, 8, &r0_2, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    res.rel_res = std::sqrt(r0_2) / bn;
    if (verbose) std::fprintf(stderr, "  ocl warm start: scale %.6f, rel res %.3e\n", c, res.rel_res);
    if (res.rel_res <= tol) {
        if (c != 1.0) for (size_t i = 0; i < n; i++) x[i] *= c;
        res.converged = true;
        res.seen = res.rel_res;
        return true;
    }

    const double zero_d = 0.0;
    const double en0 = std::max(0.0, c * xb);
    double sc0[8] = {1.0, 0.0, r0_2, 0.0, en0, 0.0, 0.0, 0.0};
    if (clEnqueueFillBuffer(g.q, D.cp64, &zero_d, 8, 0, 8 * n, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    if (clEnqueueWriteBuffer(g.q, D.sc, CL_FALSE, 0, 64, sc0, 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;

    const char *swv = std::getenv("FS_OCL_F32_SWITCH");
    const double sw_tol = (tol >= 1e-8) ? (swv ? std::atof(swv) : 1e-4) : 0.0;
    bool in_f32 = (sw_tol > 0.0) && (res.rel_res > sw_tol);
    const char *rmv = std::getenv("FS_CG_RMIN");
    const bool rmin_rule = !(rmv && std::atoi(rmv) == 0);
    std::vector<double> gv, dstep;
    double rmin = res.rel_res;
    int it = 0, stop = 0;
    bool pending = false, need_resid_sync = false, just_replaced = false, rejected = false, defer_verify = false;
    Vec dummy;
    D.cgmode = 1;
    D.midcheck = [&]() -> bool {
        if (!pending) return false;
        pending = false;
        const double pAp = D.h_sc[1];
        const double rr = std::sqrt(std::max(0.0, D.h_sc[2]));
        if (!(pAp > 0)) {
            if (rr <= tol * bn || stop != 0) {
                if (stop == 0) stop = 1;
                gv.push_back(0.0); dstep.push_back(0.0);
                res.iters = it; res.rel_res = rr / bn;
                return true;
            }
            fail("conjugate gradient (ocl warm): operator or preconditioner is not positive definite (p'Ap = " + std::to_string(pAp) + ")");
        }
        const double n2 = D.h_sc[4];
        const double al = D.h_sc[0] / pAp;
        const double dk = std::fabs(al) * std::sqrt(std::max(0.0, D.h_sc[5]));
        gv.push_back(D.h_sc[7]);
        dstep.push_back(dk);
        res.iters = it;
        res.rel_res = rr / bn;
        if (just_replaced) { rmin = res.rel_res; just_replaced = false; }
        double ds = 0, es = 0;
        for (int j = std::max(0, it - delay); j < it; j++) { ds += dstep[j]; es += gv[j]; }
        if (verbose)
            std::fprintf(stderr, "  it %d (ocl warm %s): rel res %.3e, step/|x| %.3e\n",
                         it, in_f32 ? "32" : "64", res.rel_res, xn0 > 0 ? ds / xn0 : -1.0);
        if (in_f32 && res.rel_res <= sw_tol) { in_f32 = false; need_resid_sync = true; }
        if (utol > 0) {
            if (res.rel_res <= tol || (xn0 > 0 && ds <= utol * xn0 && (etol <= 0 || es <= etol * etol * n2) && res.rel_res <= rtol_e)) stop = 1;
        } else {
            if (res.rel_res <= tol) stop = 1;
            else if (etol > 0 && it >= delay && es <= etol * etol * n2 && res.rel_res <= rtol_e && (!rmin_rule || res.rel_res < rmin)) stop = 2;
        }
        if (!defer_verify && stop != 0 && (in_f32 || need_resid_sync) && (res.rel_res <= tol || rtol_e < 1e100)) {
            in_f32 = false; need_resid_sync = false;
            const double rt = replace_residual(D, bn, res.rel_res);
            if (rt <= std::max(tol, 2.0 * res.rel_res)) { res.rel_res = res.seen = rt; return true; }
            res.rel_res = rt; rmin = rt; stop = 0; rejected = true;
            return true;
        }
        rmin = std::min(rmin, res.rel_res);
        return stop != 0;
    };

    const bool all_gpu = D.t4dev && D.t4_dense_dev;
    const bool use_batch = all_gpu && n >= 3000 && (!std::getenv("FS_OCL_BATCH") || std::atoi(std::getenv("FS_OCL_BATCH")) != 0);
    cl_event sc_ev = nullptr;
    if (use_batch) {
        double h_sc_b[8][8];
        while (it < maxiter && stop == 0) {
            int bsz = (it == 0) ? (res.rel_res > 5e-2 ? 3 : (res.rel_res > 5e-3 ? 2 : 1)) : (res.rel_res > 1e-3 ? 2 : 1);
            bsz = std::min(bsz, std::min(8, maxiter - it));
            const bool batch_f32 = in_f32;
            for (int k = 0; k < bsz; k++) {
                pm->apply(dummy, dummy);
                D.cg_step(batch_f32);
                if (utol > 0) D.dot_pp();
                if (clEnqueueReadBuffer(g.q, D.sc, CL_FALSE, 0, 64, h_sc_b[k], 0, nullptr, (k + 1 == bsz) ? &sc_ev : nullptr) != CL_SUCCESS) D.bad = true;
            }
            clFlush(g.q);
            if (sc_ev) { clWaitForEvents(1, &sc_ev); clReleaseEvent(sc_ev); sc_ev = nullptr; }
            defer_verify = true;
            for (int k = 0; k < bsz; k++) {
                std::memcpy(D.h_sc, h_sc_b[k], 64);
                it++;
                pending = true;
                D.midcheck();
            }
            defer_verify = false;
            if (stop != 0 && (batch_f32 || need_resid_sync) && (res.rel_res <= tol || rtol_e < 1e100)) {
                in_f32 = false; need_resid_sync = false;
                const double rt = replace_residual(D, bn, res.rel_res);
                if (rt <= std::max(tol, 2.0 * res.rel_res)) { res.rel_res = res.seen = rt; break; }
                res.rel_res = rt; rmin = rt; stop = 0;
                continue;
            }
            if (stop != 0) break;
            if (need_resid_sync) {
                replace_residual(D, bn, res.rel_res);
                need_resid_sync = false; just_replaced = true;
            }
        }
    } else while (it < maxiter) {
        D.aborted = false;
        pm->apply(dummy, dummy);
        if (all_gpu && sc_ev) {
            clFlush(g.q);
            clWaitForEvents(1, &sc_ev);
            clReleaseEvent(sc_ev);
            sc_ev = nullptr;
            if (D.midcheck()) D.aborted = true;
        }
        if (D.aborted) {
            if (rejected) { rejected = false; continue; }
            break;
        }
        D.cg_step(in_f32);
        if (utol > 0) D.dot_pp();
        if (need_resid_sync) {
            replace_residual(D, bn, res.rel_res);
            need_resid_sync = false; just_replaced = true;
        }
        if (clEnqueueReadBuffer(g.q, D.sc, CL_FALSE, 0, 64, D.h_sc, 0, nullptr, all_gpu ? &sc_ev : nullptr) != CL_SUCCESS) D.bad = true;
        if (all_gpu || (!std::getenv("FS_OCL_FLUSH") || std::atoi(std::getenv("FS_OCL_FLUSH")) >= 1)) clFlush(g.q);
        it++;
        pending = true;
    }
    if (sc_ev) { clWaitForEvents(1, &sc_ev); clReleaseEvent(sc_ev); sc_ev = nullptr; }
    if (res.seen < 0) res.seen = read_x(D, b, true, bn, x);
    else if (clEnqueueReadBuffer(g.q, D.cx64, CL_TRUE, 0, 8 * n, x.data(), 0, nullptr, nullptr) != CL_SUCCESS) D.bad = true;
    if (D.bad) fail("--backend ocl: an OpenCL call failed in device warm CG");
    D.midcheck();
    D.cgmode = 0;
    D.midcheck = nullptr;
    res.converged = stop != 0;
    return true;
}
} // namespace fs
