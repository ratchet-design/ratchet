// The linear systems of a nonlinear solve on an OpenCL device (nl_gpu.hpp).
// - The fine tangent is applied element by element from the blocks the host packs for its own float32 kernels (Packed); a
//   new tangent costs their copy. Where a problem has more to it than those hold, it comes as 3 x 3 blocks and is brought
//   into sliced ELLPACK on the device (Sell).
// - Forces, tangent and the coarse matrix of the elements are made here too, in float64, from the displacements and the
//   plastic history of the last commit (NlElemDevice; FS_NL_GPU_RES=0: on the host). Contact stays on the host.
// - The preconditioner is the cycle of the host (NlPmg::vcycle, FastGeo::apply): one block Jacobi step before and after on
//   tet10, Chebyshev steps on tet4, aggregates, the coarsest matrix as a dense inverse. A coarsest matrix too large for that
//   is solved on the host, one short round trip per cycle.
// - x and the right side stay in float64. A solve ends on the residual b - A x taken with them, not on the recurrence.
// - Conjugate gradients take their step lengths on the device; the host reads the sums of each step to decide on
//   the stop, with up to FS_NL_GPU_BATCH steps on their way when no part of the cycle is its own.
#include "ocl_api.hpp"
#include "ocl_nl.hpp"
#include "ocl.hpp"
#include "ocl_build.hpp"
#include "ocl_modal.hpp"
#include "quant_pack.hpp"
#include "spin.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <mutex>
#include <type_traits>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#endif

namespace fs {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
const double begun = now(); // of the program

struct ClError : std::runtime_error { using std::runtime_error::runtime_error; };
void check(cl_int e, const char *what) { if (e != CL_SUCCESS) throw ClError(std::string(what) + ": OpenCL error " + std::to_string(e)); }

std::string info(cl_device_id d, cl_device_info what)
{
    size_t n = 0;
    if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::string s(n, 0);
    clGetDeviceInfo(d, what, n, &s[0], nullptr);
    while (!s.empty() && (s.back() == 0 || s.back() == ' ')) s.pop_back();
    return s;
}

// The same choice as in ocl.cpp: a GPU with float64, a discrete one first, then the one with the most memory
cl_device_id pick_gpu()
{
    cl_uint np = 0;
    if (!has_opencl() || clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || !np) return nullptr;
    std::vector<cl_platform_id> plats(np);
    clGetPlatformIDs(np, plats.data(), nullptr);
    cl_device_id best = nullptr;
    std::pair<int, cl_ulong> top{-1, 0};
    for (cl_platform_id p : plats) {
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || !nd) continue;
        std::vector<cl_device_id> ds(nd);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, ds.data(), nullptr);
        for (cl_device_id d : ds) {
            if ((" " + info(d, CL_DEVICE_EXTENSIONS) + " ").find(" cl_khr_fp64 ") == std::string::npos) continue;
            cl_bool uni = CL_TRUE;
            cl_ulong mem = 0;
            clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof uni, &uni, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, nullptr);
            const std::pair<int, cl_ulong> v{uni ? 0 : 1, mem};
            if (v > top) { top = v; best = d; }
        }
    }
    return best;
}

struct Kernels { // of one program
    cl_kernel fill, fill_h, apply, residual, residual_h, smooth, cheb_h, first, down, up, agg_part, agg_down, agg_up, dense;
    cl_kernel el_lin, el_svk, el_nh, el_pl, el_pls, svk_mean, ct_points, ct_nodes, nd_clear, sp_nodes, tie_fill, tie_sum, tie_give, tie_take, tie_down, tie_up, zero, nd_apply, nd_residual, nd_smooth;
    cl_kernel rs_pl, hs_pl, rs_el, rs_nh, nd_force, tg_pl, tg_pls, tg_el, tg_nh, nd_diag, co_pl, co_pls, co_el, co_nh, co_sum; // only in k64
    cl_kernel cg_zq, cg_dir, cg_dq, cg_step, cg_start, gm_dot, gm_sum, gm_sub, gm_keep, gm_next, add4, widen, narrow, rest;
};

template <class F> void over(std::ptrdiff_t n, const F &f) // f(lo, hi)
{
    if (fsspin::threads() > 1 && n >= 4096) fsspin::prange(n, f);
    else f(0, n);
}

// Copies to the device through pinned memory: twice as fast as from the arrays themselves, and those are free at once
struct Lane {
    static constexpr size_t PART = (size_t)2 << 20, PARTS = 24;
    cl_mem pinned = nullptr;
    unsigned char *at = nullptr;
    cl_event busy[PARTS] = {};
    size_t next = 0, total = 0; // total: bytes sent so far

    void open(cl_context ctx, cl_command_queue q)
    {
        cl_int e = 0;
        pinned = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, PART * PARTS, nullptr, &e);
        check(e, "clCreateBuffer");
        at = (unsigned char *)clEnqueueMapBuffer(q, pinned, CL_TRUE, CL_MAP_WRITE, 0, PART * PARTS, 0, nullptr, nullptr, &e);
        check(e, "clEnqueueMapBuffer");
    }
    void send(cl_command_queue q, cl_mem to, size_t offset, const void *from, size_t bytes)
    {
        gather(q, to, offset, 1, bytes, [&](size_t lo, size_t hi, unsigned char *p) { std::memcpy(p, (const unsigned char *)from + lo, hi - lo); });
    }
    // Units of unit bytes each, from offset on; write(lo, hi, p) puts units lo to hi - 1 to p, on several threads
    template <class F> void gather(cl_command_queue q, cl_mem to, size_t offset, size_t unit, size_t units, const F &write)
    {
        const size_t part = PART / unit, step = std::max<size_t>(1, 256 / unit); // step: of the threads
        total += unit * units;
        for (size_t done = 0; done < units; done += part) {
            const size_t len = std::min(part, units - done);
            cl_event &e = busy[next];
            unsigned char *p = at + PART * next;
            next = (next + 1) % PARTS;
            if (e) { check(clWaitForEvents(1, &e), "clWaitForEvents"); clReleaseEvent(e); e = nullptr; }
            const auto some = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { write(done + step * (size_t)lo, done + std::min(len, step * (size_t)hi), p + unit * step * (size_t)lo); };
            const size_t steps = (len + step - 1) / step;
            if (fsspin::threads() > 1 && unit * len >= 65536) fsspin::prange((std::ptrdiff_t)steps, some);
            else some(0, (std::ptrdiff_t)steps);
            check(clEnqueueWriteBuffer(q, to, CL_FALSE, offset + unit * done, unit * len, p, 0, nullptr, &e), "clEnqueueWriteBuffer");
            clFlush(q);
        }
    }
};

// One device and queue for the program; it lives until the program ends
struct Device {
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    Kernels k32{}, k64{}; // the Krylov vectors in float32, in float64
    std::string name, err;
    std::string start; // what its start took
    Lane lane;

    Device()
    {
        try { init(); }
        catch (const std::exception &e) { err = e.what(); }
        catch (...) { err = "unknown error"; }
    }
    void init()
    {
        double last = now();
        char s[64];
        std::snprintf(s, sizeof s, "from %.0f ms on:", 1e3 * (last - begun));
        start = s;
        const auto took = [&](const char *what) {
            std::snprintf(s, sizeof s, " %s %.0f", what, 1e3 * (now() - last));
            start += s;
            last = now();
        };
        cl_int e = 0;
        if (const OclShared o = ocl_shared ? ocl_shared() : OclShared(); o.queue) { // those of the program: a second pair opened meanwhile doubles the time of both
            dev = (cl_device_id)o.device; ctx = (cl_context)o.context; q = (cl_command_queue)o.queue;
            clRetainContext(ctx); // for good: the static solver gives its own back when its programs do not build
            clRetainCommandQueue(q);
            took("shared queue");
        }
        else {
            dev = pick_gpu();
            if (!dev) throw ClError("no OpenCL GPU with float64 (cl_khr_fp64) found");
            ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
            check(e, "clCreateContext");
            took("context");
            q = clCreateCommandQueue(ctx, dev, 0, &e);
            check(e, "clCreateCommandQueue");
            took("queue");
        }
        name = info(dev, CL_DEVICE_NAME);
        lane.open(ctx, q);
        took("buffers");
        const char *cd = std::getenv("FS_OCL_CACHE");
        const std::string ed = exe_dir(), cache = cd ? cd : ed + "/clcache";
        std::error_code ec;
        std::filesystem::create_directories(cache, ec);
        std::string file;
        const char *kd = std::getenv("FS_NL_GPU_KERNELS");
        for (const std::string &d : {std::string(kd ? kd : ""), ed + "/../kernels", ed + "/kernels", ed + "/../ocl/kernels"})
            if (!d.empty() && std::filesystem::exists(d + "/nl_bsr.cl", ec)) { file = d + "/nl_bsr.cl"; break; }
        if (file.empty()) throw ClError("nl_bsr.cl not found (FS_NL_GPU_KERNELS = its folder)");
        std::ifstream in(file, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        Program made[2];
        const auto make = [&](bool wide) {
            made[wide].reset(build(ss.str(), wide ? "-cl-std=CL1.2 -cl-mad-enable -DKR64" : "-cl-std=CL1.2 -cl-mad-enable", cache));
        };
        at_once({[&] { make(false); }, [&] { make(true); }});
        for (bool wide : {false, true}) {
            cl_program p = made[wide].get();
            Kernels &k = wide ? k64 : k32;
#define K(n) k.n = clCreateKernel(p, #n, &e); check(e, #n);
            K(fill) K(fill_h) K(apply) K(residual) K(residual_h) K(smooth) K(cheb_h) K(first) K(down) K(up) K(agg_part) K(agg_down) K(agg_up) K(dense)
            K(el_lin) K(el_svk) K(el_nh) K(el_pl) K(el_pls) K(svk_mean) K(ct_points) K(ct_nodes) K(nd_clear) K(sp_nodes) K(tie_fill) K(tie_sum) K(tie_give) K(tie_take) K(tie_down) K(tie_up) K(zero) K(nd_apply) K(nd_residual) K(nd_smooth)
            K(cg_zq) K(cg_dir) K(cg_dq) K(cg_step) K(cg_start) K(gm_dot) K(gm_sum) K(gm_sub) K(gm_keep) K(gm_next) K(add4) K(widen) K(narrow) K(rest)
            if (wide) { K(rs_pl) K(hs_pl) K(rs_el) K(rs_nh) K(nd_force) K(tg_pl) K(tg_pls) K(tg_el) K(tg_nh) K(nd_diag) K(co_pl) K(co_pls) K(co_el) K(co_nh) K(co_sum) }
#undef K
        }
        took("programs");
        std::snprintf(s, sizeof s, " ms, up at %.0f ms", 1e3 * (now() - begun));
        start += s;
    }
    struct Release { void operator()(cl_program p) const { if (p) clReleaseProgram(p); } };
    using Program = std::unique_ptr<std::remove_pointer_t<cl_program>, Release>; // its kernels keep it as long as they need it
    cl_program build(const std::string &src, const std::string &opts, const std::string &cache)
    {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : src + '\0' + opts + '\0' + name + '|' + info(dev, CL_DEVICE_VERSION) + '|' + info(dev, CL_DRIVER_VERSION)) { h ^= c; h *= 1099511628211ull; }
        char hex[40];
        std::snprintf(hex, sizeof hex, "/%016llx.clbin", (unsigned long long)h);
        const std::string path = cache + hex;
        cl_int e = 0;
        if (std::ifstream f(path, std::ios::binary); f) {
            std::stringstream s;
            s << f.rdbuf();
            const std::string bin = s.str();
            const unsigned char *bp = (const unsigned char *)bin.data();
            const size_t len = bin.size();
            cl_int st = 0;
            cl_program p = clCreateProgramWithBinary(ctx, 1, &dev, &len, &bp, &st, &e);
            if (e == CL_SUCCESS && st == CL_SUCCESS && clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr) == CL_SUCCESS) return p;
            if (p) clReleaseProgram(p);
        }
        const char *sp = src.c_str();
        const size_t sl = src.size();
        Program keep(clCreateProgramWithSource(ctx, 1, &sp, &sl, &e));
        check(e, "clCreateProgramWithSource");
        cl_program p = keep.get();
        if (clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr) != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, 0);
            clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
            throw ClError("nl_bsr.cl does not build:\n" + log);
        }
        size_t len = 0;
        clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof len, &len, nullptr);
        std::vector<unsigned char> bin(len);
        unsigned char *bp = bin.data();
        clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr);
        keep_binary(path, bin);
        return keep.release();
    }
};
Device &device() { static Device *d = new Device; return *d; } // never freed: drivers may be gone at exit

struct Buf {
    cl_mem m = nullptr;
    size_t cap = 0;
    Buf() = default;
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    ~Buf() { if (m) clReleaseMemObject(m); }
    void need(size_t bytes)
    {
        bytes = std::max<size_t>(bytes, 64);
        if (bytes <= cap) return;
        if (m) clReleaseMemObject(m);
        m = nullptr; cap = 0;
        cl_int e = 0;
        m = clCreateBuffer(device().ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
        check(e, "clCreateBuffer");
        cap = bytes;
    }
    template <class T> void put(const T *p, size_t n) { need(n * sizeof(T)); put_at(p, n, 0); }
    template <class T> void put_at(const T *p, size_t n, size_t at) { device().lane.send(device().q, m, at * sizeof(T), p, n * sizeof(T)); }
    template <class T> void get(T *p, size_t n, size_t at = 0) const
    {
        check(clEnqueueReadBuffer(device().q, m, CL_TRUE, at * sizeof(T), n * sizeof(T), p, 0, nullptr, nullptr), "clEnqueueReadBuffer");
    }
    void swap(Buf &o) { std::swap(m, o.m); std::swap(cap, o.cap); }
};

// A few numbers for the host, asked for ahead of time. Looking for them all the time is a tenth of a millisecond faster than to
// be woken by the driver.
struct Reply {
    cl_mem pinned = nullptr;
    unsigned char *at = nullptr;
    size_t cap = 0;
    cl_event last = nullptr;
    Reply() = default;
    Reply(const Reply &) = delete;
    Reply &operator=(const Reply &) = delete;
    ~Reply() { drop(); }
    void drop()
    {
        if (last) clReleaseEvent(last);
        if (at) { clEnqueueUnmapMemObject(device().q, pinned, at, 0, nullptr, nullptr); clFinish(device().q); }
        if (pinned) clReleaseMemObject(pinned);
        last = nullptr; pinned = nullptr; at = nullptr; cap = 0;
    }
    void need(size_t bytes)
    {
        if (bytes <= cap) return;
        drop();
        cl_int e = 0;
        pinned = clCreateBuffer(device().ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &e);
        check(e, "clCreateBuffer");
        at = (unsigned char *)clEnqueueMapBuffer(device().q, pinned, CL_TRUE, CL_MAP_READ, 0, bytes, 0, nullptr, nullptr, &e);
        check(e, "clEnqueueMapBuffer");
        cap = bytes;
    }
    void ask(const Buf &b, size_t offset, size_t bytes, size_t to = 0) // to: byte here
    {
        if (last) { clReleaseEvent(last); last = nullptr; }
        check(clEnqueueReadBuffer(device().q, b.m, CL_FALSE, offset, bytes, at + to, 0, nullptr, &last), "clEnqueueReadBuffer");
        clFlush(device().q);
    }
    template <class T> const T *take(size_t from = 0) // the queue is in order: with the last one all of them have come
    {
        while (last) {
            cl_int st = CL_COMPLETE;
            cl_int e = clGetEventInfo(last, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, nullptr);
            if (e == CL_SUCCESS && st > CL_COMPLETE) { cpu_relax(); continue; }
            clReleaseEvent(last);
            last = nullptr;
            check(e, "clGetEventInfo");
            check(st, "clEnqueueReadBuffer");
        }
        return (const T *)(at + from);
    }
};

// Reads to the host through pinned memory, the parts that have come are copied while the others are on their way
struct Back {
    static constexpr size_t PART = (size_t)2 << 20;
    cl_mem pinned = nullptr;
    unsigned char *at = nullptr;
    size_t cap = 0, asked = 0, part = 0;
    std::vector<cl_event> ev; // the parts of asked bytes on their way
    Back() = default;
    Back(const Back &) = delete;
    Back &operator=(const Back &) = delete;
    ~Back() { drop(); }
    void forget() { for (cl_event &e : ev) if (e) clReleaseEvent(e); ev.clear(); }
    void drop()
    {
        forget();
        if (at) { clEnqueueUnmapMemObject(device().q, pinned, at, 0, nullptr, nullptr); clFinish(device().q); }
        if (pinned) clReleaseMemObject(pinned);
        pinned = nullptr; at = nullptr; cap = 0;
    }
    template <class F> void read(const Buf &b, size_t bytes, size_t unit, const F &use) { ask(b, bytes, unit); take(unit, use); }
    void ask(const Buf &b, size_t bytes, size_t unit)
    {
        forget();
        Device &d = device();
        cl_int e = 0;
        if (cap < bytes) {
            drop();
            pinned = clCreateBuffer(d.ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &e);
            check(e, "clCreateBuffer");
            at = (unsigned char *)clEnqueueMapBuffer(d.q, pinned, CL_TRUE, CL_MAP_READ, 0, bytes, 0, nullptr, nullptr, &e);
            check(e, "clEnqueueMapBuffer");
            cap = bytes;
        }
        part = PART / unit * unit;
        asked = bytes;
        ev.assign((bytes + part - 1) / part, nullptr);
        for (size_t i = 0; i < ev.size() && e == CL_SUCCESS; i++)
            e = clEnqueueReadBuffer(d.q, b.m, CL_FALSE, i * part, std::min(part, bytes - i * part), at + i * part, 0, nullptr, &ev[i]);
        clFlush(d.q);
        check(e, "clEnqueueReadBuffer");
    }
    // use(first byte, bytes, p) of whole units, on several threads. After a failure undo() of the parts used
    template <class F> void take(size_t unit, const F &use) { take(unit, use, [](size_t, size_t, const unsigned char *) {}); }
    template <class F, class G> void take(size_t unit, const F &use, const G &undo)
    {
        cl_int e = CL_SUCCESS;
        for (size_t i = 0; i < ev.size(); i++) {
            const cl_int w = clWaitForEvents(1, &ev[i]);
            clReleaseEvent(std::exchange(ev[i], nullptr));
            if (e == CL_SUCCESS && w != CL_SUCCESS && i > 0) undo(0, i * part, at);
            if (e == CL_SUCCESS) e = w;
            if (e != CL_SUCCESS) continue;
            const size_t lo = i * part, len = std::min(part, asked - lo) / unit, step = std::max<size_t>(1, 4096 / unit), steps = (len + step - 1) / step;
            const auto some = [&](std::ptrdiff_t a, std::ptrdiff_t z) {
                const size_t from = lo + unit * step * (size_t)a, to = lo + unit * std::min(len, step * (size_t)z);
                use(from, to - from, at + from);
            };
            if (fsspin::threads() > 1 && steps >= 16) fsspin::prange((std::ptrdiff_t)steps, some);
            else some(0, (std::ptrdiff_t)steps);
        }
        ev.clear();
        check(e, "clEnqueueReadBuffer");
    }
};

struct Local { size_t bytes; };
void arg(cl_kernel k, cl_uint i, const Buf &b) { check(clSetKernelArg(k, i, sizeof(cl_mem), &b.m), "clSetKernelArg"); }
void arg(cl_kernel k, cl_uint i, const Local &l) { check(clSetKernelArg(k, i, l.bytes, nullptr), "clSetKernelArg"); }
void arg(cl_kernel k, cl_uint i, int v) { check(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg"); }
void arg(cl_kernel k, cl_uint i, float v) { check(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg"); }
void arg(cl_kernel k, cl_uint i, double v) { check(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg"); }

// The kernel over items work items, the global size filled up to whole groups of 64
template <class... A> void run(cl_kernel k, size_t items, const A &...a)
{
    cl_uint i = 0;
    (arg(k, i++, a), ...);
    const size_t local = 64, global = (std::max<size_t>(items, 1) + 63) / 64 * 64;
    check(clEnqueueNDRangeKernel(device().q, k, 1, nullptr, &global, &local, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
}
constexpr size_t VEC = 4096; // work items of the vector kernels
const Local SUMS{64 * sizeof(double)};

struct Sell { // a matrix of 3 x 3 blocks on the device
    int slots = 0, nodes = 0;
    size_t blocks = 0; // of the matrix, without the filling
    bool brief = false; // in float16, for the kernels that end in _h
    Buf sptr, len, perm, src, col, val, raw, scale;

    template <class I> void pattern(int n, const I *ptr, const int *c)
    {
        constexpr int window = 4096;
        nodes = n;
        blocks = (size_t)ptr[n];
        slots = (n + 31) / 32 * 32;
        std::vector<int> pm((size_t)slots, -1), ln((size_t)slots, 0), sr((size_t)slots, 0), sp((size_t)slots / 32 + 1, 0);
        std::iota(pm.begin(), pm.begin() + n, 0);
        over((n + window - 1) / window, [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t w = lo; w < hi; w++)
                std::stable_sort(pm.begin() + w * window, pm.begin() + std::min<std::ptrdiff_t>(n, (w + 1) * window),
                                 [&](int a, int b) { return ptr[a + 1] - ptr[a] > ptr[b + 1] - ptr[b]; });
        });
        for (int s = 0; s < n; s++) { ln[(size_t)s] = (int)(ptr[pm[(size_t)s] + 1] - ptr[pm[(size_t)s]]); sr[(size_t)s] = (int)ptr[pm[(size_t)s]]; }
        for (int s = 0; s < slots; s += 32) sp[(size_t)s / 32 + 1] = sp[(size_t)s / 32] + *std::max_element(&ln[(size_t)s], &ln[(size_t)s] + 32);
        if ((size_t)sp.back() * 288 > (size_t)INT32_MAX) throw ClError("matrix too large for 32-bit places");
        NoInitVec<int> cs(32 * (size_t)sp.back());
        over(slots / 32, [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t b = lo; b < hi; b++)
                for (int k = 0; k < sp[(size_t)b + 1] - sp[(size_t)b]; k++)
                    for (int l = 0; l < 32; l++) {
                        const size_t s = 32 * (size_t)b + (size_t)l;
                        cs[32 * (size_t)(sp[(size_t)b] + k) + (size_t)l] = k < ln[s] ? 3 * c[sr[s] + k] : 0;
                    }
        });
        sptr.put(sp.data(), sp.size());
        len.put(ln.data(), ln.size());
        perm.put(pm.data(), pm.size());
        src.put(sr.data(), sr.size());
        col.put(cs.data(), cs.size());
        val.need(288 * (size_t)sp.back() * (brief ? 2 : sizeof(float)));
        if (brief) scale.need(sizeof(float) * (size_t)slots);
    }
    void values(const float *v, bool strips)
    {
        raw.put(v, 9 * blocks);
        if (brief) run(device().k32.fill_h, (size_t)slots, sptr, len, perm, src, raw, val, scale, slots);
        else run(device().k32.fill, (size_t)slots, sptr, len, perm, src, raw, val, slots, (int)strips);
    }
    // k(this matrix, args...)
    template <class... A> void run_on(cl_kernel k, const A &...a) const
    {
        if (brief) run(k, (size_t)slots, sptr, len, perm, col, val, scale, a..., slots);
        else run(k, (size_t)slots, sptr, len, perm, col, val, a..., slots);
    }
};

// The nodes of a TiedNodes, both ways: what a slave follows, and what the nodes it follows get of its force
struct Ties {
    int slaves = 0, masters = 0;
    Buf node, on, ptr, q, w;   // of the slaves
    Buf to, mptr, from, mw, T; // to: place of a master's force; T: the forces of the slaves
    std::vector<int> at;       // like to
    std::vector<std::pair<int, int>> held; // node of a slave, its tied directions as bits

    // place(node): where its force goes. all: the slaves are among the masters too, with nothing to get
    template <class F> void put(const TiedNodes &t, bool all, const F &place)
    {
        held.clear(); at.clear();
        std::vector<int> nd, p{0}, tq, no(t.id.size(), -1), mp{0}, mf;
        std::vector<unsigned char> bits;
        std::vector<float> tw, mv;
        std::vector<std::vector<std::pair<int, const TieTerm *>>> get; // of each master: slave, term
        const auto master = [&](int c) -> size_t {
            if (no[(size_t)c] < 0) { no[(size_t)c] = (int)get.size(); get.emplace_back(); at.push_back(place(c)); }
            return (size_t)no[(size_t)c];
        };
        for (int c = 0; c < (int)t.id.size(); c++) {
            if (t.id[(size_t)c] < 0) continue;
            int on_ = 7; // a direction that is not tied has the node itself as its term
            const int k = (int)nd.size();
            for (const TieTerm &a : t.terms[(size_t)t.id[(size_t)c]]) {
                if (a.q == c) { for (int d = 0; d < 3; d++) if (a.w[d] != 0.0) on_ &= ~(1 << d); continue; }
                tq.push_back(a.q);
                for (double v : a.w) tw.push_back((float)v);
                get[master(a.q)].push_back({k, &a});
            }
            if (all) master(c);
            nd.push_back(c); bits.push_back((unsigned char)on_); p.push_back((int)tq.size());
            held.push_back({c, on_});
        }
        for (const auto &g : get) {
            for (const auto &a : g) { mf.push_back(a.first); for (double v : a.second->w) mv.push_back((float)v); }
            mp.push_back((int)mf.size());
        }
        slaves = (int)nd.size(); masters = (int)get.size();
        if (!slaves) return;
        if (tq.empty()) { tq.push_back(0); tw.resize(3); mf.push_back(0); mv.resize(3); }
        if (at.empty()) at.push_back(0);
        node.put(nd.data(), nd.size()); on.put(bits.data(), bits.size()); ptr.put(p.data(), p.size()); q.put(tq.data(), tq.size()); w.put(tw.data(), tw.size());
        to.put(at.data(), at.size()); mptr.put(mp.data(), mp.size()); from.put(mf.data(), mf.size()); mw.put(mv.data(), mv.size());
        at.resize((size_t)masters);
        T.need(sizeof(float) * 3 * (size_t)slaves);
    }
};

// The tangent as the host packs it. Each element writes the forces of its ten nodes to places of its own, where those of a
// node stand side by side with one more for the contact; a pass over the nodes adds them up.
struct Packed {
    struct Set { // the elements of one kernel
        int kind = 0;
        bool curved = false;
        int blocks = 0;
        std::vector<std::pair<size_t, int>> parts; // group of the host, its first block here
        Buf conn, to, ji, wl, wm, st, st_sm;
        Buf pp, node, place, lc, ls, le; // the patches of 64 lanes, see EL_IN in nl_bsr.cl
        Buf head, slot, more;            // PL, PLS: what every block has, its place in more or -1, what those that yield have besides
        NoInitVec<float> has, hwl, hwm;  // what the device has: PLS head, wl, wm
        bool same = false, shaped = false, solid = false; // has holds; ji, wl and wm are there; el to gw are
        int base = 0;                    // its first lane among those of all sets
        Buf el, cur, gj, gw;             // of the elements in float64, see nl_bsr.cl
    };
    PackedTangent t;
    std::vector<std::unique_ptr<Set>> sets;
    std::vector<std::array<uint64_t, 3>> key;
    int nodes = 0;
    std::vector<int> ptr, sum, cid, nds; // sum: like ptr, for the places in F; cid: contact node -> its number, -1; nds: back
    int most = 1;                   // nodes of a patch
    Buf F, P, Q;                    // forces, ptr, sum
    bool held = false;              // the element state is that of the last tangent() below
    NlElems from;                   // where hist and the curves come from
    bool has_u = false, has_u0 = false;
    NoInitVec<double> hu, hu0;      // the displacements U, and those the increment began with
    Buf U, U0, hist, curve, W, Y, flag; // W: what the elements write, on the way to Y
    Back back;
    Reply told;                     // flag
    Back hist_back;                 // the history that commit() has made
    Reply hist_told;
    std::vector<int> lane_of;       // of an element among those of all sets, -1: curved
    uint64_t coarse_ver = 0;
    size_t coarse_n = 0;
    Buf cp, cfrom;
    int points = 0;
    NoInitVec<int> nd;              // t.pt_node that the lists of the contact are made from
    Buf cpp, cnd, cto, clc, cls, cle, cs, cf, cptr, last, C; // the contact points in patches, as the elements
    int cmost = 1;                  // nodes of a patch of them
    int spun = 0;                   // nodes with springs
    Buf sp, sn, sl, so, sk;         // of sp_nodes in nl_bsr.cl
    std::vector<int> spl;           // like sl
    Ties tie;
    uint64_t tie_ver = 0;           // tied_version() of tie
    Buf xt;                         // the vector with the slaves where their masters take them
    std::vector<int> adds;          // the places that springs and ties add to, sorted
    Buf add;

    void layout(int n)
    {
        nodes = n;
        sets.clear();
        held = has_u = has_u0 = false;
        from = {};
        coarse_ver = 0;
        for (size_t i = 0; i < t.groups.size(); i++) {
            const auto &g = t.groups[i];
            Set *s = nullptr;
            for (auto &o : sets) if (o->kind == g.kind && o->curved == g.curved) s = o.get();
            if (!s) { sets.push_back(std::make_unique<Set>()); s = sets.back().get(); s->kind = g.kind; s->curved = g.curved; }
            s->parts.push_back({i, s->blocks});
            s->blocks += g.blocks;
        }
        for (size_t k = 1; k < sets.size(); k++) sets[k]->base = sets[k - 1]->base + 8 * sets[k - 1]->blocks;
        int elems = 0;
        for (const auto &g : t.groups) for (int e = 0; e < g.n_el; e++) elems = std::max(elems, g.elems[e] + 1);
        std::vector<char> seen((size_t)elems, 0);
        lane_of.assign((size_t)elems, -1);
        ptr.assign((size_t)n + 1, 0);
        std::vector<std::vector<int>> conn(sets.size()), to(sets.size());
        for (size_t k = 0; k < sets.size(); k++) {
            conn[k].assign(80 * (size_t)sets[k]->blocks, 0);
            to[k].assign(80 * (size_t)sets[k]->blocks, -1);
            for (auto [i, at] : sets[k]->parts) {
                const auto &g = t.groups[i];
                for (int e = 0; e < g.n_el; e++) {
                    if (std::exchange(seen[(size_t)g.elems[e]], 1)) continue;
                    if (!g.curved) lane_of[(size_t)g.elems[e]] = sets[k]->base + 8 * at + e;
                    for (int a = 0; a < 10; a++) {
                        const size_t w = 80 * (size_t)(e / 8) + 8 * (size_t)a + (size_t)(e % 8);
                        const int p = g.conn[w] / 4;
                        conn[k][80 * (size_t)at + w] = 3 * p;
                        to[k][80 * (size_t)at + w] = 0;
                        ptr[(size_t)p + 1]++;
                    }
                }
            }
        }
        for (int p = 0; p < n; p++) ptr[(size_t)p + 1] += ptr[(size_t)p] + 1;
        std::vector<int> at(ptr.begin(), ptr.end() - 1);
        for (size_t k = 0; k < sets.size(); k++) {
            for (size_t w = 0; w < to[k].size(); w++) if (to[k][w] == 0) to[k][w] = at[(size_t)conn[k][w] / 3]++;
            std::vector<int> c(conn[k].size());
            for (size_t lo = 0; lo < c.size(); lo += 640) { // a lane without an element takes a node of its patch
                const size_t hi = std::min(c.size(), lo + 640);
                int any = 0;
                for (size_t w = lo; w < hi; w++) if (to[k][w] >= 0) { any = conn[k][w]; break; }
                for (size_t w = lo; w < hi; w++) c[w] = (to[k][w] >= 0 ? conn[k][w] : any) / 3;
            }
            qpack::PatchConn16 pc;
            qpack::pack_conn16(c.size() / 10, 10, c.data(), pc);
            sets[k]->conn.put(pc.a.data(), pc.a.size());
            sets[k]->to.put(to[k].data(), to[k].size());
        }
        P.put(ptr.data(), ptr.size());
        patches(n, conn, to);
        const size_t all = 3 * (size_t)sum.back();
        F.need(sizeof(float) * all);
        run(device().k32.zero, all, F, (int)all);
        cid.assign((size_t)n, -1);
        nds.clear();
        nd.clear();
        points = 0;
        adds.clear();
        tie_ver = 0;
    }

    // The springs of t and the ties of prob
    void beside(const NonlinearProblem &prob)
    {
        std::map<int, std::vector<const PackedTangent::Spring *>> by;
        for (const auto &s : t.springs) by[s.node].push_back(&s);
        std::vector<int> p{0}, node, o;
        std::vector<float> k;
        spl.clear();
        for (const auto &b : by) {
            for (const auto *s : b.second) { o.push_back(s->other); o.push_back(s->shift); k.insert(k.end(), s->k, s->k + 9); }
            p.push_back((int)o.size() / 2); node.push_back(b.first); spl.push_back(sum[(size_t)b.first + 1] - 1);
        }
        spun = (int)node.size();
        if (spun) {
            sp.put(p.data(), p.size()); sn.put(node.data(), node.size()); sl.put(spl.data(), spl.size());
            so.put(o.data(), o.size()); sk.put(k.data(), k.size());
        }
        if (const uint64_t ver = prob.tied_version(); ver != tie_ver || !ver) {
            TiedNodes a;
            if (ver) prob.tied_nodes(a);
            tie.put(a, false, [&](int c) { return sum[(size_t)c + 1] - 1; });
            tie_ver = ver;
        }
        std::vector<int> now_(spl);
        if (tie.slaves) now_.insert(now_.end(), tie.at.begin(), tie.at.end());
        std::sort(now_.begin(), now_.end());
        now_.erase(std::unique(now_.begin(), now_.end()), now_.end());
        if (now_ == adds) return;
        if (!adds.empty()) run(device().k32.nd_clear, adds.size(), add, F, (int)adds.size());
        adds = std::move(now_);
        if (!adds.empty()) add.put(adds.data(), adds.size());
    }

    // The lanes in patches of 64: a force goes to F once per patch and node. The last place of a node in F is for the contact
    void patches(int n, const std::vector<std::vector<int>> &conn, const std::vector<std::vector<int>> &to)
    {
        struct Patch { std::vector<int> node; std::vector<unsigned short> lc, ls, le; };
        std::vector<std::vector<Patch>> all(sets.size());
        sum.assign((size_t)n + 1, 0);
        most = 1;
        for (size_t k = 0; k < sets.size(); k++) {
            all[k].resize(((size_t)sets[k]->blocks + 7) / 8);
            over_blocks(all[k].size(), [&](size_t g) {
                Patch &p = all[k][g];
                const size_t lo = 640 * g, len = std::min<size_t>(640, conn[k].size() - lo);
                const int *c = &conn[k][lo], *t = &to[k][lo];
                for (size_t w = 0; w < len; w++) if (t[w] >= 0) p.node.push_back(c[w]);
                std::sort(p.node.begin(), p.node.end());
                p.node.erase(std::unique(p.node.begin(), p.node.end()), p.node.end());
                p.lc.assign(640, 0xffff);
                p.ls.assign(p.node.size() + 1, 0);
                p.le.assign(640, 0);
                for (size_t w = 0; w < len; w++) if (t[w] >= 0) {
                    p.lc[w] = (unsigned short)(std::lower_bound(p.node.begin(), p.node.end(), c[w]) - p.node.begin());
                    p.ls[(size_t)p.lc[w] + 1]++;
                }
                for (size_t i = 0; i + 1 < p.ls.size(); i++) p.ls[i + 1] = (unsigned short)(p.ls[i + 1] + p.ls[i]);
                std::vector<unsigned short> at(p.ls.begin(), p.ls.end());
                for (size_t w = 0; w < len; w++) if (t[w] >= 0) p.le[at[p.lc[w]]++] = (unsigned short)(10 * (8 * (w / 80) + w % 8) + w % 80 / 8);
            });
            for (const Patch &p : all[k]) { most = std::max(most, (int)p.node.size()); for (int c : p.node) sum[(size_t)c / 3 + 1]++; }
        }
        for (int p = 0; p < n; p++) sum[(size_t)p + 1] += sum[(size_t)p] + 1;
        std::vector<int> at(sum.begin(), sum.end() - 1);
        size_t places = 0, used = 0;
        for (size_t k = 0; k < sets.size(); k++) {
            std::vector<int> pp{0}, node, place;
            std::vector<unsigned short> lc, ls, le;
            for (const Patch &p : all[k]) {
                for (int c : p.node) { node.push_back(c); place.push_back(at[(size_t)c / 3]++); }
                pp.push_back((int)node.size());
                lc.insert(lc.end(), p.lc.begin(), p.lc.end());
                ls.insert(ls.end(), p.ls.begin(), p.ls.end());
                le.insert(le.end(), p.le.begin(), p.le.end());
            }
            Set &s = *sets[k];
            s.pp.put(pp.data(), pp.size()); s.node.put(node.data(), node.size()); s.place.put(place.data(), place.size());
            s.lc.put(lc.data(), lc.size()); s.ls.put(ls.data(), ls.size()); s.le.put(le.data(), le.size());
            places += node.size(); used += all[k].size();
        }
        Q.put(sum.data(), sum.size());
        if (const char *e = std::getenv("FS_NL_TRACE"); e && std::atoi(e) != 0) std::fprintf(stderr, "  [G] %zu patches, %.0f nodes each, at most %d\n", used, (double)places / (double)std::max<size_t>(1, used), most);
    }

    static constexpr size_t RUN = 256; // blocks looked at together
    // f(run) for all runs of m blocks: whether it has changed. Those that have go from has, vectors of eight floats, to the device
    template <class F> static void changed(Buf &to, const NoInitVec<float> &has, size_t vectors, size_t at, size_t m, const F &f)
    {
        std::vector<char> dirty((m + RUN - 1) / RUN, 0);
        over_blocks(dirty.size(), [&](size_t r) { dirty[r] = f(at + RUN * r, at + std::min(m, RUN * (r + 1))); });
        for (size_t r = 0, e; r < dirty.size(); r = e + 1) {
            for (e = r; e < dirty.size() && dirty[e]; e++) {}
            if (e > r) to.put_at(&has[8 * vectors * (at + RUN * r)], 8 * vectors * (std::min(m, RUN * e) - RUN * r), 8 * vectors * (at + RUN * r));
        }
    }
    template <class F> static void over_blocks(size_t n, const F &f)
    {
        const auto some = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) f((size_t)i); };
        if (fsspin::threads() > 1 && n > 1) fsspin::prange((std::ptrdiff_t)n, some);
        else some(0, (std::ptrdiff_t)n);
    }
    // from: vectors of the blocks at, at + 1, ... Sends those that differ from has
    static void refresh(Buf &to, NoInitVec<float> &has, const float *from, size_t vectors, size_t at, size_t m, bool all)
    {
        const size_t w = 8 * vectors;
        changed(to, has, vectors, at, m, [&](size_t lo, size_t hi) {
            const float *f = from + w * (lo - at);
            if (!all && !std::memcmp(&has[w * lo], f, sizeof(float) * w * (hi - lo))) return false;
            std::memcpy(&has[w * lo], f, sizeof(float) * w * (hi - lo));
            return true;
        });
    }

    // The plastic blocks. Most of a part stays elastic as a rule, and with small deflection those blocks stay as they are.
    // PL: 5 sets (points, smoother) of 17 vectors, 12 more where one of them yields. PLS: J, lambda and mu, and 45 more.
    void plastic(Set &s)
    {
        const bool fresh = !std::exchange(s.same, true);
        const bool small = s.kind == PackedTangent::PLS;
        const size_t b = (size_t)s.blocks, nh = small ? 11 : 85, nm = small ? 45 : 60;
        std::vector<int> slot(b), on;
        for (auto [i, at0] : s.parts) {
            const auto &g = t.groups[i];
            const size_t at = (size_t)at0;
            over_blocks((size_t)g.blocks, [&](size_t k) {
                bool y = small && g.yields[k];
                if (!small)
                    for (int c = 0; c < 5 && !y; c++) {
                        const float *v = (c < 4 ? g.st + 8 * 29 * (4 * k + (size_t)c) : g.st_sm + 8 * 29 * k) + 8 * 17;
                        float a = 0.0f;
                        for (int q = 0; q < 48; q++) a += std::fabs(v[q]);
                        y = a != 0.0f;
                    }
                slot[at + k] = y ? 1 : -1;
            });
        }
        for (size_t k = 0; k < b; k++) if (slot[k] > 0) { slot[k] = (int)on.size(); on.push_back((int)k); }
        s.slot.put(slot.data(), b);
        s.head.need(sizeof(float) * 8 * nh * b);
        s.more.need(sizeof(float) * 8 * nm * on.size());
        if (small) s.has.resize(8 * nh * b);
        Device &d = device();
        for (auto [i, at0] : s.parts) {
            const auto &g = t.groups[i];
            const size_t at = (size_t)at0, m = (size_t)g.blocks, v = 8 * sizeof(float);
            if (small)
                changed(s.head, s.has, nh, at, m, [&](size_t lo, size_t hi) {
                    bool diff = fresh;
                    for (size_t k = lo; k < hi; k++) { // lambda and mu of a block that yields are not read
                        float *h = &s.has[8 * nh * k];
                        const float *f = g.st + 8 * 54 * (k - at);
                        const size_t w = v * (fresh || slot[k] < 0 ? nh : 9);
                        if (!fresh && !std::memcmp(h, f, w)) continue;
                        std::memcpy(h, f, w);
                        diff = true;
                    }
                    return diff;
                });
            else
                d.lane.gather(d.q, s.head.m, v * nh * at, v * nh, m, [&](size_t lo, size_t hi, unsigned char *p) {
                    for (size_t k = lo; k < hi; k++)
                        for (size_t c = 0; c < 5; c++, p += 17 * v) std::memcpy(p, c < 4 ? g.st + 8 * 29 * (4 * k + c) : g.st_sm + 8 * 29 * k, 17 * v);
                });
            const size_t first = (size_t)(std::lower_bound(on.begin(), on.end(), at0) - on.begin()),
                         end = (size_t)(std::lower_bound(on.begin(), on.end(), at0 + g.blocks) - on.begin());
            d.lane.gather(d.q, s.more.m, v * nm * first, v * nm, end - first, [&](size_t lo, size_t hi, unsigned char *p) {
                for (size_t j = lo; j < hi; j++) {
                    const size_t k = (size_t)on[first + j] - at;
                    if (small) { std::memcpy(p, g.st + 8 * (54 * k + 9), nm * v); p += nm * v; }
                    else for (size_t c = 0; c < 5; c++, p += 12 * v) std::memcpy(p, (c < 4 ? g.st + 8 * 29 * (4 * k + c) : g.st_sm + 8 * 29 * k) + 8 * 17, 12 * v);
                }
            });
        }
    }

    // The places for the groups of t. true: new ones
    bool arrange(int n)
    {
        std::vector<std::array<uint64_t, 3>> k{{t.layout, (uint64_t)n, 0}};
        for (const auto &g : t.groups) k.push_back({(uint64_t)g.kind, (uint64_t)g.curved, (uint64_t)g.blocks});
        if (k == key) return false;
        key.clear();
        layout(n);
        key = std::move(k);
        return true;
    }

    // ji, wl and wm of LIN and SVK as the host has them
    void shape(Set &s)
    {
        const size_t b = (size_t)s.blocks, q = s.curved ? 4 : 1;
        const bool fresh = !s.shaped;
        s.ji.need(sizeof(float) * 72 * q * b); s.wl.need(sizeof(float) * 8 * q * b); s.wm.need(sizeof(float) * 8 * q * b);
        s.hwl.resize(8 * q * b); s.hwm.resize(8 * q * b);
        for (auto [i, at0] : s.parts) {
            const auto &g = t.groups[i];
            const size_t at = (size_t)at0, m = (size_t)g.blocks;
            if (fresh) s.ji.put_at(g.ji, 72 * q * m, 72 * q * at);
            refresh(s.wl, s.hwl, g.wl, q, at, m, fresh); refresh(s.wm, s.hwm, g.wm, q, at, m, fresh);
        }
        s.shaped = true;
    }

    // false: the problem does not come this way.
    bool take(const NonlinearProblem &prob, int n)
    {
        t.held = held;
        if (!prob.packed_tangent(t)) return false;
        const bool fresh = arrange(n);
        if (t.held) {
            if (fresh) return take(prob, n); // its state went with the old places
            contact();
            beside(prob);
            return true;
        }
        held = false;
        for (auto &s : sets) {
            const size_t b = (size_t)s->blocks;
            const size_t ns = (size_t)PackedTangent::vectors(s->kind, false), nsm = (size_t)PackedTangent::vectors(s->kind, true);
            const bool flat = s->kind == PackedTangent::LIN || s->kind == PackedTangent::SVK;
            if (s->kind == PackedTangent::PL || s->kind == PackedTangent::PLS) { plastic(*s); continue; }
            s->st.need(sizeof(float) * 8 * ns * b);
            s->st_sm.need(sizeof(float) * 8 * nsm * b);
            if (flat) shape(*s);
            for (auto [i, at0] : s->parts) {
                const auto &g = t.groups[i];
                const size_t at = (size_t)at0, m = (size_t)g.blocks;
                s->st.put_at(g.st, 8 * ns * m, 8 * ns * at);
                if (s->kind != PackedTangent::SVK) s->st_sm.put_at(g.st_sm, 8 * nsm * m, 8 * nsm * at);
            }
            if (s->kind == PackedTangent::SVK) run(device().k32.svk_mean, 8 * b, s->st, s->st_sm, 8 * (int)b);
        }
        contact();
        beside(prob);
        return true;
    }

    // What the kernels in float64 read of set s
    void solid(Set &s, const Model &m)
    {
        if (std::exchange(s.solid, true)) return;
        const size_t b = (size_t)s.blocks, nw = s.curved ? 4 : 1;
        std::vector<int> first(m.materials.size() + 1, 0);
        for (size_t i = 0; i < m.materials.size(); i++) first[i + 1] = first[i] + (int)m.materials[i].plastic.size();
        NoInitVec<int> el(8 * b), cur(16 * b);
        NoInitVec<double> gj(72 * nw * b), gw(8 * (nw + 2) * b);
        std::fill(el.begin(), el.end(), 0); std::fill(cur.begin(), cur.end(), 0);
        for (auto [i, at0] : s.parts) {
            const auto &g = t.groups[i];
            const size_t at = (size_t)at0;
            over_blocks((size_t)g.blocks, [&](size_t k) {
                for (size_t l = 0; l < 8; l++) {
                    const size_t e = (size_t)g.elems[std::min((size_t)g.n_el - 1, 8 * k + l)], w = 8 * (at + k) + l; // those without an element are not computed
                    const size_t mat = m.single_material ? 0 : (size_t)m.elem_mat[e];
                    el[w] = (int)e;
                    cur[2 * w] = first[mat]; cur[2 * w + 1] = first[mat + 1] - first[mat];
                    for (size_t c = 0; c < nw; c++) {
                        for (size_t j = 0; j < 9; j++) {
                            const double *p = &m.jinv[36 * e + j];
                            gj[8 * (9 * (nw * (at + k) + c) + j) + l] = s.curved ? p[9 * c] : 0.25 * (p[0] + p[9] + p[18] + p[27]);
                        }
                        const double *p = &m.wdet[4 * e];
                        gw[8 * ((nw + 2) * (at + k) + c) + l] = s.curved ? p[c] : 0.25 * (p[0] + p[1] + p[2] + p[3]);
                    }
                    const auto &mp = m.materials[mat];
                    const bool nh = s.kind == PackedTangent::NH;
                    gw[8 * ((nw + 2) * (at + k) + nw) + l] = nh ? mp.C10 : mp.lam;
                    gw[8 * ((nw + 2) * (at + k) + nw + 1) + l] = nh ? 1.0 / mp.D1 : mp.mu;
                }
            });
        }
        s.el.put(el.data(), el.size());
        s.cur.put(cur.data(), cur.size());
        s.gj.put(gj.data(), gj.size());
        s.gw.put(gw.data(), gw.size());
    }

    // The elements, their history and the displacements to the card. false: some of them have no kernel
    bool bring(const NonlinearProblem &prob, const NlElems &e, const double *u, int n)
    {
        if (!prob.packed_elements(t)) return false;
        arrange(n);
        for (const auto &s : sets) if ((s->kind == PackedTangent::PL || s->kind == PackedTangent::PLS) && !e.hist) return false;
        for (auto &s : sets) solid(*s, *e.m);
        if (from.m != e.m) {
            std::vector<double> c;
            for (const auto &mp : e.m->materials) for (const auto &p : mp.plastic) { c.push_back(p.first); c.push_back(p.second); }
            if (c.empty()) c.assign(2, 0.0);
            curve.put(c.data(), c.size());
        }
        if (e.hist && (from.m != e.m || from.hist_ver != e.hist_ver)) hist.put(e.hist, 28 * (size_t)e.m->n_elems);
        from = e;
        const auto send = [&](const double *v, NoInitVec<double> &is, bool &has, Buf &to) { // where it is not there yet
            const size_t all = 3 * (size_t)n;
            if (is.size() != all) { is.resize(all); has = false; }
            std::atomic<bool> diff{!has};
            if (has) over(n, [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                if (!diff && std::memcmp(&is[3 * (size_t)lo], v + 3 * lo, 24 * (size_t)(hi - lo))) diff = true;
            });
            if (!diff) return;
            has = false;
            over(n, [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::memcpy(&is[3 * (size_t)lo], v + 3 * lo, 24 * (size_t)(hi - lo)); });
            to.put(v, all);
            has = true;
        };
        send(u, hu, has_u, U);
        if (e.start) send(e.start, hu0, has_u0, U0);
        W.need(24 * (size_t)ptr.back()); // three doubles or six floats per place
        Y.need(24 * (size_t)n);
        const int zero = 0;
        flag.put(&zero, 1);
        return true;
    }

    // The history of e.hist_ver moves on to the displacements u and becomes that of version next. Begun here, taken by history_to()
    bool commit(const NonlinearProblem &prob, const NlElems &e, const double *u, int n, uint64_t next)
    {
        if (from.m != e.m || from.hist_ver != e.hist_ver || !bring(prob, e, u, n)) return false;
        from.hist_ver = 0; // until all of it is under way
        for (auto &s : sets)
            if (s->kind == PackedTangent::PL || s->kind == PackedTangent::PLS)
                run(device().k64.hs_pl, 8 * (size_t)s->blocks, s->conn, s->to, U, s->gj, s->gw, flag, s->el, s->cur, hist, curve, e.start ? U0 : U,
                    (int)s->curved, (int)e.nlgeom, (int)(e.start != nullptr), 8 * s->blocks);
        hist_told.need(sizeof(int));
        hist_told.ask(flag, 0, sizeof(int));
        hist_back.ask(hist, 112 * (size_t)e.m->n_elems, 112);
        from.hist_ver = next;
        return true;
    }
    bool history_to(float *h)
    {
        if (*hist_told.take<int>() != 0) return false;
        hist_back.take(112, [&](size_t at, size_t bytes, const unsigned char *p) { std::memcpy((unsigned char *)h + at, p, bytes); });
        return true;
    }

    // Begun here, taken by forces_to()
    bool residual(const NonlinearProblem &prob, const NlElems &e, const double *u, int n)
    {
        if (!bring(prob, e, u, n)) return false;
        const Kernels &k = device().k64;
        for (auto &s : sets) {
            const int lanes = 8 * s->blocks, cv = s->curved;
            if (s->kind == PackedTangent::PL || s->kind == PackedTangent::PLS)
                run(k.rs_pl, (size_t)lanes, s->conn, s->to, U, s->gj, s->gw, flag, s->el, s->cur, hist, curve, e.start ? U0 : U, W, cv, (int)e.nlgeom, (int)(e.start != nullptr), lanes);
            else if (s->kind == PackedTangent::NH) run(k.rs_nh, (size_t)lanes, s->conn, s->to, U, s->gj, s->gw, flag, W, cv, lanes);
            else run(k.rs_el, (size_t)lanes, s->conn, s->to, U, s->gj, s->gw, flag, W, cv, (int)e.nlgeom, lanes);
        }
        run(k.nd_force, (size_t)n, P, W, Y, n);
        ask(n);
        return true;
    }
    void ask(int n)
    {
        told.need(sizeof(int));
        told.ask(flag, 0, sizeof(int));
        back.ask(Y, 24 * (size_t)n, 24);
    }
    bool forces_to(double *f, bool add)
    {
        const bool bad = *told.take<int>() != 0;
        if (!bad) back.take(24, [&](size_t at, size_t bytes, const unsigned char *p) {
            if (!add) { std::memcpy((unsigned char *)f + at, p, bytes); return; }
            const double *v = (const double *)p;
            double *to = f + at / 8;
            for (size_t i = 0; i < bytes / 8; i++) to[i] += v[i];
        }, [&](size_t at, size_t bytes, const unsigned char *p) {
            for (size_t i = 0; add && i < bytes / 8; i++) f[at / 8 + i] -= ((const double *)p)[i];
        });
        return !bad;
    }

    // Begun here, its diagonal is taken by diagonal_to()
    bool tangent(const NonlinearProblem &prob, const NlElems &e, const double *u, int n)
    {
        held = false;
        if (!bring(prob, e, u, n)) return false;
        const Kernels &k = device().k64;
        for (auto &s : sets) {
            const int lanes = 8 * s->blocks, cv = s->curved;
            const size_t b = (size_t)s->blocks, w = (size_t)lanes;
            if (s->kind == PackedTangent::PL || s->kind == PackedTangent::PLS) {
                const bool small = s->kind == PackedTangent::PLS;
                s->same = false;
                s->head.need(sizeof(float) * 8 * (small ? 11 : 85) * b);
                s->more.need(sizeof(float) * 8 * (small ? 45 : 60) * b);
                s->slot.need(sizeof(int) * b);
                const int none = -1;
                check(clEnqueueFillBuffer(device().q, s->slot.m, &none, sizeof none, 0, sizeof(int) * b, 0, nullptr, nullptr), "clEnqueueFillBuffer");
                run(small ? k.tg_pls : k.tg_pl, w, s->conn, s->to, U, s->gj, s->gw, flag, s->el, s->cur, hist, curve, e.start ? U0 : U,
                    s->head, s->slot, s->more, W, cv, (int)e.nlgeom, (int)(e.start != nullptr), (int)e.loading, lanes);
                continue;
            }
            if (s->kind == PackedTangent::NH) {
                s->st.need(sizeof(float) * 8 * 68 * b); s->st_sm.need(sizeof(float) * 8 * 17 * b);
                run(k.tg_nh, w, s->conn, s->to, U, s->gj, s->gw, flag, s->st, s->st_sm, W, cv, lanes);
                continue;
            }
            shape(*s);
            if (e.nlgeom) { s->st.need(sizeof(float) * 8 * 60 * b); s->st_sm.need(sizeof(float) * 8 * 9 * b); }
            run(k.tg_el, w, s->conn, s->to, U, s->gj, s->gw, flag, s->wl, s->wm, e.nlgeom ? s->st : s->ji, W, cv, (int)e.nlgeom, lanes);
            if (e.nlgeom) run(device().k32.svk_mean, w, s->st, s->st_sm, lanes);
        }
        run(k.nd_diag, (size_t)n, P, W, Y, n);
        ask(n);
        return held = true;
    }
    bool diagonal_to(double *diag3, double *diag, bool add)
    {
        if (*told.take<int>() != 0) return held = false;
        back.take(24, [&](size_t at, size_t bytes, const unsigned char *p) {
            const float *v = (const float *)p;
            if (add) { for (size_t i = 0; i < bytes / 4; i++) diag3[at / 4 + i] += v[i]; return; }
            for (size_t i = at / 24; i < (at + bytes) / 24; i++, v += 6) {
                for (size_t c = 0; c < 6; c++) diag3[6 * i + c] = v[c];
                for (size_t c = 0; c < 3; c++) diag[3 * i + c] = v[c];
            }
        });
        return true;
    }

    bool coarse(const std::vector<const std::vector<int> *> &elems, const int *e2b, uint64_t ver, size_t blocks, float *val)
    {
        if (!held) return false;
        if (coarse_ver != ver || coarse_n != blocks) {
            coarse_ver = 0;
            std::vector<int> es;
            std::vector<char> seen(lane_of.size(), 0);
            for (const auto *l : elems)
                for (int e : *l) {
                    if ((size_t)e >= seen.size() || lane_of[(size_t)e] < 0) return false;
                    if (!std::exchange(seen[(size_t)e], 1)) es.push_back(e);
                }
            std::vector<int> p(blocks + 1, 0), f(16 * es.size());
            for (int e : es) for (int k = 0; k < 16; k++) p[(size_t)e2b[16 * (size_t)e + (size_t)k] + 1]++;
            for (size_t i = 0; i < blocks; i++) p[i + 1] += p[i];
            std::vector<int> at(p.begin(), p.end() - 1);
            for (int e : es)
                for (int a = 0, q = 0; a < 4; a++)
                    for (int b = a; b < 4; b++, q++) {
                        const int c = 2 * (10 * lane_of[(size_t)e] + q), *eb = e2b + 16 * (size_t)e;
                        f[(size_t)at[(size_t)eb[4 * a + b]]++] = c;
                        if (a != b) f[(size_t)at[(size_t)eb[4 * b + a]]++] = c + 1;
                    }
            cp.put(p.data(), p.size());
            cfrom.put(f.data(), f.size());
            coarse_ver = ver; coarse_n = blocks;
        }
        const Kernels &k = device().k64;
        W.need(360 * (size_t)(sets.back()->base + 8 * sets.back()->blocks));
        Y.need(36 * blocks);
        for (auto &s : sets) {
            const int lanes = 8 * s->blocks;
            if (s->curved) continue;
            if (s->kind == PackedTangent::PL || s->kind == PackedTangent::PLS)
                run(s->kind == PackedTangent::PL ? k.co_pl : k.co_pls, (size_t)lanes, s->to, s->head, s->slot, s->more, W, s->base, lanes);
            else if (s->kind == PackedTangent::NH) run(k.co_nh, (size_t)lanes, s->to, s->st, W, s->base, lanes);
            else run(k.co_el, (size_t)lanes, s->to, s->ji, s->wl, s->wm, from.nlgeom ? s->st : s->ji, W, (int)from.nlgeom, s->base, lanes);
        }
        run(k.co_sum, blocks, cp, cfrom, W, Y, (int)blocks);
        back.read(Y, 36 * blocks, 36, [&](size_t at, size_t bytes, const unsigned char *p) { std::memcpy((unsigned char *)val + at, p, bytes); });
        return true;
    }

    void contact()
    {
        const Kernels &k = device().k32;
        const size_t np = t.points;
        if (!np) {
            if (points) run(k.ct_nodes, nds.size(), cptr, last, C, F, 1, (int)nds.size());
            points = 0;
            return;
        }
        const size_t in = 12 * ((np + 31) / 32 * 32);
        if (points != (int)np || nd.size() != in || !std::equal(nd.begin(), nd.end(), t.pt_node.begin())) places(np, in);
        points = (int)np;
        cs.put(t.pt_state.data(), PackedTangent::STATE * in / 12);
        if (t.friction) cf.put(t.pt_fric.data(), PackedTangent::FRICTION * in / 12);
        else cf.need(64);
    }

    // The patches of np points and the places of their forces in C, those of a node side by side. A node keeps its number once it had contact.
    void places(size_t np, size_t in)
    {
        for (size_t p = np; p < in / 12; p++) for (size_t a = 0; a < 12; a++) t.pt_node[PackedTangent::pt(p, 12, a)] = -1;
        nd.assign(t.pt_node.begin(), t.pt_node.begin() + (std::ptrdiff_t)in);
        constexpr size_t N = 12 * 64; // of a patch
        const size_t patches = (np + 63) / 64;
        NoInitVec<unsigned short> lc(N * patches), le(N * patches), ends(N * patches);
        NoInitVec<int> of(N * patches);
        std::vector<int> pp(patches + 1, 0);
        over_blocks(patches, [&](size_t g) {
            short slot[2048]; // the numbers in the patch of the nodes met so far, by the node
            std::fill(slot, slot + 2048, (short)-1);
            int *node = &of[N * g], m = 0;
            unsigned short *c = &lc[N * g], *end = &ends[N * g];
            for (size_t p = 0; p < 64; p++)
                for (size_t a = 0; a < 12; a++) {
                    const int q = 64 * g + p < np ? nd[PackedTangent::pt(64 * g + p, 12, a)] : -1;
                    if (q < 0) { c[64 * a + p] = 0xffff; continue; }
                    size_t h = (size_t)q & 2047;
                    while (slot[h] >= 0 && node[slot[h]] != q) h = (h + 1) & 2047;
                    if (slot[h] < 0) { slot[h] = (short)m; end[m] = 0; node[m++] = q; }
                    end[slot[h]]++;
                    c[64 * a + p] = (unsigned short)slot[h];
                }
            unsigned short at[N];
            for (int k = 0, s = 0; k < m; k++) { at[k] = (unsigned short)s; s += end[k]; end[k] = (unsigned short)s; }
            for (size_t p = 0; p < 64; p++)
                for (size_t a = 0; a < 12; a++) if (const int k = c[64 * a + p]; k != 0xffff) le[N * g + at[k]++] = (unsigned short)(12 * p + a);
            pp[g + 1] = m;
        });
        cmost = 1;
        for (size_t g = 0; g < patches; g++) { cmost = std::max(cmost, pp[g + 1]); pp[g + 1] += pp[g]; }
        const size_t all = (size_t)pp.back();
        NoInitVec<int> node(all), to(all);
        NoInitVec<unsigned short> ls(all + patches);
        over_blocks(patches, [&](size_t g) {
            const size_t lo = (size_t)pp[g], m = (size_t)pp[g + 1] - lo;
            std::copy_n(&of[N * g], m, node.begin() + (std::ptrdiff_t)lo);
            ls[lo + g] = 0;
            std::copy_n(&ends[N * g], m, ls.begin() + (std::ptrdiff_t)(lo + g + 1));
        });
        for (int c : node) if (cid[(size_t)c] < 0) { cid[(size_t)c] = (int)nds.size(); nds.push_back(c); }
        std::vector<int> cp(nds.size() + 1, 0), end(nds.size());
        for (int c : node) cp[(size_t)cid[(size_t)c] + 1]++;
        for (size_t c = 0; c < nds.size(); c++) { cp[c + 1] += cp[c]; end[c] = sum[(size_t)nds[c] + 1] - 1; }
        std::vector<int> at(cp.begin(), cp.end() - 1);
        for (size_t i = 0; i < all; i++) to[i] = at[(size_t)cid[(size_t)node[i]]]++;
        cpp.put(pp.data(), pp.size()); cnd.put(node.data(), all); cto.put(to.data(), all);
        clc.put(lc.data(), lc.size()); cls.put(ls.data(), ls.size()); cle.put(le.data(), le.size());
        cptr.put(cp.data(), cp.size());
        last.put(end.data(), end.size());
        C.need(sizeof(float) * 3 * all);
    }

    // F = the forces of x, in the precision of x that k has. sm: of the elements as the smoother takes them
    void forces(const Kernels &k, const Buf &x_, bool sm)
    {
        if (tie.slaves) {
            const size_t bytes = 3 * (size_t)nodes * (&k == &device().k64 ? sizeof(double) : sizeof(float));
            xt.need(bytes);
            check(clEnqueueCopyBuffer(device().q, x_.m, xt.m, 0, 0, bytes, 0, nullptr, nullptr), "clEnqueueCopyBuffer");
            run(k.tie_fill, (size_t)tie.slaves, tie.node, tie.on, tie.ptr, tie.q, tie.w, x_, xt, tie.slaves);
        }
        const Buf &x = tie.slaves ? xt : x_;
        if (!adds.empty()) run(k.nd_clear, adds.size(), add, F, (int)adds.size());
        for (auto &s : sets) {
            const int lanes = 8 * s->blocks, cv = s->curved;
            const auto el = [&](cl_kernel kernel, const auto &...a) {
                run(kernel, (size_t)lanes, s->pp, s->node, s->place, s->lc, s->ls, s->le, Local{3 * (size_t)most * (&k == &device().k64 ? sizeof(double) : sizeof(float))}, x, F, a...);
            };
            switch (s->kind) {
            case PackedTangent::LIN: el(k.el_lin, s->ji, s->wl, s->wm, s->ji, cv, 0, lanes); break;
            case PackedTangent::SVK:
                if (sm) el(k.el_lin, s->ji, s->wl, s->wm, s->st_sm, cv, 1, lanes);
                else el(k.el_svk, s->ji, s->wl, s->wm, s->st, cv, lanes);
                break;
            case PackedTangent::NH: el(k.el_nh, sm ? s->st_sm : s->st, (int)sm, lanes); break;
            default: el(s->kind == PackedTangent::PL ? k.el_pl : k.el_pls, s->head, s->slot, s->more, (int)sm, lanes);
            }
        }
        if (points) {
            run(k.ct_points, (size_t)points, cpp, cnd, cto, clc, cls, cle, Local{3 * (size_t)cmost * (&k == &device().k64 ? sizeof(double) : sizeof(float))}, cs, cf, x, C, points);
            run(k.ct_nodes, nds.size(), cptr, last, C, F, 0, (int)nds.size());
        }
        if (spun) run(k.sp_nodes, (size_t)spun, sp, sn, sl, so, sk, x, F, spun);
        if (!tie.slaves) return;
        run(k.tie_sum, (size_t)tie.slaves, tie.node, Q, F, tie.T, tie.slaves);
        if (tie.masters) run(k.tie_give, (size_t)tie.masters, tie.to, tie.mptr, tie.from, tie.mw, tie.T, F, tie.masters);
    }
};

struct Solver final : NlGpuSolver, NlElemDevice {
    const bool trace = [] { const char *e = std::getenv("FS_NL_TRACE"); return e && std::atoi(e) != 0; }();
    const int digits = [] { const char *e = std::getenv("FS_NL_GPU_R"); return e ? std::atoi(e) : 0; }(); // 32 or 64: the Krylov vectors always so
    // The inverse of the coarsest matrix is made at once up to this size. A larger one costs as much as many trips to the host:
    // it is made when the hierarchy has seen that many (FS_NL_GPU_DENSE set: never)
    const int dense_max = [] { const char *e = std::getenv("FS_NL_GPU_DENSE"); return e ? std::atoi(e) : 300; }();
    const int dense_late = std::getenv("FS_NL_GPU_DENSE") ? 0 : 4096;
    int trips = 0;
    int n = 0, nodes = 0, nc = 0, cnodes = 0, coarsest = 0;
    float w1 = 0.0f;
    // fine level
    const bool assemble = [] { const char *e = std::getenv("FS_NL_GPU_ASM"); return e && std::atoi(e) != 0; }(); // always as a matrix
    bool packed = false; // E is the tangent, not A
    Packed E;
    FineMatrix F;
    Sell A;
    uint64_t have_pattern = 0, have_fine = 0, have_coarse = 0, have_agg = 0;
    std::vector<char> fixed, cfixed;
    Buf dinv, mask, c1, c2, rptr, rcol, rw;
    Ties ctie;                      // of the tet4 nodes
    uint64_t have_ties = 0;         // tied_version() of ctie
    Buf copen, cshut;               // cmask without the tied dofs, with them
    bool have_transfer = false;
    // tet4 and aggregates
    Sell B;
    std::vector<std::ptrdiff_t> bptr;
    NoInitVec<int> bcol;
    Buf bdinv, cmask, pptr, pagg, pval, tpiece, tof, part, tnode, tblk, base, nk, inv;
    int kp = 0, aggs = 0, pieces = 0, degree = 0, ld = 0;
    std::vector<double> al, be;
    const Amg *amg = nullptr;
    bool on_device = false; // the coarsest solve
    std::vector<float> hu;
    bool stiff = false;
    // vectors
    Buf z1, t, rc, xc, xc2, pc, f1, u1;              // cycle
    Buf b, x, r, rf, d, q, z, S, V, G, H, sf;        // Krylov; sf: right side and solution in float32 on their way
    std::vector<std::unique_ptr<Buf>> Z;             // M V
    Reply sums, low;                                 // sums; the right side of the coarsest solve
    std::array<Reply, 8> steps;                      // sums of the steps of CG on their way
    const int deep = [] { const char *e = std::getenv("FS_NL_GPU_BATCH"); return std::clamp(e && *e ? std::atoi(e) : 4, 1, 8); }(); // steps sent before the numbers of the first are here
    Back out_;

    static std::vector<unsigned char> bits(const std::vector<char> &f)
    {
        std::vector<unsigned char> m(f.size() / 3);
        for (size_t p = 0; p < m.size(); p++) m[p] = (unsigned char)((f[3 * p] ? 1 : 0) | (f[3 * p + 1] ? 2 : 0) | (f[3 * p + 2] ? 4 : 0));
        return m;
    }
    template <class T> static std::vector<int> ints(const T *p, size_t k) { return std::vector<int>(p, p + k); }

    bool prepare(const NlGpuSystem &s) override
    {
        try { return prepare_it(s); }
        catch (const ClError &e) { failed(e); return false; }
    }
    void failed(const ClError &e)
    {
        std::fprintf(stderr, "fastsolve: GPU solver off (%s), the CPU goes on\n", e.what());
        have_fine = have_coarse = have_pattern = have_agg = 0;
        E.key.clear();
        E.held = taken = false;
    }

    // ---- forces and tangent of the elements
    bool own = [] { const char *e = std::getenv("FS_NL_GPU_RES"); return !e || std::atoi(e) != 0; }();
    bool taken = false; // E has the contact of the tangent it holds
    Buf free, ax, ay;
    NlElemDevice *elements() override { return own && !assemble ? this : nullptr; }
    template <class F> bool elems(const F &f) // after a failure the host does it
    {
        if (!own) return false;
        try { return f(); }
        catch (const ClError &e) { failed(e); own = false; return false; }
    }
    bool residual(const NonlinearProblem &p, const NlElems &e, const double *u) override
    {
        return elems([&] { return E.residual(p, e, u, e.m->n_nodes); });
    }
    bool forces(double *f, bool add, bool &bad) override
    {
        return elems([&] { bad = !E.forces_to(f, add); return true; });
    }
    bool tangent(const NonlinearProblem &p, const NlElems &e, const double *u) override
    {
        taken = false;
        return elems([&] { return E.tangent(p, e, u, e.m->n_nodes); });
    }
    void contact(const NonlinearProblem &p) override { elems([&] { return taken = E.held && E.take(p, E.nodes) && E.held; }); }
    bool diagonal(double *diag3, double *diag, bool add) override
    {
        return elems([&] { return E.diagonal_to(diag3, diag, add); }) || (taken = false);
    }
    void forget() override { E.held = taken = false; }
    bool commit(const NonlinearProblem &p, const NlElems &e, const double *u, uint64_t next) override
    {
        return elems([&] { return E.commit(p, e, u, e.m->n_nodes, next); });
    }
    bool history(float *h) override { return elems([&] { return E.history_to(h); }); }
    bool apply(const NonlinearProblem &p, const float *u, float *y) override
    {
        return elems([&] {
            if (!E.held || (!taken && !(E.take(p, E.nodes) && E.held))) return false;
            taken = true;
            const size_t all = 3 * (size_t)E.nodes;
            const Kernels &k = device().k32;
            ay.need(sizeof(float) * all);
            free.need((size_t)E.nodes);
            const unsigned char no = 0;
            check(clEnqueueFillBuffer(device().q, free.m, &no, 1, 0, (size_t)E.nodes, 0, nullptr, nullptr), "clEnqueueFillBuffer");
            ax.put(u, all);
            E.forces(k, ax, true); // as the smoother takes them: its bound is estimated with this
            run(k.nd_apply, (size_t)E.nodes, E.Q, E.F, free, ax, ay, 1.0f, E.nodes);
            E.back.read(ay, sizeof(float) * all, 4, [&](size_t at, size_t bytes, const unsigned char *q) { std::memcpy((unsigned char *)y + at, q, bytes); });
            return true;
        });
    }
    bool coarse(const std::vector<const std::vector<int> *> &elems_, const int *e2b, uint64_t ver, size_t blocks, float *val) override
    {
        return elems([&] { return E.coarse(elems_, e2b, ver, blocks, val); });
    }

    bool prepare_it(const NlGpuSystem &s)
    {
        AmgDeviceView v;
        if (!s.amg->device_view(v) || v.k > 8 || v.nb != s.co->mc.n_nodes) return false;
        const double ta = now();
        double tp = 0.0, tm = 0.0, tu = 0.0;
        const size_t had = device().lane.total;
        n = (int)s.fixed->size();
        nodes = n / 3;
        w1 = s.w1;
        stiff = s.stiff;
        if (have_fine != s.fine) {
            have_fine = 0;
            const double t0 = now();
            packed = !assemble && ((taken && E.held && E.nodes == nodes) || E.take(*s.prob, nodes));
            if (packed) dinv.put(s.dinv3, 6 * (size_t)nodes);
            tu = now() - t0;
        }
        if (have_fine != s.fine && !packed) {
            F.exact_couplings = true;
            const double t0 = now();
            if (!s.prob->fine_tangent_ready() || !s.prob->assemble_fine_tangent(F, true)) return false;
            tm = now() - t0;
            if (F.pattern != have_pattern) {
                A.pattern(nodes, F.ptr.data(), F.col.data());
                have_pattern = F.pattern;
                tp = now() - t0 - tm;
            }
            const double t1 = now();
            A.values(F.val.data(), true);
            dinv.put(s.dinv3, 6 * (size_t)nodes);
            tu = now() - t1;
        }
        have_fine = s.fine;
        if (fixed != *s.fixed) { fixed = *s.fixed; const auto m = bits(fixed); mask.put(m.data(), m.size()); }
        const bool new_ties = have_ties != s.prob->tied_version() || cfixed != *s.cfixed || have_coarse != s.coarse;
        if (cfixed != *s.cfixed) { cfixed = *s.cfixed; const auto m = bits(cfixed); cmask.put(m.data(), m.size()); }
        if (!have_transfer) {
            const Coarse &c = *s.co;
            c1.put(c.c1.data(), c.c1.size());
            c2.put(c.c2.data(), c.c2.size());
            rptr.put(c.rptr.data(), c.rptr.size());
            rcol.put(c.rcol.data(), c.rcol.size());
            std::vector<float> w(c.rw.begin(), c.rw.end());
            rw.put(w.data(), w.size());
            have_transfer = true;
        }
        const double t2 = now();
        if (have_coarse != s.coarse || amg != s.amg) { have_coarse = 0; hierarchy(v, s); have_coarse = s.coarse; }
        if (new_ties && !coarse_ties(*s.prob)) return false;
        al.assign(v.al, v.al + v.degree); // a safer smoother comes without a new hierarchy
        be.assign(v.be, v.be + v.degree);
        for (Buf *u : {&z1, &t, &rf, &z}) u->need(sizeof(float) * (size_t)n);
        for (Buf *u : {&rc, &xc, &xc2, &pc}) u->need(sizeof(float) * (size_t)nc);
        for (Buf *u : {&b, &x, &r, &d, &q}) u->need(sizeof(double) * (size_t)n);
        f1.need(sizeof(float) * (size_t)(coarsest + 8));
        u1.need(sizeof(float) * (size_t)(coarsest + 8));
        S.need(sizeof(double) * 257);
        H.need(sizeof(double) * 64);
        sums.need(sizeof(double) * 320);
        low.need(sizeof(float) * (size_t)(coarsest + 8));
        if (trace) std::fprintf(stderr, "  [G] tangent %.1f ms, pattern %.1f ms, sent %.1f ms, hierarchy %.1f ms (coarsest %d%s), %.1f ms in all, %.1f MB%s\n",
                                1e3 * tm, 1e3 * tp, 1e3 * tu, 1e3 * (now() - t2), coarsest, on_device ? "" : " on the host", 1e3 * (now() - ta), 1e-6 * (double)(device().lane.total - had), packed ? ", by elements" : "");
        return true;
    }

    bool coarse_ties(const NonlinearProblem &p)
    {
        have_ties = 0;
        TiedNodes t;
        const uint64_t ver = p.tied_version();
        if (ver && (!p.coarse_tied_nodes(t) || t.id.size() != (size_t)cnodes)) return false;
        ctie.put(t, true, [](int c) { return c; });
        if (ctie.slaves) {
            auto open = bits(cfixed), shut = open;
            for (const auto &[c, on] : ctie.held) { open[(size_t)c] &= (unsigned char)~on; shut[(size_t)c] |= (unsigned char)on; }
            copen.put(open.data(), open.size()); cshut.put(shut.data(), shut.size());
        }
        have_ties = ver;
        return true;
    }

    void hierarchy(const AmgDeviceView &v, const NlGpuSystem &s)
    {
        const bool same = amg == s.amg && have_agg == s.aggregates;
        amg = s.amg;
        cnodes = v.nb; nc = 3 * v.nb; kp = v.k; aggs = v.aggs; coarsest = v.nc; degree = v.degree;
        const size_t nz = (size_t)v.bptr[v.nb];
        if (bptr.size() != (size_t)v.nb + 1 || bcol.size() != nz || !std::equal(bptr.begin(), bptr.end(), v.bptr) || !std::equal(bcol.begin(), bcol.end(), v.bcol)) {
            bptr.assign(v.bptr, v.bptr + v.nb + 1);
            bcol.assign(v.bcol, v.bcol + nz);
            B.brief = true;
            B.pattern(v.nb, v.bptr, v.bcol);
        }
        B.values(v.bval, false);
        std::vector<float> di(6 * (size_t)v.nb, 0.0f);
        for (size_t p = 0; p < (size_t)v.nb; p++) {
            float *o = &di[6 * p];
            if (v.Li) { // D^-1 = Li' Li
                const float *l = v.Li + 6 * p;
                o[0] = l[0] * l[0] + l[1] * l[1] + l[3] * l[3];
                o[1] = l[2] * l[2] + l[4] * l[4];
                o[2] = l[5] * l[5];
                o[3] = l[1] * l[2] + l[3] * l[4];
                o[4] = l[4] * l[5];
                o[5] = l[3] * l[5];
            } else for (int i = 0; i < 3; i++) o[i] = (float)v.dinv[3 * p + (size_t)i];
        }
        bdinv.put(di.data(), di.size());
        if (!same) { have_agg = 0; aggregates(v); have_agg = s.aggregates; }
        ld = (coarsest + 63) / 64 * 64;
        on_device = v.dense || coarsest <= dense_max;
        trips = 0;
        if (on_device) dense_inverse(v.dense);
        hu.assign((size_t)coarsest + 8, 0.0f);
    }

    void dense_inverse(const float *have)
    {
        const size_t c = (size_t)coarsest;
        std::vector<float> M(have ? 0 : c * c, 0.0f), L((size_t)ld * c, 0.0f);
        if (!have) {
            std::vector<float> I(c * c, 0.0f);
            for (size_t i = 0; i < c; i++) I[c * i + i] = 1.0f;
            amg->solve_coarsest_block(coarsest, I.data(), M.data());
            have = M.data();
        }
        constexpr size_t T = 64; // tiles: the transpose of a large one is slow by rows
        const auto rows = [&](size_t j0) {
            for (size_t i0 = 0; i0 < c; i0 += T)
                for (size_t j = j0; j < std::min(c, j0 + T); j++)
                    for (size_t i = i0; i < std::min(c, i0 + T); i++) L[(size_t)ld * j + i] = 0.5f * (have[c * j + i] + have[c * i + j]);
        };
        for (size_t j0 = 0; j0 < c; j0 += T) rows(j0);
        inv.put(L.data(), L.size());
    }

    // What a refresh with new matrix values leaves as it is
    void aggregates(const AmgDeviceView &v)
    {
        const size_t nbk = (size_t)v.pptr[v.nb];
        auto put = [](Buf &to, const std::vector<int> &from) { to.put(from.data(), from.size()); };
        put(pptr, ints(v.pptr, (size_t)v.nb + 1));
        std::vector<int> piece{0}, of{0};
        for (int a = 0; a < v.aggs; a++) {
            while (piece.back() < (int)v.tptr[a + 1]) piece.push_back(std::min(piece.back() + 32, (int)v.tptr[a + 1]));
            of.push_back((int)piece.size() - 1);
        }
        pieces = of.back();
        put(tpiece, piece);
        put(tof, of);
        part.need(sizeof(float) * (size_t)v.k * (size_t)pieces);
        put(pagg, ints(v.agg, nbk));
        put(tnode, ints(v.tnode, nbk));
        put(tblk, ints(v.tblk, nbk));
        put(base, ints(v.base, (size_t)v.aggs));
        put(nk, ints(v.nk, (size_t)v.aggs));
        pval.put(v.pval, nbk * 3 * (size_t)v.k);
    }

    // out = M in, one V cycle: down to the right side of the coarsest solve, and up from there
    void cycle(const Buf &in, Buf &out) { down(in); up(in, out); }
    void down(const Buf &in)
    {
        const Kernels &k = device().k32;
        run(k.first, (size_t)nodes, dinv, in, z1, w1, nodes);
        if (packed) { E.forces(k, z1, true); run(k.nd_residual, (size_t)nodes, E.Q, E.F, mask, in, t, nodes); }
        else A.run_on(k.residual, in, z1, t);
        run(k.down, (size_t)cnodes, rptr, rcol, rw, ctie.slaves ? copen : cmask, t, rc, cnodes);
        if (ctie.slaves) {
            run(k.tie_take, (size_t)ctie.slaves, ctie.node, rc, ctie.T, ctie.slaves);
            run(k.tie_down, (size_t)ctie.masters, ctie.to, ctie.mptr, ctie.from, ctie.mw, cshut, ctie.T, rc, ctie.masters);
        }
        // tet4: Chebyshev steps, the aggregates, the steps again
        run(k.first, (size_t)cnodes, bdinv, rc, pc, (float)al[0], cnodes);
        check(clEnqueueCopyBuffer(device().q, pc.m, xc.m, 0, 0, sizeof(float) * (size_t)nc, 0, nullptr, nullptr), "clEnqueueCopyBuffer");
        for (int j = 1; j < degree; j++) step(j);
        B.run_on(k.residual_h, rc, xc, xc2);
        run(k.agg_part, (size_t)pieces, tpiece, tnode, tblk, pval, xc2, part, kp, pieces);
        run(k.agg_down, (size_t)aggs, tof, part, base, nk, f1, kp, aggs);
        if (!on_device && coarsest <= dense_late && ++trips > coarsest / 64 * (coarsest / 64) / 4) { dense_inverse(nullptr); on_device = true; }
        if (on_device) run(k.dense, 16 * (size_t)coarsest, inv, f1, u1, coarsest, ld);
        else low.ask(f1, 0, sizeof(float) * (size_t)coarsest);
    }
    void step(int j)
    {
        B.run_on(device().k32.cheb_h, bdinv, rc, xc, pc, xc2, (float)al[(size_t)j], j ? (float)be[(size_t)j] : 0.0f);
        xc.swap(xc2);
    }
    void up(const Buf &in, Buf &out)
    {
        const Kernels &k = device().k32;
        if (!on_device) {
            amg->solve_coarsest(low.take<float>(), hu.data());
            u1.put(hu.data(), (size_t)coarsest);
        }
        run(k.agg_up, (size_t)cnodes, pptr, pagg, base, nk, pval, u1, xc, kp, cnodes);
        for (int j = 0; j < degree; j++) step(j);
        if (ctie.slaves) run(k.tie_up, (size_t)ctie.slaves, ctie.node, ctie.on, ctie.ptr, ctie.q, ctie.w, copen, xc, ctie.slaves);
        run(k.up, (size_t)nodes, c1, c2, mask, ctie.slaves ? copen : cmask, xc, z1, nodes);
        if (packed) { E.forces(k, z1, true); run(k.nd_smooth, (size_t)nodes, E.Q, E.F, mask, dinv, in, z1, out, w1, nodes); }
        else A.run_on(k.smooth, dinv, in, z1, out, w1);
    }

    // y = A v, both in the precision of k
    void product(const Kernels &k, const Buf &v, Buf &y)
    {
        if (packed) { E.forces(k, v, false); run(k.nd_apply, (size_t)nodes, E.Q, E.F, mask, v, y, 1.0f, nodes); }
        else A.run_on(k.apply, v, y);
    }

    // r = rf = b - A x in float64, over w. The norm
    double residual(const Kernels &k, Buf &w, Buf &to)
    {
        product(device().k64, x, w);
        run(k.rest, VEC, b, w, to, rf, S, SUMS, n);
        sums.ask(S, 192 * sizeof(double), 64 * sizeof(double));
        return std::sqrt(parts(sums.take<double>()));
    }

    bool solve(bool sym, const Vec &rhs, Vec &sol, const KrylovOpts &ko, KrylovResult &kr) override
    {
        try {
            const double t0 = now();
            const double bn = ko.ref_norm > 0.0 ? ko.ref_norm : blas::norm(rhs);
            const bool wide = digits ? digits == 64 : ko.tol < 1e-5;
            const Kernels &k = wide ? device().k64 : device().k32;
            kr = KrylovResult();
            sol.resize((size_t)n);
            if (!std::isfinite(bn)) return false;
            if (bn == 0.0) { std::fill(sol.begin(), sol.end(), 0.0); kr.converged = true; return true; }
            kr.final_res = blas::norm(rhs);
            if (!std::isfinite(kr.final_res)) return false;
            // For a solution good to four digits the right side and the solution travel in float32
            const size_t all = (size_t)n;
            const bool brief = !wide && ko.tol >= 1e-4;
            Device &dv = device();
            if (brief) {
                sf.need(sizeof(float) * all);
                dv.lane.gather(dv.q, sf.m, 0, sizeof(float), all, [&](size_t lo, size_t hi, unsigned char *p) {
                    float *to = (float *)p;
                    for (size_t i = lo; i < hi; i++) *to++ = (float)rhs[i];
                });
                run(k.widen, VEC, sf, b, n);
            } else b.put(rhs.data(), all);
            if (sym) cg(k, bn, ko, kr, brief && stiff);
            else gmres(k, bn, ko, kr, brief && stiff);
            if (brief) {
                run(k.narrow, VEC, x, sf, n);
                out_.read(sf, sizeof(float) * all, 4, [&](size_t at, size_t bytes, const unsigned char *p) {
                    const float *from = (const float *)p;
                    for (size_t i = at / 4; i < (at + bytes) / 4; i++) sol[i] = (double)*from++;
                });
            } else out_.read(x, sizeof(double) * all, 8, [&](size_t at, size_t bytes, const unsigned char *p) { std::memcpy((unsigned char *)sol.data() + at, p, bytes); });
            kr.rel_res = kr.final_res / bn;
            if (trace) std::fprintf(stderr, "  [G] %s float%d: %d iterations, %.3f ms each, %.1f ms in all%s%s\n", sym ? "cg" : "gmres", wide ? 64 : 32, kr.iters,
                                    1e3 * (now() - t0) / std::max(1, kr.iters), 1e3 * (now() - t0), kr.note.empty() ? "" : ", ", kr.note.c_str());
            return true;
        } catch (const ClError &e) { failed(e); return false; }
    }

    static double parts(const double *s) { double v = 0; for (int i = 0; i < 64; i++) v += s[i]; return v; }

    // trust: the residual by the recurrence will do
    void cg(const Kernels &k, double bn, const KrylovOpts &ko, KrylovResult &kr, bool trust)
    {
        run(k.cg_start, VEC, b, x, r, rf, n);
        if (kr.final_res <= ko.tol * bn) { kr.converged = true; return; }
        for (int round = 0; round < 4; round++) {
            const double before = kr.final_res;
            cg_run(k, bn, ko, round == 0, kr);
            if (!std::isfinite(kr.final_res)) return;
            if (trust && kr.converged) return;
            const double goal = std::max(ko.tol * bn, std::min(kr.final_res, 0.3 * bn)); // what the stop on the energy left stands
            kr.final_res = residual(k, q, r);
            if (trace) std::fprintf(stderr, "  [G] round %d: %d iterations, residual %.2e, by the recurrence %.2e\n", round, kr.iters, kr.final_res / bn, goal / bn);
            if (!kr.converged || kr.final_res <= 1.5 * goal) return;
            if (kr.final_res > 0.5 * before || kr.iters >= ko.maxiter) break;
            kr.converged = false;
        }
        kr.converged = false;
    }

    // From the residual in r and rf until the recurrence says that it is enough
    void cg_run(const Kernels &k, double bn, const KrylovOpts &ko, bool by_energy, KrylovResult &kr)
    {
        // Up to deep steps are on their way, no more than are likely to be needed, and then the cycle of the next one. Steps
        // after the last one needed only make x better. A coarsest solve on the host waits for its right side anyway.
        double energy = 0.0, last = 0.0, stop_e = 0.0, res0 = 0.0;
        const int most = std::max(1, ko.maxiter) - kr.iters;
        int sent = 0, need = 2; // the steps still needed, by the last numbers
        bool ahead = false;
        for (Reply &s : steps) s.need(256 * sizeof(double));
        for (int it = 1; it <= most; it++) {
            const int window = on_device ? deep : 1;
            while (sent < most && sent < it - 1 + std::clamp(need, 1, window)) {
                if (!ahead) down(rf);
                ahead = false;
                up(rf, z);
                if (sent) run(k.cg_zq, VEC, z, q, S, SUMS, n);
                run(k.cg_dir, VEC, z, d, S, (int)(sent == 0), n);
                product(k, d, q);
                run(k.cg_dq, VEC, d, q, r, S, SUMS, n);
                run(k.cg_step, VEC, x, r, rf, d, q, S, SUMS, n);
                steps[(size_t)(sent++ % 8)].ask(S, 0, 256 * sizeof(double));
            }
            if (!ahead && sent < most && need > sent - it + 1) { down(rf); ahead = true; }
            const double *s = steps[(size_t)((it - 1) % 8)].take<double>();
            const double dq = parts(s + 64), dr = parts(s + 128);
            kr.iters++;
            if (!(dq > 0.0) || !(dr > 0.0) || !std::isfinite(dq) || !std::isfinite(dr)) {
                kr.breakdown = true;
                kr.note = "breakdown: d'Ad = " + std::to_string(dq) + ", d'r = " + std::to_string(dr);
                kr.negative = dq < 0.0;
                return;
            }
            const double rn = std::sqrt(parts(s + 192));
            kr.final_res = rn;
            if (!std::isfinite(rn)) { kr.breakdown = true; kr.note = "residual not finite"; return; }
            const double rel = rn / bn, g = dr * dr / dq;
            energy += g;
            if (rel <= ko.tol) { kr.converged = true; return; }
            const bool by_e = by_energy && ko.etol > 0.0 && it > 1 && (ko.energy0 > 0.0 || rel <= std::max(ko.tol, 15.0 * ko.etol));
            if (by_e) stop_e = ko.etol * ko.etol * (energy + ko.energy0);
            if (by_e && it > 2 && last + g <= stop_e) { kr.converged = true; return; }
            need = 1;
            for (double to = rel, e = g, e0 = g; need <= window; need++) {
                to *= res0 > 0.0 ? std::min(1.0, rel / res0) : 1.0;
                e *= last > 0.0 ? std::min(1.0, g / last) : 1.0;
                if ((res0 > 0.0 && to <= ko.tol) || (by_e && last > 0.0 && e0 + e <= stop_e)) break;
                e0 = e;
            }
            res0 = rel;
            last = g;
        }
    }

    void gmres(const Kernels &k, double bn, const KrylovOpts &ko, KrylovResult &kr, bool trust)
    {
        const int m = std::clamp(ko.restart, 1, 30);
        V.need(sizeof(float) * (size_t)n * (size_t)(m + 1));
        G.need(sizeof(double) * 64 * 32);
        const Local columns{64 * sizeof(double) * (size_t)(m + 2)};
        std::vector<double> h((size_t)(m + 1) * (size_t)m), g((size_t)m + 1), cs((size_t)m), sn((size_t)m), y((size_t)m);
        auto at = [&](int i, int j) -> double & { return h[(size_t)j * (size_t)(m + 1) + (size_t)i]; };
        const bool wide = &k == &device().k64;
        while (Z.size() < (size_t)m) Z.push_back(std::make_unique<Buf>());
        run(k.cg_start, VEC, b, x, q, rf, n); // q = b, the residual
        double rn = kr.final_res;
        const int maxit = std::max(1, ko.maxiter);
        for (int round = 0;; round++) {
            // the estimate of the last round and the residual itself differ by the rounding of the basis
            if (rn <= (round ? 1.1 : 1.0) * ko.tol * bn) { kr.converged = true; return; }
            if (kr.iters >= maxit) return;
            run(k.gm_keep, VEC, q, V, rf, 1.0 / rn, 0, n);
            std::fill(g.begin(), g.end(), 0.0);
            g[0] = rn;
            int done = 0;
            bool ahead = false; // the cycle of the next vector has been started
            for (int j = 0; j < m && kr.iters < maxit; j++) {
                Buf &zj = *Z[(size_t)j];
                zj.need(sizeof(float) * (size_t)n);
                if (!ahead) down(rf);
                up(rf, zj);
                if (wide) { run(k.cg_dir, VEC, zj, d, S, 1, n); product(k, d, q); }
                else product(k, zj, q);
                kr.iters++;
                const double r1 = std::fabs(g[(size_t)j]), r0 = j ? std::fabs(g[(size_t)j - 1]) : 0.0;
                const bool end_near = (j && r1 * (r1 / r0) <= ko.tol * bn) || j + 1 >= m || kr.iters >= maxit;
                double w0 = 0.0, w1_ = 0.0;
                for (int pass = 0; pass < 2; pass++) {
                    run(k.gm_dot, VEC, V, q, G, columns, j + 1, n);
                    run(k.gm_sum, 64, G, H, j + 2);
                    run(k.gm_sub, VEC, V, H, q, S, SUMS, j + 1, n);
                    sums.ask(H, 0, sizeof(double) * ((size_t)j + 2), 64 * sizeof(double));
                    sums.ask(S, 192 * sizeof(double), 64 * sizeof(double));
                    ahead = !pass && !end_near;
                    if (ahead) { run(k.gm_next, VEC, q, V, rf, S, j + 1, n); down(rf); }
                    const double *s = sums.take<double>(), *c = s + 64;
                    if (pass == 0) w0 = std::sqrt(c[j + 1]);
                    w1_ = std::sqrt(parts(s));
                    for (int i = 0; i <= j; i++) at(i, j) = (pass ? at(i, j) : 0.0) + c[i];
                    if (!std::isfinite(w0) || !std::isfinite(w1_)) { kr.breakdown = true; kr.note = "operator or preconditioner not finite"; return; }
                    if (w1_ >= 0.1 * w0) break; // a digit lost of the seven: the residual is taken anew after each round
                }
                const bool happy = !(w1_ > 1e-15 * std::max(w0, 1.0));
                if (!happy && !ahead) run(k.gm_keep, VEC, q, V, rf, 1.0 / w1_, j + 1, n);
                for (int i = 0; i < j; i++) {
                    const double a = at(i, j), e = at(i + 1, j);
                    at(i, j) = cs[(size_t)i] * a + sn[(size_t)i] * e;
                    at(i + 1, j) = -sn[(size_t)i] * a + cs[(size_t)i] * e;
                }
                const double a = at(j, j), hr = std::hypot(a, w1_);
                cs[(size_t)j] = hr > 0.0 ? a / hr : 1.0;
                sn[(size_t)j] = hr > 0.0 ? w1_ / hr : 0.0;
                at(j, j) = hr;
                g[(size_t)j + 1] = -sn[(size_t)j] * g[(size_t)j];
                g[(size_t)j] *= cs[(size_t)j];
                done = j + 1;
                if (std::fabs(g[(size_t)j + 1]) <= ko.tol * bn || happy || hr == 0.0) break;
            }
            while (done > 0 && std::fabs(at(done - 1, done - 1)) <= 1e-30 * std::max(rn, 1.0)) done--;
            if (!done) { kr.breakdown = true; kr.note = "singular Hessenberg matrix"; return; }
            for (int i = done - 1; i >= 0; i--) {
                double v = g[(size_t)i];
                for (int j = i + 1; j < done; j++) v -= at(i, j) * y[(size_t)j];
                y[(size_t)i] = v / at(i, i);
            }
            for (int i = 0; i < done; i += 4) {
                const auto zi = [&](int j) -> const Buf & { return *Z[(size_t)(j < done ? j : i)]; };
                const auto yi = [&](int j) { return j < done ? (float)y[(size_t)j] : 0.0f; };
                run(k.add4, VEC, x, zi(i), zi(i + 1), zi(i + 2), zi(i + 3), yi(i), yi(i + 1), yi(i + 2), yi(i + 3), n);
            }
            const double left = std::fabs(g[(size_t)done]);
            if (trust && left <= ko.tol * bn) { kr.final_res = left; kr.converged = true; return; }
            const double before = rn;
            rn = residual(k, d, q);
            kr.final_res = rn;
            if (!std::isfinite(rn)) { kr.breakdown = true; kr.note = "residual not finite"; return; }
            if (rn > 0.98 * before && rn > ko.tol * bn) { kr.note = "stands still"; return; }
        }
    }
};

// The device opens on a thread of its own, while the model is built (gpu_plan in ocl.cpp) or with the first question for it
struct Start {
    std::mutex mu;
    std::condition_variable told;
    bool up = false;
    Helper th;
    void go()
    {
        std::lock_guard<std::mutex> lk(mu);
        if (up || th.joinable()) return;
        th = Helper([this] {
            try { device(); } catch (...) {} // the CPU solves then
            std::lock_guard<std::mutex> l(mu);
            up = true;
            told.notify_all();
        });
    }
    void join()
    {
        Helper t;
        {
            std::lock_guard<std::mutex> lk(mu);
            t = std::move(th);
        }
        if (t.joinable()) t.join();
    }
    ~Start() { join(); }
} opening;

// A solve on the CPU costs several on the card and slows the start of the driver: the first one waits, but not for long
// (FS_NL_GPU_WAIT: seconds, all calls together). A kernel that has to be compiled first takes longer.
[[maybe_unused]] const bool registered = (nl_gpu_factory = make_ocl_nl_solver, nl_gpu_ready = [](bool wait) {
    static double left = [] { const char *e = std::getenv("FS_NL_GPU_WAIT"); return e && *e ? std::atof(e) : 1.0; }();
    opening.go();
    const double t = now();
    bool up;
    {
        std::unique_lock<std::mutex> lk(opening.mu);
        up = opening.told.wait_for(lk, std::chrono::duration<double>(wait ? std::max(0.0, left) : 0.0), [] { return opening.up; });
    }
    left -= now() - t;
    if (const char *e = std::getenv("FS_NL_TRACE"); wait && now() - t > 1e-3 && e && std::atoi(e) != 0) std::fprintf(stderr, "  [G] waited %.0f ms for the device to start\n", 1e3 * (now() - t));
    return up;
}, true);

} // namespace

void ocl_nl_start() { opening.go(); }
void ocl_nl_join() { opening.join(); }

std::unique_ptr<NlGpuSolver> make_ocl_nl_solver()
{
    try {
        Device &g = device();
        if (!g.err.empty()) { std::fprintf(stderr, "fastsolve: no GPU solver (%s)\n", g.err.c_str()); return nullptr; }
        if (ocl_taken) ocl_taken();
        auto s = std::make_unique<Solver>();
        if (s->trace) std::fprintf(stderr, "  [G] %s, %s; taken at %.0f ms\n", g.name.c_str(), g.start.c_str(), 1e3 * (now() - begun));
        return s;
    } catch (...) { return nullptr; }
}

} // namespace fs
