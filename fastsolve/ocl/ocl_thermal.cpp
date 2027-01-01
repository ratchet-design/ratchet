// The heat solver on an OpenCL GPU. Kernels: kernels/thermal.cl. See ocl_thermal.hpp.
#include "ocl_api.hpp"

#include "ocl_build.hpp"
#include "ocl_modal.hpp" // OclShared
#include "ocl_thermal.hpp"
#include "thermal_parts.hpp"

#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace fs;
using namespace fs::thermal_parts;

namespace {

constexpr int WG = 64;  // work-group of every kernel, elements of a patch, rows of a slice
constexpr int PN = 640; // nodes a patch can have
constexpr int NG = 128; // parts of a sum
constexpr double NO_LEAST = -1e300;
enum { STATUS, ITERS, RR0, RR, RZ, ALPHA, BETA, DAD, STOP, STAG, MOST, N_STATE = 16 }; // as in thermal.cl
enum { RUN = 0, DONE = 1, BROKEN = 2 };

struct DevError : std::runtime_error { using std::runtime_error::runtime_error; };
void ck(cl_int e, const char *what)
{
    if (e != CL_SUCCESS) throw DevError(std::string("OpenCL: ") + what + " failed (" + std::to_string(e) + ")");
}

std::string dinfo(cl_device_id d, cl_device_info what)
{
    size_t n = 0;
    if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::string s(n, 0);
    clGetDeviceInfo(d, what, n, &s[0], nullptr);
    while (!s.empty() && (s.back() == 0 || s.back() == ' ')) s.pop_back();
    return s;
}

template <class F> void par(int n, const F &f, int least = 256) // f(lo, hi)
{
    auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { if (hi > lo) f((int)lo, (int)hi); };
    if (fsspin::threads() > 1 && n > least) fsspin::prange(n, part);
    else f(0, n);
}

struct Buf {
    cl_mem m = nullptr;
    size_t bytes = 0;
    Buf() {}
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    ~Buf() { if (m) clReleaseMemObject(m); }
};

struct Ker {
    cl_kernel k = nullptr;
    const char *name = "";
    Ker() {}
    Ker(const Ker &) = delete;
    Ker &operator=(const Ker &) = delete;
    ~Ker() { if (k) clReleaseKernel(k); }
    void make(cl_program p, const char *what) { cl_int e = 0; name = what; k = clCreateKernel(p, what, &e); ck(e, what); }
};

// One device for all solves of the process; that of the static solver where it opens one
struct Gpu {
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program f32 = nullptr, f64 = nullptr;
    std::string name, err;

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
                if (!fp64(d)) continue;
                cl_bool shared = CL_TRUE;
                cl_ulong mem = 0;
                clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof shared, &shared, nullptr);
                clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, nullptr);
                const int own = shared ? 0 : 1;
                if (own > best || (own == best && mem > most)) { dev = d; best = own; most = mem; }
            }
        }
    }
    static bool fp64(cl_device_id d) { return (" " + dinfo(d, CL_DEVICE_EXTENSIONS) + " ").find(" cl_khr_fp64 ") != std::string::npos; }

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
            throw DevError("OpenCL: thermal.cl does not build (" + opts + "):\n" + log);
        }
        size_t len = 0;
        clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof len, &len, nullptr);
        std::vector<unsigned char> bin(len);
        unsigned char *bp = bin.data();
        if (len && clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr) == CL_SUCCESS)
            keep_binary(cache + file, bin);
        return p;
    }

    void init()
    {
        const std::string ed = exe_dir();
        const char *kd = std::getenv("FS_THERMAL_KERNELS");
        std::string looked;
        std::ifstream f;
        for (const std::string &d : kd && *kd ? std::vector<std::string>{kd} : std::vector<std::string>{ed + "/../kernels", ed + "/kernels"}) {
            f.open(d + "/thermal.cl", std::ios::binary);
            if (f) break;
            f.clear();
            looked += (looked.empty() ? "" : " or ") + d;
        }
        if (!f.is_open()) throw DevError("OpenCL: no thermal.cl in " + looked);
        std::stringstream s;
        s << f.rdbuf();
        const char *cd = std::getenv("FS_OCL_CACHE");
        const std::string cache = cd ? cd : ed + "/clcache";
        std::error_code ec;
        std::filesystem::create_directories(cache, ec);
        const OclShared o = ocl_shared ? ocl_shared() : OclShared();
        if (o.queue && fp64((cl_device_id)o.device)) {
            dev = (cl_device_id)o.device; ctx = (cl_context)o.context; q = (cl_command_queue)o.queue;
            clRetainContext(ctx); // for good: the static solver gives its own back when its programs do not build
            clRetainCommandQueue(q);
        }
        else {
            pick();
            if (!dev) throw DevError("OpenCL: no GPU with float64 (cl_khr_fp64)");
            cl_int e = 0;
            ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
            ck(e, "clCreateContext");
            q = clCreateCommandQueue(ctx, dev, 0, &e);
            ck(e, "clCreateCommandQueue");
        }
        at_once({[&] { f32 = build(s.str(), "-cl-std=CL1.2", cache); }, [&] { f64 = build(s.str(), "-cl-std=CL1.2 -DDP", cache); }});
        name = dinfo(dev, 0x4038 /* CL_DEVICE_BOARD_NAME_AMD */);
        if (name.empty()) name = dinfo(dev, CL_DEVICE_NAME);
    }
};

Gpu &gpu() // open, or throws
{
    static Gpu g;
    static std::once_flag once;
    std::call_once(once, [] { try { g.init(); } catch (const DevError &e) { g.err = e.what(); } });
    if (!g.err.empty()) throw DevError(g.err);
    if (ocl_taken) ocl_taken();
    return g;
}

struct OclThermal final : ThermalDev {
    Gpu &g;
    const int N;
    bool dead = false;                              // an error of the device: the CPU does the rest
    ThermalVersions seen;                           // of the problem, what the device holds
    int solves = 0, its = 0, last = 0;              // last: iterations of the solve before
    double secs = 0, t_put = 0;

    // Elements in patches of 64, of one kind each
    struct Kind {
        int mode = 0, p0 = 0, np = 0;               // patches p0 .. p0 + np
        std::vector<const Pack4 *> pk;              // of slot 64 * patch + l: where the CPU keeps the element, null for none
        std::vector<int> at;                        // 4 * batch + lane there
        Buf M, K, C, Mf, Kf, Cf;
        bool has_M = false, has_K = false, has_C = false;
    } kind[3];
    int n_pn = 0, n_shared = 0;
    Buf pptr, pn, nref, conn, refs, sn, sptr, sref, slot, slotf;
    // Films, radiating faces, ties, gaps
    struct Face { int type, i; };
    std::vector<int> row, rptr, rcol, fptr, pos;    // rows: the nodes; fptr: of a row in `on`; pos: of the nodes of on[k] among the columns
    std::vector<std::pair<int, int>> on;            // face, place of the row's node in it
    std::vector<int> pptr_on;                       // of on[k] in pos
    std::vector<Face> faces;
    Buf brow, brptr, brcol, bval, bvalf;
    int val64 = -1;                                 // what bval holds: 2 * tangent + clamped
    // Vectors
    Buf D, S, part, b, X, r64, w64, x, r, d, q, z, w;
    // The corner nodes. The levels below them stay on the CPU: its Gauss-Seidel sweeps need a fraction of the iterations of a smoother that a
    // GPU can run (18 against 129 with 775,000 nodes and a conductivity that differs by direction), and each solve there is short
    int nc = 0;
    Buf cptr, ccol, cwt, c1, c2, rc, ec;
    std::vector<float> hrc, hec;
    double state[N_STATE] = {};                     // S as the host saw it last
    Ker apply_[2][3][2], shared_[2], rows_[2], to_float, begin, dots, length, step, check, turn_jacobi, dot_zq, ortho, turn, add_x, residual, smooth0, smooth,
        to_corners, from_corners;

    explicit OclThermal(const ThermalProblem &p) : g(gpu()), N(p.N)
    {
        seen.step = seen.tangent = seen.diag = seen.coarse = -1;
        static const char *names[3][2] = {{"gen_k", "gen_kc"}, {"aff_k", "aff_kc"}, {"iso_k", "iso_kc"}};
        for (int dp = 0; dp < 2; dp++) {
            cl_program pr = dp ? g.f64 : g.f32;
            for (int k = 0; k < 3; k++) for (int c = 0; c < 2; c++) apply_[dp][k][c].make(pr, names[k][c]);
            shared_[dp].make(pr, "sum_shared");
            rows_[dp].make(pr, "add_rows");
        }
        const std::pair<Ker *, const char *> all[] = {{&to_float, "to_float"}, {&begin, "begin"}, {&dots, "dots"}, {&length, "length_"}, {&step, "step_"}, {&check, "check"},
            {&turn_jacobi, "turn_jacobi"}, {&dot_zq, "dot_zq"}, {&ortho, "ortho"}, {&turn, "turn"}, {&add_x, "add_x"}, {&residual, "residual"}, {&smooth0, "smooth0"},
            {&smooth, "smooth"}, {&to_corners, "to_corners"}, {&from_corners, "from_corners"}};
        for (auto &k : all) k.first->make(g.f32, k.second);
        mesh(p);
        const size_t n = (size_t)N;
        for (Buf *v : {&D, &x, &r, &d, &q, &z, &w}) fit(*v, 4 * n);
        for (Buf *v : {&b, &X, &r64, &w64}) fit(*v, 8 * n);
        fit(S, 8 * N_STATE);
        fit(part, 8 * 6 * NG);
    }

    // ---------------------------------------------------------------- calls of OpenCL
    void fit(Buf &a, size_t bytes)
    {
        bytes = std::max<size_t>(bytes, 16);
        if (a.bytes >= bytes) return;
        if (a.m) clReleaseMemObject(a.m);
        a.m = nullptr; a.bytes = 0;
        cl_int e = 0;
        a.m = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
        ck(e, "clCreateBuffer");
        a.bytes = bytes;
    }
    template <class V> void put(Buf &a, const V *v, size_t n)
    {
        fit(a, n * sizeof(V));
        if (n) ck(clEnqueueWriteBuffer(g.q, a.m, CL_TRUE, 0, n * sizeof(V), v, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }
    template <class V> void put(Buf &a, const V &v) { put(a, v.data(), v.size()); }
    template <class V> void get(const Buf &a, V *v, size_t n) { ck(clEnqueueReadBuffer(g.q, a.m, CL_TRUE, 0, n * sizeof(V), v, 0, nullptr, nullptr), "clEnqueueReadBuffer"); }
    void zero(Buf &a, size_t bytes) { const cl_int o = 0; ck(clEnqueueFillBuffer(g.q, a.m, &o, sizeof o, 0, bytes, 0, nullptr, nullptr), "clEnqueueFillBuffer"); }

    static void arg(const Ker &k, cl_uint i, const Buf &v) { ck(clSetKernelArg(k.k, i, sizeof(cl_mem), &v.m), k.name); }
    static void arg(const Ker &k, cl_uint i, int v) { ck(clSetKernelArg(k.k, i, sizeof v, &v), k.name); }
    static void arg(const Ker &k, cl_uint i, float v) { ck(clSetKernelArg(k.k, i, sizeof v, &v), k.name); }
    static void arg(const Ker &k, cl_uint i, double v) { ck(clSetKernelArg(k.k, i, sizeof v, &v), k.name); }
    template <class... A> void run(const Ker &k, size_t items, size_t group, const A &...a)
    {
        if (!items) return;
        cl_uint i = 0;
        (arg(k, i++, a), ...);
        items = (items + group - 1) / group * group;
        ck(clEnqueueNDRangeKernel(g.q, k.k, 1, nullptr, &items, &group, 0, nullptr, nullptr), k.name);
    }
    template <class... A> void each(const Ker &k, int n, const A &...a) { run(k, (size_t)n, WG, a..., n); }   // one item each of n
    template <class... A> void sum(const Ker &k, int n, const A &...a) { run(k, NG * WG, WG, a..., n); }       // into `part`
    template <class... A> void one(const Ker &k, const A &...a) { run(k, 1, 1, a...); }

    // ---------------------------------------------------------------- what the device holds
    void mesh(const ThermalProblem &p)
    {
        const Model &m = p.m;
        std::vector<const Pack4 *> pk_of((size_t)p.E, nullptr);
        std::vector<int> at_of((size_t)p.E, 0), mode_of((size_t)p.E, -1); // mode: 0 GEN, 1 AFF, 2 ISO_AFF
        const std::vector<Pack4> *packs[6] = {&p.gen_in4, &p.gen_bd4, &p.aff_in4, &p.aff_bd4, &p.iso_in4, &p.iso_bd4};
        for (int i = 0; i < 6; i++)
            for (const Pack4 &pk : *packs[i])
                for (size_t k = 0; k < 4 * (size_t)pk.nb; k++)
                    if (const int e = pk.elems[k]; e >= 0) { pk_of[(size_t)e] = &pk; at_of[(size_t)e] = (int)k; mode_of[(size_t)e] = i / 2; }
        std::vector<int> elem; // of a slot, -1: none
        int np = 0;
        for (int k = 0; k < 3; k++) {
            Kind &kd = kind[k];
            kd.mode = k; kd.p0 = np;
            const size_t from = elem.size();
            for (int e = 0; e < p.E; e++) if (mode_of[(size_t)e] == k) elem.push_back(e);
            elem.resize((elem.size() + WG - 1) / WG * WG, -1);
            kd.np = (int)((elem.size() - from) / WG);
            np += kd.np;
            for (size_t s = from; s < elem.size(); s++) {
                kd.pk.push_back(elem[s] < 0 ? nullptr : pk_of[(size_t)elem[s]]);
                kd.at.push_back(elem[s] < 0 ? 0 : at_of[(size_t)elem[s]]);
            }
        }
        // The nodes of each patch and where in the patch an element finds its own
        NoInitVec<int> nodes((size_t)np * PN);
        NoInitVec<cl_ushort> cn((size_t)np * PN), rf((size_t)np * PN);
        NoInitVec<cl_uint> nr((size_t)np * PN);
        std::vector<int> cnt((size_t)np + 1, 0);
        par(np, [&](int lo, int hi) {
            std::vector<int> stamp((size_t)N, -1), place((size_t)N, 0);
            for (int t = lo; t < hi; t++) {
                const size_t o = (size_t)t * PN;
                int n = 0;
                int many[PN + 1] = {};
                for (int l = 0; l < WG; l++) {
                    const int e = elem[(size_t)t * WG + (size_t)l];
                    for (int a = 0; a < 10; a++) {
                        int j = 0;
                        if (e >= 0) {
                            const int v = m.tets[10 * (size_t)e + (size_t)a];
                            if (stamp[(size_t)v] != t) { stamp[(size_t)v] = t; place[(size_t)v] = n; nodes[o + (size_t)n++] = v; }
                            j = place[(size_t)v];
                            many[j + 1]++;
                        }
                        cn[o + (size_t)(a * WG + l)] = (cl_ushort)j;
                    }
                }
                for (int j = 0; j < n; j++) { nr[o + (size_t)j] = (cl_uint)many[j] | (cl_uint)many[j + 1] << 16; many[j + 1] += many[j]; }
                for (int l = 0; l < WG; l++) if (elem[(size_t)t * WG + (size_t)l] >= 0)
                    for (int a = 0; a < 10; a++) rf[o + (size_t)many[cn[o + (size_t)(a * WG + l)]]++] = (cl_ushort)(a * WG + l);
                cnt[(size_t)t + 1] = n;
            }
        }, 16);
        for (int t = 0; t < np; t++) cnt[(size_t)t + 1] += cnt[(size_t)t];
        n_pn = cnt[(size_t)np];
        std::vector<int> times((size_t)N, 0), all((size_t)n_pn);
        std::vector<cl_uint> nr2((size_t)n_pn);
        for (int t = 0; t < np; t++) for (int j = cnt[(size_t)t], i = 0; j < cnt[(size_t)t + 1]; j++, i++) {
            all[(size_t)j] = nodes[(size_t)t * PN + (size_t)i];
            nr2[(size_t)j] = nr[(size_t)t * PN + (size_t)i];
            times[(size_t)all[(size_t)j]]++;
        }
        std::vector<int> s_n, s_ptr{0}, idx((size_t)N, -1);
        for (int v = 0; v < N; v++) if (times[(size_t)v] != 1) { idx[(size_t)v] = s_ptr.back(); s_n.push_back(v); s_ptr.push_back(s_ptr.back() + times[(size_t)v]); }
        std::vector<int> s_ref((size_t)s_ptr.back());
        for (int j = 0; j < n_pn; j++) { const int v = all[(size_t)j]; if (idx[(size_t)v] >= 0) { s_ref[(size_t)idx[(size_t)v]++] = j; all[(size_t)j] = ~v; } }
        n_shared = (int)s_n.size();
        put(pptr, cnt); put(pn, all); put(nref, nr2); put(conn, cn); put(refs, rf); put(sn, s_n); put(sptr, s_ptr); put(sref, s_ref);
        fit(slot, 8 * (size_t)n_pn); fit(slotf, 4 * (size_t)n_pn);
    }

    // `width` numbers of each element from the packs of the CPU, in float64 and float32
    void values(Kind &k, const NoInitVec<double> Pack4::*of, int width, Buf &a, Buf &af, double least)
    {
        const size_t n = (size_t)k.np * WG * (size_t)width;
        NoInitVec<double> v(n);
        par(k.np, [&](int lo, int hi) {
            for (int t = lo; t < hi; t++) for (int l = 0; l < WG; l++) {
                const size_t s = (size_t)t * WG + (size_t)l;
                const double *from = k.pk[s] ? (k.pk[s]->*of).data() + 4 * (size_t)width * (size_t)(k.at[s] / 4) + (size_t)(k.at[s] % 4) : nullptr;
                double *to = v.data() + (size_t)t * WG * (size_t)width + (size_t)l;
                for (int i = 0; i < width; i++) to[i * WG] = from ? from[4 * i] : 0.0;
            }
        }, 16);
        put(a, v);
        fit(af, 4 * n);
        each(to_float, (int)n, a, af, least);
    }

    // The nodes of a face; gives their count
    int face_nodes(const ThermalProblem &p, const Face &f, int *nd) const
    {
        if (f.type == 0) { std::copy(p.films[(size_t)f.i].nd, p.films[(size_t)f.i].nd + 6, nd); return 6; }
        if (f.type == 1) { std::copy(p.rads[(size_t)f.i].nd, p.rads[(size_t)f.i].nd + 6, nd); return 6; }
        if (f.type == 2) {
            const ThermalTie &t = p.ties[(size_t)f.i];
            int n = 0;
            nd[n++] = t.slave;
            for (int a = 0; a < 6; a++) if (t.w[a] != 0.0) nd[n++] = t.master[a];
            return n;
        }
        const ThermalGapPt &t = p.gaps[(size_t)f.i];
        std::copy(t.s_nd, t.s_nd + t.ns, nd);
        std::copy(t.m_nd, t.m_nd + 6, nd + t.ns);
        return t.ns + 6;
    }
    // The row of its node `a` in the matrix of a face; clamp: a negative coefficient counts as 0, as in the preconditioner of the CPU
    void face_row(const ThermalProblem &p, const Face &f, int a, bool clamp, double *v) const
    {
        const auto at_least = [clamp](double h) { return clamp ? std::max(0.0, h) : h; };
        if (f.type == 0) {
            const double h = at_least(p.cur_film_h[(size_t)f.i]);
            for (int c = 0; c < 6; c++) v[c] = h * p.films[(size_t)f.i].M6[6 * a + c];
        } else if (f.type == 1) {
            for (int c = 0; c < 6; c++) v[c] = 0;
            for (int g3 = 0; g3 < 3; g3++) {
                const double *n = p.Ntri + 6 * g3, h = at_least(p.rads[(size_t)f.i].ht3[g3]) * n[a];
                for (int c = 0; c < 6; c++) v[c] += h * n[c];
            }
        } else if (f.type == 2) {
            const ThermalTie &t = p.ties[(size_t)f.i];
            double u[7];
            int n = 0;
            u[n++] = 1.0;
            for (int c = 0; c < 6; c++) if (t.w[c] != 0.0) u[n++] = -t.w[c];
            for (int c = 0; c < n; c++) v[c] = t.kappa * u[a] * u[c];
        } else {
            const ThermalGapPt &t = p.gaps[(size_t)f.i];
            const double h = at_least(t.wh) * (a < t.ns ? t.Ns[a] : -t.Nm[a - t.ns]);
            for (int c = 0; c < t.ns; c++) v[c] = h * t.Ns[c];
            for (int c = 0; c < 6; c++) v[t.ns + c] = -h * t.Nm[c];
        }
    }
    void face_pattern(const ThermalProblem &p)
    {
        faces.clear();
        for (int i = 0; i < (int)p.films.size(); i++) faces.push_back({0, i});
        for (int i = 0; i < (int)p.rads.size(); i++) faces.push_back({1, i});
        for (int i = 0; i < (int)p.ties.size(); i++) if (p.ties[(size_t)i].active) faces.push_back({2, i});
        for (int i = 0; i < (int)p.gaps.size(); i++) faces.push_back({3, i});
        row.clear(); rcol.clear(); on.clear(); pos.clear();
        rptr.assign(1, 0); fptr.assign(1, 0); pptr_on.clear();
        val64 = -1;
        if (faces.empty()) return;
        std::vector<int> idx((size_t)N + 1, 0);
        int nd[12];
        for (const Face &f : faces) for (int a = 0, n = face_nodes(p, f, nd); a < n; a++) idx[(size_t)nd[a] + 1]++;
        for (int v = 0; v < N; v++) if (idx[(size_t)v + 1]) row.push_back(v);
        for (int v = 0; v < N; v++) idx[(size_t)v + 1] += idx[(size_t)v];
        for (int v : row) fptr.push_back(idx[(size_t)v + 1]);
        on.resize((size_t)idx[(size_t)N]);
        for (int i = 0; i < (int)faces.size(); i++) for (int a = 0, n = face_nodes(p, faces[(size_t)i], nd); a < n; a++) on[(size_t)idx[(size_t)nd[a]]++] = {i, a};
        std::vector<int> stamp((size_t)N, -1), place((size_t)N, 0);
        for (int i = 0; i < (int)row.size(); i++) {
            for (int k = fptr[(size_t)i]; k < fptr[(size_t)i + 1]; k++) {
                pptr_on.push_back((int)pos.size());
                const int n = face_nodes(p, faces[(size_t)on[(size_t)k].first], nd);
                for (int c = 0; c < n; c++) {
                    if (stamp[(size_t)nd[c]] != i) { stamp[(size_t)nd[c]] = i; place[(size_t)nd[c]] = (int)rcol.size(); rcol.push_back(nd[c]); }
                    pos.push_back(place[(size_t)nd[c]]);
                }
            }
            rptr.push_back((int)rcol.size());
        }
        put(brow, row); put(brptr, rptr); put(brcol, rcol);
    }
    void face_values(const ThermalProblem &p, bool clamp, std::vector<double> &v) const
    {
        v.assign(rcol.size(), 0.0);
        par((int)row.size(), [&](int lo, int hi) {
            double u[12];
            int nd[12];
            for (int i = lo; i < hi; i++) for (int k = fptr[(size_t)i]; k < fptr[(size_t)i + 1]; k++) {
                const Face &f = faces[(size_t)on[(size_t)k].first];
                const int n = face_nodes(p, f, nd);
                face_row(p, f, on[(size_t)k].second, clamp, u);
                for (int c = 0; c < n; c++) v[(size_t)pos[(size_t)(pptr_on[(size_t)k] + c)]] += u[c];
            }
        });
    }

    void refresh(const ThermalProblem &p)
    {
        const bool cap = p.cur_inv_dt > 0.0, step_new = seen.step != p.ver.step, tan_new = seen.tangent != p.ver.tangent;
        for (Kind &k : kind) {
            if (!k.np) continue;
            const int wm = k.mode == 0 ? 24 : 6, wc = k.mode == 1 ? 1 : 4;
            if (!k.has_M || (k.mode == 0 && tan_new && !p.has_linear_M4)) { values(k, &Pack4::M, wm, k.M, k.Mf, NO_LEAST); k.has_M = true; }
            if (k.mode == 2 && (!k.has_K || (tan_new && !p.has_linear_M4))) { values(k, &Pack4::K, 4, k.K, k.Kf, NO_LEAST); k.has_K = true; }
            if (cap && (!k.has_C || (k.mode != 1 && tan_new && !p.has_linear_C4))) { values(k, &Pack4::C, wc, k.C, k.Cf, k.mode == 1 ? NO_LEAST : 0.0); k.has_C = true; }
            if (!k.K.m) { fit(k.K, 8); fit(k.Kf, 4); } // an argument of all kernels
            if (!k.C.m) { fit(k.C, 8); fit(k.Cf, 4); }
        }
        if (step_new) face_pattern(p);
        if ((step_new || tan_new) && !row.empty()) {
            std::vector<double> v;
            face_values(p, true, v);
            put(bvalf, std::vector<float>(v.begin(), v.end()));
        }
        if (seen.diag != p.ver.diag) put(D, p.dinvf.data(), (size_t)N);
        seen.step = p.ver.step; seen.tangent = p.ver.tangent; seen.diag = p.ver.diag;
        if (p.mass_skip_coarse) return;
        if (seen.coarse != p.ver.coarse) {
            const ScalarCoarse &c = p.coarse;
            nc = c.nc;
            put(cptr, c.rptr); put(ccol, c.rcol); put(cwt, c.rwf); put(c1, c.c1); put(c2, c.c2_b);
            for (Buf *v : {&rc, &ec}) fit(*v, 4 * (size_t)nc);
            hrc.resize((size_t)nc); hec.resize((size_t)nc);
            seen.coarse = p.ver.coarse;
        }
    }

    // ---------------------------------------------------------------- the operators
    // y = A u; the held nodes of u are 0, y is not masked there
    void apply(const ThermalProblem &p, const Buf &u, const Buf &y, bool dp, double least)
    {
        const int cap = p.cur_inv_dt > 0.0;
        const Buf &sl = dp ? slot : slotf;
        for (const Kind &k : kind) if (k.np)
            run(apply_[dp][k.mode][cap], (size_t)k.np * WG, WG, pptr, pn, nref, conn, refs, dp ? k.M : k.Mf, dp ? k.K : k.Kf, dp ? k.C : k.Cf, u, y, sl, k.p0, p.cur_inv_dt, least);
        each(shared_[dp], n_shared, sn, sptr, sref, sl, y);
        if (!row.empty()) each(rows_[dp], (int)row.size(), brow, brptr, brcol, dp ? bval : bvalf, u, y);
    }
    void apply(const ThermalProblem &p, const Buf &u, const Buf &y) { apply(p, u, y, false, NO_LEAST); }

    // r -> z, as ThermalProblem::apply_pmg_f32. false: the solve had ended with the iteration before, which only shows here
    bool precondition(const ThermalProblem &p, const std::vector<float> &om)
    {
        const int deg = (int)om.size();
        each(smooth0, N, D, r, z, om[0]);
        for (int j = 1; j < deg; j++) { apply(p, z, w); each(smooth, N, D, r, w, z, om[(size_t)j]); }
        if (p.mass_skip_coarse || nc <= 0) return true;
        apply(p, z, w);
        each(to_corners, nc, cptr, ccol, cwt, D, r, w, rc);
        get(rc, hrc.data(), (size_t)nc); // `state`, asked for before, is there too
        if (state[STATUS] != RUN) return false;
        p.direct.solve_f32(hrc.data(), hec.data());
        ck(clEnqueueWriteBuffer(g.q, ec.m, CL_FALSE, 0, 4 * (size_t)nc, hec.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer"); // done at the next get
        ck(clFlush(g.q), "clFlush");
        each(from_corners, N, c1, c2, D, ec, z);
        for (int j = deg - 1; j >= 0; j--) { apply(p, z, w); each(smooth, N, D, r, w, z, om[(size_t)j]); }
        return true;
    }

    // The sums of `part` on the host; a bit of `largest` set: the largest of that one instead
    void sums(int n, double *v, unsigned largest)
    {
        double h[6 * NG];
        get(part, h, (size_t)n * NG);
        for (int k = 0; k < n; k++) {
            v[k] = 0;
            for (int i = 0; i < NG; i++) v[k] = largest >> k & 1 ? std::max(v[k], h[k * NG + i]) : v[k] + h[k * NG + i];
        }
    }

    // One solve in float32 for the right-hand side in r and, with the diagonal alone, the first direction in d. Gives the status
    int inner(const ThermalProblem &p, bool jacobi, double rz, double rr, double tol, int most, int &done, double &ratio)
    {
        std::vector<float> om;
        if (!jacobi) {
            const bool skip = p.mass_skip_coarse;
            const int deg = std::max(1, skip ? p.mass_cheb_deg : p.cheb_deg);
            const double hi = (skip ? 1.05 : 1.08) * p.cheb_lmax, lo = skip ? std::max(0.06 * p.cheb_lmax, 0.85 * p.cheb_lmin) : 0.20 * p.cheb_lmax;
            for (int j = 0; j < deg; j++)
                om.push_back((float)(1.0 / std::max(0.5 * (hi + lo) + 0.5 * (hi - lo) * std::cos(3.14159265358979323846 * (2 * j + 1) / (2.0 * deg)), 1e-12)));
            zero(q, 4 * (size_t)N);
            zero(d, 4 * (size_t)N);
        }
        double *s = state;
        std::fill(s, s + N_STATE, 0.0);
        s[RR0] = s[RR] = rr; s[RZ] = rz; s[DAD] = 1.0; s[STOP] = tol * tol * rr; s[MOST] = most;
        put(S, s, N_STATE);
        const bool host = !jacobi && !p.mass_skip_coarse && nc > 0; // the coarse solve waits for the device in every iteration
        // Else a look at the state stops the queue: after as many iterations as the last solve took, then after few
        int batch = std::max(jacobi ? 4 : 2, std::min(last, 64));
        bool running = true;
        while (running) {
            for (int i = 0; i < (host ? 1 : batch); i++) {
                if (!jacobi) {
                    if (!precondition(p, om)) { running = false; break; }
                    sum(dot_zq, N, z, q, part);
                    one(ortho, part, S);
                    each(turn, N, S, z, d);
                }
                apply(p, d, q);
                sum(dots, N, d, q, r, part);
                one(length, part, S);
                sum(step, N, S, D, d, q, x, r, part);
                one(check, part, S);
                if (jacobi) each(turn_jacobi, N, S, D, r, d);
            }
            if (running) {
                ck(clEnqueueReadBuffer(g.q, S.m, host ? CL_FALSE : CL_TRUE, 0, 8 * N_STATE, s, 0, nullptr, nullptr), "clEnqueueReadBuffer");
                if (!host) running = (s[STATUS] == RUN);
            }
            batch = jacobi ? 4 : 2;
        }
        done = (int)s[ITERS];
        ratio = s[RR] / rr;
        return (int)s[STATUS];
    }

    bool solve(const ThermalProblem &p, const Vec &rhs, Vec &sol, double tol, double ref_norm, int maxiter, bool sym_only_A, KrylovWorkspace *kws, bool skip_outer_check,
               KrylovResult &out) override
    {
        if (dead) return false;
        try {
            const double t0 = th_now();
            out = attempt(p, rhs, sol, tol, ref_norm, maxiter, sym_only_A, kws, skip_outer_check);
            solves++; its += out.iters;
            secs += th_now() - t0;
            return true;
        } catch (const DevError &e) {
            dead = true;
            out = KrylovResult();
            std::fprintf(stderr, "thermal on the GPU: %s; the CPU goes on\n", e.what());
            return false;
        }
    }

    // ThermalProblem::solve_sym_f32_ir, step by step
    KrylovResult attempt(const ThermalProblem &p, const Vec &rhs, Vec &sol, double tol, double ref_norm, int maxiter, bool sym_only_A, KrylovWorkspace *kws, bool skip_outer_check)
    {
        KrylovResult kr;
        const size_t n = (size_t)N;
        const double t0 = th_now();
        refresh(p);
        t_put += th_now() - t0;
        Vec &r_out = kws ? kws->r : p.tmp_r;
        sol.resize(n);
        r_out.resize(n);
        const double inv_md = 1.0 / p.mean_diag;
        const auto held = [&] { for (int i : p.fixed_nodes) sol[(size_t)i] = inv_md * rhs[(size_t)i]; };
        const auto finish = [&](bool res) { get(X, sol.data(), n); held(); if (res) get(r64, r_out.data(), n); };

        put(b, rhs.data(), n);
        double v[6];
        sum(begin, N, b, D, x, r, d, part, 1.0);
        sums(6, v, 1u << 2 | 1u << 5);
        double rn = std::sqrt(v[0]), r_max = v[2], rz = v[3], rr = v[4];
        const double bn_raw = std::sqrt(v[1]);
        kr.final_res = rn;
        if (!std::isfinite(rn)) { kr.breakdown = true; kr.note = "non-finite initial residual"; return kr; }
        const double bn = ref_norm > 0.0 ? ref_norm : bn_raw > 0.0 ? bn_raw : 1.0; // without a load rn is 0 too
        kr.rel_res = rn / bn;
        if (kr.rel_res <= tol || r_max == 0.0) {
            for (size_t i = 0; i < n; i++) { sol[i] = 0.0; r_out[i] = rhs[i]; }
            held();
            for (int i : p.fixed_nodes) r_out[(size_t)i] = 0.0;
            kr.converged = true;
            return kr;
        }
        const bool jacobi = p.mass_skip_coarse && p.mass_cheb_deg <= 1;
        const bool as_is = r_max >= 1e-18 && r_max <= 1e18 && rr > 0.0 && std::isfinite(rr) && std::fabs(rr - v[0]) <= 1e-4 * v[0] &&
                           (!jacobi || (v[5] >= 1e-18 && v[5] <= 1e18 && rz > 0.0 && std::isfinite(rz)));
        const bool on_device = sym_only_A || !(p.any_temp_cond || p.any_temp_gap); // the operator has no part that is not symmetric
        if (on_device && !row.empty() && val64 != 2 * p.ver.tangent + sym_only_A) {
            std::vector<double> u;
            face_values(p, sym_only_A, u);
            put(bval, u);
            val64 = 2 * p.ver.tangent + sym_only_A;
        }
        zero(X, 8 * n);
        const int maxit = std::max(1, maxiter);
        int total = 0;
        for (int ir = 0; ir < 3 && total < maxit; ir++) {
            double sc = 1.0;
            if (ir > 0 || !as_is) {
                sc = r_max;
                sum(begin, N, ir ? r64 : b, D, x, r, d, part, 1.0 / sc);
                sums(6, v, 1u << 2 | 1u << 5);
                rz = v[3]; rr = v[4];
            }
            const double req = tol * bn / std::max(rn, 1e-300);
            const bool tight = skip_outer_check && ir == 0 && jacobi && req >= 1e-6;
            const double inner_tol = jacobi ? std::max((tight ? (req >= 1e-4 ? 0.90 : 0.80) : 0.88) * req, tight ? 4e-7 : 6e-7)
                                            : std::max((skip_outer_check && ir == 0 && req >= 1e-4 ? 0.90 : 0.80) * req, 3e-7);
            int done = 0;
            double ratio = 1.0;
            int st = BROKEN;
            if (rr > 0.0 && std::isfinite(rr)) st = inner(p, jacobi, rz, rr, inner_tol, maxit - total, done, ratio);
            if (ir == 0) last = done;
            total += done;
            each(add_x, N, x, X, sc);
            kr.iters = total;
            if (skip_outer_check && ir == 0 && st == DONE && (tol >= 2e-5 || (jacobi && total <= 16 && req >= 1e-6))) {
                finish(false);
                kr.final_res = rn * std::sqrt(std::max(0.0, ratio));
                kr.rel_res = kr.final_res / bn;
                kr.converged = true;
                return kr;
            }
            const double before = rn;
            if (on_device) {
                apply(p, X, w64, true, sym_only_A && p.gen_dynamic ? 0.0 : NO_LEAST);
                sum(residual, N, b, w64, D, r64, part);
                sums(2, v, 1u << 1);
                rn = std::sqrt(v[0]); r_max = v[1];
            } else {
                finish(false);
                Vec &wo = kws ? kws->w : p.tmp_w;
                p.apply_tangent_impl(sol, wo, sym_only_A);
                double r2 = 0;
                r_max = 0;
                for (size_t i = 0; i < n; i++) { const double t = rhs[i] - wo[i]; r_out[i] = t; r2 += t * t; if (!p.ts->fixed[i]) r_max = std::max(r_max, std::fabs(t)); }
                rn = std::sqrt(r2);
                put(r64, r_out.data(), n);
            }
            kr.final_res = rn;
            kr.rel_res = rn / bn;
            const bool bad = !std::isfinite(rn), good = kr.rel_res <= tol, stop = st == BROKEN || (ir >= 1 && rn >= 0.5 * before);
            if ((bad || good || stop || ir == 2 || total >= maxit) && on_device) finish(true);
            if (bad) { kr.breakdown = true; kr.note = "non-finite residual in f32 IR"; return kr; }
            if (good) { kr.converged = true; return kr; }
            if (stop) break;
        }
        return kr;
    }

    std::string info() const override
    {
        char s[256];
        std::snprintf(s, sizeof s, "thermal gpu: %s%s solves=%d its=%d t=%.3fs upload=%.3fs", g.name.c_str(), dead ? " (given up)" : "", solves, its, secs, t_put);
        return s;
    }
};

const bool hooked = (thermal_dev_maker = &fs::make_ocl_thermal, true);

} // namespace

std::unique_ptr<ThermalDev> fs::make_ocl_thermal(const ThermalProblem &p)
{
    try {
        return std::make_unique<OclThermal>(p);
    } catch (const DevError &e) {
        std::fprintf(stderr, "thermal on the GPU: %s; the CPU solves\n", e.what());
        return nullptr;
    }
}
