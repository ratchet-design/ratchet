// Linear buckling on an OpenCL GPU. See ocl_buckle.hpp; the hooks are in src/buckle_dev.hpp.
//   OclKg       K_G times a block of vectors
//   OclPencil   the block iteration for (-K_G) x = theta K x, on the blocks, the smoother and the coarse factor of the modal solver
//   preload     the static solver (ocl.cpp) for the load before the modes
#include "ocl_modal_dev.hpp"

#include "ocl.hpp"
#include "ocl_buckle.hpp"

#include <map>
#include <omp.h>

using namespace fs;

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
using namespace fs::modal_parts;
using namespace fs::ocl_dev;

namespace {
constexpr int KG_COLS = 8; // columns of one pass over the elements

// What the modal parts throw, as the caller knows it
template <class F> auto guarded(const F &f)
{
    try { return f(); }
    catch (const ModalDevError &e) { throw BuckleDevError(e.what()); }
    catch (const std::bad_alloc &) { throw BuckleDevError("OpenCL: the host has no memory left"); }
}

// Programs of tet10_kg.cl; they stay for the process
cl_program kg_program(int corners, const char *vin, const char *real, const char *vout)
{
    static std::mutex mu;
    static std::map<std::string, cl_program> made;
    Gpu &g = gpu();
    const std::string opts = std::string("-cl-std=CL1.2 -DNPE=") + std::to_string(corners) + " -DVIN=" + vin + " -DREAL=" + real + " -DVOUT=" + vout;
    std::lock_guard<std::mutex> lk(mu);
    cl_program &p = made[opts];
    if (!p) p = g.build(Gpu::source("tet10_kg.cl"), opts, g.cache);
    return p;
}

void put_arg(cl_kernel k, cl_uint i, cl_mem m) { ck(clSetKernelArg(k, i, sizeof m, &m), "clSetKernelArg"); }
void put_arg(cl_kernel k, cl_uint i, const Buf &b) { put_arg(k, i, b.m); }
void put_arg(cl_kernel k, cl_uint i, const Local &l) { ck(clSetKernelArg(k, i, l.bytes, nullptr), "clSetKernelArg"); }
void put_arg(cl_kernel k, cl_uint i, int v) { ck(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg"); }
void put_arg(cl_kernel k, cl_uint i, double v) { ck(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg"); }
template <class... A> void launch(const Ker &k, size_t items, const A &...a)
{
    if (!items) return;
    cl_uint i = 0;
    (put_arg(k.k, i++, a), ...);
    const size_t loc = WG, glo = (items + WG - 1) / WG * WG;
    ck(clEnqueueNDRangeKernel(gpu().q, k.k, 1, nullptr, &glo, &loc, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
}
} // namespace

// ---------------------------------------------------------------------------------------------------- K_G
struct OclKg::Impl {
    int N = 0, corners = 10, n_clu = 0, Nu = 0, most = 1, n_rows = 0;
    bool fast = false;
    size_t num = 8, total = 0;
    Buf un, lc, M, uptr, lptr, list, part, cptr, copy, held, bnode, bptr, bcol, bval;
    Ker elems, nodes, add, elems32, add32; // ..32: V in float32

    template <class T> void load(Buf &b, std::vector<T> v)
    {
        if (v.size() * sizeof(T) < 64) v.resize(64 / sizeof(T));
        cl_int e = 0;
        b.bytes = v.size() * sizeof(T);
        b.m = clCreateBuffer(gpu().ctx, CL_MEM_READ_ONLY, b.bytes, nullptr, &e);
        ck(e, "clCreateBuffer");
        total += b.bytes;
        ck(clEnqueueWriteBuffer(gpu().q, b.m, CL_TRUE, 0, b.bytes, v.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }
    void load_real(Buf &b, const std::vector<double> &v)
    {
        if (fast) load(b, std::vector<float>(v.begin(), v.end()));
        else load(b, v);
    }

    void pack(const Mesh &ms)
    {
        const int E = ms.n_elems, C = corners, nm = C == 10 ? 24 : 6;
        std::vector<unsigned char> hd((size_t)N, 0);
        if (ms.fixed) for (size_t i = 0; i < 3 * (size_t)N; i++) if (ms.fixed[i]) hd[i / 3] |= (unsigned char)(1 << (i % 3));
        // Elements along a space-filling curve: 64 in a row share many nodes
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (size_t i = 0; i < 3 * (size_t)N; i++) { lo[i % 3] = std::min(lo[i % 3], ms.X[i]); hi[i % 3] = std::max(hi[i % 3], ms.X[i]); }
        const double size = std::max({1e-300, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        std::vector<std::pair<uint64_t, int>> key((size_t)E);
        const int own = E < 20000 ? 1 : 4;
        few(own, E, [&](int a, int b) {
            for (int e = a; e < b; e++) {
                uint64_t k = 0;
                for (int d = 0; d < 3; d++) {
                    double x = 0;
                    for (int c = 0; c < 4; c++) x += ms.X[3 * (size_t)ms.tets[(size_t)C * (size_t)e + (size_t)c] + (size_t)d];
                    const uint64_t i = (uint64_t)std::min(1048575.0, std::max(0.0, (0.25 * x - lo[d]) / size * 1048575.0));
                    for (int s = 0; s < 20; s++) k |= (i >> s & 1) << (3 * s + d);
                }
                key[(size_t)e] = {k, e};
            }
            std::sort(key.begin() + a, key.begin() + b);
        });
        for (int t = 1; t < own; t++)
            std::inplace_merge(key.begin(), key.begin() + (int)((long long)E * t / own), key.begin() + (int)((long long)E * (t + 1) / own));
        n_clu = (E + WG - 1) / WG;
        const size_t P = (size_t)C * WG; // places of a cluster
        std::vector<unsigned short> lc_(P * (size_t)n_clu, 0xffff), li(P * (size_t)n_clu);
        std::vector<double> Me((size_t)nm * WG * (size_t)n_clu, 0.0);
        std::vector<int> nodes_(P * (size_t)n_clu), from(P * (size_t)n_clu), up_((size_t)n_clu + 1, 0), cnt((size_t)n_clu + 1, 0);
        few(own, n_clu, [&](int a, int b) {
            std::vector<std::pair<int, int>> v;
            for (int c = a; c < b; c++) {
                v.clear();
                for (int l = 0; l < WG && c * WG + l < E; l++) {
                    const int e = key[(size_t)(c * WG + l)].second;
                    for (int k = 0; k < C; k++) v.push_back({ms.tets[(size_t)C * (size_t)e + (size_t)k], 16 * l + k});
                    for (int k = 0; k < nm; k++) Me[((size_t)c * (size_t)nm + (size_t)k) * WG + (size_t)l] = ms.M[(size_t)nm * (size_t)e + (size_t)k];
                }
                std::sort(v.begin(), v.end());
                const size_t at = P * (size_t)c;
                int u = -1;
                for (size_t i = 0; i < v.size(); i++) {
                    if (!i || v[i].first != v[i - 1].first) { nodes_[at + (size_t)++u] = v[i].first; from[at + (size_t)u] = (int)i; }
                    li[at + i] = (unsigned short)v[i].second;
                    lc_[at + (size_t)(64 * (v[i].second & 15) + (v[i].second >> 4))] = (unsigned short)u;
                }
                up_[(size_t)c + 1] = u + 1;
                cnt[(size_t)c + 1] = (int)v.size();
            }
        });
        for (int c = 0; c < n_clu; c++) { most = std::max(most, up_[(size_t)c + 1]); up_[(size_t)c + 1] += up_[(size_t)c]; cnt[(size_t)c + 1] += cnt[(size_t)c]; }
        Nu = up_[(size_t)n_clu];
        std::vector<int> u((size_t)Nu), lp((size_t)Nu + 1), cp((size_t)N + 1, 0), cy((size_t)Nu);
        std::vector<unsigned short> ls((size_t)cnt[(size_t)n_clu]);
        for (int c = 0; c < n_clu; c++) {
            const size_t at = P * (size_t)c;
            for (int i = up_[(size_t)c]; i < up_[(size_t)c + 1]; i++) {
                const size_t k = at + (size_t)(i - up_[(size_t)c]);
                u[(size_t)i] = nodes_[k];
                lp[(size_t)i] = cnt[(size_t)c] + from[k];
                cp[(size_t)nodes_[k] + 1]++;
            }
            std::copy_n(li.data() + at, cnt[(size_t)c + 1] - cnt[(size_t)c], ls.begin() + cnt[(size_t)c]);
        }
        lp[(size_t)Nu] = cnt[(size_t)n_clu];
        for (int i = 0; i < N; i++) cp[(size_t)i + 1] += cp[(size_t)i];
        std::vector<int> f(cp.begin(), cp.end() - 1);
        for (int k = 0; k < Nu; k++) cy[(size_t)f[(size_t)u[(size_t)k]]++] = k;
        load(held, std::move(hd)); load(un, std::move(u)); load(lc, std::move(lc_)); load(uptr, std::move(up_)); load(lptr, std::move(lp));
        load(list, std::move(ls)); load(cptr, std::move(cp)); load(copy, std::move(cy)); load_real(M, Me);
    }

    // The 3 x 3 blocks of a pressure: a cross product on the faces, and full ones along its free edges
    void pack_pressure(const PressureTerm &t)
    {
        std::map<std::pair<int, int>, std::array<double, 9>> at;
        for (size_t r = 0; r < t.node.size(); r++)
            for (int k = t.row[r]; k < t.row[r + 1]; k++) {
                const float *v = &t.v[3 * (size_t)k];
                std::array<double, 9> &b = at[{t.node[r], t.col[(size_t)k]}];
                b[1] -= v[2]; b[2] += v[1]; b[3] += v[2]; b[5] -= v[0]; b[6] -= v[1]; b[7] += v[0];
            }
        FreeEdges one;
        one.edge.resize(1);
        for (const FreeEdges::Edge &e : t.edges.edge) {
            one.edge[0] = e;
            for (int a = 0; a < 3; a++) one.edge[0].nd[a] = a;
            for (int j = 0; j < 9; j++) {
                double x[9] = {}, y[9] = {};
                x[j] = 1.0;
                one.add(x, y, 1.0);
                for (int i = 0; i < 9; i++) if (y[i] != 0.0) at[{e.nd[i / 3], e.nd[j / 3]}][(size_t)(3 * (i % 3) + j % 3)] += y[i];
            }
        }
        std::vector<int> node, ptr, col;
        std::vector<double> val;
        for (const auto &b : at) {
            if (node.empty() || node.back() != b.first.first) { node.push_back(b.first.first); ptr.push_back((int)col.size()); }
            col.push_back(b.first.second);
            val.insert(val.end(), b.second.begin(), b.second.end());
        }
        n_rows = (int)node.size();
        ptr.push_back((int)col.size());
        if (!n_rows) return;
        load(bnode, std::move(node)); load(bptr, std::move(ptr)); load(bcol, std::move(col)); load_real(bval, val);
    }

    Impl(const Mesh &ms, bool fast_) : N(ms.n_nodes), corners(ms.corners), fast(fast_), num(fast_ ? 4 : 8)
    {
        if (N <= 0 || ms.n_elems <= 0 || (corners != 10 && corners != 4)) throw ModalDevError("OpenCL: no mesh for K_G");
        gpu();
        pack(ms);
        if (ms.pressure) pack_pressure(*ms.pressure);
        cl_ulong loc = 0;
        clGetDeviceInfo(gpu().dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof loc, &loc, nullptr);
        if (loc < num * (3 * (size_t)corners * WG + 3 * (size_t)most)) throw ModalDevError("OpenCL: the device has too little local memory for K_G");
        const char *real = fast ? "float" : "double";
        const cl_program a = kg_program(corners, "double", real, real);
        elems.make(a, "kg_elems"); nodes.make(a, "kg_nodes"); add.make(a, "blocks_add");
        if (fast) {
            const cl_program b = kg_program(corners, "float", real, real);
            elems32.make(b, "kg_elems"); add32.make(b, "blocks_add");
        }
        cl_int e = 0;
        part.bytes = 3 * num * (size_t)KG_COLS * (size_t)Nu;
        part.m = clCreateBuffer(gpu().ctx, CL_MEM_READ_WRITE, part.bytes, nullptr, &e);
        ck(e, "clCreateBuffer");
        total += part.bytes;
    }

    void apply(cl_mem V, bool v32, cl_mem Y, int ld, int c0, int nc, double factor)
    {
        if (v32 && !fast) throw ModalDevError("OpenCL: K_G in float64 takes no float32 vectors");
        const Local fl{num * 3 * (size_t)corners * WG}, lv{num * 3 * (size_t)most};
        for (const int end = c0 + nc; c0 < end; c0 += KG_COLS) {
            const int w = std::min(KG_COLS, end - c0);
            launch(v32 ? elems32 : elems, (size_t)n_clu * WG, V, un, lc, M, uptr, lptr, list, part, Nu, ld, c0, w, fl, lv);
            launch(nodes, (size_t)N * (size_t)w, part, cptr, copy, held, Y, N, Nu, ld, c0, w, factor);
            if (n_rows) launch(v32 ? add32 : add, (size_t)n_rows * (size_t)w, V, bnode, bptr, bcol, bval, held, Y, n_rows, ld, c0, w, factor);
        }
    }
};

OclKg::OclKg(const Mesh &mesh, bool fast) { guarded([&] { p.reset(new Impl(mesh, fast)); }); }
OclKg::~OclKg() { if (p) clFinish(gpu_place().q); }
int OclKg::rows() const { return 3 * p->N; }
size_t OclKg::bytes() const { return p->total; }
void OclKg::apply(void *V, bool v32, void *Y, int ld, int c0, int nc, double factor) const { guarded([&] { p->apply((cl_mem)V, v32, (cl_mem)Y, ld, c0, nc, factor); }); }
void OclKg::apply_host(int nv, const Vec *X, Vec *Y, double factor) const
{
    guarded([&] {
        const size_t n = (size_t)rows(), all = n * (size_t)nv;
        if (nv <= 0) return;
        std::vector<double> v(all);
        for (int c = 0; c < nv; c++) for (size_t i = 0; i < n; i++) v[i * (size_t)nv + (size_t)c] = X[c][i];
        Buf in, out;
        cl_int e = 0;
        in.m = clCreateBuffer(gpu().ctx, CL_MEM_READ_ONLY, 8 * all, nullptr, &e);
        ck(e, "clCreateBuffer");
        out.m = clCreateBuffer(gpu().ctx, CL_MEM_READ_WRITE, p->num * all, nullptr, &e);
        ck(e, "clCreateBuffer");
        ck(clEnqueueWriteBuffer(gpu().q, in.m, CL_TRUE, 0, 8 * all, v.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer");
        p->apply(in.m, false, out.m, nv, 0, nv, factor);
        ck(clEnqueueReadBuffer(gpu().q, out.m, CL_TRUE, 0, p->num * all, v.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer");
        const float *f = (const float *)v.data();
        for (int c = 0; c < nv; c++) {
            if (Y[c].size() != n) Y[c].resize(n);
            for (size_t i = 0; i < n; i++) { const size_t k = i * (size_t)nv + (size_t)c; Y[c][i] = p->fast ? (double)f[k] : v[k]; }
        }
    });
}

// ---------------------------------------------------------------------------------------------------- the modes
namespace {
typedef Eigen::MatrixXd Mat;

// The blocks of the modal solver, with G x in the place of M x. Block iteration (LOBPCG) with K as the inner product: in each step W, the
// preconditioned residuals of the modes still open, joins X and P, and the best of all three is taken. The products and the vectors are
// float32 or float64 (`fast`); X and every sum are float64, and so are the small matrices, which stay on the host.
struct OclPencil final : OclModal {
    std::unique_ptr<OclKg> kg;
    const BuckleDevRows &rows;
    double dir = 1.0;
    Buf dof, slot, rigid; // rows: where they are, their sums on the way, the rigid motions as a block
    Ker get64, get32, add64, add32;
    int n_dof = 0;
    double t_km = 0, t_kg = 0, t_pre = 0, t_dense = 0, t_host = 0, t_last = 0;

    void lap(double &t) { if (!timed) return; finish(); const double now = now_s(); t += now - t_last; t_last = now; }

    OclPencil(const ModalFineOp &f, int cols, bool fast_, bool verbose_, const BuckleDevRows &r)
        : OclModal(f, cols, fast_, verbose_), rows(r) {}

    void open_kg(const OclKg::Mesh &mesh) { kg.reset(new OclKg(mesh, fast)); }

    void open_rows()
    {
        if (rows.kind == BuckleDevRows::None) return;
        const cl_program a = kg_program(10, "double", fast ? "float" : "double", fast ? "float" : "double");
        get64.make(a, "rows_get"); add64.make(a, "rows_add");
        if (fast) { const cl_program b = kg_program(10, "float", "float", "float"); get32.make(b, "rows_get"); add32.make(b, "rows_add"); }
        n_dof = (int)rows.dof.size();
        load(dof, rows.dof);
        alloc(slot, 8 * (size_t)n_dof * (size_t)ld);
        if (rows.kind != BuckleDevRows::Rigid) return;
        if (ld < 8) throw ModalDevError("OpenCL: the blocks are too narrow for the rigid motions");
        std::vector<double> b((size_t)n * (size_t)ld, 0.0);
        for (int c = 0; c < 6; c++) for (int i = 0; i < n; i++) b[(size_t)i * (size_t)ld + (size_t)c] = rows.B[(size_t)c][(size_t)i];
        if (fast) load(rigid, std::vector<float>(b.begin(), b.end()));
        else load(rigid, std::move(b));
    }
    void fetch_rows(const Buf &b, bool f32, int k, std::vector<double> &S)
    {
        S.assign((size_t)n_dof * (size_t)k, 0.0);
        run(f32 ? get32 : get64, S.size(), b, dof, slot, n_dof, ld, k);
        read(slot, S.data(), 8 * S.size());
    }
    void add_rows(const Buf &b, bool f32, int k, const std::vector<double> &D)
    {
        write(slot, D.data(), 8 * D.size());
        run(f32 ? add32 : add64, D.size(), b, dof, slot, n_dof, ld, k);
    }
    // b meets the conditions (dual: as a force)
    void project(Block b, bool dual)
    {
        const int k = nx[b];
        if (rows.kind == BuckleDevRows::None || !k) return;
        const bool f32 = fast && b != X;
        std::vector<double> S;
        if (rows.kind == BuckleDevRows::Ortho) {
            fetch_rows(bl[b], f32, k, S);
            rows.ortho(k, S.data());
            add_rows(bl[b], f32, k, S);
        } else if (dual) {
            std::vector<int> tl;
            for (int i = 0; i < 6; i += 4) for (int j = 0; j < k; j += 4) { tl.push_back(i); tl.push_back(j); }
            const int nt = (int)tl.size() / 2;
            write(tiles, tl.data(), 4 * tl.size());
            run(k_gram, (size_t)ns * (size_t)nt, rigid, bl[b], tiles, part, n, ld, strip, nt, 0, ns * nt);
            run(k_reduce, 16 * (size_t)nt, part, red, 16 * nt, ns, 0);
            std::vector<double> v(16 * (size_t)nt), y(6 * (size_t)k, 0.0);
            read(red, v.data(), 8 * v.size());
            for (int q = 0; q < nt; q++)
                for (int c = 0; c < 4; c++) for (int a = 0; a < 4; a++) {
                    const int i = tl[2 * (size_t)q] + a, j = tl[2 * (size_t)q + 1] + c;
                    if (i < 6 && j < k) y[(size_t)(i * k + j)] = v[16 * (size_t)q + (size_t)(4 * c + a)];
                }
            S.assign((size_t)n_dof * (size_t)k, 0.0);
            rows.dual(k, y.data(), S.data());
            add_rows(bl[b], f32, k, S);
        } else {
            fetch_rows(bl[b], f32, k, S);
            std::vector<double> y(6 * (size_t)k), co;
            rows.primal(k, S.data(), y.data());
            const int lc = up(k, 4);
            Mat c(6, k);
            for (int i = 0; i < 6; i++) for (int j = 0; j < k; j++) c(i, j) = -y[(size_t)(i * k + j)];
            lay(co, &c, 6, lc);
            coef(co1, co);
            run(k_lin, (size_t)n * (size_t)(lc / 4), bl[b], rigid, rigid, rigid, co1, n, ld, lc, 6, 0, 0, 1); // W only: its numbers are those of K
        }
    }

    // K = K v, M = G v
    void products(Block v)
    {
        apply_km(v);
        lap(t_km);
        kg->apply(bl[v].m, fast && v != X, bl[M].m, ld, 0, nx[v], dir);
        project(K, true);
        project(M, true);
        lap(t_kg);
    }
    // W = B^-1 (G - theta K)(:, act)
    void residuals(const std::vector<int> &act, const std::vector<double> &theta)
    {
        std::vector<double> nrm2;
        bl[K].swap(bl[M]);
        try { precond(act.data(), theta.data(), (int)act.size(), nrm2); }
        catch (...) { bl[K].swap(bl[M]); throw; }
        bl[K].swap(bl[M]);
        project(W, false);
        lap(t_pre);
    }
    void rotate(const Mat &Q) // X, K and M times Q; W is lost
    {
        const int m = nx[X], lc = up((int)Q.cols(), 4);
        std::vector<double> co;
        lay(co, &Q, m, lc);
        coef(co1, co);
        if (fast) {
            write(co2, co.data(), 8 * co.size());
            run(k_linx, (size_t)n * (size_t)(lc / 4), xn, bl[X], bl[X], bl[X], co2, n, ld, lc, m, 0, 0, 0);
            bl[X].swap(xn);
            nx[X] = (int)Q.cols();
            new_x();
        }
        for (Block b : {X, K, M}) {
            if (fast && b == X) continue;
            run(k_lin, (size_t)n * (size_t)(lc / 4), bl[W], bl[b], bl[b], bl[b], co1, n, ld, lc, m, 0, 0, 0);
            bl[b].swap(bl[W]);
            nx[b] = (int)Q.cols();
        }
        nx[W] = 0;
    }

    // Q'K Q = 1 and Q'G Q diagonal, the largest first, at most `want` columns. Directions below `drop` of the largest are left out.
    static bool ritz(const Mat &Sk, const Mat &Sg, double drop, int want, Mat &Q, Eigen::VectorXd &th)
    {
        const int d = (int)Sk.rows();
        Eigen::VectorXd s(d);
        for (int i = 0; i < d; i++) s(i) = Sk(i, i) > 0.0 ? 1.0 / std::sqrt(Sk(i, i)) : 0.0;
        const Mat A = s.asDiagonal() * (0.5 * (Sk + Sk.transpose())) * s.asDiagonal();
        Eigen::SelfAdjointEigenSolver<Mat> es(A);
        if (es.info() != Eigen::Success) return false;
        const double top = es.eigenvalues()(d - 1);
        if (!(top > 0.0)) return false;
        int k0 = 0;
        while (k0 < d && !(es.eigenvalues()(k0) > drop * top)) k0++;
        const Mat T = s.asDiagonal() * es.eigenvectors().rightCols(d - k0) * es.eigenvalues().tail(d - k0).cwiseSqrt().cwiseInverse().asDiagonal();
        Mat H = T.transpose() * (0.5 * (Sg + Sg.transpose())) * T;
        es.compute(0.5 * (H + H.transpose()));
        if (es.info() != Eigen::Success) return false;
        const int r = std::min(want, d - k0);
        Q.resize(d, r);
        th.resize(r);
        for (int j = 0; j < r; j++) { Q.col(j) = T * es.eigenvectors().col(d - k0 - 1 - j); th(j) = es.eigenvalues()(d - k0 - 1 - j); }
        return Q.allFinite() && th.allFinite();
    }

    BuckleDevOut iterate(double dir_, int nev, const std::vector<Vec> &X0, double tol, int limit, double floor, const char *tag)
    {
        dir = dir_;
        t_last = now_s();
        BuckleDevOut out;
        const double drop = fast ? 1e-7 : 1e-13;
        int m = std::min((int)X0.size(), ld);
        if (m < nev) throw ModalDevError("OpenCL: too few start vectors");
        {
            AlignedMat A(n, m);
            par(n, [&](int lo, int hi) { for (int c = 0; c < m; c++) std::copy(X0[(size_t)c].begin() + lo, X0[(size_t)c].begin() + hi, A.col_ptr(c) + lo); });
            put(X, A);
            new_x();
        }
        set_cols(P, 0); set_cols(W, 0);
        std::vector<Mat> g;
        Mat Q;
        Eigen::VectorXd th;
        products(X);
        grams({{X, K, true}, {X, M, true}}, g);
        if (!ritz(g[0], g[1], fast ? 1e-10 : 1e-13, m, Q, th)) throw ModalDevError("OpenCL: the start vectors are no good");
        if ((int)Q.cols() < nev) throw ModalDevError("OpenCL: the start vectors depend on each other");
        rotate(Q);
        m = nx[X];
        Mat Xk = Mat::Identity(m, m), Xg = th.asDiagonal(), PXk, PXg, PPk, PPg;
        lap(t_dense);

        std::vector<double> theta((size_t)m), eta((size_t)m, 1e300);
        std::vector<std::vector<double>> was;
        std::vector<char> locked((size_t)m, 0);
        double best = 1e300;
        int best_it = 0, best_locks = 0, it = 0;
        for (;; it++) {
            if (it > 0) {
                if (it % 20 == 0 && nx[P] > 0) { // the matrices of P were carried along
                    products(P);
                    grams({{P, K, true}, {P, M, true}}, g);
                    PPk = g[0]; PPg = g[1];
                }
                products(X);
                if (nx[P] > 0) { grams({{X, K, true}, {X, M, true}, {P, K, false}, {P, M, false}}, g); PXk = g[2]; PXg = g[3]; }
                else grams({{X, K, true}, {X, M, true}}, g);
                Xk = g[0]; Xg = g[1];
                lap(t_dense);
            }
            for (int j = 0; j < m; j++) theta[(size_t)j] = Xg(j, j) / Xk(j, j);
            was.push_back(theta);
            std::vector<int> act;
            for (int j = 0; j < m; j++) if (!locked[(size_t)j]) act.push_back(j);
            residuals(act, theta);
            grams({{W, K, false}, {W, M, false}}, g);
            const Mat WXk = g[0], WXg = g[1];
            lap(t_dense);
            for (size_t i = 0; i < act.size(); i++) {
                const int j = act[i];
                const double t = theta[(size_t)j], e = WXg((Eigen::Index)i, j) - t * WXk((Eigen::Index)i, j);
                if (!std::isfinite(e)) throw ModalDevError("OpenCL: the iteration broke down");
                eta[(size_t)j] = std::sqrt(std::fabs(e)) / std::max(std::fabs(t), 1e-30);
                // r' M r < 0 beyond the rounding: as 0 it would lock a mode that is far off
                if (e < 0.0 && eta[(size_t)j] > tol) throw ModalDevError("OpenCL: the smoother is not positive definite");
            }
            // As run_lobpcg(): a mode that stays below the floor even with its error is not wanted
            const auto below = [&](int j) {
                if (!(floor > 0.0) || it < 4) return false;
                const double t = theta[(size_t)j], moved = std::fabs(t - was[(size_t)it - 4][(size_t)j]);
                return t + std::max(3.0 * eta[(size_t)j] * std::max(std::fabs(t), 1e-30), 10.0 * moved) < floor;
            };
            bool all = true;
            double worst = 0.0;
            int locks = 0;
            for (int j = 0; j < m; j++) {
                if (eta[(size_t)j] <= 0.25 * tol) locked[(size_t)j] = 1;
                locks += j < nev && eta[(size_t)j] <= tol;
                if (j >= nev || below(j)) continue;
                worst = std::max(worst, eta[(size_t)j]);
                all = all && eta[(size_t)j] <= tol;
            }
            if (verbose) std::fprintf(stderr, "  [%s] it=%2d open=%d/%d max_eta=%.2e th0=%.6e th%d=%.6e\n", tag, it, (int)act.size(), m, worst, theta[0], nev - 1, theta[(size_t)nev - 1]);
            if (all || it >= limit) { out.stalled = !all; break; }
            if (locks > best_locks || worst < 0.5 * best) { best = std::min(best, worst); best_locks = std::max(best_locks, locks); best_it = it; }
            else if (it - best_it >= (fast ? 15 : 60)) { out.stalled = true; break; }

            // W: only the open ones, across X, each about as long as the others
            std::vector<double> nrm2, sc;
            std::vector<int> src;
            w_add_x(-WXk.transpose(), nrm2);
            for (size_t i = 0; i < act.size(); i++)
                if (!locked[(size_t)act[i]] && nrm2[i] > 0.0 && std::isfinite(nrm2[i])) { src.push_back((int)i); sc.push_back(1.0 / std::sqrt(nrm2[i])); }
            if (src.empty()) { out.stalled = !all; break; }
            compact_w(src, sc);
            lap(t_dense);
            products(W);
            const int w = nx[W], p = nx[P], d = m + w + p;
            std::vector<int> pc((size_t)p);
            for (int i = 0; i < p; i++) pc[(size_t)i] = i;
            Mat A, Ck, Cg;
            w_gram(pc.data(), p, A, Ck, Cg);
            lap(t_dense);
            Mat Sk = Mat::Zero(d, d), Sg = Mat::Zero(d, d);
            Sk.topLeftCorner(m, m) = Xk; Sg.topLeftCorner(m, m) = Xg;
            Sk.block(0, m, m, w) = A.topLeftCorner(m, w); Sg.block(0, m, m, w) = A.topRightCorner(m, w);
            Sk.block(m, m, w, w) = Ck; Sg.block(m, m, w, w) = Cg;
            if (p) {
                Sk.block(0, m + w, m, p) = PXk.transpose(); Sg.block(0, m + w, m, p) = PXg.transpose();
                Sk.block(m, m + w, w, p) = A.bottomLeftCorner(p, w).transpose(); Sg.block(m, m + w, w, p) = A.bottomRightCorner(p, w).transpose();
                Sk.block(m + w, m + w, p, p) = PPk; Sg.block(m + w, m + w, p, p) = PPg;
            }
            Sk = Mat(Sk.selfadjointView<Eigen::Upper>()); Sg = Mat(Sg.selfadjointView<Eigen::Upper>());
            if (!ritz(Sk, Sg, drop, m, Q, th) || (int)Q.cols() < m) throw ModalDevError("OpenCL: the iteration broke down");
            // The next P (Hetmaniuk, Lehoucq 2006): what W and P gave to the modes still open, across the new X, with length 1
            Mat Z(d, (Eigen::Index)src.size());
            for (size_t i = 0; i < src.size(); i++) Z.col((Eigen::Index)i) = Q.col(act[(size_t)src[i]]);
            Z.topRows(m).setZero();
            for (int turn = 0; turn < 2; turn++) Z -= Q * (Q.transpose() * (Sk * Z)).eval();
            Mat T;
            Eigen::VectorXd none;
            const Mat Zk = Z.transpose() * Sk * Z;
            int np = 0;
            if (Zk.diagonal().maxCoeff() > 0.0 && ritz(Zk, Z.transpose() * Sg * Z, fast ? 1e-6 : 1e-10, (int)Z.cols(), T, none)) { Z = (Z * T).eval(); np = (int)Z.cols(); }
            if (np) { PPk = Z.transpose() * Sk * Z; PPg = Z.transpose() * Sg * Z; }
            const Mat Xw = Q.middleRows(m, w), Xp = Q.bottomRows(p), Zx = np ? Mat(Z.topRows(m)) : Mat(), Zw = np ? Mat(Z.middleRows(m, w)) : Mat(), Zp = np ? Mat(Z.bottomRows(p)) : Mat();
            lap(t_host);
            update(Q.topRows(m), &Xw, np ? &Zw : nullptr, p ? &Xp : nullptr, np && p ? &Zp : nullptr, np ? &Zx : nullptr, pc.data(), p, np, nullptr, nullptr);
            lap(t_dense);
        }
        out.iters = it;
        AlignedMat R;
        get(X, R);
        std::vector<int> order((size_t)m);
        for (int j = 0; j < m; j++) order[(size_t)j] = j;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return theta[(size_t)a] > theta[(size_t)b]; });
        for (int j : order) {
            Vec v((size_t)n + 1, 0.0);
            v.resize((size_t)n);
            std::copy(R.col_ptr(j), R.col_ptr(j) + n, v.begin());
            out.X.push_back(std::move(v));
            out.theta.push_back(theta[(size_t)j]);
            out.res.push_back(eta[(size_t)j]);
        }
        if (timed)
            std::fprintf(stderr, "bprof[%s gpu]: n=%d it=%d m=%d | K=%.1f G=%.1f pre=%.1f blocks=%.1f host=%.1f ms\n", tag, n, it, m, 1e3 * t_km, 1e3 * t_kg, 1e3 * t_pre, 1e3 * t_dense, 1e3 * t_host);
        return out;
    }
};

// The parts of the modal solver that the device leans on, for K alone
struct BuckleOcl final : BuckleDev {
    std::vector<char> fixed;
    BuckleDevRows rows;
    TieElim tie;
    LinearSprings spr;
    EqProj eq; // stays empty: `rows` holds the conditions
    std::unique_ptr<ModalFineOp> fine;
    CoarseModalData cm;
    std::unique_ptr<ModalPrecond> pre;
    std::unique_ptr<OclPencil> dev; // goes first

    explicit BuckleOcl(const BuckleDevIn &in) : fixed(in.fixed), rows(in.rows)
    {
        const Model &m = in.m;
        const bool prof = env_num("FS_BUCKLE_PROF", 0.0) != 0.0;
        double t = now_s();
        auto lap = [&](const char *what) { if (prof) { const double now = now_s(); std::fprintf(stderr, "bprof[gpu setup]: %s %.1f ms\n", what, 1e3 * (now - t)); t = now; } };
        tie.build(m, fixed);
        spr.build(m);
        fine.reset(new ModalFineOp(m, fixed, tie, spr, eq));
        lap("elements");
        if (tie.active || spr.active || m.has_transform || m.has_aniso || m.has_law || !fine->fast_direct || fine->linked || fine->n != 3 * m.n_nodes)
            throw ModalDevError("OpenCL: no kernels for this kind of part");
        OclKg::Mesh ms;
        ms.n_nodes = m.n_nodes; ms.n_elems = m.n_elems;
        ms.tets = m.tets.data(); ms.X = m.X.data(); ms.M = in.M_elem.data(); ms.fixed = fixed.data(); ms.pressure = in.pressure;
        const bool fast = in.tol >= env_num("FS_BUCKLE_F32_TOL", 1e-6);
        const int cols = std::max(in.cols, rows.kind == BuckleDevRows::Rigid ? 8 : 1);
        dev.reset(new OclPencil(*fine, cols, fast, in.verbose, rows));
        lap("modal gpu async");
        cm.build(m, fixed, tie, spr);
        pre.reset(new ModalPrecond(*fine, cm, eq));
        const int nc = cm.Kc.n;
        pre->chol.helper = modal_dev_chol;
        if (nc > 100000) pre->chol.most = env_num("FS_MODAL_CHOL_OPS", 4e6) * nc;
        if (rows.kind == BuckleDevRows::Rigid) // no support: a little of the diagonal holds the rigid motions, which the projection takes out
            for (int i = 0; i < nc; i++) for (int k = cm.Kc.ptr[(size_t)i]; k < cm.Kc.ptr[(size_t)i + 1]; k++) if (cm.Kc.col[(size_t)k] == i) cm.Kc.val[(size_t)k] *= 1.0 + 1e-6;
        lap("coarse matrix");
        pre->use_chol = pre->chol.factor(cm.Kc);
        if (!pre->use_chol) {
            if (!pre->chol.too_big) throw ModalDevError("OpenCL: the coarse stiffness has no factor");
            pre->amg.reset(new OrderedAmg(cm.Kc, cm.co.mc, false));
        }
        lap(pre->use_chol ? "coarse factor" : "coarse multigrid");
        if (pre->use_chol) dev->factor(cm, &pre->chol);
        fine->set_sigma(0.0);
        pre->init_smoother(0.0, true);
        pre->setup_eq_schur();
        cm.Kc = Csr();
        cm.Mc = Csr();
        pre->drop_scalar();
        if (pre->linked || pre->face.on || !pre->lanes_on() || !cm.is_direct_transfer()) throw ModalDevError("OpenCL: no kernels for the smoother of this part");
        lap("smoother");
        dev->prepare(cm, *pre);
        dev->ready();
        dev->open_kg(ms);
        dev->open_rows();
        dev->finish();
        lap("device");
    }
    BuckleDevOut solve(double dir, int nev, const std::vector<Vec> &X0, double tol, int limit, double floor, const char *tag) override
    {
        return guarded([&] { return dev->iterate(dir, nev, X0, tol, limit, floor, tag); });
    }
    std::string name() const override { return dev->name() + (dev->fast ? ", float32 steps" : ", float64"); }
};

std::unique_ptr<BuckleDev> make_buckle(const BuckleDevIn &in)
{
    return guarded([&] { return std::unique_ptr<BuckleDev>(new BuckleOcl(in)); });
}

// ---------------------------------------------------------------------------------------------------- the load before them
std::unique_ptr<Pmg> make_pmg(const MfOp &A, bool singular, double tol)
{
    const OclShared s = ocl_shared ? ocl_shared() : OclShared();
    if (!s.queue) return nullptr;
    ocl_need();
    return std::unique_ptr<Pmg>(new OclPmg(A, singular, nullptr, 0, tol));
}
bool device_cg(const MfOp &A, const Pmg &M, const Vec &b, Vec &x, double tol, int maxiter, bool verbose, CgResult &res)
{
    // ocl_cg() starts from zero. From an x that an earlier call left: solve for what is missing, K d = b - K x
    Vec y, r;
    double part = 1.0; // of |b|, what is missing
    if (const double bn = blas::norm(b); x.size() == b.size() && bn > 0.0 && blas::norm(x) > 0.0) {
        A.apply(x, r);
        for (size_t i = 0; i < r.size(); i++) r[i] = b[i] - r[i];
        for (int i : A.fix_dofs) r[(size_t)i] = 0.0;
        part = blas::norm(r) / bn;
        if (!(part < 1.0)) { r.clear(); part = 1.0; } // no better than zero
        else if (part <= tol) { res = CgResult(); res.rel_res = part; res.converged = true; return true; }
    }
    if (!ocl_cg(A, M, r.empty() ? b : r, y, tol / part, maxiter, 0.0, 0, verbose, res)) return false;
    if (!r.empty()) {
        if (verbose) std::fprintf(stderr, "  ocl cg64: went on from rel res %.3e\n", part);
        for (size_t i = 0; i < y.size(); i++) y[i] += x[i];
        res.rel_res *= part;
        if (res.seen >= 0.0) res.seen *= part;
    }
    x.swap(y);
    return true;
}
const bool hooked = (buckle_dev_maker = &make_buckle, buckle_dev_pmg = &make_pmg, buckle_dev_cg = &device_cg, true);
} // namespace
#else
struct OclKg::Impl {};
OclKg::OclKg(const Mesh &, bool) { throw BuckleDevError("OpenCL: built without AVX"); }
OclKg::~OclKg() {}
int OclKg::rows() const { return 0; }
size_t OclKg::bytes() const { return 0; }
void OclKg::apply(void *, bool, void *, int, int, int, double) const {}
void OclKg::apply_host(int, const Vec *, Vec *, double) const {}
#endif
