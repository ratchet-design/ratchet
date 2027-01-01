// Model: constraints as u = T q, loads, equations, rigid body modes, assembly on q (tet10 and the tet4 Galerkin
// operator of the p-multigrid), the tet4 space, ccx's nodal stress rule.
#include "fastsolve.hpp"
#include "nodemat.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <omp.h>
#include <Eigen/Dense>
#include "simd.hpp"
#include <set>
#include <unordered_map>

#include "tet10_kernel.h"
#ifdef FS_HAS_NONLINEAR
#include "elastic.hpp"
#include "nl_contact.hpp"
#include "nl_surface.hpp"
#endif

namespace fs {

static const int FACE[4][6] = {{0, 1, 2, 4, 5, 6}, {0, 3, 1, 7, 8, 4}, {1, 3, 2, 8, 9, 5}, {2, 3, 0, 9, 7, 6}}; // the nodes of a tet10 face; (x1 - x0) x (x2 - x0) points inward

void Csr::apply(const Vec &x, Vec &y) const
{
    y.resize(n);
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int k = ptr[i]; k < ptr[i + 1]; k++) s += val[k] * x[col[k]];
        y[i] = s;
    }
}

int Model::n_free() const
{
    int c = 0;
    for (char f : fixed) c += !f;
    for (const Slip &t : slip) c -= (t.fix & 1) + (t.fix >> 1 & 1) + (t.fix >> 2 & 1);
    return c;
}

// a support on a node that a rigid body carries: hold_rigid_bodies has moved it to the reference nodes, or it is refused
static void held_by_body(const Deck &d, const char *card) { if (!d.rigid_held) fail(std::string(card) + " on a rigid body's own nodes is not handled"); }

// a load or an equation on such a node would be read in the axes of the model, not in those of the node
static void not_turned(const Deck &d, int64_t id, const char *card)
{
    if (std::find(d.rigid_turned.begin(), d.rigid_turned.end(), id) != d.rigid_turned.end()) fail(std::string(card) + " on a node of a rigid body with a *TRANSFORM is not handled");
}

// g(lo, hi) over 0 .. n: on the spinning team if there is one, else with OpenMP
template <class G> static void for_ranges(int n, const G &g)
{
    if (fsspin::threads() > 1 && n >= 2048) fsspin::prange(n, g);
    else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
        for (int k = 0; k < n; k++) g(k, k + 1);
    }
}

void Model::gather_bodies(Vec &F) const
{
    for (const Slave &s : slaves) {
        const double *f = &F[3 * (size_t)s.node], *r = s.r;
        double *a = &F[3 * (size_t)keep[(size_t)s.ref_q]], *t = &F[3 * (size_t)keep[(size_t)s.rot_q]];
        for (int i = 0; i < 3; i++) a[i] += f[i];
        t[0] += r[1] * f[2] - r[2] * f[1];
        t[1] += r[2] * f[0] - r[0] * f[2];
        t[2] += r[0] * f[1] - r[1] * f[0];
    }
    auto axis = [&](int q, double *a) {
        for (int i = 0; i < 3; i++) a[i] = has_transform ? node_Q[9 * (size_t)(q / 3) + 3 * (size_t)(q % 3) + (size_t)i] : (i == q % 3 ? 1.0 : 0.0);
        return &F[3 * (size_t)keep[(size_t)(q / 3)]];
    };
    for (const RowForce &r : row_forces) {
        double v = 0.0, a[3];
        for (const auto &t : r.from) { const double *f = axis(t.first, a); v += t.second * (a[0] * f[0] + a[1] * f[1] + a[2] * f[2]); }
        for (const auto &t : r.to) { double *f = axis(t.first, a); for (int i = 0; i < 3; i++) f[i] += t.second * v * a[i]; }
    }
}

// v.resize(n) of a large empty vector: all threads take the page faults first, the serial zero fill then finds the pages there
static void resize_pages(Vec &v, size_t n)
{
    if (v.capacity() < n && v.empty() && n > (size_t)1 << 20 && !omp_in_parallel()) {
        v.reserve(n);
        volatile char *p = (volatile char *)v.data();
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t b = 0; b < (std::ptrdiff_t)(8 * n); b += 4096) p[b] = 0;
    }
    v.resize(n);
}

void Model::expand(const Vec &q, Vec &u) const
{
    if (fsspin::threads() > 1) u.resize(3 * (size_t)n_nodes);
    else resize_pages(u, 3 * (size_t)n_nodes);
    Vec q_work;
    const double *qp = q.data();
    if (has_transform && !pilot_eq.empty()) {
        q_work = q;
        for (size_t i = pilot_eq.size(); i-- > 0;) {
            const PilotEq &pe = pilot_eq[i];
            double val = 0.0;
            for (const auto &t : pe.terms) val += t.second * q_work[(size_t)t.first];
            q_work[(size_t)pe.q_dof] = val;
        }
        qp = q_work.data();
    }
    double *up = u.data();
    if (slaves.empty() && nq_nodes == n_nodes && !has_transform) {
        auto gc = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            std::copy(qp + 3 * (size_t)lo, qp + 3 * (size_t)hi, up + 3 * (size_t)lo);
        };
        for_ranges(n_nodes, gc);
    } else if (!has_transform) {
    const int *qnp = qn.data(), *slof = slave_of.data();
    const Slave *slp = slaves.data();
    auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t k = lo; k < hi; k++) {
            const int qk = qnp[k];
            if (qk >= 0) {
                up[3 * (size_t)k]     = qp[3 * (size_t)qk];
                up[3 * (size_t)k + 1] = qp[3 * (size_t)qk + 1];
                up[3 * (size_t)k + 2] = qp[3 * (size_t)qk + 2];
            } else {
                const Slave &s = slp[slof[k]];
                const double *a = &qp[3 * (size_t)s.ref_q], *t = &qp[3 * (size_t)s.rot_q];
                up[3 * (size_t)k + 0] = a[0] + t[1] * s.r[2] - t[2] * s.r[1];
                up[3 * (size_t)k + 1] = a[1] + t[2] * s.r[0] - t[0] * s.r[2];
                up[3 * (size_t)k + 2] = a[2] + t[0] * s.r[1] - t[1] * s.r[0];
            }
        }
    };
    for_ranges(n_nodes, g);
    } else {
        const int *qnp = qn.data(), *slof = slave_of.data();
        const Slave *slp = slaves.data();
        const NodeAxes::Ptr Qp = node_Q.data();
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t k = lo; k < hi; k++) {
                const int qk = qnp[k];
                if (qk >= 0) {
                    q_to_u(Qp + 9 * (size_t)qk, qp + 3 * (size_t)qk, up + 3 * (size_t)k);
                } else {
                    const Slave &s = slp[slof[k]];
                    double a[3], t[3];
                    q_to_u(Qp + 9 * (size_t)s.ref_q, qp + 3 * (size_t)s.ref_q, a);
                    q_to_u(Qp + 9 * (size_t)s.rot_q, qp + 3 * (size_t)s.rot_q, t);
                    up[3 * (size_t)k + 0] = a[0] + t[1] * s.r[2] - t[2] * s.r[1];
                    up[3 * (size_t)k + 1] = a[1] + t[2] * s.r[0] - t[0] * s.r[2];
                    up[3 * (size_t)k + 2] = a[2] + t[0] * s.r[1] - t[1] * s.r[0];
                }
            }
        };
        for_ranges(n_nodes, g);
    }
    if (!has_transform && !pilot_eq.empty()) {
        const int *kp = keep.data();
        for (size_t i = pilot_eq.size(); i-- > 0;) {
            const PilotEq &pe = pilot_eq[i];
            double val = 0.0;
            for (const auto &t : pe.terms) {
                const int nd = kp[t.first / 3], cp = t.first % 3;
                val += t.second * up[3 * (size_t)nd + (size_t)cp];
            }
            const int pnd = kp[pe.q_dof / 3], pcp = pe.q_dof % 3;
            up[3 * (size_t)pnd + (size_t)pcp] = val;
        }
    }
}

void Model::restrict(const Vec &u, Vec &q) const
{
    const size_t nq_ = (size_t)nq();
    if (q.size() != nq_) q.resize(nq_);
    const double *up = u.data();
    double *qp = q.data();
    const int *qnp = qn.data();
    auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t k = lo; k < hi; k++) {
            const int qk = qnp[k];
            if (qk >= 0) {
                qp[3 * (size_t)qk]     = up[3 * (size_t)k];
                qp[3 * (size_t)qk + 1] = up[3 * (size_t)k + 1];
                qp[3 * (size_t)qk + 2] = up[3 * (size_t)k + 2];
            }
        }
    };
    for_ranges(n_nodes, g);
    if (!slaves.empty()) {
        for (int k = 0; k < n_nodes; k++) { // slaves: serial, they all add into a few rows
            if (qnp[k] >= 0) continue;
            const Slave &s = slaves[slave_of[k]];
            const double *f = &up[3 * (size_t)k];
            double *a = &qp[3 * (size_t)s.ref_q], *t = &qp[3 * (size_t)s.rot_q];
            a[0] += f[0]; a[1] += f[1]; a[2] += f[2];
            t[0] += s.r[1] * f[2] - s.r[2] * f[1]; // r x f
            t[1] += s.r[2] * f[0] - s.r[0] * f[2];
            t[2] += s.r[0] * f[1] - s.r[1] * f[0];
        }
    }
    if (has_transform) {
        const NodeAxes::Ptr Qp = node_Q.data();
        auto rot_q = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t p = lo; p < hi; p++) {
                double tmp[3];
                u_to_q(Qp + 9 * (size_t)p, qp + 3 * (size_t)p, tmp);
                qp[3 * (size_t)p + 0] = tmp[0];
                qp[3 * (size_t)p + 1] = tmp[1];
                qp[3 * (size_t)p + 2] = tmp[2];
            }
        };
        for_ranges(nq_nodes, rot_q);
    }
}

Vec Model::rigid_modes() const
{
    Vec B(6 * (size_t)nq(), 0.0);
#pragma omp parallel for schedule(static) if (nq_nodes > FS_PAR_MIN)
    for (int p = 0; p < nq_nodes; p++) {
        double *b = &B[18 * (size_t)p];
        double bg[18] = {0};
        if (is_rot[p]) { // the rotation node carries theta itself
            for (int i = 0; i < 3; i++) bg[6 * i + 3 + i] = 1;
        } else {
            const double *x = &X[3 * (size_t)keep[p]];
            for (int i = 0; i < 3; i++) {
                int j = (i + 1) % 3, k = (i + 2) % 3;
                bg[6 * i + i] = 1;
                bg[6 * j + 3 + i] = -x[k]; // u = e_i x X
                bg[6 * k + 3 + i] = x[j];
            }
        }
        if (has_transform) {
            const double *Qp = &node_Q[9 * (size_t)p];
            for (int c = 0; c < 6; c++) {
                const double g[3] = {bg[0 + c], bg[6 + c], bg[12 + c]};
                double ql[3];
                u_to_q(Qp, g, ql);
                b[0 + c] = ql[0]; b[6 + c] = ql[1]; b[12 + c] = ql[2];
            }
        } else {
            for (int z = 0; z < 18; z++) b[z] = bg[z];
        }
        for (int i = 0; i < 3; i++)
            if (fixed[3 * (size_t)p + i])
                for (int c = 0; c < 6; c++) b[6 * i + c] = 0;
    }
    return B;
}

static inline uint32_t spread3_10(uint32_t v) // 10 bits -> every third bit (30-bit Morton code)
{
    v &= 0x3ffu;
    v = (v | (v << 16)) & 0x030000ffu;
    v = (v | (v << 8))  & 0x0300f00fu;
    v = (v | (v << 4))  & 0x030c30c3u;
    v = (v | (v << 2))  & 0x09249249u;
    return v;
}

// *TEMPERATURE, FILE=: the last NDTEMP block of step bstep in a ccx .frd (as ccx's utempread), or block bstep of a
// fastsolve --write-t file (n_nodes doubles per thermal step in the deck's *NODE order, so the same *NODE list)
static void read_temperature_file(const Model &m, const std::string &path, int bstep, Vec &T)
{
    std::string ext = path.size() >= 4 ? path.substr(path.size() - 4) : std::string();
    for (auto &c : ext) c = (char)std::toupper((unsigned char)c);
    if (ext == ".FRD") {
        const std::vector<FrdStep> fr = read_frd(path);
        const FrdStep *pick = nullptr;
        for (const auto &st : fr)
            if (!st.temp_id.empty() && st.pstep == bstep) pick = &st;
        if (!pick) fail("*TEMPERATURE: " + path + " has no NDTEMP block for step " + std::to_string(bstep));
        const int64_t maxid = (int64_t)m.ix.size() - 1;
        for (size_t i = 0; i < pick->temp_id.size(); i++) {
            const int64_t id = pick->temp_id[i];
            if (id < 0 || id > maxid || m.ix[(size_t)id] < 0)
                fail("*TEMPERATURE: node " + std::to_string(id) + " of " + path + " does not exist in the deck");
            T[(size_t)m.ix[(size_t)id]] = pick->temp[i];
        }
        return;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) fail("*TEMPERATURE: cannot read " + path);
    const std::streamoff bytes = f.tellg();
    const std::streamoff blk = (std::streamoff)m.n_nodes * (std::streamoff)sizeof(double);
    if (bytes <= 0 || bytes % blk != 0)
        fail("*TEMPERATURE: " + path + " is not a .frd or a fastsolve --write-t file for " + std::to_string(m.n_nodes) + " nodes");
    const std::streamoff nblk = bytes / blk;
    if (bstep > nblk) fail("*TEMPERATURE: BSTEP=" + std::to_string(bstep) + " but " + path + " holds " + std::to_string((long long)nblk) + " steps");
    Vec o((size_t)m.n_nodes);
    f.seekg((std::streamoff)(bstep - 1) * blk);
    f.read((char *)o.data(), blk);
    if (!f) fail("*TEMPERATURE: cannot read " + path);
    for (int k = 0; k < m.n_nodes; k++) T[(size_t)k] = o[(size_t)m.deck_pos[k]];
}

// One step of a FSEIG001 inherent-strain file (little endian):
//   char magic[8] = "FSEIG001"; uint32 n_steps (>= 1); uint32 flags (0: FP64, tensor shear xx yy zz xy yz zx);
//   n_steps x {uint64 record_offset; uint64 record_count} (in records, from the start of the record array);
//   records {int64 deck_eid; double e[6]} (56 bytes each) up to the end of the file.
// step is 1-based; 0 picks step 1 of a one-step file, else struct_step (the deck's structural step number).
struct FseigRecord { int64_t eid; double e[6]; };
static std::vector<FseigRecord> read_fseig(const std::string &path, int step, int struct_step)
{
    const std::string what = "*INHERENT STRAIN, FILE=" + path;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) fail(what + ": cannot open the file");
    const std::streamoff bytes = f.tellg();
    if (bytes < 16) fail(what + ": too short for a FSEIG001 header (" + std::to_string((long long)bytes) + " bytes)");
    const uint64_t size = (uint64_t)bytes;
    unsigned char hd[16];
    f.seekg(0);
    f.read((char *)hd, 16);
    if (!f) fail(what + ": cannot read the header");
    if (std::memcmp(hd, "FSEIG001", 8) != 0) fail(what + ": bad magic (not a FSEIG001 file)");
    uint32_t n_steps = 0, flags = 0;
    std::memcpy(&n_steps, hd + 8, 4);
    std::memcpy(&flags, hd + 12, 4);
    if (n_steps < 1) fail(what + ": n_steps is 0");
    if (flags != 0) fail(what + ": flags " + std::to_string(flags) + " are not handled (only 0: FP64 tensor shear)");
    const uint64_t table_end = 16 + 16 * (uint64_t)n_steps;
    if (table_end > size) fail(what + ": truncated step table (" + std::to_string(n_steps) + " steps)");
    if ((size - table_end) % 56 != 0) fail(what + ": truncated record array (not a whole number of 56-byte records)");
    const uint64_t total = (size - table_end) / 56;
    std::vector<unsigned char> tb((size_t)(16 * (uint64_t)n_steps));
    f.read((char *)tb.data(), (std::streamsize)tb.size());
    if (!f) fail(what + ": cannot read the step table");
    uint64_t off = 0, cnt = 0;
    for (uint32_t k = 0; k < n_steps; k++) {
        uint64_t o, c;
        std::memcpy(&o, &tb[16 * (size_t)k], 8);
        std::memcpy(&c, &tb[16 * (size_t)k + 8], 8);
        if (o > total || c > total - o)
            fail(what + ": step " + std::to_string(k + 1) + " points outside the record array (offset " + std::to_string(o) +
                 ", count " + std::to_string(c) + ", " + std::to_string(total) + " records)");
        if ((int64_t)k + 1 == (int64_t)(step > 0 ? step : (n_steps == 1 ? 1 : struct_step))) { off = o; cnt = c; }
    }
    const int pick = step > 0 ? step : (n_steps == 1 ? 1 : struct_step);
    if (pick < 1 || (uint64_t)pick > n_steps) {
        if (step > 0) fail(what + ": STEP=" + std::to_string(step) + " but the file holds " + std::to_string(n_steps) + " steps");
        fail(what + ": no STEP= and the file holds " + std::to_string(n_steps) + " steps, but this is structural step " +
             std::to_string(struct_step));
    }
    std::vector<FseigRecord> out((size_t)cnt);
    if (cnt) {
        std::vector<unsigned char> raw((size_t)(56 * cnt));
        f.seekg((std::streamoff)(table_end + 56 * off));
        f.read((char *)raw.data(), (std::streamsize)raw.size());
        if (!f) fail(what + ": cannot read the records of step " + std::to_string(pick));
        for (size_t i = 0; i < (size_t)cnt; i++) {
            std::memcpy(&out[i].eid, &raw[56 * i], 8);
            std::memcpy(out[i].e, &raw[56 * i + 8], 48);
            for (int c = 0; c < 6; c++)
                if (!std::isfinite(out[i].e[c]))
                    fail(what + ": step " + std::to_string(pick) + ": element " + std::to_string(out[i].eid) + " has a non-finite strain");
        }
    }
    return out;
}

std::vector<std::vector<std::pair<int, double>>> Model::step_rows(int step) const
{
    std::vector<std::vector<std::pair<int, double>>> R = C;
    if (step >= 0 && step < (int)step_data.size())
        for (int i : step_data[(size_t)step].lock) R.push_back(pilot_lock[(size_t)i].terms);
    return R;
}

// The term of row on the dof that pe gives, replaced by the terms of pe. Both are lists by dof.
static void put_in(std::vector<std::pair<int, double>> &row, const Model::PilotEq &pe)
{
    const auto at = std::lower_bound(row.begin(), row.end(), pe.q_dof, [](const auto &a, int q) { return a.first < q; });
    if (at == row.end() || at->first != pe.q_dof) return;
    const double coeff = at->second;
    std::vector<std::pair<int, double>> sum;
    sum.reserve(row.size() + pe.terms.size());
    size_t k = 0;
    for (const auto &t : pe.terms) {
        for (; k < row.size() && row[k].first < t.first; k++) if (row[k].first != pe.q_dof) sum.push_back(row[k]);
        const double delta = coeff * t.second;
        double v = delta;
        if (k < row.size() && row[k].first == t.first) v += row[k++].second;
        if (std::fabs(v) > 1e-14 * std::fabs(delta)) sum.push_back({t.first, v});
    }
    for (; k < row.size(); k++) if (row[k].first != pe.q_dof) sum.push_back(row[k]);
    row.swap(sum);
}

// A dof without stiffness of its own is eliminated through its *EQUATION: q_p = sum(t q). A step that fixes such a dof
// (the pretension node of a bolt, locked after its preload step) then has to keep that sum where it is. The Newton
// corrections meet sum(t dq) = 0, so the sum holds the value it had at the end of the step before.
static void lock_pilots(Model &m)
{
    const size_t np = m.pilot_eq.size();
    for (size_t i = 0; i < np; i++) {
        const int j = m.pilot_eq[i].q_dof;
        int id = -1;
        bool from_start = true; // fixed in every general step so far: q_p is still zero
        for (auto &sd : m.step_data) {
            if (!sd.has_step_bc || !sd.fixed.get()[(size_t)j]) { from_start = from_start && sd.perturbation; continue; }
            const bool still = (sd.u_bc.empty() || sd.u_bc[(size_t)j] == 0.0) && (sd.u_bc_amp.empty() || sd.u_bc_amp[(size_t)j] < 0);
            const bool held = !sd.hold.empty() && sd.hold.get()[(size_t)j];
            if (!still || !(held || from_start || sd.perturbation))
                fail("a step moves node " + std::to_string(m.nid[(size_t)m.keep[(size_t)(j / 3)]]) + ", dof " + std::to_string(j % 3 + 1) +
                     ", that only *EQUATION rows use; there only *BOUNDARY, FIXED or a zero value from the first step on is handled");
            if (id < 0) {
                std::vector<std::pair<int, double>> row = m.pilot_eq[i].terms;
                for (size_t k = i + 1; k < np; k++) put_in(row, m.pilot_eq[k]); // pilots that were eliminated after this one
                Model::PilotEq pl;
                pl.q_dof = j;
                for (const auto &t : row)
                    if (t.second != 0.0 && !m.unused_q[(size_t)(t.first / 3)]) pl.terms.push_back(t);
                id = (int)m.pilot_lock.size();
                m.pilot_lock.push_back(std::move(pl));
            }
            sd.lock.push_back(id);
        }
    }
}

// The times of TIME POINTS= inside a step that starts at t0, from its start; none without the parameter
static std::vector<double> result_times(const Deck &d, const Deck::StepOpts &so, double t0)
{
    std::vector<double> out;
    if (so.out_points.empty()) return out;
    const auto tp = std::find_if(d.time_points.begin(), d.time_points.end(), [&](const auto &x) { return x.name == so.out_points; });
    if (tp == d.time_points.end()) fail("*TIME POINTS '" + so.out_points + "' does not exist");
    for (double t : tp->t) {
        const double ts = tp->total_time ? t - t0 : t;
        if (ts > 1e-9 * so.t_end && ts <= so.t_end * (1.0 + 1e-9)) out.push_back(std::min(ts, so.t_end));
    }
    if (out.empty()) fail("*TIME POINTS '" + so.out_points + "' has no time in its step");
    return out;
}

// The *DLOAD loads of one step as nodal forces on the undeformed shape: pressure with the 3-point rule on the 6-node face,
// gravity and centrifugal force with the element's 4 points, the same rules as the general solver.
void dead_loads(const Model &m, const Model::StepData &sd, Vec &f)
{
    static const double GP[3][2] = {{1.0 / 6.0, 1.0 / 6.0}, {2.0 / 3.0, 1.0 / 6.0}, {1.0 / 6.0, 2.0 / 3.0}};
    double N[3][6], dx[3][6], de[3][6];
    for (int g = 0; g < 3; g++) {
        const double x = GP[g][0], e = GP[g][1], z = 1.0 - x - e;
        const double n[6] = {z * (2 * z - 1), x * (2 * x - 1), e * (2 * e - 1), 4 * z * x, 4 * x * e, 4 * e * z};
        const double nx[6] = {1 - 4 * z, 4 * x - 1, 0, 4 * (z - x), 4 * e, -4 * e};
        const double ne[6] = {1 - 4 * z, 0, 4 * e - 1, -4 * x, 4 * x, 4 * (z - e)};
        for (int a = 0; a < 6; a++) { N[g][a] = n[a]; dx[g][a] = nx[a]; de[g][a] = ne[a]; }
    }
    f.assign(3 * (size_t)m.n_nodes, 0.0);
    for (const auto &fl : sd.face_loads) {
        if (fl.p == 0.0) continue;
        const int *c = &m.tets[10 * (size_t)fl.elem], *fn = FACE[fl.face];
        for (int g = 0; g < 3; g++) {
            double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
            for (int k = 0; k < 6; k++) {
                const double *x = &m.X[3 * (size_t)c[fn[k]]];
                for (int i = 0; i < 3; i++) { a[i] += dx[g][k] * x[i]; b[i] += de[g][k] * x[i]; }
            }
            const double w = fl.p / 6.0, n[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
            for (int k = 0; k < 6; k++)
                for (int i = 0; i < 3; i++) f[3 * (size_t)c[fn[k]] + (size_t)i] += w * N[g][k] * n[i];
        }
    }
    if (sd.grav_loads.empty()) return;
    static const int EI[6] = {0, 1, 2, 0, 1, 2}, EJ[6] = {1, 2, 0, 3, 3, 3};
    double N4[4][10], dN4[120];
    fs_tet10_ref_grads4(dN4);
    for (int g = 0; g < 4; g++) {
        double L[4];
        for (int a = 0; a < 4; a++) L[a] = a == g ? FS_GA : FS_GB;
        for (int a = 0; a < 4; a++) N4[g][a] = L[a] * (2 * L[a] - 1);
        for (int q = 0; q < 6; q++) N4[g][4 + q] = 4 * L[EI[q]] * L[EJ[q]];
    }
    const bool has_wd = !m.wdet.empty();
    // the elements follow the nodes, so a thread's share of them touches a short range of f: each thread sums into its own copy
    const int nl = (int)sd.grav_loads.size(), nt = nl > 2000 ? std::min(omp_get_max_threads(), 16) : 1;
    std::vector<NoInitVec<double>> part((size_t)nt);
    std::vector<std::pair<int, int>> range((size_t)nt, {0, 0}); // nodes
#pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
    for (int t = 0; t < nt; t++) {
    const int l0 = (int)((long long)nl * t / nt), l1 = (int)((long long)nl * (t + 1) / nt);
    int n0 = m.n_nodes, n1 = 0;
    for (int l = l0; l < l1; l++) {
        const int *c = &m.tets[10 * (size_t)sd.grav_loads[(size_t)l].elem];
        for (int a = 0; a < 10; a++) { n0 = std::min(n0, c[a]); n1 = std::max(n1, c[a] + 1); }
    }
    if (n0 >= n1) continue;
    range[(size_t)t] = {n0, n1};
    part[(size_t)t].resize(3 * (size_t)(n1 - n0));
    double *own_f = part[(size_t)t].data();
    std::fill(own_f, own_f + 3 * (size_t)(n1 - n0), 0.0);
    double ji[36], own[4], xe[30];
    for (int l = l0; l < l1; l++) {
        const auto &gl = sd.grav_loads[(size_t)l];
        const int *c = &m.tets[10 * (size_t)gl.elem];
        const double *wd = has_wd ? &m.wdet[4 * (size_t)gl.elem] : own;
        if (!has_wd || gl.rot >= 0)
            for (int a = 0; a < 10; a++)
                for (int i = 0; i < 3; i++) xe[3 * a + i] = m.X[3 * (size_t)c[a] + (size_t)i];
        if (!has_wd) fs_tet10_geom_t(dN4, xe, ji, own);
        for (int g = 0; g < 4; g++) {
            double b[3] = {gl.b[0], gl.b[1], gl.b[2]};
            if (gl.rot >= 0) { // outward from the axis, in proportion to the distance
                const auto &ax = m.rot_axes[(size_t)gl.rot];
                double r[3] = {-ax.org[0], -ax.org[1], -ax.org[2]};
                for (int a = 0; a < 10; a++)
                    for (int i = 0; i < 3; i++) r[i] += N4[g][a] * xe[3 * a + i];
                const double along = r[0] * ax.dir[0] + r[1] * ax.dir[1] + r[2] * ax.dir[2];
                for (int i = 0; i < 3; i++) b[i] = gl.b[0] * (r[i] - along * ax.dir[i]);
            }
            for (int a = 0; a < 10; a++) {
                const double w = wd[g] * N4[g][a];
                for (int i = 0; i < 3; i++) own_f[3 * (size_t)(c[a] - n0) + (size_t)i] += w * b[i];
            }
        }
    }
    }
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (int s = 0; s < nt; s++) {
        const int a0 = (int)((long long)m.n_nodes * s / nt), a1 = (int)((long long)m.n_nodes * (s + 1) / nt);
        for (int t = 0; t < nt; t++)
            for (size_t i = 3 * (size_t)std::max(a0, range[(size_t)t].first), e = 3 * (size_t)std::max(0, std::min(a1, range[(size_t)t].second)); i < e; i++)
                f[i] += part[(size_t)t][i - 3 * (size_t)range[(size_t)t].first];
    }
}

// Supports in local axes (*TRANSFORM) and with prescribed displacements on a model that is linear apart from them. Loads
// turn back to Cartesian, nodes held along one or two local axes become Model::slip, prescribed values become loads and
// Model::base, and the model takes the linear path. False (nothing changed) when something else reads the axes or the
// values, when the held dofs change from step to step, or when they leave a rigid body motion free (the general solver judges that).
static bool linear_supports(Model &m)
{
    const bool prof = std::getenv("FS_PROF") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: linear_supports %s at %.1f ms\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count()); };
    if (m.has_buckle || m.has_frequency || m.is_thermal || !m.pilot_eq.empty() || m.step_data.size() != m.F.size() || m.F.empty()) return false;
    const bool axes = m.has_transform, moved = m.has_nonzero_bc, changed = m.has_step_bc;
    m.has_transform = m.has_nonzero_bc = m.has_step_bc = false;
    const bool general = m.needs_general_solver();
    m.has_transform = axes; m.has_nonzero_bc = moved; m.has_step_bc = changed;
    if (general) return false;
    if ((moved || changed) && !(m.C.empty() && m.C_bc.empty())) return false;
    std::vector<char> held = m.fixed;
    for (size_t s = 0; s < m.step_data.size(); s++) {
        const auto &sd = m.step_data[s];
        if (sd.perturbation || !sd.u_bc_amp.empty() || !sd.hold.empty()) return false;
        const std::vector<char> &f = sd.has_step_bc ? sd.fixed.get() : m.fixed;
        if (s == 0) held = f;
        else if (f != held) return false;
    }
    const size_t nq = (size_t)m.nq_nodes;
    std::vector<char> turned(nq, 0);
    for (size_t p = 0; p < nq; p++) {
        const double *Q = axes ? &m.node_Q[9 * p] : nullptr;
        turned[p] = Q && !(Q[0] == 1.0 && Q[4] == 1.0 && Q[8] == 1.0);
    }
    for (const auto *rows : {&m.C, &m.C_bc})
        for (const auto &row : *rows)
            for (const auto &t : row)
                if (turned[(size_t)t.first / 3]) return false;
    std::vector<char> rigid(nq, 0);
    for (const auto &s : m.slaves) rigid[(size_t)s.ref_q] = rigid[(size_t)s.rot_q] = 1;

    std::vector<Model::Slip> slip;
    for (size_t p = 0; p < nq; p++) {
        if (!turned[p]) continue;
        const char *fx = &held[3 * p];
        const int c = !!fx[0] + !!fx[1] + !!fx[2];
        if (c == 0 || c == 3) continue;
        if (rigid[p] || m.is_rot[p]) return false;
        Model::Slip s;
        s.q = (int)p;
        s.fix = 0;
        for (int z = 0; z < 9; z++) s.Q[z] = m.node_Q[9 * p + (size_t)z];
        double P[6] = {1, 1, 1, 0, 0, 0};
        for (int i = 0; i < 3; i++)
            if (fx[i]) {
                const double *e = s.Q + 3 * i;
                s.fix |= (uint8_t)(1u << i);
                P[0] -= e[0] * e[0]; P[1] -= e[1] * e[1]; P[2] -= e[2] * e[2];
                P[3] -= e[0] * e[1]; P[4] -= e[0] * e[2]; P[5] -= e[1] * e[2];
            }
        for (int z = 0; z < 6; z++) s.P[z] = P[z];
        slip.push_back(s);
    }

    // do the supports hold all six rigid body motions? Gram matrix G of the held directions [e, x cross e], x from the middle in units of len
    typedef Eigen::Matrix<double, 6, 1> Six;
    const double unit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    auto axis = [&](size_t p, int i) { return (turned[p] ? &m.node_Q[9 * p] : unit) + 3 * i; };
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (size_t p = 0; p < nq; p++)
        if (!m.is_rot[p]) {
            const double *x = &m.X[3 * (size_t)m.keep[p]];
            for (int i = 0; i < 3; i++) { lo[i] = std::min(lo[i], x[i]); hi[i] = std::max(hi[i], x[i]); }
        }
    const double len = 0.5 * std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-300});
    auto row = [&](size_t p, const double *e) { // e'u of the rigid motion (t, w): u = t + w cross x, a rotation dof turns by w / len
        Six r = Six::Zero();
        if (m.is_rot[p]) {
            for (int i = 0; i < 3; i++) r[3 + i] = e[i] / len;
        } else {
            const double *X = &m.X[3 * (size_t)m.keep[p]];
            double x[3];
            for (int i = 0; i < 3; i++) x[i] = (X[i] - 0.5 * (lo[i] + hi[i])) / len;
            for (int i = 0; i < 3; i++) r[i] = e[i];
            r[3] = x[1] * e[2] - x[2] * e[1];
            r[4] = x[2] * e[0] - x[0] * e[2];
            r[5] = x[0] * e[1] - x[1] * e[0];
        }
        return r;
    };
    auto used = [&](size_t p) { return m.unused_q.empty() || !m.unused_q[p]; };
    Eigen::Matrix<double, 6, 6> G = Eigen::Matrix<double, 6, 6>::Zero();
    for (size_t p = 0; p < nq; p++)
        for (int i = 0; i < 3; i++)
            if (held[3 * p + (size_t)i] && used(p)) {
                const Six r = row(p, axis(p, i));
                G += r * r.transpose();
            }
    Six d;
    for (int i = 0; i < 6; i++) {
        if (!(G(i, i) > 0)) return false;
        d[i] = 1.0 / std::sqrt(G(i, i));
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(d.asDiagonal() * G * d.asDiagonal());
    if (!(es.eigenvalues()[0] > 1e-6 * es.eigenvalues()[5])) return false;

    lap("held motions");
    // Prescribed values: the rigid motion nearest to them everywhere, which costs no force, and the rest at the held dofs alone.
    std::vector<Vec> jump(m.F.size()); // that rest
    if (moved) {
        m.base.assign(m.F.size(), Vec());
        for (size_t s = 0; s < m.F.size(); s++) {
            const Vec &v = m.step_data[s].u_bc;
            double top = 0, off = 0;
            for (size_t i = 0; i < v.size(); i++) if (held[i]) top = std::max(top, std::fabs(v[i]));
            if (top == 0) continue;
            Six g = Six::Zero();
            for (size_t p = 0; p < nq; p++)
                for (int i = 0; i < 3; i++)
                    if (held[3 * p + (size_t)i] && v[3 * p + (size_t)i] != 0 && used(p)) g += v[3 * p + (size_t)i] * row(p, axis(p, i));
            const Six z = d.asDiagonal() * g, y = es.eigenvectors().transpose() * z;
            const Six a = d.asDiagonal() * (es.eigenvectors() * Six(y.array() / es.eigenvalues().array()));
            Vec &b = m.base[s], &j = jump[s];
            b.assign(3 * nq, 0.0);
            j.assign(3 * nq, 0.0);
#pragma omp parallel for schedule(static) reduction(max : off) if (nq > FS_PAR_MIN)
            for (size_t p = 0; p < nq; p++) {
                double u[3] = {0, 0, 0}, w[3] = {0, 0, 0};
                if (used(p) && m.is_rot[p]) {
                    for (int i = 0; i < 3; i++) u[i] = a[3 + i] / len;
                } else if (used(p)) {
                    const double *X = &m.X[3 * (size_t)m.keep[p]];
                    double x[3];
                    for (int i = 0; i < 3; i++) x[i] = (X[i] - 0.5 * (lo[i] + hi[i])) / len;
                    u[0] = a[0] + a[4] * x[2] - a[5] * x[1];
                    u[1] = a[1] + a[5] * x[0] - a[3] * x[2];
                    u[2] = a[2] + a[3] * x[1] - a[4] * x[0];
                }
                for (int i = 0; i < 3; i++)
                    if (held[3 * p + (size_t)i]) {
                        const double *e = axis(p, i), c = v[3 * p + (size_t)i] - (e[0] * u[0] + e[1] * u[1] + e[2] * u[2]);
                        for (int k = 0; k < 3; k++) w[k] += c * e[k];
                        off = std::max(off, std::fabs(c));
                    }
                for (int i = 0; i < 3; i++) { b[3 * p + (size_t)i] = u[i] + w[i]; j[3 * p + (size_t)i] = w[i]; }
            }
            if (off <= 1e-12 * top) j.clear(); // all supports move as one body: no stress
        }
    }

    lap("rigid motion of the supports");
    for (Vec &f : m.F) {
        if (f.empty()) continue;
        for (size_t p = 0; p < nq; p++)
            if (turned[p]) {
                double l[3];
                for (int i = 0; i < 3; i++) l[i] = held[3 * p + (size_t)i] ? 0.0 : f[3 * p + (size_t)i];
                q_to_u(&m.node_Q[9 * p], l, &f[3 * p]);
            }
    }
    m.fixed = std::move(held);
    for (const auto &s : slip)
        for (int i = 0; i < 3; i++) m.fixed[3 * (size_t)s.q + (size_t)i] = 0;
    m.slip = std::move(slip);
    m.has_transform = m.has_nonzero_bc = m.has_step_bc = false;
    m.node_Q.release();

    for (size_t s = 0; s < m.F.size(); s++) { // F <- F - T'K T jump, over the elements at the supports that move
        if (jump[s].empty()) continue;
        Vec u, f(3 * (size_t)m.n_nodes, 0.0), q;
        m.expand(jump[s], u);
        const bool has_ji = !m.jinv.empty();
        double dN4[120];
        fs_tet10_ref_grads4(dN4);
        std::vector<int> touched; // elements with a node that moves, in the order of their numbers
#pragma omp parallel if (m.n_elems > FS_PAR_MIN)
        {
            std::vector<int> mine;
#pragma omp for schedule(static) nowait
            for (int e = 0; e < m.n_elems; e++) {
                const int *c = &m.tets[10 * (size_t)e];
                bool any = false;
                for (int a = 0; a < 10 && !any; a++) {
                    const double *w = &u[3 * (size_t)c[a]];
                    any = w[0] != 0 || w[1] != 0 || w[2] != 0;
                }
                if (any) mine.push_back(e);
            }
#pragma omp critical(linear_supports_touched)
            touched.insert(touched.end(), mine.begin(), mine.end());
        }
        std::sort(touched.begin(), touched.end());
        std::vector<double> force(30 * touched.size());
#pragma omp parallel for schedule(static) if (touched.size() > 2000)
        for (long t = 0; t < (long)touched.size(); t++) {
            const int e = touched[(size_t)t], *c = &m.tets[10 * (size_t)e];
            double ue[30], xe[30], ji[36], wd[4], *fe = &force[30 * (size_t)t];
            for (int a = 0; a < 10; a++)
                for (int i = 0; i < 3; i++) ue[3 * a + i] = u[3 * (size_t)c[a] + i];
            if (!has_ji) {
                for (int a = 0; a < 10; a++)
                    for (int i = 0; i < 3; i++) xe[3 * a + i] = m.X[3 * (size_t)c[a] + i];
                fs_tet10_geom_t(dN4, xe, ji, wd);
            }
            double lam, mu;
            m.elem_lame(e, lam, mu);
            fs_tet10_apply(has_ji ? &m.jinv[36 * (size_t)e] : ji, has_ji ? &m.wdet[4 * (size_t)e] : wd, lam, mu, ue, fe);
        }
        for (size_t t = 0; t < touched.size(); t++) {
            const int *c = &m.tets[10 * (size_t)touched[t]];
            for (int a = 0; a < 10; a++)
                for (int i = 0; i < 3; i++) f[3 * (size_t)c[a] + i] += force[30 * t + (size_t)(3 * a + i)];
        }
        m.restrict(f, q);
        Vec &F = m.F[s];
        m.lift.resize(m.F.size());
        m.lift[s] = {blas::dot(jump[s], q), F};
        if (F.empty()) F.assign(3 * nq, 0.0);
        for (size_t i = 0; i < 3 * nq; i++) F[i] = m.fixed[i] ? 0.0 : F[i] - q[i];
        m.slip_project(F.data());
    }
    lap("loads of the supports");
    return true;
}

// A model that is linear apart from its *DLOAD loads and its supports: with no large deflection a pressure keeps its direction, so
// the loads go into the load vectors and the model takes the linear path. Nothing changed when something else needs the general solver.
static void linear_path(Model &m)
{
    if (m.has_buckle || m.has_frequency || m.is_thermal || m.step_data.size() != m.F.size()) return;
    const char *off = std::getenv("FS_LINEAR_PATH"); // 0: leave loads and supports to the general solver, to compare the two
    if (off && std::atoi(off) == 0) return;
    const bool supports = m.has_transform || m.has_nonzero_bc || m.has_step_bc;
    if (!m.has_dload) {
        if (supports) linear_supports(m);
        return;
    }
    const bool axes = m.has_transform, moved = m.has_nonzero_bc, changed = m.has_step_bc;
    m.has_transform = m.has_nonzero_bc = m.has_step_bc = false;
    const bool general = m.needs_general_beyond_dload();
    m.has_transform = axes; m.has_nonzero_bc = moved; m.has_step_bc = changed;
    if (general) return;
    for (const auto &sd : m.step_data) {
        if (sd.perturbation) return;
        for (const auto &x : sd.face_loads) if (x.amp >= 0) return;
        for (const auto &x : sd.grav_loads) if (x.amp >= 0) return;
    }
    const std::vector<Vec> F = m.F;
    Vec f, q;
    for (size_t s = 0; s < m.F.size(); s++) {
        const auto &sd = m.step_data[s];
        if (sd.face_loads.empty() && sd.grav_loads.empty()) continue;
        auto same = [&](const Model::StepData &o) { // a load that stays on from the step before
            return o.face_loads.size() == sd.face_loads.size() && o.grav_loads.size() == sd.grav_loads.size()
                && std::equal(sd.face_loads.begin(), sd.face_loads.end(), o.face_loads.begin(),
                              [](const auto &a, const auto &b) { return a.elem == b.elem && a.face == b.face && a.p == b.p; })
                && std::equal(sd.grav_loads.begin(), sd.grav_loads.end(), o.grav_loads.begin(),
                              [](const auto &a, const auto &b) { return a.elem == b.elem && a.rot == b.rot && a.b[0] == b.b[0] && a.b[1] == b.b[1] && a.b[2] == b.b[2]; });
        };
        if (s == 0 || q.empty() || !same(m.step_data[s - 1])) {
            dead_loads(m, sd, f);
            q.assign((size_t)m.nq(), 0.0);
            m.restrict(f, q);
        }
        const std::vector<char> &held = sd.has_step_bc ? sd.fixed.get() : m.fixed;
        Vec &Fs = m.F[s];
        if (Fs.empty()) Fs.assign(q.size(), 0.0);
        for (size_t i = 0; i < q.size(); i++) if (!held[i]) Fs[i] += q[i];
    }
    m.has_dload = false;
    if (supports && !linear_supports(m)) {
        m.F = F;
        m.has_dload = true;
    }
}

Model build_model(const Deck &d, const Model *like)
{
    Model m;
    m.n_nodes = (int)d.nid.size();
    m.n_elems = (int)(d.conn.size() / 10);
    bool any_thermal = false, any_struct = false;
    for (const auto &so : d.step_opts) {
        if (so.coupled) fail("*UNCOUPLED TEMPERATURE-DISPLACEMENT is only solved in a single run");
        if (so.heat_transfer) any_thermal = true;
        else any_struct = true;
    }
    if (any_thermal && any_struct) fail("mixing *STATIC and *HEAT TRANSFER steps in one deck is not supported");
    for (const auto &so : d.step_opts) {
        if (so.has_temperature && so.heat_transfer) fail("*TEMPERATURE in a *HEAT TRANSFER step is not handled");
        if (so.has_temperature && so.perturbation) fail("*TEMPERATURE in a perturbation step is not handled");
        if (so.has_inherent && so.heat_transfer) fail("*INHERENT STRAIN in a *HEAT TRANSFER step is not handled");
        if (so.has_inherent && so.perturbation) fail("*INHERENT STRAIN in a perturbation step is not handled");
    }
    m.is_thermal = any_thermal;
    if (!m.is_thermal || d.E > 0.0) {
        m.E = d.E;
        m.nu = d.nu;
        m.lam = (d.E > 0.0) ? d.E * d.nu / ((1 + d.nu) * (1 - 2 * d.nu)) : 0.0;
        m.mu = (d.E > 0.0) ? d.E / (2 * (1 + d.nu)) : 0.0;
    }
    const int N = m.n_nodes;
    const bool prof = std::getenv("FS_PROF") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: build_model %s at %.1f ms\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count()); };

    // node order: along a Z curve through the bounding box (warm-deck `like`: reuse A's order directly)
    bool reused_el = false;
    if (like) {
        if (like->n_nodes != N) fail("--warm-deck: design B has " + std::to_string(N) + " nodes, design A has " + std::to_string(like->n_nodes));
        m.deck_pos = like->deck_pos;
        m.nid = like->nid;
        m.X.resize(3 * (size_t)N);
        long long id_diff = 0;
        const int *dp = m.deck_pos.data();
        const int64_t *dnid = d.nid.data(), *mnid = m.nid.data();
        const double *dx = d.X.data();
        double *mx = m.X.data();
#pragma omp parallel for schedule(static) reduction(+ : id_diff) if (N > FS_PAR_MIN)
        for (int k = 0; k < N; k++) {
            const int o = dp[k];
            if (dnid[o] != mnid[k]) id_diff++;
            mx[3 * (size_t)k]     = dx[3 * (size_t)o];
            mx[3 * (size_t)k + 1] = dx[3 * (size_t)o + 1];
            mx[3 * (size_t)k + 2] = dx[3 * (size_t)o + 2];
        }
        if (id_diff) fail("--warm-deck: design B's node ids differ from design A's");
    } else {
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        if (N > 0) {
            double lo0 = d.X[0], lo1 = d.X[1], lo2 = d.X[2], hi0 = lo0, hi1 = lo1, hi2 = lo2;
            const double *dx = d.X.data();
#pragma omp parallel for schedule(static) reduction(min : lo0, lo1, lo2) reduction(max : hi0, hi1, hi2) if (N > FS_PAR_MIN)
            for (int k = 0; k < N; k++) {
                const double x0 = dx[3 * (size_t)k], x1 = dx[3 * (size_t)k + 1], x2 = dx[3 * (size_t)k + 2];
                lo0 = std::min(lo0, x0); hi0 = std::max(hi0, x0);
                lo1 = std::min(lo1, x1); hi1 = std::max(hi1, x1);
                lo2 = std::min(lo2, x2); hi2 = std::max(hi2, x2);
            }
            lo[0] = lo0; lo[1] = lo1; lo[2] = lo2; hi[0] = hi0; hi[1] = hi1; hi[2] = hi2;
        } else { lo[0] = lo[1] = lo[2] = hi[0] = hi[1] = hi[2] = 0.0; }
        double span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
        if (!(span > 0)) span = 1;
        const double inv_span = 1023.0 / span;
        struct KeyPair { uint32_t k; int idx; };
        NoInitVec<KeyPair> key(N);
#pragma omp parallel for schedule(static) if (N > FS_PAR_MIN)
        for (int k = 0; k < N; k++) {
            const uint32_t c0 = (uint32_t)((d.X[3 * (size_t)k] - lo[0]) * inv_span);
            const uint32_t c1 = (uint32_t)((d.X[3 * (size_t)k + 1] - lo[1]) * inv_span);
            const uint32_t c2 = (uint32_t)((d.X[3 * (size_t)k + 2] - lo[2]) * inv_span);
            key[k] = {spread3_10(c0) | (spread3_10(c1) << 1) | (spread3_10(c2) << 2), k};
        }
        { // stable radix sort, 10 bits a pass (3 passes for 30-bit Morton): parallel for large N
            NoInitVec<KeyPair> tmp(key.size());
            const int nt = (N > 16384) ? std::min(omp_get_max_threads(), 8) : 1;
            if (nt > 1) {
                std::vector<size_t> tcnt((size_t)nt * 1024);
                for (int sh = 0; sh < 30; sh += 10) {
#pragma omp parallel num_threads(nt)
                    {
                        const int me = omp_get_thread_num();
                        const int k0 = (int)((long long)N * me / nt), k1 = (int)((long long)N * (me + 1) / nt);
                        size_t *c = &tcnt[(size_t)me * 1024];
                        for (int b = 0; b < 1024; b++) c[b] = 0;
                        for (int k = k0; k < k1; k++) c[(key[k].k >> sh) & 1023u]++;
                    }
                    const uint32_t b0 = N ? ((key[0].k >> sh) & 1023u) : 0;
                    size_t sum0 = 0;
                    for (int t = 0; t < nt; t++) sum0 += tcnt[(size_t)t * 1024 + b0];
                    if (N && sum0 == (size_t)N) continue;
                    size_t tot = 0;
                    for (int b = 0; b < 1024; b++)
                        for (int t = 0; t < nt; t++) {
                            size_t &c = tcnt[(size_t)t * 1024 + b];
                            const size_t n = c;
                            c = tot;
                            tot += n;
                        }
#pragma omp parallel num_threads(nt)
                    {
                        const int me = omp_get_thread_num();
                        const int k0 = (int)((long long)N * me / nt), k1 = (int)((long long)N * (me + 1) / nt);
                        size_t *c = &tcnt[(size_t)me * 1024];
                        for (int k = k0; k < k1; k++) tmp[c[(key[k].k >> sh) & 1023u]++] = key[k];
                    }
                    key.swap(tmp);
                }
            } else {
                size_t cnt[1024];
                for (int sh = 0; sh < 30; sh += 10) {
                    for (size_t &c : cnt) c = 0;
                    for (int k = 0; k < N; k++) cnt[(key[k].k >> sh) & 1023u]++;
                    if (N && cnt[(key[0].k >> sh) & 1023u] == (size_t)N) continue;
                    size_t tot = 0;
                    for (size_t &c : cnt) { const size_t n = c; c = tot; tot += n; }
                    for (int k = 0; k < N; k++) tmp[cnt[(key[k].k >> sh) & 1023u]++] = key[k];
                    key.swap(tmp);
                }
            }
        }
        m.deck_pos.resize(N);
        m.nid.resize(N);
        m.X.resize(3 * (size_t)N);
#pragma omp parallel for schedule(static) if (N > FS_PAR_MIN)
        for (int k = 0; k < N; k++) {
            const int o = key[k].idx;
            m.deck_pos[k] = o;
            m.nid[k] = d.nid[o];
            for (int i = 0; i < 3; i++) m.X[3 * (size_t)k + i] = d.X[3 * (size_t)o + i];
        }
    }
    lap("node order");
    int64_t maxid = 0;
    if (like) {
        m.ix = like->ix;
        maxid = (int64_t)m.ix.size() - 1;
    } else {
        int neg = 0;
        const int64_t *mnid = m.nid.data();
#pragma omp parallel for schedule(static) reduction(max : maxid) reduction(+ : neg) if (N > FS_PAR_MIN)
        for (int k = 0; k < N; k++) {
            const int64_t v = mnid[k];
            if (v < 0) neg++;
            if (v > maxid) maxid = v;
        }
        if (neg) fail("negative node id");
        const size_t ix_sz = (size_t)maxid + 1;
        m.ix.resize(ix_sz);
        int *ixp = m.ix.data();
        int filled = 0;
#pragma omp parallel reduction(+ : filled) if (ix_sz > FS_PAR_MIN)
        {
#pragma omp for schedule(static)
            for (size_t id = 0; id < ix_sz; id++) ixp[id] = -1;
#pragma omp for schedule(static)
            for (int k = 0; k < N; k++) ixp[mnid[k]] = k;
#pragma omp for schedule(static)
            for (size_t id = 0; id < ix_sz; id++) filled += (ixp[id] >= 0);
        }
        if (filled != N) {
            std::fill(ixp, ixp + ix_sz, -1);
            for (int k = 0; k < N; k++) {
                if (ixp[mnid[k]] >= 0) fail("node " + std::to_string(mnid[k]) + " is defined twice");
                ixp[mnid[k]] = k;
            }
        }
    }
    auto node = [&](int64_t id, const char *what) {
        if (id < 0 || id > maxid || m.ix[id] < 0) fail(std::string(what) + ": node " + std::to_string(id) + " does not exist");
        return m.ix[id];
    };
    auto for_each_node = [&](const std::string &name, const char *what, auto &&fn) {
        auto it = d.nsets.find(name);
        if (it != d.nsets.end()) {
            for (int64_t id : it->second) fn(node(id, what));
        } else {
            char *end;
            long long id = std::strtoll(name.c_str(), &end, 10);
            if (name.empty() || *end) fail(std::string(what) + ": node set '" + name + "' does not exist");
            fn(node(id, what));
        }
    };
    auto nodes_of = [&](const std::string &name, const char *what) {
        std::vector<int> out;
        for_each_node(name, what, [&](int k) { out.push_back(k); });
        return out;
    };

    lap("node index");
    // elements follow their lowest node (warm-deck `like`: verify and reuse A's element order without re-sorting)
    {
        if (like && like->n_elems == m.n_elems && like->elem_order.size() == (size_t)m.n_elems && d.conn.size() == like->tets.size()) {
            long long diff = 0;
            const int E = m.n_elems;
            const int *eo = like->elem_order.data(), *lt = like->tets.data(), *ixp = m.ix.data();
            const int64_t *cp = d.conn.data();
#pragma omp parallel for schedule(static) reduction(+ : diff) if (E > FS_PAR_MIN)
            for (int e = 0; e < E; e++) {
                const size_t src = 10 * (size_t)eo[e], dst = 10 * (size_t)e;
                for (int a = 0; a < 10; a++) {
                    const int64_t id = cp[src + a];
                    if (id < 0 || id > maxid || ixp[id] != lt[dst + a]) diff++;
                }
            }
            if (diff == 0) {
                m.tets = like->tets;
                m.elem_order = like->elem_order;
                reused_el = true;
            }
        }
        if (!reused_el) {
            const long long nraw = (long long)d.conn.size();
            std::unique_ptr<int[]> raw(new int[(size_t)nraw]);
            long long miss = 0;
#pragma omp parallel for schedule(static) reduction(+ : miss) if (m.n_elems > FS_PAR_MIN)
            for (long long i = 0; i < nraw; i++) {
                const int64_t id = d.conn[i];
                if (id < 0 || id > maxid || m.ix[id] < 0) { miss++; raw[i] = 0; }
                else raw[i] = m.ix[id];
            }
            if (miss)
                for (size_t i = 0; i < d.conn.size(); i++) node(d.conn[i], "*ELEMENT"); // fails at the first one
            // stable counting sort on the lowest node (elements of one node in deck order): 2-level 64-slab parallel for large E
            std::unique_ptr<int[]> low(new int[(size_t)m.n_elems]);
            m.elem_order.resize(m.n_elems);
            const int E = m.n_elems;
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
            for (int e = 0; e < E; e++) {
                int lo = raw[10 * (size_t)e];
                for (int a = 1; a < 10; a++) lo = std::min(lo, raw[10 * (size_t)e + a]);
                low[e] = lo;
            }
            const int nt = (E > 16384 && N > 1024) ? std::min(omp_get_max_threads(), 8) : 1;
            if (nt > 1) {
                constexpr int B = 64;
                struct Ep { int lo, e; };
                std::vector<int> tcnt((size_t)nt * B, 0), boff(B + 1, 0);
                std::unique_ptr<Ep[]> tmp(new Ep[(size_t)E]);
#pragma omp parallel num_threads(nt)
                {
                    const int me = omp_get_thread_num();
                    const int e0 = (int)((long long)E * me / nt), e1 = (int)((long long)E * (me + 1) / nt);
                    int *c = &tcnt[(size_t)me * B];
                    for (int e = e0; e < e1; e++) c[(int)((long long)low[e] * B / N)]++;
                }
                int tot = 0;
                for (int b = 0; b < B; b++) {
                    boff[b] = tot;
                    for (int t = 0; t < nt; t++) {
                        int &c = tcnt[(size_t)t * B + b];
                        const int n = c;
                        c = tot;
                        tot += n;
                    }
                }
                boff[B] = tot;
#pragma omp parallel num_threads(nt)
                {
                    const int me = omp_get_thread_num();
                    const int e0 = (int)((long long)E * me / nt), e1 = (int)((long long)E * (me + 1) / nt);
                    int *c = &tcnt[(size_t)me * B];
                    for (int e = e0; e < e1; e++) {
                        const int lv = low[e];
                        tmp[c[(int)((long long)lv * B / N)]++] = {lv, e};
                    }
                }
#pragma omp parallel num_threads(nt)
                {
                    std::vector<int> lcnt;
#pragma omp for schedule(dynamic, 1)
                    for (int b = 0; b < B; b++) {
                        const int p0 = boff[b], p1 = boff[b + 1];
                        if (p0 >= p1) continue;
                        const int n0 = (int)(((long long)b * N + B - 1) / B);
                        const int n1 = (int)(((long long)(b + 1) * N + B - 1) / B);
                        const int span = n1 - n0;
                        lcnt.assign((size_t)span, 0);
                        for (int p = p0; p < p1; p++) lcnt[tmp[p].lo - n0]++;
                        int off = p0;
                        for (int i = 0; i < span; i++) { const int c = lcnt[i]; lcnt[i] = off; off += c; }
                        for (int p = p0; p < p1; p++) m.elem_order[lcnt[tmp[p].lo - n0]++] = tmp[p].e;
                    }
                }
            } else {
                std::vector<int> start(N + 1, 0);
                for (int e = 0; e < E; e++) start[low[e] + 1]++;
                for (int k = 0; k < N; k++) start[k + 1] += start[k];
                for (int e = 0; e < E; e++) m.elem_order[start[low[e]]++] = e;
            }
            m.tets.resize((size_t)nraw);
#pragma omp parallel for schedule(static) if (m.n_elems > FS_PAR_MIN)
            for (int e = 0; e < m.n_elems; e++) {
                const size_t src = 10 * (size_t)m.elem_order[e], dst = 10 * (size_t)e;
                for (int a = 0; a < 10; a++) m.tets[dst + a] = raw[src + a];
            }
            if (like && m.tets != like->tets) fail("--warm-deck: design B's connectivity differs from design A's");
        }
    }

    lap("element order");
    // Fast flat element-ID -> solver-element lookup (shared by *SURFACE and thermal setup; avoids O(E) unordered_map heap nodes)
    std::vector<int> eix;
    std::vector<std::pair<int64_t, int>> eix_sparse;
    int64_t max_eid = -1;
    bool use_dense_eix = false;
    bool any_inherent = false;  // *INHERENT STRAIN resolves element ids through the same lookup
    for (const auto &so : d.step_opts) any_inherent = any_inherent || so.has_inherent;
    bool any_target = d.sections.size() > 1 || d.materials.size() > 1; // element sets of materials, loads and *MODEL CHANGE
    for (const auto &sec : d.sections) any_target = any_target || !sec.orientation.empty();
    for (const auto &dm : d.materials) any_target = any_target || dm.has_hyperelastic || dm.has_plastic;
    for (const auto &so : d.step_opts) any_target = any_target || !so.dloads.empty() || !so.model_changes.empty();
    if (!d.surfaces.empty() || !d.ties.empty() || !d.contacts.empty() || m.is_thermal || any_inherent || any_target) {
        const int E = m.n_elems;
        int neg_eid = 0;
        int64_t mx_eid = -1;
        const int64_t *deid = d.eid.data();
#pragma omp parallel for schedule(static) reduction(max : mx_eid) reduction(+ : neg_eid) if (E > FS_PAR_MIN)
        for (int e = 0; e < E; e++) {
            const int64_t id = deid[(size_t)e];
            if (id < 0) neg_eid++;
            if (id > mx_eid) mx_eid = id;
        }
        if (E > 0 && neg_eid == 0 && mx_eid <= std::max<int64_t>(4LL * E + 65536, 10000000LL)) {
            use_dense_eix = true;
            max_eid = mx_eid;
            const size_t eix_sz = (size_t)mx_eid + 1;
            eix.resize(eix_sz);
            int *ep = eix.data();
            const int *eo = m.elem_order.data();
#pragma omp parallel if (eix_sz > FS_PAR_MIN)
            {
#pragma omp for schedule(static)
                for (size_t id = 0; id < eix_sz; id++) ep[id] = -1;
#pragma omp for schedule(static)
                for (int e = 0; e < E; e++) ep[deid[(size_t)eo[e]]] = e;
            }
        } else if (E > 0) {
            eix_sparse.resize((size_t)E);
            for (int e = 0; e < E; e++) eix_sparse[(size_t)e] = {deid[(size_t)m.elem_order[e]], e};
            std::sort(eix_sparse.begin(), eix_sparse.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });
        }
    }
    auto find_elem = [&](int64_t id, const char *what) -> int {
        if (use_dense_eix) {
            if (id < 0 || id > max_eid || eix[(size_t)id] < 0)
                fail(std::string(what) + ": element " + std::to_string(id) + " does not exist");
            return eix[(size_t)id];
        }
        auto it = std::lower_bound(eix_sparse.begin(), eix_sparse.end(), id,
                                   [](const auto &p, int64_t v) { return p.first < v; });
        if (it == eix_sparse.end() || it->first != id)
            fail(std::string(what) + ": element " + std::to_string(id) + " does not exist");
        return it->second;
    };
    auto for_each_elem = [&](const std::string &name, const char *what, auto &&fn) {
        auto it = d.elsets.find(name);
        if (it != d.elsets.end()) {
            for (int64_t id : it->second) fn(find_elem(id, what));
        } else {
            char *end = nullptr;
            long long id = std::strtoll(name.c_str(), &end, 10);
            if (name.empty() || *end) fail(std::string(what) + ": element set '" + name + "' does not exist");
            fn(find_elem(id, what));
        }
    };
    // Model::elem_mat from the *SOLID SECTION cards: the material of the first element and whether all have the same. usable(mi): it has the card `lacks`.
    auto assign_sections = [&](const std::unordered_map<std::string, int> &mat_by_name, auto &&usable, const char *lacks) {
        m.elem_mat.assign((size_t)m.n_elems, -1);
        if (d.sections.empty()) {
            if (m.materials.size() != 1) fail("multiple *MATERIAL cards require *SOLID SECTION assignments");
            std::fill(m.elem_mat.begin(), m.elem_mat.end(), 0);
        } else {
            for (const auto &sec : d.sections) {
                auto mit = mat_by_name.find(sec.material);
                if (mit == mat_by_name.end()) fail("*SOLID SECTION: material '" + sec.material + "' does not exist");
                const int mi = mit->second;
                if (!usable(mi)) fail("*SOLID SECTION: material '" + sec.material + "' has no " + lacks);
                for_each_elem(sec.elset, "*SOLID SECTION", [&](int e) { m.elem_mat[e] = mi; });
            }
        }
        int first_mi = -1;
        bool all_same = true;
        for (int e = 0; e < m.n_elems; e++) {
            const int mi = m.elem_mat[e];
            if (mi < 0) fail("element " + std::to_string(d.eid[(size_t)m.elem_order[e]]) + " has no *SOLID SECTION material assigned");
            if (first_mi < 0) first_mi = mi;
            else if (mi != first_mi) all_same = false;
        }
        return std::make_pair(first_mi, all_same);
    };

    // Amplitudes
    std::unordered_map<std::string, int> amp_by_name;
    m.amplitudes.reserve(d.amplitudes.size());
    for (size_t i = 0; i < d.amplitudes.size(); i++) {
        Model::Amplitude ma;
        ma.name = d.amplitudes[i].name;
        ma.total_time = d.amplitudes[i].total_time;
        ma.pts = d.amplitudes[i].pts;
        amp_by_name[ma.name] = (int)i;
        m.amplitudes.push_back(std::move(ma));
    }
    auto resolve_amp = [&](const std::string &aname, const char *what) -> int {
        if (aname.empty()) return -1;
        auto it = amp_by_name.find(aname);
        if (it == amp_by_name.end()) fail(std::string(what) + ": amplitude '" + aname + "' does not exist");
        m.has_amplitude = true;
        return it->second;
    };

    // Resolve *SURFACE, *TIE and *CONTACT PAIR before element geometry so ADJUST updates m.X prior to jinv/wdet (matching CalculiX).
    if (!d.surfaces.empty() || !d.ties.empty() || !d.contacts.empty()) {
        m.surfaces.reserve(d.surfaces.size());
        for (const auto &ds : d.surfaces) {
            Model::Surface ms;
            ms.name = ds.name;
            ms.is_node = ds.is_node;
            if (ds.is_node) {
                bool any_w = false;
                for (double w : ds.node_weights) if (w > 0.0) { any_w = true; break; }
                if (any_w) {
                    std::vector<std::pair<int, double>> nw;
                    for (size_t i = 0; i < ds.node_refs.size(); i++) {
                        const double wt = (i < ds.node_weights.size()) ? ds.node_weights[i] : -1.0;
                        for (int k : nodes_of(ds.node_refs[i], "*SURFACE")) nw.push_back({k, wt});
                    }
                    std::sort(nw.begin(), nw.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
                    for (const auto &pr : nw) {
                        if (!ms.nodes.empty() && ms.nodes.back() == pr.first) {
                            if (pr.second > 0.0) ms.node_weights.back() = pr.second;
                        } else {
                            ms.nodes.push_back(pr.first);
                            ms.node_weights.push_back(pr.second);
                        }
                    }
                } else {
                    for (const auto &ref : ds.node_refs) {
                        for (int k : nodes_of(ref, "*SURFACE")) ms.nodes.push_back(k);
                    }
                    std::sort(ms.nodes.begin(), ms.nodes.end());
                    ms.nodes.erase(std::unique(ms.nodes.begin(), ms.nodes.end()), ms.nodes.end());
                }
            } else {
                for (const auto &ef : ds.elem_faces) {
                    const int fi = ef.second;
                    const int *fn = FACE[fi];
                    for_each_elem(ef.first, "*SURFACE", [&](int e) {
                        Model::SurfFace sf;
                        sf.elem = e;
                        sf.face = fi;
                        const int *t10 = &m.tets[10 * (size_t)e];
                        for (int a = 0; a < 6; a++) {
                            sf.nd[a] = t10[fn[a]];
                            ms.nodes.push_back(sf.nd[a]);
                        }
                        ms.faces.push_back(sf);
                    });
                }
                std::sort(ms.nodes.begin(), ms.nodes.end());
                ms.nodes.erase(std::unique(ms.nodes.begin(), ms.nodes.end()), ms.nodes.end());
            }
            m.surfaces.push_back(std::move(ms));
        }
        if (!d.ties.empty()) {
#ifdef FS_HAS_NONLINEAR
            build_model_ties(m, d);
#else
            fail("*TIE is not enabled in this build");
#endif
        }
        if (!d.contacts.empty()) {
#ifdef FS_HAS_NONLINEAR
            build_model_contacts(m, d);
#else
            fail("*CONTACT PAIR is not enabled in this build");
#endif
        }
    }

    // Resolve *ELEMENT, TYPE=SPRING1|SPRING2|SPRINGA and *SPRING definitions
    if (!d.spring_elems.empty() || !d.spring_defs.empty()) {
        std::unordered_map<int64_t, size_t> sp_eid_to_idx;
        sp_eid_to_idx.reserve(d.spring_elems.size() * 2 + 1);
        m.springs.reserve(d.spring_elems.size());
        for (const auto &se : d.spring_elems) {
            Model::Spring sp;
            sp.type = se.type;
            sp.n1 = node(se.n1, "*ELEMENT SPRING");
            sp.n2 = (se.type == Deck::SpringType::Spring1) ? -1 : node(se.n2, "*ELEMENT SPRING");
            sp_eid_to_idx[se.eid] = m.springs.size();
            m.springs.push_back(std::move(sp));
        }
        std::vector<char> assigned(m.springs.size(), 0);
        auto parse_row_nums = [](const std::string &r, const std::string &where) -> std::vector<double> {
            std::vector<double> vals;
            const char *p = r.c_str();
            for (;;) {
                while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r') p++;
                if (!*p) break;
                char *end = nullptr;
                double v = std::strtod(p, &end);
                if (end == p) fail(where + ": *SPRING: not a number in row '" + r + "'");
                vals.push_back(v);
                p = end;
            }
            return vals;
        };
        for (const auto &sd : d.spring_defs) {
            auto eit = d.elsets.find(sd.elset);
            if (eit == d.elsets.end() || eit->second.empty())
                fail(sd.where + ": *SPRING: element set '" + sd.elset + "' does not exist or is empty");
            std::vector<size_t> idxs;
            idxs.reserve(eit->second.size());
            Deck::SpringType stype = Deck::SpringType::Spring1;
            for (size_t k = 0; k < eit->second.size(); k++) {
                auto it = sp_eid_to_idx.find(eit->second[k]);
                if (it == sp_eid_to_idx.end())
                    fail(sd.where + ": *SPRING: element " + std::to_string(eit->second[k]) + " in ELSET=" + sd.elset + " is not a SPRING element");
                if (k == 0) stype = m.springs[it->second].type;
                else if (m.springs[it->second].type != stype)
                    fail(sd.where + ": *SPRING: ELSET=" + sd.elset + " mixes different SPRING element types");
                idxs.push_back(it->second);
            }
            int d1 = 0, d2 = 0;
            size_t data_start = 0; // SPRINGA: blank line stripped by deck reader -> data starts at row 0
            if (stype == Deck::SpringType::Spring1) {
                auto v0 = parse_row_nums(sd.rows[0], sd.where);
                if (v0.size() < 1) fail(sd.where + ": *SPRING for SPRING1 needs DOF line");
                d1 = (int)std::llround(v0[0]) - 1;
                if (d1 < 0 || d1 > 2) fail(sd.where + ": *SPRING SPRING1 DOF must be 1, 2, or 3");
                data_start = 1;
            } else if (stype == Deck::SpringType::Spring2) {
                auto v0 = parse_row_nums(sd.rows[0], sd.where);
                if (v0.size() < 2) fail(sd.where + ": *SPRING for SPRING2 needs two DOFs (d1, d2)");
                d1 = (int)std::llround(v0[0]) - 1;
                d2 = (int)std::llround(v0[1]) - 1;
                if (d1 < 0 || d1 > 2 || d2 < 0 || d2 > 2) fail(sd.where + ": *SPRING SPRING2 DOFs must be 1, 2, or 3");
                data_start = 1;
            }
            if (data_start >= sd.rows.size()) fail(sd.where + ": *SPRING missing stiffness data");
            double along[3] = {0.0, 0.0, 0.0};
            if (!sd.orientation.empty()) { // the same local direction at both nodes: an axial spring whose axis never turns
                const auto o = std::find_if(d.orientations.begin(), d.orientations.end(), [&](const auto &q) { return q.name == sd.orientation; });
                if (o == d.orientations.end()) fail(sd.where + ": *SPRING: orientation '" + sd.orientation + "' does not exist");
                if (stype != Deck::SpringType::Spring2 || d1 != d2 || o->cylindrical)
                    fail(sd.where + ": *SPRING, ORIENTATION= is handled for SPRING2 with the same direction twice and a rectangular system");
                double R[9];
                const double at[3] = {0.0, 0.0, 0.0};
                orientation_axes(*o, at, R);
                for (int i = 0; i < 3; i++) along[i] = -R[3 * d1 + i]; // SPRING2 stretches by u1 - u2, SPRINGA by u2 - u1
            }
            double k_lin = 0.0;
            std::vector<std::pair<double, double>> table;
            if (!sd.nonlinear) {
                auto vk = parse_row_nums(sd.rows[data_start], sd.where);
                if (vk.empty()) fail(sd.where + ": *SPRING requires stiffness value k");
                k_lin = vk[0];
            } else {
                for (size_t r = data_start; r < sd.rows.size(); r++) {
                    auto vr = parse_row_nums(sd.rows[r], sd.where);
                    if (vr.size() < 2) fail(sd.where + ": *SPRING, NONLINEAR row needs (force, elongation)");
                    table.push_back({vr[1], vr[0]}); // store as (delta, force)
                }
                if (table.size() < 2) fail(sd.where + ": *SPRING, NONLINEAR requires at least 2 (force, elongation) rows");
                std::sort(table.begin(), table.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
                // Initial tangent k(0+) for non-NLGEOM steps
                size_t seg = 0;
                for (size_t k = 0; k + 1 < table.size(); k++) {
                    if (0.0 >= table[k].first && (0.0 < table[k + 1].first || k + 2 == table.size())) {
                        seg = k;
                        break;
                    }
                }
                const double dd = table[seg + 1].first - table[seg].first;
                k_lin = (dd > 1e-30) ? ((table[seg + 1].second - table[seg].second) / dd) : 0.0;
            }
            for (size_t idx : idxs) {
                auto &sp = m.springs[idx];
                sp.set = sd.elset;
                sp.d1 = d1;
                sp.d2 = d2;
                sp.nonlinear = sd.nonlinear;
                sp.k = k_lin;
                sp.table = table;
                if (!sd.orientation.empty()) {
                    sp.type = Deck::SpringType::SpringA;
                    std::copy(along, along + 3, sp.along);
                }
                assigned[idx] = 1;
            }
        }
        for (size_t i = 0; i < m.springs.size(); i++) {
            if (!assigned[i]) fail("SPRING element " + std::to_string(d.spring_elems[i].eid) + " has no *SPRING definition");
        }
        m.has_spring = !m.springs.empty();
    }
    // Modes, buckling loads and temperatures are found by code of the CPU: it reads the element geometry and the coarse levels that the OpenCL backend leaves out
    if (m.is_thermal || std::any_of(d.step_opts.begin(), d.step_opts.end(), [](const auto &so) { return so.is_frequency || so.is_buckle; })) set_mfop_skip_pack(false);
    // element geometry (straight-sided affine tet10 fast path: 1 Jacobian, stored once; general curved fallback uses precomputed dN4)
    const auto element_geometry = [&]() {
        double dN4[120];
        fs_tet10_ref_grads4(dN4);
        m.wdet.resize(4 * (size_t)m.n_elems);
        const double *Xp = m.X.data();
        const int *tp = m.tets.data();
        m.jinv.layout(m.n_elems, [=](int e) { // straight sides: the mid-side nodes lie in the middle,
            // to the seven digits a deck may be written with
            const int *c = tp + 10 * (size_t)e;
            const auto x = [=](int a) { return Xp + 3 * (size_t)c[a]; };
            static constexpr int ends[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};
            double size2 = 0.0, dev2 = 0.0;
            for (int i = 0; i < 3; i++) {
                for (int a = 1; a < 4; a++) { const double j = x(a)[i] - x(0)[i]; size2 += j * j; }
                for (int k = 0; k < 6; k++) { const double d = x(4 + k)[i] - 0.5 * (x(ends[k][0])[i] + x(ends[k][1])[i]); dev2 += d * d; }
            }
            return dev2 <= 1e-14 * size2;
        });
        double *wdp_all = m.wdet.data();
        long long bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
        for (int e = 0; e < m.n_elems; e++) {
            const int *c = tp + 10 * (size_t)e;
            double *ji_e = m.jinv.at(e);
            double *wd_e = wdp_all + 4 * (size_t)e;
            if (m.jinv.straight(e)) {
                const double *x0 = Xp + 3 * (size_t)c[0], *x1 = Xp + 3 * (size_t)c[1], *x2 = Xp + 3 * (size_t)c[2], *x3 = Xp + 3 * (size_t)c[3];
                const double J0 = x1[0] - x0[0], J1 = x2[0] - x0[0], J2 = x3[0] - x0[0];
                const double J3 = x1[1] - x0[1], J4 = x2[1] - x0[1], J5 = x3[1] - x0[1];
                const double J6 = x1[2] - x0[2], J7 = x2[2] - x0[2], J8 = x3[2] - x0[2];
                const double det = J0 * (J4 * J8 - J5 * J7) - J1 * (J3 * J8 - J5 * J6) + J2 * (J3 * J7 - J4 * J6);
                if (!(det > 0.0) || !std::isfinite(det)) { bad++; continue; } // NaN <= 0 is false
                const double id = 1.0 / det;
                const double a0 = (J4 * J8 - J5 * J7) * id;
                const double a1 = (J2 * J7 - J1 * J8) * id;
                const double a2 = (J1 * J5 - J2 * J4) * id;
                const double a3 = (J5 * J6 - J3 * J8) * id;
                const double a4 = (J0 * J8 - J2 * J6) * id;
                const double a5 = (J2 * J3 - J0 * J5) * id;
                const double a6 = (J3 * J7 - J4 * J6) * id;
                const double a7 = (J1 * J6 - J0 * J7) * id;
                const double a8 = (J0 * J4 - J1 * J3) * id;
                const double wd = det / 24.0;
                ji_e[0] = a0; ji_e[1] = a1; ji_e[2] = a2;
                ji_e[3] = a3; ji_e[4] = a4; ji_e[5] = a5;
                ji_e[6] = a6; ji_e[7] = a7; ji_e[8] = a8;
                for (int g = 0; g < 4; g++) wd_e[g] = wd;
            } else {
                double xe[30];
                for (int a = 0; a < 10; a++) {
                    const double *x = Xp + 3 * (size_t)c[a];
                    xe[3 * a] = x[0]; xe[3 * a + 1] = x[1]; xe[3 * a + 2] = x[2];
                }
                if (fs_tet10_geom_t(dN4, xe, ji_e, wd_e) <= 0) bad++;
            }
        }
        if (bad) fail(std::to_string(bad) + " elements with a non-positive Jacobian at an integration point");
    };
    if (!mfop_skip_pack()) element_geometry();

    lap("geometry");
    if (m.is_thermal) {
        // Pure thermal model: bypass 3-DOF structural setup overhead and resolve 1-DOF thermal state cleanly.
        m.nq_nodes = N;
        m.abs_zero = d.abs_zero;
        m.stefan_boltzmann = d.stefan_boltzmann;
        m.has_stefan_boltzmann = d.has_stefan_boltzmann;
        m.has_init_temp = !d.init_temp.empty();
        m.T_init.assign((size_t)N, 0.0);
        for (const auto &ic : d.init_temp) {
            for_each_node(ic.name, "*INITIAL CONDITIONS", [&](int k) { m.T_init[(size_t)k] = ic.val; });
        }
        // Detect unused nodes (nodes touched by no C3D10 element) in a single pass
        std::vector<char> unused_fix((size_t)N, 1);
        const int E = m.n_elems;
        const int *tp_th = m.tets.data();
        char *ufp = unused_fix.data();
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
        for (int e = 0; e < E; e++) {
            const int *c = tp_th + 10 * (size_t)e;
            for (int a = 0; a < 10; a++) {
                const int v = c[a];
                if (ufp[v]) ufp[v] = 0;
            }
        }

        // Materials
        m.materials.reserve(d.materials.size());
        std::unordered_map<std::string, int> mat_by_name;
        for (size_t i = 0; i < d.materials.size(); i++) {
            const auto &dm = d.materials[i];
            Model::MatProps mp;
            mp.name = dm.name;
            mp.has_density = dm.has_density;
            mp.density = dm.density;
            mp.has_conductivity = dm.has_conductivity;
            mp.cond_ortho = dm.cond_ortho;
            mp.conductivity = dm.conductivity;
            mp.has_specific_heat = dm.has_specific_heat;
            mp.specific_heat = dm.specific_heat;
            mat_by_name[mp.name] = (int)i;
            m.materials.push_back(std::move(mp));
        }
        std::unordered_map<std::string, int> surf_by_name;
        for (size_t i = 0; i < m.surfaces.size(); i++) surf_by_name[m.surfaces[i].name] = (int)i;
        auto faces_of = [&](const std::string &name, const char *card) -> const auto & {
            auto sit = surf_by_name.find(name);
            if (sit == surf_by_name.end()) fail(std::string(card) + ": surface '" + name + "' does not exist");
            const auto &sf = m.surfaces[(size_t)sit->second];
            if (sf.is_node) fail(std::string(card) + ": surface '" + name + "' must be TYPE=ELEMENT");
            return sf.faces;
        };

        if (m.materials.size() > 1 || d.sections.size() > 1) {
            const auto [first_mi, all_same] = assign_sections(mat_by_name, [&](int mi) { return m.materials[mi].has_conductivity; }, "*CONDUCTIVITY");
            m.single_material = all_same && first_mi >= 0;
            if (m.single_material) {
                if (first_mi > 0) m.materials[0] = m.materials[first_mi];
                NoInitVec<int>().swap(m.elem_mat);
            }
        } else {
            if (m.materials.empty() || !m.materials[0].has_conductivity)
                fail("*HEAT TRANSFER requires a material with *CONDUCTIVITY");
            for (const auto &sec : d.sections) {
                if (!mat_by_name.count(sec.material)) fail("*SOLID SECTION: material '" + sec.material + "' does not exist");
            }
            m.single_material = true;
        }

        // Resolve thermal BCs & loads step by step (with CalculiX OP=MOD persistence / OP=NEW reset)
        const bool single_step_no_new_bc = (d.step_opts.size() == 1 && !d.step_opts[0].bc_op_new);
        std::vector<char> cur_fixed = single_step_no_new_bc ? std::move(unused_fix) : unused_fix;
        Vec cur_T_bc = m.T_init;
        std::vector<int> cur_T_bc_amp((size_t)N, -1);
        auto hold_temperatures = [&](const std::vector<Deck::Bound> &bound) { // *BOUNDARY DOF 11
            for (const auto &b : bound) {
                if (b.a > 11 || b.b < 11) continue;
                const int ai = resolve_amp(b.amp, "*BOUNDARY");
                const double val = b.has_val ? b.val : 0.0;
                for_each_node(b.name, "*BOUNDARY", [&](int k) {
                    cur_fixed[(size_t)k] = 1;
                    cur_T_bc[(size_t)k] = val;
                    cur_T_bc_amp[(size_t)k] = ai;
                });
            }
        };
        hold_temperatures(d.bound);

        // O(1) flat face map (avoids per-face std::map RB-tree heap allocations)
        struct FlatFaceMapBase {
            std::vector<int> slot;
            std::vector<int> keys;
        };
        auto flat_face_clear = [](auto &fm) {
            for (int k : fm.keys) fm.slot[(size_t)k] = -1;
            fm.keys.clear();
            fm.vals.clear();
        };
        auto flat_face_set = [&](auto &fm, int elem, int face, const auto &v) {
            if (fm.slot.empty()) fm.slot.assign(4 * (size_t)E, -1);
            const int key = (elem << 2) | (face & 3);
            int &s = fm.slot[(size_t)key];
            if (s >= 0) {
                fm.vals[(size_t)s] = v;
            } else {
                s = (int)fm.vals.size();
                fm.vals.push_back(v);
                fm.keys.push_back(key);
            }
        };
        struct FlatSfluxMap : FlatFaceMapBase { std::vector<Model::SurfFlux> vals; } cur_sflux;
        struct FlatFilmMap  : FlatFaceMapBase { std::vector<Model::FilmBC> vals; } cur_film;
        struct FlatRadMap   : FlatFaceMapBase { std::vector<Model::RadBC> vals; } cur_rad;

        std::map<int, std::vector<Model::CfluxLoad>> cur_cflux;
        std::vector<Model::BodyFlux> cur_bflux_arr; // lazily sized to E with .elem == -1 sentinel
        int cur_bflux_cnt = 0;

        m.thermal_steps.resize(d.step_opts.size());
        double t_accum = 0.0;
        bool any_transient = false, any_rad = false;
        for (size_t s = 0; s < d.step_opts.size(); s++) {
            const auto &so = d.step_opts[s];
            auto &ts = m.thermal_steps[s];
            ts.steady_state = so.steady_state;
            ts.direct = so.direct;
            ts.max_inc = so.max_inc;
            ts.t0 = t_accum;
            ts.dt0 = so.dt0;
            ts.t_end = so.t_end;
            ts.dt_min = so.dt_min;
            ts.dt_max = so.dt_max;
            ts.deltmx = so.deltmx;
            if (!ts.steady_state) { any_transient = true; ts.out_times = result_times(d, so, t_accum); }

            // Freeze STEP TIME amplitudes inherited from the previous step
            if (s > 0) {
                const double prev_t0 = m.thermal_steps[s - 1].t0;
                const double prev_te = m.thermal_steps[s - 1].t_end;
                auto freeze_amp = [&](int &ai, double &val) {
                    if (ai >= 0 && !m.amplitudes[(size_t)ai].total_time) {
                        val *= m.amplitudes[(size_t)ai].eval(prev_te, prev_t0);
                        ai = -1;
                    }
                };
                for (int k = 0; k < N; k++) freeze_amp(cur_T_bc_amp[(size_t)k], cur_T_bc[(size_t)k]);
                for (auto &kv : cur_cflux)
                    for (auto &cf : kv.second) freeze_amp(cf.amp, cf.q);
                if (cur_bflux_cnt > 0) {
                    for (auto &bf : cur_bflux_arr) if (bf.elem >= 0) freeze_amp(bf.amp, bf.q);
                }
                for (auto &sf : cur_sflux.vals) freeze_amp(sf.amp, sf.q);
                for (auto &fl : cur_film.vals) {
                    freeze_amp(fl.amp, fl.t_sink);
                    freeze_amp(fl.film_amp, fl.h);
                }
                for (auto &rd : cur_rad.vals) {
                    freeze_amp(rd.amp, rd.t_sink);
                    freeze_amp(rd.rad_amp, rd.eps);
                }
            }

            // *BOUNDARY DOF 11
            if (so.bc_op_new) {
                cur_fixed = unused_fix;
                cur_T_bc = m.T_init;
                std::fill(cur_T_bc_amp.begin(), cur_T_bc_amp.end(), -1);
            }
            hold_temperatures(so.bound);
            const bool last_step = (s + 1 == d.step_opts.size());
            ts.fixed = last_step ? std::move(cur_fixed) : cur_fixed;
            ts.T_bc = last_step ? std::move(cur_T_bc) : cur_T_bc;
            ts.T_bc_amp = last_step ? std::move(cur_T_bc_amp) : cur_T_bc_amp;

            // *CFLUX (multiple entries on same node in same step accumulate; new step OP=MOD replaces prior step's entry on same node)
            if (so.cflux_op_new) cur_cflux.clear();
            if (!so.cflux.empty()) {
                std::map<std::pair<int, int>, double> step_cf; // (node, amp) -> sum q
                std::vector<int> touched_nodes;
                for (const auto &cf : so.cflux) {
                    const int ai = resolve_amp(cf.amp, "*CFLUX");
                    for_each_node(cf.name, "*CFLUX", [&](int k) {
                        touched_nodes.push_back(k);
                        step_cf[{k, ai}] += cf.v;
                    });
                }
                for (int k : touched_nodes) cur_cflux.erase(k);
                for (const auto &kv : step_cf) {
                    cur_cflux[kv.first.first].push_back({kv.first.first, kv.second, kv.first.second});
                }
            }
            for (const auto &kv : cur_cflux)
                for (const auto &cf : kv.second) ts.cflux.push_back(cf);

            // *DFLUX
            if (so.dflux_op_new) {
                if (cur_bflux_cnt > 0) {
                    for (auto &bf : cur_bflux_arr) bf.elem = -1;
                    cur_bflux_cnt = 0;
                }
                flat_face_clear(cur_sflux);
            }
            for (const auto &df : so.dflux) {
                const int ai = resolve_amp(df.amp, "*DFLUX");
                if (df.type == "BF") {
                    if (cur_bflux_arr.empty()) cur_bflux_arr.assign((size_t)E, Model::BodyFlux{-1, 0.0, -1});
                    for_each_elem(df.target, "*DFLUX", [&](int e) {
                        if (cur_bflux_arr[(size_t)e].elem < 0) cur_bflux_cnt++;
                        cur_bflux_arr[(size_t)e] = {e, df.val, ai};
                    });
                } else if (df.type == "S") {
                    for (const auto &fc : faces_of(df.target, "*DFLUX"))
                        flat_face_set(cur_sflux, fc.elem, fc.face, Model::SurfFlux{fc.elem, fc.face, df.val, ai});
                } else {
                    const int fi = df.type[1] - '1';
                    for_each_elem(df.target, "*DFLUX", [&](int e) {
                        flat_face_set(cur_sflux, e, fi, Model::SurfFlux{e, fi, df.val, ai});
                    });
                }
            }
            if (cur_bflux_cnt == E && E > 0) {
                ts.body_flux = last_step ? std::move(cur_bflux_arr) : cur_bflux_arr;
            } else if (cur_bflux_cnt > 0) {
                ts.body_flux.reserve((size_t)cur_bflux_cnt);
                for (const auto &bf : cur_bflux_arr) if (bf.elem >= 0) ts.body_flux.push_back(bf);
            }
            ts.surf_flux = last_step ? std::move(cur_sflux.vals) : cur_sflux.vals;

            // *FILM
            if (so.film_op_new) flat_face_clear(cur_film);
            for (const auto &fl : so.film) {
                const int ai = resolve_amp(fl.amp, "*FILM");
                const int fai = resolve_amp(fl.film_amp, "*FILM");
                if (fl.type == "F") {
                    for (const auto &fc : faces_of(fl.target, "*FILM"))
                        flat_face_set(cur_film, fc.elem, fc.face, Model::FilmBC{fc.elem, fc.face, fl.t_sink, fl.h, ai, fai});
                } else {
                    const int fi = fl.type[1] - '1';
                    for_each_elem(fl.target, "*FILM", [&](int e) {
                        flat_face_set(cur_film, e, fi, Model::FilmBC{e, fi, fl.t_sink, fl.h, ai, fai});
                    });
                }
            }
            ts.film = last_step ? std::move(cur_film.vals) : cur_film.vals;

            // *RADIATE
            if (so.rad_op_new) flat_face_clear(cur_rad);
            for (const auto &rd : so.radiate) {
                const int ai = resolve_amp(rd.amp, "*RADIATE");
                const int rai = resolve_amp(rd.rad_amp, "*RADIATE");
                if (rd.type == "R") {
                    for (const auto &fc : faces_of(rd.target, "*RADIATE"))
                        flat_face_set(cur_rad, fc.elem, fc.face, Model::RadBC{fc.elem, fc.face, rd.t_sink, rd.eps, ai, rai});
                } else {
                    const int fi = rd.type[1] - '1';
                    for_each_elem(rd.target, "*RADIATE", [&](int e) {
                        flat_face_set(cur_rad, e, fi, Model::RadBC{e, fi, rd.t_sink, rd.eps, ai, rai});
                    });
                }
            }
            if (!cur_rad.vals.empty()) any_rad = true;
            ts.rad = last_step ? std::move(cur_rad.vals) : cur_rad.vals;

            t_accum += (ts.t_end > 0.0 ? ts.t_end : 1.0);
        }

        if (any_rad && (!m.has_stefan_boltzmann || !(m.stefan_boltzmann > 0.0)))
            fail("*RADIATE requires *PHYSICAL CONSTANTS, STEFAN BOLTZMANN=<positive>");
        if (any_transient) {
            if (m.single_material) {
                if (!m.materials[0].has_density || !m.materials[0].has_specific_heat)
                    fail("transient *HEAT TRANSFER requires *DENSITY and *SPECIFIC HEAT on material '" + m.materials[0].name + "'");
            } else {
                std::vector<char> mat_used(m.materials.size(), 0);
                for (int e = 0; e < m.n_elems; e++) mat_used[(size_t)m.elem_mat[e]] = 1;
                for (size_t i = 0; i < m.materials.size(); i++) {
                    if (mat_used[i] && (!m.materials[i].has_density || !m.materials[i].has_specific_heat))
                        fail("transient *HEAT TRANSFER requires *DENSITY and *SPECIFIC HEAT on material '" + m.materials[i].name + "'");
                }
            }
        }
        lap("thermal model");
        return m;
    }
    auto used_nodes = [&]() { // by an element or a spring
        std::vector<char> used(N, 0);
        const int E = m.n_elems;
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
        for (int e = 0; e < E; e++)
            for (int a = 0; a < 10; a++) {
                const int v = m.tets[10 * (size_t)e + a];
                if (!used[v]) used[v] = 1;
            }
        for (const auto &sp : m.springs) {
            if (sp.n1 >= 0) used[sp.n1] = 1;
            if (sp.n2 >= 0) used[sp.n2] = 1;
        }
        return used;
    };
    auto mark_unused = [&](const std::vector<char> &used) {
        int n_unused = 0;
#pragma omp parallel for reduction(+ : n_unused) schedule(static) if (N > FS_PAR_MIN)
        for (int k = 0; k < N; k++)
            if (!used[k] && m.qn[k] >= 0) n_unused++;
        if (n_unused > 0) {
            m.unused_q.assign(m.nq_nodes, 0);
            for (int k = 0; k < N; k++)
                if (!used[k] && m.qn[k] >= 0) m.unused_q[m.qn[k]] = 1;
            m.bc_fixed = m.fixed;
        }
    };
    // rigid bodies & supports (fast path when warm design B has identical topology and no rigid bodies)
    if (reused_el && d.rigid.empty() && like->slaves.empty()) {
        m.slave_of = like->slave_of;
        m.qn = like->qn;
        m.keep = like->keep;
        m.nq_nodes = like->nq_nodes;
        m.is_rot = like->is_rot;
        m.unused_q = like->unused_q;
        m.fixed.assign((size_t)m.nq(), 0); // not like->fixed: linear_supports moved A's step supports into it
        for (const auto &b : d.bound)
            for (int k : nodes_of(b.name, "*BOUNDARY"))
                for (int dof = b.a; dof <= std::min(b.b, 3); dof++)
                    if (dof >= 1) m.fixed[3 * (size_t)m.qn[k] + dof - 1] = 1;
        if (!m.unused_q.empty()) m.bc_fixed = m.fixed;
    } else if (d.rigid.empty()) {
        m.slave_of.resize(N);
        m.qn.resize(N);
        m.keep.resize(N);
        m.nq_nodes = N;
        m.is_rot.resize(N);
        m.fixed.resize((size_t)m.nq());
#pragma omp parallel for schedule(static) if (N > FS_PAR_MIN)
        for (int k = 0; k < N; k++) {
            m.slave_of[k] = -1;
            m.qn[k] = k;
            m.keep[k] = k;
            m.is_rot[k] = 0;
            m.fixed[3 * (size_t)k] = 0; m.fixed[3 * (size_t)k + 1] = 0; m.fixed[3 * (size_t)k + 2] = 0;
        }
        for (const auto &b : d.bound)
            for (int k : nodes_of(b.name, "*BOUNDARY"))
                for (int dof = b.a; dof <= std::min(b.b, 3); dof++)
                    if (dof >= 1) m.fixed[3 * (size_t)k + dof - 1] = 1;
        mark_unused(used_nodes());
    } else {
    m.slave_of.assign(N, -1);
    struct RB { int ref, rot; };
    std::vector<RB> rbs;
    for (const auto &r : d.rigid) {
        if (!d.nsets.count(r.nset)) fail("*RIGID BODY: node set '" + r.nset + "' does not exist");
        rbs.push_back({node(r.ref, "*RIGID BODY, REF NODE"), node(r.rot, "*RIGID BODY, ROT NODE")});
    }
    std::vector<int> slave_rb(N, -1);
    for (size_t b = 0; b < rbs.size(); b++)
        for (int k : nodes_of(d.rigid[b].nset, "*RIGID BODY")) {
            if (k == rbs[b].ref || k == rbs[b].rot) continue;
            if (slave_rb[k] >= 0 && slave_rb[k] != (int)b) fail("node " + std::to_string(m.nid[k]) + " belongs to two rigid bodies");
            slave_rb[k] = (int)b;
        }
    for (const auto &rb : rbs)
        if (slave_rb[rb.ref] >= 0 || slave_rb[rb.rot] >= 0) fail("a rigid body's reference or rotation node lies in another rigid body");
    m.qn.assign(N, -1);
    m.keep.reserve(N);
    for (int k = 0; k < N; k++)
        if (slave_rb[k] < 0) {
            m.qn[k] = (int)m.keep.size();
            m.keep.push_back(k);
        }
    m.nq_nodes = (int)m.keep.size();
    for (int k = 0; k < N; k++)
        if (slave_rb[k] >= 0) {
            const RB &rb = rbs[slave_rb[k]];
            Model::Slave s;
            s.ref_q = m.qn[rb.ref];
            s.rot_q = m.qn[rb.rot];
            s.node = k;
            for (int i = 0; i < 3; i++) s.r[i] = m.X[3 * (size_t)k + i] - m.X[3 * (size_t)rb.ref + i];
            m.slave_of[k] = (int)m.slaves.size();
            m.slaves.push_back(s);
        }
    m.is_rot.assign(m.nq_nodes, 0);
    for (const auto &rb : rbs) m.is_rot[m.qn[rb.rot]] = 1;

    // supports; a node that no element uses and that carries no rigid body has no stiffness
    m.fixed.assign((size_t)m.nq(), 0);
    for (const auto &b : d.bound)
        for (int k : nodes_of(b.name, "*BOUNDARY")) {
            if (m.qn[k] < 0) { held_by_body(d, "*BOUNDARY"); continue; }
            for (int dof = b.a; dof <= std::min(b.b, 3); dof++)
                if (dof >= 1) m.fixed[3 * (size_t)m.qn[k] + dof - 1] = 1;
        }
    std::vector<char> used = used_nodes();
    for (const auto &rb : rbs) used[rb.ref] = used[rb.rot] = 1;
    mark_unused(used);
    }

    // If unused nodes exist and there are no *EQUATIONs, fix them immediately.
    // When both unused nodes and *EQUATIONs exist, defer fixing unused nodes until after eliminating
    // zero-stiffness auxiliary pilot DOFs (e.g. distributing remote loads whose *CLOAD acts on pilot nodes).
    const bool check_pilots = !m.unused_q.empty() && !d.eq.empty();
    if (!m.unused_q.empty() && !check_pilots) {
        for (int p = 0; p < m.nq_nodes; p++)
            if (m.unused_q[p]) { m.fixed[3 * (size_t)p] = 1; m.fixed[3 * (size_t)p + 1] = 1; m.fixed[3 * (size_t)p + 2] = 1; }
    }

    // Resolve *TRANSFORM onto m.node_Q (9 doubles per q-node, column-major [e1, e2, e3])
    if (!d.transforms.empty()) {
        m.has_transform = true;
        m.node_Q.global(m.nq_nodes);
        auto cross3_t = [](const double a[3], const double b[3], double c[3]) {
            c[0] = a[1] * b[2] - a[2] * b[1];
            c[1] = a[2] * b[0] - a[0] * b[2];
            c[2] = a[0] * b[1] - a[1] * b[0];
        };
        auto norm3_t = [](double v[3]) -> double {
            const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if (l > 0.0) { v[0] /= l; v[1] /= l; v[2] /= l; }
            return l;
        };
        for (const auto &tr : d.transforms) {
            if (!tr.cylindrical) {
                double e1[3] = {tr.a[0], tr.a[1], tr.a[2]};
                if (!(norm3_t(e1) > 1e-15)) fail("*TRANSFORM, TYPE=R: point a must be non-zero");
                const double dot_ab = tr.b[0] * e1[0] + tr.b[1] * e1[1] + tr.b[2] * e1[2];
                double e2[3] = {tr.b[0] - dot_ab * e1[0], tr.b[1] - dot_ab * e1[1], tr.b[2] - dot_ab * e1[2]};
                if (!(norm3_t(e2) > 1e-15)) fail("*TRANSFORM, TYPE=R: points a and b must not be collinear");
                double e3[3];
                cross3_t(e1, e2, e3);
                for (int k : nodes_of(tr.nset, "*TRANSFORM")) {
                    const int qk = m.qn[k];
                    if (qk < 0) { held_by_body(d, "*TRANSFORM"); continue; }
                    double *Q = m.node_Q.own((size_t)qk);
                    Q[0] = e1[0]; Q[1] = e1[1]; Q[2] = e1[2];
                    Q[3] = e2[0]; Q[4] = e2[1]; Q[5] = e2[2];
                    Q[6] = e3[0]; Q[7] = e3[1]; Q[8] = e3[2];
                }
            } else {
                double e3[3] = {tr.b[0] - tr.a[0], tr.b[1] - tr.a[1], tr.b[2] - tr.a[2]};
                if (!(norm3_t(e3) > 1e-15)) fail("*TRANSFORM, TYPE=C: axis points a and b must be distinct");
                for (int k : nodes_of(tr.nset, "*TRANSFORM")) {
                    const int qk = m.qn[k];
                    if (qk < 0) { held_by_body(d, "*TRANSFORM"); continue; }
                    const double *x = &m.X[3 * (size_t)k];
                    const double dx[3] = {x[0] - tr.a[0], x[1] - tr.a[1], x[2] - tr.a[2]};
                    const double dlen = std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                    const double proj = dx[0] * e3[0] + dx[1] * e3[1] + dx[2] * e3[2];
                    double e1[3] = {dx[0] - proj * e3[0], dx[1] - proj * e3[1], dx[2] - proj * e3[2]};
                    const double rlen = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
                    if (rlen > 1e-12 * std::max(1.0, dlen)) {
                        e1[0] /= rlen; e1[1] /= rlen; e1[2] /= rlen;
                    } else {
                        const double ref[3] = {std::fabs(e3[0]) < 0.9 ? 1.0 : 0.0,
                                               std::fabs(e3[0]) < 0.9 ? 0.0 : 1.0, 0.0};
                        const double rp = ref[0] * e3[0] + ref[1] * e3[1] + ref[2] * e3[2];
                        e1[0] = ref[0] - rp * e3[0]; e1[1] = ref[1] - rp * e3[1]; e1[2] = ref[2] - rp * e3[2];
                        norm3_t(e1);
                    }
                    double e2[3];
                    cross3_t(e3, e1, e2);
                    double *Q = m.node_Q.own((size_t)qk);
                    Q[0] = e1[0]; Q[1] = e1[1]; Q[2] = e1[2];
                    Q[3] = e2[0]; Q[4] = e2[1]; Q[5] = e2[2];
                    Q[6] = e3[0]; Q[7] = e3[1]; Q[8] = e3[2];
                }
            }
        }
    }

    lap("rigid bodies + supports");
    // materials, per-element sections, step BCs and *DLOAD (fast path skips per-element maps on single-material linear decks)
    {
        // Bulk over shear modulus above which the pressure of rubber is a field of its own (nu about 0.48): the plain element
        // locks there, below it both give the same
        constexpr double ONE_PRESSURE = 25.0;
        const bool heat = std::any_of(d.step_opts.begin(), d.step_opts.end(), [](const auto &so) { return so.has_temperature; });
        bool law_steps = false; // orthotropic and temperature-dependent *ELASTIC: a step that AnisoContributor cannot do
        for (const auto &so : d.step_opts) law_steps = law_steps || so.nlgeom || (so.perturbation && (so.is_frequency || so.is_buckle));
        // Modes or buckling factors about a step without NLGEOM: the stress of the small strain with F = I + grad u, which
        // the kernels have for elastic material only
        bool small_base = false;
        for (size_t s = 1; s < d.step_opts.size(); s++) {
            const auto &so = d.step_opts[s];
            if (so.perturbation && (so.is_frequency || so.is_buckle)) small_base = small_base || !d.step_opts[s - 1].nlgeom;
        }
        m.materials.reserve(d.materials.size());
        std::unordered_map<std::string, int> mat_by_name;
        for (size_t i = 0; i < d.materials.size(); i++) {
            const auto &dm = d.materials[i];
            Model::MatProps mp;
            mp.name = dm.name;
            mp.has_density = dm.has_density;
            mp.density = dm.density;
            mp.damp_alpha = dm.damp_alpha;
            mp.damp_beta = dm.damp_beta;
            mp.has_plastic = dm.has_plastic;
            mp.has_expansion = dm.has_expansion;
            mp.exp_type = dm.exp_type;
            mp.exp_zero = dm.exp_zero;
            mp.expansion = dm.expansion;
            if (dm.has_hyperelastic) {
                mp.is_hyperelastic = true;
                mp.C10 = dm.C10;
                mp.D1 = dm.D1;
                mp.mu = 2.0 * dm.C10;
                const double K0 = 2.0 / dm.D1;
                mp.one_pressure = K0 > ONE_PRESSURE * mp.mu;
                const bool grows = heat && mp.has_expansion;
                if (grows && mp.exp_type != 0)
                    fail("*EXPANSION, TYPE=ORTHO or ANISO with *HYPERELASTIC (material '" + mp.name + "') is not handled: rubber expands the same in all directions");
                if (grows && std::any_of(d.step_opts.begin(), d.step_opts.end(), [](const auto &so) { return so.is_buckle && !so.perturbation; }))
                    fail("*BUCKLE of rubber with *EXPANSION (material '" + mp.name + "') is handled only with *STEP, PERTURBATION after a *STATIC step that brings the temperature");
                if (mp.one_pressure || dm.hyper_law != Deck::Material::NEO_HOOKE || grows) { // the kernels know no expansion of rubber
                    mp.law = Model::MatProps::RUBBER;
                    mp.hyper_law = dm.hyper_law;
                    mp.hyp = dm.hyp;
                    mp.hyp_D = dm.hyp_D;
                    if (mp.one_pressure) mp.D1 = 2.0 / (ONE_PRESSURE * mp.mu); // the stiff volume part is all in the law
                }
                mp.lam = K0 - (2.0 / 3.0) * mp.mu;
                mp.E = 9.0 * K0 * mp.mu / (3.0 * K0 + mp.mu);
                mp.nu = (3.0 * K0 - 2.0 * mp.mu) / (2.0 * (3.0 * K0 + mp.mu));
            } else if (dm.has_elastic) {
                mp.E = dm.E;
                mp.nu = dm.nu;
                mp.elastic_type = dm.elastic_type;
                mp.elastic = dm.elastic;
                if (mp.has_plastic && mp.elastic_type) fail("*PLASTIC with an orthotropic or anisotropic *ELASTIC (material '" + mp.name + "') is not handled");
                if (dm.hardening == Deck::Material::COMBINED && dm.cyclic.empty()) fail("*PLASTIC, HARDENING=COMBINED without *CYCLIC HARDENING (material '" + mp.name + "')");
                if (mp.has_plastic && (dm.hardening != Deck::Material::ISOTROPIC || dm.curve.size() > 1 || !mp.elastic.empty() || small_base)) {
                    mp.law = Model::MatProps::PLASTIC;
                    mp.has_plastic = false; // the kernels see an elastic material
                    mp.hardening = dm.hardening;
                    mp.curve = dm.curve;
                    mp.cyclic = dm.cyclic;
                } else if (mp.has_plastic) mp.plastic = dm.curve[0].pts;
                else if (!mp.elastic.empty() && law_steps) mp.law = Model::MatProps::ELASTIC;
                mp.lam = dm.E * dm.nu / ((1.0 + dm.nu) * (1.0 - 2.0 * dm.nu));
                mp.mu = dm.E / (2.0 * (1.0 + dm.nu));
            }
            mat_by_name[mp.name] = (int)i;
            m.materials.push_back(std::move(mp));
        }
        bool any_dload = false, any_step_bc = false, any_op_new = false, any_nlgeom = false, any_mc = false;
        for (const auto &so : d.step_opts) {
            if (so.nlgeom) any_nlgeom = true;
            if (!so.model_changes.empty()) any_mc = true;
            if (!so.dloads.empty()) any_dload = true;
            if (!so.bound.empty() || so.bc_op_new) any_step_bc = true;
            if (so.bc_op_new) any_op_new = true;
        }
        bool any_nonzero_model_bc = false;
        for (const auto &b : d.bound)
            if (b.has_val && b.val != 0.0) { any_nonzero_model_bc = true; break; }
        const bool multi_or_special_mat = (m.materials.size() > 1) ||
                                          (!m.materials.empty() && (m.materials[0].is_hyperelastic || m.materials[0].has_plastic));
        bool any_orient = false;
        for (const auto &sec : d.sections) any_orient = any_orient || !sec.orientation.empty();
        auto elems_of = [&](const std::string &name, const char *what) -> std::vector<int> {
            std::vector<int> out;
            for_each_elem(name, what, [&](int e) { out.push_back(e); });
            return out;
        };
        if (multi_or_special_mat || d.sections.size() > 1) {
            const auto [first_mi, all_same] = assign_sections(mat_by_name, [&](int mi) { return d.materials[mi].has_elastic || d.materials[mi].has_hyperelastic; }, "*ELASTIC or *HYPERELASTIC");
            for (const int mi : m.elem_mat) {
                if (m.materials[mi].is_hyperelastic) m.has_hyperelastic = true;
                if (m.materials[mi].has_plastic) m.has_plastic = true;
            }
            m.single_material = all_same && first_mi >= 0 && !m.materials[first_mi].is_hyperelastic && !m.materials[first_mi].has_plastic;
            if (first_mi >= 0) {
                m.E = m.materials[first_mi].E; m.nu = m.materials[first_mi].nu;
                m.lam = m.materials[first_mi].lam; m.mu = m.materials[first_mi].mu;
            }
            if (m.single_material) {
                if (first_mi > 0) m.materials[0] = m.materials[first_mi];
                NoInitVec<int>().swap(m.elem_mat);
            }
        } else {
            // Single elastic material: validate section references if given, keep elem_mat empty
            for (const auto &sec : d.sections) {
                if (!mat_by_name.count(sec.material)) fail("*SOLID SECTION: material '" + sec.material + "' does not exist");
            }
            m.single_material = true;
        }
        if (any_orient) {
            m.orientations = d.orientations;
            m.elem_orient.assign((size_t)m.n_elems, -1);
            for (const auto &sec : d.sections) {
                if (sec.orientation.empty()) continue;
                const auto it = std::find_if(d.orientations.begin(), d.orientations.end(), [&](const auto &o) { return o.name == sec.orientation; });
                if (it == d.orientations.end()) fail("*SOLID SECTION: orientation '" + sec.orientation + "' does not exist");
                for (int e : elems_of(sec.elset, "*SOLID SECTION")) m.elem_orient[(size_t)e] = (int)(it - d.orientations.begin());
            }
        }
        auto seen = [&](const Model::MatProps &mp) {
            m.has_law = m.has_law || mp.law != Model::MatProps::KERNEL;
            m.has_aniso = m.has_aniso || (mp.law == Model::MatProps::KERNEL && !mp.elastic.empty());
        };
        if (m.single_material) { if (!m.materials.empty()) seen(m.materials[0]); }
        else {
            std::vector<char> used(m.materials.size(), 0);
            for (int e = 0; e < m.n_elems; e++) used[(size_t)m.elem_mat[e]] = 1;
            int n_used = 0;
            double lo = INFINITY, hi = 0.0;
            for (size_t k = 0; k < used.size(); k++) {
                if (!used[k]) continue;
                seen(m.materials[k]);
                n_used++;
                lo = std::min(lo, m.materials[k].mu);
                hi = std::max(hi, m.materials[k].mu);
            }
            // The OpenCL operator holds one byte an element for the material. Stiff bodies on ones 500 times softer (soft_ratio in
            // nonlinear.cpp) stay with the general solver, which has a coarse factor for them.
            m.linear_mats = mfop_skip_pack() && !m.has_law && !m.has_aniso && !m.has_hyperelastic && !m.has_plastic && n_used <= 256 && lo > 0.0 && hi < 500.0 * lo;
        }
        if (m.has_plastic || std::any_of(m.materials.begin(), m.materials.end(), [](const auto &mp) { return mp.law == Model::MatProps::PLASTIC; })) {
            for (const auto &sec : d.sections) m.bodies.push_back(sec.elset);
            if (m.bodies.empty()) m.bodies.push_back("ALL");
            if (m.bodies.size() > 1) {
                m.elem_body.assign((size_t)m.n_elems, 0);
                for (size_t b = 0; b < m.bodies.size(); b++) for (int e : elems_of(m.bodies[b], "*SOLID SECTION")) m.elem_body[(size_t)e] = (int)b;
            }
            m.elem_id.resize((size_t)m.n_elems);
            for (int e = 0; e < m.n_elems; e++) m.elem_id[(size_t)e] = d.eid[(size_t)m.elem_order[e]];
        }
        if (m.has_aniso || m.has_law)
            for (const auto &so : d.step_opts) {
                if (!so.model_changes.empty()) fail("*MODEL CHANGE with this material (orthotropic or temperature-dependent *ELASTIC, kinematic, combined or temperature-dependent *PLASTIC, *HYPERELASTIC other than NEO HOOKE or with heat expansion) is not handled");
            }

        // Step metadata, prescribed *BOUNDARY values, and *DLOADs
        m.has_nlgeom = any_nlgeom;
        m.has_dload = any_dload;
        m.has_nonzero_bc = any_nonzero_model_bc;
        m.step_data.resize(d.steps.size());
        std::vector<char> unused_fixed;
        if (any_op_new) {
            unused_fixed.assign((size_t)m.nq(), 0);
            std::vector<char> used = used_nodes();
            for (const auto &s : m.slaves) { used[m.keep[s.ref_q]] = 1; used[m.keep[s.rot_q]] = 1; }
            for (int k = 0; k < N; k++)
                if (!used[k] && m.qn[k] >= 0)
                    for (int i = 0; i < 3; i++) unused_fixed[3 * (size_t)m.qn[k] + i] = 1;
        }
        bool any_amp_bc = false;
        for (const auto &b : d.bound) if (!b.amp.empty()) { any_amp_bc = true; break; }
        if (!any_amp_bc)
            for (const auto &so : d.step_opts)
                for (const auto &b : so.bound) if (!b.amp.empty()) { any_amp_bc = true; break; }
        std::vector<char> cur_fixed = m.fixed;
        Vec cur_u_bc;
        std::vector<int> cur_u_bc_amp;
        std::vector<char> cur_hold;    // *BOUNDARY, FIXED dofs in force: they keep the displacement the last step ended with
        for (const auto &so : d.step_opts)
            for (const auto &b : so.bound)
                if (b.hold) {
                    if (any_mc) fail("*BOUNDARY, FIXED together with *MODEL CHANGE is not handled");
                    if (cur_hold.empty()) cur_hold.assign((size_t)m.nq(), 0);
                }
        if (any_nonzero_model_bc || any_step_bc || any_amp_bc) {
            cur_u_bc.assign((size_t)m.nq(), 0.0);
            if (any_amp_bc) cur_u_bc_amp.assign((size_t)m.nq(), -1);
            for (const auto &b : d.bound) {
                const int ai = resolve_amp(b.amp, "*BOUNDARY");
                if (!b.has_val && ai < 0) continue;
                for (int k : nodes_of(b.name, "*BOUNDARY")) {
                    if (m.qn[k] < 0) { held_by_body(d, "*BOUNDARY"); continue; }
                    for (int dof = b.a; dof <= std::min(b.b, 3); dof++)
                        if (dof >= 1) {
                            const size_t idx = 3 * (size_t)m.qn[k] + dof - 1;
                            cur_u_bc[idx] = b.has_val ? b.val : 0.0;
                            if (any_amp_bc) cur_u_bc_amp[idx] = ai;
                        }
                }
            }
        }
        // *DLOAD carry-over between general steps, as in CalculiX: a load holds into later steps (OP=MOD, the
        // default) until OP=NEW removes all of them. The first row of a step on a key replaces the carried value;
        // further rows on the same key in that step add to it. Keys: (element, face) for P1..P4, and
        // (target element/elset name, unit direction) for GRAV and CENTRIF, with the axis point for CENTRIF (ccx keeps a separate gravity load per set and
        // direction, so GRAV on one element does not replace GRAV on a set that holds it). Perturbation steps
        // apply only their own loads and leave this running state alone.
        struct RunP { double p; int amp; };
        std::map<std::pair<int, int>, RunP> run_p;
        struct GravKey { std::string target; double dir[3]; double org[3]; int rot; };
        std::vector<GravKey> grav_keys;                 // every GRAV and CENTRIF key seen so far; the index is its stable id
        struct RunG { int key; double val; int amp; };
        std::vector<RunG> run_g;
        auto grav_key_of = [&](const Deck::Dload &dl) -> int {
            const bool rot = dl.type == "CENTRIF";
            for (size_t i = 0; i < grav_keys.size(); i++) {
                const auto &gk = grav_keys[i];
                if (gk.target == dl.target && (gk.rot >= 0) == rot && std::fabs(gk.dir[0] - dl.dir[0]) < 1e-12 &&
                    std::fabs(gk.dir[1] - dl.dir[1]) < 1e-12 && std::fabs(gk.dir[2] - dl.dir[2]) < 1e-12 &&
                    gk.org[0] == dl.org[0] && gk.org[1] == dl.org[1] && gk.org[2] == dl.org[2])
                    return (int)i;
            }
            if (rot) m.rot_axes.push_back({{dl.org[0], dl.org[1], dl.org[2]}, {dl.dir[0], dl.dir[1], dl.dir[2]}});
            grav_keys.push_back({dl.target, {dl.dir[0], dl.dir[1], dl.dir[2]}, {dl.org[0], dl.org[1], dl.org[2]}, rot ? (int)m.rot_axes.size() - 1 : -1});
            return (int)grav_keys.size() - 1;
        };
        double t_accum = 0.0;
        int last_gen_step = -1;
        for (size_t s = 0; s < d.steps.size(); s++) {
            auto &sd = m.step_data[s];
            sd.t0 = t_accum;
            const bool is_pert = (s < d.step_opts.size() && d.step_opts[s].perturbation);
            sd.perturbation = is_pert;
            if (is_pert) m.has_perturbation = true;
            // For general step > 0, convert inherited STEP TIME BC amplitudes to held end-of-prev-step constants unless redefined below
            if (!is_pert && last_gen_step >= 0 && any_amp_bc) {
                const double prev_t0 = m.step_data[(size_t)last_gen_step].t0;
                const double prev_te = m.step_data[(size_t)last_gen_step].t_end;
                for (size_t i = 0; i < cur_u_bc_amp.size(); i++) {
                    const int ai = cur_u_bc_amp[i];
                    if (ai >= 0 && !m.amplitudes[ai].total_time) {
                        cur_u_bc[i] *= m.amplitudes[ai].eval(prev_te, prev_t0);
                        cur_u_bc_amp[i] = -1;
                    }
                }
            }
            // The same for carried *DLOADs: a STEP TIME amplitude holds its end-of-step value, TOTAL TIME stays live.
            // A perturbation step sees (and changes) the same running load state as a general step, as in ccx.
            if (last_gen_step >= 0) {
                const double prev_t0 = m.step_data[(size_t)last_gen_step].t0;
                const double prev_te = m.step_data[(size_t)last_gen_step].t_end;
                for (auto &kv : run_p)
                    if (kv.second.amp >= 0 && !m.amplitudes[kv.second.amp].total_time) {
                        kv.second.p *= m.amplitudes[kv.second.amp].eval(prev_te, prev_t0);
                        kv.second.amp = -1;
                    }
                for (auto &g : run_g)
                    if (g.amp >= 0 && !m.amplitudes[g.amp].total_time) {
                        g.val *= m.amplitudes[g.amp].eval(prev_te, prev_t0);
                        g.amp = -1;
                    }
            }
            if (s < d.step_opts.size()) {
                const auto &so = d.step_opts[s];
                sd.nlgeom = so.nlgeom;
                sd.direct = so.direct;
                sd.is_frequency = so.is_frequency;
                sd.freq_nev = so.freq_nev;
                sd.freq_fmin = so.freq_fmin;
                sd.freq_fmax = so.freq_fmax;
                sd.freq_storage = so.freq_storage;
                if (so.is_frequency || so.dynamic) {
                    const std::string card = so.is_frequency ? "*FREQUENCY" : "*DYNAMIC";
                    if (m.single_material) {
                        if (m.materials.empty() || !m.materials[0].has_density || !(m.materials[0].density > 0.0))
                            fail(card + " requires a positive *DENSITY on every material");
                    } else {
                        std::vector<char> used_mat(m.materials.size(), 0);
                        for (int e = 0; e < m.n_elems; e++) used_mat[m.elem_mat[e]] = 1;
                        for (size_t mi = 0; mi < m.materials.size(); mi++) {
                            if (used_mat[mi] && (!m.materials[mi].has_density || !(m.materials[mi].density > 0.0)))
                                fail(card + " requires a positive *DENSITY on material '" + m.materials[mi].name + "'");
                        }
                    }
                }
                if (so.is_frequency) m.has_frequency = true;
                sd.dynamic = so.dynamic;
                sd.out_freq = so.out_freq;
                if (so.dynamic) {
                    m.has_dynamic = true;
                    for (const auto &o : d.step_opts)
                        if (o.is_frequency || o.is_buckle || !o.model_changes.empty())
                            fail(std::string("*DYNAMIC together with ") + (o.is_frequency ? "*FREQUENCY" : o.is_buckle ? "*BUCKLE" : "*MODEL CHANGE") + " is not handled");
                    sd.out_times = result_times(d, so, sd.t0);
                }
                sd.is_buckle = so.is_buckle;
                sd.buckle_nev = so.buckle_nev;
                sd.buckle_acc = so.buckle_acc;
                if (so.is_buckle) m.has_buckle = true;
                sd.max_inc = so.max_inc;
                sd.dt0 = so.dt0;
                sd.t_end = so.t_end;
                sd.dt_min = so.dt_min;
                sd.dt_max = so.dt_max;
                if (is_pert) {
                    // Perturbation step: inherit cur_fixed (unless OP=NEW), default incremental BC = 0,
                    // apply explicit step BCs, and do NOT mutate cur_fixed/cur_u_bc for subsequent general steps
                    // (t_accum still advances below by sd.t_end to match ccx total/FRD time).
                    std::vector<char> pert_fixed = so.bc_op_new ? unused_fixed : cur_fixed;
                    Vec pert_u_bc;
                    if (!so.bound.empty()) pert_u_bc.assign((size_t)m.nq(), 0.0);
                    for (const auto &b : so.bound) {
                        const int ai = resolve_amp(b.amp, "*BOUNDARY");
                        const double av = (ai >= 0) ? m.amplitudes[ai].eval(sd.t_end > 0.0 ? sd.t_end : 1.0, sd.t0) : 1.0;
                        for (int k : nodes_of(b.name, "*BOUNDARY")) {
                            if (m.qn[k] < 0) { held_by_body(d, "*BOUNDARY"); continue; }
                            for (int dof = b.a; dof <= std::min(b.b, 3); dof++)
                                if (dof >= 1) {
                                    const size_t idx = 3 * (size_t)m.qn[k] + dof - 1;
                                    pert_fixed[idx] = 1;
                                    pert_u_bc[idx] = (b.has_val ? b.val : 0.0) * av;
                                }
                        }
                    }
                    if (pert_fixed != m.fixed) { sd.has_step_bc = true; sd.fixed = std::move(pert_fixed); m.has_step_bc = true; }
                    bool any_nz = false;
                    for (double v : pert_u_bc) if (v != 0.0) { any_nz = true; break; }
                    if (any_nz) { sd.u_bc = std::move(pert_u_bc); m.has_nonzero_bc = true; }
                } else {
                    if (so.bc_op_new) {
                        cur_fixed = unused_fixed;
                        std::fill(cur_u_bc.begin(), cur_u_bc.end(), 0.0);
                        if (any_amp_bc) std::fill(cur_u_bc_amp.begin(), cur_u_bc_amp.end(), -1);
                        std::fill(cur_hold.begin(), cur_hold.end(), 0);
                    }
                    for (const auto &b : so.bound) {
                        const int ai = resolve_amp(b.amp, "*BOUNDARY");
                        for (int k : nodes_of(b.name, "*BOUNDARY")) {
                            if (m.qn[k] < 0) { held_by_body(d, "*BOUNDARY"); continue; }
                            for (int dof = b.a; dof <= std::min(b.b, 3); dof++)
                                if (dof >= 1) {
                                    const size_t idx = 3 * (size_t)m.qn[k] + dof - 1;
                                    cur_fixed[idx] = 1;
                                    cur_u_bc[idx] = b.has_val ? b.val : 0.0;
                                    if (any_amp_bc) cur_u_bc_amp[idx] = ai;
                                    if (!cur_hold.empty()) cur_hold[idx] = b.hold;
                                }
                        }
                    }
                    if (any_nonzero_model_bc || any_step_bc || any_amp_bc) {
                        bool diff_fix = (cur_fixed != m.fixed);
                        if (diff_fix) { sd.has_step_bc = true; sd.fixed = cur_fixed; m.has_step_bc = true; }
                        bool any_nz = false, any_a = false;
                        for (double v : cur_u_bc) if (v != 0.0) { any_nz = true; break; }
                        if (any_amp_bc) for (int ai : cur_u_bc_amp) if (ai >= 0) { any_a = true; break; }
                        if (any_nz || any_a) { sd.u_bc = cur_u_bc; m.has_nonzero_bc = true; }
                        if (any_a) sd.u_bc_amp = cur_u_bc_amp;
                        if (std::find(cur_hold.begin(), cur_hold.end(), 1) != cur_hold.end()) sd.hold = cur_hold;
                    }
                }
                auto push_grav = [&](const GravKey &gk, double val, int ai, int key) {
                    if (gk.rot >= 0 && sd.nlgeom) m.has_spin_large = true;
                    const double *dir = gk.dir;
                    for (int e : elems_of(gk.target, "*DLOAD")) {
                        const int mi = m.single_material ? 0 : m.elem_mat[e];
                        const auto &mp = m.materials[mi];
                        if (!mp.has_density) fail(std::string("*DLOAD, ") + (gk.rot < 0 ? "GRAV" : "CENTRIF") + " requires *DENSITY on material '" + mp.name + "'");
                        const double g = mp.density * val;
                        if (gk.rot < 0) sd.grav_loads.push_back({e, {g * dir[0], g * dir[1], g * dir[2]}, ai, key});
                        else sd.grav_loads.push_back({e, {g, 0.0, 0.0}, ai, key, gk.rot});
                    }
                };
                {
                    // A *BUCKLE step applies only its own *DLOAD rows: they are the reference load that the buckling
                    // factor scales (ccx parity, see test_buckle.py), so it neither sees nor changes the running state.
                    std::map<std::pair<int, int>, RunP> own_p;
                    std::vector<RunG> own_g;
                    auto &cur_p = so.is_buckle ? own_p : run_p;
                    auto &cur_g = so.is_buckle ? own_g : run_g;
                    if (so.dload_op_new) { cur_p.clear(); cur_g.clear(); }
                    std::set<std::pair<int, int>> seen_p;
                    std::set<int> seen_g;
                    for (const auto &dl : so.dloads) {
                        const int ai = resolve_amp(dl.amp, "*DLOAD");
                        if (dl.type == "P1" || dl.type == "P2" || dl.type == "P3" || dl.type == "P4") {
                            const int face = dl.type[1] - '1';
                            for (int e : elems_of(dl.target, "*DLOAD")) {
                                const std::pair<int, int> key(e, face);
                                auto it = cur_p.find(key);
                                if (it == cur_p.end() || seen_p.insert(key).second) {
                                    seen_p.insert(key);
                                    cur_p[key] = {dl.val, ai};
                                } else {
                                    it->second.p += dl.val;
                                    it->second.amp = ai;
                                }
                            }
                        } else if (dl.type == "GRAV" || dl.type == "CENTRIF") {
                            elems_of(dl.target, "*DLOAD");   // checks the target now
                            const int key = grav_key_of(dl);
                            auto it = std::find_if(cur_g.begin(), cur_g.end(), [&](const RunG &g) { return g.key == key; });
                            if (it == cur_g.end()) { cur_g.push_back({key, dl.val, ai}); seen_g.insert(key); }
                            else if (seen_g.insert(key).second) { it->val = dl.val; it->amp = ai; }
                            else { it->val += dl.val; it->amp = ai; }
                        }
                    }
                    for (const auto &kv : cur_p) sd.face_loads.push_back({kv.first.first, kv.first.second, kv.second.p, kv.second.amp});
                    for (const auto &g : cur_g) push_grav(grav_keys[(size_t)g.key], g.val, g.amp, g.key);
                }
            }
            t_accum += (sd.t_end > 0.0 ? sd.t_end : 1.0);
            if (!is_pert) {
                last_gen_step = (int)s;
            }
        }

        // *TEMPERATURE: nodal temperatures at the end of each step. They hold into later steps; OP=NEW starts from
        // the initial temperatures. StepData::T stays empty in a step without the card (the values hold).
        bool any_temp = false;
        for (const auto &so : d.step_opts) any_temp = any_temp || so.has_temperature;
        if ((m.has_aniso || m.has_law) && !d.init_temp.empty()) any_temp = true; // the constants follow the initial temperatures too
        if (any_temp) {
            if (d.init_temp.empty()) fail("*TEMPERATURE requires *INITIAL CONDITIONS, TYPE=TEMPERATURE");
            m.has_temperature = true;
            m.has_init_temp = true;
            m.T_init.assign((size_t)N, 0.0);
            for (const auto &ic : d.init_temp)
                for_each_node(ic.name, "*INITIAL CONDITIONS", [&](int k) { m.T_init[(size_t)k] = ic.val; });
            Vec cur = m.T_init;
            for (size_t s = 0; s < d.step_opts.size() && s < m.step_data.size(); s++) {
                const auto &so = d.step_opts[s];
                if (!so.has_temperature) continue;
                Vec nxt = so.temp_op_new ? m.T_init : cur;
                if (!so.temp_file.empty()) {
                    m.input_files.push_back(so.temp_file);
                    read_temperature_file(m, so.temp_file, so.temp_bstep, nxt);
                }
                for (const auto &tr : so.temperature)
                    for_each_node(tr.name, "*TEMPERATURE", [&](int k) { nxt[(size_t)k] = tr.val; });
                cur = std::move(nxt);
                m.step_data[s].T = cur;
            }
            // A temperature only matters to a material with *EXPANSION or with an *ELASTIC table by temperature
            auto uses_temp = [](const Model::MatProps &mp) { return mp.has_expansion || mp.elastic.size() > 1 || mp.curve.size() > 1 || mp.cyclic.size() > 1; };
            bool any_exp = false;
            if (m.single_material) any_exp = !m.materials.empty() && uses_temp(m.materials[0]);
            else for (int e = 0; e < m.n_elems && !any_exp; e++) any_exp = uses_temp(m.materials[(size_t)m.elem_mat[e]]);
            if (any_exp) m.has_eigenstrain = true;
        }
        // *INHERENT STRAIN: per-element targets of each step. Later rows and cards of a step win per element
        // (one entry per element, so a later RAMP= replaces an earlier one); OP=NEW resets the others to zero.
        {
            int struct_step = 0;
            std::vector<int> slot((size_t)m.n_elems, -1);
            for (size_t s = 0; s < d.step_opts.size() && s < m.step_data.size(); s++) {
                const auto &so = d.step_opts[s];
                if (!so.heat_transfer && !so.perturbation) struct_step++;
                if (!so.has_inherent) continue;
                auto &sd = m.step_data[s];
                m.has_eigenstrain = true;
                sd.elem_eigen_reset = so.inherent_op_new;
                sd.elem_eigen_reset_ramp = so.inherent_op_new_ramp;
                std::vector<Model::StepData::ElemEigen> ee;
                auto put = [&](int e, const double v[6], bool ramp) {
                    if (m.has_hyperelastic && m.materials[(size_t)m.elem_mat[(size_t)e]].is_hyperelastic) fail("*INHERENT STRAIN on an element of *HYPERELASTIC is not handled");
                    int &k = slot[(size_t)e];
                    if (k < 0) { k = (int)ee.size(); ee.emplace_back(); }
                    auto &x = ee[(size_t)k];
                    x.elem = e;
                    for (int c = 0; c < 6; c++) x.e[c] = v[c];
                    x.ramp = ramp;
                };
                for (const auto &card : so.inherent) {
                    if (!card.file.empty()) {
                        const std::string what = "*INHERENT STRAIN, FILE=" + card.file;
                        m.input_files.push_back(card.file);
                        for (const auto &r : read_fseig(card.file, card.file_step, struct_step))
                            put(find_elem(r.eid, what.c_str()), r.e, card.ramp);
                    } else {
                        for (const auto &row : card.rows)
                            for_each_elem(row.target, "*INHERENT STRAIN", [&](int e) { put(e, row.e, card.ramp); });
                    }
                }
                std::sort(ee.begin(), ee.end(), [](const auto &a, const auto &b) { return a.elem < b.elem; });
                for (const auto &x : ee) slot[(size_t)x.elem] = -1;
                sd.elem_eigen = std::move(ee);
            }
        }
        for (const auto &sd : m.step_data)
            if (!sd.elem_eigen.empty() || sd.elem_eigen_reset) m.has_eigenstrain = true;
        // *MODEL CHANGE, TYPE=ELEMENT: the element mask of each step. REMOVE switches the listed elements off and ADD
        // switches them on again, from this step on. A card that changes nothing (REMOVE of a removed element, ADD of
        // an active one) or lists an element twice is rejected, because ccx would switch the element the other way.
        // Nodes that only removed elements use keep the displacement of the previous step and take no *CLOAD: here
        // they become held fixed dofs (sd.hold).
        if (any_mc) {
            m.has_model_change = true;
            std::vector<char> active((size_t)m.n_elems, 1);
            std::vector<char> pinned(N, 0); // nodes springs and rigid bodies use: never dead
            for (const auto &sp : m.springs) {
                if (sp.n1 >= 0) pinned[sp.n1] = 1;
                if (sp.n2 >= 0) pinned[sp.n2] = 1;
            }
            for (const auto &sl : m.slaves) { pinned[m.keep[sl.ref_q]] = 1; pinned[m.keep[sl.rot_q]] = 1; }
            for (int k = 0; k < N; k++) if (m.slave_of[k] >= 0) pinned[k] = 1;
            std::vector<char> on_surf(N, 0), contact_elem; // *TIE / *CONTACT PAIR nodes, contact face elements
            for (const auto &tp : m.ties) {
                if (tp.slave >= 0) on_surf[tp.slave] = 1;
                for (int a = 0; a < 6; a++) if (tp.master[a] >= 0) on_surf[tp.master[a]] = 1;
            }
            if (!m.contacts.empty()) contact_elem.assign((size_t)m.n_elems, 0);
            for (const auto &cp : m.contacts)
                for (int si : {cp.slave_surf, cp.master_surf}) {
                    if (si < 0) continue;
                    const auto &sf = m.surfaces[(size_t)si];
                    for (int k : sf.nodes) on_surf[k] = 1;
                    for (const auto &f : sf.faces) {
                        if (f.elem >= 0) contact_elem[(size_t)f.elem] = 1;
                        for (int a = 0; a < 6; a++) if (f.nd[a] >= 0) on_surf[f.nd[a]] = 1;
                    }
                }
            std::vector<char> live(N);
            for (size_t s = 0; s < d.steps.size() && s < d.step_opts.size(); s++) {
                auto &sd = m.step_data[s];
                std::vector<char> flipped((size_t)m.n_elems, 0);
                for (const auto &mc : d.step_opts[s].model_changes)
                    for (const auto &t : mc.targets)
                        for (int e : elems_of(t, "*MODEL CHANGE")) {
                            const std::string eid = std::to_string(d.eid[(size_t)m.elem_order[e]]);
                            if (flipped[(size_t)e])
                                fail("*MODEL CHANGE: element " + eid + " is listed twice in step " + std::to_string(s + 1) +
                                     " (ccx would switch it back)");
                            if (mc.add == (active[(size_t)e] != 0))
                                fail("*MODEL CHANGE, " + std::string(mc.add ? "ADD" : "REMOVE") + ": element " + eid +
                                     " is already " + (mc.add ? "active" : "removed") + " (ccx would switch it " +
                                     (mc.add ? "off" : "back on") + ")");
                            flipped[(size_t)e] = 1;
                            active[(size_t)e] = mc.add ? 1 : 0;
                            if (mc.add) (mc.strain_free ? sd.added_strain_free : sd.added_with_strain).push_back(e);
                        }
                bool any_off = false;
                std::fill(live.begin(), live.end(), 0);
                for (int e = 0; e < m.n_elems; e++) {
                    if (!active[(size_t)e]) {
                        any_off = true;
                        if (!contact_elem.empty() && contact_elem[(size_t)e])
                            fail("*MODEL CHANGE: element " + std::to_string(d.eid[(size_t)m.elem_order[e]]) +
                                 " has a *CONTACT PAIR face; removing it is not handled");
                        continue;
                    }
                    for (int a = 0; a < 10; a++) live[m.tets[10 * (size_t)e + a]] = 1;
                }
                if (!any_off) continue;
                sd.elem_active = active;
                if (s > 0) sd.elem_active.share_if_same(m.step_data[s - 1].elem_active);
                std::vector<char> used(N, 0); // nodes any element uses: the others are fixed already
                for (int e = 0; e < m.n_elems; e++)
                    for (int a = 0; a < 10; a++) used[m.tets[10 * (size_t)e + a]] = 1;
                const std::vector<char> &sfix0 = sd.has_step_bc ? sd.fixed.get() : m.fixed;
                std::vector<char> hold((size_t)m.nq(), 0);
                bool any_hold = false;
                for (int k = 0; k < N; k++) {
                    if (live[k] || !used[k] || pinned[k] || m.qn[k] < 0) continue;
                    if (on_surf[k])
                        fail("*MODEL CHANGE: node " + std::to_string(m.nid[k]) +
                             " of a *TIE or *CONTACT PAIR surface is only used by removed elements; this is not handled");
                    for (int i = 0; i < 3; i++) {
                        const size_t idx = 3 * (size_t)m.qn[k] + (size_t)i;
                        if (!sfix0[idx]) { hold[idx] = 1; any_hold = true; }
                    }
                }
                if (!any_hold) continue;
                if (!sd.has_step_bc) { sd.fixed = m.fixed; sd.has_step_bc = true; m.has_step_bc = true; }
                {
                    std::vector<char> &fx = sd.fixed.mut();
                    for (size_t i = 0; i < hold.size(); i++) if (hold[i]) fx[i] = 1;
                }
                sd.hold = std::move(hold);
                if (s > 0) {
                    sd.fixed.share_if_same(m.step_data[s - 1].fixed);
                    sd.hold.share_if_same(m.step_data[s - 1].hold);
                }
            }
        }

        lap("materials + steps");
        // loads: restrict *CLOAD entries directly into f (single allocation, no double zero-fill).
        // *CLOAD carry-over between general steps, as in CalculiX: a nodal load holds into later steps (OP=MOD,
        // the default) until OP=NEW removes all of them. The first row of a step on a (node, dof) replaces the
        // carried value; further rows on it in that step add. A carried STEP TIME amplitude holds its end-of-step
        // value, a TOTAL TIME one stays live. The running state is kept per deck node and dof, before the step's
        // fixed dofs, rigid-body slaves and *TRANSFORM are applied, so each step projects it with its own sfix.
        // A perturbation step applies the running state with its own changes, and they persist into later steps
        // (ccx keeps one load state); only the STEP TIME freeze and the ramp start follow the last general step.
        // A *BUCKLE step is the exception: it applies only its own rows, which are the reference load that the
        // buckling factor scales (ccx parity, see test_buckle.py), and it neither sees nor changes the running state.
        // One entry per loaded (node, dof), found through a flat table over all of them: a load on a big face has
        // a row per node and step, and an ordered map took longer than the rest of the loads together.
        struct RunC { int k, dof; double v; int amp, step; };
        std::vector<int> slot_c; // 6 per deck node -> entry in the list of the step, -1 = none
        std::vector<RunC> run_c, own_c;
        auto clear_c = [&](std::vector<RunC> &l) {
            for (const RunC &e : l) slot_c[6 * (size_t)e.k + (size_t)e.dof] = -1;
            l.clear();
        };
        int last_gen_c = -1;
        for (size_t si = 0; si < d.steps.size(); si++) {
            const auto &st = d.steps[si];
            const bool is_pert_c = (si < m.step_data.size() && m.step_data[si].perturbation);
            const bool is_buckle_c = (si < d.step_opts.size() && d.step_opts[si].is_buckle);
            if (!is_buckle_c) {
                if (last_gen_c >= 0) {
                    const double prev_t0 = m.step_data[(size_t)last_gen_c].t0;
                    const double prev_te = m.step_data[(size_t)last_gen_c].t_end;
                    for (RunC &e : run_c)
                        if (e.amp >= 0 && !m.amplitudes[e.amp].total_time) {
                            e.v *= m.amplitudes[e.amp].eval(prev_te, prev_t0);
                            e.amp = -1;
                        }
                }
                if (si < d.step_opts.size() && d.step_opts[si].cload_op_new) clear_c(run_c);
                if (!is_pert_c) last_gen_c = (int)si;
            }
            auto &cur_c = is_buckle_c ? own_c : run_c;
            if (is_buckle_c) for (const RunC &e : run_c) slot_c[6 * (size_t)e.k + (size_t)e.dof] = -1;
            for (const auto &c : st) {
                const int ai = resolve_amp(c.amp, "*CLOAD");
                for (int k : nodes_of(c.name, "*CLOAD")) {
                    if (slot_c.empty()) slot_c.assign(6 * m.slave_of.size(), -1);
                    int &sl = slot_c[6 * (size_t)k + (size_t)(c.dof - 1)];
                    if (sl < 0) {
                        sl = (int)cur_c.size();
                        cur_c.push_back({k, c.dof - 1, c.v, ai, (int)si});
                    } else {
                        RunC &e = cur_c[(size_t)sl];
                        e.v = e.step == (int)si ? e.v + c.v : c.v;
                        e.amp = ai;
                        e.step = (int)si;
                    }
                }
            }
            const auto &sfix = (si < m.step_data.size() && m.step_data[si].has_step_bc) ? m.step_data[si].fixed.get() : m.fixed;
            Vec f((size_t)m.nq(), 0.0);
            std::map<int, Vec> amp_f;
            std::vector<char> has_amp_dof;
            auto accum_cload = [&](int k, int dof, double v, Vec &dst, int amp) {
                const bool mark_amp = amp >= 0;
                {
                    if (m.qn[k] >= 0) {
                        const size_t idx = 3 * (size_t)m.qn[k] + (size_t)dof;
                        if (!sfix[idx]) { dst[idx] += v; if (mark_amp) has_amp_dof[idx] = 1; }
                    } else {
                        not_turned(d, m.nid[k], "*CLOAD");
                        if (m.has_nlgeom || m.has_hyperelastic) { // the solver takes the lever as it is then
                            if (is_buckle_c || si >= m.step_data.size()) fail("*CLOAD on a node of a rigid body is not handled in a *BUCKLE step of a model with NLGEOM: put the force on its reference node");
                            m.step_data[si].slave_loads.push_back({m.slave_of[k], dof, v, amp});
                            return;
                        }
                        const Model::Slave &s = m.slaves[m.slave_of[k]];
                        double fg[3] = {0.0, 0.0, 0.0};
                        fg[dof] = v;
                        double mg[3] = {
                            s.r[1] * fg[2] - s.r[2] * fg[1],
                            s.r[2] * fg[0] - s.r[0] * fg[2],
                            s.r[0] * fg[1] - s.r[1] * fg[0]
                        };
                        double fl[3] = {fg[0], fg[1], fg[2]}, ml[3] = {mg[0], mg[1], mg[2]};
                        if (m.has_transform) {
                            u_to_q(&m.node_Q[9 * (size_t)s.ref_q], fg, fl);
                            u_to_q(&m.node_Q[9 * (size_t)s.rot_q], mg, ml);
                        }
                        const size_t ia = 3 * (size_t)s.ref_q, it = 3 * (size_t)s.rot_q;
                        for (int c_i = 0; c_i < 3; c_i++) {
                            if (fl[c_i] != 0.0 && !sfix[ia + (size_t)c_i]) { dst[ia + (size_t)c_i] += fl[c_i]; if (mark_amp) has_amp_dof[ia + (size_t)c_i] = 1; }
                            if (ml[c_i] != 0.0 && !sfix[it + (size_t)c_i]) { dst[it + (size_t)c_i] += ml[c_i]; if (mark_amp) has_amp_dof[it + (size_t)c_i] = 1; }
                        }
                    }
                }
            };
            for (const RunC &e : cur_c) {
                const int ai = e.amp;
                if (ai < 0) {
                    accum_cload(e.k, e.dof, e.v, f, -1);
                } else {
                    if (has_amp_dof.empty()) has_amp_dof.assign((size_t)m.nq(), 0);
                    auto &af = amp_f[ai];
                    if (af.empty()) af.assign((size_t)m.nq(), 0.0);
                    accum_cload(e.k, e.dof, e.v, af, ai);
                }
            }
            if (is_buckle_c) {
                clear_c(own_c);
                for (size_t i = 0; i < run_c.size(); i++) slot_c[6 * (size_t)run_c[i].k + (size_t)run_c[i].dof] = (int)i;
            }
            if (!amp_f.empty() && si < m.step_data.size()) {
                auto &sd = m.step_data[si];
                sd.cload_has_amp = std::move(has_amp_dof);
                for (auto &kv : amp_f) sd.amp_cloads.push_back({kv.first, std::move(kv.second)});
            }
            // A step with no concentrated load keeps an empty F (zero load) while the model is built: an AM build
            // of 100 steps at 577k dofs would hold 100 zero vectors (470 MB). The end of build_model gives them
            // back their nq zeros unless only the general solver reads F (it takes empty as zero load).
            bool any_f = false;
            for (double v : f) if (v != 0.0) { any_f = true; break; }
            if (!any_f) Vec().swap(f);
            m.F.push_back(std::move(f));
        }
    }

    lap("nodal loads");
    // equations: rows on q (eliminating zero-stiffness pilot DOFs when present)
    // A row is a list by dof, each dof once: the average over a face has thousands of terms.
    typedef std::vector<std::pair<int, double>> EqRow;
    auto ordered = [](EqRow &row) {
        auto less = [](const auto &a, const auto &b) { return a.first < b.first; };
        if (!std::is_sorted(row.begin(), row.end(), less)) std::stable_sort(row.begin(), row.end(), less);
        size_t n = 0;
        for (size_t i = 0; i < row.size();) {
            auto t = row[i++];
            for (; i < row.size() && row[i].first == t.first; i++) t.second += row[i].second;
            if (t.second != 0.0) row[n++] = t;
        }
        row.resize(n);
    };
    auto eq_row = [&](const auto &e) { // one *EQUATION in the q-dofs, ordered
        EqRow row;
        row.reserve(e.node.size());
        for (size_t t = 0; t < e.node.size(); t++) {
            int k = node(e.node[t], "*EQUATION"), i = e.dof[t] - 1;
            double c = e.coef[t];
            if (m.qn[k] >= 0) row.push_back({3 * m.qn[k] + i, c});
            else {
                if (m.has_nlgeom) fail("*EQUATION with a node of a rigid body is not handled with NLGEOM");
                not_turned(d, m.nid[k], "*EQUATION");
                const Model::Slave &s = m.slaves[m.slave_of[k]];
                double W[9];
                cross_mat(s.r, W);
                row.push_back({3 * s.ref_q + i, c});
                for (int j = 0; j < 3; j++)
                    if (W[3 * i + j] != 0) row.push_back({3 * s.rot_q + j, c * W[3 * i + j]});
            }
        }
        ordered(row);
        return row;
    };
    if (!check_pilots) {
        for (const auto &e : d.eq) {
            EqRow row = eq_row(e);
            EqRow r, rb;
            r.reserve(row.size());
            for (const auto &kv : row) (m.fixed[kv.first] ? rb : r).push_back(kv);
            m.C.push_back(std::move(r));
            m.C_bc.push_back(std::move(rb));
        }
    } else {
        // A node only *EQUATION rows use, held in every step though not before the first: held from the start, its value stays per step.
        if (!m.unused_q.empty() && !m.step_data.empty())
            for (size_t q = 0; q < (size_t)m.nq(); q++)
                if (m.unused_q[q / 3] && !m.fixed[q] &&
                    std::all_of(m.step_data.begin(), m.step_data.end(), [&](const auto &sd) { return sd.has_step_bc && sd.fixed.get()[q]; }))
                    m.fixed[q] = 1;
        std::vector<EqRow> raw_eq;
        raw_eq.reserve(d.eq.size());
        for (const auto &e : d.eq) {
            EqRow row = eq_row(e);
            for (const auto &sd : m.step_data)
                if (sd.has_step_bc)
                    for (const auto &kv : row)
                        if (m.unused_q[kv.first / 3] && m.fixed[kv.first] && !sd.fixed.get()[(size_t)kv.first]) // held later: lock_pilots
                            fail("*BOUNDARY on node " + std::to_string(m.nid[m.keep[kv.first / 3]]) +
                                 ", which only *EQUATION rows use, is released in a later step; that is not handled");
            raw_eq.push_back(std::move(row));
        }
        { // the force of a row: least squares over its terms on the part that no other row holds
            std::vector<unsigned char> rows((size_t)m.nq(), 0);
            for (const EqRow &r : raw_eq) for (const auto &t : r) rows[(size_t)t.first] = (unsigned char)std::min(2, rows[(size_t)t.first] + 1);
            // The first term of an equation follows from the others: with no support of its own it carries nothing (0, as in CalculiX).
            std::vector<char> follows((size_t)m.nq(), 0);
            for (const auto &e : d.eq) {
                const int k = e.node.empty() ? -1 : m.qn[node(e.node[0], "*EQUATION")];
                const size_t q = k < 0 ? 0 : 3 * (size_t)k + (size_t)(e.dof[0] - 1);
                if (k >= 0 && !m.fixed[q] && std::none_of(m.step_data.begin(), m.step_data.end(), [&](const auto &sd) { return sd.has_step_bc && sd.fixed.get()[q]; }))
                    follows[q] = 1;
            }
            for (const EqRow &r : raw_eq) {
                Model::RowForce g;
                for (const auto &t : r) if (m.unused_q[(size_t)t.first / 3] && !follows[(size_t)t.first]) g.to.push_back({t.first, -t.second});
                if (g.to.empty()) continue;
                for (const auto &t : r) // not a node with a support of its own: that support's force is in its value
                    if (!m.unused_q[(size_t)t.first / 3] && rows[(size_t)t.first] == 1 && !m.fixed[(size_t)t.first]) g.from.push_back(t);
                double c2 = 0.0;
                for (const auto &t : g.from) c2 += t.second * t.second;
                for (auto &t : g.from) t.second /= c2;
                if (c2 > 0.0) m.row_forces.push_back(std::move(g));
            }
        }
        lap("equation rows");
        auto is_pilot = [&](int qd) -> bool { return m.unused_q[qd / 3] && !m.fixed[qd]; };
        std::vector<char> row_elim(raw_eq.size(), 0);
        std::vector<char> dof_elim((size_t)m.nq(), 0);
        // A row may only give the dof it holds with a coefficient that is not small beside those of the other rows
        // (threshold pivoting). The rows of a rigid face depend on each other, and what is left of a turn after they
        // cancel is the rounding of the numbers in the deck: divided by that, every other row would be rounding too.
        // Such a remainder in all rows says that nothing turns there, and the dof stays zero.
        std::vector<double> given((size_t)m.nq(), 0.0); // the largest coefficient in the deck
        for (const EqRow &r : raw_eq)
            for (const auto &t : r) given[(size_t)t.first] = std::max(given[(size_t)t.first], std::fabs(t.second));
        auto sound = [&](int j, double a) {
            a = std::fabs(a);
            if (a <= 1e-7 * given[(size_t)j]) return false;
            for (size_t r = 0; r < raw_eq.size(); r++) {
                if (row_elim[r]) continue;
                const auto t = std::lower_bound(raw_eq[r].begin(), raw_eq[r].end(), j, [](const auto &x, int k) { return x.first < k; });
                if (t != raw_eq[r].end() && t->first == j && a < 0.01 * std::fabs(t->second)) return false;
            }
            return true;
        };
        while (true) {
            int pick_r = -1, pick_j = -1, best_cnt = 1 << 30;
            double pick_a = 0.0;
            for (size_t r = 0; r < raw_eq.size(); r++) {
                if (row_elim[r]) continue;
                int cnt = 0, cand_j = -1;
                double cand_a = 0.0;
                for (const auto &kv : raw_eq[r]) {
                    if (!dof_elim[kv.first] && is_pilot(kv.first) && std::fabs(kv.second) > 1e-7 * given[(size_t)kv.first]) {
                        cnt++;
                        if (std::fabs(kv.second) > std::fabs(cand_a)) { cand_j = kv.first; cand_a = kv.second; }
                    }
                }
                if (cnt > 0 && cnt < best_cnt && sound(cand_j, cand_a)) {
                    best_cnt = cnt; pick_r = (int)r; pick_j = cand_j; pick_a = cand_a;
                    if (best_cnt == 1) break;
                }
            }
            if (pick_r < 0) break;
            row_elim[pick_r] = 1;
            dof_elim[pick_j] = 1;
            const double inv = -1.0 / pick_a;
            Model::PilotEq pe;
            pe.q_dof = pick_j;
            pe.terms.reserve(raw_eq[pick_r].size());
            for (const auto &kv : raw_eq[pick_r]) {
                if (kv.first == pick_j || kv.second == 0.0) continue;
                pe.terms.push_back({kv.first, kv.second * inv});
            }
            auto carry = [&](Vec &f) {
                if (f.empty()) return; // zero load
                const double fj = f[pick_j];
                if (fj != 0.0) {
                    for (const auto &t : pe.terms) f[t.first] += t.second * fj;
                    f[pick_j] = 0.0;
                }
            };
            for (Vec &f : m.F) carry(f);
            for (auto &sd : m.step_data)
                for (auto &af : sd.amp_cloads) {
                    if (af.second[pick_j] != 0.0)
                        for (const auto &t : pe.terms) sd.cload_has_amp[(size_t)t.first] = 1;
                    carry(af.second);
                }
            for (size_t r2 = 0; r2 < raw_eq.size(); r2++) {
                if (row_elim[r2]) continue;
                put_in(raw_eq[r2], pe);
            }
            m.pilot_eq.push_back(std::move(pe));
        }
        lap("pilots");
        lock_pilots(m);
        for (int p = 0; p < m.nq_nodes; p++) {
            if (m.unused_q[p]) {
                m.fixed[3 * (size_t)p] = 1;
                m.fixed[3 * (size_t)p + 1] = 1;
                m.fixed[3 * (size_t)p + 2] = 1;
                for (auto &sd : m.step_data)
                    if (sd.has_step_bc) { auto &fx = sd.fixed.mut(); fx[3 * (size_t)p] = 1; fx[3 * (size_t)p + 1] = 1; fx[3 * (size_t)p + 2] = 1; }
                for (Vec &f : m.F) if (!f.empty()) { f[3 * (size_t)p] = 0.0; f[3 * (size_t)p + 1] = 0.0; f[3 * (size_t)p + 2] = 0.0; }
            }
        }
        for (size_t r = 0; r < raw_eq.size(); r++) {
            if (row_elim[r]) continue;
            EqRow row, rb;
            row.reserve(raw_eq[r].size());
            for (const auto &kv : raw_eq[r])
                if (kv.second != 0.0) (m.fixed[kv.first] ? rb : row).push_back(kv);
            m.C.push_back(std::move(row));
            m.C_bc.push_back(std::move(rb));
        }
    }
    if (m.has_model_change)
        for (const auto &sd : m.step_data)
            if (!sd.hold.empty())
                for (const auto &row : m.C)
                    for (const auto &t : row)
                        if (sd.hold[(size_t)t.first])
                            fail("*EQUATION on a node that only elements removed by *MODEL CHANGE use is not handled");
    lap("equations kept");
    // Steps whose masks hold the same values share one copy (the unused-node pass above may have split them).
    for (size_t s = 1; s < m.step_data.size(); s++) {
        auto &sd = m.step_data[s];
        const auto &pd = m.step_data[s - 1];
        sd.fixed.share_if_same(pd.fixed);
        sd.hold.share_if_same(pd.hold);
        sd.elem_active.share_if_same(pd.elem_active);
    }
    // A model of many steps reads one or two of them at a time: keep the masks packed, a step unpacks what it reads
    // (NlSolidProblem::begin_step drops the ones it left behind).
    if (m.step_data.size() > 2)
        for (auto &sd : m.step_data) { sd.fixed.pack(); sd.hold.pack(); sd.elem_active.pack(); }
    lap("equations");
    linear_path(m);
    lap("dead loads + supports");
    // Zero-load steps keep an empty F only on the general (nonlinear) path, which reads empty as no load. The
    // linear, modal and buckle paths index F[s] directly, so they get the nq zeros back.
    if (!m.needs_general_solver() || m.has_buckle || m.has_frequency || m.is_thermal)
        for (Vec &f : m.F)
            if (f.empty()) f.assign((size_t)m.nq(), 0.0);
    // The general solver is code of the CPU too (FS_NL_GPU=1 has its own device code), but only now is it known that it takes the model
    if (m.needs_general_solver() && mfop_skip_pack()) {
        set_mfop_skip_pack(false);
        element_geometry();
    }
    lap("loads + equations");
    return m;
}

// ---------------------------------------------------------------- assembly
namespace {
// T' K T for the model's elements; kefn(e, ke) gives the element matrix, ke[nd*(3a+i) + 3b+j] with nd = 3 npe.
// Fixed dofs and dofs without stiffness become identity rows scaled by the mean diagonal.
template <class KeFn> Csr assemble(const Model &m, KeFn kefn)
{
    const int nqn = m.nq_nodes, E = m.n_elems, npe = m.npe, nd = 3 * npe;
    const bool prof = std::getenv("FS_PROF") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: assemble %s at %.1f ms\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count()); };
    // q-nodes of each element (no repeats) and the elements at each q-node
    auto qs_of = [&](int e, int *qs) {
        int c = 0;
        Term t[2];
        for (int a = 0; a < npe; a++) {
            int nt = terms_of(m, m.tets[(size_t)npe * e + a], t);
            for (int k = 0; k < nt; k++) {
                bool seen = false;
                for (int z = 0; z < c; z++) seen |= qs[z] == t[k].q;
                if (!seen) qs[c++] = t[k].q;
            }
        }
        return c;
    };
    std::vector<int> eptr(E + 1, 0);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++) {
        int qs[20];
        eptr[e + 1] = qs_of(e, qs);
    }
    for (int e = 0; e < E; e++) eptr[e + 1] += eptr[e];
    std::vector<int> elist(eptr[E]);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++) {
        int qs[20];
        const int c = qs_of(e, qs);
        for (int z = 0; z < c; z++) elist[eptr[e] + z] = qs[z];
    }
    std::vector<int> iptr(nqn + 1, 0);
    for (int v : elist) iptr[v + 1]++;
    for (int p = 0; p < nqn; p++) iptr[p + 1] += iptr[p];
    std::vector<int> ielem(elist.size()), fill(iptr.begin(), iptr.end() - 1);
    for (int e = 0; e < E; e++)
        for (int k = eptr[e]; k < eptr[e + 1]; k++) ielem[fill[elist[k]]++] = e;
    lap("lists");

    // node pattern
    std::vector<std::vector<int>> rows(nqn);
#pragma omp parallel
    {
        std::vector<int> tmp, stamp(nqn, -1); // repeats dropped by a stamp, only the distinct q-nodes are sorted
#pragma omp for schedule(dynamic, 256)
        for (int p = 0; p < nqn; p++) {
            tmp.clear();
            tmp.push_back(p);
            stamp[p] = p;
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                for (int z = eptr[e]; z < eptr[e + 1]; z++) {
                    const int q = elist[z];
                    if (stamp[q] != p) { stamp[q] = p; tmp.push_back(q); }
                }
            }
            std::sort(tmp.begin(), tmp.end());
            rows[p] = tmp;
        }
    }
    lap("pattern");
    std::vector<long long> nptr(nqn + 1, 0);
    for (int p = 0; p < nqn; p++) nptr[p + 1] = nptr[p] + (long long)rows[p].size();
    if (9 * nptr[nqn] > 2000000000LL) fail("the assembled matrix has more than 2e9 entries: too large for --method amg");

    Csr K;
    K.n = 3 * nqn;
    K.ptr.resize(K.n + 1);
    const long long nz = 9 * nptr[nqn];
    K.col.resize((size_t)nz);
    K.val.resize((size_t)nz);
#pragma omp parallel for schedule(static)
    for (int p = 0; p < nqn; p++) {
        const int len = (int)rows[p].size();
        const int *rw = rows[p].data();
        const long long base0 = 9 * nptr[p];
        double *vp = &K.val[(size_t)base0];
        for (int z = 0; z < 9 * len; z++) vp[z] = 0.0;
        for (int i = 0; i < 3; i++) {
            const int base = (int)base0 + i * 3 * len;
            K.ptr[3 * p + i] = base;
            int *cp = &K.col[(size_t)base];
            for (int k = 0; k < len; k++) {
                const int c3 = 3 * rw[k];
                cp[3 * k] = c3; cp[3 * k + 1] = c3 + 1; cp[3 * k + 2] = c3 + 2;
            }
        }
    }
    K.ptr[K.n] = (int)nz;
    lap("alloc + columns");

    // Precompute min/max q-node per element so scatter threads skip out-of-range elements in two compares
    std::vector<int> qlo(E), qhi(E);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++) {
        int a0 = nqn, a1 = -1;
        for (int k = eptr[e]; k < eptr[e + 1]; k++) {
            const int q = elist[k];
            if (q < a0) a0 = q;
            if (q > a1) a1 = q;
        }
        qlo[e] = a0; qhi[e] = a1;
    }

    // scatter: each thread owns a range of q-node rows and adds only into those
#pragma omp parallel
    {
        const int nt = omp_get_num_threads(), me = omp_get_thread_num();
        const int lo = (int)((long long)nqn * me / nt), hi = (int)((long long)nqn * (me + 1) / nt);
        double ke[900], blk[9];
        Term t[10][2];
        int ntm[10];
        for (int e = 0; e < E; e++) {
            if (qhi[e] < lo || qlo[e] >= hi) continue;
            bool mine = false;
            for (int k = eptr[e]; k < eptr[e + 1]; k++) mine |= (elist[k] >= lo && elist[k] < hi);
            if (!mine) continue;
            kefn(e, ke);
            bool plain = true;
            for (int a = 0; a < npe; a++) {
                ntm[a] = terms_of(m, m.tets[(size_t)npe * e + a], t[a]);
                plain &= (ntm[a] == 1);
            }
            if (plain) {
                for (int a = 0; a < npe; a++) {
                    const int pa = t[a][0].q;
                    if (pa < lo || pa >= hi) continue;
                    const std::vector<int> &row = rows[pa];
                    const int len = (int)row.size(), *rw = row.data();
                    double *v0 = &K.val[9 * (size_t)nptr[pa]];
                    const double *ka0 = &ke[nd * (3 * a)], *ka1 = ka0 + nd, *ka2 = ka1 + nd;
                    for (int b = 0; b < npe; b++) {
                        const int qb = t[b][0].q;
                        int k = 0;
                        if (len <= 64) for (int z = 0; z < len; z++) k += rw[z] < qb;
                        else k = (int)(std::lower_bound(row.begin(), row.end(), qb) - row.begin());
                        const int b3 = 3 * b, k3 = 3 * k;
                        v0[k3] += ka0[b3]; v0[k3 + 1] += ka0[b3 + 1]; v0[k3 + 2] += ka0[b3 + 2];
                        v0[3 * len + k3] += ka1[b3]; v0[3 * len + k3 + 1] += ka1[b3 + 1]; v0[3 * len + k3 + 2] += ka1[b3 + 2];
                        v0[6 * len + k3] += ka2[b3]; v0[6 * len + k3 + 1] += ka2[b3 + 1]; v0[6 * len + k3 + 2] += ka2[b3 + 2];
                    }
                }
                continue;
            }
            for (int a = 0; a < npe; a++)
                for (int ta = 0; ta < ntm[a]; ta++) {
                    const int pa = t[a][ta].q;
                    if (pa < lo || pa >= hi) continue;
                    const std::vector<int> &row = rows[pa];
                    const int len = (int)row.size();
                    double *v0 = &K.val[9 * (size_t)nptr[pa]];
                    for (int b = 0; b < npe; b++)
                        for (int tb = 0; tb < ntm[b]; tb++) {
                            term_block(m, ke, nd, a, t[a][ta], b, t[b][tb], blk);
                            const int qb = t[b][tb].q, *rw = row.data();
                            int k = 0; // place of qb in the sorted row: a count for short rows (no branches), else a search
                            if (len <= 64) for (int z = 0; z < len; z++) k += rw[z] < qb;
                            else k = (int)(std::lower_bound(row.begin(), row.end(), qb) - row.begin());
                            for (int i = 0; i < 3; i++)
                                for (int j = 0; j < 3; j++) v0[i * 3 * len + 3 * k + j] += blk[3 * i + j];
                        }
                }
        }
    }

    lap("scatter");
    // fixed dofs (and dofs no element touches): identity rows scaled by the mean diagonal, zero columns
    Vec dg(K.n);
    double mean = 0;
#pragma omp parallel for schedule(static) reduction(+ : mean)
    for (int r = 0; r < K.n; r++) {
        const int p = r / 3, i = r % 3;
        const int k = (int)(std::lower_bound(rows[p].begin(), rows[p].end(), p) - rows[p].begin());
        dg[r] = K.val[K.ptr[r] + 3 * k + i];
        mean += dg[r];
    }
    mean /= K.n;
    std::vector<char> off(K.n);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < K.n; r++) off[r] = m.fixed[r] || dg[r] == 0.0;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < K.n; r++)
        for (int k = K.ptr[r]; k < K.ptr[r + 1]; k++) {
            if (off[r]) K.val[k] = K.col[k] == r ? mean : 0.0;
            else if (off[K.col[k]]) K.val[k] = 0.0;
        }
    lap("fixed rows");
    return K;
}
} // namespace

Csr assemble_tet10(const Model &m)
{
    return assemble(m, [&](int e, double *ke) {
        double lam, mu;
        m.elem_lame(e, lam, mu);
        fs_tet10_ke(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, ke);
    });
}

// Row by row: a thread fills whole nodes, so nobody computes an element for rows of another and no place is searched for.
void NodeMat::pattern(const Model &m, CholTeam team, int nt, const char *fixed)
{
    if (!fixed) fixed = m.fixed.data();
    auto held = [&](int q) { const char *f = fixed + 3 * (size_t)q; return f[0] && f[1] && f[2]; };
    const size_t ne = 10 * (size_t)m.n_elems;
    if (2 * ne > 2000000000u) fail("the assembled matrix is too large for a factorization");
    nb = m.nq_nodes;
    val.clear();
    first.resize((size_t)nb + 1);
    for (int b = 0; b <= nb; b++) first[(size_t)b] = 3 * b;
    iptr.assign((size_t)nb + 1, 0);
    Term t[2];
    for (size_t i = 0; i < ne; i++)
        for (int k = terms_of(m, m.tets[i], t); k-- > 0;) iptr[(size_t)t[k].q + 1]++;
    for (int b = 0; b < nb; b++) iptr[(size_t)b + 1] += iptr[(size_t)b];
    inc.resize((size_t)iptr[(size_t)nb]);
    {
        std::vector<int> at(iptr.begin(), iptr.end() - 1);
        for (size_t i = 0; i < ne; i++)
            for (int k = terms_of(m, m.tets[i], t); k-- > 0;) inc[(size_t)at[(size_t)t[k].q]++] = (int)i;
    }
    constexpr int part = 256; // nodes a thread takes at a time
    const int parts = (nb + part - 1) / part;
    std::vector<std::vector<int>> found((size_t)parts);
    bp.assign((size_t)nb + 1, 0);
    std::atomic<int> next{0};
    chol_team(team, nt, [&](int, int) {
        std::vector<int> stamp((size_t)nb, -1);
        Term u[2];
        for (int c; (c = next.fetch_add(1)) < parts;) {
            std::vector<int> &f = found[(size_t)c];
            f.reserve(part * 32);
            for (int b = c * part; b < std::min(nb, (c + 1) * part); b++) {
                const size_t start = f.size();
                stamp[(size_t)b] = b;
                f.push_back(b);
                for (int k = iptr[(size_t)b]; k < iptr[(size_t)b + 1] && !held(b); k++) {
                    const int *nodes = &m.tets[(size_t)inc[(size_t)k] / 10 * 10];
                    for (int a = 0; a < 10; a++)
                        for (int z = terms_of(m, nodes[a], u); z-- > 0;)
                            if (stamp[(size_t)u[z].q] != b) { stamp[(size_t)u[z].q] = b; if (!held(u[z].q)) f.push_back(u[z].q); }
                }
                bp[(size_t)b + 1] = (int)(f.size() - start);
            }
        }
    });
    long long nz = 0;
    for (int b = 0; b < nb; b++) nz += bp[(size_t)b + 1];
    if (9 * nz > 2000000000LL) fail("the assembled matrix has more than 2e9 entries: too large for a factorization");
    for (int b = 0; b < nb; b++) bp[(size_t)b + 1] += bp[(size_t)b];
    bc.resize((size_t)nz);
    for (int c = 0; c < parts; c++) std::copy(found[(size_t)c].begin(), found[(size_t)c].end(), bc.begin() + bp[(size_t)c * part]);
}

NodeMat::Rows::Rows(const NodeMat &p_, const Model &m_, CholTeam team, int nt, const char *fixed_) : p(p_), m(m_), fixed(fixed_ ? fixed_ : m_.fixed.data())
{
    double dN4[120];
    fs_tet10_ref_grads4(dN4);
    for (int g = 0; g < 4; g++)
        for (int a = 0; a < 10; a++)
            for (int k = 0; k < 3; k++) dN[g][k][a] = dN4[30 * g + 3 * a + k];
    wdet = m.wdet.data();
    const bool given_away = m.jinv.empty() || m.wdet.empty();
    if (given_away) {
        const size_t E = (size_t)m.n_elems;
        own.resize(40 * E);
        double *ji = own.data(), *wd = ji + 36 * E;
        chol_team(team, nt, [&](int me, int threads) {
            for (size_t e = E * (size_t)me / (size_t)threads, end = E * (size_t)(me + 1) / (size_t)threads; e < end; e++) {
                double x[30];
                for (int a = 0; a < 30; a++) x[a] = m.X[3 * (size_t)m.tets[10 * e + (size_t)(a / 3)] + (size_t)(a % 3)];
                fs_tet10_geom_t(dN4, x, ji + 36 * e, wd + 4 * e);
            }
        });
        jinv = ji;
        wdet = wd;
    }
}

void NodeMat::Rows::row(int b, double *v, int *place, double one, double *sum, std::vector<int> *off) const
{
    const int len = p.bp[(size_t)b + 1] - p.bp[(size_t)b], *nbr = &p.bc[(size_t)p.bp[(size_t)b]];
    Term u[2];
    std::fill(v, v + 9 * (size_t)len, 0.0);
    if (held(b)) {
        for (int i = 0; i < 3; i++) { v[3 * (size_t)len * i + i] = one; if (off) off->push_back(3 * b + i); }
        return;
    }
    for (int k = 0; k < len; k++) place[(size_t)nbr[k]] = k;
    for (int q = p.iptr[(size_t)b]; q < p.iptr[(size_t)b + 1]; q++) {
        const int e = p.inc[(size_t)q] / 10, a = p.inc[(size_t)q] - 10 * e;
        const int *nodes = &m.tets[10 * (size_t)e];
        double lame, shear;
        m.elem_lame(e, lame, shear);
        const double *je = jinv ? jinv + 36 * (size_t)e : &m.jinv[36 * (size_t)e];
        alignas(32) double K[9][12] = {}; // the 3 rows of local node a, [3 i + j][local node]
        for (int g = 0; g < 4; g++) {
            const double *ji = je + 9 * g;
            alignas(32) double G[3][12];
            for (int i = 0; i < 3; i++)
                for (int n = 0; n < 12; n++) G[i][n] = dN[g][0][n] * ji[i] + dN[g][1][n] * ji[3 + i] + dN[g][2][n] * ji[6 + i];
            const double w = wdet[4 * (size_t)e + (size_t)g];
            const double mu[3] = {w * shear * G[0][a], w * shear * G[1][a], w * shear * G[2][a]};
            const double la[3] = {w * lame * G[0][a], w * lame * G[1][a], w * lame * G[2][a]};
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    double *y = K[3 * i + j];
                    for (int n = 0; n < 12; n++) y[n] += la[i] * G[j][n] + mu[j] * G[i][n];
                }
            alignas(32) double s[12];
            for (int n = 0; n < 12; n++) s[n] = mu[0] * G[0][n] + mu[1] * G[1][n] + mu[2] * G[2][n];
            for (int i = 0; i < 3; i++)
                for (int n = 0; n < 12; n++) K[4 * i][n] += s[n];
        }
        const int na = terms_of(m, nodes[a], u);
        if (na == 2 && u[1].q == b) { // the moments of this node about the rigid body's: W' K
            double W[9];
            cross_mat(m.slaves[u[1].slave].r, W);
            for (int j = 0; j < 3; j++)
                for (int n = 0; n < 10; n++) {
                    const double x = K[j][n], y = K[3 + j][n], z = K[6 + j][n];
                    for (int i = 0; i < 3; i++) K[3 * i + j][n] = W[i] * x + W[3 + i] * y + W[6 + i] * z;
                }
        }
        for (int n = 0; n < 10; n++) {
            const int nn = terms_of(m, nodes[n], u);
            double *y = v + 3 * (size_t)place[(size_t)u[0].q];
            if (!held(u[0].q))
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) y[3 * (size_t)len * i + j] += K[3 * i + j][n];
            if (nn == 1 || held(u[1].q)) continue;
            double W[9];
            cross_mat(m.slaves[u[1].slave].r, W);
            y = v + 3 * (size_t)place[(size_t)u[1].q];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    y[3 * (size_t)len * i + j] += K[3 * i][n] * W[j] + K[3 * i + 1][n] * W[3 + j] + K[3 * i + 2][n] * W[6 + j];
        }
    }
    // a dof without stiffness has an empty column as well: the matrix is positive semidefinite
    for (int k = 0; k < len; k++) {
        const char *f = fixed + 3 * (size_t)nbr[k];
        for (int j = 0; j < 3; j++)
            if (f[j] && !(k == 0 && nbr[0] == b)) for (int i = 0; i < 3; i++) v[3 * (size_t)len * i + 3 * k + j] = 0.0;
    }
    bool unit[3];
    for (int i = 0; i < 3; i++) { // the node itself is its first neighbour
        const double d = v[3 * (size_t)len * i + i];
        if (sum) *sum += d;
        unit[i] = fixed[3 * (size_t)b + i] || d == 0.0;
        if (unit[i] && off) off->push_back(3 * b + i);
    }
    for (int i = 0; i < 3; i++) {
        if (!fixed[3 * (size_t)b + i]) continue;
        for (int k = 0; k < 3 * len; k++) v[3 * (size_t)len * i + k] = 0.0;
        for (int j = 0; j < 3; j++) v[3 * (size_t)len * j + i] = 0.0;
    }
    for (int i = 0; i < 3; i++) if (unit[i]) v[3 * (size_t)len * i + i] = one;
}

void NodeMat::values(const Model &m, CholTeam team, int nt, const char *fixed)
{
    const Rows rows(*this, m, team, nt, fixed);
    val.resize(9 * (size_t)bp[(size_t)nb]);
    constexpr int part = 256;
    const int parts = (nb + part - 1) / part;
    std::vector<double> diag((size_t)parts, 0.0);   // sums of the diagonal, part by part: the same for any number of threads
    std::vector<std::vector<int>> off((size_t)parts); // dofs that become identity rows
    std::atomic<int> next{0};
    chol_team(team, nt, [&](int, int) {
        std::vector<int> place((size_t)nb);
        for (int c; (c = next.fetch_add(1)) < parts;)
            for (int b = c * part; b < std::min(nb, (c + 1) * part); b++)
                rows.row(b, &val[9 * (size_t)bp[(size_t)b]], place.data(), 0.0, &diag[(size_t)c], &off[(size_t)c]);
    });
    double mean = 0.0;
    for (double d : diag) mean += d;
    mean /= 3.0 * nb;
    for (const auto &o : off)
        for (int r : o) {
            const int b = r / 3, i = r - 3 * b, len = bp[(size_t)b + 1] - bp[(size_t)b];
            val[9 * (size_t)bp[(size_t)b] + 3 * (size_t)len * i + i] = mean;
        }
}

void tet10_diag(const Model &m, Vec &d)
{
    const int nqn = m.nq_nodes, E = m.n_elems;
    d.assign((size_t)m.nq(), 0.0);
    double dN4[120];
    fs_tet10_ref_grads4(dN4);
    // lowest and highest q-node of each element, found once: a thread skips the elements outside its rows on two compares
    std::vector<int> qlo(E), qhi(E);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++) {
        Term t[2];
        int a0 = nqn, a1 = -1;
        for (int a = 0; a < 10; a++) {
            const int n = terms_of(m, m.tets[10 * (size_t)e + a], t);
            for (int k = 0; k < n; k++) {
                a0 = std::min(a0, t[k].q);
                a1 = std::max(a1, t[k].q);
            }
        }
        qlo[e] = a0;
        qhi[e] = a1;
    }
#pragma omp parallel
    {
        const int nt = omp_get_num_threads(), me = omp_get_thread_num();
        const int lo = (int)((long long)nqn * me / nt), hi = (int)((long long)nqn * (me + 1) / nt);
        double de[30], ke[900], blk[9];
        Term t[10][2];
        int ntm[10];
        for (int e = 0; e < E; e++) {
            if (qhi[e] < lo || qlo[e] >= hi) continue;
            const int *c = &m.tets[10 * (size_t)e];
            bool plain = true, mine = false;
            for (int a = 0; a < 10; a++) {
                ntm[a] = terms_of(m, c[a], t[a]);
                plain &= ntm[a] == 1;
                for (int k = 0; k < ntm[a]; k++) mine |= (t[a][k].q >= lo && t[a][k].q < hi);
            }
            if (!mine) continue;
            double lam, mu;
            m.elem_lame(e, lam, mu);
            if (plain) {
                fs_tet10_diag_t(dN4, &m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, de);
                for (int a = 0; a < 10; a++) {
                    const int p = t[a][0].q;
                    if (p >= lo && p < hi)
                        for (int i = 0; i < 3; i++) d[3 * (size_t)p + i] += de[3 * a + i];
                }
                continue;
            }
            fs_tet10_ke(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, ke);
            for (int a = 0; a < 10; a++)
                for (int ta = 0; ta < ntm[a]; ta++) {
                    const int pa = t[a][ta].q;
                    if (pa < lo || pa >= hi) continue;
                    for (int b = 0; b < 10; b++)
                        for (int tb = 0; tb < ntm[b]; tb++) {
                            if (t[b][tb].q != pa) continue;
                            term_block(m, ke, 30, a, t[a][ta], b, t[b][tb], blk);
                            for (int i = 0; i < 3; i++) d[3 * (size_t)pa + i] += blk[4 * i];
                        }
                }
        }
    }
}

// ---------------------------------------------------------------- the tet4 space
static const int EDGE_I[6] = {0, 1, 2, 0, 1, 2}, EDGE_J[6] = {1, 2, 0, 3, 3, 3};

Coarse build_coarse(const Model &m)
{
    Coarse c;
    Model &mc = c.mc;
    const int N = m.n_nodes, E = m.n_elems;
    const auto tc0 = std::chrono::steady_clock::now();
    struct Tc { std::chrono::steady_clock::time_point t0; ~Tc() { if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: build_coarse %.1f ms\n", 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); } } tc{tc0};
    std::vector<char> corner(N, 0);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++)
        for (int a = 0; a < 4; a++)
            if (!corner[m.tets[10 * (size_t)e + a]]) corner[m.tets[10 * (size_t)e + a]] = 1;
    for (const auto &s : m.slaves) corner[m.keep[s.ref_q]] = corner[m.keep[s.rot_q]] = 1;
    if (!m.springs.empty()) {
        std::vector<char> in_tet(N, 0);
        for (int e = 0; e < E; e++)
            for (int a = 0; a < 10; a++) in_tet[m.tets[10 * (size_t)e + a]] = 1;
        for (const auto &sp : m.springs) {
            if (sp.n1 >= 0 && !in_tet[sp.n1]) corner[sp.n1] = 1;
            if (sp.n2 >= 0 && !in_tet[sp.n2]) corner[sp.n2] = 1;
        }
    }
    std::vector<int> cidx(N, -1), cq(m.nq_nodes, -1);
    int nc = 0;
    const int nt_c = (N > FS_PAR_MIN) ? std::min(omp_get_max_threads(), 16) : 1;
    if (nt_c > 1) {
        std::vector<int> ccnt(nt_c + 1, 0);
#pragma omp parallel num_threads(nt_c)
        {
            const int me = omp_get_thread_num();
            const int k0 = (int)((long long)N * me / nt_c), k1 = (int)((long long)N * (me + 1) / nt_c);
            int cnt = 0;
            for (int k = k0; k < k1; k++) cnt += (corner[k] != 0);
            ccnt[me + 1] = cnt;
        }
        for (int t = 0; t < nt_c; t++) ccnt[t + 1] += ccnt[t];
        nc = ccnt[nt_c];
#pragma omp parallel num_threads(nt_c)
        {
            const int me = omp_get_thread_num();
            const int k0 = (int)((long long)N * me / nt_c), k1 = (int)((long long)N * (me + 1) / nt_c);
            int o = ccnt[me];
            for (int k = k0; k < k1; k++) if (corner[k]) cidx[k] = o++;
        }
    } else {
        for (int k = 0; k < N; k++) if (corner[k]) cidx[k] = nc++;
    }
    mc.n_nodes = nc;
    mc.n_elems = E;
    mc.npe = 4;
    mc.E = m.E; mc.nu = m.nu; mc.lam = m.lam; mc.mu = m.mu;
    mc.X.resize(3 * (size_t)nc);
    mc.deck_pos.resize(nc);
    mc.qn.assign(nc, -1);
    mc.slave_of.assign(nc, -1);
    if (m.slaves.empty() && m.nq_nodes == N) {
        mc.keep.resize(nc);
        mc.nq_nodes = nc;
        mc.fixed.resize(3 * (size_t)nc);
        mc.is_rot.assign(nc, 0);
#pragma omp parallel for schedule(static) if (N > FS_PAR_MIN)
        for (int k = 0; k < N; k++) {
            const int cc = cidx[k];
            if (cc < 0) continue;
            mc.X[3 * (size_t)cc]     = m.X[3 * (size_t)k];
            mc.X[3 * (size_t)cc + 1] = m.X[3 * (size_t)k + 1];
            mc.X[3 * (size_t)cc + 2] = m.X[3 * (size_t)k + 2];
            mc.deck_pos[cc] = m.deck_pos[k];
            mc.qn[cc] = cc;
            mc.keep[cc] = cc;
            cq[k] = cc;
            mc.fixed[3 * (size_t)cc]     = m.fixed[3 * (size_t)k];
            mc.fixed[3 * (size_t)cc + 1] = m.fixed[3 * (size_t)k + 1];
            mc.fixed[3 * (size_t)cc + 2] = m.fixed[3 * (size_t)k + 2];
        }
    } else {
        for (int k = 0; k < N; k++) {
            const int cc = cidx[k];
            if (cc < 0) continue;
            for (int i = 0; i < 3; i++) mc.X[3 * (size_t)cc + i] = m.X[3 * (size_t)k + i];
            mc.deck_pos[cc] = m.deck_pos[k];
            if (m.qn[k] >= 0) {
                cq[m.qn[k]] = mc.qn[cc] = (int)mc.keep.size();
                mc.keep.push_back(cc);
            }
        }
        mc.nq_nodes = (int)mc.keep.size();
        for (int k = 0; k < N; k++)
            if (cidx[k] >= 0 && m.qn[k] < 0) {
                Model::Slave s = m.slaves[m.slave_of[k]];
                s.ref_q = cq[s.ref_q];
                s.rot_q = cq[s.rot_q];
                mc.slave_of[cidx[k]] = (int)mc.slaves.size();
                mc.slaves.push_back(s);
            }
        mc.fixed.assign((size_t)mc.nq(), 0);
        mc.is_rot.assign(mc.nq_nodes, 0);
#pragma omp parallel for schedule(static) if (m.nq_nodes > FS_PAR_MIN)
        for (int p = 0; p < m.nq_nodes; p++) {
            const int cqp = cq[p];
            if (cqp >= 0) {
                mc.is_rot[cqp] = m.is_rot[p];
                mc.fixed[3 * (size_t)cqp]     = m.fixed[3 * (size_t)p];
                mc.fixed[3 * (size_t)cqp + 1] = m.fixed[3 * (size_t)p + 1];
                mc.fixed[3 * (size_t)cqp + 2] = m.fixed[3 * (size_t)p + 2];
            }
        }
    }
    mc.tets.resize(4 * (size_t)E);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++)
        for (int a = 0; a < 4; a++) mc.tets[4 * (size_t)e + a] = cidx[m.tets[10 * (size_t)e + a]];
    if (m.has_transform) {
        mc.has_transform = true;
        mc.node_Q.global(mc.nq_nodes);
        for (int p = 0; p < m.nq_nodes; p++)
            if (cq[p] >= 0 && m.node_Q.turned((size_t)p)) std::memcpy(mc.node_Q.own((size_t)cq[p]), &m.node_Q[9 * (size_t)p], 9 * sizeof(double));
        c.fine_Q_at.resize((size_t)m.nq_nodes);
        for (int p = 0; p < m.nq_nodes; p++) { // few nodes are turned: those of a skew support
            const double *Q = &m.node_Q[9 * (size_t)p];
            bool turned = false;
            for (int z = 0; z < 9; z++) turned |= Q[z] != (z % 4 == 0 ? 1.0 : 0.0);
            c.fine_Q_at[(size_t)p] = turned ? (int)(c.fine_Q.size() / 9) : -1;
            if (turned) c.fine_Q.insert(c.fine_Q.end(), Q, Q + 9);
        }
        c.fine_Q.shrink_to_fit();
    }
    if (!m.slip.empty()) { // the coarse nodes among them turn into their axes, the held ones are fixed dofs there
        mc.has_transform = true;
        mc.node_Q.global(mc.nq_nodes);
        for (const auto &s : m.slip) {
            const int p = cq[s.q];
            if (p < 0) continue;
            std::memcpy(mc.node_Q.own((size_t)p), s.Q, sizeof s.Q);
            for (int i = 0; i < 3; i++) mc.fixed[3 * (size_t)p + (size_t)i] = (char)(s.fix >> i & 1);
        }
    }

    c.c1.resize(m.nq_nodes);
    c.c2.resize(m.nq_nodes);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int p = 0; p < m.nq_nodes; p++) { c.c1[p] = cidx[m.keep[p]]; c.c2[p] = -1; }
    // every element of an edge writes the same pair (lower corner first), so the threads may overlap
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++) {
        const int *t = &m.tets[10 * (size_t)e];
        for (int q = 0; q < 6; q++) {
            const int k = t[4 + q], p = m.qn[k];
            if (p < 0 || cidx[k] >= 0) continue;
            const int ci = cidx[t[EDGE_I[q]]], cj = cidx[t[EDGE_J[q]]];
            if (c.c1[p] < 0) {
                c.c1[p] = std::min(ci, cj);
                c.c2[p] = std::max(ci, cj);
            }
        }
    }
    c.rptr.assign(nc + 1, 0);
    const int nqf = m.nq_nodes;
    const int nt_r = (nqf > FS_PAR_MIN && nc > 0 && nc <= 2000000) ? std::min(omp_get_max_threads(), 8) : 1;
    if (nt_r > 1) {
        std::vector<std::vector<int>> tc((size_t)nt_r, std::vector<int>((size_t)nc, 0));
        const int *p1 = c.c1.data(), *p2 = c.c2.data();
#pragma omp parallel num_threads(nt_r)
        {
            const int me = omp_get_thread_num();
            const int lo = (int)((long long)nqf * me / nt_r), hi = (int)((long long)nqf * (me + 1) / nt_r);
            int *cnt = tc[me].data();
            for (int p = lo; p < hi; p++) {
                if (p1[p] >= 0) cnt[p1[p]]++;
                if (p2[p] >= 0) cnt[p2[p]]++;
            }
        }
#pragma omp parallel for schedule(static)
        for (int k = 0; k < nc; k++) {
            int s = 0;
            for (int t = 0; t < nt_r; t++) { const int v = tc[t][k]; tc[t][k] = s; s += v; }
            c.rptr[k + 1] = s;
        }
        for (int k = 0; k < nc; k++) c.rptr[k + 1] += c.rptr[k];
        c.rcol.resize(c.rptr[nc]);
        c.rw.resize(c.rptr[nc]);
        int *rc = c.rcol.data();
        double *rw = c.rw.data();
        const int *rp = c.rptr.data();
#pragma omp parallel num_threads(nt_r)
        {
            const int me = omp_get_thread_num();
            const int lo = (int)((long long)nqf * me / nt_r), hi = (int)((long long)nqf * (me + 1) / nt_r);
            int *off = tc[me].data();
            for (int p = lo; p < hi; p++) {
                const int i1 = p1[p], i2 = p2[p];
                const double w = i2 >= 0 ? 0.5 : 1.0;
                if (i1 >= 0) { const int pos = rp[i1] + off[i1]++; rc[pos] = p; rw[pos] = w; }
                if (i2 >= 0) { const int pos = rp[i2] + off[i2]++; rc[pos] = p; rw[pos] = w; }
            }
        }
    } else {
        for (int p = 0; p < nqf; p++) {
            if (c.c1[p] >= 0) c.rptr[c.c1[p] + 1]++;
            if (c.c2[p] >= 0) c.rptr[c.c2[p] + 1]++;
        }
        for (int k = 0; k < nc; k++) c.rptr[k + 1] += c.rptr[k];
        c.rcol.resize(c.rptr[nc]);
        c.rw.resize(c.rptr[nc]);
        std::vector<int> fill(c.rptr.begin(), c.rptr.end() - 1);
        for (int p = 0; p < nqf; p++) {
            const double w = c.c2[p] >= 0 ? 0.5 : 1.0;
            if (c.c1[p] >= 0) { c.rcol[fill[c.c1[p]]] = p; c.rw[fill[c.c1[p]]++] = w; }
            if (c.c2[p] >= 0) { c.rcol[fill[c.c2[p]]] = p; c.rw[fill[c.c2[p]]++] = w; }
        }
    }
    c.uc.resize(3 * (size_t)nc);
    return c;
}

void Coarse::prolong(const Vec &qc, Vec &qf) const
{
    const double *u = nullptr;
    if (mc.slaves.empty() && mc.nq_nodes == mc.n_nodes && !mc.has_transform) u = qc.data();
    else { mc.expand(qc, uc); u = uc.data(); }
    const int nf = (int)c1.size();
    qf.resize(3 * (size_t)nf);
    const int *p1 = c1.data(), *p2 = c2.data();
    const double *fQ = fine_Q.data();
    const int *fa = fine_Q_at.empty() ? nullptr : fine_Q_at.data();
    double *q = qf.data();
    auto work = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            double *o = &q[3 * (size_t)p];
            if (p1[p] < 0) { o[0] = o[1] = o[2] = 0; continue; }
            const double *a = &u[3 * (size_t)p1[p]];
            double ug[3];
            if (p2[p] < 0) { ug[0] = a[0]; ug[1] = a[1]; ug[2] = a[2]; }
            else {
                const double *b = &u[3 * (size_t)p2[p]];
                ug[0] = 0.5 * (a[0] + b[0]); ug[1] = 0.5 * (a[1] + b[1]); ug[2] = 0.5 * (a[2] + b[2]);
            }
            if (fa && fa[p] >= 0) u_to_q(fQ + 9 * (size_t)fa[p], ug, o);
            else { o[0] = ug[0]; o[1] = ug[1]; o[2] = ug[2]; }
        }
    };
    if (fsspin::threads() > 1 && nf >= 4096) { fsspin::prange(nf, work); return; }
#pragma omp parallel for schedule(static) if (nf > FS_PAR_MIN)
    for (int p = 0; p < nf; p++) work(p, p + 1);
}

void Coarse::prolong_add(const Vec &qc, const std::vector<int> &fix_dofs, Vec &z) const
{
    const double *u = nullptr;
    if (mc.slaves.empty() && mc.nq_nodes == mc.n_nodes && !mc.has_transform) u = qc.data();
    else { mc.expand(qc, uc); u = uc.data(); }
    const int nf = (int)c1.size();
    const int *p1 = c1.data(), *p2 = c2.data();
    const double *fQ = fine_Q.data();
    const int *fa = fine_Q_at.empty() ? nullptr : fine_Q_at.data();
    double *q = z.data();
    auto work = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            const int i1 = p1[p];
            if (i1 < 0) continue;
            double *o = &q[3 * (size_t)p];
            const double *a = &u[3 * (size_t)i1];
            const int i2 = p2[p];
            double ug[3];
            if (i2 < 0) { ug[0] = a[0]; ug[1] = a[1]; ug[2] = a[2]; }
            else {
                const double *b = &u[3 * (size_t)i2];
                ug[0] = 0.5 * (a[0] + b[0]); ug[1] = 0.5 * (a[1] + b[1]); ug[2] = 0.5 * (a[2] + b[2]);
            }
            if (fa && fa[p] >= 0) {
                double ql[3];
                u_to_q(fQ + 9 * (size_t)fa[p], ug, ql);
                o[0] += ql[0]; o[1] += ql[1]; o[2] += ql[2];
            } else {
                o[0] += ug[0]; o[1] += ug[1]; o[2] += ug[2];
            }
        }
    };
    if (fsspin::threads() > 1 && nf >= 4096) fsspin::prange(nf, work);
    else {
#pragma omp parallel for schedule(static) if (nf > FS_PAR_MIN)
        for (int p = 0; p < nf; p++) work(p, p + 1);
    }
    for (int i : fix_dofs) q[i] = 0.0;
}

template <class T> static void restrict_fine(const Coarse &c, const T *r0, Vec &qc)
{
    const Model &mc = c.mc;
    const int nc = mc.n_nodes;
    const int *rp = c.rptr.data(), *rc = c.rcol.data();
    const double *w = c.rw.data();
    const double *fQ = c.fine_Q.data();
    const int *fa = c.fine_Q_at.empty() ? nullptr : c.fine_Q_at.data();
    const bool direct_q = mc.slaves.empty() && mc.nq_nodes == nc && !mc.has_transform && !fa;
    if (direct_q && qc.size() != 3 * (size_t)nc) qc.resize(3 * (size_t)nc);
    double *u = direct_q ? qc.data() : c.uc.data();
    auto work = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t k = lo; k < hi; k++) {
            double s0 = 0, s1 = 0, s2 = 0;
            for (int z = rp[k]; z < rp[k + 1]; z++) {
                const int fp = rc[z];
                const double r[3] = {(double)r0[3 * (size_t)fp], (double)r0[3 * (size_t)fp + 1], (double)r0[3 * (size_t)fp + 2]}, wz = w[z];
                if (fa && fa[fp] >= 0) {
                    double rg[3];
                    q_to_u(fQ + 9 * (size_t)fa[fp], r, rg);
                    s0 += wz * rg[0]; s1 += wz * rg[1]; s2 += wz * rg[2];
                } else {
                    s0 += wz * r[0]; s1 += wz * r[1]; s2 += wz * r[2];
                }
            }
            u[3 * (size_t)k] = s0; u[3 * (size_t)k + 1] = s1; u[3 * (size_t)k + 2] = s2;
        }
    };
    for_ranges(nc, work);
    if (!direct_q) mc.restrict(c.uc, qc);
}

void Coarse::restrict_to(const Vec &rf, Vec &qc) const { restrict_fine(*this, rf.data(), qc); }
void Coarse::restrict_to_f(const float *rf, Vec &qc) const { restrict_fine(*this, rf, qc); }

// K_IJ <- Q_I' K_IJ Q_J for the slip nodes of the tet4 matrix (all other Q are the identity), before its fixed dofs are taken
// out. row(I, col, len) gives a node row's block columns (three times the node when it returns 3), block(I, k, b, put) reads or writes one.
template <class Row, class Block> static void turn_slip_blocks(const Model &m, const Model &mc, double *dg, Row row, Block block)
{
    std::vector<int> at((size_t)mc.nq_nodes, -1), node;
    {
        std::vector<int> c_of((size_t)m.n_nodes, -1);
        for (int e = 0; e < m.n_elems; e++)
            for (int a = 0; a < 4; a++) c_of[(size_t)m.tets[10 * (size_t)e + a]] = mc.tets[4 * (size_t)e + a];
        for (size_t z = 0; z < m.slip.size(); z++) {
            const int c = c_of[(size_t)m.keep[(size_t)m.slip[z].q]];
            if (c < 0) continue; // a midside node: the fine level projects it
            at[(size_t)mc.qn[c]] = (int)z;
            node.push_back(mc.qn[c]);
        }
    }
    double b[9], t[9];
    for (const int I : node) {
        const double *Q = m.slip[(size_t)at[(size_t)I]].Q;
        const int *col = nullptr;
        int len = 0;
        const int per = row(I, col, len);
        for (int k = 0; k < len; k++) {
            const int J = per == 3 ? col[3 * k] / 3 : col[k];
            block(I, k, b, false);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) t[3 * i + j] = Q[3 * i] * b[j] + Q[3 * i + 1] * b[3 + j] + Q[3 * i + 2] * b[6 + j];
            block(I, k, t, true);
            // the column of I in row J (the pattern is symmetric)
            const int *cj = nullptr;
            int lj = 0;
            row(J, cj, lj);
            int lo = 0, hi = lj;
            while (lo < hi) { const int mid = (lo + hi) / 2; if ((per == 3 ? cj[3 * mid] / 3 : cj[mid]) < I) lo = mid + 1; else hi = mid; }
            block(J, lo, b, false);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) t[3 * i + j] = b[3 * i] * Q[3 * j] + b[3 * i + 1] * Q[3 * j + 1] + b[3 * i + 2] * Q[3 * j + 2];
            block(J, lo, t, true);
        }
    }
    for (const int I : node) {
        const int *col = nullptr;
        int len = 0;
        const int per = row(I, col, len);
        for (int k = 0; k < len; k++)
            if ((per == 3 ? col[3 * k] / 3 : col[k]) == I) {
                block(I, k, b, false);
                for (int i = 0; i < 3; i++) dg[3 * (size_t)I + (size_t)i] = b[4 * i];
            }
    }
}

// Gradients of the four shape functions and the volume, 13 numbers per element: straight tet4, one Gauss point. In double, stored as T.
template <typename T>
static void tet4_grads(const Model &m, const Model &mc, T *grad4)
{
    const int E = mc.n_elems;
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
    for (int e = 0; e < E; e++) {
        const int *t = &mc.tets[4 * (size_t)e];
        const double *x0 = &mc.X[3 * (size_t)t[0]], *x1 = &mc.X[3 * (size_t)t[1]],
                     *x2 = &mc.X[3 * (size_t)t[2]], *x3 = &mc.X[3 * (size_t)t[3]];
        const double a00 = x1[0] - x0[0], a10 = x1[1] - x0[1], a20 = x1[2] - x0[2];
        const double a01 = x2[0] - x0[0], a11 = x2[1] - x0[1], a21 = x2[2] - x0[2];
        const double a02 = x3[0] - x0[0], a12 = x3[1] - x0[1], a22 = x3[2] - x0[2];
        const double c00 = a11 * a22 - a21 * a12, c01 = a21 * a02 - a01 * a22, c02 = a01 * a12 - a11 * a02;
        const double c10 = a12 * a20 - a22 * a10, c11 = a22 * a00 - a02 * a20, c12 = a02 * a10 - a12 * a00;
        const double c20 = a10 * a21 - a20 * a11, c21 = a20 * a01 - a00 * a21, c22 = a00 * a11 - a10 * a01;
        const double det = a00 * c00 + a10 * c01 + a20 * c02;
        T *g = grad4 + 13 * (size_t)e;
        if (std::fabs(det) > 0.0) {
            const double inv = 1.0 / det;
            const double g3 = c00 * inv, g4 = c01 * inv, g5 = c02 * inv;
            const double g6 = c10 * inv, g7 = c11 * inv, g8 = c12 * inv;
            const double g9 = c20 * inv, g10 = c21 * inv, g11 = c22 * inv;
            g[0] = (T)(-(g3 + g6 + g9)); g[1] = (T)(-(g4 + g7 + g10)); g[2] = (T)(-(g5 + g8 + g11));
            g[3] = (T)g3; g[4] = (T)g4; g[5] = (T)g5;
            g[6] = (T)g6; g[7] = (T)g7; g[8] = (T)g8;
            g[9] = (T)g9; g[10] = (T)g10; g[11] = (T)g11;
            g[12] = (T)(std::fabs(det) / 6.0 * (m.stiff.empty() ? 1.0 : m.stiff[(size_t)e]));
        } else {
            for (int k = 0; k < 13; k++) g[k] = T(0);
        }
    }
}

// The elements at each q-node of a mesh without rigid bodies: ielem[iptr[p] .. iptr[p + 1]). iptr is zero before.
template <typename Ints>
static void node_elements(const Model &mc, int nt, std::vector<int> &iptr, Ints &ielem)
{
    const int nqn = mc.nq_nodes, E = mc.n_elems;
    if (nt > 1) {
        std::vector<std::vector<int>> tc((size_t)nt, std::vector<int>((size_t)nqn, 0));
#pragma omp parallel num_threads(nt)
        {
            const int me = omp_get_thread_num();
            const int e0 = (int)((long long)E * me / nt), e1 = (int)((long long)E * (me + 1) / nt);
            int *c = tc[me].data();
            const int *tets = mc.tets.data(), *qn = mc.qn.data();
            for (int e = e0; e < e1; e++) {
                const int *t = tets + 4 * (size_t)e;
                c[qn[t[0]]]++; c[qn[t[1]]]++; c[qn[t[2]]]++; c[qn[t[3]]]++;
            }
        }
        for (int p = 0; p < nqn; p++) {
            int s = 0;
            for (int t = 0; t < nt; t++) { const int v = tc[t][p]; tc[t][p] = s; s += v; }
            iptr[p + 1] = iptr[p] + s;
        }
        ielem.resize((size_t)iptr[nqn]);
#pragma omp parallel num_threads(nt)
        {
            const int me = omp_get_thread_num();
            const int e0 = (int)((long long)E * me / nt), e1 = (int)((long long)E * (me + 1) / nt);
            int *off = tc[me].data(), *out = ielem.data();
            const int *ip = iptr.data(), *tets = mc.tets.data(), *qn = mc.qn.data();
            for (int p = 0; p < nqn; p++) off[p] += ip[p];
            for (int e = e0; e < e1; e++) {
                const int *t = tets + 4 * (size_t)e;
                out[off[qn[t[0]]]++] = e; out[off[qn[t[1]]]++] = e;
                out[off[qn[t[2]]]++] = e; out[off[qn[t[3]]]++] = e;
            }
        }
    } else {
        for (int e = 0; e < E; e++) {
            const int *t = &mc.tets[4 * (size_t)e];
            iptr[mc.qn[t[0]] + 1]++; iptr[mc.qn[t[1]] + 1]++;
            iptr[mc.qn[t[2]] + 1]++; iptr[mc.qn[t[3]] + 1]++;
        }
        for (int p = 0; p < nqn; p++) iptr[p + 1] += iptr[p];
        ielem.resize((size_t)iptr[nqn]);
        std::vector<int> fill(iptr.begin(), iptr.end() - 1);
        for (int e = 0; e < E; e++) {
            const int *t = &mc.tets[4 * (size_t)e];
            ielem[fill[mc.qn[t[0]]]++] = e; ielem[fill[mc.qn[t[1]]]++] = e;
            ielem[fill[mc.qn[t[2]]]++] = e; ielem[fill[mc.qn[t[3]]]++] = e;
        }
    }
}

// Fast node-gathered Galerkin tet4 assembly: 1 linear 3x3 inverse per element (its midside nodes do not count), flat CSR adjacency, exact 1x work per corner.
static Csr assemble_tet4_linear(const Model &m, const Model &mc)
{
    const int nqn = mc.nq_nodes, E = mc.n_elems;
    const bool multi = !m.single_material; // the materials are those of the tet10 elements
    const bool prof = std::getenv("FS_PROF") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: tet4_lin %s at %.1f ms\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count()); };

    // 1. Gradients and volumes
    std::unique_ptr<double[]> grad4(new double[13 * (size_t)E]);
    tet4_grads(m, mc, grad4.get());
    lap("grad4");

    // 2. Element -> q-nodes and q-node -> incident elements (parallel chunked count+scatter for large meshes)
    const bool plain_all = mc.slaves.empty();
    std::vector<int> eptr, elist, iptr(nqn + 1, 0), ielem;
    std::vector<char> plain_el;
    if (plain_all) {
        node_elements(mc, (E > FS_PAR_MIN && nqn <= 200000) ? omp_get_max_threads() : 1, iptr, ielem);
    } else {
        eptr.assign(E + 1, 0);
        plain_el.resize(E, 0);
        auto qs_of = [&](int e, int *qs) {
            int c = 0; Term tm[2]; bool pl = true;
            for (int a = 0; a < 4; a++) {
                const int nt_ = terms_of(mc, mc.tets[4 * (size_t)e + a], tm);
                pl &= (nt_ == 1);
                for (int k = 0; k < nt_; k++) {
                    bool seen = false;
                    for (int z = 0; z < c; z++) seen |= qs[z] == tm[k].q;
                    if (!seen) qs[c++] = tm[k].q;
                }
            }
            plain_el[e] = pl ? 1 : 0;
            return c;
        };
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
        for (int e = 0; e < E; e++) { int qs[8]; eptr[e + 1] = qs_of(e, qs); }
        for (int e = 0; e < E; e++) eptr[e + 1] += eptr[e];
        elist.resize((size_t)eptr[E]);
#pragma omp parallel for schedule(static) if (E > FS_PAR_MIN)
        for (int e = 0; e < E; e++) { int qs[8]; const int c = qs_of(e, qs); for (int z = 0; z < c; z++) elist[eptr[e] + z] = qs[z]; }
        const int nt = (E > FS_PAR_MIN && nqn <= 200000) ? omp_get_max_threads() : 1;
        if (nt > 1) {
            std::vector<std::vector<int>> tc((size_t)nt, std::vector<int>((size_t)nqn, 0));
#pragma omp parallel num_threads(nt)
            {
                const int me = omp_get_thread_num();
                const int e0 = (int)((long long)E * me / nt), e1 = (int)((long long)E * (me + 1) / nt);
                int *c = tc[me].data();
                const int *ep = eptr.data(), *el = elist.data();
                for (int e = e0; e < e1; e++)
                    for (int k = ep[e]; k < ep[e + 1]; k++) c[el[k]]++;
            }
            for (int p = 0; p < nqn; p++) {
                int s = 0;
                for (int t = 0; t < nt; t++) { const int v = tc[t][p]; tc[t][p] = s; s += v; }
                iptr[p + 1] = iptr[p] + s;
            }
            ielem.resize(elist.size());
#pragma omp parallel num_threads(nt)
            {
                const int me = omp_get_thread_num();
                const int e0 = (int)((long long)E * me / nt), e1 = (int)((long long)E * (me + 1) / nt);
                int *off = tc[me].data(), *out = ielem.data();
                const int *ip = iptr.data(), *ep = eptr.data(), *el = elist.data();
                for (int p = 0; p < nqn; p++) off[p] += ip[p];
                for (int e = e0; e < e1; e++)
                    for (int k = ep[e]; k < ep[e + 1]; k++) out[off[el[k]]++] = e;
            }
        } else {
            for (int v : elist) iptr[v + 1]++;
            for (int p = 0; p < nqn; p++) iptr[p + 1] += iptr[p];
            ielem.resize(elist.size());
            std::vector<int> fill(iptr.begin(), iptr.end() - 1);
            for (int e = 0; e < E; e++)
                for (int k = eptr[e]; k < eptr[e + 1]; k++) ielem[fill[elist[k]]++] = e;
        }
    }
    lap("lists");

    // 3. Pass 1: count block neighbors per q-node (no per-row vectors)
    std::vector<long long> nptr(nqn + 1, 0);
#pragma omp parallel
    {
        std::vector<int> stamp(nqn, -1);
#pragma omp for schedule(dynamic, 256)
        for (int p = 0; p < nqn; p++) {
            int cnt = 1;
            stamp[p] = p;
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                if (plain_all || plain_el[e]) {
                    const int *t = &mc.tets[4 * (size_t)e];
                    for (int a = 0; a < 4; a++) {
                        const int q = mc.qn[t[a]];
                        if (stamp[q] != p) { stamp[q] = p; cnt++; }
                    }
                } else {
                    for (int z = eptr[e]; z < eptr[e + 1]; z++) {
                        const int q = elist[z];
                        if (stamp[q] != p) { stamp[q] = p; cnt++; }
                    }
                }
            }
            nptr[p + 1] = cnt;
        }
    }
    for (int p = 0; p < nqn; p++) nptr[p + 1] += nptr[p];
    if (9 * nptr[nqn] > 2000000000LL) fail("the assembled matrix has more than 2e9 entries");
    lap("counts");

    Csr K;
    K.n = 3 * nqn;
    K.ptr.resize(K.n + 1);
    const long long nz = 9 * nptr[nqn];
    K.col.resize((size_t)nz);
    K.val.resize((size_t)nz);
    K.ptr[K.n] = (int)nz;
    Vec dg(K.n, 0.0);
    lap("alloc");

    // 4. Pass 2: fused pattern sort + K.ptr/K.col + node-gathered element stiffness + diagonal capture
    double mean = 0;
#pragma omp parallel reduction(+ : mean)
    {
        std::vector<int> slot(nqn, -1), row;
        double lam = m.lam, mu = m.mu;
        std::vector<double> acc;
        row.reserve(64);
        acc.reserve(9 * 64);
        double ke[144], blk[9];
        Term tm[4][2];
        int ntm[4];
#pragma omp for schedule(dynamic, 256)
        for (int p = 0; p < nqn; p++) {
            row.clear();
            row.push_back(p);
            slot[p] = 0;
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                if (plain_all || plain_el[e]) {
                    const int *t = &mc.tets[4 * (size_t)e];
                    for (int a = 0; a < 4; a++) {
                        const int q = mc.qn[t[a]];
                        if (slot[q] < 0) { slot[q] = 0; row.push_back(q); }
                    }
                } else {
                    for (int z = eptr[e]; z < eptr[e + 1]; z++) {
                        const int q = elist[z];
                        if (slot[q] < 0) { slot[q] = 0; row.push_back(q); }
                    }
                }
            }
            std::sort(row.begin(), row.end());
            const int len = (int)row.size();
            const long long base0 = 9 * nptr[p];
            for (int k = 0; k < len; k++) slot[row[k]] = k;
            for (int i = 0; i < 3; i++) {
                const int base = (int)base0 + i * 3 * len;
                K.ptr[3 * p + i] = base;
                int *cp = &K.col[(size_t)base];
                for (int k = 0; k < len; k++) {
                    const int c3 = 3 * row[k];
                    cp[3 * k] = c3; cp[3 * k + 1] = c3 + 1; cp[3 * k + 2] = c3 + 2;
                }
            }
            double *a0 = &K.val[(size_t)base0], *a1 = a0 + 3 * len, *a2 = a1 + 3 * len;
            std::fill(a0, a0 + 9 * len, 0.0);
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                const int *t = &mc.tets[4 * (size_t)e];
                const double *g = &grad4[13 * (size_t)e];
                if (multi) m.elem_lame(e, lam, mu);
                if (plain_all || plain_el[e]) {
                    int a = 0;
                    for (; a < 4; a++) if (mc.qn[t[a]] == p) break;
                    if (a >= 4) continue;
                    int kbs[4];
                    for (int b = 0; b < 4; b++) kbs[b] = 3 * slot[mc.qn[t[b]]];
                    const double vol = g[12];
                    const double *ga = g + 3 * a;
                    for (int b = 0; b < 4; b++) tet4_add_ke(ga, g + 3 * b, lam, mu, vol, kbs[b], a0, a1, a2);
                } else {
                    for (int i = 0; i < 144; i++) ke[i] = 0.0;
                    for (int a = 0; a < 4; a++) ntm[a] = terms_of(mc, t[a], tm[a]);
                    const double vol = g[12];
                    for (int a = 0; a < 4; a++) {
                        const double *ga = g + 3 * a;
                        for (int b = 0; b < 4; b++) {
                            const double *gb = g + 3 * b;
                            const double dd = mu * (ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]);
                            for (int i = 0; i < 3; i++)
                                for (int j = 0; j < 3; j++) {
                                    double v = lam * ga[i] * gb[j] + mu * ga[j] * gb[i];
                                    if (i == j) v += dd;
                                    ke[12 * (3 * a + i) + 3 * b + j] += vol * v;
                                }
                        }
                    }
                    for (int a = 0; a < 4; a++)
                        for (int ta = 0; ta < ntm[a]; ta++) {
                            if (tm[a][ta].q != p) continue;
                            for (int b = 0; b < 4; b++)
                                for (int tb = 0; tb < ntm[b]; tb++) {
                                    term_block(mc, ke, 12, a, tm[a][ta], b, tm[b][tb], blk);
                                    const int kb = 3 * slot[tm[b][tb].q];
                                    a0[kb] += blk[0]; a0[kb + 1] += blk[1]; a0[kb + 2] += blk[2];
                                    a1[kb] += blk[3]; a1[kb + 1] += blk[4]; a1[kb + 2] += blk[5];
                                    a2[kb] += blk[6]; a2[kb + 1] += blk[7]; a2[kb + 2] += blk[8];
                                }
                        }
                }
            }
            const int dk = 3 * slot[p];
            dg[3 * p] = a0[dk]; dg[3 * p + 1] = a1[dk + 1]; dg[3 * p + 2] = a2[dk + 2];
            mean += a0[dk] + a1[dk + 1] + a2[dk + 2];
            for (int q : row) slot[q] = -1;
        }
    }
    lap("gather");
    if (!m.slip.empty()) // rows and columns of the slip nodes go to their axes: the three rows of a node hold the same 3x3 blocks
        turn_slip_blocks(m, mc, dg.data(), [&](int I, const int *&col, int &len) { len = (int)(nptr[I + 1] - nptr[I]); col = &K.col[9 * (size_t)nptr[I]]; return 3; },
                         [&](int I, int k, double *b, bool put) {
                             const size_t len = (size_t)(nptr[I + 1] - nptr[I]), o = 9 * (size_t)nptr[I] + 3 * (size_t)k;
                             for (size_t i = 0; i < 3; i++)
                                 for (size_t j = 0; j < 3; j++) { double &v = K.val[o + 3 * len * i + j]; if (put) v = b[3 * i + j]; else b[3 * i + j] = v; }
                         });

    // 5. Fixed dofs (and dofs with zero stiffness) -> scaled identity rows, zero columns
    mean /= std::max(1, K.n);
    std::vector<char> off(K.n);
#pragma omp parallel for schedule(static) if (K.n > FS_PAR_MIN)
    for (int r = 0; r < K.n; r++) off[r] = mc.fixed[r] || dg[r] == 0.0;
#pragma omp parallel for schedule(static) if (K.n > FS_PAR_MIN)
    for (int r = 0; r < K.n; r++) {
        if (off[r]) {
            for (int k = K.ptr[r]; k < K.ptr[r + 1]; k++) K.val[k] = K.col[k] == r ? mean : 0.0;
        } else {
            for (int k = K.ptr[r]; k < K.ptr[r + 1]; k++)
                if (off[K.col[k]]) K.val[k] = 0.0;
        }
    }
    lap("fixed");
    return K;
}

// Direct 3x3 float32 BSR3 tet4 assembly for FastGeo: skips scalar float64 CSR allocation/writes completely
// (2.7x less memory written, L1-resident per-node block accumulation, bitmask-skipped fixed-DOF zeroing).
static Bsr3 assemble_tet4_bsr(const Model &m, const Model &mc)
{
    const int nqn = mc.nq_nodes, E = mc.n_elems;
    const bool multi = !m.single_material; // the materials are those of the tet10 elements
    const bool prof = std::getenv("FS_PROF") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: tet4_bsr %s at %.1f ms\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count()); };

    // 1. Gradients and volumes as float: half the cache footprint, and it matches the float32 BSR3 bval.
    NoInitVec<float> grad4(13 * (size_t)E);
    tet4_grads(m, mc, grad4.data());
    lap("grad4");

    // 2. Element -> q-nodes and q-node -> incident elements (skip elist for plain elements on rigid-body meshes!)
    const bool plain_all = mc.slaves.empty();
    std::vector<int> eptr, elen, iptr(nqn + 1, 0);
    NoInitVec<int> elist, ielem;
    std::vector<char> plain_el;
    const int nt_sc = (E > FS_PAR_MIN && nqn <= 2000000) ? std::min(omp_get_max_threads(), 8) : 1;
    if (plain_all) {
        node_elements(mc, nt_sc, iptr, ielem);
    } else {
        eptr.assign(E, -1);
        elen.assign(E, 0);
        plain_el.assign(E, 1);
        std::vector<int> rb_els;
        const int *tets_p = mc.tets.data(), *qn_p = mc.qn.data();
        for (int e = 0; e < E; e++) {
            const int *t = tets_p + 4 * (size_t)e;
            if ((qn_p[t[0]] | qn_p[t[1]] | qn_p[t[2]] | qn_p[t[3]]) < 0) {
                plain_el[e] = 0;
                rb_els.push_back(e);
            }
        }
        std::vector<int> elist_v;
        elist_v.reserve(8 * rb_els.size());
        for (int e : rb_els) {
            const int *t = tets_p + 4 * (size_t)e;
            int qs[8], c = 0;
            Term tm[2];
            for (int a = 0; a < 4; a++) {
                const int nt_ = terms_of(mc, t[a], tm);
                for (int k = 0; k < nt_; k++) {
                    bool seen = false;
                    for (int z = 0; z < c; z++) seen |= qs[z] == tm[k].q;
                    if (!seen) qs[c++] = tm[k].q;
                }
            }
            eptr[e] = (int)elist_v.size();
            elen[e] = c;
            for (int z = 0; z < c; z++) elist_v.push_back(qs[z]);
        }
        elist.resize(elist_v.size());
        if (!elist_v.empty()) std::copy(elist_v.begin(), elist_v.end(), elist.data());
        if (nt_sc > 1) {
            std::vector<std::vector<int>> tc((size_t)nt_sc, std::vector<int>((size_t)nqn, 0));
#pragma omp parallel num_threads(nt_sc)
            {
                const int me = omp_get_thread_num();
                const int e0 = (int)((long long)E * me / nt_sc), e1 = (int)((long long)E * (me + 1) / nt_sc);
                int *c = tc[me].data();
                const int *ep = eptr.data(), *el_n = elen.data(), *el = elist.data();
                const char *pl = plain_el.data();
                for (int e = e0; e < e1; e++) {
                    if (pl[e]) {
                        const int *t = tets_p + 4 * (size_t)e;
                        c[qn_p[t[0]]]++; c[qn_p[t[1]]]++; c[qn_p[t[2]]]++; c[qn_p[t[3]]]++;
                    } else {
                        const int k0 = ep[e], k1 = k0 + el_n[e];
                        for (int k = k0; k < k1; k++) c[el[k]]++;
                    }
                }
            }
            for (int p = 0; p < nqn; p++) {
                int s = 0;
                for (int t = 0; t < nt_sc; t++) { const int v = tc[t][p]; tc[t][p] = s; s += v; }
                iptr[p + 1] = iptr[p] + s;
            }
            ielem.resize((size_t)iptr[nqn]);
#pragma omp parallel num_threads(nt_sc)
            {
                const int me = omp_get_thread_num();
                const int e0 = (int)((long long)E * me / nt_sc), e1 = (int)((long long)E * (me + 1) / nt_sc);
                int *off = tc[me].data(), *out = ielem.data();
                const int *ip = iptr.data(), *ep = eptr.data(), *el_n = elen.data(), *el = elist.data();
                const char *pl = plain_el.data();
                for (int p = 0; p < nqn; p++) off[p] += ip[p];
                for (int e = e0; e < e1; e++) {
                    if (pl[e]) {
                        const int *t = tets_p + 4 * (size_t)e;
                        out[off[qn_p[t[0]]]++] = e; out[off[qn_p[t[1]]]++] = e;
                        out[off[qn_p[t[2]]]++] = e; out[off[qn_p[t[3]]]++] = e;
                    } else {
                        const int k0 = ep[e], k1 = k0 + el_n[e];
                        for (int k = k0; k < k1; k++) out[off[el[k]]++] = e;
                    }
                }
            }
        } else {
            for (int e = 0; e < E; e++) {
                if (plain_el[e]) {
                    const int *t = tets_p + 4 * (size_t)e;
                    iptr[qn_p[t[0]] + 1]++; iptr[qn_p[t[1]] + 1]++; iptr[qn_p[t[2]] + 1]++; iptr[qn_p[t[3]] + 1]++;
                } else {
                    const int k0 = eptr[e], k1 = k0 + elen[e];
                    for (int k = k0; k < k1; k++) iptr[elist[k] + 1]++;
                }
            }
            for (int p = 0; p < nqn; p++) iptr[p + 1] += iptr[p];
            ielem.resize((size_t)iptr[nqn]);
            std::vector<int> fill(iptr.begin(), iptr.end() - 1);
            for (int e = 0; e < E; e++) {
                if (plain_el[e]) {
                    const int *t = tets_p + 4 * (size_t)e;
                    ielem[fill[qn_p[t[0]]]++] = e; ielem[fill[qn_p[t[1]]]++] = e;
                    ielem[fill[qn_p[t[2]]]++] = e; ielem[fill[qn_p[t[3]]]++] = e;
                } else {
                    const int k0 = eptr[e], k1 = k0 + elen[e];
                    for (int k = k0; k < k1; k++) ielem[fill[elist[k]]++] = e;
                }
            }
        }
    }
    lap("lists");

    // 3. Pass 1: count 3x3 block neighbors per q-node
    Bsr3 B;
    B.n = 3 * nqn;
    B.nb = nqn;
    B.bptr.assign((size_t)nqn + 1, 0);
#pragma omp parallel
    {
        std::vector<int> stamp(nqn, -1);
#pragma omp for schedule(static, 256)
        for (int p = 0; p < nqn; p++) {
            int cnt = 1;
            stamp[p] = p;
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                if (plain_all || plain_el[e]) {
                    const int *t = &mc.tets[4 * (size_t)e];
                    for (int a = 0; a < 4; a++) {
                        const int q = mc.qn[t[a]];
                        if (stamp[q] != p) { stamp[q] = p; cnt++; }
                    }
                } else {
                    const int z0 = eptr[e], z1 = z0 + elen[e];
                    for (int z = z0; z < z1; z++) {
                        const int q = elist[z];
                        if (stamp[q] != p) { stamp[q] = p; cnt++; }
                    }
                }
            }
            B.bptr[p + 1] = cnt;
        }
    }
    for (int p = 0; p < nqn; p++) B.bptr[p + 1] += B.bptr[p];
    const size_t nnzb = (size_t)B.bptr[nqn];
    B.bcol.resize(nnzb);
    B.bval.reset(new float[9 * nnzb]);
    NoInitVec<double> dg((size_t)B.n);
    lap("counts");

    // 4. Pass 2: fused insertion-sort + bcol + L1-hot float32 block gather directly into B.bval!
    double mean = 0;
#pragma omp parallel reduction(+ : mean)
    {
        std::vector<int> slot(nqn, -1), row;
        double lam = m.lam, mu = m.mu;
        float lamf = (float)lam, muf = (float)mu;
        row.reserve(64);
        double ke[144], blk[9];
        Term tm[4][2];
        int ntm[4];
#pragma omp for schedule(static, 256)
        for (int p = 0; p < nqn; p++) {
            row.clear();
            row.push_back(p);
            slot[p] = 0;
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                if (plain_all || plain_el[e]) {
                    const int *t = &mc.tets[4 * (size_t)e];
                    for (int a = 0; a < 4; a++) {
                        const int q = mc.qn[t[a]];
                        if (slot[q] < 0) { slot[q] = 0; row.push_back(q); }
                    }
                } else {
                    const int z0 = eptr[e], z1 = z0 + elen[e];
                    for (int z = z0; z < z1; z++) {
                        const int q = elist[z];
                        if (slot[q] < 0) { slot[q] = 0; row.push_back(q); }
                    }
                }
            }
            const int len = (int)row.size();
            if (len <= 32) {
                int *rp = row.data();
                for (int i = 1; i < len; i++) {
                    const int key = rp[i];
                    int j = i - 1;
                    while (j >= 0 && rp[j] > key) { rp[j + 1] = rp[j]; j--; }
                    rp[j + 1] = key;
                }
            } else {
                std::sort(row.begin(), row.end());
            }
            const std::ptrdiff_t o0 = B.bptr[p];
            int *bc = &B.bcol[(size_t)o0];
            for (int k = 0; k < len; k++) { bc[k] = row[k]; slot[row[k]] = k; }
            float *ap = &B.bval[9 * (size_t)o0];
            std::fill(ap, ap + 9 * (size_t)len, 0.0f);
            for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                const int e = ielem[k];
                const int *t = &mc.tets[4 * (size_t)e];
                const float *g = &grad4[13 * (size_t)e];
                if (multi) { m.elem_lame(e, lam, mu); lamf = (float)lam; muf = (float)mu; }
                if (plain_all || plain_el[e]) {
                    int a = 0;
                    for (; a < 4; a++) if (mc.qn[t[a]] == p) break;
                    if (a >= 4) continue;
                    int kbs[4];
                    for (int b = 0; b < 4; b++) kbs[b] = 9 * slot[mc.qn[t[b]]];
                    const float vol = g[12], vl = vol * lamf, vm = vol * muf, vlm = vl + vm;
                    const float *ga = g + 3 * a;
                    const float ga0 = ga[0], ga1 = ga[1], ga2 = ga[2];
                    const float l0 = vl * ga0, l1 = vl * ga1, l2 = vl * ga2;
                    const float m0 = vm * ga0, m1 = vm * ga1, m2 = vm * ga2;
                    const float lm0 = vlm * ga0, lm1 = vlm * ga1, lm2 = vlm * ga2;
                    for (int b = 0; b < 4; b++) {
                        float *bk = ap + kbs[b];
                        const float *gb = g + 3 * b;
                        const float gb0 = gb[0], gb1 = gb[1], gb2 = gb[2];
                        const float dd = m0 * gb0 + m1 * gb1 + m2 * gb2;
                        bk[0] += lm0 * gb0 + dd;
                        bk[1] += l0 * gb1 + m1 * gb0;
                        bk[2] += l0 * gb2 + m2 * gb0;
                        bk[3] += l1 * gb0 + m0 * gb1;
                        bk[4] += lm1 * gb1 + dd;
                        bk[5] += l1 * gb2 + m2 * gb1;
                        bk[6] += l2 * gb0 + m0 * gb2;
                        bk[7] += l2 * gb1 + m1 * gb2;
                        bk[8] += lm2 * gb2 + dd;
                    }
                } else {
                    for (int i = 0; i < 144; i++) ke[i] = 0.0;
                    for (int a = 0; a < 4; a++) ntm[a] = terms_of(mc, t[a], tm[a]);
                    const double vol = (double)g[12];
                    for (int a = 0; a < 4; a++) {
                        const double ga0 = (double)g[3 * a], ga1 = (double)g[3 * a + 1], ga2 = (double)g[3 * a + 2];
                        const double ga[3] = {ga0, ga1, ga2};
                        for (int b = 0; b < 4; b++) {
                            const double gb0 = (double)g[3 * b], gb1 = (double)g[3 * b + 1], gb2 = (double)g[3 * b + 2];
                            const double gb[3] = {gb0, gb1, gb2};
                            const double dd = mu * (ga0 * gb0 + ga1 * gb1 + ga2 * gb2);
                            for (int i = 0; i < 3; i++)
                                for (int j = 0; j < 3; j++) {
                                    double v = lam * ga[i] * gb[j] + mu * ga[j] * gb[i];
                                    if (i == j) v += dd;
                                    ke[12 * (3 * a + i) + 3 * b + j] += vol * v;
                                }
                        }
                    }
                    for (int a = 0; a < 4; a++)
                        for (int ta = 0; ta < ntm[a]; ta++) {
                            if (tm[a][ta].q != p) continue;
                            for (int b = 0; b < 4; b++)
                                for (int tb = 0; tb < ntm[b]; tb++) {
                                    term_block(mc, ke, 12, a, tm[a][ta], b, tm[b][tb], blk);
                                    float *bk = ap + 9 * slot[tm[b][tb].q];
                                    for (int z = 0; z < 9; z++) bk[z] += (float)blk[z];
                                }
                        }
                }
            }
            const float *dk = ap + 9 * slot[p];
            dg[3 * p] = (double)dk[0]; dg[3 * p + 1] = (double)dk[4]; dg[3 * p + 2] = (double)dk[8];
            mean += (double)dk[0] + (double)dk[4] + (double)dk[8];
            for (int q : row) slot[q] = -1;
        }
    }
    lap("gather");
    if (!m.slip.empty())
        turn_slip_blocks(m, mc, dg.data(), [&](int I, const int *&col, int &len) { len = (int)(B.bptr[I + 1] - B.bptr[I]); col = &B.bcol[(size_t)B.bptr[I]]; return 1; },
                         [&](int I, int k, double *b, bool put) {
                             float *v = &B.bval[9 * ((size_t)B.bptr[I] + (size_t)k)];
                             for (int z = 0; z < 9; z++) { if (put) v[z] = (float)b[z]; else b[z] = v[z]; }
                         });

    // 5. Fixed DOFs + exact dinv (bitmask-skipped on 99% of blocks with no fixed DOFs)
    mean /= std::max(1, B.n);
    std::vector<uint8_t> node_off((size_t)nqn, 0);
    B.dinv.resize((size_t)B.n);
#pragma omp parallel for schedule(static) if (nqn > FS_PAR_MIN / 4)
    for (int p = 0; p < nqn; p++) {
        uint8_t m3 = 0;
        for (int i = 0; i < 3; i++) {
            const int r = 3 * p + i;
            const bool o = mc.fixed[r] || dg[r] == 0.0;
            if (o) m3 |= (uint8_t)(1u << i);
            const double d = o ? mean : dg[r];
            B.dinv[r] = (d != 0.0) ? (1.0 / d) : 1.0;
        }
        node_off[p] = m3;
    }
    const float meanf = (float)mean;
#pragma omp parallel for schedule(static) if (nqn > FS_PAR_MIN / 4)
    for (int I = 0; I < nqn; I++) {
        const uint8_t mi = node_off[I];
        const std::ptrdiff_t o0 = B.bptr[I], o1 = B.bptr[I + 1];
        for (std::ptrdiff_t q = o0; q < o1; q++) {
            const int J = B.bcol[q];
            const uint8_t mj = node_off[J];
            if ((mi | mj) == 0) continue;
            float *v = &B.bval[9 * (size_t)q];
            for (int i = 0; i < 3; i++) {
                if (mi & (1u << i)) {
                    v[3 * i] = v[3 * i + 1] = v[3 * i + 2] = 0.0f;
                    if (J == I) v[3 * i + i] = meanf;
                } else if (mj) {
                    if (mj & 1u) v[3 * i] = 0.0f;
                    if (mj & 2u) v[3 * i + 1] = 0.0f;
                    if (mj & 4u) v[3 * i + 2] = 0.0f;
                }
            }
        }
    }
    lap("fixed");
    return B;
}

Bsr3 assemble_coarse_bsr(const Model &m, const Coarse &c)
{
    return assemble_tet4_bsr(m, c.mc);
}

Csr assemble_coarse(const Model &m, const Coarse &c) { return assemble_tet4_linear(m, c.mc); }

// ---------------------------------------------------------------- stress
double mises(const double *s)
{
    return std::sqrt(0.5 * ((s[0] - s[1]) * (s[0] - s[1]) + (s[1] - s[2]) * (s[1] - s[2]) + (s[2] - s[0]) * (s[2] - s[0])) + 3 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
}

// ccx's rule for C3D10: integration point stresses, linear extrapolation to the corners, mid-side nodes = mean of
// their two corners, then the mean over the elements at a node. at(e, ji, gp): the stress gp at the four
// points of element e with the inverse Jacobians ji.
template <class At> static void average_at_nodes(const Model &m, At at, Vec &S)
{
    const double GA = 0.5854101966249685, GB = 0.1381966011250105;
    S.assign(6 * (size_t)m.n_nodes, 0.0);
    std::vector<int> cnt(m.n_nodes, 0);
    const bool has_ji = !m.jinv.empty();
    double dN4[120];
    if (!has_ji) fs_tet10_ref_grads4(dN4);
#pragma omp parallel
    {
        const int nt = omp_get_num_threads(), me = omp_get_thread_num();
        const int lo = (int)((long long)m.n_nodes * me / nt), hi = (int)((long long)m.n_nodes * (me + 1) / nt);
        double xe[30], ji[36], wd[4], gp[24], nv[60];
        for (int e = 0; e < m.n_elems; e++) {
            const int *c = &m.tets[10 * (size_t)e];
            bool mine = false;
            for (int a = 0; a < 10; a++) mine |= (c[a] >= lo && c[a] < hi);
            if (!mine) continue;
            if (!has_ji) {
                for (int a = 0; a < 10; a++)
                    for (int i = 0; i < 3; i++) xe[3 * a + i] = m.X[3 * (size_t)c[a] + i];
                fs_tet10_geom_t(dN4, xe, ji, wd);
            }
            at(e, has_ji ? &m.jinv[36 * (size_t)e] : ji, gp);
            for (int k = 0; k < 6; k++) {
                double sum = gp[k] + gp[6 + k] + gp[12 + k] + gp[18 + k];
                for (int i = 0; i < 4; i++) nv[6 * i + k] = (gp[6 * i + k] - GB * sum) / (GA - GB);
                for (int q = 0; q < 6; q++) nv[6 * (4 + q) + k] = 0.5 * (nv[6 * EDGE_I[q] + k] + nv[6 * EDGE_J[q] + k]);
            }
            for (int a = 0; a < 10; a++)
                if (c[a] >= lo && c[a] < hi) {
                    for (int k = 0; k < 6; k++) S[6 * (size_t)c[a] + k] += nv[6 * a + k];
                    cnt[c[a]]++;
                }
        }
    }
#pragma omp parallel for schedule(static)
    for (int k = 0; k < m.n_nodes; k++)
        if (cnt[k])
            for (int i = 0; i < 6; i++) S[6 * (size_t)k + i] /= cnt[k];
}

// Nodal stresses and nodal forces K u of isotropic elements, all steps in one pass over the elements: the geometry of four
// elements at a time, then for each step the gradients in reference coordinates (one table for all elements), the stresses and
// the forces they make. S and F: one entry per step, null where the step does not need the field.
void nodal_fields(const Model &m, const std::vector<const Vec *> &U, const std::vector<Vec *> &S, const std::vector<Vec *> &F)
{
    const double GA = 0.5854101966249685, GB = 0.1381966011250105;
    const int ns = (int)U.size(), nn = m.n_nodes;
    double dN[120];
    fs_tet10_ref_grads4(dN);
    std::vector<int> cnt((size_t)nn, 0);
    for (Vec *v : S) if (v && v->size() != 6 * (size_t)nn) resize_pages(*v, 6 * (size_t)nn);
    for (Vec *v : F) if (v && v->size() != 3 * (size_t)nn) resize_pages(*v, 3 * (size_t)nn);
    // blk[b]: which of up to 64 equal ranges of node numbers the 16 elements from 16 b touch, so that a thread skips the
    // elements far from its nodes without reading them
    int sh = 0;
    while (((nn - 1) >> sh) > 63) sh++;
    std::vector<uint64_t> blk((size_t)(m.n_elems + 15) / 16);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t b = 0; b < (std::ptrdiff_t)blk.size(); b++) {
        uint64_t w = 0;
        const size_t end = 10 * std::min<size_t>(16 * (size_t)b + 16, (size_t)m.n_elems);
        for (size_t i = 160 * (size_t)b; i < end; i++) w |= (uint64_t)1 << (m.tets[i] >> sh);
        blk[(size_t)b] = w;
    }
#pragma omp parallel
    {
        // A thread sums into its own range of nodes: elements across a border are computed by each side
        const int nt = omp_get_num_threads(), me = omp_get_thread_num();
        const int lo = (int)((long long)nn * me / nt), hi = (int)((long long)nn * (me + 1) / nt);
        for (Vec *v : S) if (v) std::fill(v->begin() + 6 * (std::ptrdiff_t)lo, v->begin() + 6 * (std::ptrdiff_t)hi, 0.0);
        for (Vec *v : F) if (v) std::fill(v->begin() + 3 * (std::ptrdiff_t)lo, v->begin() + 3 * (std::ptrdiff_t)hi, 0.0);
        typedef __m256d D;
        auto set = [](double v) { return _mm256_set1_pd(v); };
        // H[3 i + k] = sum_a v_ai dN_a/dxi_k at point g
        auto grad = [&](int g, const D *v, D *H) {
            for (int i = 0; i < 3; i++) {
                D h0 = _mm256_setzero_pd(), h1 = h0, h2 = h0;
                const double *d = dN + 30 * g;
                for (int a = 0; a < 10; a++, d += 3) {
                    const D x = v[3 * a + i];
                    h0 = _mm256_fmadd_pd(x, _mm256_broadcast_sd(d), h0);
                    h1 = _mm256_fmadd_pd(x, _mm256_broadcast_sd(d + 1), h1);
                    h2 = _mm256_fmadd_pd(x, _mm256_broadcast_sd(d + 2), h2);
                }
                H[3 * i] = h0; H[3 * i + 1] = h1; H[3 * i + 2] = h2;
            }
        };
        // out[3 a + i] of four elements, from the node vector x
        auto gather = [](const double *x, const int *const *c, D *out) {
            const __m256i three = _mm256_set_epi64x(0, -1, -1, -1);
            for (int a = 0; a < 10; a++) {
                const D r0 = _mm256_maskload_pd(x + 3 * (size_t)c[0][a], three), r1 = _mm256_maskload_pd(x + 3 * (size_t)c[1][a], three);
                const D r2 = _mm256_maskload_pd(x + 3 * (size_t)c[2][a], three), r3 = _mm256_maskload_pd(x + 3 * (size_t)c[3][a], three);
                const D t0 = _mm256_unpacklo_pd(r0, r1), t1 = _mm256_unpackhi_pd(r0, r1), t2 = _mm256_unpacklo_pd(r2, r3), t3 = _mm256_unpackhi_pd(r2, r3);
                out[3 * a] = _mm256_permute2f128_pd(t0, t2, 0x20);
                out[3 * a + 1] = _mm256_permute2f128_pd(t1, t3, 0x20);
                out[3 * a + 2] = _mm256_permute2f128_pd(t0, t2, 0x31);
            }
        };
        const D ga = set(1.0 / (GA - GB)), gb = set(GB), half = set(0.5), two = set(2.0), w24 = set(1.0 / 24.0);
        int el[4], nl = 0;
        auto batch = [&] {
            const int *c[4];
            alignas(32) double la[4], mu_[4];
            for (int l = 0; l < 4; l++) { // the last batch repeats an element, its extra lanes are not summed
                const int e = el[l < nl ? l : 0];
                c[l] = &m.tets[10 * (size_t)e];
                m.elem_lame(e, la[l], mu_[l]);
            }
            const D lam = _mm256_load_pd(la), mu = _mm256_load_pd(mu_), mu2 = _mm256_mul_pd(two, mu);
            unsigned own[4] = {0, 0, 0, 0};
            for (int l = 0; l < nl; l++)
                for (int a = 0; a < 10; a++)
                    if (c[l][a] >= lo && c[l][a] < hi) { own[l] |= 1u << a; cnt[(size_t)c[l][a]]++; }
            D v[30], ji[36], w[4], H[9], J[9];
            gather(m.X.data(), c, v);
            for (int g = 0; g < 4; g++) {
                grad(g, v, J);
                auto cof = [&](int a, int b, int p, int q) { return _mm256_fmsub_pd(J[a], J[b], _mm256_mul_pd(J[p], J[q])); };
                D *o = ji + 9 * g;
                o[0] = cof(4, 8, 5, 7); o[1] = cof(2, 7, 1, 8); o[2] = cof(1, 5, 2, 4);
                o[3] = cof(5, 6, 3, 8); o[4] = cof(0, 8, 2, 6); o[5] = cof(2, 3, 0, 5);
                o[6] = cof(3, 7, 4, 6); o[7] = cof(1, 6, 0, 7); o[8] = cof(0, 4, 1, 3);
                const D det = _mm256_fmadd_pd(J[0], o[0], _mm256_fmadd_pd(J[1], o[3], _mm256_mul_pd(J[2], o[6]))), id = _mm256_div_pd(set(1.0), det);
                for (int k = 0; k < 9; k++) o[k] = _mm256_mul_pd(o[k], id);
                w[g] = _mm256_mul_pd(det, w24);
            }
            for (int s = 0; s < ns; s++) {
                if (!S[s] && !F[s]) continue;
                gather(U[s]->data(), c, v);
                D gp[24], f[30];
                for (D &x : f) x = _mm256_setzero_pd();
                for (int g = 0; g < 4; g++) {
                    grad(g, v, J);
                    const D *o = ji + 9 * g;
                    for (int i = 0; i < 3; i++)
                        for (int k = 0; k < 3; k++) H[3 * i + k] = _mm256_fmadd_pd(J[3 * i], o[k], _mm256_fmadd_pd(J[3 * i + 1], o[3 + k], _mm256_mul_pd(J[3 * i + 2], o[6 + k])));
                    const D tr = _mm256_mul_pd(lam, _mm256_add_pd(H[0], _mm256_add_pd(H[4], H[8])));
                    D *q = gp + 6 * g;
                    q[0] = _mm256_fmadd_pd(mu2, H[0], tr);
                    q[1] = _mm256_fmadd_pd(mu2, H[4], tr);
                    q[2] = _mm256_fmadd_pd(mu2, H[8], tr);
                    q[3] = _mm256_mul_pd(mu, _mm256_add_pd(H[1], H[3]));
                    q[4] = _mm256_mul_pd(mu, _mm256_add_pd(H[5], H[7]));
                    q[5] = _mm256_mul_pd(mu, _mm256_add_pd(H[2], H[6]));
                    if (!F[s]) continue;
                    static const int at[9] = {0, 3, 5, 3, 1, 4, 5, 4, 2};
                    for (int i = 0; i < 3; i++) {
                        const D s0 = _mm256_mul_pd(w[g], q[at[3 * i]]), s1 = _mm256_mul_pd(w[g], q[at[3 * i + 1]]), s2 = _mm256_mul_pd(w[g], q[at[3 * i + 2]]);
                        D r[3];
                        for (int k = 0; k < 3; k++) r[k] = _mm256_fmadd_pd(s0, o[3 * k], _mm256_fmadd_pd(s1, o[3 * k + 1], _mm256_mul_pd(s2, o[3 * k + 2])));
                        const double *d = dN + 30 * g;
                        for (int a = 0; a < 10; a++, d += 3)
                            f[3 * a + i] = _mm256_fmadd_pd(r[0], _mm256_broadcast_sd(d), _mm256_fmadd_pd(r[1], _mm256_broadcast_sd(d + 1), _mm256_fmadd_pd(r[2], _mm256_broadcast_sd(d + 2), f[3 * a + i])));
                    }
                }
                if (F[s]) {
                    alignas(32) double t[30][4];
                    for (int k = 0; k < 30; k++) _mm256_store_pd(t[k], f[k]);
                    double *out = F[s]->data();
                    for (int l = 0; l < nl; l++)
                        for (int a = 0; a < 10; a++)
                            if (own[l] >> a & 1)
                                for (int i = 0; i < 3; i++) out[3 * (size_t)c[l][a] + (size_t)i] += t[3 * a + i][l];
                }
                if (S[s]) {
                    alignas(32) double t[10][6][4];
                    for (int k = 0; k < 6; k++) {
                        const D sum = _mm256_mul_pd(gb, _mm256_add_pd(_mm256_add_pd(gp[k], gp[6 + k]), _mm256_add_pd(gp[12 + k], gp[18 + k])));
                        D n[4];
                        for (int i = 0; i < 4; i++) { n[i] = _mm256_mul_pd(_mm256_sub_pd(gp[6 * i + k], sum), ga); _mm256_store_pd(t[i][k], n[i]); }
                        for (int q = 0; q < 6; q++) _mm256_store_pd(t[4 + q][k], _mm256_mul_pd(half, _mm256_add_pd(n[EDGE_I[q]], n[EDGE_J[q]])));
                    }
                    double *out = S[s]->data();
                    for (int l = 0; l < nl; l++)
                        for (int a = 0; a < 10; a++)
                            if (own[l] >> a & 1)
                                for (int k = 0; k < 6; k++) out[6 * (size_t)c[l][a] + (size_t)k] += t[a][k][l];
                }
            }
            nl = 0;
        };
        uint64_t range = 0; // of this thread's nodes
        if (lo < hi) for (int b = lo >> sh; b <= (hi - 1) >> sh; b++) range |= (uint64_t)1 << b;
        for (size_t b = 0; b < blk.size(); b++) {
            if (!(blk[b] & range)) continue;
            for (int e = 16 * (int)b; e < std::min(16 * (int)b + 16, m.n_elems); e++) {
                const int *c = &m.tets[10 * (size_t)e];
                bool mine = false;
                for (int a = 0; a < 10; a++) mine |= (c[a] >= lo) & (c[a] < hi);
                if (!mine) continue;
                el[nl++] = e;
                if (nl == 4) batch();
            }
        }
        if (nl) batch();
        for (Vec *v : S)
            if (v)
                for (int k = lo; k < hi; k++)
                    if (cnt[(size_t)k] > 1) {
                        const double q = 1.0 / cnt[(size_t)k];
                        for (int i = 0; i < 6; i++) (*v)[6 * (size_t)k + (size_t)i] *= q;
                    }
    }
}

void nodal_stress(const Model &m, const Vec &u, Vec &S) { nodal_fields(m, {&u}, {&S}, {nullptr}); }

void nodal_stress(const Model &m, const std::function<void(int, const double *, double *)> &at, Vec &S) { average_at_nodes(m, at, S); }

} // namespace fs
