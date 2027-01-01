// The stiffness matrix of tet10 elements node by node, for a factorization: T' K T, fixed dofs and dofs without stiffness as
// identity rows scaled by the mean diagonal. Node b holds the rows first[b] .. first[b + 1] (always 3) and the neighbours
// bc[bp[b] .. bp[b + 1]), itself first and the others in no order; val holds its rows one after the other, each over all its
// neighbours. A node held in all directions is coupled with nothing. The pattern is enough for the symbolic part of a factorization, the values can wait until they are needed.
#pragma once
#include "fastsolve.hpp"
#include "spchol_team.hpp"

namespace fs {

// theta x r = W theta with W = [[0, r2, -r1], [-r2, 0, r0], [r1, -r0, 0]]
static inline void cross_mat(const double *r, double *W)
{
    W[0] = 0; W[1] = r[2]; W[2] = -r[1];
    W[3] = -r[2]; W[4] = 0; W[5] = r[0];
    W[6] = r[1]; W[7] = -r[0]; W[8] = 0;
}

// Column-major 3x3 orthogonal matrix Q = [e1, e2, e3]: u_global = Q * q_local, f_local = Q^T * f_global
static inline void q_to_u(const double *Q, const double *q, double *u)
{
    const double q0 = q[0], q1 = q[1], q2 = q[2];
    u[0] = Q[0] * q0 + Q[3] * q1 + Q[6] * q2;
    u[1] = Q[1] * q0 + Q[4] * q1 + Q[7] * q2;
    u[2] = Q[2] * q0 + Q[5] * q1 + Q[8] * q2;
}
static inline void u_to_q(const double *Q, const double *u, double *q)
{
    const double u0 = u[0], u1 = u[1], u2 = u[2];
    q[0] = Q[0] * u0 + Q[1] * u1 + Q[2] * u2;
    q[1] = Q[3] * u0 + Q[4] * u1 + Q[5] * u2;
    q[2] = Q[6] * u0 + Q[7] * u1 + Q[8] * u2;
}

// Rows r0, r1, r2 of one node's block row, at column kb: += vol * Ba' D Bb of an isotropic tet4 with the gradients ga and gb
static inline void tet4_add_ke(const double *ga, const double *gb, double lam, double mu, double vol, int kb, double *r0, double *r1, double *r2)
{
    const double dd = mu * (ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]);
    r0[kb]     += vol * ((lam + mu) * ga[0] * gb[0] + dd);
    r0[kb + 1] += vol * (lam * ga[0] * gb[1] + mu * ga[1] * gb[0]);
    r0[kb + 2] += vol * (lam * ga[0] * gb[2] + mu * ga[2] * gb[0]);
    r1[kb]     += vol * (lam * ga[1] * gb[0] + mu * ga[0] * gb[1]);
    r1[kb + 1] += vol * ((lam + mu) * ga[1] * gb[1] + dd);
    r1[kb + 2] += vol * (lam * ga[1] * gb[2] + mu * ga[2] * gb[1]);
    r2[kb]     += vol * (lam * ga[2] * gb[0] + mu * ga[0] * gb[2]);
    r2[kb + 1] += vol * (lam * ga[2] * gb[1] + mu * ga[1] * gb[2]);
    r2[kb + 2] += vol * ((lam + mu) * ga[2] * gb[2] + dd);
}

struct Term { int q; bool rot; int slave; }; // one q-node an element node feeds: identity, or W of a slave when rot

static inline int terms_of(const Model &m, int node, Term *t)
{
    if (m.qn[node] >= 0) {
        t[0] = {m.qn[node], false, -1};
        return 1;
    }
    const Model::Slave &s = m.slaves[m.slave_of[node]];
    t[0] = {s.ref_q, false, -1};
    t[1] = {s.rot_q, true, m.slave_of[node]};
    return 2;
}

// blk = Ta' K_ab Tb for one pair of terms; ke has nd = 3 npe columns
static inline void term_block(const Model &m, const double *ke, int nd, int a, const Term &ta, int b, const Term &tb, double *blk)
{
    double W[9], tmp[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) blk[3 * i + j] = ke[nd * (3 * a + i) + 3 * b + j];
    if (ta.rot) { // W_a' K_ab
        cross_mat(m.slaves[ta.slave].r, W);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) tmp[3 * i + j] = W[i] * blk[j] + W[3 + i] * blk[3 + j] + W[6 + i] * blk[6 + j];
        for (int i = 0; i < 9; i++) blk[i] = tmp[i];
    }
    if (tb.rot) { // ... W_b
        cross_mat(m.slaves[tb.slave].r, W);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) tmp[3 * i + j] = blk[3 * i] * W[j] + blk[3 * i + 1] * W[3 + j] + blk[3 * i + 2] * W[6 + j];
        for (int i = 0; i < 9; i++) blk[i] = tmp[i];
    }
}

struct NodeMat {
    int nb = 0;
    std::vector<int> first, bp;
    NoInitVec<int> bc;
    NoInitVec<double> val;
    // fixed: the held dofs, null: Model::fixed. Several materials are fine; turned axes, ties, springs and equations are not in it.
    void pattern(const Model &m, CholTeam team, int nt, const char *fixed = nullptr);
    void values(const Model &m, CholTeam team, int nt, const char *fixed = nullptr); // after pattern() on the same model

    // The values node by node, for a factorization that asks for a row when it needs it: `val` is never held. After pattern()
    // on the same model, which has to stay as it is as long as this lives.
    struct Rows {
        Rows(const NodeMat &p, const Model &m, CholTeam team, int nt, const char *fixed = nullptr);
        // The rows of node b into v, in the order of val; place: nb ints of the calling thread; one: the diagonal of a held
        // dof and of one without stiffness, both go into `off` if given; sum: the diagonal of K is added to it.
        void row(int b, double *v, int *place, double one, double *sum = nullptr, std::vector<int> *off = nullptr) const;
    private:
        const NodeMat &p;
        const Model &m;
        const char *fixed;
        alignas(32) double dN[4][3][12] = {}; // [Gauss point][direction][node], padded to whole vectors
        NoInitVec<double> own; // a run may have given Model::jinv away
        const double *jinv = nullptr, *wdet = nullptr;
        bool held(int q) const { const char *f = fixed + 3 * (size_t)q; return f[0] && f[1] && f[2]; }
    };

private:
    std::vector<int> iptr, inc; // the element nodes that feed node b: 10 * element + local node
};

} // namespace fs
