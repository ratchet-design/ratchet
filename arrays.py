"""Work on large arrays of node numbers and small matrices that numpy's general functions do far slower: every level of a live update goes through these."""
from collections.abc import Mapping

import numpy as np


def det3(J):
    """Determinants of (..., 3, 3), written out: np.linalg.det makes one LAPACK call per matrix, and each of them wakes the BLAS threads (28,000 matrices took 5.7 s on a machine with 2 cores)."""
    return (J[..., 0, 0] * (J[..., 1, 1] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 1])
          - J[..., 0, 1] * (J[..., 1, 0] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 0])
          + J[..., 0, 2] * (J[..., 1, 0] * J[..., 2, 1] - J[..., 1, 1] * J[..., 2, 0]))


def _close(top, n): return top <= 8 * n + 1000  # the numbers lie close enough together for a table of all of them


def numbers(a):
    """np.unique of an array of whole numbers from 0 on."""
    a = np.asarray(a); top = int(a.max(initial=-1))
    if top < 0 or a.min() < 0 or not _close(top, a.size): return np.unique(a)
    t = np.zeros(top + 1, bool); t[a.ravel()] = True; return np.flatnonzero(t).astype(a.dtype)


def places(ids):
    """The function a -> np.searchsorted(ids, a) for increasing whole numbers from 0 on, read from a table: the row of each node number."""
    ids = np.asarray(ids)
    if not len(ids) or ids[0] < 0 or not _close(int(ids[-1]), len(ids)): return lambda a: np.searchsorted(ids, a)
    t = np.zeros(int(ids[-1]) + 2, np.int64); t[ids + 1] = 1; t = np.cumsum(t)  # t[k]: how many of them are below k
    return lambda a: t.take(a, mode="clip") if np.asarray(a).dtype.kind in "iu" else np.searchsorted(ids, a)


def triples(T, n):
    """One number per row of T (m, 3), whatever the order of its three node rows: equal for equal faces only. n: how many nodes there are."""
    a, b, c = np.asarray(T, np.int64).T; lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    if n < 1 << 21: return (lo << 42) | ((a + b + c - lo - hi) << 21) | hi
    return np.unique(np.column_stack([lo, a + b + c - lo - hi, hi]), axis=0, return_inverse=True)[1].ravel()


def singles(k):
    """Where the numbers stand that occur once in k, in the order of the numbers."""
    o = np.argsort(k); s = k[o]; new = np.ones(len(s) + 1, bool); new[1:-1] = s[1:] != s[:-1]; return o[new[1:] & new[:-1]]


def repeats(Q):
    """Does a row of the whole numbers Q (n, 3) come twice? Told from one number per row, and looked at closely only when two of those agree."""
    h = Q[:, 0] * 0x1E3779B97F4A7C15 + Q[:, 1] * 0x2545F4914F6CDD1D + Q[:, 2] * 0x5851F42D4C957F2D; h.sort()  # wraps around
    return bool((h[1:] == h[:-1]).any()) and len(np.unique(Q, axis=0)) < len(Q)


class Faces(Mapping):
    """{(three node numbers, the smallest first): number of the CAD face} of the outer triangles of a mesh, kept as arrays: `of` looks many up at once. The dict is made for who asks for single ones."""
    def __init__(self, rows, face): self.rows, self.face, self._d = np.sort(np.asarray(rows, np.int64).reshape(-1, 3), axis=1), np.asarray(face, np.int64).ravel(), None
    @classmethod
    def made(cls, d): return d if isinstance(d, cls) else cls(list(d), list(d.values()))  # from a dict of the same kind
    def __getstate__(self): return {**self.__dict__, "_d": None}
    def _all(self):
        if self._d is None: self._d = dict(zip(map(tuple, self.rows.tolist()), self.face.tolist()))
        return self._d
    def __getitem__(self, k): return self._all()[k]
    def __iter__(self): return iter(self._all())
    def __len__(self): return len(self.rows)
    def moved(self, off): return Faces(self.rows + off, self.face)  # the same triangles with every node number `off` higher
    def of(self, T, none=-1):
        """The CAD face of each row of T (n, 3), its corners in any order; `none` where the mesh has no such outer triangle."""
        T = np.asarray(T, np.int64).reshape(-1, 3)
        if not len(self) or not len(T): return np.full(len(T), none, np.int64)
        k = triples(np.concatenate([self.rows, T]), int(max(self.rows.max(), T.max())) + 1); own, k = k[:len(self)], k[len(self):]
        o = np.argsort(own, kind="stable"); at = o[np.searchsorted(own[o], k, "right") - 1]; return np.where(own[at] == k, self.face[at], none)


def pieces(C, corners, n):
    """A number per node that is the same for all nodes of one connected piece. C: the node rows of each element, its corners first.
    Every node points to the lowest one of the piece it is in so far, and pieces that meet in an element join (Shiloach, Vishkin 1982). An element inside
    one piece says nothing more and is left out, so nearly all are gone after two rounds. Without scipy, whose import takes longer than the mesh."""
    c = C[:, :corners]; f = np.arange(n)
    while len(c):
        g = f[c]; low = g.min(1); u = (g != low[:, None]).any(1); c, g, low = c[u], g[u], low[u]
        np.minimum.at(f, g.ravel(), np.repeat(low, corners)); h = f[f]
        while (h != f).any(): f = h; h = f[f]
    if C.shape[1] > corners: f[C[:, corners:]] = f[C[:, 0]][:, None]
    return f


class Near:
    """Which of the points Q (n, 3) lie near other points: a grid of cubes, for the some thousand points of two faces that meet. cKDTree does the same, but its import costs a check 0.2 s."""
    def __init__(self, Q): self.Q = np.asarray(Q, float); self.lo = self.Q.min(0); self.span = self.Q.max(0) - self.lo

    def _pairs(self, P, s):
        """For cubes of the side s: (rows of P, rows of Q) of all pairs from a cube and the 26 around it, so of all that are not farther apart than s. Some at a time, each row of P in one lot."""
        s = max(s, float(self.span.max()) / (1 << 20), 1e-300); c = np.floor((self.Q - self.lo) / s).astype(np.int64); nx, ny, nz = (c.max(0) + 1).tolist()
        key = (c[:, 0] * ny + c[:, 1]) * nz + c[:, 2]; o = np.argsort(key, kind="stable"); key = key[o]
        x, y, z = np.clip(np.floor((P - self.lo) / s), -2, [nx + 1, ny + 1, nz + 1]).astype(np.int64).T; d = np.array([-1, 0, 1])
        X, Y = x[:, None] + np.repeat(d, 3), y[:, None] + np.tile(d, 3); z0, z1 = np.maximum(z - 1, 0)[:, None], np.minimum(z + 1, nz - 1)[:, None]
        ok = (X >= 0) & (X < nx) & (Y >= 0) & (Y < ny) & (z0 <= z1); K = (X * ny + Y) * nz
        a = np.searchsorted(key, K + z0); m = np.where(ok, np.searchsorted(key, K + z1, "right") - a, 0); end = np.cumsum(m.sum(1)); i = 0
        while i < len(P):
            e = max(i + 1, int(np.searchsorted(end, (end[i - 1] if i else 0) + (1 << 20), "right"))); w = m[i:e].ravel(); t = np.cumsum(w)
            yield np.repeat(np.arange(i, e), m[i:e].sum(1)), o[np.repeat(a[i:e].ravel() - t + w, w) + np.arange(int(t[-1]))]; i = e

    def _dist2(self, P, i, j): d = P[i] - self.Q[j]; return np.einsum("ij,ij->i", d, d)

    def first(self, P, k=1):
        """(len(P), k): the rows of the k nearest points of Q for each of P, the nearest first."""
        P = np.asarray(P, float); n = len(self.Q); k = min(k, n); out = np.zeros((len(P), k), int); left = np.arange(len(P)); a, b = np.sort(self.span)[:0:-1]
        s = max(1.2 * np.sqrt(a * b * k / (np.pi * n)), a * k / n, 1e-9 * a) or 1.0  # as many as asked for, if they lie evenly on a face or a line
        far = np.linalg.norm(P - np.clip(P, self.lo, self.lo + self.span), axis=1) > self.span.max(); lone, left = left[far], left[~far]
        while len(left) and s < self.span.max():
            more = [left[:0]]
            for i, j in self._pairs(P[left], s):
                d = self._dist2(P[left], i, j); u = d <= s * s; i, j, d = i[u], j[u], d[u]; m = np.bincount(i, minlength=len(left)); u = m[i] >= k; i, j, d = i[u], j[u], d[u]
                o = np.argsort(i + d / (s * s * 1.001)); i, j = i[o], j[o]; at = np.flatnonzero(np.r_[True, i[1:] != i[:-1]]) if len(i) else i; out[left[i[at]]] = j[at[:, None] + np.arange(k)]; more.append(left[i[at]])
            left = np.setdiff1d(left, np.concatenate(more), assume_unique=True); s *= 2.5
        lone = np.r_[lone, left]; step = max(1, (1 << 18) // n)
        for w in (lone[i:i + step] for i in range(0, len(lone), step)):  # no cube leaves anything out for these: measured against all of Q
            d = sum(np.subtract.outer(P[w, q], self.Q[:, q]) ** 2 for q in range(3)); c = np.argpartition(d, k - 1, axis=1)[:, :k]; out[w] = np.take_along_axis(c, np.argsort(np.take_along_axis(d, c, 1), axis=1), 1)
        return out

    def within(self, P, r):
        """(rows of P, rows of Q) of all pairs not farther apart than r, which has a value for each of P; in the order of P."""
        P = np.asarray(P, float); c = np.ceil(np.log2(r / r.min())).astype(int); I, J = [], []
        for q in np.unique(c).tolist():  # points with a like distance together
            w = np.flatnonzero(c == q)
            for i, j in self._pairs(P[w], float(r[w].max())): u = self._dist2(P[w], i, j) <= r[w[i]] ** 2; I.append(w[i[u]]); J.append(j[u])
        i, j = np.concatenate(I), np.concatenate(J); o = np.argsort(i, kind="stable"); return i[o], j[o]


def apart(P, Q): d = np.asarray(P, float) - np.asarray(Q, float)[Near(Q).first(P)[:, 0]]; return float(np.sqrt((d * d).sum(1).min()))  # the smallest distance between a point of P and one of Q
