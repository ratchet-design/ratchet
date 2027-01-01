"""The little sparse algebra and the pairing the mesher needs, on numpy and its own native library. scipy.sparse and scipy.optimize would do
the same, but only loading them holds 43 MB for as long as the mesher waits for work."""
import numpy as np

from . import kernels as _kn


class Csr:
    """Rows of a sparse matrix: the entries data[indptr[i]:indptr[i + 1]] of row i stand in the columns indices[...], rising."""
    __slots__ = ("indptr", "indices", "data", "shape")

    def __init__(self, indptr, indices, data, shape): self.indptr, self.indices, self.data, self.shape = indptr, indices, data, shape

    def __matmul__(self, B):
        """Times a full (n, k) array."""
        if B.shape[1] == 3 and (out := _kn.csr_mul3(self, B)) is not None: return out
        out = np.empty((self.shape[0], B.shape[1])); i = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        for k in range(B.shape[1]): out[:, k] = np.bincount(i, weights=self.data * B[self.indices, k], minlength=self.shape[0])
        return out

    def diagonal(self):
        i = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr)); m = i == self.indices
        return np.bincount(i[m], weights=self.data[m], minlength=self.shape[0])


def from_coo(v, r, c, shape):
    """Entries v at (r, c); those at the same place are added up."""
    key = np.asarray(r, np.int64) * shape[1] + np.asarray(c, np.int64); k, inv = np.unique(key, return_inverse=True)
    ptr = np.zeros(shape[0] + 1, np.int32); np.cumsum(np.bincount(k // max(shape[1], 1), minlength=shape[0]), out=ptr[1:])
    return Csr(ptr, (k % max(shape[1], 1)).astype(np.int32), np.bincount(inv.ravel(), weights=v, minlength=len(k)).astype(float), shape)


def edge_rows(edge_pairs, n4):
    """(indptr, indices) of the unique edges (low, high), sorted: the edges of node a are the places indptr[a]:indptr[a + 1], their other ends rise."""
    ptr = np.zeros(n4 + 1, np.int32); np.cumsum(np.bincount(edge_pairs[:, 0], minlength=n4), out=ptr[1:])
    return ptr, edge_pairs[:, 1].astype(np.int32)


def edge_ids(indptr, indices, p, q):
    """The place of each edge p-q in the table of edge_rows. ValueError when one is not there."""
    p, q = np.asarray(p, np.int32), np.asarray(q, np.int32); lo, hi = np.minimum(p, q).ravel(), np.maximum(p, q).ravel()
    if (out := _kn.edge_ids(indptr, indices, lo, hi)) is None:
        row = np.repeat(np.arange(len(indptr) - 1, dtype=np.int64), np.diff(indptr)); key = row << 32 | np.asarray(indices, np.int64)
        want = lo.astype(np.int64) << 32 | hi; out = np.searchsorted(key, want)
        bad = (out >= len(key)) | (key[np.minimum(out, len(key) - 1)] != want) if len(key) else np.ones(len(out), bool)
        out = np.where(bad, -1, out).astype(np.int32)
    if (miss := np.flatnonzero(out < 0)).size:
        raise ValueError(f"edge_ids: {miss.size} edges are not in the table, the first {lo[miss[0]]}-{hi[miss[0]]}")
    return out


def pairs(C):
    """(rows, columns) of the cheapest one-to-one pairing of a square cost matrix: every row in turn takes the shortest path to a free column
    (Jonker and Volgenant, Computing 38, 1987, the augmenting part; Kuhn 1955)."""
    C = np.ascontiguousarray(C, float); n = len(C)
    if C.ndim != 2 or C.shape != (n, n): raise ValueError(f"pairs: a square matrix, not {C.shape}")
    if not np.isfinite(C).all(): raise ValueError("pairs: a cost is NaN or infinite")
    if (col := _kn.pairs(C)) is not None: return np.arange(n), col
    u, v = np.zeros(n + 1), np.zeros(n + 1); of = np.zeros(n + 1, int)  # of[j]: the row at column j, both from 1; column 0 holds the new row
    for i in range(1, n + 1):
        of[0] = i; j = 0; best = np.full(n + 1, np.inf); way = np.zeros(n + 1, int); free = np.ones(n + 1, bool)
        while True:
            free[j] = False; r = of[j]; d = np.full(n + 1, np.inf); d[1:] = C[r - 1] - u[r] - v[1:]; m = free & (d < best); best[m] = d[m]; way[m] = j
            j = int(np.where(free, best, np.inf)[1:].argmin()) + 1; step = best[j]
            used = ~free
            u[of[used]] += step; v[used] -= step; best[free] -= step
            if of[j] == 0: break
        while j: of[j] = of[way[j]]; j = way[j]
    col = np.empty(n, int); col[of[1:] - 1] = np.arange(n); return np.arange(n), col
