"""Whether a live mesh can judge its own peak stress. Two elements that share a node each have their own stress there; on a mesh that is fine enough they nearly agree. `spread`
is how much higher the peak would be if the values at a node did not agree with their average by what they differ from it: large where few elements cross the governing fillet or wall.
On the test parts (tests/live_levels.py) a level with a spread over TOO_COARSE was anything from right to far too low, so it names no range and says that it cannot judge the peak."""
import numpy as np
import arrays, contract
from viz import mises

TOO_COARSE = 30  # percent
TOO_STIFF = {"live": 4, "refined": 8}  # percent of the energy held wrongly: over it the full Check moved up to 32 % more (thin walls with one long element through them). Under it, on 55 test parts, live was more than 5 % short once (6.1 %) and refined never. Over it some levels are right all the same, so the words say "probably"
EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))  # the middle nodes in CalculiX' order
_A, _B = 0.5854101966249685, 0.1381966011250105
_L = np.full((4, 4), _B) + (_A - _B) * np.eye(4)  # barycentric coordinates of the 4 integration points
_dL = np.array([[1., 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]])
_D = np.concatenate([np.concatenate([(4 * L - 1)[:, None] * _dL, [4 * (L[i] * _dL[j] + L[j] * _dL[i]) for i, j in EDGES]]).T for L in _L])  # d N / d (L0 L1 L2) of the 10 nodes, 3 rows for each point
_X = np.linalg.inv(_L)  # integration points -> corners, linear (what CalculiX writes at the nodes before it averages)



def strains(X, c, U):
    """[strain (rows xx yy zz xy yz zx, tensor shear) of every element at its 4 integration points, [6, 4, elements], for every displacement of U], and the volume that goes with each point,
    [4, elements]. The 3 x 3 inverse is written out: np.linalg.solve calls the linear algebra library once per element, and with more than one thread every such call waits for its helpers: with
    other programs on every core this took minutes instead of a hundredth of a second. One component after the other and 1,024 elements at a time, so that the numbers stay near the processor."""
    n = len(c); W = np.empty((4, n)); E = [np.empty((6, 4, n)) for _ in U]; X, *U = (np.ascontiguousarray(np.asarray(a, float).T) for a in (X, *U))
    for a in range(0, n, 1024):
        q = c[a:a + 1024].T; at = lambda M: (_D @ M.take(q, 1)).reshape(3, 4, 3, -1)  # [x, g, a]: d x / d L_a at point g
        x, y, z = at(X); K = [[y[:, i] * z[:, j] - z[:, i] * y[:, j], z[:, i] * x[:, j] - x[:, i] * z[:, j], x[:, i] * y[:, j] - y[:, i] * x[:, j]] for i, j in ((1, 2), (2, 0), (0, 1))]
        d = x[:, 0] * K[0][0] + y[:, 0] * K[0][1] + z[:, 0] * K[0][2]
        if not d.all(): raise np.linalg.LinAlgError("an element without a volume")
        W[:, a:a + 1024] = np.abs(d) / 24; one = 1 / d; half = one / 2
        for u, e in zip(U, E):
            G = at(u); H = lambda i, k: K[0][k] * G[i][:, 0] + K[1][k] * G[i][:, 1] + K[2][k] * G[i][:, 2]  # d u_i / d x_k, times d
            for r, (i, k) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))): e[r, :, a:a + 1024] = H(i, i) * one if i == k else (H(i, k) + H(k, i)) * half
    return E, W


def element_strains(X, c, u):
    """The same strain at the 10 nodes of every element, [elements, 10, 6]."""
    C = _X @ strains(X, c, [u])[0][0]; return np.concatenate([C, np.stack([0.5 * (C[:, i] + C[:, j]) for i, j in EDGES], 1)], 1).transpose(2, 1, 0)


def spread(X, c, S, U, out_of, bodies=None):
    """Percent of the peak, of the load step with the highest one; None when it cannot be told. X, c: nodes and tet10 rows; S, U: one array per step; out_of: nodes that do not
    count; bodies: (first, end) element rows of each part. Only nodes over half the peak are looked at. The mises stress of a linear isotropic body is the mises of its strain times
    3G, so no material is needed: the factor is fitted per part."""
    ins = np.zeros(len(X), bool); ins[c] = True; ins &= ~np.asarray(out_of, bool); V = [np.where(ins, mises(s), 0) for s in S]
    if not ins.any(): return None
    m = contract.first_top([v.max() for v in V]); vm, u, P, hi = V[m], U[m], V[m].max(), 0
    if not P > 0: return None
    try:
        for a, b in bodies or [(0, len(c))]:
            q = c[a:b]; q = q[(vm[q] > 0.5 * P).any(1)]
            if not len(q): continue
            k, r = np.unique(q, return_inverse=True); r = r.reshape(q.shape); n = len(k); v = vm[k]; top = v > 0.5 * P  # k: the nodes of these elements; all elements around a node of `top` are among them
            e = element_strains(X[k], r, u[k]); f = r.ravel(); cnt = np.bincount(f, minlength=n); av = np.stack([np.bincount(f, e[..., i].ravel(), n) / cnt for i in range(6)], 1)
            ve = mises(av); d = mises(e - av[r]); one = cnt[r] == 1; d = np.where(one, np.where(one, 0, d).max(1, keepdims=True), d)  # a node of one element has no second value to disagree with: that element's largest difference at its other nodes counts
            g = v[top] @ ve[top] / max(ve[top] @ ve[top], 1e-300); hi = max(hi, (v + g * np.bincount(f, d.ravel(), n) / cnt)[top].max())
    except np.linalg.LinAlgError: return None  # an element without a volume
    return round(float(100 * (hi / P - 1)), 1) if np.isfinite(hi) else None


def energy_error(X, c, U, nu=0.3, bodies=None):
    """(share of the energy each element holds wrongly, over the energy of the whole part; the same per load step, the step with the most of it), None when it cannot be told. What is
    wrong is the difference between the strain in each element and the average of the elements around each of its corners."""
    m = nu / (1 - 2 * nu); en = lambda e: m * (e[0] + e[1] + e[2]) ** 2 + e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + 2 * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]); most = np.zeros(len(c)); all_, bad = np.zeros(len(U)), np.zeros((len(U), len(c)))
    try:
        for a, b in bodies or [(0, len(c))]:
            k = arrays.numbers(c[a:b, :4]); r = arrays.places(k)(c[a:b, :4]).T; f = r.ravel(); E, w = strains(X, c[a:b], U); v = np.tile(w.sum(0), 4); at = np.bincount(f, v, len(k))  # k: the corner nodes of this part, r: their places in it, one row for each corner
            for i, e in enumerate(E):
                all_[i] += (w * en(e)).sum(); av = np.stack([np.bincount(f, v * C.ravel(), len(k)) / at for C in _X @ e])
                for h in range(0, b - a, 1024): z = slice(h, h + 1024); bad[i, a + h:min(a + h + 1024, b)] = (w[:, z] * en(_L @ av.take(r[:, z], 1) - e[:, :, z])).sum(0)
    except np.linalg.LinAlgError: return None  # an element without a volume
    for i in range(len(U)):
        if all_[i] > 0 and bad[i].sum() / all_[i] > most.sum(): most = bad[i] / all_[i]
    return most if np.isfinite(most).all() else None


def finer(e, tol):
    """The size each element needs, as a share of the one it has, for the energy held wrongly to fall to tol with the fewest nodes. Beside an edge it falls slower than with
    the 7th power of the size that elements with midside nodes reach elsewhere: the 5th is taken, and the elements that replace it are 1/r^3."""
    if e is None or e.sum() <= tol: return None
    lo, hi = -80., float(np.log(max(e.max(), 1e-300))); r = lambda q: np.minimum(1, np.exp((q - np.log(np.maximum(e, 1e-300))) / 5))
    for _ in range(50): q = 0.5 * (lo + hi); lo, hi = (q, hi) if (e * r(q) ** 2).sum() <= tol else (lo, q)
    return r(lo)
