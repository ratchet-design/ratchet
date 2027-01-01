"""Triangles and lines to pixels with a depth buffer, in numpy: what the report pictures are drawn with (pics.py, setuppic.py).
The cost is the pixels covered, not the triangles: 175,000 triangles take as long as 2,000. Points are (x right, y down) in pixels, a pixel's
centre at +0.5; a larger z is nearer the eye."""
import numpy as np

PART = 3_000_000  # pixels worked on at once


def _runs(first, n):
    """For rows with a first number and a count: (row of each entry, its number)."""
    who = np.repeat(np.arange(len(n)), n); start = np.cumsum(n) - n
    return who, np.arange(len(who)) - np.repeat(start - first, n)


def triangles(p, z, w, h):
    """(which, b1, b2, depth), each h x w: the nearest triangle of every pixel (-1 = none), the weights of its corners 1 and 2 there, and its depth (-inf = none).
    p: (T, 3, 2) corners, z: (T, 3) their depths. Every pixel whose centre lies in a triangle is filled, shared edges in both, so no gap opens between neighbours."""
    which = np.full(w * h, -1, np.int64); depth = np.full(w * h, -np.inf); b1 = np.zeros(w * h, np.float32); b2 = np.zeros(w * h, np.float32)
    x, y = p[..., 0], p[..., 1]; e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; area = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    top = np.maximum(np.ceil(y.min(1) - 0.5), 0); bottom = np.minimum(np.floor(y.max(1) - 0.5), h - 1)
    ok = (np.abs(area) > 1e-9) & (bottom >= top) & (x.max(1) >= 0) & (x.min(1) <= w); t = np.nonzero(ok)[0]
    if len(t):
        k, row = _runs(top[t].astype(np.int64), (bottom[t] - top[t]).astype(np.int64) + 1); t = t[k]; yc = row + 0.5
        lo, hi = np.full(len(t), np.inf), np.full(len(t), -np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):  # where the row crosses each edge
            yi, yj, xi = y[t, i], y[t, j], x[t, i]; cut = ((yc - yi) * (yc - yj) <= 0) & (yi != yj)
            at = xi + (yc - yi) * (x[t, j] - xi) / np.where(cut, yj - yi, 1.0)
            lo = np.where(cut, np.minimum(lo, at), lo); hi = np.where(cut, np.maximum(hi, at), hi)
        left = np.maximum(np.ceil(lo - 0.5001), 0); right = np.minimum(np.floor(hi - 0.4999), w - 1)
        some = right >= left; t, row, yc, left, right = t[some], row[some], yc[some], left[some].astype(np.int64), right[some].astype(np.int64); n = right - left + 1
        ends = np.cumsum(n); a = 0
        while a < len(t):
            b = max(a + 1, int(np.searchsorted(ends, (ends[a - 1] if a else 0) + PART, "right"))); s = slice(a, b); a = b
            k, col = _runs(left[s], n[s]); tk = t[s]; dx, dy, ar = -x[tk, 0], yc[s] - y[tk, 0], area[tk]; xc = col + 0.5
            u = np.clip((e2[tk, 1] / ar)[k] * xc + ((dx * e2[tk, 1] - e2[tk, 0] * dy) / ar)[k], 0, 1)
            v = np.clip((-e1[tk, 1] / ar)[k] * xc + ((e1[tk, 0] * dy - dx * e1[tk, 1]) / ar)[k], 0, 1)
            z0 = z[tk, 0]; d = z0[k] + u * (z[tk, 1] - z0)[k] + v * (z[tk, 2] - z0)[k]; q = row[s][k] * w + col
            np.maximum.at(depth, q, d); win = d >= depth[q]; q = q[win]
            which[q] = tk[k[win]]; b1[q] = u[win]; b2[q] = v[win]
    return which.reshape(h, w), b1.reshape(h, w), b2.reshape(h, w), depth.reshape(h, w)


def least(a):
    """The smallest value of each pixel and its eight neighbours; outside the picture there is nothing (-inf)."""
    q = np.pad(a, 1, constant_values=-np.inf); q = np.minimum(np.minimum(q[:-2], q[1:-1]), q[2:])
    return np.minimum(np.minimum(q[:, :-2], q[:, 1:-1]), q[:, 2:])


def lines(p, z, depth, tol, wide=1):
    """h x w of True where a line runs in front of `depth` (or behind it by no more than tol). p: (L, 2, 2), z: (L, 2); wide: pixels across."""
    h, w = depth.shape; on = np.zeros(w * h, bool); d = p[:, 1] - p[:, 0]; n = np.ceil(np.abs(d).max(1, initial=0) if len(p) else np.zeros(0)).astype(np.int64) + 1
    ends = np.cumsum(n); a = 0
    while a < len(p):
        b = max(a + 1, int(np.searchsorted(ends, (ends[a - 1] if a else 0) + PART, "right"))); k, i = _runs(np.zeros(b - a, np.int64), n[a:b]); t = (i + 0.5) / n[a:b][k]
        q = p[a:b, 0][k] + t[:, None] * d[a:b][k]; zq = z[a:b, 0][k] + t * (z[a:b, 1] - z[a:b, 0])[k]; a = b
        c, r = np.floor(q[:, 0]).astype(np.int64), np.floor(q[:, 1]).astype(np.int64); ok = (c >= 0) & (c < w) & (r >= 0) & (r < h); at = (r * w + c)[ok]
        on[at[zq[ok] >= depth.reshape(-1)[at] - tol]] = True
    on = on.reshape(h, w)
    for s in range(1, wide):  # one more pixel right and down, then left and up, so that the line stays where it is
        m = on.copy()
        if s % 2: m[:, 1:] |= on[:, :-1]; e = m.copy(); m[1:] |= e[:-1]
        else: m[:, :-1] |= on[:, 1:]; e = m.copy(); m[:-1] |= e[1:]
        on = m
    return on


class Frame:
    """A window (x0, x1, y0, y1) of the drawing plane as w x h pixels, `long` along its longer side."""
    def __init__(self, box, long):
        self.box = x0, x1, y0, y1 = tuple(float(v) for v in box); dx, dy = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9); self.k = long / max(dx, dy)
        self.w, self.h = max(8, int(round(dx * self.k))), max(8, int(round(dy * self.k))); self.kx, self.ky = self.w / dx, self.h / dy

    def at(self, q):
        """Points of the plane in pixels."""
        return np.stack([(q[..., 0] - self.box[0]) * self.kx, (self.box[3] - q[..., 1]) * self.ky], -1)

    def pixel(self, q):
        """(column, row) of points of the plane, the nearest inside the window."""
        p = self.at(q); return np.clip(np.floor(p[..., 0]).astype(np.int64), 0, self.w - 1), np.clip(np.floor(p[..., 1]).astype(np.int64), 0, self.h - 1)
