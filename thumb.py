"""The small picture of a part in the parts list. Made from its last drawing (viz/cad.json), else from its last result, and a frame from its
members; kept as .console/picture.png with the file time of what it was drawn from, so it is made again only when that changes."""
import json
import os
import struct
import threading
import zlib

W, H, SS = 112, 80, 3          # twice the size it is shown at, so it stays sharp on a dense screen; drawn SS times larger, then averaged
BASE = (172, 178, 188)         # a plain metal grey that reads on the light and the dark page
_one = threading.Lock()        # one picture at a time: a list of 90 parts asks for all of them at once


def source(pd, frame=False):
    """The file the picture is drawn from: the drawing unless the shape was built after it, then the newest result. None = nothing to draw yet."""
    if frame: return f if (f := pd / "setup.json").is_file() else None
    when = lambda f: f.stat().st_mtime if f.is_file() else 0
    cad = pd / "viz" / "cad.json"
    if when(cad) and when(cad) >= when(pd / "cad" / "part.step"): return cad
    return max((f for t in ("cad", "fine", "coarse") if (f := pd / "viz" / f"{t}.json").is_file()), key=when, default=None)


def stamp(pd, frame=False):
    """Changes when the picture does; the page puts it in the address. None = the part has no picture."""
    try: return (f := source(pd, frame)) and f.stat().st_mtime_ns
    except OSError: return None


def picture(pd, frame=False):
    """The PNG as bytes, or None when the part has no shape yet or it cannot be drawn."""
    f, out = source(pd, frame), pd / ".console" / "picture.png"
    if not f: return None
    try:
        at = f.stat().st_mtime_ns
        fresh = lambda: out.is_file() and abs(out.stat().st_mtime_ns - at) < 1000   # a file system may drop the last digits
        if fresh(): return out.read_bytes()
        with _one:
            if fresh(): return out.read_bytes()
            png = draw(*(tubes if frame else surface)(json.loads(f.read_text(encoding="utf-8"))))
            out.parent.mkdir(exist_ok=True)
            tmp = out.with_suffix(".tmp"); tmp.write_bytes(png); os.utime(tmp, ns=(at, at)); os.replace(tmp, out)
            return png
    except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError, AttributeError): return None   # half-written or damaged: the list shows the empty square


def surface(d):
    import numpy as np
    return np.array(d["vertices"], float).reshape(-1, 3), np.array(d["triangles"], int).reshape(-1, 3), np.array(d.get("face_ids") or [0] * (len(d["triangles"]) // 3), int)


def tubes(s):
    """A frame as six-sided bars, thick enough to be seen in a small picture."""
    import numpy as np
    N, P, T, F = {k: np.array(v, float) for k, v in s["frame"]["nodes"].items()}, [], [], []
    X = np.array(list(N.values())); r = 0.013 * (float(np.ptp(X, axis=0).max()) or 1.0)
    for k, m in enumerate(s["frame"]["members"]):
        a, b = N[m["a"]], N[m["b"]]; d = (b - a) / (np.linalg.norm(b - a) or 1.0); u = np.cross(d, np.eye(3)[np.argmin(abs(d))]); u /= np.linalg.norm(u); v = np.cross(d, u); n = 12 * k
        P += [q + r * (np.cos(t) * u + np.sin(t) * v) for q in (a, b) for t in np.arange(6) * np.pi / 3]
        for i in range(6): j = (i + 1) % 6; T += [(n + i, n + j, n + 6 + j), (n + i, n + 6 + j, n + 6 + i)]; F += [k, k]
    return np.array(P), np.array(T), np.array(F)


def draw(V, T, face):
    """A shaded picture with the edges between faces, seen as Studio first shows the part (view/pick.js home)."""
    import numpy as np
    lo, hi = V[T].min((0, 1)), V[T].max((0, 1)); s = hi - lo; thin = int(np.argmin(s))
    dir_, up = ((1, -0.9, 0.75), (0, 0, 1)) if s[thin] >= 0.25 * s.max() else [((1, -0.34, 0.3), (0, 0, 1)), ((0.34, -1, 0.3), (0, 0, 1)), ((-0.3, -0.36, 1), (0, 1, 0))][thin]
    n = np.array(dir_, float); n /= np.linalg.norm(n); u = np.cross(up, n); u /= np.linalg.norm(u); v = np.cross(n, u)
    w, h = W * SS, H * SS; Q = (V - (lo + hi) / 2) @ np.array([u, v, n]).T; a, b = Q[T].min((0, 1)), Q[T].max((0, 1)); k = min(0.92 * w / max(b[0] - a[0], 1e-9), 0.92 * h / max(b[1] - a[1], 1e-9))
    Q = (Q - (a + b) / 2) * k; Q[:, 0] += w / 2; Q[:, 1] = h / 2 - Q[:, 1]
    A = Q[T]; nn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); L = np.linalg.norm(nn, axis=1); ok = L > 0; A, face, nn = A[ok], face[ok], nn[ok] / L[ok, None]
    light = 0.4 * u + 0.75 * v + 0.75 * n; light /= np.linalg.norm(light); nn *= np.where(nn @ n < 0, -1, 1)[:, None]   # a triangle is lit from the side it is seen from
    shade = 0.42 + 0.62 * np.clip(nn @ light, 0, 1)
    size = np.ceil(np.linalg.norm(A - np.roll(A, 1, axis=1), axis=2).max(1) * 1.5).astype(int).clip(1); step = 2 ** np.ceil(np.log2(size)).astype(int)
    depth, tone, which = np.full(w * h, -np.inf), np.zeros(w * h), np.full(w * h, -2)   # a triangle of no known face has face -1, so nothing is -2
    for m in np.unique(step):   # each triangle as a grid of points closer than a pixel, all triangles of about one size at once
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij"); keep = i + j <= m; B = np.stack([i[keep], j[keep], m - i[keep] - j[keep]], 1) / m; ids = np.flatnonzero(step == m); part = max(1, 2_000_000 // len(B))
        for c in range(0, len(ids), part):
            t = ids[c:c + part]; p = np.einsum("qk,tkd->tqd", B, A[t]).reshape(-1, 3); x, y = p[:, 0].astype(int).clip(0, w - 1), p[:, 1].astype(int).clip(0, h - 1); at = y * w + x; tt = np.repeat(t, len(B)); o = np.argsort(p[:, 2])
            at, z, tt = at[o], p[o, 2], tt[o]; best = np.full(w * h, -1); best[at] = np.arange(len(at)); q = np.flatnonzero(best >= 0); new = best[q]; win = z[new] > depth[q]; q, new = q[win], new[win]; depth[q], tone[q], which[q] = z[new], shade[tt[new]], face[tt[new]]
    G, tone, solid = which.reshape(h, w), tone.reshape(h, w), which.reshape(h, w) > -2; edge = np.zeros((h, w), bool)
    for ax in (0, 1): d = np.diff(G, axis=ax) != 0; edge |= np.pad(d, [(0, 1), (0, 0)] if ax == 0 else [(0, 0), (0, 1)]) | np.pad(d, [(1, 0), (0, 0)] if ax == 0 else [(0, 0), (1, 0)])
    tone = np.where(edge & solid, tone * 0.62, tone); mean = lambda x: x.reshape(H, SS, W, SS).mean((1, 3)); cover = mean(solid.astype(float)); t = mean(tone * solid) / np.maximum(cover, 1e-9)
    img = np.concatenate([(t[..., None] * np.array(BASE)).clip(0, 255), (cover * 255)[..., None]], 2).round().astype(np.uint8)
    return png(img)


def png(img):
    h, w = img.shape[:2]; box = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return b"\x89PNG\r\n\x1a\n" + box(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + box(b"IDAT", zlib.compress(b"".join(b"\0" + r.tobytes() for r in img), 9)) + box(b"IEND", b"")
