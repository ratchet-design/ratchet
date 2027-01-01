"""Report pictures: viz/<tag>.json -> pics/<tag>-<field>.png, two isometric views per field (matplotlib, headless).
Usage: python pics.py <part_dir> [tag] [units]   (the engine runs it after the fine level; a failure is logged, never fatal). With units "inch" or "inch_psi"
(units.py) the same pictures go to pics/<units>/, for the report of a reader who works in inches.
Every printed number comes from the viz JSON `extremes` block (viz.py is the single source). Prints the written file names, one per line. Vertices in `excluded` (criteria.exclude zones, Accepted Singularities, mating bodies) are grey and
left out of the stress and SF colour range; the deflection picture greys only `excluded_umag` (mating bodies), so its min sits at the support. The surface is the solver's own, curved one; its element edges (`mesh_vertices`/`mesh_edges`)
are drawn on it where they can be seen. The part is drawn once per view with a depth buffer (raster.py); every field then only colours those pixels, and matplotlib writes the text, the marks and the colour bar."""
import glob, io, json, os, re, sys, tempfile, traceback, textwrap
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import picwait
if __name__ == "__main__" and "--owed" in sys.argv: HELD = picwait.lock(sys.argv[1]); oskit.lock(HELD, 0.01)  # before the slow imports below: from here on nobody else starts; an earlier drawing ends at its next picture
if __name__ == "__main__" and "--ready" in sys.argv: MARK = picwait.stand_by(sys.argv[1])  # it can be called from here on
import numpy as np
import matplotlib
import units
import raster
import strength
from setuppic import LOOK
import viz  # clusters: one rule for the local-mode spot (engine.mode_where, the zoom panel)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib import font_manager

# the picture's words in the report page's own font: Barlow, shipped as app/fonts/*.ttf (the page's woff2 files cannot be read by matplotlib);
# a machine where they are missing falls back to a system sans
try: font_manager.fontManager.addfont(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "barlow-400.ttf"))
except (OSError, RuntimeError, ValueError): pass
_HAVE = {f.name for f in font_manager.fontManager.ttflist}
matplotlib.rcParams["font.family"] = [n for n in ("Barlow", "Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans") if n in _HAVE] + ["DejaVu Sans"]

# stress, temperature and plastic strain: --stress-ramp of the Studio (tokens.css), the usual scale of FEA programs, deep blue to red
MOVE_CMAP = LinearSegmentedColormap.from_list("ratchet_move", ["#33415C", "#2F6690", "#3A8FB7", "#5DC1CF", "#8FE3DC"])  # deflection: the grey-blue of the Studio (studio/view/colours.js MOVE)
STRESS_CMAP = LinearSegmentedColormap.from_list("ratchet_stress", ["#0B24C4", "#0A74FF", "#00C2F5", "#14CC7A", "#8ADB1F", "#F7E11B", "#FF8A12", "#DC1414"])
# field -> (title, colormap, low end is bad). sf and fatigue_n are capped at 10 in viz.py
# SF fields run the ramp reversed: the lowest, critical SF gets the hot end
SF_RAMP = json.loads(re.search(r"export const SF_RAMP = (\{.*?\});", open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "console", "static", "sf-ramp.js"), encoding="utf-8").read(), re.S).group(1))  # the one SF ramp, shared with the viewer
SF_CMAP = LinearSegmentedColormap.from_list("ratchet_sf", SF_RAMP["stops"])  # low SF = hot end; the cap and above = moss
# the one type scale of every picture the app draws for the report: the report shows a picture at 1/DENSITY of its pixels (md.js PIC_DENSITY,
# one CSS px = DPI/96 px), so a text of N pt lands at N * 96/72 CSS px there. The smallest body text that shows a picture is 13 px (the part page): no picture text is above FIG_PT (9.75 pt = 13 px)
DPI = 192
DENSITY = DPI // 96
FIG_PT = 9.75  # titles, view titles, colour bar, labels
CAP_PT = 9      # the caption under a picture
FIG_IN = (7.0, 3.4)  # a picture is about 670 CSS px wide at 1/DENSITY

FIELDS = {"sf": ("Static safety factor", SF_CMAP, True), "fatigue_n": ("Fatigue safety factor", SF_CMAP, True),
          "mises": ("von Mises stress (MPa)", STRESS_CMAP, False), "umag": ("Deflection (mm)", MOVE_CMAP, False),
          "T": ("Temperature (C)", STRESS_CMAP, False), "peeq": ("Plastic strain", STRESS_CMAP, False),
          "fdm_n": ("FDM layer safety factor", SF_CMAP, True)}  # rendered when the run has an fdm block (viz.py fields, only then)
GREY = np.array([0.72, 0.72, 0.72, 1.0])
# the one-line title of each picture: the quantity in two or three words and its headline value ("Safety factor, min 3.3"); the colour bar
# carries the full name and unit. Everything else (the range, the grey zones, the circled spot) is the caption under the picture.
HEAD = {"sf": "Safety factor", "fatigue_n": "Fatigue safety factor", "fdm_n": "FDM layer safety factor", "mises": "von Mises stress", "umag": "Deflection", "T": "Temperature", "peeq": "Plastic strain"}
UNIT = {"mises": "stress", "umag": "len", "T": "temp"}  # the kind of unit (units.py) of a field


def _g(v):  # 4 figures, and no exponent for a stress in psi
    return f"{v:.4g}" if not 1e4 <= abs(v) < 1e9 else units.num(v)


def _title(field, s):
    return FIELDS[field][0].replace("(MPa)", f"({units.unit('stress', s)[0]})").replace("(mm)", f"({units.unit('len', s)[0]})").replace("(C)", "(C)" if s == "mm" else "(F)")


def in_units(vz, s):
    """The viz dict with its stress, deflection and temperature in the reader's units; the shape stays in mm. A mode shape has no unit."""
    if s == "mm": return vz
    out = {**vz, "shown_in": s, "fields": dict(vz["fields"]), "extremes": dict(vz.get("extremes") or {})}
    for fd in UNIT:
        if vz.get("mode") or fd not in vz["fields"]: continue
        k = lambda v: units.value(v, UNIT[fd], s); out["fields"][fd] = k(vz["fields"][fd]) if isinstance(vz["fields"][fd], np.ndarray) else [v if v is None else k(v) for v in vz["fields"][fd]]
        out["extremes"][fd] = {w: {**e, "value": k(e["value"])} if isinstance(e, dict) and isinstance(e.get("value"), (int, float)) else e for w, e in (out["extremes"].get(fd) or {}).items()}
        if not out["extremes"][fd]: del out["extremes"][fd]
    return out


def corner_normals(V, T, fid, tb):
    """(T, 3, 3) shading normals of the triangles' corners: the mean over one CAD face, so that a CAD edge stays sharp; without face ids (fid < 0) over the body's triangles within 35 degrees."""
    P = V[T]; fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)
    out = np.empty((len(T), 3, 3)); N = len(V); a = fid >= 0
    if a.any():
        key = (tb[a] * (int(fid.max()) + 1) + fid[a])[:, None] * N + T[a]; _, inv = np.unique(key.ravel(), return_inverse=True); inv = inv.reshape(-1); w = np.repeat(fn[a], 3, axis=0)
        out[a] = unit(np.stack([np.bincount(inv, w[:, k]) for k in range(3)], 1))[inv].reshape(-1, 3, 3)
    if not a.all():
        t = np.nonzero(~a)[0]; un, key = unit(fn), (tb[t][:, None] * N + T[t]).ravel(); o = np.argsort(key, kind="stable"); own = t[o // 3]; k = key[o]
        head = np.r_[0, np.nonzero(np.diff(k))[0] + 1]; size = np.diff(np.r_[head, len(k)]); n, first = np.repeat(size, size), np.repeat(head, size); got = np.empty((len(o), 3))
        for c in range(0, len(o), 300_000):  # every corner with all the corners at its vertex
            s_ = slice(c, c + 300_000); m = n[s_]; at = np.cumsum(m) - m; i = np.repeat(own[s_], m); j = own[np.arange(len(i)) - np.repeat(at - first[s_], m)]
            got[s_] = np.add.reduceat(fn[j] * (np.einsum("ij,ij->i", un[i], un[j]) >= np.cos(np.radians(35.0)) - 1e-12)[:, None], at, axis=0)
        flat = np.empty_like(got); flat[o] = unit(got); out[t] = flat.reshape(-1, 3, 3)
    return out


def smooth_normals(V, T, fid, tb):
    """One shading normal per triangle: the mean of corner_normals."""
    n = corner_normals(V, T, fid, tb).mean(1); return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def view(V, T, az, normals=None, el=35.264):
    """Screen xy, depth order (far first), facing, and camera basis (r, u, d) for an isometric eye at azimuth az (el < 0: from below)."""
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # towards the eye
    r = np.cross([0, 0, 1], d); r /= np.linalg.norm(r); u = np.cross(d, r)
    P = V[T]  # (tris, 3, 3)
    if normals is None:
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    else:
        n = normals
    z_tri = P.mean(1) @ d
    return np.stack([P @ r, P @ u], -1), np.argsort(z_tri), np.abs(n @ d), z_tri, (r, u, d)


def _depth_map(V, xy, order, z_tri, d):
    """The drawn triangles' depth map: (z_near, pix, z_min, z_span, z_buf). z_near[py, px] is the nearest normalised depth ((z - z_min) / z_span,
    -1 = empty) after a 3x3 min filter (wireframe); z_buf is the same map unfiltered (exact, for face visibility); pix(points (..., 2)) -> (px, py) pixel indices."""
    z_all = V @ d; z_min = float(z_all.min()); z_span = max(float(z_all.max()) - z_min, 1e-12); q = xy.reshape(-1, 2); (x0, y0), (x1, y1) = q.min(0), q.max(0); pad = 0.02 * max(x1 - x0, y1 - y0, 1e-9)
    fr = raster.Frame((x0 - pad, x1 + pad, y0 - pad, y1 + pad), 720); depth = raster.triangles(fr.at(xy[order]), np.repeat(((z_tri[order] - z_min) / z_span)[:, None], 3, 1), fr.w, fr.h)[3]
    return np.maximum(raster.least(depth), -1.0), fr.pixel, z_min, z_span, np.maximum(depth, -1.0)


def nearest(xy, z):
    """(the triangle nearest the eye at every pixel, -1 where nothing is drawn, its window). xy: (T, 3, 2), z: (T, 3)."""
    q = xy.reshape(-1, 2); (x0, y0), (x1, y1) = q.min(0), q.max(0); g = 0.01 * max(x1 - x0, y1 - y0, 1e-9); fr = raster.Frame((x0 - g, x1 + g, y0 - g, y1 + g), LONG)
    return raster.triangles(fr.at(xy), z, fr.w, fr.h)[0], fr


def flat_picture(xy, z, colours, seen=None):
    """(RGB image, its window x0, x1, y0, y1) of triangles in one colour each, for imshow. seen: nearest(xy, z), when the caller has it already."""
    which, fr = seen or nearest(xy, z); img = np.full((fr.h, fr.w, 3), 255, np.uint8); on = which >= 0; img[on] = np.rint(colours[which[on]] * 255)
    return img, fr.box


def visible_wire_segments(V, xy, order, z_tri, basis, MV, ME):
    """The 2D segments of the edges ME that can be seen in front of the surface (_depth_map)."""
    r, u, d = basis
    z_near, pix, z_min, z_span, _ = _depth_map(V, xy, order, z_tri, d)
    S_pos = MV[ME]  # (E, 2, 3)
    s_xy = np.stack([S_pos @ r, S_pos @ u], -1)  # (E, 2, 2)
    s_z = (S_pos @ d - z_min) / z_span  # (E, 2)
    # Test midpoint visibility against the depth buffer of the surface
    m_xy = 0.5 * (s_xy[:, 0] + s_xy[:, 1])
    m_z = 0.5 * (s_z[:, 0] + s_z[:, 1])
    px, py = pix(m_xy)
    vis = m_z >= (z_near[py, px] - 0.014)
    return s_xy[vis]


def face_map(V, xy, basis, T, fid, seen=None):
    """(the face id of every pixel, 0 where nothing is drawn, its window): what is nearest the eye there. seen: as in flat_picture."""
    which, fr = seen or nearest(xy, (V @ basis[2])[T]); return np.where(which >= 0, fid[np.maximum(which, 0)], 0), fr


def visible_face_anchors(V, xy, order, z_tri, basis, T, fid, seen=None):
    """{face id: (x, y) screen anchor} for each face that is seen: the point of its visible part farthest from the edges of that part. A face behind
    another one, or one seen edge-on (a line one pixel wide where two others meet), gets no entry."""
    ids, fr = face_map(V, xy, basis, T, fid, seen); deep = np.zeros(ids.shape, np.int32); a = np.pad(ids, 1); on = ids > 0
    pair = on & (a[2:, 1:-1] == ids) & (a[1:-1, 2:] == ids) & (a[2:, 2:] == ids); wide = set(np.unique(ids[pair]).tolist())  # two pixels wide somewhere
    for k in range(1, 60):  # one pixel off the rim of every face at a time; the last ones left are the middle
        q = np.pad(on, 1); on = on & q[2:, 1:-1] & q[:-2, 1:-1] & q[1:-1, 2:] & q[1:-1, :-2] & (k > 1 or (a[2:, 1:-1] == ids) & (a[:-2, 1:-1] == ids) & (a[1:-1, 2:] == ids) & (a[1:-1, :-2] == ids))
        if not on.any(): break
        deep[on] = k
    out = {}; py, px = np.nonzero(ids); f = ids[py, px]; o = np.argsort(f, kind="stable"); py, px, f = py[o], px[o], f[o]
    for f_, i, n in zip(*np.unique(f, return_index=True, return_counts=True)):
        if int(f_) not in wide: continue
        y, x, d = py[i:i + n], px[i:i + n], deep[py[i:i + n], px[i:i + n]]; m = d == d.max(); y, x, c = y[m], x[m], (y.mean(), x.mean()); b = np.argmin((y - c[0]) ** 2 + (x - c[1]) ** 2)
        out[int(f_)] = (fr.box[0] + (x[b] + 0.5) / fr.kx, fr.box[3] - (y[b] + 0.5) / fr.ky)
    return out


def face_label_picture(vz, labelled):
    """Inspect picture (PNG bytes): CAD faces by face id, each id drawn only in the views where that face is visible, in the middle
    of its visible part. vz: the cad.json dict (vertices, triangles, face_ids); labelled: rows with "id" (and "centroid", mm)."""
    V = np.asarray(vz["vertices"], float).reshape(-1, 3); T = np.asarray(vz["triangles"], int).reshape(-1, 3)
    fid = np.asarray(vz["face_ids"], np.int64)
    col = plt.get_cmap("tab20")(fid % 20)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=80)
    for ax, az, el, side in zip(axes, (-50, 130), (35.264, -35.264), ("from above", "from the opposite corner, below")):
        xy, order, facing, z_tri, basis = view(V, T, az, el=el)
        c = col.copy(); c[:, :3] *= (0.55 + 0.45 * facing)[:, None]
        z = (V @ basis[2])[T]; seen = nearest(xy, z); img, frame = flat_picture(xy, z, c[:, :3], seen); ids = np.pad(face_map(V, xy, basis, T, fid, seen)[0], ((0, 1), (0, 1)), mode="edge")
        img[(ids[:-1, :-1] != ids[1:, :-1]) | (ids[:-1, :-1] != ids[:-1, 1:])] = 45; ax.imshow(img, extent=frame, interpolation="antialiased")  # a dark line where two faces meet
        anchors = visible_face_anchors(V, xy, order, z_tri, basis, T, fid, seen)
        for f in labelled:
            if f["id"] in anchors:
                x, y = anchors[f["id"]]
                ax.text(x, y, str(f["id"]), fontsize=8, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.autoscale_view(); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(side, fontsize=FIG_PT)
    fig.suptitle("Face ids", fontsize=FIG_PT); buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return buf.getvalue()


def _grey_ids(vz, field):
    """The vertices a field's picture greys: deflection only the mating bodies (viz.py excluded_umag); stress and SF the full excluded list."""
    return vz.get("excluded_umag", vz.get("excluded")) if field == "umag" else vz.get("excluded")


SF_LOW, SF_HIGH = ("#B3301E", "#F08C32"), ("#8CBF7A", "#A9CC8C", "#C6DDB0")  # below and from the needed value on, as in the Studio (studio/view/colours.js)


def needed(su):
    """{field: the safety factor the setup asks for}: what fatigue.py and fdm.py judge by when it names none."""
    out = {k: (su.get(b) or {}).get("sf_required", d) for k, b, d in (("sf", "criteria", None), ("fatigue_n", "fatigue", 1.0), ("fdm_n", "fdm", 1.5))}
    return {k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and v > 0}


def sf_scale(vz, field):
    """(needed value, top of the bar, colour map) of a safety factor, the Studio's scale: red to orange below the needed value, green from it on, the edge on one of ten bands.
    Nothing asked: the edge is at 1, where the part yields. Values are kept up to the cap only, so a needed value above it has the plain ramp."""
    need = (vz.get("needed") or {}).get(field, 1.0)
    if need > SF_RAMP["cap"]: return None, float(SF_RAMP["cap"]), SF_CMAP
    k = min(9, max(2, int(np.ceil(need - 1e-9)))) / 10
    return need, need / k, LinearSegmentedColormap.from_list("ratchet_need", [(0, SF_LOW[0]), (k, SF_LOW[1]), (k, SF_HIGH[0]), ((1 + k) / 2, SF_HIGH[1]), (1, SF_HIGH[2])], N=1000)


OVER = "#D61FC4"  # a stress above its limit: the flat magenta of the Studio (studio/view/colours.js)


def stress_limit(su, r, brief=None):
    """(the stress nothing may pass, in MPa, the words of where it comes from, whether somebody asked for a factor) or None: the top of the Studio's stress scale (studio/ui/readout.js range).
    The strength and the factor are those the result was judged by. None where the von Mises stress has no one limit: a brittle or a fibre material, a rubber, shaking with a preload."""
    m = su.get("material") or {}; m = m if isinstance(m, dict) else {}; sf = r.get("sf") or {}; j = ((r.get("levels") or {}).get("fine") or {}).get("judged") or {}
    if strength.ruled(m) or "hyperelastic" in m or j.get("steady_MPa") is not None: return None
    y = sf.get("yield_MPa") or strength.limit(m); asked = sf.get("required") or (su.get("criteria") or {}).get("sf_required") or (brief or {}).get("sf_required"); sig = (j.get("sigma") or 3) if r.get("analysis") == "random" else None
    if not (isinstance(y, (int, float)) and y > 0): return None
    return y / (asked or 1) / (sig or 1), (y, [w for w in (f"{asked:g}" if asked and asked != 1 else "", f"{sig:g} sigma, as this is RMS" if sig else "") if w]), bool(asked)


def _whole(v): return f"{v:,.{0 if v >= 20 else 1 if v >= 2 else 2 if v >= 0.2 else 3}f}"  # a limit as the Studio's scale writes it


def labels(vz, field):
    """Every number the picture prints, all from viz.py's `extremes` block (never recomputed here):
    {"title" (the colour bar's name), "lo", "hi" (colour bar limits), "min", "max" (the extremes),
    "head" (the one short title line), "caption" (what goes under the picture: range, step, grey zones)}."""
    _, cmap, low_bad = FIELDS[field]; s = vz.get("shown_in", "mm"); title = _title(field, s)
    if vz.get("mode"): title = f"Mode {vz['mode']} shape (normalised)"
    info = field == "sf" and vz.get("sf_info_only")  # no criteria = no judged SF; the field is yield / von Mises, for information only
    if info: title = "Yield / von Mises ratio"
    e = vz["extremes"][field]
    lo, mx = e["min"]["value"], e["max"]["value"]
    cap = float(SF_RAMP["cap"])
    cap_s = f"{cap:g}"
    hi = mx if mx > lo else lo + 1e-9  # the full range (SF fields capped at SF_RAMP["cap"] by viz.py): the same colour range as the console legend (was clipped at 3 x min)
    top = sf_scale(vz, field)[1] if low_bad else None  # the bar of a safety factor always runs from 0 to here; its top tick says "7.5+"
    st = e["max"].get("step")
    # short caption, no node numbers (a node is a mesh detail a reader cannot use; the circled spot says where): "min 1.84, shown up to 7.5"
    maxtxt = f"shown up to {top:.3g}" if low_bad and mx >= min(top, cap) else f"max {_g(mx)}"
    # every node capped (the real minimum is cap or more): no "min 10", which reads as the SF
    tm = e.get("min_uncapped") if low_bad and lo >= cap else None  # viz.py keeps the real minimum when every node is capped
    mintxt = (f"min {_g(tm['value'])} (capped at {cap_s} on the plot)" if tm else f"{cap_s} or more everywhere (capped at {cap_s})") if low_bad and lo >= cap else f"min {_g(lo)}"
    if low_bad and lo >= cap: maxtxt = ""
    # one value (min == max, or every SF node capped at cap): the colour bar is labelled with that value alone, never a 0..1 scale with an offset
    single = None if mx > lo else (f"{cap_s} or more" if low_bad and lo >= cap else f"{_g(lo)}")
    extra = "; ".join(x for x in ((f"step {st}" if st else ""), ("grey = excluded" if _grey_ids(vz, field) else "")) if x)  # a step file's picture says which step; grey zones are explained once
    # the one-line title: a short name and the headline value only; the range note ("shown up to 10"), the step and the grey-zone note are the caption
    headval = f"{cap_s} or more" if low_bad and lo >= cap else f"min {_g((tm['value'] if tm else lo))}" if low_bad else f"max {_g(mx)}{' ' + (('C' if s == 'mm' else 'F') if field == 'T' else units.unit(UNIT[field], s)[0]) if field in UNIT else ''}"
    name = f"Mode {vz['mode']} shape (normalised)" if vz.get("mode") else "Yield / von Mises ratio" if info else HEAD.get(field, title)
    caption = ("information only: no criteria set; " if info else "") + mintxt + (f", {maxtxt}" if maxtxt else "") + (f" ({extra})" if extra else "")
    if field in ("mises", "umag", "peeq") and single is None and lo > 0: lo = 0.0  # the scale starts at 0: a stress of 44 to 48 MPa does not look like the full range. The caption says the lowest value
    if low_bad and lo < cap: lo, hi, single = 0.0, top, None
    lim = vz.get("limit") if field == "mises" and not vz.get("mode") else None; over = None
    if lim:  # the bar ends at the limit; what is above it has one colour of its own
        lo, hi, single = 0.0, lim[0], None; word = "limit" if lim[2] else "yield"; over = f"over {_whole(hi)}: {'too high' if lim[2] else 'yields'}" if mx > hi else None
        if lim[1][1]: caption += "; limit: yield " + " ÷ ".join([_whole(lim[1][0]), *lim[1][1]])
    return {"title": title, "lo": lo, "hi": hi, "min": e["min"], "max": e["max"], "single": single, "limit": f"{word} {_whole(hi)}" if lim else None, "over": over, "head": name if vz.get("mode") else f"{name}, {headval}", "caption": caption[0].upper() + caption[1:]}


def weld(V):
    """(first, same): vertices at one place count as one (faces may carry their own copy of a shared vertex); same: the number of each vertex' place, first: a vertex there."""
    lo = V.min(0); q = np.rint((V - lo) * ((2 ** 21 - 2) / max(float((V.max(0) - lo).max()), 1e-30))).astype(np.int64)
    _, first, same = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2], return_index=True, return_inverse=True); return first, same.reshape(-1)


def face_outlines(V, T, fid):
    """Edges (vertex index pairs) where one CAD face meets another, or the surface ends: the part's shape, apart from the mesh."""
    first, same = weld(V); t = same[T]
    a, b = t.ravel(), t[:, [1, 2, 0]].ravel(); key = np.minimum(a, b) * len(V) + np.maximum(a, b); o = np.argsort(key, kind="stable"); key, f = key[o], np.repeat(fid, 3)[o]
    head = np.r_[0, np.nonzero(np.diff(key))[0] + 1]; n = np.diff(np.r_[head, len(key)]); e = key[head[(np.minimum.reduceat(f, head) != np.maximum.reduceat(f, head)) | (n == 1)]]
    return first[np.stack([e // len(V), e % len(V)], 1)]


LONG = 800  # pixels along the longer side of a drawn view; the picture shows a view about 430 wide, so a pixel of it is the mean of several


def shared(vz):
    """Everything the pictures of every field have in common (geometry, normals, the views and what each pixel of them shows): worked out once, not per field."""
    V = np.asarray(vz["vertices"], float).reshape(-1, 3); T = np.asarray(vz["triangles"], int).reshape(-1, 3)
    ex = np.zeros(len(V), bool); ex[vz.get("excluded") or []] = True
    ex_u = np.zeros(len(V), bool); ex_u[_grey_ids(vz, "umag") or []] = True
    fid = np.asarray(vz.get("face_ids", np.full(len(T), -1)), np.int64)
    tb = np.asarray(vz.get("tri_body", np.zeros(len(T), np.int64)), np.int64)
    # Multi-body: the analysed PART is opaque, mating bodies are faint context so they cannot hide it or its peak
    pb = vz["bodies"].index("PART") if "PART" in (vz.get("bodies") or []) else 0
    mate = (tb != pb) & (not vz.get("mode"))  # modal: a mode can live in the mating bodies, so colour them all by it
    if vz.get("mode"): ex[np.unique(T[tb != pb])] = False; ex_u[np.unique(T[tb != pb])] = False  # mating bodies are excluded from stress/SF, never from a mode shape
    MV = ME = None; edge = 0.0
    if len(vz.get("mesh_vertices", ())) and len(vz.get("mesh_edges", ())):
        MV = np.asarray(vz["mesh_vertices"], float).reshape(-1, 3); ME = np.asarray(vz["mesh_edges"], np.int64).reshape(-1, 2)
        if "mesh_edge_body" in vz: ME = ME[np.asarray(vz["mesh_edge_body"], np.int64) == pb]  # wireframe on PART only: the mates' mesh would bury them in black
        if len(ME): edge = float(np.median(np.linalg.norm(MV[ME[:, 0]] - MV[ME[:, 1]], axis=1)))
    own = np.nonzero(~mate)[0]; cn = np.zeros((len(T), 3, 3)); cn[own] = corner_normals(V, T[own], fid[own], tb[own]); normals = cn.mean(1)
    outline = face_outlines(V, T, fid) if vz.get("face_ids") is not None else None
    def mk(az, el=35.264):
        xy, order, facing, z_tri, basis = view(V, T, az, normals, el)
        return (xy, order, facing, order[~mate[order]], None, basis)
    views = [mk(-50), mk(130)]
    # a view from below, used in place of the second view when the governing point is hidden from both top views
    below, kept = {}, {}
    def alt(az, el):  # any other eye direction, built once
        if (az, el) not in below: below[(az, el)] = mk(az, el)
        return below[(az, el)]
    def lims(v):  # the part in the view: x0, x1, y0, y1
        q = v[0][v[3]].reshape(-1, 2); return (*(float(x) for x in (q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max())),) if len(q) else (0.0, 1.0, 0.0, 1.0)
    def layer(v, box=None):
        """What each pixel of the view shows. box: the window to draw, else the part with a margin (kept for the next field)."""
        key = (v[5][2].tobytes(), box)
        if key in kept: return kept[key]
        x0, x1, y0, y1 = lims(v); g = 0.08 * max(x1 - x0, y1 - y0) if mate.any() else 0.05 * max(x1 - x0, y1 - y0, 1e-9)
        fr = raster.Frame(box or (x0 - g, x1 + g, y0 - g, y1 + g), LONG); r, u, d = v[5]; z = V @ d; span = max(float(np.ptp(z)), 1e-12); flat = lambda q: fr.at(np.stack([q @ r, q @ u], -1))
        which, b1, b2, depth = raster.triangles(fr.at(v[0][own]), z[T[own]], fr.w, fr.h); at = np.nonzero(which.ravel() >= 0)[0]; tri = own[which.ravel()[at]]; b = np.stack([b1.ravel()[at], b2.ravel()[at]], 1); b = np.c_[1 - b.sum(1), b]
        lit = np.clip(np.abs(np.einsum("ij,ij->i", b, (cn @ d)[tri])), 0, 1)[:, None].astype(np.float32); near = raster.least(depth); px = edge * 550 / max(fr.box[1] - fr.box[0], fr.box[3] - fr.box[2])
        # a fine mesh at picture size would be solid black: the lines thin and fade as the edges get short (~550 px across a view)
        wire = raster.lines(flat(MV)[ME], (MV @ d)[ME], near, 0.004 * span, 1 + (px > 10) + (px > 20)) if ME is not None and len(ME) else None
        out = {"box": fr.box, "shape": (fr.h, fr.w), "at": at, "tri": tri, "b": b.astype(np.float32), "mul": 0.65 + 0.35 * lit, "add": 0.16 * lit ** 4, "wire": wire, "dark": float(np.clip(px / 50, 0.1, 0.7)),
               "edge": raster.lines(flat(V)[outline], z[outline], near, 0.004 * span, 3) if outline is not None and len(outline) else None,
               "mate": raster.triangles(fr.at(v[0][mate]), z[T[mate]], fr.w, fr.h)[0] >= 0 if mate.any() else None}
        if box is None: kept[key] = out
        return out
    return dict(V=V, T=T, ex=ex, ex_u=ex_u, mate=mate, views=views, alt=alt, lims=lims, layer=layer, fid=fid if vz.get("face_ids") is not None else None)


def painted(lay, T, f, grey, norm, cmap):
    """The layer's pixels in the colours of field f (one value per vertex); grey: per triangle. RGB, white where there is nothing."""
    h, w = lay["shape"]; img = np.ones((h * w, 3), np.float32); tri = lay["tri"]; g = grey[tri]
    v = np.where(g, norm.vmin, np.einsum("ij,ij->i", lay["b"], np.nan_to_num(f)[T[tri]])); c = cmap(norm(v))[:, :3].astype(np.float32); c[g] = GREY[:3]
    c *= lay["mul"]  # Lambert shading, two-sided
    img[lay["at"]] = c + (1 - c) * lay["add"]; img = img.reshape(h, w, 3)  # a soft highlight: a dark, one-colour face still shows which way it turns
    for on, tone, a in ((lay["mate"], GREY[:3], 0.28), (lay["wire"], (0.02, 0.03, 0.05), lay["dark"]), (lay["edge"], (1.0, 1.0, 1.0), 0.55)):
        if on is not None: img[on] = img[on] * (1 - a) + np.asarray(tone, np.float32) * a
    if not norm.clip and (v > norm.vmax).any():  # a dark line where the stress passes its limit, as in the Studio
        side = np.zeros(h * w, np.int8); side[lay["at"]] = np.where(g, 0, np.where(v > norm.vmax, 2, 1)); side = side.reshape(h, w); line = np.zeros((h, w), bool)
        for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])): e = side[a] * side[b] == 2; line[a] |= e; line[b] |= e
        img[line] = (0.11, 0.106, 0.098)
    return np.rint(img * 255).astype(np.uint8)


# eye directions tried in turn when the governing point is hidden from both top views: from below first, then
# around the part at several heights, so a point inside a bore or a pocket is shown from a direction that looks into it
ALT_VIEWS = [(130, -35.264), (-50, -35.264)] + [(az, el) for el in (10, -10, 60, -60, 80, -80) for az in range(-50, 310, 45)]


def mode_peak(vz, field, f):
    """A mode shape picture's peak: {xyz, n, of, local}. n = surface points moving over 10% of the peak; few of them = a local mode. None for other pictures."""
    if not vz.get("mode") or field != "umag": return None
    xyz = ((vz.get("extremes") or {}).get("umag") or {}).get("max", {}).get("xyz")
    if not xyz or not len(f): return None
    sp = vz.get("spread") or {}
    if sp.get("of"):  # the node count viz.py stores by the engine's mode_local rule, so the title and the engine log agree
        n, of = int(sp["n"]), int(sp["of"])
        return {"xyz": np.asarray(xyz, float), "n": n, "of": of, "unit": "nodes", "local": 0 < n <= max(50, 0.001 * of)}
    a = np.abs(np.asarray(f, float)); n = int((a > 0.1 * a.max()).sum()) if a.max() > 0 else 0
    return {"xyz": np.asarray(xyz, float), "n": n, "of": int(a.size), "unit": "surface points", "local": 0 < n <= max(20, 0.002 * a.size)}


def governing_mark(vz, field, f, V=None, T=None):
    """The picture's governing point: a mode shape's peak (mode_peak), else the min of an SF / fatigue field (also when the display
    is capped at 10: the label names the real minimum), else the max of a stress or deflection field. {xyz, word, n, of, local} or None."""
    pk = mode_peak(vz, field, f)
    if pk or vz.get("mode"): return pk and {**pk, "word": "peak"}
    e = (vz.get("extremes") or {}).get(field) or {}; low_bad = FIELDS[field][2]
    m = ((e.get("min_uncapped") or e.get("min")) if low_bad else e.get("max")) or {}  # the real SF minimum when the display is capped
    if not m.get("xyz"): return None
    v = m.get("value"); vs = f" {_g(float(v))}" if isinstance(v, (int, float)) else ""
    if not low_bad and isinstance(v, (int, float)) and v == 0 and (e.get("min") or {}).get("value") == 0: return None  # a field that is 0 everywhere (an unloaded step) has no peak to circle
    p = np.asarray(m["xyz"], float); word = f"{'min' if low_bad else 'max'}{vs} (node {m.get('node')})"
    sub = surface_point(vz, p, V, T)  # an interior node is circled where it lies under the surface, and said to be below it, not "far side"
    where = f"{units.num(sub[1] * units.unit('len', vz.get('shown_in', 'mm'))[1], 2)} {units.unit('len', vz.get('shown_in', 'mm'))[0]} below {f'Face {sub[2]}' if sub[2] >= 0 else 'the surface'}" if sub else ""
    if sub: p = sub[0]; word += f" ({where})"
    return {"xyz": p, "word": word, "where": where, "local": False}


def surface_point(vz, p, V=None, T=None):
    """(point on the surface right above p, depth mm, CAD face id or -1) when p is an interior node, else None.
    The pictures draw only the surface: an interior peak is marked at the closest surface point, so the view that shows that face shows it."""
    if V is None: V = np.asarray(vz.get("vertices", []), float).reshape(-1, 3)
    if T is None: T = np.asarray(vz.get("triangles", []), int).reshape(-1, 3)
    if not len(T): return None
    tol = 1e-4 * max(float(np.ptp(V, axis=0).max()), 1e-9)
    if float(np.linalg.norm(V - p, axis=1).min()) <= tol: return None  # a surface node
    P = V[T]; c = P.mean(1); dc = np.linalg.norm(c - p, axis=1); rad = np.linalg.norm(P - c[:, None, :], axis=2).max(1)
    # every triangle that can hold the closest point: the nearest centroid's own closest distance bounds the search, so a fine or a coarse mesh needs no fixed count
    bound = float(np.linalg.norm(_closest_on_tri(p, *P[int(np.argmin(dc))]) - p))
    near = np.flatnonzero(dc - rad <= bound)
    best = None
    for i in near:
        q = _closest_on_tri(p, *P[i]); dd = float(np.linalg.norm(q - p))
        if best is None or dd < best[1]: best = (q, dd, int(i))
    q, dd, i = best
    if dd <= tol: return None
    fid = vz.get("face_ids"); f_ = int(fid[i]) if fid is not None and i < len(fid) else -1
    return q, dd, f_


def _closest_on_tri(p, a, b, c):
    """Closest point to p on triangle abc (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0: return a
    bp = p - b; d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3: return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0: return a + d1 / (d1 - d3) * ab
    cp = p - c; d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6: return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0: return a + d2 / (d2 - d6) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0: return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b)
    den = 1.0 / (va + vb + vc); v_, w_ = vb * den, vc * den
    return a + ab * v_ + ac * w_


def _hidden(V, T, tris, basis, p, fid=None):
    """True when a triangle of `tris` covers screen point p nearer the eye: the point sits on the far side in this view.
    fid (face id per triangle): a triangle of p's own CAD face within its own longest edge of p does not hide it: a node on a curved
    face sits off the flat facets by the chord error, so on a concave fillet a neighbouring facet of the same face passes in front.
    Only a facet nearer by under half its own height counts as chord error: the far side of a closed face (a pin, a sphere) stays hidden."""
    r, u, d = basis; P = V[T[tris]]; xy = np.stack([P @ r, P @ u], -1); z = P @ d
    q = np.array([p @ r, p @ u]); a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    v0, v1, v2 = b - a, c - a, q - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    s = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; t = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    inside = ok & (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
    zq = z[:, 0] + s * (z[:, 1] - z[:, 0]) + t * (z[:, 2] - z[:, 0])
    tol = 1e-3 * max(float(np.ptp(V @ d)), 1e-9)
    cover = inside & (zq > float(p @ d) + tol)
    if fid is not None and cover.any():
        fid = np.asarray(fid); own = fid[int(np.argmin(np.linalg.norm(V[T].mean(1) - p, axis=1)))]  # p's face: the face of the facet nearest it
        if own >= 0:
            Pt = V[T[tris]]; L = np.linalg.norm(Pt - np.roll(Pt, 1, axis=1), axis=2).max(1)
            h = np.linalg.norm(np.cross(Pt[:, 1] - Pt[:, 0], Pt[:, 2] - Pt[:, 0]), axis=1) / np.maximum(L, 1e-12)  # facet height: a chord sits off its arc by well under half of it
            cover &= ~((fid[tris] == own) & (np.linalg.norm(Pt.mean(1) - p, axis=1) <= L) & (zq - float(p @ d) <= 0.5 * h))
    return bool(cover.any())


def render(vz, field, out, sh):
    T, mate, views = sh["T"], sh["mate"], sh["views"]
    ex = sh["ex_u"] if field == "umag" else sh["ex"]
    f = np.asarray(vz["fields"][field], float)
    lab = labels(vz, field); title, cmap = lab["title"], FIELDS[field][1]; need = None
    if FIELDS[field][2]: need, _, cmap = sf_scale(vz, field)
    if FIELDS[field][2] and lab["single"] is not None: norm = Normalize(lab["lo"] - 1.0, lab["lo"], clip=True)  # every node at the cap: the cap colour is the top of the bar, where the '10 or more' tick sits
    elif lab["single"] is not None: norm = Normalize(lab["lo"] - 0.5, lab["lo"] + 0.5, clip=True)  # one value sits mid-bar; the bar carries only its label
    elif lab["limit"]: norm = Normalize(0.0, lab["hi"]); cmap = cmap.copy(); cmap.set_over(OVER)
    else: norm = Normalize(lab["lo"], lab["hi"] if lab["hi"] > lab["lo"] else lab["lo"] + 1, clip=True)
    tri_f = f[T].mean(1)
    tri_ex = ex[T].any(1) | ~np.isfinite(tri_f)  # any triangle touching an excluded node is grey: no coloured sliver inside an excluded zone
    fig, axes = plt.subplots(1, 2, figsize=FIG_IN, dpi=DPI)  # shown at 1/DENSITY in the report: FIG_PT text reads at the page's 13 px there, never above it
    V = sh["V"]
    pk = governing_mark(vz, field, f, V, T)  # the governing point (mode peak, SF minimum, stress maximum) is circled in both views
    hid = [_hidden(V, T, v[3], v[5], pk["xyz"], sh.get("fid")) for v in views] if pk else []
    swap = None
    # a local mode's right view is the zoom on its peak: when the peak is on the far side there, that view turns too (the zoom would show only the 0 colour)
    zoom = bool(pk and vz.get("mode") and pk.get("local"))
    if hid and (all(hid) or (zoom and hid[-1])):  # hidden from both top views: the second view turns to the first direction that shows it
        for az_, el_ in ALT_VIEWS:
            v_ = sh["alt"](az_, el_)
            if not _hidden(V, T, v_[3], v_[5], pk["xyz"], sh.get("fid")): swap = (v_, el_); break
        if swap: views = [views[0], swap[0]]; hid = [hid[0], False]
    window = None  # a local mode moves a few nodes, a dot at part scale: the right view zooms in on the moving points so the shape shows in colour
    if zoom:
        a_ = np.abs(f); mv_ = V[a_ > 0.1 * a_.max()] if a_.size and a_.max() > 0 else pk["xyz"][None, :]
        mv_ = mv_[viz.clusters(mv_, int(np.argmin(np.linalg.norm(mv_ - pk["xyz"], axis=1))), 0.03 * float(np.ptp(V, axis=0).max()), 1)[0]]  # zoom on the peak's spot, not on every spot the mode moves
        X_, Y_ = mv_ @ views[1][5][0], mv_ @ views[1][5][1]; q_ = sh["lims"](views[1]); g_ = 1.5 * max(float(np.ptp(X_)), float(np.ptp(Y_)), 0.04 * max(q_[1] - q_[0], q_[3] - q_[2]))
        cx_, cy_ = float(X_.min() + X_.max()) / 2, float(Y_.min() + Y_.max()) / 2; window = (cx_ - g_, cx_ + g_, cy_ - g_, cy_ + g_)
    side = "" if not swap else "seen from below" if swap[1] < 0 else "seen from another side"
    said = False; room = [0.0, 0.0]  # what the value's label needs below and above a fixed frame, as a share of the frame's height
    cmap_obj = plt.get_cmap(cmap)
    for vi, (ax, v_) in enumerate(zip(axes, views)):
        basis = v_[5]; box = window if vi == 1 else None
        if swap and vi == 1: ax.set_title(side, fontsize=FIG_PT)
        lay = sh["layer"](v_, box); qx0, qx1, qy0, qy1 = box or sh["lims"](v_)
        ax.imshow(painted(lay, T, f, tri_ex, norm, cmap_obj), extent=lay["box"], interpolation="antialiased", zorder=0)
        if pk:
            px, py = float(np.dot(pk["xyz"], basis[0])), float(np.dot(pk["xyz"], basis[1]))
            h = hid[vi]  # behind the part in this view: dashed circle, and the label says so
            ax.plot([px], [py], marker="o", ms=16, mfc="none", mec="#e8175d", mew=2.5, ls="none", zorder=5, clip_on=False, alpha=0.6 if h else 1.0)
            ax.plot([px], [py], marker="+", ms=12, color="#e8175d", mew=2, zorder=5, clip_on=False, alpha=0.6 if h else 1.0)
            # the value label sits OUTSIDE the part (above or below it, on the side nearer the marker) on a leader line, so it never covers the model.
            # A marker behind the part in this view gets no label (it is dashed); the value is written once, beside the first view that shows the spot (two labels would run into each other)
            span = max(qx1 - qx0, qy1 - qy0, 1e-9)
            if not h and not said:
                said = True
                up = py > (qy0 + qy1) / 2; ly = qy1 + 0.22 * span if up else qy0 - 0.22 * span
                ax.annotate(pk["word"].split(" (")[0], (px, py), xytext=(min(max(px, qx0), qx1), ly), textcoords="data", ha="center", va="bottom" if up else "top",
                            color="#e8175d", fontsize=FIG_PT, zorder=6, arrowprops=dict(arrowstyle="-", color="#e8175d", lw=1.0, shrinkA=2, shrinkB=9),
                            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e8175d", lw=0.8))
                ax.update_datalim([(qx0, min(qy0, ly - 0.15 * span)), (qx1, max(qy1, ly + 0.15 * span))])
                b0, b1 = lay["box"][2:]; room = [max(b0 - ly + 0.15 * span, 0) / (b1 - b0), max(ly + 0.15 * span - b1, 0) / (b1 - b0)]
        if box: ax.set_xlim(*box[:2]); ax.set_ylim(*box[2:]); ax.set_title((side + "; " if side else "") + "zoomed in on the peak (local mode)", fontsize=FIG_PT)
        elif mate.any(): ax.set_xlim(*lay["box"][:2]); ax.set_ylim(*lay["box"][2:])  # frame on PART: long mating parts would shrink it to a blob; the faint mates are cut at the frame
        else: ax.autoscale_view()
        ax.set_aspect("equal"); ax.axis("off")
    if window or mate.any():  # a fixed frame ends close to the part: both views get the label's room, so it stays clear of the title and the caption and the views keep one scale
        for ax in axes: y0, y1 = ax.get_ylim(); ax.set_ylim(y0 - room[0] * (y1 - y0), y1 + room[1] * (y1 - y0))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, shrink=0.8, label=title, extend="max" if lab["over"] else "neither", extendfrac=0.1)
    if lab["limit"]:  # the top of the bar names the limit; the point above it is everything over it
        top = lab["hi"]; tk = [t for t in cb.get_ticks() if 0 <= t < 0.93 * top]; cb.set_ticks([*tk, top]); cb.set_ticklabels([*(f"{t:g}" if top < 1e4 else f"{t:,.0f}" for t in tk), lab["limit"]])
        if lab["over"]: cb.ax.text(0, 1.13, lab["over"], transform=cb.ax.transAxes, ha="left", va="bottom", fontsize=FIG_PT, color="#B3261E")
    cb.ax.tick_params(labelsize=FIG_PT); cb.ax.yaxis.label.set_size(FIG_PT)  # the bar's ticks and title read at the page's size
    # the figure is as tall as the views need (equal aspect inside a fixed 3.4 in box left bands of white above and below a wide part): the axes
    # keep their width (the colour bar's share is a fraction of the width), the height follows the drawn aspect, never taller than FIG_IN
    asp = max((abs(np.subtract(*ax.get_ylim()[::-1])) / max(abs(np.subtract(*ax.get_xlim()[::-1])), 1e-9) for ax in axes), default=1.0)
    w_ax = min(ax.get_position().width for ax in axes) * FIG_IN[0]
    fig.set_size_inches(FIG_IN[0], float(np.clip(w_ax * asp / (fig.subplotpars.top - fig.subplotpars.bottom), 2.2, FIG_IN[1])))
    if lab["single"] is not None: cb.set_ticks([lab["lo"]]); cb.set_ticklabels([lab["single"]])  # the one value, as text: no matplotlib offset
    elif FIELDS[field][2]:  # a safety factor: 0, the needed value and its multiples; the top tick stands for everything above it
        top = lab["hi"]; tk = [need * i for i in range(1, 10) if need * i < top - 0.06 * top] if need else [2, 4, 6, 8]
        said_ = [f"{t:.3g}" for t in tk]
        if need and not (field == "sf" and "sf" not in (vz.get("needed") or {})): said_[0] = f"needs {need:.3g}"
        cb.set_ticks([0, *tk, top]); cb.set_ticklabels(["0", *said_, f"{top:.3g}+"])
    if pk and not vz.get("mode"): lab["caption"] += f"\n{pk['word'].split(' ')[0].capitalize()} circled" + (f" ({pk['where']})" if pk.get("where") else "") + ("; it is on the far side in both views (hidden by the part)" if hid and all(hid) else f"; {side.replace('seen from', 'seen in the view from')} (right)" if swap else "")
    note = lab["caption"] + (f"\nPeak circled{'; LOCAL MODE: only ' + str(pk['n']) + ' of ' + str(pk['of']) + ' ' + pk.get('unit', 'surface points') + ' move over 10% of the peak (often a mesh artefact)' if pk['local'] else ''}" if pk and vz.get("mode") else "")
    fig.suptitle(lab["head"], fontsize=FIG_PT, y=0.98, va="bottom")  # one short line, clear of the view titles
    fig.text(0.5, 0.0, "\n".join(textwrap.fill(x, 80) for x in note.split("\n")), ha="center", va="top", fontsize=CAP_PT, color="#3a3f47")  # the caption sits under the picture
    fig.savefig(out, format="png", bbox_inches="tight", pad_inches=0.15, metadata={"Software": LOOK}, pil_kwargs={"compress_level": 1}); plt.close(fig)  # cropped to the drawing: no large empty margins


def _job(fd):  # module level so a forked worker process can be handed it; _CTX is inherited through fork
    vz, d, tag, sh, wanted = _CTX; out = os.path.join(d, f"{tag}-{fd}.png")
    if not wanted(): return
    png = io.BytesIO(); render(vz, fd, png, sh); tmp = f"{out}.{os.getpid()}.tmp"
    if not wanted(): return
    with open(tmp, "wb") as f: f.write(png.getbuffer())
    oskit.patient(os.replace, tmp, out)  # a picture that is there is whole: the page may ask for it while the others are drawn


def _geom_key(vz):  # geometry signature shared across steps/modes of the same mesh level
    v_, t_, me_ = (vz.get(k, ()) for k in ("vertices", "triangles", "mesh_edges"))
    return (len(v_), len(t_), len(me_), bool(vz.get("mode")), tuple(v_[:6]), tuple(vz.get("excluded") or ()), tuple(_grey_ids(vz, "umag") or ()))


def tags(pd, tag):
    """[(tag, its fields)] in the order of the report: the tag's pictures, then one set per modal mode (viz/<tag>--mode-N.json, written by viz.py for modes 2 and up), in mode order,
    then a deflection picture for each other load step (viz/<tag>--<step>.json, written for a multi-step run). Each step picture is labelled with its step."""
    modes = sorted(glob.glob(os.path.join(pd, "viz", f"{tag}--mode-*.json")), key=lambda p: int(p.rsplit("--mode-", 1)[1][:-5]))
    steps = sorted(p for p in glob.glob(os.path.join(pd, "viz", f"{tag}--*.json")) if "--mode-" not in os.path.basename(p))
    name = lambda p: os.path.basename(p)[:-5]
    return [(t_, tuple(FIELDS)) for t_ in [tag, *map(name, modes)]] + [(name(p), ("umag",)) for p in steps]


def run(pd, tag="fine", s="mm", wanted=lambda: True):
    """Draws the pictures of the tag, its modes and its load steps, and returns their names. wanted(): False once nobody wants them any more."""
    sh_cache = {}
    return [n for t_, fields in tags(pd, tag) for n in _run_tag(pd, t_, fields, sh_cache, s, wanted)]


def owed(pd):
    """The pictures that the last result owes (picwait.wait asks for them)."""
    want = os.path.join(pd, "pics", picwait.WANT)
    try: wanted = picwait.wanted(pd, json.load(open(want, encoding="utf-8"))["by"])
    except (OSError, ValueError, KeyError, TypeError): return  # a new run has cleared them
    try: run(pd, wanted=wanted)
    finally:
        if wanted(): os.remove(want)


def setup_too(pd):
    """The report's picture of supports and loads (pics/setup.png), while matplotlib is loaded. It gets the time of the newest file it was drawn from, so a later change of the setup
    makes it old; it is thrown away when one of them changed meanwhile or a new check began, which takes results.json away. Never fatal: the report draws a missing one itself."""
    import events, setuppic
    out = os.path.join(pd, "pics", "setup.png"); stamp = lambda: [os.stat(os.path.join(pd, *n)).st_mtime_ns for n in (("setup.json",), ("viz", "fine.json"), ("results.json",))]
    with picwait.lock(pd, picwait.SETUP) as f, tempfile.TemporaryDirectory() as d:
        if not oskit.try_lock(f): return  # the report draws it
        try:
            was = stamp(); at = max(was[:2])
            if os.path.exists(out) and os.stat(out).st_mtime_ns >= at or not setuppic.run(pd, out=os.path.join(d, "setup.png")): return
            with open(os.path.join(d, "setup.png"), "rb") as p: png = p.read()
            with events.locked(pd):  # a new check clears pics/ under this lock
                if stamp() != was: return
                tmp = f"{out}.{os.getpid()}.tmp"
                with open(tmp, "wb") as p: p.write(png)
                os.utime(tmp, ns=(at, at)); oskit.patient(os.replace, tmp, out)
        except Exception: traceback.print_exc()  # .mcp/pics.log


def _plan(pd, tag, fields=tuple(FIELDS), s="mm"):  # (the drawing's data, the start of its picture names, the fields to draw)
    vz = in_units(viz.load(os.path.join(pd, "viz", f"{tag}.json")), s)
    try: su = json.load(open(os.path.join(pd, "setup.json"), encoding="utf-8")) or {}; vz["needed"] = needed(su); vz["sf_info_only"] = not su.get("criteria")  # the engine judges an SF only with criteria
    except (OSError, ValueError, AttributeError): su = {}
    def read(n):
        try: return json.load(open(os.path.join(pd, n), encoding="utf-8")) or {}
        except (OSError, ValueError): return {}
    if L := stress_limit(su, read("results.json"), read("brief.json")): vz["limit"] = (units.value(L[0], "stress", s), (units.value(L[1][0], "stress", s), L[1][1]), L[2])
    return vz, picwait.base({**vz, "tag": tag}), picwait.shown(vz, fields)


def _run_tag(pd, tag, fields=tuple(FIELDS), sh_cache=None, s="mm", wanted=lambda: True):
    vz, base, todo = _plan(pd, tag, fields, s)
    if not todo or not wanted(): return []
    d = os.path.join(pd, "pics", *([s] if s != "mm" else [])); os.makedirs(d, exist_ok=True)
    gk = _geom_key(vz) if sh_cache is not None else None
    if sh_cache is not None and gk in sh_cache:
        sh = sh_cache[gk]
    else:
        sh = shared(vz)
        if sh_cache is not None: sh_cache[gk] = sh
    for v_ in sh["views"]: sh["layer"](v_)  # both views are drawn once, before the workers fork
    global _CTX; _CTX = (vz, d, base, sh, wanted)
    if hasattr(os, "fork") and len(todo) > 1:  # POSIX: forked workers inherit the drawn views
        pids = []
        for fd in todo:
            if (pid := os.fork()) == 0:
                try: _job(fd); os._exit(0)
                except BaseException: traceback.print_exc(); os._exit(1)
            pids.append(pid)
        if any(os.waitpid(pid, 0)[1] for pid in pids): raise RuntimeError("a picture process failed")
    else:  # Windows has no fork: a new process would import matplotlib and draw the views again
        for fd in todo: _job(fd)
    return [f"{base}-{fd}.png" for fd in todo]


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # UTF-8 stdout whatever the Windows code page
    if "--owed" in sys.argv: owed(sys.argv[1]); HELD.close(); setup_too(sys.argv[1]); sys.exit(0)
    def first(): fig, ax = plt.subplots(figsize=(1, 1)); ax.set_title("0"); fig.savefig(io.BytesIO(), bbox_inches="tight"); plt.close(fig)  # matplotlib's first figure loads its fonts
    if "--ready" in sys.argv:  # a check from the page (picwait.soon)
        first()
        if picwait.called(sys.argv[1], MARK) and picwait.owed(sys.argv[1]): HELD = picwait.lock(sys.argv[1]); oskit.lock(HELD, 0.01); owed(sys.argv[1]); HELD.close(); setup_too(sys.argv[1])
        sys.exit(0)
    if "--wait" in sys.argv:  # the engine starts this early, so that the imports and the first figure are paid while it solves; it says "go" when viz/<tag>.json is there
        sys.argv.remove("--wait"); first()
        if sys.stdin.readline().strip() != "go": sys.exit(1)  # the engine ended: nobody waits for pictures
    print("\n".join(run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "fine", sys.argv[3] if len(sys.argv) > 3 else "mm")))
