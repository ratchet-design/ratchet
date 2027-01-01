"""DFM: the manufacturing process and its Hard Rule numbers (the only place they live), and a geometry checker for cad/part.step.
The numbers below are shop defaults and this file is their only source (brief.json "dfm": {key: value} overrides any key).
Library: dfm.process(brief) -> key, dfm.limits(brief, setup=None, thickness_mm=None) -> flat dict in mm/deg.
CLI: python dfm.py <part_dir>   writes dfm.json, the dfm block of report.md, log.jsonl (step "dfm").
Exit: 0 clean, 1 a Hard Rule is violated, 2 tool failure, 5 invalid input."""
import sys, os, re, json, math, ctypes, hashlib, threading, traceback, tempfile
np = None
if __name__ != "__main__":  # the command line loads it only when it has to measure (main)
    try: import numpy as np
    except ImportError: pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contract import log_line, splice_report

PROCESSES = ("profile_2d", "cnc_3axis", "turning", "mill_turn", "sheet_metal", "am_fdm", "am_sla", "am_sls", "am_metal")
NAMES = {"cnc_3axis": "3-axis milling", "turning": "Turning", "mill_turn": "Mill-turn", "sheet_metal": "Sheet metal", "profile_2d": "Flat cutting",
         "am_fdm": "3D print (FDM)", "am_sla": "3D print (resin)", "am_sls": "3D print (nylon powder)", "am_metal": "3D print (metal)"}  # what the page calls them (studio/ui/make.js PROCESS)

# One table of Hard Rules. *_ratio keys multiply the plate/sheet thickness t.
TABLE = {
    "cnc_3axis": {"min_wall_mm": 0.8, "min_wall_plastic_mm": 1.5, "min_hole_d_mm": 1.0, "inside_corner_r_mm": 1.0, "corner_r_depth_ratio": 1 / 3,
                  "max_pocket_depth_ratio": 6, "max_hole_depth_ratio": 10, "min_slot_mm": 1.0, "min_thread": "M2", "max_thread_engagement_ratio": 3,
                  "drill_point_deg": 118, "setup_dirs": [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]},  # a 3-axis shop refixtures: all six axis-aligned setups
    "mill_turn": {"min_wall_mm": 0.8, "min_wall_plastic_mm": 1.5, "min_hole_d_mm": 1.0, "inside_corner_r_mm": 1.0, "corner_r_depth_ratio": 1 / 3,
                  "max_pocket_depth_ratio": 6, "max_hole_depth_ratio": 10, "min_slot_mm": 1.0, "min_thread": "M2", "max_thread_engagement_ratio": 3,
                  "drill_point_deg": 118},  # setup_dirs: the turning axis, both ways (derived by the checker unless brief dfm sets it)
    "turning": {"min_wall_mm": 0.8, "min_wall_plastic_mm": 1.5, "min_hole_d_mm": 1.0, "inside_corner_r_mm": 0.0, "max_hole_depth_ratio": 10,
                "min_slot_mm": 1.0, "min_thread": "M2", "max_thread_engagement_ratio": 3, "drill_point_deg": 118},
    "profile_2d": {"min_web_mm": 3.0, "thick_plate_mm": 10.0, "web_thick_ratio": 0.3, "min_hole_d_mm": 1.5, "min_hole_d_ratio": 0.2, "min_slot_mm": 2.0,
                   "kerf_mm": 1.0, "inside_corner_r_mm": 0.5, "finish_cutter_r_mm": 3.175, "laser_edge_milloff_mm": 0.5},
    "sheet_metal": {"bend_r_ratio": 1.0, "bend_r_ratio_hard": 2.0, "min_flange_ratio": 4.0, "hole_to_bend_ratio": 2.5, "min_hole_d_ratio": 1.0,
                    "min_web_ratio": 2.0, "relief_w_ratio": 1.0, "min_slot_ratio": 1.0, "max_notch_len_ratio": 5, "inside_corner_r_mm": 0.0},
    "am_fdm": {"min_wall_mm": 0.8, "min_wall_structural_mm": 1.2, "max_overhang_deg": 45, "max_bridge_mm": 10, "min_hole_d_mm": 2.0, "z_strength_factor": 0.5},
    "am_sla": {"min_wall_mm": 0.5, "min_wall_unsupported_mm": 1.0, "max_overhang_deg": 30, "max_bridge_mm": 5, "min_hole_d_mm": 0.5, "drain_hole_d_mm": 3.5,
               "z_strength_factor": 0.9},
    "am_sls": {"min_wall_mm": 0.7, "max_overhang_deg": None, "max_bridge_mm": None, "min_hole_d_mm": 1.5, "drain_hole_d_mm": 3.5, "z_strength_factor": 0.8},
    "am_metal": {"min_wall_mm": 0.4, "max_overhang_deg": 45, "max_bridge_mm": 2, "min_hole_d_mm": 1.0, "drain_hole_d_mm": 2.0, "z_strength_factor": 0.9},
}
# The thickest stock a shop bends or cuts, mm: (material pattern, mm), the first that fits; brief dfm max_thickness_mm overrides. Read 2026-12-22 on
# [O] oshcut.com/materials, [S] sendcutsend.com/processing-min-max, [P] protolabs.com/services/sheet-metal-fabrication/forming, [H] hypertherm.com .../plasma-technology/plasma-attributes, [A] alro.com/DIVSteel/Promo_Waterjet.aspx
MAX_THICKNESS = {
    "bend": [(r"stainless|\b30[134]l?\b|\b316l?\b", 12.7),  # [O] 304 #1
             (r"\b6\d{3}[\s-]?t\d|\b[27]\d{3}\b", 3.4),  # [P] 6061 0.134 in; [O] bends no 2024, 6061 or 7075: counts only for a part with bends
             (r"alumin|\b[1-7]0\d\d\b", 9.525),  # [O] 5052 H32
             (r"brass|bronze|copper|\b4130\b", 6.35), (r"plastic", 5.59),  # [S] 0.250 in, polycarbonate 0.220 in
             (r"", 19.05)],  # [O] A36 and A1011
    "laser": [(r"stainless|\b30[134]l?\b|\b316l?\b", 15.88), (r"brass|bronze", 6.35), (r"copper", 3.17), (r"", 25.4)],  # [O]
    "plasma": [(r"", 50.0)],  # [H]
    "waterjet": [(r"", 203.2)],  # [A] 8 in; also when the way of cutting is not named
}
def max_thickness(way, mat, bends=True):
    if _plastic(mat): mat = "plastic"
    return next(t for i, (p, t) in enumerate(MAX_THICKNESS[way]) if re.search(p, mat) and (bends or way != "bend" or i != 1))
AM_COMMON = {"knife_edge_deg": 30, "build_dir": [0, 0, 1], "supports": False, "inside_corner_r_mm": 0.0}

ADVISORIES = {  # Advisory Notes, one line each
    "cnc": ["Setups: aim for 1-2 workholding orientations; group features by approach direction.",
            "Tolerances: +/-0.1 mm is standard; only mating or bearing features need tighter.",
            "Surface finish: as-machined Ra 3.2 um is standard (Marin factor 'machined'); Ra < 1.6 um costs more.",
            "Deep pockets: depth over 4 x cutter diameter is slow.", "Thin walls under 3 mm chatter; tall thin walls are slow.",
            "Stock: snap dimensions to standard plate and bar sizes.",
            "Fillets: use one inside corner radius throughout; sharp floor corners are fine with a flat end mill, while floor-to-wall fillets need a bull-nose or ball cutter.",
            "Text and engraving costs time; prefer a label.",
            "Machinability: 6061 and free-machining steels are cheap; stainless and titanium are slow."],
    "sheet_metal": ["Use one inside bend radius on every bend.", "K-factor 0.44 for the flat pattern unless the shop gives its own.",
                    "Tolerance across bends is +/-0.5 mm; avoid tight tolerances on features linked through bends.",
                    "Bend across the rolling direction, especially with hard tempers.",
                    "Use standard gauges.", "Prefer PEM hardware over tapped thin sheet; hems and countersinks add operations.",
                    "Welds and joins add cost and distortion; prefer one-piece bends."],
    "profile_2d": ["Kerf 0.8-1.4 mm and taper up to 0.1-0.25 mm per side: ream or mill bores, bolt holes and fits.",
                   "As-cut waterjet edges are striated: mill-finish fatigue-critical edges (Marin 'machined') or use a rougher surface factor.",
                   "Laser is fine and cheaper for steel and 5xxx/6xxx aluminium in thin plate (0.1-0.3 mm kerf, nearly sharp inside corners).",
                   "Tell the shop which edges are fatigue-critical so pierce points and lead-ins go elsewhere.",
                   "Profile tolerance about +/-0.1-0.2 mm under 25 mm plate; mill the critical fits.",
                   "Mill finishing is one more setup: leave 0.5-1 mm per side on milled edges and use one fillet radius throughout."],
    "am": ["Orientation sets strength, supports, finish and time: keep the main tensile path in the layer plane (normal to the build direction; the XY plane for the default +z build).",
           "Tolerances: FDM +/-0.2 mm, SLA/SLS/metal +/-0.1 mm; machine mating faces on metal prints (leave 0.5 mm).",
           "Use heat-set inserts or captive nuts in polymers, not printed threads (avoid tapered NPT threads in resin).",
           "Bolt clamp on resin creeps (especially above 40-50 C): use compression limiters.",
           "Ream printed bores for slip fits; prefer radial (bore) O-ring seals on resin and add lead-in chamfers.",
           "FDM infill under 100% weakens the part in ways FEA does not see: 4+ perimeters or solid near loads.",
           "Supports cost material and post-processing and scar the surface.", "Large flat areas warp (FDM, metal): rib or split.",
           "Topology-optimized shapes suit printing best; re-model with smooth lofts and fillets rather than faceted surfaces.",
           "Derate the Z (across-layer) allowable in the Hand Calc: FEA here is isotropic."],
}

def _txt(brief): return " ".join(str(brief.get(k, "")) for k in ("process", "description")).lower()

def _plastic(mat):
    return bool(re.search(r"\b(abs|nylon|pa ?\d+|pla|petg?|pp|polypropylene|delrin|acetal|pom|peek|pei|ultem|uhmw(?:pe)?|hdpe|ldpe|pc|polycarbonate|acrylic|pmma|ptfe|pvc|pvdf|resin|plastic|tpu|asa)\b", mat))

def _metal(mat):
    return bool(re.search(r"steel|stainless|alumin|titan|ti[\s-]?6|inconel|alsi|17-4|\b30[124]l?\b|\b316l?\b|\ba356\b|\bc360\b|copper|brass|bronze|nickel|magnesium|\bmetal\b|\b\d{4}\b", mat)) and not _plastic(mat)

def process(brief):
    if not isinstance(brief, dict): raise ValueError("brief must be a JSON object")
    k = brief.get("process_key")
    if k:
        if k not in PROCESSES: raise ValueError(f"process_key {k!r} is not one of {', '.join(PROCESSES)}")
        return k
    p, mat = str(brief.get("process", "")).lower(), str(brief.get("material", "")).lower()
    if k := next((k for k, n in NAMES.items() if p.strip() in (k, n.lower())), None): return k
    if re.search(r"lpbf|dmls|\bslm\b|direct metal laser|selective laser melt|electron beam melt|\bebm\b|metal (3d )?print|metal am|powder bed fusion", p): return "am_metal"
    if re.search(r"3d[- ]?print\w*|\bprint(?:ed|ing)?\b|additive|laser[- ]?(?:sinter|melt)", p) and _metal(p + " " + mat) and not re.search(r"\b(fdm|fff|sla|msla|dlp|sls|mjf)\b", p):
        return "am_metal"
    if re.search(r"\bsls\b|selective laser sinter|laser[- ]?sinter|\bmjf\b|multi ?jet fusion", p): return "am_sls"
    if re.search(r"\bm?sla\b|\bdlp\b|stereolith|resin", p): return "am_sla"
    if re.search(r"\bfdm\b|\bfff\b|filament", p): return "am_fdm"
    if re.search(r"3d.?print|\bprint(ed|ing)?\b|additive", p): return "am_metal" if _metal(mat) else "am_fdm"
    if re.search(r"sheet|brake|\bbent\b|\bbend", p): return "sheet_metal"
    if re.search(r"water ?jet|laser|plasma|profile[- ]?cut|2d[- ]?profile", p): return "profile_2d"
    if re.search(r"mill[- ]?turn|turn(?:ed|ing)?[- /]*(?:and|&|\+)?[- ]*mill|mill(?:ed|ing)?[- /]*(?:and|&|\+)?[- ]*turn|\blathe\b.*\b(?:mill|live[- ]?tool)|live[- ]?tool", p): return "mill_turn"
    if re.search(r"\blathe\b|\bturn(ed|ing)?\b", p): return "turning"
    return "cnc_3axis"  # CNC / mill / machined, and the default when the process is not recognised

def chosen(brief):
    """The process this brief names, by key, by its plain name or in words that process() knows; None when it names none, so that process() falls to its default."""
    if not isinstance(brief, dict): return None
    if brief.get("process_key") in PROCESSES: return brief["process_key"]
    p = str(brief.get("process") or "").strip().lower()
    k = process({"process": p, "material": brief.get("material")})
    return k if k != "cnc_3axis" or re.search(r"cnc|\bmill|machin", p) else None

def limits(brief, setup=None, thickness_mm=None):
    """Hard Rule numbers for this brief. thickness_mm (measured, e.g. by dfm.py) wins over the brief text; brief "dfm" overrides everything."""
    if not isinstance(brief, dict): raise ValueError("brief must be a JSON object")
    if setup is not None and not isinstance(setup, dict): raise ValueError("setup must be a JSON object")
    raw_o = brief.get("dfm")
    if raw_o is not None and not isinstance(raw_o, dict): raise ValueError("brief.dfm must be a JSON object")
    o = {k: v for k, v in (raw_o or {}).items() if k not in ("process", "process_key")}
    for k, v in o.items():
        if k.endswith(("_mm", "_ratio", "_deg")) or k in ("z_strength_factor", "max_bridge_mm"):
            if v is None:
                if k not in ("max_overhang_deg", "max_bridge_mm", "thickness_mm"):
                    raise ValueError(f"brief.dfm.{k} cannot be null")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"brief.dfm.{k} must be a non-negative finite number, got {v!r}")
    if "thickness_mm" in o and o["thickness_mm"] is not None and o["thickness_mm"] <= 0:
        raise ValueError(f"brief.dfm.thickness_mm must be > 0, got {o['thickness_mm']!r}")
    pk = process(brief)
    mat = str(brief.get("material") or ((setup or {}).get("material") or {}).get("name") or "").lower()
    t = o.get("thickness_mm", thickness_mm)
    if t is None:  # "flat 7.2 mm plate", "6.35 mm 6061-T6 plate", "plate 10 mm thick"
        m = re.search(r"(\d+(?:\.\d+)?)\s*mm\s+(?:thick\s+)?(?:[\w-]+\s+){0,3}?(?:plate|sheet)|(?:plate|sheet)[\s,:-]+(\d+(?:\.\d+)?)\s*mm", _txt(brief))
        t = float(m.group(1) or m.group(2)) if m else None
    T = dict(TABLE[pk])
    for k in list(T):
        if k in o: T[k] = o[k]
    L = {"process": pk, "material": mat or None, "thickness_mm": t}
    hard_al = bool(re.search(r"\b(?:(?:aa|al)?[27]\d{3}(?:t\d|\b)|[27]xxx\b)", mat)) and not (_plastic(mat) or re.search(r"steel|stainless|duplex|inconel|brass|bronze|copper", mat))
    if pk in ("cnc_3axis", "turning", "mill_turn"):
        pl = T.pop("min_wall_plastic_mm")
        if _plastic(mat) and "min_wall_mm" not in o: T["min_wall_mm"] = pl
        L["min_web_mm"] = o.get("min_web_mm", T["min_wall_mm"])
    elif pk == "profile_2d":
        p_str = str(brief.get("process", "")).lower()
        mill = o.get("mill_finish", bool(re.search(r"(?<!no )(?<!without )\b(?:mill(?:ed|ing|[- ]?finish)?|cnc|machin\w*)\b", p_str)))
        cut_r = T["finish_cutter_r_mm"]
        web = T["min_web_mm"] if t is None or t <= T["thick_plate_mm"] else max(T["min_web_mm"], T["web_thick_ratio"] * t)  # ponytail: thick-plate web is a placeholder until the shop says
        if "min_web_mm" in o: web = o["min_web_mm"]
        L.update(mill_finish=mill, finish_cutter_r_mm=cut_r, min_web_mm=web, min_wall_mm=o.get("min_wall_mm", web),
                 min_hole_d_mm=o.get("min_hole_d_mm", max(T["min_hole_d_mm"], T["min_hole_d_ratio"] * t) if t else T["min_hole_d_mm"]),
                 min_slot_mm=o.get("min_slot_mm", max(T["min_slot_mm"], 2 * cut_r) if mill else T["min_slot_mm"]),
                 inside_corner_r_mm=o.get("inside_corner_r_mm", cut_r if mill else T["inside_corner_r_mm"]), kerf_mm=T["kerf_mm"],
                 laser=bool(re.search(r"laser", p_str)), waterjet=bool(re.search(r"water ?jet", p_str)),
                 max_thickness_mm=max_thickness("waterjet" if re.search(r"water ?jet", p_str) else "laser" if "laser" in p_str else "plasma" if "plasma" in p_str else "waterjet", mat),
                 laser_edge_rule=hard_al, laser_edge_milloff_mm=T["laser_edge_milloff_mm"])
        T = {}
    elif pk == "sheet_metal":
        annealed = bool(re.search(r"(?:\b|-)o\b|anneal", mat))
        hard = (hard_al and not annealed) or bool(re.search(r"(?:\b|-)t[5-9]\d*\b|(?:\b|-|\d{4})h[1-3][4-9]\b|(?:full|half).?hard|spring", mat))
        br = T["bend_r_ratio_hard" if hard else "bend_r_ratio"]
        f = lambda r: r * t if t else None
        bend_r = o.get("bend_r_mm", f(br))
        h2b_extra = o.get("hole_to_bend_extra_mm", f(T["hole_to_bend_ratio"]))
        L.update(min_wall_mm=o.get("min_wall_mm", t), min_web_mm=o.get("min_web_mm", f(T["min_web_ratio"])),
                 min_hole_d_mm=o.get("min_hole_d_mm", f(T["min_hole_d_ratio"])), min_slot_mm=o.get("min_slot_mm", f(T["min_slot_ratio"])),
                 inside_corner_r_mm=T["inside_corner_r_mm"], max_thickness_mm=max_thickness("bend", mat), hard_temper=hard, bend_r_mm=bend_r,
                 min_flange_mm=o.get("min_flange_mm", f(T["min_flange_ratio"])), hole_to_bend_extra_mm=h2b_extra,
                 relief_w_mm=o.get("relief_w_mm", f(T["relief_w_ratio"])), max_notch_len_ratio=T["max_notch_len_ratio"])
        L["hole_to_bend_mm"] = o.get("hole_to_bend_mm", h2b_extra + bend_r if (h2b_extra is not None and bend_r is not None) else None)
        L["relief_depth_mm"] = o.get("relief_depth_mm", t + bend_r if (t is not None and bend_r is not None) else None)
        T = {}
    else:  # am_*
        T = {**AM_COMMON, **T}
        for k in list(T):
            if k in o: T[k] = o[k]
        T["build_dir"], by = build_dirs(brief, setup)[0]; L["build_dir_source"] = DIR_FROM[by]
        if pk == "am_sla" and not T.get("supports") and "min_wall_mm" not in o:
            T["min_wall_mm"] = T["min_wall_unsupported_mm"]
        L["min_web_mm"] = o.get("min_web_mm", T["min_wall_mm"])
        L["min_slot_mm"] = o.get("min_slot_mm", T["min_hole_d_mm"])
    L.update(T)
    L.update(o)
    return L

DIR_FROM = {"ai": "check_dfm build_dir", "brief": "the brief's dfm.build_dir", "setup": "the setup's fdm.build_dir", "default": "the default (+z)"}
def build_dirs(brief, setup):
    """[(direction the print layers stack in, a key of DIR_FROM)], the one this check uses first. The layer check (fdm.py) uses the setup's, so two entries that differ are two checks of different builds."""
    b = (brief or {}).get("dfm"); f = (setup or {}).get("fdm"); f = f if isinstance(f, dict) else None; out = []
    if isinstance(b, dict) and "build_dir" in b: out.append((b["build_dir"], "ai" if "build_dir" in (brief.get("dfm_by_check") or []) else "brief"))
    if f is not None or not out: out.append((list(f["build_dir"]), "setup") if (f or {}).get("build_dir") else (list(AM_COMMON["build_dir"]), "default"))
    return out

# ---------------- checker: python dfm.py <part_dir> (needs numpy, scipy, shapely, build123d/OCP: run it with pixi run)
P = ""
def path(*a): return os.path.join(P, *a)
def log(msg):
    log_line(path("log.jsonl"), "dfm", msg)
    print(f"[dfm] {msg}", flush=True)

def sym_cut(setup, V):  # (V without the violations on a symmetry cut plane, those violations, the planes): a bc holding only the plane-normal dof on a plane region marks a half model (loop-20: a bore cut in half reads as a tight inside corner)
    if not isinstance(setup, dict): return list(V), [], []
    regions = setup.get("regions") if isinstance(setup.get("regions"), dict) else {}
    def resolve_plane(ref, seen=()):  # returns plane dict only if ref is an unbounded plane (or 1-item "and" wrapping one)
        if isinstance(ref, str):
            if ref in seen or ref not in regions: return None
            return resolve_plane(regions[ref], seen + (ref,))
        if not isinstance(ref, dict): return None
        if isinstance(ref.get("plane"), dict) and "and" not in ref and "or" not in ref: return ref["plane"]
        if isinstance(ref.get("and"), list) and len(ref["and"]) == 1: return resolve_plane(ref["and"][0], seen)
        return None
    sym = []
    SHELL_SYM = {1: {1, 5, 6}, 2: {2, 4, 6}, 3: {3, 4, 5}}
    for b_ in (setup.get("bcs") or []):
        if not isinstance(b_, dict) or b_.get("cyl") or b_.get("coupling") or b_.get("value", 0) not in (0, 0.0, None): continue
        dofs = b_.get("dofs")
        if not isinstance(dofs, list) or not dofs or not all(isinstance(d, int) and not isinstance(d, bool) for d in dofs): continue
        if len(dofs) == 1 and 1 <= dofs[0] <= 3: ax_i = dofs[0] - 1
        elif len(dofs) == 3 and set(dofs) in SHELL_SYM.values(): ax_i = next(k - 1 for k, s in SHELL_SYM.items() if set(dofs) == s)
        else: continue
        pl = resolve_plane(b_.get("region"))
        if not isinstance(pl, dict): continue
        ax = pl.get("axis")
        at = pl.get("at")
        if ax in ("x", "y", "z") and "xyz".index(ax) == ax_i and isinstance(at, (int, float)) and not isinstance(at, bool) and math.isfinite(at):
            pair = (ax_i, float(at))
            if pair not in sym: sym.append(pair)
    # Exclude opposing parallel pairs on the same axis (e.g. Z0/Z1 axial stops on both ends of a cylinder): a half-model has one cut plane per axis
    ax_counts = {}
    for k_, _ in sym: ax_counts[k_] = ax_counts.get(k_, 0) + 1
    sym = [(k_, at_) for k_, at_ in sym if ax_counts[k_] == 1]
    kept, cut = [], []
    for v in V:
        if isinstance(v, dict) and v.get("rule") in ("flat_stock", "max_thickness"): kept.append(v); continue  # about the whole part, not about a place on it
        w = v.get("where") if isinstance(v, dict) else None
        pt = w.get("point") if isinstance(w, dict) else None
        on_cut = isinstance(pt, (list, tuple)) and len(pt) == 3 and any(abs(pt[k_] - at_) < 0.05 for k_, at_ in sym)
        (cut if on_cut else kept).append(v)
    return kept, cut, sym

def die(code, msg):
    try: log(msg)
    except OSError: print(f"[dfm] {msg}", file=sys.stderr, flush=True)
    sys.exit(code)
def _vec(d): return np.array([d.X(), d.Y(), d.Z()], float)

FIX = {
    "min_wall": "thicken the wall to at least {limit} mm (or remove it)",
    "min_web": "move the cutouts apart (or shrink them) so the web is at least {limit} mm",
    "min_hole_d": "open the hole to at least {limit} mm, or drill it after cutting / leave it out",
    "min_slot": "widen the slot to at least {limit} mm or close it",
    "inside_corner_r": "round this inside corner to a radius of at least {limit} mm (a third of the depth of its wall), make the wall shorter or add a relief",
    "through_features": "make every cut straight through the plate, or have the part milled: choose 3-axis milling as the process",
    "laser_7xxx_2xxx": "waterjet the profile, or mill at least {limit} mm off the laser-cut edges",
    "reachable": "open this face so that a tool can reach it from one of the directions the part is clamped in, or remove the undercut",
    "hole_depth": "make the hole at most {limit} diameters deep, make it wider, or plan gun drilling",
    "pocket_depth": "widen the gap or make the pocket shallower: at most {limit} times as deep as the gap is wide",
    "revolution": "make this face round about the turning axis, or choose Mill-turn or 3-axis milling as the process",
    "overhang": "turn the part, keep faces that look down within {limit}° of vertical (chamfer, teardrop holes), or allow supports",
    "knife_edge": "trim the tip back to the minimum wall and blend the end",
    "uniform_thickness": "make the part one sheet thickness ({limit} mm)",
    "flat_stock": "this is not a flat piece of stock: two parallel faces, one thickness apart, must make up at least {limit:g} % of its surface; choose milling, turning or printing for it",
    "max_thickness": "make it at most {limit:g} mm thick, the thickest stock of this material a shop works this way, or choose milling",
    "bend_r": "make the inside bend radius at least {limit} mm",
}
NOT_CHECKED = {
    "cnc_3axis": "Not checked: blind hole bottoms (118 deg drill point), internal threads (<= 3 d engagement, >= M2), standard T-slot/dovetail undercut exceptions; pocket depth only where a vertical wall faces another part of the Part.",
    "mill_turn": "Not checked: turned features a tool cannot reach (internal undercuts are accepted if revolved about the turning axis), blind hole bottoms, threads; milled faces are reached along the turning axis only unless brief dfm sets setup_dirs.",
    "turning": "Not checked: internal features a boring bar cannot reach, blind hole bottoms (118 deg drill point), threads.",
    "profile_2d": "Not checked: thin necks inside one loop (only loop-to-loop webs are measured) and slots narrow over only part of their length.",
    "sheet_metal": "Not checked: flange length >= 4t, hole-to-edge / hole-to-hole web >= 2t, hole/slot to bend distance, bend relief, notch and tab width/length; a closed section (a square tube) needs a weld. Bends are taken as concave partial cylinders longer than 1.2t.",
    "am": "Not checked: bridges, drain/escape holes in hollow sections, removable/reachable supports (metal).",
}

def unit(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-15 else np.zeros_like(v)

def _cross(a, b):  # np.cross of (n, 3) arrays, without its checks
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)

_NATIVE_UNSET = object()
_NATIVE_LIB = _NATIVE_UNSET
_NATIVE_LOCK = threading.Lock()

def _native_path(here):
    """The built library for this dfm_native.c (hash of its text with line endings made LF, so a CRLF checkout finds the
    same build); with no source beside it, the one prebuilt library there, if exactly one."""
    import build_dfm_native as b
    src = os.path.join(here, "dfm_native.c")
    if os.path.isfile(src):
        p = os.path.join(here, b.lib_name(src))
        return p if os.path.isfile(p) else None
    pre, ext = ("dfm_native_", ".dll") if os.name == "nt" else ("libdfm_native_", ".dylib" if sys.platform == "darwin" else ".so")
    found = [f for f in os.listdir(here) if f.startswith(pre) and f.endswith(ext) and len(f) == len(pre) + 12 + len(ext)]
    return os.path.join(here, found[0]) if len(found) == 1 else None

def _load_native():
    """Lazily load compiled dfm_native_<sha1[:12]> shared library (returns None cleanly if absent or disabled)."""
    global _NATIVE_LIB
    if _NATIVE_LIB is not _NATIVE_UNSET:
        return _NATIVE_LIB
    with _NATIVE_LOCK:  # two threads must not both load and set it up
        if _NATIVE_LIB is not _NATIVE_UNSET:
            return _NATIVE_LIB
        _NATIVE_LIB = _open_native()
    return _NATIVE_LIB

def _open_native():
    if os.environ.get("DFM_NO_NATIVE") == "1":
        return None
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        lib_path = _native_path(here)
        if lib_path is None:
            return None
        lib = ctypes.CDLL(lib_path)
        vp = ctypes.c_void_p
        dp = ctypes.POINTER(ctypes.c_double)
        i64p = ctypes.POINTER(ctypes.c_int64)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32 = ctypes.c_int32
        lib.dfm_mesh_build.argtypes = [dp, i32, i64p, i32, dp, dp, dp, ctypes.POINTER(i32)]
        lib.dfm_mesh_build.restype = vp
        lib.dfm_mesh_free.argtypes = [vp]
        lib.dfm_mesh_free.restype = None
        lib.dfm_ray_closest.argtypes = [vp, dp, dp, i32, dp, i64p]
        lib.dfm_ray_closest.restype = None
        lib.dfm_ray_any.argtypes = [vp, dp, dp, i32, u8p]
        lib.dfm_ray_any.restype = None
        lib.dfm_inside.argtypes = [vp, dp, i32, u8p]
        lib.dfm_inside.restype = None
        lib.dfm_cnc_reach.argtypes = [vp, dp, dp, i32, dp, i32, u8p]
        lib.dfm_cnc_reach.restype = None
        lib.dfm_cyl_full.argtypes = [dp, i32, dp, dp, dp, dp, ctypes.c_double, ctypes.c_double]
        lib.dfm_cyl_full.restype = i32
        return lib
    except OSError:
        return None

def _rows3(*arrs):
    """Each array as a contiguous float64 (n, 3) array, all of the same n: the native kernels read 3 n doubles from each."""
    out = [np.ascontiguousarray(np.atleast_2d(np.asarray(a, dtype=np.float64))) for a in arrs]
    for a in out:
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != len(out[0]):
            raise ValueError(f"points and directions must be (n, 3) arrays of one length, got {[x.shape for x in out]}")
    return out

def _fast_bbox(shape):
    """Fast OCCT bounding box via BRepBndLib.Add_s (avoids AddOptimal_s overhead)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.Add_s(shape.wrapped, box)
    p0, p1 = box.CornerMin(), box.CornerMax()
    return np.array([p0.X(), p0.Y(), p0.Z()], float), np.array([p1.X(), p1.Y(), p1.Z()], float)

class Geo:  # the solid, its tessellation (outward triangles tagged by face) and point classification
    def __init__(s, solid, mesh=None):
        s._c_lib = None
        s._tree = None
        s._c_mesh = None
        s._tri_cache = None
        s._ft_map = None
        s._wall_rays = None
        s.solid, s.faces = solid, solid.faces()
        bmin, bmax = _fast_bbox(solid)
        s._bmin, s._bmax = bmin, bmax
        s.diag = float(np.linalg.norm(bmax - bmin))
        s.defl = max(0.005, 2e-5 * s.diag)
        if mesh is not None:
            V_arr, T_arr, FI_arr = mesh
            s.V = np.ascontiguousarray(V_arr, dtype=np.float64)
            s.T = np.ascontiguousarray(T_arr, dtype=np.int64).copy()
            s.FI = np.ascontiguousarray(FI_arr, dtype=np.int64)
            if len(s.T) == 0: raise ValueError("solid has no triangulated faces")
        else:
            from OCP.BRep import BRep_Tool
            from OCP.TopLoc import TopLoc_Location
            from OCP.TopAbs import TopAbs_REVERSED
            from OCP.gp import gp_Identity
            solid.mesh(s.defl, 0.05)
            V_chunks, T_chunks, F_chunks, off = [], [], [], 0
            for i, f in enumerate(s.faces):
                loc = TopLoc_Location(); poly = BRep_Tool.Triangulation_s(f.wrapped, loc)
                if poly is None: continue
                nv, nt = poly.NbNodes(), poly.NbTriangles()
                if nt == 0 or nv == 0: continue
                node_fn = poly.Node
                tri_fn = poly.Triangle
                v = np.array([node_fn(j).Coord() for j in range(1, nv + 1)], dtype=np.float64)
                tr = loc.Transformation()
                if tr.Form() != gp_Identity:
                    R = np.array([[tr.Value(1, 1), tr.Value(1, 2), tr.Value(1, 3)],
                                  [tr.Value(2, 1), tr.Value(2, 2), tr.Value(2, 3)],
                                  [tr.Value(3, 1), tr.Value(3, 2), tr.Value(3, 3)]], dtype=np.float64)
                    tv = np.array([tr.Value(1, 4), tr.Value(2, 4), tr.Value(3, 4)], dtype=np.float64)
                    v = v @ R.T + tv
                t = np.array([tri_fn(j).Get() for j in range(1, nt + 1)], dtype=np.int64)
                t += (off - 1)
                if f.wrapped.Orientation() == TopAbs_REVERSED:
                    t = t[:, [0, 2, 1]]
                V_chunks.append(v); T_chunks.append(t); F_chunks.append(np.full(nt, i, dtype=np.int64)); off += nv
            if not T_chunks: raise ValueError("solid has no triangulated faces")
            s.V = np.ascontiguousarray(np.concatenate(V_chunks, axis=0), dtype=np.float64)
            s.T = np.ascontiguousarray(np.concatenate(T_chunks, axis=0), dtype=np.int64)
            s.FI = np.ascontiguousarray(np.concatenate(F_chunks, axis=0), dtype=np.int64)

        if s.V.ndim != 2 or s.V.shape[1] != 3 or s.T.ndim != 2 or s.T.shape[1] != 3 or len(s.FI) != len(s.T):
            raise ValueError("mesh must be V (n, 3), T (m, 3) and one face index per triangle")
        if len(s.T) and (s.T.min() < 0 or s.T.max() >= len(s.V)):
            raise ValueError("a triangle names a vertex the mesh does not have")
        lib = _load_native()
        if lib is not None and len(s.V) < 2 ** 31 and len(s.T) < 2 ** 30:  # the native kernels index with int32
            nV, nT = len(s.V), len(s.T)
            s.nrm = np.empty((nT, 3), dtype=np.float64)
            s.area = np.empty(nT, dtype=np.float64)
            s.cen = np.empty((nT, 3), dtype=np.float64)
            fl = ctypes.c_int32(0)
            dp = ctypes.POINTER(ctypes.c_double)
            i64p = ctypes.POINTER(ctypes.c_int64)
            cm = lib.dfm_mesh_build(
                s.V.ctypes.data_as(dp), nV,
                s.T.ctypes.data_as(i64p), nT,
                s.nrm.ctypes.data_as(dp), s.area.ctypes.data_as(dp),
                s.cen.ctypes.data_as(dp), ctypes.byref(fl),
            )
            if cm:
                s._c_lib = lib
                s._c_mesh = cm
                s.flipped = bool(fl.value)
                return
            if nT > 0: raise MemoryError("not enough memory to build the DFM mesh search tree")

        tri = s.V[s.T]; c = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        s.area = np.linalg.norm(c, axis=1) / 2; s.nrm = c / np.maximum(2 * s.area, 1e-30)[:, None]; s.cen = tri.mean(1)
        s.flipped = False
        ref = s.V.mean(0)  # shift by centroid to avoid cancellation far from origin or sign flip if a sliver face was skipped
        if ((s.cen - ref) * s.nrm * s.area[:, None]).sum() < 0:
            s.nrm = -s.nrm; s.T = s.T[:, [0, 2, 1]]; tri = s.V[s.T]; s.flipped = True  # volume must come out positive
        s._tri_cache = tri

    def __del__(s):
        cm = getattr(s, "_c_mesh", None)
        lib = getattr(s, "_c_lib", None)
        if cm and lib is not None:
            try: lib.dfm_mesh_free(cm)
            except Exception: pass
            s._c_mesh = None

    @property
    def tri(s):
        if s._tri_cache is None:
            s._tri_cache = s.V[s.T]
        return s._tri_cache

    def _face_tris(s):
        """Cached dict {face_idx: 1D int64 array of triangle indices} built in O(nT) via argsort."""
        if s._ft_map is None:
            order = np.argsort(s.FI, kind="stable")
            fi_s = s.FI[order]
            uf, idx = np.unique(fi_s, return_index=True)
            splits = np.split(order, idx[1:]) if len(uf) else []
            s._ft_map = {int(f): arr for f, arr in zip(uf, splits)}
        return s._ft_map

    def inside(s, P):  # points (n, 3) inside the solid: 2 of 3 rays leave through the tessellation at their first hit (OCC's classifier is O(faces) per point: minutes on a faceted mesh_3d part)
        P = np.atleast_2d(np.asarray(P, dtype=np.float64))
        if len(P) == 0: return np.zeros(0, dtype=bool)
        if s._c_mesh:
            Pc, = _rows3(P)
            out = np.empty(len(Pc), dtype=np.uint8)
            s._c_lib.dfm_inside(s._c_mesh, Pc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(Pc), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            return out.astype(bool)
        votes = 0
        for d in ((0.31, 0.53, 0.79), (-0.71, 0.29, 0.64), (0.45, -0.83, 0.33)):
            d = unit(d); _, h = s.ray(P, np.tile(d, (len(P), 1))); votes = votes + ((h >= 0) & (s.nrm[np.maximum(h, 0)] @ d > 0))
        return votes >= 2

    def fcen(s, i):  # area-weighted centroid of face i's triangles (safe fallback if face has no triangles/area)
        ix = s._face_tris().get(int(i))
        if ix is not None and len(ix):
            a_sum = float(s.area[ix].sum())
            if a_sum > 1e-18: return (s.cen[ix] * s.area[ix, None]).sum(0) / a_sum
        return s.V.mean(0)

    def samples(s, n_total=4000):  # random points on every face, area-weighted: (points, outward normals, face index, weight mm2)
        tot_a = float(s.area.sum())
        if tot_a <= 1e-18:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros(0)
        rng = np.random.default_rng(0); sp = math.sqrt(tot_a / n_total); out = [[], [], [], []]
        ft = s._face_tris(); tri = s.tri
        for i in sorted(ft):
            ix = ft[i]; A = s.area[ix]; a_sum = float(A.sum())
            if a_sum <= 1e-18: continue
            n = int(np.clip(round(a_sum / sp ** 2), 3, 1000))
            k = rng.choice(ix, n, p=A / a_sum); r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
            b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
            out[0].append((tri[k] * b[:, :, None]).sum(1)); out[1].append(s.nrm[k]); out[2].append(np.full(n, i, dtype=np.int64)); out[3].append(np.full(n, a_sum / n))
        if not out[0]:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros(0)
        return [np.concatenate(o) for o in out]

    def _bvh(s):  # box tree over the triangles for the NumPy path: level l has 2^l nodes, node k of it holds the pieces at n k / 2^l .. n (k + 1) / 2^l of the order, 2 to 4 per leaf
        tri = P = s.tri; ref = np.arange(len(tri)); h = 12 * math.sqrt(float(s.area.sum()) / len(tri))
        while len(P) < 4 * len(tri):  # a long thin triangle has a box that is mostly empty: it is entered in pieces, each with a box of its own, and a ray is still tested against the whole triangle
            e = np.linalg.norm(P - P[:, [1, 2, 0]], axis=2); j = e.argmax(1); m = e.max(1) > h
            if not m.any(): break
            i = np.arange(len(P)); a, b, c = P[i, j], P[i, (j + 1) % 3], P[i, (j + 2) % 3]; q = (a + b) / 2; P = np.concatenate([P[~m], np.stack([a, q, c], 1)[m], np.stack([q, b, c], 1)[m]]); ref = np.concatenate([ref[~m], ref[m], ref[m]])
        n = len(P); lo, hi, cen = P.min(1), P.max(1), P.mean(1); L = max(0, int(math.log2(max(n, 2) / 2))); o = np.arange(n)
        cut = lambda l: n * np.arange(2 ** l + 1, dtype=np.int64) // 2 ** l
        for l in range(L):  # halve every node along the longest side of the box around its centroids
            b = cut(l); g = np.repeat(np.arange(2 ** l), np.diff(b)); c = cen[o]; ax = np.argmax(np.maximum.reduceat(c, b[:-1]) - np.minimum.reduceat(c, b[:-1]), 1); o = o[np.lexsort((c[np.arange(n), ax[g]], g))]
        b = cut(L); pad = 1e-7 * (1 + float(np.abs(s.V).max())); B = [(np.minimum.reduceat(lo[o], b[:-1]) - pad, np.maximum.reduceat(hi[o], b[:-1]) + pad)]
        for _ in range(L): B.append((np.minimum(B[-1][0][::2], B[-1][0][1::2]), np.maximum(B[-1][1][::2], B[-1][1][1::2])))
        v0 = tri[:, 0]; s._tree = ([np.hstack(x) for x in B[::-1]], b, ref[o], v0, tri[:, 1] - v0, tri[:, 2] - v0)

    def _cast(s, O, D, any_hit):  # NumPy ray cast: (distance in lengths of D or inf, hit triangle or -1); any_hit: a ray stops at the first triangle found, so only whether it hit counts. Same tests and tolerances as dfm_native.c
        dist, hit = np.full(len(O), np.inf), np.full(len(O), -1, dtype=np.int64)
        dlen = np.linalg.norm(D, axis=1); live = np.flatnonzero(dlen > 1e-12)
        if not len(s.T): return dist, hit
        if s._tree is None: s._bvh()
        box, cut, order, v0, e1, e2 = s._tree; last = len(box) - 1; CAP = 6000  # (ray, node) pairs taken at a time: few enough to stay in the processor cache (100,000 take 1.5 times as long)
        Dn = np.where((dlen > 1e-12)[:, None], D / np.maximum(dlen, 1e-12)[:, None], 0.0); z = np.abs(Dn) < 1e-300; iv = np.where(z, 1e300, 1 / np.where(z, 1.0, Dn))  # 1e300: along an axis the ray must start between the two planes
        todo = [(live, np.zeros(len(live), dtype=np.int64), 0)]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            while todo:
                r, k, l = todo.pop()
                if len(r) > CAP: todo += [(r[CAP:], k[CAP:], l), (r[:CAP], k[:CAP], l)]; continue
                if any_hit: m = hit[r] < 0; r, k = r[m], k[m]
                b = box[l][k]; o, i = O[r], iv[r]; t0, t1 = (b[:, :3] - o) * i, (b[:, 3:] - o) * i; a, c = np.minimum(t0, t1), np.maximum(t0, t1)
                near = np.maximum(np.maximum(a[:, 0], a[:, 1]), np.maximum(a[:, 2], 0.0)); far = np.minimum(np.minimum(c[:, 0], c[:, 1]), np.minimum(c[:, 2], dist[r])); m = near <= far; r, k = r[m], k[m]
                if not len(r): continue
                if l < last: todo.append((np.concatenate([r, r]), np.concatenate([2 * k, 2 * k + 1]), l + 1)); continue
                cnt = cut[k + 1] - cut[k]; q = np.repeat(r, cnt); tr = order[np.repeat(cut[k] - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())]
                d, f2, f1 = Dn[q], e2[tr], e1[tr]; p = _cross(d, f2); det = (f1 * p).sum(-1); inv = 1 / det; w = O[q] - v0[tr]; u = (w * p).sum(-1) * inv; g = (np.abs(det) > 1e-12) & (u >= -1e-9) & (u <= 1 + 2e-9)
                q, tr, d, f2, f1, inv, w, u = q[g], tr[g], d[g], f2[g], f1[g], inv[g], w[g], u[g]; qq = _cross(w, f1); v = (d * qq).sum(-1) * inv; t = (f2 * qq).sum(-1) * inv; g = (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-5); q, tr, t = q[g], tr[g], t[g]
                if len(t):  # the nearest triangle of each ray, of equally near ones the first in the mesh
                    x = np.lexsort((tr, t, q)); q, tr, t = q[x], tr[x], t[x]; g = np.r_[True, q[1:] != q[:-1]]; q, tr, t = q[g], tr[g], t[g]
                    g = (t < dist[q]) | ((t == dist[q]) & (tr < hit[q])); dist[q[g]] = t[g]; hit[q[g]] = tr[g]
        m = hit >= 0; dist[m] /= dlen[m]
        return dist, hit

    def ray(s, O, D):  # first hit along each ray (SAH-BVH C11 when available, else a box tree in NumPy): (distance or inf, hit triangle or -1)
        O, D = np.atleast_2d(np.asarray(O, dtype=np.float64)), np.atleast_2d(np.asarray(D, dtype=np.float64))
        if len(O) == 0: return np.zeros(0, float), np.zeros(0, dtype=np.int64)
        if s._c_mesh:
            Oc, Dc = _rows3(O, D)
            dist = np.empty(len(Oc), dtype=np.float64)
            hit = np.empty(len(Oc), dtype=np.int64)
            dp = ctypes.POINTER(ctypes.c_double)
            s._c_lib.dfm_ray_closest(s._c_mesh, Oc.ctypes.data_as(dp), Dc.ctypes.data_as(dp), len(Oc), dist.ctypes.data_as(dp), hit.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
            return dist, hit
        return s._cast(O, D, False)

    def ray_any(s, O, D):  # bool array: True if any triangle is hit along ray (t > 1e-5); stops at the first one
        O, D = np.atleast_2d(np.asarray(O, dtype=np.float64)), np.atleast_2d(np.asarray(D, dtype=np.float64))
        if len(O) == 0: return np.zeros(0, dtype=bool)
        if s._c_mesh:
            Oc, Dc = _rows3(O, D)
            out = np.empty(len(Oc), dtype=np.uint8)
            dp = ctypes.POINTER(ctypes.c_double)
            s._c_lib.dfm_ray_any(s._c_mesh, Oc.ctypes.data_as(dp), Dc.ctypes.data_as(dp), len(Oc), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            return out.astype(bool)
        return s._cast(O, D, True)[1] >= 0

    def cnc_reach(s, p, n, D_arr):  # (len(p), len(D_arr)) bool reachability matrix for CNC setup directions
        if len(p) == 0 or len(D_arr) == 0: return np.zeros((len(p), len(D_arr)), dtype=bool)
        if s._c_mesh:
            pc, nc = _rows3(p, n); dc, = _rows3(D_arr)
            out = np.empty((len(pc), len(dc)), dtype=np.uint8)
            dp = ctypes.POINTER(ctypes.c_double)
            s._c_lib.dfm_cnc_reach(s._c_mesh, pc.ctypes.data_as(dp), nc.ctypes.data_as(dp), len(pc), dc.ctypes.data_as(dp), len(dc), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            return out.astype(bool)
        reach = np.zeros((len(p), len(D_arr)), bool)
        for j, d in enumerate(D_arr):
            ok = np.flatnonzero(n @ d > -1e-3)
            if len(ok):
                blocked = s.ray_any(p[ok] + 0.02 * n[ok], np.tile(d, (len(ok), 1)))
                reach[ok[~blocked], j] = True
        return reach

    def cylinders(s):  # cylindrical faces grouped by (axis line, radius, concave) and split into axially contiguous clusters
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder
        ft = s._face_tris(); groups = []  # tolerance-grouped (no rounding-cliff dict keys)
        for i, f in enumerate(s.faces):
            ix = ft.get(i)
            if ix is None or len(ix) == 0: continue
            sf = BRepAdaptor_Surface(f.wrapped, False)
            if sf.GetType() != GeomAbs_Cylinder: continue
            c = sf.Cylinder(); a = c.Axis(); d = unit(_vec(a.Direction())); o = _vec(a.Location())
            k_sig = next((j for j in range(3) if abs(d[j]) > 1e-3), 0)  # deterministic sign canonicalization (no 45-deg tie flip)
            if d[k_sig] < 0: d = -d
            o = o - (o @ d) * d; rad = s.cen[ix] - o; rad -= (rad @ d)[:, None] * d
            cc = bool(((s.nrm[ix] * rad).sum(1) * s.area[ix]).sum() < 0)  # outward normal points at the axis: concave (hole, fillet)
            pz = s.V[np.unique(s.T[ix])] @ d; r = float(c.Radius())
            item = (float(pz.min()), float(pz.max()), i, d, o, r, cc)
            placed = False
            for gd, go, gr, gcc, items in groups:
                if gcc == cc and abs(r - gr) < 1e-3 and abs(d @ gd) > 1 - 1e-5 and np.linalg.norm(o - go) < 1e-2:
                    items.append(item); placed = True; break
            if not placed: groups.append((d, o, r, cc, [item]))
        out = []; tri = s.tri; dp = ctypes.POINTER(ctypes.c_double)
        for gd, go, gr, gcc, items in groups:
            items.sort(key=lambda x: x[0])
            clusters = []
            for lo, hi, fi, d, o, r, cc in items:
                if clusters and lo <= clusters[-1]["hi"] + 1e-2:
                    cl = clusters[-1]; cl["hi"] = max(cl["hi"], hi); cl["faces"].append(fi)
                else:
                    clusters.append({"d": gd, "o": go, "r": gr, "concave": gcc, "faces": [fi], "lo": lo, "hi": hi})
            e = np.eye(3)[np.argmin(abs(gd))]; u1 = unit(np.cross(gd, e)); u2 = np.cross(gd, u1)
            for g in clusters:
                g["len"] = g["hi"] - g["lo"]
                g["pt"] = g["o"] + g["d"] * (g["hi"] + g["lo"]) / 2
                cix = np.concatenate([ft[fi_] for fi_ in g["faces"]])
                tris = np.ascontiguousarray(tri[cix], dtype=np.float64)
                # True angular coverage at axial slices: avoids summing spans across stacked partial fillets
                if s._c_lib is not None:
                    full = s._c_lib.dfm_cyl_full(
                        tris.ctypes.data_as(dp), len(tris),
                        np.ascontiguousarray(g["o"], dtype=np.float64).ctypes.data_as(dp),
                        np.ascontiguousarray(g["d"], dtype=np.float64).ctypes.data_as(dp),
                        np.ascontiguousarray(u1, dtype=np.float64).ctypes.data_as(dp),
                        np.ascontiguousarray(u2, dtype=np.float64).ctypes.data_as(dp),
                        float(g["lo"]), float(g["hi"]),
                    )
                    if full < 0: raise MemoryError("not enough memory to check the cylinder coverage")
                    g["full"] = bool(full)
                else:
                    tz = tris @ g["d"]; tlo, thi = tz.min(1), tz.max(1)
                    full = False
                    two_pi = 2 * math.pi
                    for frac in (0.5, 0.25, 0.75):
                        zs = g["lo"] + frac * g["len"]
                        sm = (tlo <= zs + 1e-3) & (thi >= zs - 1e-3)
                        if not sm.any(): continue
                        rel = tris[sm] - g["o"]
                        ang = np.sort(np.arctan2(rel @ u2, rel @ u1) % two_pi, axis=1)  # (K, 3)
                        gaps = np.stack([ang[:, 1] - ang[:, 0], ang[:, 2] - ang[:, 1], ang[:, 0] + two_pi - ang[:, 2]], axis=1)
                        rr = np.stack([rel @ u1, rel @ u2], -1); wall = (np.einsum("kvi,kvi->kv", rr, rr) >= 1e-18).all(1)
                        bi = np.argmax(gaps, axis=1); wall &= gaps[np.arange(len(bi)), bi] >= math.pi  # skip caps / triangles that wrap or touch the axis (same rule as dfm_native.c)
                        ang, bi = ang[wall], bi[wall]
                        if not len(bi): continue
                        a0 = ang[np.arange(len(bi)), (bi + 1) % 3]
                        a1 = ang[np.arange(len(bi)), bi]
                        no_wrap = a0 <= a1
                        ivs = list(zip(a0[no_wrap].tolist(), a1[no_wrap].tolist()))
                        if not no_wrap.all():
                            w0, w1 = a0[~no_wrap].tolist(), a1[~no_wrap].tolist()
                            ivs.extend((x, two_pi) for x in w0)
                            ivs.extend((0.0, y) for y in w1)
                        ivs.sort(); merged = []
                        for x0, x1 in ivs:
                            if merged and x0 <= merged[-1][1] + 1e-9: merged[-1] = (merged[-1][0], max(merged[-1][1], x1))  # a gap is never counted as covered
                            else: merged.append((x0, x1))
                        if sum(b - a for a, b in merged) >= two_pi - 0.17: full = True; break
                    g["full"] = full
                # Surface air-side probe point for open_along (avoids axis centerline sitting inside solid walls)
                mc = s.cen[cix]; mid_k = int(np.argmin(np.abs(mc @ g["d"] - (g["hi"] + g["lo"]) / 2)))
                g["surf_pt"] = mc[mid_k] + s.nrm[cix][mid_k] * min(0.05, 0.25 * g["r"])
                out.append(g)
        return out

    def _face_index_map(s):
        if not hasattr(s, "_fmap"):
            from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as FMap
            fm = FMap()
            for f in s.faces: fm.Add(f.wrapped)
            s._fmap = fm
        return s._fmap

    def _edge_face_pairs(s):
        """Cached list of (edge_key_idx, mp, f1_idx, f2_idx, face1, face2) for manifold 2-face edges (avoids slow list(TopTools_ListOfShape) iterator)."""
        if not hasattr(s, "_ef_pairs"):
            from OCP.TopExp import TopExp
            from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EMap
            from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
            mp = EMap(); TopExp.MapShapesAndAncestors_s(s.solid.wrapped, TopAbs_EDGE, TopAbs_FACE, mp)
            fm = s._face_index_map(); pairs = []
            for k in range(1, mp.Extent() + 1):
                fl = mp.FindFromIndex(k)
                if fl.Extent() != 2: continue
                a, b = fl.First(), fl.Last()
                if a.IsSame(b): continue
                i1, i2 = fm.FindIndex(a) - 1, fm.FindIndex(b) - 1
                if i1 >= 0 and i2 >= 0 and i1 != i2:
                    pairs.append((k, i1, i2, a, b))
            s._emap = mp
            s._ef_pairs = pairs
        return s._ef_pairs

    def adj_faces(s):  # set of sorted face-index pairs sharing an edge
        if not hasattr(s, "_adj"):
            s._adj = {(min(i1, i2), max(i1, i2)) for _, i1, i2, _, _ in s._edge_face_pairs()}
        return s._adj

    def edges(s):  # sharp edges between two faces: (concave?, angle deg, midpoint, unit tangent, length, air dir, n1, n2, f1, f2)
        from OCP.TopAbs import TopAbs_REVERSED
        from OCP.TopoDS import TopoDS
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
        from OCP.GCPnts import GCPnts_AbscissaPoint
        from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane, GeomAbs_Cylinder
        from OCP.gp import gp_Pnt, gp_Vec
        from build123d import Face, Vector
        ef_pairs = s._edge_face_pairs(); mp = s._emap
        flip = -1.0 if s.flipped else 1.0; out = []
        surf_info = {}  # face_idx -> ("plane", nrm) | ("cyl", o, ax, sgn) | ("other", sf, tf, sgn)

        def face_normal(fi_idx, xf, edge, um, pt_arr):
            info = surf_info.get(fi_idx)
            if info is None:
                tf = TopoDS.Face(xf)
                sf = BRepAdaptor_Surface(tf, False)
                sgn = (-1.0 if tf.Orientation() == TopAbs_REVERSED else 1.0) * flip
                st = sf.GetType()
                if st == GeomAbs_Plane:
                    pp, du, dv = gp_Pnt(), gp_Vec(), gp_Vec(); sf.D1(0.0, 0.0, pp, du, dv)
                    nv = du.Crossed(dv); mg = nv.Magnitude()
                    info = ("plane", np.array([sgn * nv.X() / mg, sgn * nv.Y() / mg, sgn * nv.Z() / mg])) if mg > 1e-12 else ("other", sf, tf, sgn)
                elif st == GeomAbs_Cylinder:
                    cyl = sf.Cylinder(); ax = cyl.Axis()
                    o_c = _vec(ax.Location()); d_c = unit(_vec(ax.Direction()))
                    pp, du, dv = gp_Pnt(), gp_Vec(), gp_Vec(); sf.D1(0.0, 0.0, pp, du, dv)
                    nv = _vec(du.Crossed(dv)); rad0 = _vec(pp) - o_c; rad0 -= (rad0 @ d_c) * d_c
                    rsgn = sgn if (nv @ rad0) >= 0.0 else -sgn
                    info = ("cyl", o_c, d_c, rsgn)
                else:
                    info = ("other", sf, tf, sgn)
                surf_info[fi_idx] = info
            kind = info[0]
            if kind == "plane":
                return info[1]
            if kind == "cyl":
                o_c, d_c, rsgn = info[1], info[2], info[3]
                rv = pt_arr - o_c; rv -= (rv @ d_c) * d_c
                rn = float(np.linalg.norm(rv))
                if rn > 1e-12: return (rsgn / rn) * rv
            _, sf, tf, sgn = info if kind == "other" else (None, BRepAdaptor_Surface(TopoDS.Face(xf), False), TopoDS.Face(xf), (-1.0 if TopoDS.Face(xf).Orientation() == TopAbs_REVERSED else 1.0) * flip)
            pc = BRep_Tool.CurveOnSurface_s(edge, tf, 0.0, 0.0)
            if pc is not None:
                uv = pc.Value(um)
                pp, du, dv = gp_Pnt(), gp_Vec(), gp_Vec(); sf.D1(uv.X(), uv.Y(), pp, du, dv)
                nv = du.Crossed(dv); mg = nv.Magnitude()
                if mg > 1e-12: return np.array([sgn * nv.X() / mg, sgn * nv.Y() / mg, sgn * nv.Z() / mg])
            return flip * np.array(tuple(Face(tf).normal_at(Vector(pt_arr[0], pt_arr[1], pt_arr[2]))))

        for k, f1, f2, fa, fb in ef_pairs:
            edge = TopoDS.Edge(mp.FindKey(k))
            c = BRepAdaptor_Curve(edge)
            u0, u1 = c.FirstParameter(), c.LastParameter()
            um = 0.5 * (u0 + u1)
            p, v = gp_Pnt(), gp_Vec(); c.D1(um, p, v)
            if v.Magnitude() < 1e-12: continue
            pt = np.array([p.X(), p.Y(), p.Z()])
            n1 = face_normal(f1, fa, edge, um, pt)
            n2 = face_normal(f2, fb, edge, um, pt)
            if np.linalg.norm(n1 - n2) < 0.087: continue  # tangent (within 5 deg): a smooth blend, not an edge
            u = unit(n1 - n2)
            ctype = c.GetType()
            if ctype == GeomAbs_Line:
                ln = abs(u1 - u0)
                tg = unit([v.X(), v.Y(), v.Z()])
            else:
                ln = float(GCPnts_AbscissaPoint.Length_s(c))
                # Detect degree-1 / straight B-spline edges exported from STEP
                qs = np.array([_vec(c.Value(float(uu))) for uu in np.linspace(u0, u1, 5)])
                chord = qs[-1] - qs[0]; clen = float(np.linalg.norm(chord))
                if clen > 1e-4 and abs(clen - ln) < 1e-3 * max(ln, 1.0):
                    cd = chord / clen; dev = np.linalg.norm(np.cross(qs - qs[0], cd), axis=1).max()
                    tg = cd if dev < 1e-4 * max(clen, 1.0) else np.zeros(3)
                else:
                    tg = np.zeros(3)  # curved edge has no single tool axis
            air = unit(n1 + n2)  # safe zero vector on 180-deg fold; points into air otherwise
            out.append([None, math.degrees(math.acos(np.clip(n1 @ n2, -1, 1))), pt, tg, ln, air, n1, n2, f1, f2, u])
        if not out: return []
        pt_arr, u_arr, e = np.array([o[2] for o in out]), np.array([o[10] for o in out]), max(0.02, 2.0 * s.defl)
        AB = s.inside(np.vstack([pt_arr + e * u_arr, pt_arr - e * u_arr]))
        n_out = len(out)
        A, B = AB[:n_out], AB[n_out:]
        return [(bool(a), *o[1:10]) for o, a, b in zip(out, A, B) if a == b]  # a != b: ambiguous at this scale

def V_(rule, value, limit, pt, **kw):
    return {"rule": rule, "value": round(float(value), 3), "limit": round(float(limit), 3), "where": {"point": [round(float(x), 3) for x in pt]},
            "fix": FIX[rule].format(limit=round(float(limit), 3)), **kw}

def wall_check(G, L, S):  # ray straight inward from samples on every face; worst sample per face (filters acute-corner grazing into edge-adjacent faces)
    p, n, fi, w = S
    if len(p) == 0: return []
    wr = G._wall_rays
    if wr is not None and wr[0] == id(p) and wr[1] == len(p):
        t, h = wr[2], wr[3]
    else:
        t, h = G.ray(p - 1e-5 * n, -n)
        G._wall_rays = (id(p), len(p), t, h)
    lim = L["min_wall_mm"] - 1e-3
    thin_idx = np.flatnonzero((h >= 0) & (t < lim))
    if len(thin_idx) == 0: return []
    adj = G.adj_faces()
    # Collect thin hits per face, separating opposite-wall hits from non-parallel edge-adjacent corner grazing
    non_adj = {}
    adj_hits = {}
    for k in thin_idx:
        hk = int(h[k]); f_src = int(fi[k]); f_hit = int(G.FI[hk])
        ndot = float(n[k] @ G.nrm[hk])
        if ndot > 0: continue  # back-face hit artifact
        is_adj_wedge = (min(f_src, f_hit), max(f_src, f_hit)) in adj
        if is_adj_wedge:
            adj_hits.setdefault(f_src, []).append((float(t[k]), p[k] - n[k] * t[k] / 2, float(w[k])))
        else:
            if f_src not in non_adj or t[k] < non_adj[f_src][0]:
                non_adj[f_src] = (float(t[k]), p[k] - n[k] * t[k] / 2)
    out = dict(non_adj)
    for f_src, hits in adj_hits.items():
        if f_src in out: continue
        face_w = float(w[fi == f_src].sum())
        if face_w > 0 and sum(x[2] for x in hits) / face_w >= 0.10:
            best = min(hits, key=lambda x: x[0])
            out[f_src] = (best[0], best[1])
    return [V_("min_wall", v, L["min_wall_mm"], q) for v, q in out.values()]

CHATTER_WALL_MM = 3.0  # the "Thin walls under 3 mm chatter" advisory (ADVISORIES["cnc"]), measured


def chatter_note(G, L, S, V):
    """The thinnest wall that passes the min_wall Hard Rule but is under CHATTER_WALL_MM, as an advisory naming its thickness and place
    (a 0.9 mm web on an 18 mm deep cut read only as the generic "thin walls chatter" line). [] when none, or when a wall already fails."""
    if CHATTER_WALL_MM <= L["min_wall_mm"] or any(v["rule"] == "min_wall" for v in V): return []
    thin = wall_check(G, {**L, "min_wall_mm": CHATTER_WALL_MM}, S)
    if not thin: return []
    w = min(thin, key=lambda v: v["value"])
    return [f"Thin wall: {w['value']:.2f} mm at ({', '.join(format(x, 'g') for x in w['where']['point'])}) passes the {L['min_wall_mm']:g} mm Hard Rule but is under {CHATTER_WALL_MM:g} mm, "
            f"so it will chatter and need light finishing passes ({len(thin)} face(s)). Thicken it to {CHATTER_WALL_MM:g} mm if the part allows."]


def hole_check(G, L, cyl, depth=True):
    out = []
    for g in cyl:
        if not (g["concave"] and g["full"]): continue
        if 2 * g["r"] < L["min_hole_d_mm"] - 1e-3: out.append(V_("min_hole_d", 2 * g["r"], L["min_hole_d_mm"], g["pt"]))
        if depth and L.get("max_hole_depth_ratio") and g["len"] > L["max_hole_depth_ratio"] * 2 * g["r"] + 1e-3:
            out.append(V_("hole_depth", g["len"] / (2 * g["r"]), L["max_hole_depth_ratio"], g["pt"]))
    return out

def check_profile(G, L, adv):
    import shapely
    from shapely.geometry import Polygon
    from scipy.spatial import cKDTree
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve, BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GCPnts import GCPnts_UniformAbscissa
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_SurfaceOfExtrusion
    from OCP.gp import gp_Pnt, gp_Vec
    from build123d import GeomType, Face, Plane
    pl = [i for i, f in enumerate(G.faces) if f.geom_type == GeomType.PLANE]
    # Group co-directional planar faces by total area (handles split plate faces and thick narrow bars)
    plane_groups = []
    for i in pl:
        ni = unit(tuple(G.faces[i].normal_at())); ai = float(G.faces[i].area)
        if np.linalg.norm(ni) < 0.5: continue
        placed = False
        for g in plane_groups:
            if abs(ni @ g[0]) > 0.999: g[1] += ai; placed = True; break
        if not placed: plane_groups.append([ni, ai])
    if not plane_groups: return [V_("flat_stock", 0, 50, G.fcen(0), unit="%")]
    a = max(plane_groups, key=lambda g: g[1])[0]
    pr = G.V @ a; lo, hi = pr.min(), pr.max()
    L.update(limits(L["_brief"], L["_setup"], thickness_mm=round(float(hi - lo), 4)))
    e = np.eye(3)[np.argmin(abs(a))]; U = unit(np.cross(a, e)); W = np.cross(a, U)
    hull = shapely.MultiPoint(np.stack([G.V @ U, G.V @ W], 1)).convex_hull; flat = 200 * hull.area / (2 * hull.area + hull.length * float(hi - lo))  # the blank it is cut from: its two faces against its edges
    if flat < 50: return [V_("flat_stock", flat, 50, G.fcen(0), unit="%")]

    def is_vertical_wall(face):  # analytic surface check: curved extruded walls (e.g. periodic splines) have tilted tessellation chords
        sf = BRepAdaptor_Surface(face.wrapped)
        t = sf.GetType()
        if t == GeomAbs_SurfaceOfExtrusion: return abs(_vec(sf.Direction()) @ a) > 0.9998
        if t == GeomAbs_Cylinder: return abs(_vec(sf.Cylinder().Axis().Direction()) @ a) > 0.9998
        if t == GeomAbs_Plane: return abs(_vec(sf.Plane().Axis().Direction()) @ a) < 0.0175
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face.wrapped)
        dots = []
        for uu in np.linspace(u0, u1, 13):
            for vv in np.linspace(v0, v1, 5):
                p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
                sf.D1(float(uu), float(vv), p, du, dv)
                nv = du.Crossed(dv)
                if nv.Magnitude() > 1e-12: dots.append(abs((_vec(nv) / nv.Magnitude()) @ a))
        return bool(dots) and max(dots) < 0.0175

    out = []
    if hi - lo > L["max_thickness_mm"] + 0.05: out.append(V_("max_thickness", hi - lo, L["max_thickness_mm"], G.fcen(0)))
    milled = []
    ft = G._face_tris()
    for i in sorted(ft):  # through features: plate faces at either level, or walls parallel to the thickness axis
        ix = ft[i]; c = G.nrm[ix] @ a; z = G.V[np.unique(G.T[ix])] @ a
        if np.all(abs(c) > 0.9998) and (np.all(abs(z - lo) < 0.01) or np.all(abs(z - hi) < 0.01)): continue
        if np.all(abs(c) < 0.0175) or is_vertical_wall(G.faces[i]): continue
        dep = float(min(abs(z - lo).max(), abs(z - hi).max()))  # how deep the face reaches from the nearer plate face
        if L["mill_finish"] and (np.all(c > -0.0175) or np.all(c < 0.0175)):
            # Verify ray visibility from the plate side this face points toward (rejects internal undercut roofs)
            sd = a if np.all(c > -0.0175) else -a
            blocked = G.ray_any(G.cen[ix] + 0.02 * G.nrm[ix], np.tile(sd, (len(ix), 1)))
            if np.mean(~blocked) > 0.95:
                milled.append((dep, G.fcen(i))); continue  # seen from one plate side: a CNC-setup feature
        out.append(V_("through_features", dep, 0, G.fcen(i), unit="mm deep from the plate face"))
    if milled:
        d, q = max(milled, key=lambda x: x[0])
        adv.append(f"{len(milled)} faces are not through-cuts (chamfers, steps; up to {d:.3g} mm deep, e.g. at {', '.join(f'{x:.4g}' for x in q)}): "
                   "they are milled from that side of the plate, where the milling rules apply (not checked here).")
    cen = 0.5 * (G._bmin + G._bmax)
    o = cen + a * ((lo + hi) / 2 - cen @ a)
    to3 = lambda q: o + q[0] * U + q[1] * W
    h = 0.1; rings = []  # (2D points, circle radius or None, exterior?, section face index) of the mid-thickness section
    cut = G.solid.intersect(Face.make_rect(4 * G.diag, 4 * G.diag, Plane(origin=tuple(o), x_dir=tuple(U), z_dir=tuple(a))))
    for fidx, f in enumerate(cut.faces()):
        for w, ext in [(f.outer_wire(), True)] + [(w, False) for w in f.inner_wires()]:
            c = BRepAdaptor_CompCurve(w.wrapped); n = max(8, int(math.ceil(w.length / h)))
            ua = GCPnts_UniformAbscissa(c, n + 1, -1.0)
            if not ua.IsDone() or ua.NbPoints() < 4: continue
            q3 = np.array([(x.X(), x.Y(), x.Z()) for x in (c.Value(ua.Parameter(j)) for j in range(1, ua.NbPoints()))])
            q = np.stack([(q3 - o) @ U, (q3 - o) @ W], 1)
            area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
            if (area > 0) != ext: q = q[::-1]  # material on the left: exterior CCW, cutouts CW
            ed = w.edges(); circ = None
            if all(x.geom_type == GeomType.CIRCLE for x in ed) and len({(round(x.radius, 4), tuple(np.round(tuple(x.arc_center), 3))) for x in ed}) == 1: circ = ed[0].radius
            rings.append((q, circ, ext, fidx))
    lim = L["inside_corner_r_mm"]
    for q, circ, ext, _ in rings:
        if circ is not None:
            if not ext and 2 * circ < L["min_hole_d_mm"] - 1e-3: out.append(V_("min_hole_d", 2 * circ, L["min_hole_d_mm"], to3(q.mean(0))))
            continue
        if lim > 0:  # concave corners: circumradius of each point and its neighbours, right turns only + isolated shallow kinks
            p0, p2 = np.roll(q, 1, 0), np.roll(q, -1, 0); d1, d2 = q - p0, p2 - q
            cr = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            dt = d1[:, 0] * d2[:, 0] + d1[:, 1] * d2[:, 1]
            turn = np.arctan2(-cr, dt)  # positive on right (concave) turns
            R = np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1) * np.linalg.norm(p2 - p0, axis=1) / np.maximum(2 * abs(cr), 1e-300)
            kink = (turn > 0.05) & (np.abs(np.roll(turn, 1)) < 0.01) & (np.abs(np.roll(turn, -1)) < 0.01)
            R = np.where(kink, 0.0, R)
            bad = ((cr < 0) & (R < lim - 0.01)) | kink
            st = np.flatnonzero(bad & ~np.roll(bad, 1)) if not bad.all() else [0]
            for k in st:
                run = []
                while bad[k % len(q)] and len(run) < len(q): run.append(k % len(q)); k += 1
                j = run[int(np.argmin(R[run]))]; out.append(V_("inside_corner_r", R[j] if R[j] > 2 * h else 0.0, lim, to3(q[j])))
        if not ext:
            poly = Polygon(q)
            if poly.is_valid and poly.area > 1e-9:
                mic = shapely.maximum_inscribed_circle(poly, 0.002); wd = 2 * shapely.length(mic)
                if wd < L["min_slot_mm"] - 1e-3: out.append(V_("min_slot", wd, L["min_slot_mm"], to3(np.array(mic.coords[0]))))
    trees = [cKDTree(q) for q, _, _, _ in rings]
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if rings[i][3] != rings[j][3]: continue  # only measure webs within the same solid section face (not air gaps between islands)
            d, k = trees[j].query(rings[i][0], distance_upper_bound=L["min_web_mm"] - 1e-3)
            if np.isfinite(d).any():
                m = int(np.argmin(d)); out.append(V_("min_web", d[m], L["min_web_mm"], to3((rings[i][0][m] + rings[j][0][k[m]]) / 2)))
    if L.get("laser_edge_rule") and L.get("laser"):
        if L.get("waterjet") or L.get("mill_finish"):
            adv.append(f"Laser on 7xxx/2xxx aluminium: not on a fatigue-critical edge. Waterjet those edges or mill the laser-cut edge off (>= {L['laser_edge_milloff_mm']} mm).")
        else: out.append(V_("laser_7xxx_2xxx", 0, L["laser_edge_milloff_mm"], G.fcen(pl[0])))
    L["thickness_axis"] = [round(float(x), 6) for x in a]
    return out

def check_cnc(G, L, S, cyl, skip=()):  # skip: face indices turned on a lathe (mill_turn), not milled
    out = wall_check(G, L, S) + hole_check(G, L, cyl)
    p, n, fi, w = S; D = [unit(d) for d in L["setup_dirs"] if np.linalg.norm(d) > 1e-12]
    if not D or len(p) == 0: return out
    D_arr = np.array(D, dtype=np.float64); skip_set = set(skip)
    reach = G.cnc_reach(p, n, D_arr)
    no = ~reach.any(1) & ~np.isin(fi, list(skip_set))
    for i in np.unique(fi[no]):
        m = fi == i; frac = w[m & no].sum() / w[m].sum()
        if frac > 0.02: out.append(V_("reachable", 100 * frac, 0, p[m & no][0], unit="% of the face unreachable"))
    hole_fi = {f_ for c in cyl if c["concave"] and c["full"] for f_ in c["faces"]}  # holes are checked by hole_check (up to 10d), not pocket_depth (6x)
    # Couple reach & verticality on the SAME setup direction j, and measure local pocket depth from bounding face tops
    vert = reach & (np.abs(n @ D_arr.T) < 0.05)
    wl = np.flatnonzero(vert.any(1) & ~np.isin(fi, list(hole_fi | skip_set)))
    if len(wl):
        ft = G._face_tris(); ftop = {}
        for f_i, ix in ft.items():
            ftop[f_i] = (G.V[np.unique(G.T[ix])] @ D_arr.T).max(0)
        g, gh = G.ray(p[wl] + 1e-5 * n[wl], n[wl]); worst = {}
        for k, gk, hk in zip(wl, g, gh):
            if not np.isfinite(gk) or hk < 0: continue
            if float(n[k] @ G.nrm[hk]) > -0.5: continue  # require opposing wall (skip grazing adjacent walls/chamfers)
            f_src, f_hit = int(fi[k]), int(G.FI[hk])
            dep = min(max(0.0, min(float(ftop[f_src][j]), float(ftop[f_hit][j])) - float(p[k] @ D[j])) for j in range(len(D)) if vert[k, j])
            r = dep / gk
            if gk < L["min_slot_mm"] - 1e-3 and gk < worst.get(("min_slot", f_src), (np.inf,))[0]: worst[("min_slot", f_src)] = (gk, L["min_slot_mm"], p[k] + n[k] * gk / 2)
            if r > L["max_pocket_depth_ratio"] and r > worst.get(("pocket_depth", f_src), (0,))[0]: worst[("pocket_depth", f_src)] = (r, L["max_pocket_depth_ratio"], p[k] + n[k] * gk / 2)
        out += [V_(rule, *v) for (rule, _), v in worst.items()]
    lim = lambda h: max(L["inside_corner_r_mm"], L["corner_r_depth_ratio"] * h)
    def open_any(pts, dirs):  # for each point: whether a ray leaves the part along one of its directions. All rays go in one call: one call per edge cost more than the rays
        own = np.repeat(np.arange(len(pts)), [len(d) for d in dirs]); res = np.zeros(len(pts), bool)
        if len(own): res[own[~G.ray_any(np.array(pts)[own], np.concatenate([np.reshape(d, (-1, 3)) for d in dirs]))]] = True
        return res
    def eff_depths(Q):  # Q: [(point, axis, h)]. Effective tool depth of each (h/2 only for an unsplit full-through wall open from both +ax and -ax in D; preserves split-face invariance), or None if blocked both ways
        ends = [[a_ for a_ in (ax, -ax) if any((a_ @ d) > 0.98 for d in D)] for _, ax, _ in Q]
        o = open_any([pt for (pt, _, _), e in zip(Q, ends) for _ in e], [[a_] for e in ends for a_ in e]); k = 0; res = []
        for (_, ax, h), e in zip(Q, ends):
            n_ = int(o[k:k + len(e)].sum()); k += len(e)
            if n_ == 2:
                pz = G.V @ ax
                if h >= float(pz.max() - pz.min()) - 0.1: h = h / 2
            res.append(h if n_ else None)
        return res
    E = []
    for cc, ang, pt, tg, ln, air, n1, n2, f1, f2 in G.edges():
        if not cc or (f1 in skip_set and f2 in skip_set) or np.linalg.norm(tg) < 0.5: continue
        if max(abs(tg @ d) for d in D) <= 0.98: continue
        # Sharp floor-to-wall corner cut cleanly by a flat end mill approaching along a setup d parallel to one face and perp to the other
        E.append((pt, pt + 0.05 * air, tg, ln, [d for d in D if (n1 @ d > 0.98 and abs(n2 @ d) < 0.05) or (n2 @ d > 0.98 and abs(n1 @ d) < 0.05)]))
    E = [e for e, cut in zip(E, open_any([e[1] for e in E], [e[4] for e in E])) if not cut]
    out += [V_("inside_corner_r", 0, lim(eh), e[0]) for e, eh in zip(E, eff_depths([e[1:4] for e in E])) if eh is not None]
    def floor_fillet(c):  # rounded floor-to-wall corner: a bull-nose or ball cutter along a setup d square to the fillet's axis cuts it when d meets the floor square, no spot faces away from d and nothing stands above it
        ix = np.flatnonzero(np.isin(G.FI, c["faces"])); v = c["o"] - G.V[np.unique(G.T[ix])]; v = v - (v @ c["d"])[:, None] * c["d"]; v /= np.linalg.norm(v, axis=1)[:, None]  # outward normals at the corners of the triangles
        for d in D:
            if abs(c["d"] @ d) > 0.05: continue
            up = v @ d
            if up.max() > 0.98 and up.min() > -0.05 and not G.ray_any(G.cen[ix] + min(0.05, 0.25 * c["r"]) * G.nrm[ix], np.tile(d, (len(ix), 1))).any(): return True
        return False
    C = [c for c in cyl if c["concave"] and not c["full"] and not set(c["faces"]).issubset(skip_set) and max(abs(c["d"] @ d) for d in D) > 0.98 and not floor_fillet(c)]
    out += [V_("inside_corner_r", c["r"], lim(eh), c["pt"]) for c, eh in zip(C, eff_depths([(c["surf_pt"], c["d"], c["len"]) for c in C])) if eh is not None and c["r"] < lim(eh) - 1e-3]
    out += curved_walls(G, D, lim, lambda *q: eff_depths([q])[0], skip=skip_set)
    return out

def curved_walls(G, D, lim, eff_depth, skip=()):  # concave corners of extruded non-circular walls (periodic splines of profile_2d cutouts): worst profile curvature radius per face
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_SurfaceOfExtrusion
    from OCP.TopAbs import TopAbs_OUT, TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
    out = []; flip = -1 if G.flipped else 1
    for i, f in enumerate(G.faces):
        if i in skip: continue
        sf = BRepAdaptor_Surface(f.wrapped)
        if sf.GetType() != GeomAbs_SurfaceOfExtrusion: continue
        e = unit(_vec(sf.Direction())); d = next((d for d in D if abs(e @ d) > 0.98), None); m = G.FI == i
        if d is None or not m.any(): continue
        pz = G.V[np.unique(G.T[m])] @ d; h = float(pz.max() - pz.min()); u0, u1, v0, v1 = BRepTools.UVBounds_s(f.wrapped)
        sg = (-1 if f.wrapped.Orientation() == TopAbs_REVERSED else 1) * flip
        fcls = BRepClass_FaceClassifier(); vm = float((v0 + v1) / 2); worst = None
        for uu in np.linspace(u0, u1, 800):
            fcls.Perform(f.wrapped, gp_Pnt2d(float(uu), vm), 1e-4)
            if fcls.State() == TopAbs_OUT: continue  # skip trimmed-away UV regions
            p, du, dv, duu = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec(); sf.D2(float(uu), vm, p, du, dv, duu, gp_Vec(), gp_Vec())
            a, b, nn = _vec(du), _vec(duu), _vec(du.Crossed(dv))
            if np.linalg.norm(nn) < 1e-12 or np.linalg.norm(a) < 1e-12: continue
            kv = np.cross(np.cross(a, b), a) / np.linalg.norm(a) ** 4  # curvature vector of the profile curve: points at its centre
            n_out = sg * nn / np.linalg.norm(nn)
            if n_out @ kv > 1e-9 and (worst is None or 1 / np.linalg.norm(kv) < worst[0]): worst = (1 / np.linalg.norm(kv), _vec(p), n_out)
        if worst:
            eh = eff_depth(worst[1] + 0.05 * worst[2], d, h)
            if eh is not None and worst[0] < lim(eh) - 1e-3: out.append(V_("inside_corner_r", worst[0], lim(eh), worst[1]))
    return out

def revolved(G):  # (turning axis origin, dir, indices of faces that are surfaces of revolution about it, indices that are not), or None without any axis face
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus, GeomAbs_SurfaceOfRevolution
    from build123d import GeomType
    def axis(sf):
        t = sf.GetType(); g = {GeomAbs_Cylinder: sf.Cylinder, GeomAbs_Cone: sf.Cone, GeomAbs_Torus: sf.Torus}.get(t)
        a = g().Axis() if g else sf.AxeOfRevolution() if t == GeomAbs_SurfaceOfRevolution else None
        return (_vec(a.Location()), unit(_vec(a.Direction()))) if a else None
    S_ = [BRepAdaptor_Surface(f.wrapped) for f in G.faces]; ax = [axis(s) for s in S_]
    # Group coaxial axis faces and pick the axis with largest TOTAL area (handles stepped shafts)
    groups = []
    for i, a_i in enumerate(ax):
        if a_i is None or not (G.FI == i).any(): continue
        oi, di = a_i; ai = float(G.faces[i].area)
        placed = False
        for g in groups:
            if abs(di @ g[1]) > 0.9999 and np.linalg.norm(np.cross(oi - g[0], g[1])) < 1e-3:
                g[2] += ai; placed = True; break
        if not placed: groups.append([oi, di, ai])
    if not groups: return None
    o, d, _ = max(groups, key=lambda g: g[2]); good, bad = set(), set()
    online = lambda q: np.linalg.norm(np.cross(q - o, d)) < 1e-3
    def coaxial_outer_wire(face):  # turned end/groove face has a coaxial circular outer arc (rejects off-axis milled pocket/counterbore floors perp to d)
        ow = face.outer_wire()
        if ow is None: return False
        ed = ow.edges()
        return any(e.geom_type == GeomType.CIRCLE and online(np.array(tuple(e.arc_center), float)) for e in ed)
    for i, s in enumerate(S_):
        t = s.GetType()
        if t == GeomAbs_Plane: ok = abs(_vec(s.Plane().Axis().Direction()) @ d) > 0.9999 and coaxial_outer_wire(G.faces[i])
        elif t == GeomAbs_Sphere: ok = online(_vec(s.Sphere().Location()))
        elif ax[i] is not None: ok = abs(ax[i][1] @ d) > 0.9999 and online(ax[i][0])
        else: ok = False
        if (G.FI == i).any(): (good if ok else bad).add(i)
    return o, d, good, bad

def check_turning(G, L, S, cyl):
    out = wall_check(G, L, S) + hole_check(G, L, cyl); r = revolved(G)
    if r is None: return out + [V_("revolution", 1, 0, G.fcen(0))]
    o, d, _, bad = r
    out += [V_("revolution", 1, 0, G.fcen(i)) for i in sorted(bad)]
    L["turning_axis"] = {"origin": [round(float(x), 4) for x in o], "dir": [round(float(x), 6) for x in d]}
    return out

def check_mill_turn(G, L, S, cyl):  # revolved faces are turned (any undercut, no reach test); every other face must be milled from the turning axis, both ways
    r = revolved(G)
    if r is None:
        if "setup_dirs" not in L: L["setup_dirs"] = [list(d) for d in TABLE["cnc_3axis"]["setup_dirs"]]
        return check_cnc(G, L, S, cyl)
    o, d, good, _ = r
    L["turning_axis"] = {"origin": [round(float(x), 4) for x in o], "dir": [round(float(x), 6) for x in d]}
    if "setup_dirs" not in (L["_brief"].get("dfm") or {}): L["setup_dirs"] = [[round(float(x), 6) for x in d], [round(-float(x), 6) for x in d]]
    return check_cnc(G, L, S, cyl, skip=good)

def check_am(G, L, S, cyl):
    out = wall_check(G, L, S) + hole_check(G, L, cyl, depth=False)
    b = unit(L["build_dir"]); lim = L.get("max_overhang_deg")
    if lim is not None and not L.get("supports") and np.linalg.norm(b) > 0.5:
        z = G.V @ b; plate = np.all(abs(G.tri @ b - z.min()) < 1e-3, axis=1)
        ang = np.degrees(np.arcsin(np.clip(-(G.nrm @ b), 0, 1))); bad = (ang > lim + 0.5) & ~plate
        for i in np.unique(G.FI[bad]):
            m = bad & (G.FI == i); area = float(G.area[m].sum())
            if area < 0.05: continue  # ignore micro-sliver tessellation artifacts
            k = np.flatnonzero(m)[np.argmax(ang[m])]
            out.append(V_("overhang", ang[k], lim, G.cen[k], area_mm2=round(area, 2)))
    for cc, ang, pt, _, _, _, _, _, _, _ in G.edges():
        if not cc and 180 - ang < L["knife_edge_deg"]: out.append(V_("knife_edge", 180 - ang, L["knife_edge_deg"], pt, unit="deg"))
    return out

def check_sheet(G, L, S, cyl):
    p, n, fi, w = S
    if len(p) == 0: return [V_("uniform_thickness", 0, 0, G.fcen(0))]
    t, h = G.ray(p - 1e-5 * n, -n)
    ok = np.isfinite(t) & (h >= 0) & (np.einsum("ij,ij->i", n, G.nrm[np.maximum(h, 0)]) < -0.995)  # opposite, parallel face (tol > 0.05 rad mesh deflection)
    if not ok.any(): return [V_("uniform_thickness", 0, 0, G.fcen(0))]
    o = np.argsort(t[ok]); cw = np.cumsum(w[ok][o]); t0 = float(t[ok][o][np.searchsorted(cw, cw[-1] / 2)])  # area-weighted median
    L.update(limits(L["_brief"], L["_setup"], thickness_mm=round(t0, 4))); out = []
    # Flat stock: two different faces one thickness apart, flat or bent about one axis and not closed to a tube, over half of the surface (holes aside). The volume
    # tells a sheet from a bar, whose opposite sides are one thickness apart too: a sheet is t x half its surface, a bar or a cube is not.
    bent = {f: c for c in cyl for f in c["faces"]}; hole = np.isin(fi, [f for f, c in bent.items() if c["concave"] and c["full"]])
    def side(i, j): a, b = bent.get(i), bent.get(j); return i != j and (a is None and b is None or a is not None and b is not None and a["concave"] != b["concave"] and not a["full"] and not b["full"])
    hf = G.FI[h]; sheet = {(i, j): side(i, j) for i, j in set(zip(fi[ok].tolist(), hf[ok].tolist()))}; A = max(float(w[~hole].sum()), 1e-9)
    two = ok & (abs(t - t0) <= max(0.05, 0.05 * t0)); two[two] = [sheet[k] for k in zip(fi[two].tolist(), hf[two].tolist())]
    flat = 100 * min(1.0, float(w[two].sum()) / A, 2 * float(np.einsum("ij,ij->i", G.tri[:, 0], np.cross(G.tri[:, 1], G.tri[:, 2])).sum()) / 6 / (t0 * A))
    if flat < 50: return [V_("flat_stock", flat, 50, G.fcen(0), unit="%")]
    bends = any(c["concave"] and not c["full"] and c["len"] > 1.2 * t0 for c in cyl)
    if not bends and "max_thickness_mm" not in (L["_brief"].get("dfm") or {}): L["max_thickness_mm"] = max_thickness("bend", L["material"] or "", False)
    if t0 > L["max_thickness_mm"] + 0.05: out.append(V_("max_thickness", t0, L["max_thickness_mm"], G.fcen(0)))
    big = G.area.sum() * 0.05
    for i in np.unique(fi):
        m = (fi == i) & ok
        if not m.any() or G.area[G.FI == i].sum() < big: continue
        # Exclude sheet cut-edge faces (planar strips or closed cylindrical rims whose minor extent equals sheet thickness t0)
        fm = G.FI == i; pts = G.V[np.unique(G.T[fm])]
        if len(pts) >= 3:
            nf = unit((G.nrm[fm] * G.area[fm, None]).sum(0))
            tol_t = t0 + max(0.05, 0.05 * t0)
            if np.linalg.norm(nf) > 0.5:
                per, ar = sum(x.length for x in G.faces[i].wires()), float(G.area[fm].sum())
                if 2 * ar / per <= tol_t and per ** 2 > 32 * ar: continue  # the cut edge of a bent sheet: a strip one thickness wide that turns a corner
                e = np.eye(3)[np.argmin(abs(nf))]; u1 = unit(np.cross(nf, e)); u2 = np.cross(nf, u1)
                q2 = np.stack([(pts - pts.mean(0)) @ u1, (pts - pts.mean(0)) @ u2], 1)
                _, _, vt = np.linalg.svd(q2, full_matrices=False)
                if float(np.ptp(q2 @ vt.T, axis=0).min()) <= tol_t: continue
            else:
                q3 = pts - pts.mean(0)
                _, _, vt = np.linalg.svd(q3, full_matrices=False)
                mn = float(np.ptp(q3 @ vt.T, axis=0).min())
                if 0.2 * t0 <= mn <= tol_t: continue
        if abs(np.median(t[m]) - t0) > max(0.02, 0.02 * t0):
            out.append(V_("uniform_thickness", np.median(t[m]), t0, p[m][0]))
    out += hole_check(G, L, cyl, depth=False)
    for c in cyl:
        if c["concave"] and not c["full"] and c["len"] > 1.2 * t0 and c["r"] < L["bend_r_mm"] - 1e-3: out.append(V_("bend_r", c["r"], L["bend_r_mm"], c["pt"]))
    return out

def write_block(txt):
    splice_report(path("report.md"), "dfm", txt)

def _validate_limits(L):
    if "setup_dirs" in L:
        sd = L["setup_dirs"]
        if not isinstance(sd, list) or not sd or any(not isinstance(d, (list, tuple)) or len(d) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in d) or sum(x * x for x in d) < 1e-12 for d in sd):
            raise ValueError("brief.dfm.setup_dirs must be a non-empty list of non-zero [x, y, z] vectors")
    if "build_dir" in L:
        bd = L["build_dir"]
        if not isinstance(bd, (list, tuple)) or len(bd) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in bd) or sum(x * x for x in bd) < 1e-12:
            raise ValueError("brief.dfm.build_dir must be a non-zero [x, y, z] vector")

MACHINABILITY = [  # (material pattern, the CNC machinability note for it): the note names the part's own material
    (r"stainless|\b30[34]l?\b|\b316l?\b|17-4", "Machinability: stainless steel cuts slowly and work-hardens; keep cuts continuous and expect a higher machining cost than carbon steel or aluminium."),
    (r"titan|ti[\s-]?6", "Machinability: titanium cuts slowly and needs rigid setups and sharp tools; expect several times the machining cost of aluminium."),
    (r"inconel|nickel", "Machinability: nickel alloys are among the slowest to machine; expect a high machining cost."),
    (r"alumin|\b[1-7]0[0-9]{2}-t\d|\b(?:2024|5052|5083|6061|6063|6082|7075)\b|\ba356\b|\balsi", "Machinability: aluminium machines fast and cheaply; 6061 and 7075 are the usual stock."),
    (r"brass|bronze|copper|\bc360\b", "Machinability: brass (C360) machines fastest of the common metals; copper is gummy and slower."),
    (r"magnesium", "Machinability: magnesium machines fast but its chips are a fire hazard; the shop needs to handle it."),
    (r"steel|\ba36\b|\b1[01]\d\d\b|\b4[13]\d\d\b", "Machinability: carbon and alloy steel machine at roughly a third of aluminium's speed; free-machining grades (12L14, 1215) cut faster and cost less."),
]
def machinability(mat, name=None):  # the machinability note for the part's material, named in it; the general note, labelled so, when the material is not known
    m = str(mat or "").lower(); lab = str(name or mat or "").strip()
    named = lambda note: note.replace("Machinability:", f"Machinability ({lab}):", 1) if lab else note
    if _plastic(m): return named("Machinability: plastics cut fast but move with heat and clamping; hold tolerances looser than on metal.")
    for pat, note in MACHINABILITY:
        if re.search(pat, m): return named(note)
    return "Machinability (general, material not known): 6061 and free-machining steels are cheap; stainless and titanium are slow."

def check_part(solid, L, brief, setup):  # the one measurement of a built Part: dfm.py's checker for the process (recon calls it on the Part it builds, so the two agree)
    if np is None: raise RuntimeError("numpy is required for the DFM check")
    G = Geo(solid); pk = L["process"]; adv = list(ADVISORIES["cnc" if pk in ("cnc_3axis", "turning", "mill_turn") else "am" if pk.startswith("am_") else pk])
    L["_brief"], L["_setup"] = brief, setup
    sm = (setup or {}).get("material") if isinstance(setup, dict) else None
    mat = f"{sm.get('name', '') if isinstance(sm, dict) else ''} {(brief or {}).get('material', '') if isinstance(brief, dict) else ''}"
    name = next((str(x).strip() for x in ((sm or {}).get("name") if isinstance(sm, dict) else None, (brief or {}).get("material") if isinstance(brief, dict) else None) if x and str(x).strip()), None)
    adv = [machinability(mat, name) if a.startswith("Machinability:") else a for a in adv]
    if pk == "profile_2d":
        V = check_profile(G, L, adv)
    else:
        S, cyl = G.samples(), G.cylinders()
        V = {"cnc_3axis": check_cnc, "turning": check_turning, "mill_turn": check_mill_turn, "sheet_metal": check_sheet}.get(pk, check_am)(G, L, S, cyl)
        if pk == "mill_turn" and "turning_axis" not in L: adv.insert(0, "Nothing on this part is turned: it was checked as a milled part, and 3-axis milling is enough for it.")
        if pk in ("cnc_3axis", "turning", "mill_turn"): adv += chatter_note(G, L, S, V)
    adv.append(NOT_CHECKED["am" if pk.startswith("am_") else pk])
    L.pop("_brief", None); L.pop("_setup", None)
    V, cut, sym = sym_cut(setup or {}, V)
    if cut: adv.append(f"{len(cut)} violation(s) ({', '.join(sorted({v['rule'] for v in cut}))}) lie on a symmetry cut plane of this half model ({', '.join('xyz'[k_] + '=' + format(at_, 'g') for k_, at_ in sym)}); they are not counted, because the mirrored half completes them: check them on the full part. First at {cut[0]['where']['point']}.")
    return V, adv

UNREAD = ("loads", "steps", "mesh")  # what of setup.json this check never sees: main takes them out, so a change of them keeps the last answer
CODE = ("dfm.py", "dfm_native.c", "build_dfm_native.py", "cadload.py", "contract.py", "oskit.py", "pixi.toml")  # every file of the app that an answer comes from (pixi.toml: the app's version)

def _inputs(brief_b, setup, step_b):
    """One hash of all that an answer comes from: the part's files as this run read them, the app's code, the installed packages with their versions, and the native library or its absence. None when one of these cannot be told."""
    here = os.path.dirname(os.path.abspath(__file__)); sha = lambda b: hashlib.sha256(b).hexdigest()
    def of(p):
        with open(p, "rb") as f: return sha(f.read())
    try:
        lib = _load_native()
        packs = sorted(n for d in dict.fromkeys(sys.path) if os.path.isdir(d) for n in os.listdir(d) if n.endswith((".dist-info", ".egg-info")))
        if not any(n.startswith("build123d-") for n in packs): return None
        meta = os.path.join(sys.prefix, "conda-meta"); packs += sorted(n for n in os.listdir(meta) if n.endswith(".json")) if os.path.isdir(meta) else []
        return sha(json.dumps([sha(brief_b), setup, sha(step_b), [of(os.path.join(here, n)) for n in CODE], sys.version, sys.platform, packs, lib and [os.path.basename(lib._name), of(lib._name)]]).encode())
    except (OSError, ValueError, TypeError): return None

def _seal(inputs, D):  # the "key" of dfm.json: its inputs and its own content, so a damaged file does not fit it either
    return hashlib.sha256((inputs + json.dumps(D, indent=1, allow_nan=False)).encode()).hexdigest()

def _last(inputs):
    """What dfm.json says when it is the whole answer to these very inputs, else None."""
    try:
        with open(path("dfm.json"), encoding="utf-8") as f: D = json.load(f)
        return D if inputs and D.pop("key") == _seal(inputs, D) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError): return None

def main():
    global P, np
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # UTF-8 stdout whatever the Windows code page
    import oskit  # ensures conda/pixi DLL directories are on PATH on Windows
    if len(sys.argv) < 2 or not os.path.isdir(sys.argv[1]): print("usage: python dfm.py <part_dir>"); sys.exit(5)
    P = os.path.abspath(sys.argv[1])
    try:
        with open(path("brief.json"), "rb") as f: brief_b = f.read()
        brief = json.loads(brief_b.decode("utf-8"))
    except (OSError, ValueError): die(5, "brief.json missing or not valid JSON")
    try:
        if os.path.exists(path("setup.json")):
            with open(path("setup.json"), encoding="utf-8") as f: setup = json.load(f)
        else: setup = None
    except (OSError, ValueError): die(5, "setup.json unreadable or not valid JSON")
    if isinstance(setup, dict):
        for k in UNREAD: setup.pop(k, None)
    if not os.path.exists(path("cad", "part.step")): die(5, "cad/part.step missing: run the engine first (python engine.py <part_dir> faces)")
    try:
        L = limits(brief, setup)
        _validate_limits(L)
    except (ValueError, TypeError) as ex: die(5, str(ex))
    try:
        with open(path("cad", "part.step"), "rb") as f: step_b = f.read()
    except OSError as ex: die(2, f"dfm check failed: {ex}")
    inputs = _inputs(brief_b, setup, step_b)
    if last := _last(inputs): L, V, adv = last["limits"], last["violations"], last["advisories"]
    else:
        if np is None: import numpy as np
        import cadload; cadload.kernel()
        from build123d import import_step
        try:
            with tempfile.TemporaryDirectory(prefix="dfm-", ignore_cleanup_errors=True) as d:  # the very bytes the key is about: the part's own file may be replaced meanwhile
                with open(os.path.join(d, "part.step"), "wb") as f: f.write(step_b)
                sol = import_step(os.path.join(d, "part.step")).solids()
            if len(sol) != 1: die(5, f"cad/part.step has {len(sol)} solids; DFM checks one Part")
            V, adv = check_part(sol[0], L, brief, setup)
        except SystemExit: raise
        except Exception: die(2, "dfm check failed: " + " | ".join(traceback.format_exc().strip().splitlines()[-4:]))
        if inputs != _inputs(brief_b, setup, step_b): inputs = None  # the app was updated while this ran
    ok = not V
    ov = brief.get("dfm") or {}  # what the report/UI should state: the brief overrides applied, and the defaults behind the keys that drive reach and corner limits
    settings = {"overrides": ov, "set_by_check_dfm": sorted(set(brief.get("dfm_by_check") or []) & set(ov)), "defaults_used": {k: L[k] for k in ("setup_dirs", "inside_corner_r_mm", "corner_r_depth_ratio") if k in L and k not in ov}}
    D = {"process": L["process"], "limits": L, "settings": settings, "pass": ok, "violations": V, "advisories": adv}
    oskit.save(path("dfm.json"), json.dumps({**D, **({"key": _seal(inputs, D)} if inputs else {})}, indent=1, allow_nan=False))
    cnt = {}
    for v in V: cnt[v["rule"]] = cnt.get(v["rule"], 0) + 1
    summ = "clean" if ok else f"{len(V)} Hard Rule violation(s): " + ", ".join(f"{k} x{c}" for k, c in cnt.items())
    head = L["process"] + (f", {L['material']}" if L.get("material") else "") + (f", t {L['thickness_mm']:.4g} mm" if L.get("thickness_mm") else "")
    lines = [f"## DFM ({head}): {summ}"]
    by_chk = set(brief.get("dfm_by_check") or [])  # keys the agent set with check_dfm (build_dir, supports) are not brief overrides
    if ov_b := {k: v for k, v in ov.items() if k not in by_chk}: lines.append("Brief overrides applied: " + ", ".join(f"{k}={json.dumps(v)}" for k, v in ov_b.items()))
    if ov_c := {k: v for k, v in ov.items() if k in by_chk}: lines.append("Set by check_dfm: " + ", ".join(f"{k} {json.dumps(v)}" for k, v in ov_c.items()))
    if V:  # repeated features (a pattern of teeth or pockets) share one row; dfm.json keeps every point
        rows = {}
        for v in V: rows.setdefault((v["rule"], round(v["value"], 3), v["limit"]), []).append(v)  # 3 decimals, as dfm.json and check_dfm (0.098, not 0.1)
        lines += ["", "| Rule | Value | Limit | Count | Where (mm, first) | Fix |", "|---|---|---|---|---|---|"]
        lines += [f"| {r} | {val:g} | {lim:g} | {len(vs)} | {', '.join(f'{x:g}' for x in vs[0]['where']['point'])} | {vs[0]['fix']} |" for (r, val, lim), vs in list(rows.items())[:30]]
        if len(rows) > 30: lines.append(f"\n{len(rows) - 30} more rows in dfm.json.")
    lines += ["", "Advisory Notes (do not block):"] + [f"- {a}" for a in adv]
    write_block("\n".join(lines))
    log(f"{L['process']}: {summ} -> dfm.json")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    try: main()
    except Exception: die(2, "dfm check failed: " + " | ".join(traceback.format_exc().strip().splitlines()[-4:]))  # not 1, which says "checked, violations found"
