"""Classical engineering hand-calculation library for Ratchet.
Consistent units throughout: mm, N, MPa (N/mm^2), tonne/mm^3 (steel 7.85e-9), Hz, cycles.
Pure stdlib except planar_frame (uses numpy). Run directly to self-check: python handcalc.py"""
import inspect
import math

# --- Section properties (bending about axis parallel to b/w; h is depth in the bending plane) ---


def rect(b_mm: float, h_mm: float) -> dict:
    """Rectangular cross-section: area, I, neutral-axis distance c, section modulus Z."""
    _pos(b_mm=b_mm, h_mm=h_mm)
    I = b_mm * h_mm ** 3 / 12.0
    c = h_mm / 2.0
    return {"A_mm2": b_mm * h_mm, "I_mm4": I, "c_mm": c, "Z_mm3": I / c}


def circle(d_mm: float) -> dict:
    """Solid circular cross-section: area, I, polar J, c, Z."""
    _pos(d_mm=d_mm)
    I = math.pi * d_mm ** 4 / 64.0
    c = d_mm / 2.0
    return {"A_mm2": math.pi * d_mm ** 2 / 4.0, "I_mm4": I, "J_mm4": 2.0 * I, "c_mm": c, "Z_mm3": I / c}


def tube(od_mm: float, id_mm: float | None = None, wall_mm: float | None = None) -> dict:
    """Hollow circular tube: give id_mm or wall_mm (not both)."""
    _pos(od_mm=od_mm)
    if (id_mm is None) == (wall_mm is None):
        raise ValueError("tube requires exactly one of id_mm or wall_mm")
    if wall_mm is not None:
        _pos(wall_mm=wall_mm)
        id_mm = od_mm - 2.0 * wall_mm
    if id_mm < 0 or id_mm >= od_mm:
        raise ValueError(f"tube requires 0 <= id_mm < od_mm (got id_mm={id_mm}, od_mm={od_mm})")
    I = math.pi * (od_mm ** 4 - id_mm ** 4) / 64.0
    c = od_mm / 2.0
    return {"od_mm": od_mm, "id_mm": id_mm, "wall_mm": (od_mm - id_mm) / 2.0,
            "A_mm2": math.pi * (od_mm ** 2 - id_mm ** 2) / 4.0, "I_mm4": I, "J_mm4": 2.0 * I, "c_mm": c, "Z_mm3": I / c}


def box_section(w_mm: float, h_mm: float, wall_mm: float) -> dict:
    """Hollow rectangular box tube (bending depth h_mm, width w_mm, uniform wall_mm)."""
    _pos(w_mm=w_mm, h_mm=h_mm, wall_mm=wall_mm)
    if 2.0 * wall_mm >= min(w_mm, h_mm):
        raise ValueError("wall_mm must be less than half the smaller outer dimension")
    wi, hi = w_mm - 2.0 * wall_mm, h_mm - 2.0 * wall_mm
    I = (w_mm * h_mm ** 3 - wi * hi ** 3) / 12.0
    Iz = (h_mm * w_mm ** 3 - hi * wi ** 3) / 12.0
    Am = (w_mm - wall_mm) * (h_mm - wall_mm)
    J = 4.0 * Am * Am * wall_mm / (2.0 * (w_mm + h_mm - 2.0 * wall_mm))
    c = h_mm / 2.0
    return {"A_mm2": w_mm * h_mm - wi * hi, "I_mm4": I, "Iz_mm4": Iz, "J_mm4": J, "c_mm": c, "Z_mm3": I / c}


def i_beam(b_mm: float, h_mm: float, tf_mm: float, tw_mm: float) -> dict:
    """Symmetric I-section: flange width b_mm, total depth h_mm, flange thickness tf_mm, web thickness tw_mm."""
    _pos(b_mm=b_mm, h_mm=h_mm, tf_mm=tf_mm, tw_mm=tw_mm)
    if 2.0 * tf_mm >= h_mm:
        raise ValueError("2 * tf_mm must be less than h_mm")
    if tw_mm >= b_mm:
        raise ValueError("tw_mm must be less than b_mm")
    hw = h_mm - 2.0 * tf_mm
    A = 2.0 * b_mm * tf_mm + tw_mm * hw
    I = (b_mm * h_mm ** 3 - (b_mm - tw_mm) * hw ** 3) / 12.0
    c = h_mm / 2.0
    return {"A_mm2": A, "I_mm4": I, "c_mm": c, "Z_mm3": I / c}


# --- Stress & stress concentrations ---


def bending_stress(M_Nmm: float, I_mm4: float, c_mm: float) -> dict:
    """Extreme-fibre bending stress sigma = M * c / I (MPa)."""
    _pos(I_mm4=I_mm4, c_mm=c_mm)
    return {"sigma_MPa": M_Nmm * c_mm / I_mm4}


def torsion_round(T_Nmm: float, d_mm: float, id_mm: float = 0.0) -> dict:
    """Max shear stress in a solid or hollow round shaft (MPa)."""
    _pos(d_mm=d_mm)
    if id_mm < 0 or id_mm >= d_mm:
        raise ValueError("torsion_round requires 0 <= id_mm < d_mm")
    J = math.pi * (d_mm ** 4 - id_mm ** 4) / 32.0
    return {"tau_MPa": T_Nmm * (d_mm / 2.0) / J, "J_mm4": J}


def von_mises(sx: float = 0.0, sy: float = 0.0, sz: float = 0.0,
              txy: float = 0.0, tyz: float = 0.0, tzx: float = 0.0) -> dict:
    """3D von Mises equivalent stress (MPa)."""
    vm = math.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3.0 * (txy ** 2 + tyz ** 2 + tzx ** 2))
    return {"vm_MPa": vm}


def safety_factor(yield_MPa: float, stress_MPa: float) -> dict:
    """Static safety factor yield_MPa / |stress_MPa|."""
    _pos(yield_MPa=yield_MPa)
    if stress_MPa == 0:
        raise ValueError("stress_MPa must be non-zero")
    return {"sf": yield_MPa / abs(stress_MPa)}


def kt_plate_hole_tension(d_mm: float, W_mm: float) -> dict:
    """Heywood fit for a central hole of diameter d_mm in a plate of width W_mm in tension (Kt on NET section, 0 < d/W < 0.65)."""
    _pos(d_mm=d_mm, W_mm=W_mm)
    r = d_mm / W_mm
    if r >= 0.65:
        raise ValueError(f"Heywood fit valid for 0 < d/W < 0.65 (got d/W = {r:.3f})")
    kt = 3.0 - 3.14 * r + 3.667 * r ** 2 - 1.527 * r ** 3
    return {"Kt": kt, "d_over_W": r, "basis": "net section"}


def kt_shoulder_fillet(r_mm: float, d_mm: float, loading: str = "bending") -> dict:
    """Peterson stepped-bar fillet Kt fit for flat bar of width d_mm meeting a wide body (D/d >= 2) through fillet radius r_mm."""
    _pos(r_mm=r_mm, d_mm=d_mm)
    if loading not in ("bending", "tension"):
        raise ValueError("loading must be 'bending' or 'tension'")
    ratio = r_mm / d_mm
    kt = 1.0 + (0.2 if loading == "bending" else 0.25) * ratio ** -0.6
    note = "" if 0.05 <= ratio <= 0.3 else f"Note: r/d = {ratio:.3f} is outside the 0.05..0.3 Peterson fit band; verify in FEA."
    out = {"Kt": kt, "r_over_d": ratio, "loading": loading, "valid_for": "a flat bar that meets a body at least twice as wide; not a round shaft"}
    if note:
        out["note"] = note
    return out


def kf(kt: float, q: float) -> dict:
    """Fatigue notch factor Kf = 1 + q * (Kt - 1); q in [0, 1] from Peterson's notch-sensitivity curves."""
    if kt < 1.0:
        raise ValueError("kt must be >= 1.0")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    return {"Kf": 1.0 + q * (kt - 1.0)}


# --- Beams ---


def cantilever_point(F_N: float, L_mm: float, E_MPa: float, I_mm4: float, c_mm: float | None = None) -> dict:
    """End-loaded cantilever beam: root bending moment (N mm), tip deflection (mm), and optional root stress (MPa)."""
    _pos(L_mm=L_mm, E_MPa=E_MPa, I_mm4=I_mm4)
    M = F_N * L_mm
    out = {"M_root_Nmm": M, "tip_deflection_mm": F_N * L_mm ** 3 / (3.0 * E_MPa * I_mm4)}
    if c_mm is not None:
        _pos(c_mm=c_mm)
        out["sigma_root_MPa"] = abs(M) * c_mm / I_mm4
    return out


def cantilever_udl(w_N_per_mm: float, L_mm: float, E_MPa: float, I_mm4: float, c_mm: float | None = None) -> dict:
    """Uniformly distributed load w_N_per_mm on a cantilever of length L_mm."""
    _pos(L_mm=L_mm, E_MPa=E_MPa, I_mm4=I_mm4)
    M = w_N_per_mm * L_mm ** 2 / 2.0
    out = {"total_load_N": w_N_per_mm * L_mm, "M_root_Nmm": M, "tip_deflection_mm": w_N_per_mm * L_mm ** 4 / (8.0 * E_MPa * I_mm4)}
    if c_mm is not None:
        _pos(c_mm=c_mm)
        out["sigma_root_MPa"] = abs(M) * c_mm / I_mm4
    return out


def simply_supported_center(F_N: float, L_mm: float, E_MPa: float, I_mm4: float, c_mm: float | None = None) -> dict:
    """Simply supported beam with central point load F_N."""
    _pos(L_mm=L_mm, E_MPa=E_MPa, I_mm4=I_mm4)
    M = F_N * L_mm / 4.0
    out = {"M_max_Nmm": M, "center_deflection_mm": F_N * L_mm ** 3 / (48.0 * E_MPa * I_mm4)}
    if c_mm is not None:
        _pos(c_mm=c_mm)
        out["sigma_max_MPa"] = abs(M) * c_mm / I_mm4
    return out


def fixed_fixed_center(F_N: float, L_mm: float, E_MPa: float, I_mm4: float, c_mm: float | None = None) -> dict:
    """Fixed-fixed beam with central point load F_N."""
    _pos(L_mm=L_mm, E_MPa=E_MPa, I_mm4=I_mm4)
    M = F_N * L_mm / 8.0
    out = {"M_end_Nmm": M, "center_deflection_mm": F_N * L_mm ** 3 / (192.0 * E_MPa * I_mm4)}
    if c_mm is not None:
        _pos(c_mm=c_mm)
        out["sigma_max_MPa"] = abs(M) * c_mm / I_mm4
    return out


# --- Bolted lug / clevis ---


def bolt_lug(F_N: float, d_mm: float, t_mm: float, w_mm: float, e_mm: float,
             yield_MPa: float, shear_ratio: float = 0.577) -> dict:
    """Axial tension check on a bolted lug/ear: bearing, net-section tension (with Kt), and double-plane tear-out shear.
    d_mm = hole diameter, t_mm = lug thickness, w_mm = lug width across hole, e_mm = hole center to free end."""
    _pos(F_N=F_N, d_mm=d_mm, t_mm=t_mm, w_mm=w_mm, e_mm=e_mm, yield_MPa=yield_MPa, shear_ratio=shear_ratio)
    if w_mm <= d_mm:
        raise ValueError("w_mm must be greater than hole diameter d_mm")
    if e_mm <= d_mm / 2.0:
        raise ValueError("e_mm (center to edge) must be greater than d_mm / 2")
    a_br = d_mm * t_mm
    a_net = (w_mm - d_mm) * t_mm
    a_tear = 2.0 * (e_mm - d_mm / 2.0) * t_mm
    sig_br = F_N / a_br
    sig_net = F_N / a_net
    tau_tear = F_N / a_tear
    tau_y = shear_ratio * yield_MPa
    r = d_mm / w_mm
    kt = kt_plate_hole_tension(d_mm, w_mm)["Kt"] if r < 0.65 else None
    sfs = {
        "bearing": yield_MPa / sig_br,
        "net_section_yield": yield_MPa / sig_net,
        "tearout_shear": tau_y / tau_tear,
    }
    gov = min(sfs, key=sfs.get)
    notes = []
    if e_mm / d_mm < 1.5:
        notes.append(f"e/d = {e_mm / d_mm:.2f} < 1.5 (recommended edge distance >= 1.5 d)")
    if w_mm / d_mm < 2.5:
        notes.append(f"w/d = {w_mm / d_mm:.2f} < 2.5 (narrow lug; check stress concentration in FEA)")
    out = {
        "sigma_bearing_MPa": sig_br,
        "sigma_net_MPa": sig_net,
        "tau_tearout_MPa": tau_tear,
        "Kt_net_tension": kt,
        "sigma_peak_elastic_MPa": (kt * sig_net) if kt is not None else None,
        "sf_bearing": sfs["bearing"],
        "sf_net_yield": sfs["net_section_yield"],
        "sf_tearout": sfs["tearout_shear"],
        "sf_min": sfs[gov],
        "governing": gov,
        "e_over_d": e_mm / d_mm,
        "w_over_d": w_mm / d_mm,
    }
    if notes:
        out["notes"] = notes
    return out


# --- Stability & vibration ---


def euler_pcr(E_MPa: float, I_mm4: float, L_mm: float, K: float = 1.0) -> dict:
    """Euler elastic critical buckling load (N). K: 0.5 fixed-fixed, 0.7 fixed-pinned, 1.0 pinned-pinned, 2.0 fixed-free."""
    _pos(E_MPa=E_MPa, I_mm4=I_mm4, L_mm=L_mm, K=K)
    return {"P_cr_N": math.pi ** 2 * E_MPa * I_mm4 / (K * L_mm) ** 2, "K": K}


def euler_johnson(E_MPa: float, yield_MPa: float, A_mm2: float, I_mm4: float, L_mm: float, K: float = 1.0) -> dict:
    """Euler-Johnson column buckling check (handles slender Euler and intermediate Johnson regimes)."""
    _pos(E_MPa=E_MPa, yield_MPa=yield_MPa, A_mm2=A_mm2, I_mm4=I_mm4, L_mm=L_mm, K=K)
    r = math.sqrt(I_mm4 / A_mm2)
    slender = K * L_mm / r
    cc = math.sqrt(2.0 * math.pi ** 2 * E_MPa / yield_MPa)
    p_euler = math.pi ** 2 * E_MPa * I_mm4 / (K * L_mm) ** 2
    if slender >= cc:
        regime = "euler"
        sigma_cr = math.pi ** 2 * E_MPa / slender ** 2
    else:
        regime = "johnson"
        sigma_cr = yield_MPa * (1.0 - (yield_MPa * slender ** 2) / (4.0 * math.pi ** 2 * E_MPa))
    return {
        "regime": regime,
        "P_cr_N": sigma_cr * A_mm2,
        "sigma_cr_MPa": sigma_cr,
        "P_euler_N": p_euler,
        "slenderness_KL_r": slender,
        "transition_Cc": cc,
        "radius_of_gyration_mm": r,
    }


def plate_buckling(E_MPa: float, nu: float, t_mm: float, b_mm: float, k: float = 4.0, yield_MPa: float | None = None) -> dict:
    """Elastic critical buckling stress of a flat rectangular plate of thickness t_mm and loaded width b_mm (Timoshenko/Roark).
    Typical k: 4.0 all edges simply supported (compression), 0.425 one unloaded edge free (flange outstand), 6.97 unloaded edges clamped, 5.34 pure shear."""
    _pos(E_MPa=E_MPa, t_mm=t_mm, b_mm=b_mm, k=k)
    if not 0.0 <= nu < 0.5:
        raise ValueError("nu must be in [0, 0.5)")
    sigma_cr = k * (math.pi ** 2 * E_MPa) / (12.0 * (1.0 - nu ** 2)) * (t_mm / b_mm) ** 2
    out = {"sigma_cr_MPa": sigma_cr, "b_over_t": b_mm / t_mm, "k": k}
    if yield_MPa is not None:
        _pos(yield_MPa=yield_MPa)
        out["sigma_allow_inelastic_cap_MPa"] = min(sigma_cr, yield_MPa)
        out["governing"] = "yielding" if sigma_cr >= yield_MPa else "elastic_buckling"
    return out


def cantilever_f1(E_MPa: float, I_mm4: float, L_mm: float, m_per_len_t_mm: float | None = None,
                  tip_mass_kg: float = 0.0, density_t_mm3: float | None = None, A_mm2: float | None = None) -> dict:
    """First natural frequency (Hz) of a uniform cantilever; Rayleigh estimate with tip_mass_kg > 0.
    Supply either m_per_len_t_mm (tonne/mm) OR both density_t_mm3 (e.g. 7.85e-9 for steel) and A_mm2."""
    _pos(E_MPa=E_MPa, I_mm4=I_mm4, L_mm=L_mm)
    if tip_mass_kg < 0:
        raise ValueError("tip_mass_kg must be >= 0")
    if m_per_len_t_mm is None:
        if density_t_mm3 is None or A_mm2 is None:
            raise ValueError("provide m_per_len_t_mm, or both density_t_mm3 and A_mm2")
        _pos(density_t_mm3=density_t_mm3, A_mm2=A_mm2)
        m_per_len_t_mm = density_t_mm3 * A_mm2
    else:
        _pos(m_per_len_t_mm=m_per_len_t_mm)
    beam_mass_kg = m_per_len_t_mm * L_mm * 1000.0
    if tip_mass_kg:
        k = 3.0 * E_MPa * I_mm4 / L_mm ** 3  # N/mm = tonne / s^2
        m_eff_t = tip_mass_kg * 1e-3 + 0.2357 * m_per_len_t_mm * L_mm
        f1 = math.sqrt(k / m_eff_t) / (2.0 * math.pi)
        method = "rayleigh_tip_mass"
    else:
        f1 = (1.8751 ** 2 / (2.0 * math.pi)) * math.sqrt(E_MPa * I_mm4 / (m_per_len_t_mm * L_mm ** 4))
        method = "euler_bernoulli"
    return {"f1_Hz": f1, "beam_mass_kg": beam_mass_kg, "method": method}


# --- Fatigue (Shigley: Marin factors, Goodman, Basquin, and non-ferrous S-N) ---

_KA = {
    "ground": (1.58, -0.085),
    "machined": (4.51, -0.265),
    "cold-drawn": (4.51, -0.265),
    "hot-rolled": (57.7, -0.718),
    "as-forged": (272.0, -0.995),
}
_KE = {50: 1.0, 90: 0.897, 95: 0.868, 99: 0.814, 99.9: 0.753, 99.99: 0.702}
_KC = {"bending": 1.0, "axial": 0.85, "torsion": 0.59}


def se_prime_MPa(Sut_MPa: float) -> float:
    """Uncorrected rotating-beam endurance limit for steels."""
    _pos(Sut_MPa=Sut_MPa)
    return 0.5 * Sut_MPa if Sut_MPa <= 1400.0 else 700.0


def marin_ka(Sut_MPa: float, surface: str) -> float:
    _pos(Sut_MPa=Sut_MPa)
    if surface not in _KA:
        raise ValueError(f"surface must be one of {', '.join(_KA)}")
    a, b = _KA[surface]
    return min(1.0, a * Sut_MPa ** b)


def marin_kb(d_mm: float, loading: str = "bending") -> float:
    _pos(d_mm=d_mm)
    if loading not in _KC:
        raise ValueError(f"loading must be one of {', '.join(_KC)}")
    if loading == "axial" or d_mm < 2.79:
        return 1.0
    return 1.24 * d_mm ** -0.107 if d_mm <= 51.0 else 1.51 * d_mm ** -0.157


def marin_kc(loading: str = "bending") -> float:
    if loading not in _KC:
        raise ValueError(f"loading must be one of {', '.join(_KC)}")
    return _KC[loading]


def marin_ke(reliability_pct: float = 90) -> float:
    key = int(reliability_pct) if float(reliability_pct).is_integer() else float(reliability_pct)
    if key not in _KE:
        raise ValueError(f"reliability_pct must be one of {', '.join(str(k) for k in _KE)}")
    return _KE[key]


def goodman_n(sa: float, sm: float, Se: float, Sut: float) -> float:
    """Modified Goodman fatigue safety factor (apply Kf to sa and sm first; compressive mean taken as 0)."""
    _pos(Se=Se, Sut=Sut)
    denom = abs(sa) / Se + max(sm, 0.0) / Sut
    if denom <= 0:
        return float("inf")
    return 1.0 / denom


def basquin_life(sa_rev_MPa: float, Sut_MPa: float, Se_MPa: float, f: float = 0.9) -> float:
    """Cycles to failure for fully reversed stress amplitude (1e3..1e6 cycles)."""
    _pos(sa_rev_MPa=sa_rev_MPa, Sut_MPa=Sut_MPa, Se_MPa=Se_MPa, f=f)
    if f * Sut_MPa <= Se_MPa:
        raise ValueError(f"f x Sut ({f * Sut_MPa:.3g} MPa) must be above Se ({Se_MPa:.3g} MPa) for a finite-life line")
    a = (f * Sut_MPa) ** 2 / Se_MPa
    b = -math.log10(f * Sut_MPa / Se_MPa) / 3.0
    return (sa_rev_MPa / a) ** (1.0 / b)


def sn_line_MPa(N: float, S_1e3_MPa: float, S_ref_MPa: float, N_ref: float = 5e8) -> float:
    """Fully reversed fatigue strength at N cycles (1e3 <= N); flat at S_ref beyond N_ref."""
    _pos(N=N, S_1e3_MPa=S_1e3_MPa, S_ref_MPa=S_ref_MPa, N_ref=N_ref)
    _sn_ok(S_1e3_MPa, S_ref_MPa, N_ref)
    if N >= N_ref:
        return S_ref_MPa
    b = math.log10(S_ref_MPa / S_1e3_MPa) / math.log10(N_ref / 1e3)
    return S_1e3_MPa * (max(N, 1e3) / 1e3) ** b


def cycle_from_peak(sigma_max: float, R: float) -> tuple[float, float]:
    """Alternating and mean stress (sa, sm) of a cycle with peak sigma_max and ratio R = min/max."""
    return sigma_max * (1.0 - R) / 2.0, sigma_max * (1.0 + R) / 2.0


def goodman_equivalent_reversed(sa: float, sm: float, Sut: float) -> float:
    """Fully reversed amplitude with the same Goodman damage as (sa, sm); compressive mean taken as 0."""
    _pos(Sut=Sut)
    if sm >= Sut:
        raise ValueError(f"mean stress {sm:.3g} MPa >= Sut {Sut:.3g} MPa (static fracture)")
    return abs(sa) / (1.0 - max(sm, 0.0) / Sut)


def sn_life(sigma_max_MPa: float, R: float, Sut_MPa: float, S_1e3_MPa: float,
            S_ref_MPa: float, N_ref: float = 5e8) -> float:
    """Cycles to failure for peak sigma_max at load ratio R (apply Kf to sigma_max first)."""
    _pos(sigma_max_MPa=sigma_max_MPa, Sut_MPa=Sut_MPa, S_1e3_MPa=S_1e3_MPa, S_ref_MPa=S_ref_MPa, N_ref=N_ref)
    _sn_ok(S_1e3_MPa, S_ref_MPa, N_ref, R)
    sa, sm = cycle_from_peak(sigma_max_MPa, R)
    sar = goodman_equivalent_reversed(sa, sm, Sut_MPa)
    if sar <= S_ref_MPa:
        return N_ref
    b = math.log10(S_ref_MPa / S_1e3_MPa) / math.log10(N_ref / 1e3)
    return 1e3 * (sar / S_1e3_MPa) ** (1.0 / b)


def sn_allowed_peak_MPa(N: float, R: float, Sut_MPa: float, S_1e3_MPa: float,
                        S_ref_MPa: float, N_ref: float = 5e8) -> float:
    """Largest peak stress at load ratio R that survives N cycles (inverse of sn_life)."""
    _pos(Sut_MPa=Sut_MPa)
    _sn_ok(S_1e3_MPa, S_ref_MPa, N_ref, R)
    sar = sn_line_MPa(N, S_1e3_MPa, S_ref_MPa, N_ref)
    k1, k2 = (1.0 - R) / 2.0, max((1.0 + R) / 2.0, 0.0)
    return sar / (k1 + sar * k2 / Sut_MPa)


def steel_fatigue(Sut_MPa: float, surface: str = "machined", d_mm: float = 10.0,
                  sigma_max_MPa: float | None = None, sigma_min_MPa: float | None = None,
                  sa_MPa: float | None = None, sm_MPa: float | None = None,
                  Kt: float = 1.0, q: float = 1.0, loading: str = "bending",
                  reliability_pct: float = 90, kd: float = 1.0, kf_misc: float = 1.0, f: float = 0.9) -> dict:
    """End-to-end Shigley steel fatigue check: Marin endurance limit Se, Kf, modified Goodman SF, and Basquin finite life.
    Supply (sigma_max_MPa, sigma_min_MPa) or (sa_MPa, sm_MPa)."""
    se_p = se_prime_MPa(Sut_MPa)
    ka = marin_ka(Sut_MPa, surface)
    kb = marin_kb(d_mm, loading)
    kc = marin_kc(loading)
    ke = marin_ke(reliability_pct)
    Se = ka * kb * kc * kd * ke * kf_misc * se_p
    Kf = kf(Kt, q)["Kf"]
    out = {"Se_prime_MPa": se_p, "ka": ka, "kb": kb, "kc": kc, "kd": kd, "ke": ke, "Se_MPa": Se, "Kf": Kf}
    if sigma_max_MPa is not None and sigma_min_MPa is not None:
        sa = (sigma_max_MPa - sigma_min_MPa) / 2.0
        sm = (sigma_max_MPa + sigma_min_MPa) / 2.0
    elif sa_MPa is not None:
        sa = sa_MPa
        sm = 0.0 if sm_MPa is None else sm_MPa
    else:
        return out
    sa_eff, sm_eff = Kf * abs(sa), Kf * sm
    n_g = goodman_n(sa_eff, sm_eff, Se, Sut_MPa)
    if sm_eff >= Sut_MPa:  # the mean stress alone breaks the part: no reversed equivalent and no life
        sar, life = None, "static fracture (mean stress >= Sut)"
    else:
        sar = goodman_equivalent_reversed(sa_eff, sm_eff, Sut_MPa)
        life = "infinite (>=1e6)" if sar <= Se else basquin_life(sar, Sut_MPa, Se, f=f)
    out.update({
        "sa_eff_MPa": sa_eff,
        "sm_eff_MPa": sm_eff,
        "goodman_sf": n_g,
        "sigma_ar_MPa": sar,
        "life_cycles": life,
    })
    return out


def sn_fatigue(Sut_MPa: float, S_1e3_MPa: float, S_ref_MPa: float, R: float = 0.0,
               sigma_max_MPa: float | None = None, N_target: float | None = None,
               N_ref: float = 5e8, Kt: float = 1.0, q: float = 1.0) -> dict:
    """Non-ferrous (e.g. aluminium) log-log S-N fatigue check with Goodman mean-stress correction.
    Pass sigma_max_MPa for life_cycles, N_target for allowed_peak_MPa (or both for sf_at_N)."""
    Kf = kf(Kt, q)["Kf"]
    out = {"Kf": Kf, "R": R, "N_ref": N_ref}
    if N_target is not None:
        out["sn_reversed_MPa"] = sn_line_MPa(N_target, S_1e3_MPa, S_ref_MPa, N_ref)
        out["allowed_peak_MPa"] = sn_allowed_peak_MPa(N_target, R, Sut_MPa, S_1e3_MPa, S_ref_MPa, N_ref)
    if sigma_max_MPa is not None:
        sig_eff = Kf * sigma_max_MPa
        out["sigma_eff_peak_MPa"] = sig_eff
        out["life_cycles"] = sn_life(sig_eff, R, Sut_MPa, S_1e3_MPa, S_ref_MPa, N_ref)
        if "allowed_peak_MPa" in out:
            out["sf_at_N_target"] = out["allowed_peak_MPa"] / sig_eff
    return out


# --- Planar 2D frame (direct stiffness, Euler-Bernoulli, 3 DOF/node: u, v, rz) ---


def planar_frame(nodes: list, elements: list, fixed, loads: dict) -> dict:
    """Rigid-jointed 2D frame in consistent units (mm, N, MPa -> u in mm, rz in rad, N in N, M in N mm).
    nodes: [[x, y], ...]; elements: [[i, j, E, A, I], ...]; fixed: [node_idx, ...] or {idx: [fix_u, fix_v, fix_rot]};
    loads: {idx: [Fx, Fy, Mz]}."""
    import oskit  # noqa: F401  # puts pixi's DLL folders on PATH before numpy loads BLAS/LAPACK on Windows
    import numpy as np
    if not nodes or not elements:
        raise ValueError("planar_frame requires non-empty nodes and elements")
    n = 3 * len(nodes)
    K, cache = np.zeros((n, n)), []
    for elem in elements:
        i, j, E, A, I = int(elem[0]), int(elem[1]), float(elem[2]), float(elem[3]), float(elem[4])
        (x1, y1), (x2, y2) = nodes[i], nodes[j]
        L = math.hypot(x2 - x1, y2 - y1)
        if L <= 0:
            raise ValueError(f"zero-length element between nodes {i} and {j}")
        _pos(E=E, A=A, I=I)
        cs, sn = (x2 - x1) / L, (y2 - y1) / L
        a, b, c, d = E * A / L, 12.0 * E * I / L ** 3, 6.0 * E * I / L ** 2, E * I / L
        kl = np.array([
            [a, 0, 0, -a, 0, 0],
            [0, b, c, 0, -b, c],
            [0, c, 4 * d, 0, -c, 2 * d],
            [-a, 0, 0, a, 0, 0],
            [0, -b, -c, 0, b, -c],
            [0, c, 2 * d, 0, -c, 4 * d],
        ])
        T = np.zeros((6, 6))
        T[:3, :3] = T[3:, 3:] = [[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]]
        idx = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
        K[np.ix_(idx, idx)] += T.T @ kl @ T
        cache.append((idx, T, kl))
    if isinstance(fixed, dict):
        fix = {int(k): tuple(bool(x) for x in v) for k, v in fixed.items()}
    else:
        fix = {int(k): (True, True, True) for k in fixed}
    locked = {3 * k + m for k, f in fix.items() for m in range(3) if f[m]}
    free = [q for q in range(n) if q not in locked]
    if not free:
        raise ValueError("all DOFs are fixed")
    F = np.zeros(n)
    for k, vals in loads.items():
        idx_k = int(k)
        fx, fy, mz = float(vals[0]), float(vals[1]), float(vals[2])
        F[3 * idx_k:3 * idx_k + 3] += (fx, fy, mz)
    U = np.zeros(n)
    try:
        U[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    except np.linalg.LinAlgError as ex:
        raise ValueError(f"planar_frame stiffness matrix is singular (mechanism or missing support): {ex}") from None
    end = []
    for idx, T, kl in cache:
        f = kl @ (T @ U[idx])
        end.append([float(f[3]), float(-f[2]), float(f[5])])
    return {
        "u": [[float(x) for x in U[3 * k:3 * k + 3]] for k in range(len(nodes))],
        "end": end,
        "note": "u: [ux, uy, rz] per node; end: [N_tension, M_i, M_j] per element",
    }


# --- Helpers & MCP dispatcher ---


def _sn_ok(S_1e3, S_ref, N_ref, R=None):
    """An S-N line needs S_ref below S_1e3 and N_ref past 1e3 cycles; a load ratio R = min/max must be below 1."""
    if not S_ref < S_1e3:
        raise ValueError(f"S_ref ({S_ref:.3g} MPa) must be below S_1e3 ({S_1e3:.3g} MPa)")
    if not N_ref > 1e3:
        raise ValueError(f"N_ref ({N_ref:.3g}) must be above 1e3 cycles")
    if R is not None and (isinstance(R, bool) or not isinstance(R, (int, float)) or not math.isfinite(R) or R >= 1):
        raise ValueError(f"load ratio R = min/max must be a finite number below 1 (got {R!r})")


def _pos(**kw):
    for k, v in kw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be a positive finite number (got {v!r})")


CALCULATORS = {
    "rect": rect,
    "circle": circle,
    "tube": tube,
    "box_section": box_section,
    "i_beam": i_beam,
    "bending_stress": bending_stress,
    "torsion_round": torsion_round,
    "von_mises": von_mises,
    "safety_factor": safety_factor,
    "kt_plate_hole_tension": kt_plate_hole_tension,
    "kt_shoulder_fillet": kt_shoulder_fillet,
    "kf": kf,
    "cantilever_point": cantilever_point,
    "cantilever_udl": cantilever_udl,
    "simply_supported_center": simply_supported_center,
    "fixed_fixed_center": fixed_fixed_center,
    "bolt_lug": bolt_lug,
    "euler_pcr": euler_pcr,
    "euler_johnson": euler_johnson,
    "plate_buckling": plate_buckling,
    "cantilever_f1": cantilever_f1,
    "steel_fatigue": steel_fatigue,
    "sn_fatigue": sn_fatigue,
    "planar_frame": planar_frame,
}


def catalog() -> dict:
    """Machine- and human-readable index of every calculator, its parameters and one-line summary."""
    items = {}
    for name, fn in CALCULATORS.items():
        sig = inspect.signature(fn)
        req = [p.name for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
        opt = {p.name: p.default for p in sig.parameters.values() if p.default is not inspect.Parameter.empty}
        doc = (fn.__doc__ or "").strip().splitlines()[0]
        items[name] = {"required": req, "optional": opt, "doc": doc}
    return {"units": "mm, N, MPa, tonne/mm3, Hz, cycles", "calculators": items}


def run(calc: str, params: dict | None = None) -> dict:
    """Invoke a named calculator with a dict of keyword parameters; calc='list' returns the catalog."""
    key = (calc or "").strip()
    if not key or key in ("list", "help"):
        return catalog()
    if key not in CALCULATORS:
        raise ValueError(f"unknown calculator {key!r}; call hand_calc('list') for available calculators: {', '.join(CALCULATORS)}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("params must be a JSON object of keyword arguments")
    fn = CALCULATORS[key]
    sig = inspect.signature(fn)
    valid = set(sig.parameters)
    extra = sorted(set(params) - valid)
    if extra:
        raise ValueError(f"{key}: unknown parameter(s) {', '.join(extra)}; expected: {', '.join(sig.parameters)}")
    missing = [p.name for p in sig.parameters.values() if p.default is inspect.Parameter.empty and p.name not in params]
    if missing:
        raise ValueError(f"{key}: missing required parameter(s): {', '.join(missing)}")
    res = fn(**params)
    return {"calc": key, "units": "mm, N, MPa, tonne/mm3, Hz", **res}


def _close(a, b, rel=1e-3):
    return abs(a - b) <= rel * abs(b)


if __name__ == "__main__":
    s = rect(50, 12)
    assert _close(s["I_mm4"], 7200.0)
    assert _close(bending_stress(200_000, s["I_mm4"], s["c_mm"])["sigma_MPa"], 166.667)
    assert _close(cantilever_point(2000, 100, 200_000, s["I_mm4"])["tip_deflection_mm"], 0.46296)
    assert _close(von_mises(sx=100, txy=50)["vm_MPa"], 132.288)
    assert _close(euler_pcr(200_000, 7200, 1000, K=2)["P_cr_N"], 3553.06)
    ej_e = euler_johnson(200_000, 250, 600, 7200, 1000, K=2)
    assert ej_e["regime"] == "euler" and _close(ej_e["P_cr_N"], 3553.06)
    ej_j = euler_johnson(200_000, 250, 600, 7200, 100, K=1)
    assert ej_j["regime"] == "johnson" and ej_j["P_cr_N"] < 250 * 600 and ej_j["P_cr_N"] < ej_j["P_euler_N"]
    pb = plate_buckling(200_000, 0.3, 2.0, 100.0, k=4.0)
    assert _close(pb["sigma_cr_MPa"], 289.22, rel=2e-3)
    assert _close(cantilever_f1(200_000, 7200, 100, density_t_mm3=7.85e-9, A_mm2=600)["f1_Hz"], 978.5, rel=2e-3)
    assert _close(kt_plate_hole_tension(5, 10)["Kt"], 2.1559)
    assert _close(kt_shoulder_fillet(3.175, 4.0, "tension")["Kt"], 1.287164)
    assert _close(kf(2.0, 0.9)["Kf"], 1.9)
    lug = bolt_lug(10_000, d_mm=10, t_mm=8, w_mm=30, e_mm=18, yield_MPa=276)
    assert _close(lug["sigma_bearing_MPa"], 125.0) and _close(lug["sigma_net_MPa"], 62.5) and _close(lug["tau_tearout_MPa"], 48.077)
    sf_st = steel_fatigue(400, surface="machined", d_mm=10, sa_MPa=100, sm_MPa=100)
    assert _close(sf_st["ka"], 0.9217) and sf_st["goodman_sf"] > 1.0
    s1, sref = 0.87 * 572, 159 * marin_ka(572, "machined") * marin_ke(90) * 0.85
    sn = sn_fatigue(572, s1, sref, R=0, sigma_max_MPa=280.9, N_target=3.5e5)
    assert _close(sn["allowed_peak_MPa"], 342.9487) and _close(sn["life_cycles"], 3.3714e6)
    fr = planar_frame([[0, 0], [100, 0]], [[0, 1, 200_000, 600, 7200]], [0], {"1": [0, -2000, 0]})
    assert _close(fr["u"][1][1], -0.46296) and _close(abs(fr["end"][0][1]), 200_000)
    assert "bolt_lug" in run("list")["calculators"]
    print("handcalc self-check OK")
