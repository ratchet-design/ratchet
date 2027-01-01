"""The units a person reads. Everything stored stays mm, N and MPa; this turns a number into the words of the chosen system.
"mm", "inch" (in, lbf, ksi) and "inch_psi" (in, lbf, psi)."""
import math

import contract

IN, LBF, PSI, LB, BTU = 1 / 25.4, 1 / 4.4482216152605, 145.03773773020923, 2.2046226218487757, 3.4121416331279417
_US = {"len": ("in", IN), "area": ("in²", IN * IN), "vol": ("in³", IN ** 3), "stress": ("ksi", PSI / 1000), "force": ("lbf", LBF), "moment": ("lbf·in", LBF * IN),
       "mass": ("lb", LB), "dens": ("lb/in³", LB * 1000 / IN ** 3), "mod": ("Msi", PSI * 1e-6), "stiff": ("lbf/in", LBF / IN), "grad": ("psi/in", PSI / IN),
       "temp": ("°F", 1.8), "film": ("Btu/h·ft²·°F", BTU * .3048 ** 2 / 1.8), "flux": ("Btu/h·ft²", BTU * .3048 ** 2), "power": ("Btu/h", BTU)}
SYSTEMS = {
    "mm": {"len": ("mm", 1), "area": ("mm²", 1), "vol": ("mm³", 1), "stress": ("MPa", 1), "force": ("N", 1), "moment": ("N·m", 1e-3),
           "mass": ("kg", 1), "dens": ("g/cm³", 1e9), "mod": ("GPa", 1e-3), "stiff": ("N/mm", 1), "grad": ("MPa/mm", 1),
           "temp": ("°C", 1), "film": ("W/m²K", 1), "flux": ("W/m²", 1), "power": ("W", 1)},
    "inch": _US, "inch_psi": {**_US, "stress": ("psi", PSI)}}
SAME = {"freq": "Hz", "accel": "g", "time": "s", "ratio": "", "pct": "%", "speed": "rpm", "text": ""}  # one unit in every system
NAMES = {"mm": "mm, N, MPa", "inch": "in, lbf, ksi", "inch_psi": "in, lbf, psi"}


def unit(kind, system="mm"):
    """(its label, what one stored unit is worth). A temperature also has another zero: `value` knows it."""
    return SYSTEMS[system].get("stress" if kind == "peak" else kind) or (SAME[kind], 1)


def value(v, kind, system="mm"):
    """A stored number in the unit of the system; 0 °C is 32 °F."""
    return v * unit(kind, system)[1] + (32 if kind == "temp" and system != "mm" else 0)


def num(v, digits=4):
    """4 significant figures, thousands with a comma, no exponent between 0.0001 and a billion: 12,340 and 0.02013."""
    v = float(v)
    if not math.isfinite(v): return "–"
    if v == 0: return "0"
    e = math.floor(math.log10(abs(v))); v = round(v, digits - 1 - e)
    if not -5 < e < 9: return f"{v:.{digits - 1}e}"
    s = f"{v:,.{max(0, digits - 1 - e)}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def fig3(v):
    """The digits of a result: three that count, and never less than the whole number: 1,234, 268, 26.8. The page has the same rule (studio/units.js fig3)."""
    v = float(v); return f"{v:,.0f}" if math.isfinite(v) and abs(v) >= 99.95 else num(v, 3)


def factor(v, need=None):
    """A safety factor as the pages write it (contract.shown)."""
    return contract.shown(v, need) if isinstance(v, (int, float)) and math.isfinite(v) else "–"


def show(v, kind, system="mm"):
    """The number alone, for a column whose heading names the unit."""
    if v is None: return "–"
    return (fig3 if kind in ("peak", "freq") else num)(value(v, kind, system))


def say(v, kind, system="mm"):
    """The number with its unit; a light part reads in grams."""
    if kind == "mass" and system == "mm" and v is not None and v < 1: return f"{num(v * 1000)} g"
    s, u = show(v, kind, system), unit(kind, system)[0]
    return s if not u or s == "–" else f"{s}{'' if u == '%' else ' '}{u}"
