"""Checks the known answers themselves, without any FEA solver.
    python tests/reference/refcheck.py            every case
    python tests/reference/refcheck.py <case> ..  some cases
Each <case>/reference.py has formula() (the source's formula or published number) and independent() (our own,
separate calculation). Both must agree within the case's independent_tol_pct, and case.json must carry formula()'s values."""
import importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def cases(): return sorted(d for d in HERE.iterdir() if (d / "case.json").is_file())


def load(d):
    spec = importlib.util.spec_from_file_location("ref_" + d.name.replace("-", "_"), d / "reference.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check(d):
    """[(value name, formula, independent, difference %, ok)] and a list of problems for one case folder."""
    c, m = json.loads((d / "case.json").read_text(encoding="utf-8")), load(d)
    f, g, rows, bad = m.formula(), m.independent(), [], []
    for e in c["expected"]:
        n, v = e["name"], e["value"]
        if n not in f or n not in g: bad.append(f"{n}: missing from formula() or independent()"); continue
        scale = max(abs(f[n]), e.get("scale", 0.0)) or 1.0
        diff = 100 * abs(g[n] - f[n]) / scale
        ok = diff <= e.get("independent_tol_pct", c.get("independent_tol_pct", 1.0))
        rows.append((n, f[n], g[n], diff, ok))
        if not ok: bad.append(f"{n}: formula {f[n]:.6g}, independent {g[n]:.6g} ({diff:.2f}%)")
        if abs(v - f[n]) > 1e-6 * scale + 1e-12: bad.append(f"{n}: case.json says {v:.8g}, formula() gives {f[n]:.8g}")
    return rows, bad


def main(argv):
    ds = [HERE / a for a in argv] if argv else cases()
    n_bad = 0
    for d in ds:
        try: rows, bad = check(d)
        except Exception as ex: rows, bad = [], [f"{type(ex).__name__}: {ex}"]
        worst = max((r[3] for r in rows), default=0.0)
        print(f"{d.name:40s} {len(rows)} values, worst difference {worst:5.2f}%  {'OK' if not bad else 'FAIL'}")
        for b in bad: print("    " + b)
        n_bad += bool(bad)
    print(f"{len(ds)} cases, {n_bad} failed")
    return 1 if n_bad else 0


if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
