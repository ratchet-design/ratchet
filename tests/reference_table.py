"""Builds docs/textbook-cases.md, the table of every textbook case: source, textbook value, CalculiX value, difference.
    pixi run python tests/run_reference.py --json run.json
    pixi run python tests/reference_table.py run.json --build "commit 1234567, Linux"
Several JSON files (a run cut into parts) are read as one run. A case of tests/reference that no file holds, or that did
not pass, stops the script: the page never shows an old or a partial run."""
import argparse, json, sys, time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
REF = APP / "tests" / "reference"
OUT = APP / "docs" / "textbook-cases.md"
# row of the summary: the case types it holds, in this order
GROUPS = (("Static: loads and supports", ("static",)), ("Contact (flat blocks, Hertz)", ("contact",)), ("Friction", ("friction",)), ("Preloaded bolts", ("bolt",)),
          ("Natural frequencies", ("modal",)), ("Frequencies of a preloaded part", ("preloaded-modal",)), ("Buckling", ("buckle", "buckling")), ("Harmonic response", ("harmonic",)),
          ("Random vibration", ("random",)), ("Shock spectrum", ("shock",)), ("Heat, steady and over time", ("thermal", "thermal-transient")), ("Thermal stress", ("thermal-stress",)),
          ("Properties that change with temperature", ("temperature-dependent",)), ("Plasticity", ("plasticity",)), ("Reversing loads with plasticity", ("cyclic",)),
          ("Large deflection", ("large-deflection",)), ("Rubber", ("rubber",)), ("Orthotropic material", ("orthotropic",)), ("Motion over time", ("transient",)),
          ("Thin shells", ("shell",)), ("Tube frames", ("frame",)))


def cell(s): return str(s).replace("|", "/").replace("\n", " ")


def build(runs, build_of, date):
    got = {c["case"]: c for r in runs for c in r["cases"]}
    cases = {d.name: json.loads((d / "case.json").read_text(encoding="utf-8")) for d in sorted(REF.iterdir()) if (d / "case.json").is_file()}
    if bad := [n for n in cases if got.get(n, {}).get("status") != "ok"]: sys.exit(f"no passing result for: {', '.join(bad)}")
    if other := sorted({c["type"] for c in cases.values()} - {t for _, ts in GROUPS for t in ts}): sys.exit(f"add these case types to GROUPS: {', '.join(other)}")
    summary, full, errs = ["| Analysis | Textbook cases | Largest difference |", "|---|---|---|"], [], []
    for title, types in GROUPS:
        names = [n for t in types for n in cases if cases[n]["type"] == t]
        e = [abs(v["error_pct"]) for n in names for v in got[n]["values"] if v["error_pct"] == v["error_pct"]]  # NaN: the textbook value is 0
        errs += e
        summary.append(f"| {title} | {len(names)} | {max(e):.2f} % |")
        full += [f"## {title}", "", "| Case | Value | Textbook | CalculiX | Difference | Source |", "|---|---|---|---|---|---|"]
        for n in names:
            c, src = cases[n], cases[n]["source"]
            ref = cell(src["ref"]) + (f" ([link]({src['url']}))" if src.get("url") else "")
            unit = {e_["name"]: e_.get("unit", "") for e_ in c["expected"]}
            for i, v in enumerate(got[n]["values"]):
                diff = f"{v['error_pct']:+.2f} %" if v["error_pct"] == v["error_pct"] else f"{v['got'] - v['expected']:+.3g}"
                full.append(f"| {f'`{n}`: ' + cell(c['title']) if i == 0 else ''} | {v['name']}{' (' + unit[v['name']] + ')' if unit[v['name']] not in ('', '-') else ''} "
                            f"| {v['expected']:.5g} | {v['got']:.5g} | {diff} | {ref if i == 0 else ''} |")
        full.append("")
    errs.sort()
    head = ["# Textbook cases", "", f"Built by `tests/reference_table.py` on {date} from one run of every case in `tests/reference/` on CalculiX ({build_of}). Do not edit by hand.", "",
            f"**{len(cases)} cases, {sum(len(got[n]['values']) for n in cases)} values, all within tolerance.** Median difference {errs[len(errs) // 2]:.2f} %, 90th percentile {errs[int(len(errs) * 0.9)]:.2f} %, largest {errs[-1]:.2f} %.", "",
            "These are simple shapes with known answers. They show that the program computes them, not that your setup is right. Fatigue and topology optimization have no textbook case.", "",
            "## Largest difference per analysis", ""]
    return "\n".join(head + summary + [""] + full)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="files written by run_reference.py --json")
    ap.add_argument("--build", required=True, help="what ran, for the first line of the page: commit and system")
    ap.add_argument("--date", default=time.strftime("%Y-%m-%d"))
    a = ap.parse_args()
    OUT.write_text(build([json.loads(Path(f).read_text(encoding="utf-8")) for f in a.runs], a.build, a.date), encoding="utf-8", newline="\n")
    print(OUT)
