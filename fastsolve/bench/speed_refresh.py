"""Times the new solver again on the models of overnight_bench.py. CalculiX is not run: its times are the ones stored in the suite's results.
Per model: a new run on the CPU, and a job in a process that is already open (--serve) and may use the card (own_choice). As a check also the
card forced on every model (open_on_gpu, forced_open_s), which is slower on small ones. All write their results. The median of the repetitions counts. The displacements, temperatures or modes of both are compared with an
older program (--old), whose difference to CalculiX the suite has measured.

  speed_refresh.py --ccx results.json[,results.json] --old fastsolve.exe [--cases a,b] [--reps 3] --out speed_refresh.json
Of several CalculiX times of a model the shortest counts."""
import argparse, json, os, statistics, subprocess, tempfile, time
import psutil
import overnight_bench as ob

MUST = {"modal": ["displacement"], "buckling": ["displacement"], "thermal": ["temperature", "heat_flux"]}


def must(kind, deck):
    return MUST.get(kind, ["displacement", "stress"] + ["temperature"] * ("TEMPERATURE-DISPLACEMENT" in deck))


def quiet(limit=25):  # waits up to 5 s for other programs; the load that was left
    for _ in range(12):
        load = psutil.cpu_percent(0.4)
        if load < limit:
            break
    return load


def folder(top, name, kind, deck, threads):
    d = os.path.join(top, name)
    os.makedirs(d)
    open(os.path.join(d, "job.inp"), "w", newline="\n").write(deck)
    json.dump(dict(format=1, deck="job.inp", result="job.res", must=must(kind, deck), want=["plastic_strain"] * ("PEEQ" in deck), threads=threads), open(os.path.join(d, "job.json"), "w"))
    return d


def ask(p, d):
    t = time.perf_counter()
    p.stdin.write(json.dumps({"dir": d, "job": "job.json"}).encode() + b"\n")
    p.stdin.flush()
    log = []
    while True:
        raw = p.stdout.readline()
        log.append(raw.decode(errors="replace").rstrip())
        if not raw or log[-1].startswith("@done"):
            break
    s = time.perf_counter() - t
    if log[-1] != "@done 0":
        raise RuntimeError(" / ".join(log[-4:])[:400])
    return s


def open_on_gpu(first, kind, deck, threads, reps):
    exe, flags, env = ob.SOLVERS["gpu"]
    out, loads = [], []
    for _ in range(reps):
        with tempfile.TemporaryDirectory(prefix="fs-open-", ignore_cleanup_errors=True) as top:
            a, b = folder(top, "first", first[0], first[1], threads), folder(top, "job", kind, deck, threads)
            p = subprocess.Popen([exe, *flags, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={**os.environ, **env, "OMP_NUM_THREADS": str(threads)})
            try:
                ask(p, a)
                loads.append(quiet())
                out.append(round(ask(p, b), 4))
                p.stdin.close()
                p.wait(20)
            finally:
                p.kill()
    return out, loads


def own_choice(cases, threads, reps):
    """All models in one open process that takes the card or the CPU by its own rule (src/gpu_size.hpp), as a user gets it. It has started the
    card and keeps nothing of a model for the next job (FS_SERVE_NO_WARM). -> name: (times, whether the card took part: from a second, talking process)"""
    exe, flags, env = ob.SOLVERS["gpu_auto"]
    out = {c[0]: [] for c in cases}
    with tempfile.TemporaryDirectory(prefix="fs-open-", ignore_cleanup_errors=True) as top, open(os.path.join(top, "log.txt"), "w+", errors="replace") as log:
        jobs = {c[0]: folder(top, c[0], c[1], c[3](), threads) for c in cases}
        for talk in (False, True):
            more = {"FS_NL_TRACE": "1", "FS_TH_PROF": "1"} if talk else {}
            p = subprocess.Popen([exe, *flags, *["--verbose"] * talk, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log if talk else subprocess.DEVNULL,
                                 env={**os.environ, **env, **more, "FS_SERVE_NO_WARM": "1", "OMP_NUM_THREADS": str(threads)})
            try:
                time.sleep(2.5)   # the card starts
                big = max(jobs, key=lambda n: os.path.getsize(os.path.join(jobs[n], "job.inp")))
                ask(p, jobs[big])
                for name, kind, *_ in cases:
                    if talk:
                        at = log.seek(0, 2)
                        ask(p, jobs[name])
                        log.seek(at)
                        out[name] = (out[name], ob.engaged(kind, log.read())[0])
                        continue
                    quiet()
                    ask(p, jobs[name])   # the first one of a kind loads its programs
                    out[name] = [round(ask(p, jobs[name]), 4) for _ in range(reps)]
                    print(name, out[name], flush=True)
                p.stdin.close()
                p.wait(20)
            finally:
                p.kill()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccx", default=""), ap.add_argument("--old"), ap.add_argument("--cases"), ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8), ap.add_argument("--out", required=True)
    ap.add_argument("--open-only", action="store_true", help="only own_choice again, into the rows of --out")
    a = ap.parse_args()
    if a.open_only:
        d = json.load(open(a.out))
        add_own(d["cases"], a)
        return json.dump(d, open(a.out, "w", newline="\n"), indent=1)
    if a.old:
        ob.SOLVERS["old"] = (a.old, ["--backend", "cpu"], {})
    stored = [{c["name"]: c for c in json.load(open(f, encoding="utf-8"))["cases"]} for f in a.ccx.split(",")]
    env, rows = ob.environment(a.threads, argparse.Namespace(timeout=180)), []
    for _ in range(2):
        ob.run("gpu", "linear", ob.linear(6, 3, 3), a.threads, 60)
    for name, kind, what, build in ob.CASES:
        if a.cases and name not in a.cases.split(","):
            continue
        deck = build()
        _, used, n_el = ob.mesh(deck)
        first = next(c for c in ob.CASES if c[1] == kind and c[0] != name)
        ref = [s[name]["runs"]["ccx"] for s in stored]
        good = [r["wall_s"] for r in ref if r["status"] == "ok"]
        known = next((c for s in stored if (c := s[name]["accuracy"].get("cpu_vs_ccx"))), None) or {}
        row = dict(name=name, category=kind, what=what, dof=len(used) * (1 if kind == "thermal" else 3), nodes=len(used), elements=n_el, ccx_s=min(good) if good else None, ccx_status="ok" if good else ref[0]["status"],
                   cpu_vs_ccx={k: known[k] for k in ("main", "vm_max") if k in known})
        loads, cpu, res = [], [], None
        for _ in range(a.reps):
            loads.append(quiet())
            m, r, _log = ob.run("cpu", kind, deck, a.threads, 180)
            assert m["status"] == "ok", (name, m)
            cpu.append(m["wall_s"])
            res = r
        m, g, log = ob.run("gpu", kind, deck, a.threads, 180, diagnose=True)
        row.update(forced_card=ob.engaged(kind, log)[0], gpu_new_run_s=m["wall_s"])
        try:
            gpu, more = open_on_gpu((first[1], first[3]()), kind, deck, a.threads, a.reps)
            loads += more
        except RuntimeError as e:
            gpu, row["gpu_open_reason"] = [], str(e)
        row.update(cpu_all_s=cpu, forced_open_all_s=gpu, cpu_s=statistics.median(cpu), forced_open_s=statistics.median(gpu) if gpu else None, load_pct=statistics.median(loads), free_mb=psutil.virtual_memory().available >> 20)
        diff = lambda x, y: ob.difference(x, y, used)["main"] if x and y else None
        row["gpu_vs_cpu"] = diff(res, g)
        if a.old:
            row["cpu_vs_old"] = diff(ob.run("old", kind, deck, a.threads, 180)[1], res)
        rows.append(row)
        print({k: v for k, v in row.items() if k not in ("what", "category", "nodes", "elements")}, flush=True)
        json.dump(dict(metadata=env, repetitions=a.reps, cases=rows), open(a.out, "w", newline="\n"), indent=1)
    add_own(rows, a)
    json.dump(dict(metadata=env, repetitions=a.reps, cases=rows), open(a.out, "w", newline="\n"), indent=1)


def add_own(rows, a):
    names = {r["name"] for r in rows}
    own = own_choice([c for c in ob.CASES if c[0] in names], a.threads, a.reps)
    for r in rows:
        r["open_all_s"], r["card"] = own[r["name"]]
        r["open_s"] = statistics.median(r["open_all_s"])


if __name__ == "__main__":
    main()
