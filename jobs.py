"""The one place engine runs start: python jobs.py <part_dir> [mode]   (same exit codes as engine.py)
Waits for the engine queue, runs engine.py (or, for a mode in contract.CHAINS, its scripts in order) on the part folder, keeps the last finished
result when a run is refused or fails, and writes the exit code to <part>/.mcp/rc when it ends.
Modes: topology runs topo, recon, engine, dfm, export as one job; size runs size.py; frame runs frame.py (no queue); faces just runs engine.py faces.
Exit codes: 0 passed, 1 finished but a check failed, 2 tool failure, 5 setup refused."""
import contextlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
_WAITS, _WORD = None, {"at": time.time()}  # the loaded engine, and the word this process got, when it waited for one
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[2:] in ([], ["coarse"], ["mesh"]):  # the engine loads while this process does its own imports; it waits there for main_engine's word and ends without a run when this process does. Also for `jobs.py wait` (check.py): the pair is loaded before anybody asks for a run
    try: _WAITS = subprocess.Popen([sys.executable, str(Path(__file__).resolve().with_name("check.py")), "serve"], stdin=subprocess.PIPE)
    except OSError: pass  # main_engine says why
import check, contract, desktop, events, lighten, oskit, picwait, settings, space  # none of them loads numpy: this process is there all the time

HERE = Path(__file__).resolve().parent
STAGE_TIMEOUT_S = contract.RUN_LIMIT_S  # per chain script: the run time limit (RUN_TIME_LIMIT_MIN), so a raised limit holds for topology stages too
POST_SOLVE = ("dfm", "export")  # chain stages after the confirming solve
CHAINS = contract.CHAINS  # the only multi-script runs: a whitelist of script names (<name>.py), never taken from a caller; jobs.py <part_dir> topology
EXTRA = contract.EXTRA_ANALYSES  # the brief's Analyses checkboxes a full solve runs too (contract.py)
STAGE_LABEL = {"topo": "optimising the shape", "recon": "rebuilding the part", "engine": "confirming solve", "dfm": "checking manufacturability", "export": "exporting the files", "frame": "solving the frame", "size": "optimising dimensions"}  # labels of the chain stages
STAGE_PHASE = {"topo": "optimize", "recon": "optimize", "engine": "solve", "dfm": "dfm", "export": "export", "frame": "solve", "size": "optimize"}  # phase of each chain stage
REBUILT = "Material removed, the part rebuilt"  # the History step of a finished topology rebuild
ENGINE_SHARE = 90  # a full solve's engine run takes 0 to ENGINE_SHARE of the job's progress; the ticked extra analyses take the rest


def drop_engine():
    """The engine that waits for its word goes: this job has to wait for another one, and an idle process would only hold memory."""
    global _WAITS
    if _WAITS: _WAITS.stdin.close(); _WAITS.wait(); _WAITS = None


def main_engine(pd, args, env):
    """The engine's run and its exit code: in the process that waits for it, or in a new one."""
    global _WAITS
    p, _WAITS = _WAITS, None
    if p and p.poll() is None:
        try: p.stdin.write((json.dumps({**_WORD, "run": [str(pd), *args], "env": env}) + "\n").encode()); p.stdin.close(); page(); rc = p.wait()
        except OSError: p.wait(); rc = check.NO_WORD
        if rc != check.NO_WORD: return rc  # else it ended before it read the word: a new one says why
    return subprocess.call([sys.executable, str(HERE / "engine.py"), str(pd), *args], env=env)


def page():
    """console/server.py, for the feed and the words of a failure. It takes a moment to load, so a run loads it when the engine is at work."""
    if (d := str(Path(__file__).resolve().parent / "console")) not in sys.path: sys.path.insert(0, d)
    import server
    return server


def wait_for_word():
    """`jobs.py wait`: setup checks go through to the loaded engine, which answers them itself; the word of a run (check.launch) turns this process into that run. It ends when
    the app does (its stdin closes) or its engine dies, so a pair of which one half is gone is never used."""
    on = []; threading.Thread(target=lambda: (_WAITS.wait(), on or os._exit(check.NO_WORD)), daemon=True).start()
    while line := sys.stdin.readline():
        word = json.loads(line)
        if "run" in word:
            on.append(1); print("on", flush=True); check.become(word, __file__); _WORD.update(at=word["at"], out=word["out"]); return
        _WAITS.stdin.write(line.encode()); _WAITS.stdin.flush()
    on.append(1); drop_engine(); os._exit(check.NO_WORD)


def run_stage(cmd, env=None, timeout=None):
    """Runs one chain script (inherits stdout, stderr) and returns its exit code. Past timeout (default STAGE_TIMEOUT_S) it kills the
    script's whole process tree (the script, gmsh, ccx), not just the python child, and raises subprocess.TimeoutExpired."""
    p = subprocess.Popen(cmd, env=env)
    try: return p.wait(timeout=STAGE_TIMEOUT_S if timeout is None else timeout)
    except subprocess.TimeoutExpired:
        oskit.kill_tree(p.pid); p.wait()
        raise


CRASHED = "ended unexpectedly, without a result"


def crashed(rc, stage="engine", mesh=False):
    """Names a crash: the exit code on a line of its own for the log, then an ERROR sentence, so console.fail_cause shows that and not the engine's last line before it. -9 and 137 come from outside, nearly always from the system when the memory is full; the two 0xC0 codes are what Windows calls no memory."""
    why = "The system stopped it, most often because memory was full: close other programs or use larger elements" if rc in (-9, 137, 0xC0000017, 0xC000012D) else "It crashed: check again, with larger elements if it happens twice"
    what = "mesh build" if mesh else "solve" if stage == "engine" else STAGE_LABEL.get(stage, stage)
    print(f"[jobs] {stage} ended with unexpected exit code {rc}\nERROR: the {what} {CRASHED}. {why}", flush=True)


def run_chain(pd, mode, env=None, mark=lambda s: None):
    """Runs the scripts of CHAINS[mode] on pd and stops at the first non-zero exit (that stage's rc: 1 = finished but a check failed, 2 / 5 = no result);
    an exit 1 of the confirming solve or a post-solve stage does not stop DFM and export, and the job returns the first exit 1 and its stage.
    recon's 6 and 7 (refused layout) count as 5, an unexpected code as 2. Returns (rc, stage)."""
    first, stages = None, CHAINS[mode]
    for i, s in enumerate(stages):
        mark(s); print(f"[jobs] stage {s}", flush=True)
        lo, hi = 100 * i // len(stages), 100 * (i + 1) // len(stages)  # this stage's share of the job's progress
        contract.write_progress(pd, lo, f"Step {i + 1} of {len(stages)}: {STAGE_LABEL.get(s, s)}", STAGE_PHASE.get(s, "solve"), i + 1, len(stages))
        senv = dict(os.environ if env is None else env, RATCHET_PROGRESS_SPAN=f"{pd}|{lo},{hi},{i + 1},{len(stages)}") if s == "engine" else env  # the engine reports inside its share; the other stages report their start only
        r = run_stage([sys.executable, str(HERE / f"{s}.py"), str(pd)], env=senv)
        rc = 5 if r in (6, 7) else r if r in (0, 1, 2, 5) else 2
        if r not in (0, 1, 2, 5, 6, 7) and s not in POST_SOLVE: crashed(r, s)
        if rc == 2 and s in POST_SOLVE:  # the confirming solve finished: a DFM or export tool failure (both can be redone: check_dfm, export_part) does not throw the result away
            print(f"[jobs] stage {s} failed (tool failure) after the confirming solve: the optimised part and its results are kept; job ends exit 1", flush=True)
            rc = 1
        # a confirming solve that finished but failed a check (exit 1) still has a rebuilt part and a result, so DFM and export
        # run on it; the job ends with the first stage's exit 1 (that stage names what failed)
        if rc and not (rc == 1 and (s == "engine" or s in POST_SOLVE)): return rc, s
        if rc and first is None: first = (rc, s)
    return first if first else (0, "done")


def mark_stage(pd, s):
    (pd / ".mcp").mkdir(exist_ok=True); (pd / ".mcp" / "stage").write_text(s, encoding="utf-8")


def watch_cancel(pd):
    """A stop asked for by the console (Stop job writes .mcp/cancel; it cannot signal this process): kill this job's whole process tree (jobs.py, the engine, gmsh, ccx), as cancel_job does."""
    f = pd / ".mcp" / "cancel"
    def run():
        while not f.exists(): time.sleep(1)
        print("[jobs] stopped on the Ratchet page (Stop job)", flush=True)
        oskit.kill_tree(os.getpid())
    threading.Thread(target=run, daemon=True).start()


def main(argv):
    pd, args = Path(argv[0]).resolve(), argv[1:]
    if args[:1] == ["faces"]: sys.exit(subprocess.call([sys.executable, str(HERE / "engine.py"), str(pd), *args]))
    stage, started, asked = "engine", time.time(), None
    chained = bool(args[:1]) and args[0] in CHAINS
    try:
        if chained or not args: set_aside(pd, args[0] if args else "")  # the launcher did it already; this run answers for it from here on
        watch_cancel(pd)
        settings.apply()  # the user's cores, memory and time limit, for the engine this job starts
        global STAGE_TIMEOUT_S; STAGE_TIMEOUT_S = contract.RUN_LIMIT_S
        desktop.keep_awake()  # until this process ends
        running = space.run_lock(pd)  # held until this process ends: Free up space leaves the part alone (space.free)
        queue_lock_file = wait_turn(lambda msg, **kw: page().append_log(pd, msg, "queue", **kw), pd) if args[:1] != ["frame"] else None; turn = time.time()  # the open lock file: keep this name bound so the lock stays held until the job ends (it is never read); queued, not running, until the engine queue is free
        contract.write_progress(pd, 0, "Starting the run", "mesh", reset=True)  # a new job starts at 0 (the queue wait does not count)
        keep_static(pd, args)  # before the optimise run overwrites results.json
        (pd / ".mcp" / "result-step.json").unlink(missing_ok=True); contract.ran_setup(pd).parent.mkdir(exist_ok=True); contract.ran_setup(pd).unlink(missing_ok=True); os.environ["RATCHET_STEP"] = str(events.now_at(pd))  # the result carries it (for_step), so no reader has to guess what it was solved for
        if not chained: asked = events._read(pd / "setup.json")  # what this run is about to read
        if chained:
            def mark(s):
                if args[0] == "topology" and s == "engine": events.record(pd, "engine", REBUILT); os.environ["RATCHET_STEP"] = str(events.now_at(pd))  # before its solve, so the result is the new shape's own
                mark_stage(pd, s)
            rc, stage = run_chain(pd, args[0], mark=mark); mark_stage(pd, stage)  # inherits stdout, stderr and the environment
        else:  # inherits stdout and stderr; its progress share is the whole job (or the engine's part of a full solve)
            rc = main_engine(pd, args, dict(os.environ, RATCHET_PICS="later", RATCHET_PROGRESS_SPAN=f"{pd}|0,{ENGINE_SHARE if not args else 100},1,1"))
    except BaseException as e:  # the run never completed: a tool failure
        print(f"[jobs] run failed: {e!r}", flush=True); rc = 2
    console = page()
    if rc not in (0, 1, 2, 5):  # a killed engine (OOM: -9 or 137, a signal) or a code the engine never uses: no result, so a tool failure like exit 2 (run_chain does the same)
        crashed(rc, mesh=args[:1] == ["mesh"]); rc = 2
    if rc == 2 and space.short(pd): print(f"ERROR: {space.FULL}", flush=True)  # whatever the engine said, this is the cause to name
    if rc in (2, 5):  # the feed says the run failed and why
        try: why = console.fail_cause((pd / ".mcp" / "engine.out").read_text(encoding="utf-8", errors="replace"))
        except (OSError, NameError): why = ""
        lead = (contract.refusal(pd) if chained else contract.REFUSED) if rc == 5 else "Run failed"  # "before any solve" only when nothing solved
        console.append_log(pd, f"{lead} (exit {rc}{', stage ' + stage if stage != 'engine' else ''})" + (f": {why}" if why else ""))
    if args[:1] != ["mesh"]:  # a mesh-only run solved nothing: the setup of the last result and its static copy stay as they are
        if chained and rc in (0, 1) and (e := events.record(pd, "engine", f"Result of the {'frame run' if args[0] == 'frame' else 'optimization'}")):  # the search changed the part after it began: its result belongs to that change
            oskit.save(pd / ".mcp" / "result-step.json", json.dumps({"from": int(os.environ.get("RATCHET_STEP") or 0), "to": e["id"]}))
        if args[:1] == ["topology"] and rc in (0, 1) and stage != "topo": lighten.done(pd)
        solved_setup(pd, rc, asked)
        keep_static(pd, args, rc)
    close(pd, rc)
    if not args and rc in (0, 1): import estimate; estimate.record(pd, time.time() - turn)  # what this PC really took, for the next rough estimate
    if not args and rc in (0, 1): extra_analyses(pd, lambda msg: console.append_log(pd, msg))  # a full solve also runs the ticked Analyses, after the main result, which it leaves alone: a stop from here on keeps that result
    if not args and rc in (0, 1) and not console.is_frame(pd) and console.referrals.chosen(pd):  # how it is made is looked at with the check, once the user said how: broken rules of a process nobody chose would fail the part
        contract.write_progress(pd, 99, "Checking how it is made", "dfm"); console.look_dfm(pd, mine=True)
    if rc in (0, 1): contract.write_progress(pd, 100, "Done", "done")  # the last write of a job
    else: contract.write_progress(pd, None, "Run failed", "failed")
    (pd / ".mcp").mkdir(exist_ok=True); oskit.save(pd / ".mcp" / "rc", str(rc))  # the server reads this when the process is gone
    if args[:1] != ["mesh"]: desktop.finished(pd, rc, time.time() - started)  # the system notice
    sys.exit(rc)


def extra_setup(S, name):
    """The solved setup.json as a vibration or buckling run of the same part (its own analyses/<name>/ folder). Static-only parts (steps, probes, criteria,
    fatigue, fdm) are left out. Buckling takes the loads of the one load case when the setup has them in steps; of several it cannot choose one (loads stays empty)."""
    key, n = EXTRA[name]; st = S.get("steps") or []
    d = {k: v for k, v in S.items() if k not in ("analysis", "optimize", "steps", "combinations", "probes", "convergence", "checks", "criteria", "fatigue", "fdm", "modes", "buckle", "loads", "harmonic", "random", "shock", "damping", "nonlinear", "time", "thermal", *(("preload",) if name == "buckle" else ()))}  # convergence and checks name probes, which are left out
    d.update(analysis=name, criteria={}, loads=(S.get("loads") or (st[0].get("loads") or [] if len(st) == 1 else [])) if name == "buckle" else [], **{key: n})
    return d


def extra_analyses(pd, note):
    """Runs each ticked vibration or buckling checkbox (brief.analyses) on the part after a full solve: staged into analyses/<name>/ (the console shows its
    results.json beside the main result), with the setup from extra_setup. A failed extra run is noted and leaves the main result as it is."""
    try:
        ticked = [a for a in dict.fromkeys(json.loads((pd / "brief.json").read_text(encoding="utf-8")).get("analyses") or []) if a in EXTRA]
        for name in EXTRA:  # an unticked extra analysis the console ran is no longer part of the part: its marked folder goes on this solve (one the AI made over MCP has no marker and stays)
            if name not in ticked and (pd / "analyses" / name / contract.EXTRA_MARK).is_file(): shutil.rmtree(pd / "analyses" / name, ignore_errors=True)
        if not ticked: return
        from size import stage, run_engine
        S = json.loads(ran(pd).read_text(encoding="utf-8"))  # the main result's own
        for i, name in enumerate(ticked):
            lo, hi = ENGINE_SHARE + (100 - ENGINE_SHARE) * i // len(ticked), ENGINE_SHARE + (100 - ENGINE_SHARE) * (i + 1) // len(ticked)  # this analysis's share of the job's progress
            d = extra_setup(S, name)
            if name == "buckle" and not d["loads"]:  # an old result of it would be read as this setup's
                if (pd / "analyses" / name / contract.EXTRA_MARK).is_file(): shutil.rmtree(pd / "analyses" / name, ignore_errors=True)
                note(f"Extra analysis buckle not run: buckling takes one load case, and this setup has {len(S.get('steps') or []) or 'no loads and no'} load cases. Check Buckling on its own, with the case that presses the part together most. the main result is unchanged"); continue
            sp = pd / ".mcp" / f"analysis-{name}.json"; sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(d, indent=1), encoding="utf-8")
            fea, was = pd / "analyses" / name / "fea", pd / ".mcp" / "solved-before"; shutil.rmtree(was, ignore_errors=True); was.mkdir()
            if name != "buckle" and (pd / "analyses" / name / contract.EXTRA_MARK).is_file():  # a new limit changes no frequency: the levels solved for them last time go along, and the engine reads them again when they still fit. Nothing else does, so a run that fails shows no old result
                for f in ("coarse", "fine", "solved.json"):
                    with contextlib.suppress(OSError): oskit.patient(os.replace, fea / f, was / f)
            stage(str(pd), str(pd / "analyses" / name), f".mcp/analysis-{name}.json", None)  # setup, brief, cad sources and inputs; not the sizes and the built shape, which a size search makes anew for each try
            for f in ("params.json", "part.step", "props.json", "cad.key"):  # so those of the main check follow; the engine builds the shape again when cad.key no longer fits them
                if (pd / "cad" / f).is_file(): shutil.copy(pd / "cad" / f, pd / "analyses" / name / "cad")
            if (pd / "fea" / "meshcache").is_dir(): shutil.copytree(pd / "fea" / "meshcache", fea / "meshcache")
            fea.mkdir(exist_ok=True); [oskit.patient(os.replace, f, fea / f.name) for f in list(was.iterdir())]; was.rmdir()
            (pd / "analyses" / name / contract.EXTRA_MARK).write_text(f"{name}: run because brief.analyses ticks it\n", encoding="utf-8")  # marks the folder as one jobs.py ran for a ticked checkbox
            contract.write_progress(pd, lo, f"Running the {name} analysis", "extra", i + 1, len(ticked))
            os.environ["RATCHET_PROGRESS_SPAN"] = f"{pd}|{lo},{hi},{i + 1},{len(ticked)}"  # the engine run inherits it (engine.py pops it)
            if name != "buckle": os.environ["RATCHET_REREAD"] = "1"  # and this
            try: rc = run_engine(str(pd / "analyses" / name))
            finally: os.environ.pop("RATCHET_PROGRESS_SPAN", None); os.environ.pop("RATCHET_REREAD", None)
            if rc in (0, 1): note(f"Extra analysis {name} solved: its results are in analyses/{name}/")
            else: note(f"Extra analysis {name} did not solve (exit {rc}): see analyses/{name}/fea/ log; the main result is unchanged")
    except Exception as e: note(f"Extra analyses stopped: {e!r}; the main result is unchanged")


def ran(pd): return f if (f := contract.ran_setup(pd)).is_file() else pd / "setup.json"  # the setup the last run solved


def solved_setup(pd, rc, asked=None):
    """The setup.json the last finished run read (contract.ran_setup) is kept in .mcp/solved-setup.json: the one on disk can have been changed while it ran. A refused or failed run (exit 2 or 5) leaves its own setup.json on disk, so it is put back from that copy:
    get_setup then shows the setup that produced the result, not the refused one. asked: the setup the run was started with; one that was changed since is somebody's newer work and stays."""
    m, S = pd / ".mcp", pd / "setup.json"
    if rc in (0, 1) and (pd / "results.json").is_file() and S.is_file():
        m.mkdir(parents=True, exist_ok=True); oskit.save(m / "solved-setup.json", ran(pd).read_bytes()); oskit.save(m / "solved-faces.json", json.dumps(events.mark(pd)))
    elif rc in (2, 5) and not lighten.back(pd) and asked in (None, events._read(S)): restore_solved(pd)


def setup_mark(pd):
    """What setup.json says now, as a short mark: launch() keeps it in job.json, so a stop knows whether somebody changed the setup during the run."""
    import hashlib
    return hashlib.sha256(json.dumps(events._read(Path(pd) / "setup.json"), sort_keys=True).encode()).hexdigest()[:16]


def untouched(pd):
    """The setup is still the one the AI's run was started with. A job from before this mark counts as untouched."""
    m = (events._read(Path(pd) / ".mcp" / "job.json") or {}).get("setup")
    return m in (None, setup_mark(pd))


def restore_solved(pd):
    """Puts back the setup.json the last finished result came from (.mcp/solved-setup.json), over a refused, failed or stopped run's own setup
    (solved_setup and the console's restore_prev share this). True when it did."""
    src = pd / ".mcp" / "solved-setup.json"
    import facematch
    if not isinstance(S := events._read(src), dict): return False
    faces = events.table_of(pd, events._read(src.with_name("solved-faces.json")), facematch.face_refs(S)) if S != events._read(pd / "setup.json") else None  # it names faces by the numbers of then
    with events.writes(pd, "engine", "The setup of the last finished run, put back", faces=faces): oskit.save(pd / "setup.json", src.read_bytes())
    return True


def keep_static(pd, args, rc=None):
    """The static verdict kept for the Analysis step. Before an optimise run (topology) overwrites results.json, the static result it replaces is
    copied to .mcp/results-static.json (once: a later optimise keeps that same static verdict). A finished run that is not an optimise and wrote
    results.json has a new verdict of its own, so the copy goes. rc None is the start of the run."""
    m, A = pd / ".mcp", pd / ".mcp" / "results-static.json"
    if args[:1] == ["topology"]:
        if rc is None and not A.is_file():
            src = next((f for f in (pd / "results.json", m / "prev" / "results.json") if f.is_file()), None)  # set_aside() moved it
            if src: m.mkdir(parents=True, exist_ok=True); shutil.copy(src, A)
    elif rc in (0, 1) and (pd / "results.json").is_file(): A.unlink(missing_ok=True)


def wait_turn(note=lambda msg, **kw: None, pd=""):
    """Waits for the engine queue (engine.py queue(), the same oskit lock) before the job's first script starts, with the same
    contract.QUEUE_WAIT / QUEUE_TURN lines, so job_status and the console say queued, not running, while another
    part's run holds it (a topology job read "running" for its first seconds). The lock stays held (the open file is
    returned; it is released when this process exits) and ENGINE_LOCK_HELD tells the engine and topo.py, our children, not to wait
    for it again: releasing it here let another part's run slip in, so the queue lines printed twice.
    note(msg, **fields) writes the log line; the queue lines carry ev "queue-wait" / "queue-turn"."""
    lk = oskit.lock_path(); f = oskit.open_lock(lk)
    if not oskit.try_lock(f):
        drop_engine()
        print(f"{contract.QUEUE_MARK} {contract.QUEUE_WAIT_MSG}", flush=True); note(contract.QUEUE_WAIT_MSG, ev="queue-wait")
        oskit.lock_first(f, os.path.realpath(pd) if pd else "")  # the real path, as the console has it (studio._solve compares them)
        print(f"{contract.QUEUE_MARK} {contract.QUEUE_TURN_MSG}", flush=True); note(contract.QUEUE_TURN_MSG, ev="queue-turn")
    try: Path(lk + ".run").write_text(str(time.time()), encoding="utf-8")  # when the run holding the queue started (console.queue_info), as engine.queue() writes it; no part in it
    except OSError: pass
    os.environ["ENGINE_LOCK_HELD"] = "1"
    return f


def aside(pd):
    """The folder that holds the last finished result while a run is going, or None. It counts once its run.json is written, which is the last thing
    set_aside() does and the first thing that goes when the run is over: a cut in the middle of either leaves the live files or the folder whole."""
    d = Path(pd) / ".mcp" / "prev"
    return d if (d / "run.json").is_file() else None


def set_aside(pd, mode=""):
    """Before a run that writes a result (full, or a mode of CHAINS), from the page, over MCP or by hand: the last finished result is copied to .mcp/prev with all that
    shows it, and results.json and pics/ go, so a results.json is always the run's own. keep_prev() puts it back, commit() drops it. Kept as it is when a
    result stands aside already: that one is the last finished one."""
    pd = Path(pd); d = pd / ".mcp" / "prev"; picwait.wait(pd, limit=5, draw=False)  # the last result's pictures, when they are being drawn right now
    with events.locked(pd):
        if not aside(pd):
            shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True, exist_ok=True)
            for f in result_files(pd) + ([pd / "cad" / "params.json"] if mode == "size" else []):  # a size run solves its candidates in the part itself
                if not f.is_file(): continue
                g = d / f.relative_to(pd); g.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, g); oskit.flush(g)
        at = (events._read(d / "run.json") or {}).get("at") or (events.mark(pd) if mode == "size" else None)
        oskit.save(d / "run.json", json.dumps({"mode": mode, "at": at, **oskit.process()}))  # who answers for it: the launcher, then the run itself (main)
        if mode != "topology": lighten.done(pd)
        oskit.patient((pd / "results.json").unlink, True); clear(pd / "pics"); (pd / ".mcp" / "kept-prev").unlink(missing_ok=True)


def result_files(pd):
    return [pd / "results.json", pd / "report.md", *pd.glob("pics/*"), *(f for f in pd.glob("viz/*.json") if f.stem not in ("mesh", "cad")), *pd.glob("viz/*.rlv"), pd / "fea" / "coarse" / "level.json"]


def clear(d):
    """Removes a folder of pictures; one that the page is just reading is tried again for a moment."""
    for _ in range(20):
        shutil.rmtree(d, ignore_errors=True)
        if not d.exists(): return
        time.sleep(0.02)


def commit(pd):
    """The run wrote its own result, which now is the last finished one: on the disk first, then the one set aside goes."""
    with events.locked(pd):
        if not aside(pd): return
        for f in result_files(Path(pd)):
            if f.is_file(): oskit.flush(f)
        drop(pd)


def drop(pd):
    oskit.patient((Path(pd) / ".mcp" / "prev" / "run.json").unlink, True); shutil.rmtree(Path(pd) / ".mcp" / "prev", ignore_errors=True)


def keep_prev(pd):
    """A run that was refused, failed, was stopped or died, or ended with no result of its own: the last finished result is put back whole, with its
    pictures, report and 3D views, so it is never lost and never mixed with the run's; a part whose lighter one did not come out is the part it was again. True
    when there was a result. Nothing happens when none stands aside; cut in the middle, it starts over."""
    pd = Path(pd)
    with events.locked(pd):
        lighten.back(pd); d = aside(pd)
        if not d: return False
        run = json.loads((d / "run.json").read_text(encoding="utf-8")); size = run.get("mode") == "size"
        kept = [f for f in d.rglob("*") if f.is_file() and f.name != "run.json" and f.relative_to(d).parts[0] != ".mcp"]; there = {f.relative_to(d).as_posix() for f in kept}
        with events.writes(pd, "engine", "The dimensions of the last finished result, put back", faces=(run.get("at") or {}).get("faces") if size else None):
            for f in sorted(kept, key=lambda f: f.name == "results.json"):  # results.json last: it is what says that there is a result
                g = pd / f.relative_to(d); g.parent.mkdir(parents=True, exist_ok=True); t = g.with_name(g.name + ".back"); shutil.copy2(f, t); oskit.flush(t); oskit.patient(os.replace, t, g)
            for g in [pd / "results.json", pd / "report.md", *pd.glob("pics/*"), *([pd / "cad" / "params.json"] if size else [])]:  # what the run left of its own
                if g.is_file() and g.relative_to(pd).as_posix() not in there: oskit.patient(g.unlink, True)
        if not any(pd.glob("pics/*")): clear(pd / "pics")
        got = "results.json" in there
        if got: (pd / ".mcp" / "kept-prev").write_text("1", encoding="utf-8")
        drop(pd)
    if got: print("[jobs] this run wrote no result: the previous finished result is kept (job_results shows it)", flush=True)
    return got


def close(pd, rc):
    """The end of a run as far as the result goes: its own stays, or the last finished one is put back. True when it was put back."""
    if rc in (0, 1) and (Path(pd) / "results.json").is_file():
        import views
        try: views.keep_checked(pd)  # for Compare, once a later step has its own result
        except (OSError, ValueError) as ex: print(f"[jobs] this result is not kept for comparing: {ex}", flush=True)
        return commit(pd) or False
    return keep_prev(pd)


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # UTF-8 stdout whatever the Windows code page
    if len(sys.argv) < 2: raise SystemExit(__doc__)
    if sys.argv[1:] == ["wait"]: wait_for_word()
    main(sys.argv[1:])
