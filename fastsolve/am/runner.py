"""Run fastsolve.exe on an AM build deck and read back the per-step displacement and von Mises fields."""
from __future__ import annotations

import gc
import json
import os
import queue
import subprocess
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .deck_gen import DeckInfo
from .mesher import AMMesh, GROUP_PART

__all__ = ["AMResult", "FastsolveBatch", "default_threads", "find_fastsolve_exe", "open_batch", "run_fastsolve_am",
           "export_summary_json", "export_vtk", "resolve_write_steps"]

REPO_ROOT = Path(__file__).resolve().parents[2]

# u.bin / vm.bin at or above this size are memory-mapped (read-only) instead of read into RAM: the pages of the
# steps that are touched (as-built / cut-off metrics, a VTK export) are the only ones loaded. Smaller files are read
# whole, so the deck directory is never locked by a map for the usual 1-2 written steps.
MMAP_MIN_BYTES = int(float(os.environ.get("FASTSOLVE_AM_MMAP_MB", "64")) * (1 << 20))


def _load_f8(path):
    """Little-endian float64 file: np.memmap (mode "r") when it is at least MMAP_MIN_BYTES, else in RAM."""
    path = Path(path)
    size = path.stat().st_size
    if size and size >= MMAP_MIN_BYTES:
        return np.memmap(path, dtype="<f8", mode="r", shape=(size // 8,))
    return np.fromfile(path, dtype="<f8")


def _unlink_result(path):
    """Delete an old result file; a map left by an earlier AMResult (Windows locks mapped files) is released by a
    garbage collection first."""
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        gc.collect()
        try:
            path.unlink(missing_ok=True)
        except PermissionError as e:
            raise RuntimeError(f"{path} is still memory-mapped by an earlier AMResult; drop it (del result) "
                               "before solving in the same directory") from e


def default_threads() -> int:
    """Solver threads when none are given: min(8, cpu_count)."""
    return min(8, os.cpu_count() or 4)


def find_fastsolve_exe(exe_path=None) -> Path:
    """Explicit path, then $FASTSOLVE_EXE, then <repo>/fastsolve/build/{fastsolve.exe, Release/fastsolve.exe,
    fastsolve}."""
    cands = []
    if exe_path:
        cands.append(Path(exe_path))
    if os.environ.get("FASTSOLVE_EXE"):
        cands.append(Path(os.environ["FASTSOLVE_EXE"]))
    b = REPO_ROOT / "fastsolve" / "build"
    cands += [b / "fastsolve.exe", b / "Release" / "fastsolve.exe", b / "fastsolve"]
    for c in cands:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError("fastsolve executable not found; tried: " + ", ".join(str(c) for c in cands))


def _end_batch(proc):
    if proc.poll() is None:
        try:
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.stdin.close()
            proc.wait(timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()


class FastsolveBatch:
    """One persistent `fastsolve --batch` process that runs solves back to back (fastsolve --help, --batch).

    A solve of the same deck path whose deck files are unchanged reuses the parsed deck and the tet4 coarse space,
    and the model too when its *INHERENT STRAIN file is unchanged (calibrate: only build.fseig changes between
    evaluations); every solve saves the process start. One job at a time: use one instance per thread. close() (or
    the with block, or garbage collection) ends the process; a job that times out kills it and the next job starts
    a new one.
    """

    def __init__(self, exe_path=None):
        self.exe = find_fastsolve_exe(exe_path)
        self.proc = None
        self.n_jobs = 0
        self._q = None
        self._fin = None

    def _start(self):
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join([str(self.exe.parent), env.get("PATH", "")])
        self.proc = subprocess.Popen([str(self.exe), "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        q = self._q = queue.Queue()

        def pump(f):
            for line in f:
                q.put(line)
            q.put(None)

        threading.Thread(target=pump, args=(self.proc.stdout,), daemon=True).start()
        self._fin = weakref.finalize(self, _end_batch, self.proc)

    def run(self, args, cwd, timeout=None):
        """Run one job (fastsolve arguments after the program name) in folder cwd: (exit code, its output)."""
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        line = "\t".join(["--cwd", str(cwd), *[str(a) for a in args]])
        if "\n" in line or "\r" in line:
            raise ValueError("fastsolve --batch: an argument holds a line break")
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        self.n_jobs += 1
        out = []
        t_end = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                got = self._q.get(timeout=None if t_end is None else max(0.0, t_end - time.monotonic()))
            except queue.Empty:
                self.close()
                raise subprocess.TimeoutExpired([str(self.exe), "--batch", *map(str, args)], timeout,
                                                "".join(out)) from None
            if got is None:
                rc = self.proc.wait()
                self.proc = None
                return (rc if rc else -1), "".join(out) + "\nfastsolve --batch ended\n"
            if got.startswith("@@FSBATCH rc="):
                return int(got.split()[1].split("=")[1]), "".join(out)
            out.append(got)

    def close(self):
        if self._fin is not None:
            self._fin()
            self._fin = None
        self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_batch(exe_path=None):
    """A FastsolveBatch for a multi-solve driver (calibrate, compensate), or None when $FS_AM_BATCH is 0 (then
    every solve is its own fastsolve process, as before)."""
    if os.environ.get("FS_AM_BATCH", "1").strip() in ("0", "false", "no", "off"):
        return None
    return FastsolveBatch(exe_path)


def resolve_write_steps(spec: str, n_steps: int) -> list:
    """The 1-based deck steps fastsolve --write-steps <spec> writes, sorted and deduplicated (the solver's rule).

    spec: comma-separated, case-insensitive tokens: all, last, last2 (max(1, n-1)..n), k (1-based) or a-b
    (inclusive, a <= b). Raises ValueError on bad syntax or a step outside 1..n_steps.
    """
    n = int(n_steps)
    if n < 1:
        raise ValueError(f"write steps: deck has {n} steps")
    if spec is None or not str(spec).strip():
        raise ValueError("write steps: empty spec")
    sel = set()

    def num(t):
        t = t.strip()
        if not t.isdigit():
            raise ValueError(f"write steps {spec!r}: bad token {t!r}")
        k = int(t)
        if not 1 <= k <= n:
            raise ValueError(f"write steps {spec!r}: step {k} outside 1..{n}")
        return k

    for tok in str(spec).split(","):
        t = tok.strip().lower()
        if not t:
            raise ValueError(f"write steps {spec!r}: empty entry")
        if t == "all":
            sel.update(range(1, n + 1))
        elif t == "last":
            sel.add(n)
        elif t == "last2":
            sel.update(range(max(1, n - 1), n + 1))
        elif "-" in t:
            a, _, b = t.partition("-")
            a, b = num(a), num(b)
            if a > b:
                raise ValueError(f"write steps {spec!r}: backwards range {a}-{b}")
            sel.update(range(a, b + 1))
        else:
            sel.add(num(t))
    return sorted(sel)


@dataclass
class AMResult:
    """Fields read back from fastsolve. u / vm hold only the written steps (rows in written_steps order);
    step_index maps a 1-based deck step to its row. u_as_built / u_cutoff (and vm_*) are None, and their metrics
    absent, when that step was not written (e.g. write_steps="last" on a deck with a cut-off has no as-built row).
    """
    u: np.ndarray                 # (len(written_steps), N, 3)
    vm: np.ndarray                # (len(written_steps), N), None when run with compute_vm=False
    summary: dict
    deck_info: DeckInfo
    work_dir: Path
    runtime_s: float
    u_as_built: np.ndarray = None
    vm_as_built: np.ndarray = None
    u_cutoff: np.ndarray = None
    vm_cutoff: np.ndarray = None
    metrics: dict = field(default_factory=dict)
    written_steps: tuple = ()     # 1-based deck steps of the rows of u / vm

    def step_index(self, step_1based: int) -> int:
        """Row of u / vm that holds 1-based deck step step_1based; ValueError if that step was not written."""
        s = int(step_1based)
        ws = tuple(self.written_steps) or tuple(range(1, len(self.u) + 1))
        try:
            return ws.index(s)
        except ValueError:
            raise ValueError(f"deck step {s} was not written (written steps: {list(ws)}); "
                             "rerun with write_steps='all' or one that includes it") from None

    @property
    def max_disp_as_built(self):
        return self.metrics.get("max_disp_as_built")

    @property
    def max_disp_cutoff(self):
        return self.metrics.get("max_disp_cutoff")

    @property
    def max_vm_as_built(self):
        return self.metrics.get("max_vm_as_built")

    @property
    def max_vm_cutoff(self):
        return self.metrics.get("max_vm_cutoff")


def _tail(s, n=3000):
    return (s or "")[-n:]


def run_fastsolve_am(mesh: AMMesh, deck_info: DeckInfo, exe_path=None, tol=1e-7, threads=None, method="pmg",
                     timeout=300, extra_args=(), compute_vm=True, write_steps=None, batch=None) -> AMResult:
    """Solve deck_info with fastsolve.exe and read u.bin (and vm.bin with compute_vm).

    u.bin / vm.bin of MMAP_MIN_BYTES or more (64 MB, $FASTSOLVE_AM_MMAP_MB) come back as read-only np.memmap
    arrays, so write_steps="all" on a large mesh does not load every step. threads=None uses default_threads(). compute_vm=False skips --write-vm (no stress recovery output): res.vm,
    vm_as_built and vm_cutoff are None and the max_vm_* metrics are absent. write_steps (fastsolve --write-steps,
    see resolve_write_steps) selects the steps written; None writes only what the metrics need: "last2" (as-built +
    cut-off) for a deck with a cut-off, else "last". Pass "all" for the whole build history (animation, VTK of any
    step). The as-built / cut-off fields are filled only when their step is among the written ones. batch: a
    FastsolveBatch to run the solve in (its own exe is used; exe_path is then ignored), None for a new process.
    """
    exe = batch.exe if batch is not None else find_fastsolve_exe(exe_path)
    threads = default_threads() if threads is None else int(threads)
    d = Path(deck_info.deck_path).parent
    for f in ("u.bin", "vm.bin", "summary.json"):
        _unlink_result(d / f)
    cmd = [str(exe), str(Path(deck_info.deck_path).resolve()), "--method", method, "--tol", f"{tol:g}",
           "--threads", str(threads), "--write-u", "u.bin"]
    if compute_vm:
        cmd += ["--write-vm", "vm.bin"]
    eff_ws = ("last2" if deck_info.cutoff_step else "last") if write_steps is None else str(write_steps)
    selected = resolve_write_steps(eff_ws, deck_info.n_steps)
    if eff_ws.strip().lower() != "all":
        cmd += ["--write-steps", eff_ws]
    cmd += ["--json", "summary.json", *extra_args]
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(exe.parent), env.get("PATH", "")])
    t0 = time.perf_counter()
    if batch is not None:
        rc, log = batch.run(cmd[1:], d, timeout=timeout)
        dt = time.perf_counter() - t0
        if rc != 0 or not (d / "u.bin").is_file():
            raise RuntimeError(f"fastsolve --batch job failed (rc={rc}) on {deck_info.deck_path}:\n"
                               f"OUTPUT:\n{_tail(log)}")
    else:
        r = subprocess.run(cmd, cwd=str(d), capture_output=True, text=True, timeout=timeout, env=env)
        dt = time.perf_counter() - t0
        if r.returncode != 0 or not (d / "u.bin").is_file():
            raise RuntimeError(f"fastsolve failed (rc={r.returncode}) on {deck_info.deck_path}:\n"
                               f"STDOUT:\n{_tail(r.stdout)}\nSTDERR:\n{_tail(r.stderr)}")
    n = mesh.n_nodes
    u = _load_f8(d / "u.bin")
    if u.size % (3 * n):
        raise RuntimeError(f"unexpected u.bin size {u.size} for {n} nodes")
    ns = u.size // (3 * n)
    vm = None
    if compute_vm:
        vm = _load_f8(d / "vm.bin")
        if vm.size % n or vm.size // n != ns:
            raise RuntimeError(f"unexpected result sizes: u {u.size}, vm {vm.size} for {n} nodes")
        vm = vm.reshape(ns, n)
    if ns != len(selected):
        raise RuntimeError(f"fastsolve wrote {ns} steps, expected {len(selected)} (--write-steps {eff_ws}, deck has "
                           f"{deck_info.n_steps})")
    u = u.reshape(ns, n, 3)
    try:
        summary = json.loads((d / "summary.json").read_text())
    except (OSError, ValueError):
        summary = {}
    res = AMResult(u, vm, summary, deck_info, d, dt, written_steps=tuple(selected))
    pm = mesh.part_node_mask
    step_to_row = {s: i for i, s in enumerate(selected)}
    ab = step_to_row.get(deck_info.as_built_step)
    if ab is not None:
        res.u_as_built = u[ab]
        res.metrics["max_disp_as_built"] = float(np.linalg.norm(res.u_as_built[pm], axis=1).max())
        if vm is not None:
            res.vm_as_built = vm[ab]
            res.metrics["max_vm_as_built"] = float(res.vm_as_built[pm].max())
    cs = step_to_row.get(deck_info.cutoff_step) if deck_info.cutoff_step else None
    if cs is not None:
        res.u_cutoff = u[cs]
        res.metrics["max_disp_cutoff"] = float(np.linalg.norm(res.u_cutoff[pm], axis=1).max())
        if vm is not None:
            res.vm_cutoff = vm[cs]
            res.metrics["max_vm_cutoff"] = float(res.vm_cutoff[pm].max())
    res.metrics.update(n_steps=ns, total_steps=deck_info.n_steps, written_steps=list(selected), n_nodes=n,
                       n_elems=mesh.n_elems, runtime_s=dt)
    return res


def export_summary_json(result: AMResult, path, extra=None) -> Path:
    di = result.deck_info
    out = {
        "deck": str(di.deck_path), "fseig": str(di.fseig_path), "n_steps": di.n_steps,
        "as_built_step": di.as_built_step, "cutoff_step": di.cutoff_step, "cutoff_mode": di.cutoff_mode,
        "metrics": result.metrics,
        "layer_strains": None if di.layer_strains is None else np.asarray(di.layer_strains).tolist(),
        "fastsolve": result.summary,
    }
    if extra:
        out.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float))
    return path


def export_vtk(mesh: AMMesh, result: AMResult, path, step="cutoff", part_only=True) -> Path:
    """Legacy ASCII VTK unstructured grid, VTK_QUADRATIC_TETRA (24) cells (same node order as C3D10), nodal U and
    VM of step "cutoff", "as_built" or a 1-based deck step number (it must be among result.written_steps).
    part_only keeps the PART elements."""
    di = result.deck_info
    if step == "cutoff":
        s = di.cutoff_step or di.as_built_step
    elif step == "as_built":
        s = di.as_built_step
    else:
        s = int(step)
    row = result.step_index(s)
    U = result.u[row]
    VM = None if result.vm is None else result.vm[row]
    rows = np.flatnonzero(mesh.elem_group == GROUP_PART) if part_only else None
    elems = mesh.elements if rows is None else mesh.elements[rows]
    ne = len(elems)
    # used nodes in ascending id order (as np.unique) and the old -> new node map, via a mask: O(N), int32
    mask = np.zeros(mesh.n_nodes + 1, dtype=bool)
    mask[elems.ravel()] = True
    used1 = np.flatnonzero(mask)                                    # 1-based ids
    newid = np.cumsum(mask, dtype=np.int32 if mesh.n_nodes < 2 ** 31 - 1 else np.int64) - 1
    del mask
    used = used1 - 1
    del used1
    grp = mesh.elem_group if rows is None else mesh.elem_group[rows]
    lay = mesh.elem_layer if rows is None else mesh.elem_layer[rows]
    nu = len(used)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    C = _VTK_CHUNK
    with open(path, "w", buffering=1 << 20) as f:              # platform newlines, as Path.write_text
        f.write("# vtk DataFile Version 3.0\nfastsolve.am step %d\nASCII\nDATASET UNSTRUCTURED_GRID\n" % s)
        f.write(f"POINTS {nu} double\n")
        for a in range(0, nu, C):
            f.write("".join([f"{x:.10g} {y:.10g} {z:.10g}\n" for x, y, z in mesh.nodes[used[a:a + C]].tolist()]))
        f.write(f"CELLS {ne} {11 * ne}\n")
        for a in range(0, ne, C):
            f.write("".join(["10 " + " ".join(map(str, c)) + "\n" for c in newid[elems[a:a + C]].tolist()]))
        f.write(f"CELL_TYPES {ne}\n")
        for a in range(0, ne, C):
            f.write("24\n" * min(C, ne - a))
        f.write(f"CELL_DATA {ne}\nSCALARS group int 1\nLOOKUP_TABLE default\n")
        for a in range(0, ne, C):
            f.write("".join([f"{g}\n" for g in grp[a:a + C].tolist()]))
        f.write("SCALARS layer int 1\nLOOKUP_TABLE default\n")
        for a in range(0, ne, C):
            f.write("".join([f"{k}\n" for k in lay[a:a + C].tolist()]))
        f.write(f"POINT_DATA {nu}\nVECTORS U double\n")
        for a in range(0, nu, C):
            f.write("".join([f"{x:.10g} {y:.10g} {z:.10g}\n" for x, y, z in np.asarray(U[used[a:a + C]]).tolist()]))
        if VM is not None:
            f.write("SCALARS VM double 1\nLOOKUP_TABLE default\n")
            for a in range(0, nu, C):
                f.write("".join([f"{v:.10g}\n" for v in np.asarray(VM[used[a:a + C]]).tolist()]))
    return path


_VTK_CHUNK = 1 << 15
