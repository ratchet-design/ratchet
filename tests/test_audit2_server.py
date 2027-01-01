"""Regression checks of the server. Run from the repository folder: pixi run python tests/test_audit2_server.py
The buckling judgement (criteria.buckle_required) reaches the verdict through one rule for a frame and a buckle run."""
import importlib.util, json, os, subprocess, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

tmp = Path(tempfile.mkdtemp(prefix="audit2-"))
os.environ["PARTS_DIR"] = str(tmp / "parts")
(tmp / "parts").mkdir()
spec = importlib.util.spec_from_file_location("srv_audit2", HERE / "console" / "server.py")
srv = importlib.util.module_from_spec(spec); spec.loader.exec_module(srv)


def verdict(results):
    pd = tmp / "parts" / "p"
    pd.mkdir(parents=True, exist_ok=True)
    (pd / "results.json").write_text(json.dumps(results))
    return srv.verdict_summary(pd)


# a buckle run with a required factor is judged against it, and a frame with one is judged the same way
buckle = {"analysis": "buckle", "pass": True, "sf": {"value": 3.0, "required": 2.0, "pass": True},
          "levels": {"fine": {"buckle": {"factor": 12.5, "mode": 1}}},
          "buckling": {"required": 4.0, "pass": False}}
v = verdict(buckle)
check("buckle run: buckle_req from criteria", v.get("buckle_req") == 4.0, v)
check("buckle run: buckle_pass from criteria", v.get("buckle_pass") is False, v)
check("buckle run: governing factor kept", v.get("buckle") == 12.5 and v.get("buckle_mode") == 1, v)

frame = {"analysis": "frame", "pass": True, "sf": {"value": 40.0, "required": 2.0, "pass": True},
         "buckling": {"global": {"value": 6.0}, "member": {"value": 9.0}, "required": 3.0, "pass": True}}
v = verdict(frame)
check("frame run: lowest buckling value", v.get("buckle") == 6.0, v)
check("frame run: buckle_req from criteria", v.get("buckle_req") == 3.0 and v.get("buckle_pass") is True, v)

no_req = {"analysis": "buckle", "pass": True, "sf": {"value": 3.0, "required": 2.0, "pass": True},
          "levels": {"fine": {"buckle": {"factor": 12.5, "mode": 1}}}, "buckling": {"pass": None}}
v = verdict(no_req)
check("buckle run without a required factor: no buckle_req key", "buckle_req" not in v, v)

nothing = {"analysis": "static", "pass": True, "sf": {"value": 3.0, "required": 2.0, "pass": True},
           "buckling": {"required": 4.0, "pass": False}}
v = verdict(nothing)
check("static run: buckling dict ignored", "buckle_req" not in v and "buckle" not in v, v)

# the MCP job's queue state is one structured field: queued behind another run, stopped-in-queue, or started
def mcp_part(name, job, out=None, rc=None):
    pd = tmp / "parts" / name
    (pd / ".mcp").mkdir(parents=True, exist_ok=True)
    (pd / ".mcp" / "job.json").write_text(json.dumps({**srv.oskit.process(), "started": 1_700_000_000, **job}))
    if out is not None: (pd / ".mcp" / "engine.out").write_text(out)
    if rc is not None: (pd / ".mcp" / "rc").write_text(str(rc))
    return pd


WAIT = "[queue] waiting for another part's run to finish\n"
q_wait = mcp_part("q-wait", {}, out=WAIT)
check("F15 a run behind another is queued", srv.queue_of(q_wait) == "queued", srv.queue_of(q_wait))
check("F15 job_status API carries queue_state queued", srv.job_status(q_wait, {"state": "running"}).get("queue_state") == "queued",
      srv.job_status(q_wait, {"state": "running"}))
q_stop = mcp_part("q-stop", {"stopped": True, "stopped_at": "2026-12-12T10:00:00+00:00"}, out=WAIT)
check("F4 a run stopped while queued is stopped-in-queue", srv.queue_of(q_stop) == "stopped-in-queue", srv.queue_of(q_stop))
check("F4 job_status returns the stopped state with queue_state", (j := srv.job_status(q_stop, {"state": "running"})).get("state") == "stopped"
      and j.get("queue_state") == "stopped-in-queue", j)
q_got = mcp_part("q-got", {"stopped": True, "stopped_at": "2026-12-12T10:00:00+00:00"}, out=WAIT + "[queue] our turn, starting\n")
check("F4 a run stopped after it got the queue is started", srv.queue_of(q_got) == "started", srv.queue_of(q_got))
q_free = mcp_part("q-free", {}, out="[mesh] ok\n")
check("F15 a run that never waited is started", srv.queue_of(q_free) == "started", srv.queue_of(q_free))
check("F15 a part with no MCP job has no queue_state", srv.queue_of(tmp / "parts" / "none") is None and
      "queue_state" not in srv.job_status(tmp / "parts" / "none", {"state": "done"}), srv.queue_of(tmp / "parts" / "none"))

# a refusal (exit 5) is worded as refused, never as a failed run; the lead comes from contract.refusal (nothing is charged: the app is free)
import contract
ref = mcp_part("ref-invalid", {}, out="[coarse] ERROR: region GHOST has no nodes: the part's nodes span x 0 to 8\n", rc=5)
note = srv.mcp_fail_note(ref)
check("a non-node-limit refusal reads refused", note.startswith(contract.REFUSED) and "failed" not in note.lower() and "refunded" not in note, note)
late = mcp_part("ref-late", {"mode": "topology"}, out="[jobs] stage recon\n[recon] ERROR: the layout has no closed outline\n", rc=5)
(late / ".mcp" / "stage").write_text("recon")
note = srv.mcp_fail_note(late)
check("a refusal after a chain's first script solved does not claim before any solve", note.startswith(contract.REFUSED_LATE)
      and "before any solve" not in note, note)
(late / ".mcp" / "stage").write_text("topo")
check("a refusal in a chain's first script is before any solve", srv.mcp_fail_note(late).startswith(contract.REFUSED), srv.mcp_fail_note(late))
bad = mcp_part("ref-failed", {}, out="[ccx] ERROR: solver diverged\n", rc=2)
note = srv.mcp_fail_note(bad)
check("a failed run reads The run failed, with no refund line", note.startswith("The run failed") and "refund" not in note.lower(), note)

# an OSError's text (a server path) goes to the log, not to the user
class _Boom:
    def __getattr__(self, n): return getattr(subprocess, n)
    def run(self, *a, **k): raise OSError("[Errno 2] No such file: '/srv/secret/engine.py'")
    def Popen(self, *a, **k): raise OSError("[Errno 13] Permission denied: '/srv/secret/jobs.py'")
ep = tmp / "parts" / "errpart"; ep.mkdir(); (ep / "setup.json").write_text("{}")
_real_sub = srv.subprocess; srv.subprocess = srv.check.subprocess = _Boom()
try:
    s1, r1 = srv.save_setup("errpart", {"setup": {"mesh": {"size_mm": 5}}})
    s2, r2 = srv.start_solve("errpart", {})
finally:
    srv.subprocess = srv.check.subprocess = _real_sub
check("save_setup: 500 with no path in the message", s1 == 500 and "/srv/secret" not in json.dumps(r1) and "Errno" not in json.dumps(r1), (s1, r1))
check("start_solve: 500 with no path in the message, nor in solve.json", s2 == 500 and "/srv/secret" not in json.dumps(r2) and "/srv/secret" not in (ep / ".console" / "solve.json").read_text(), (s2, r2))

# the deliverable zip skips a symlink (it would put a file from outside the part into the customer's zip)
import zipfile, io
zp = tmp / "parts" / "zippart"; zp.mkdir(); (zp / "brief.json").write_text("{}")
secret = tmp / "outside-secret.txt"; secret.write_text("TOP SECRET")
try:
    (zp / "results.json").symlink_to(secret)
    linked = True
except OSError: linked = False  # Windows without symlink rights: the check is skipped
if linked:
    names = [r for _, r in srv.zip_files(zp)]
    z = zipfile.ZipFile(io.BytesIO(srv.deliverable(zp)))
    check("zip: a symlink is skipped, a real file is kept", "results.json" not in names and "brief.json" in names
          and not any(b"TOP SECRET" in z.read(n) for n in z.namelist()), names)

print(f"{'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILED'}")


def test_audit2():
    assert not FAIL, f"{len(FAIL)} checks failed"


if __name__ == "__main__":
    sys.exit(1 if FAIL else 0)
