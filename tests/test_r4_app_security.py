"""Regression checks for the round-4 audit of the MCP server. Run from the repository folder: pixi run python tests/test_r4_app_security.py
SEC-2 record_answer refuses while the part's page is open (the user answers there with a click); SEC-6 an upload with a Content-Length that is not a
number gets 400, a spent ticket 410; CON-1 a script that times out is stopped with its children; CON-3 reply_to_note and withdraw_note keep each other's changes; PERF-5 the log cache is bounded; views.moves() skips NaN and Inf."""
import asyncio, json, os, sys, tempfile, textwrap, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp(prefix="r4-sec-")); PARTS = tmp / "parts"; PARTS.mkdir()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(tmp), ENGINE_LOCK=str(tmp / "engine.lock"))
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import psutil  # noqa: E402
import events, oskit  # noqa: E402
import mcp_server as ms  # noqa: E402
import server as console  # noqa: E402
from starlette.requests import Request  # noqa: E402

fails = 0
def check(name, ok, info=""):
    global fails
    print(f"{name}: {'PASS' if ok else 'FAIL ' + str(info)[:600]}"); fails += not ok


def part(name):
    pd = PARTS / name; (pd / ".mcp").mkdir(parents=True); (pd / "questions").mkdir(); (pd / "notes").mkdir()
    return pd


# SEC-2: an AI cannot answer a Question for the user while the page is open
pd = part("ans")
(pd / "questions" / "q-001.json").write_text(json.dumps({"id": "q-001", "step": "setup", "text": "Approve?", "options": ["approve", "change"], "blocking": True}))
ms.mine = lambda part_id: PARTS / part_id
h = oskit.open_lock(pd / events.PAGE_LOCK); oskit.lock(h)
try: r = ms.record_answer("ans", "q-001", "approve"); check("SEC-2: record_answer is refused while the page is open", False, r)
except ms.ToolError as ex: check("SEC-2: record_answer is refused while the page is open", "page open" in str(ex), ex)
check("SEC-2: ... and nothing is recorded", not (pd / "answers" / "q-001.json").exists())
h.close()
r = ms.record_answer("ans", "q-001", "approve"); check("SEC-2: with the page closed the chat answer is recorded", "recorded as approve" in r, r)


# SEC-6: the upload route
def put(ticket, headers, body=b""):
    sent = [False]
    async def receive():
        if sent[0]: return {"type": "http.disconnect"}
        sent[0] = True; return {"type": "http.request", "body": body, "more_body": False}
    scope = {"type": "http", "method": "PUT", "path": f"/u/{ticket}", "path_params": {"ticket": ticket}, "query_string": b"",
             "headers": [(b"host", f"127.0.0.1:{ms.PORT}".encode()), *((k.encode(), v.encode()) for k, v in headers.items())]}
    return asyncio.run(ms.upload(Request(scope, receive)))

pd = part("up"); ticket = "up.secret123"
(pd / ".mcp" / "upload.json").write_text(json.dumps({"sha256": ms.sha(ticket), "expires": time.time() + 600, "used": False}))
r = put(ticket, {"content-length": "abc"}); check("SEC-6: a Content-Length that is not a number is 400", r.status_code == 400, (r.status_code, r.body))
(pd / ".mcp" / "upload.json").write_text(json.dumps({"sha256": ms.sha(ticket), "expires": time.time() + 600, "used": True}))
r = put(ticket, {"content-length": "3"}, b"abc"); check("SEC-6: a spent ticket is 410", r.status_code == 410, (r.status_code, r.body))


# CON-1: the timed-out script's children end with it
pidf = tmp / "child.pid"
script = tmp / "spawner.py"
script.write_text(textwrap.dedent(f"""
    import subprocess, sys, time
    c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    open({str(pidf)!r}, "w").write(str(c.pid)); time.sleep(120)
"""))
try: asyncio.run(ms._run_script(str(script), timeout=8)); check("CON-1: the script times out", False)
except ms.ToolError as ex: check("CON-1: the script times out", "timed out" in str(ex), ex)
child = int(pidf.read_text()) if pidf.exists() else None
alive = child is not None and psutil.pid_exists(child) and psutil.Process(child).status() != psutil.STATUS_ZOMBIE
check("CON-1: its child process was stopped too", child is not None and not alive, child)
if alive: psutil.Process(child).kill()


# CON-3: notes/status.json loses no change when the agent and the page write it at once
pd = part("notes"); N = 40
for i in range(1, 2 * N + 1): (pd / "notes" / f"n-{i:03d}.json").write_text(json.dumps({"id": f"n-{i:03d}", "text": f"note {i}"}))
def agent():
    for i in range(1, N + 1): ms.reply_to_note("notes", f"n-{i:03d}", "applied", "done")
def page():
    for i in range(N + 1, 2 * N + 1): console.withdraw_note("notes", f"n-{i:03d}")
ts = [threading.Thread(target=agent), threading.Thread(target=page)]
for t in ts: t.start()
for t in ts: t.join()
st = json.loads((pd / "notes" / "status.json").read_text())
check("CON-3: every reply and every withdrawal is kept", len(st) == 2 * N and all(st[f"n-{i:03d}"]["status"] == "applied" for i in range(1, N + 1)), len(st))

# PERF-5: the log cache keeps the parts read last, not every part ever read
import events
for i in range(events._KEPT + 30): events.lines(tmp / f"many-{i}")
check("PERF-5: the log cache stays bounded", len(events._LINES) == events._KEPT and str(tmp / f"many-{events._KEPT + 29}" / events.LOG) in events._LINES, len(events._LINES))

# views: a displacement with no value somewhere still packs, scaled by the finite ones
import numpy as np
import views
h, q = views.moves([[1.0, 2.0, float("nan")], [float("inf"), -4.0, 0.0]])
check("views: moves() ignores NaN and Inf", h["scale"] == 4.0 / 32767 and q.tolist() == [[8192, 16384, 0], [0, -32767, 0]], (h, q.tolist()))

print("FAILS:", fails) if fails else print("ALL PASS"); sys.exit(bool(fails))
