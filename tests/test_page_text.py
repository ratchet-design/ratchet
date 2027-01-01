"""Console text rules (UX W3b), checked in a real Chromium (Playwright) on the Parts page, the report page and Studio
(a part with no shape, a set-up part, a solved part), at 1280 and 1920 px.

Fails when, in any of them:
- a visible text of 60 or more characters appears more than once on the page;
- a status line, banner or alert is longer than 160 characters, or a tooltip (title) longer than 200;
- visible text or a tooltip holds an internal name (an AI tool name such as inspect_part, a file name such as part.py,
  a snake_case or camelCase identifier, a raw array such as [1.0, 2.0]);
- an alert or banner starts with a lowercase letter;
- a disabled control has no reason (its own tooltip or the text beside it), or its tooltip is worded as an action;
- the browser console logged an error at any time from page load on.
Run: python -m pytest -q tests/test_page_text.py   (needs playwright + chromium; skipped without them)
"""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
import testkit

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

APP = Path(__file__).resolve().parents[1]
FIXTURES = APP / "console" / "fixtures"
SAMPLE = APP / "console" / "sample-block"
WIDTHS = (1280, 1920)
PARTS = {"nomodel": "front-upright", "ready": "ready-part", "solved": "solved-part"}   # no shape, set up and not solved, solved
OPEN = "() => !!window.studio?.S.b"
ROWS = '#tree .rb[data-do^="select:"]'   # every item of the setup list: each opens its own card
MODES = ("setup", "results", "make")   # the tool tabs: each lists its own rows


def walk(pg, pause=250):
    """Opens every tool tab and, on it, every item of the list; yields a name for what is on screen each time."""
    for mode in MODES:
        pg.click(f'nav.modes [data-do="setMode:{mode}"]')
        pg.wait_for_timeout(pause)
        yield mode
        i = 0
        while i < pg.locator(ROWS).count():
            pg.locator(ROWS).nth(i).click()
            pg.wait_for_timeout(pause)
            yield f"{mode}:{i}"
            i += 1

# one scan per page state: everything the rules look at, read from the live DOM
SCAN = r"""() => {
  const vis = (e) => { const r = e.getBoundingClientRect(); if (!r.width || !r.height) return false; for (let n = e; n && n.nodeType === 1; n = n.parentElement) { const cs = getComputedStyle(n); if (cs.display === 'none' || cs.visibility === 'hidden') return false; if (n.hidden) return false; if (n.closest('details:not([open])') && !n.closest('summary') && n.parentElement && n.parentElement.tagName === 'DETAILS' && n.tagName !== 'SUMMARY') return false; } return !e.closest('.sr-only'); };
  const closedDetails = (e) => { for (let n = e.parentElement; n; n = n.parentElement) if (n.tagName === 'DETAILS' && !n.open && !(e.closest('summary') && e.closest('summary').parentElement === n)) return true; return false; };
  const shown = (e) => vis(e) && !closedDetails(e);
  const txt = (e) => (e.innerText || '').replace(/\s+/g, ' ').trim();
  // visible text blocks: the deepest elements that carry a whole sentence (no child element carries 60 characters of it)
  const blocks = [];
  for (const e of document.body.querySelectorAll('*')) {
    if (['SCRIPT', 'STYLE', 'OPTION', 'SELECT', 'TEXTAREA', 'NOSCRIPT'].includes(e.tagName.toUpperCase()) || e.closest('svg, code, kbd, .ai-copy, pre, [aria-hidden=true]') || !shown(e)) continue;
    const t = txt(e);
    if (t.length >= 60 && ![...e.children].some((c) => txt(c).length >= 60)) blocks.push({ t, tag: e.tagName.toLowerCase(), id: e.id || e.className || '' });
  }
  const banners = [...document.querySelectorAll('[role=alert], [role=status], .banner, .alert, .toast, .notice, .barin, #under, #say')].filter(shown).map((e) => ({ t: txt(e), id: e.id || e.className || e.tagName.toLowerCase(), alert: e.matches('[role=alert], .banner, .alert, .toast') })).filter((b) => b.t);
  const tips = [...document.querySelectorAll('[title], [aria-description]')].filter((e) => e.tagName !== 'svg' && e.tagName !== 'TITLE').filter((e) => e.closest('svg') ? false : true).map((e) => ({ t: e.getAttribute('title') || e.getAttribute('aria-description') || '', id: e.id || e.className || e.tagName.toLowerCase() })).filter((x) => x.t);
  const disabled = [...document.querySelectorAll('button, input, select, textarea, [role=button], [role=tab], a, [aria-disabled=true]')].filter((e) => (e.disabled || e.getAttribute('aria-disabled') === 'true') && shown(e)).map((e) => {
    const lab = e.labels && e.labels[0] ? txt(e.labels[0]) : '';
    const near = [e.nextElementSibling, e.previousElementSibling].filter(Boolean).filter((s) => !/^(BUTTON|INPUT|SELECT|A)$/.test(s.tagName) || s.classList.contains('hint')).map(txt).join(' ');
    return { id: e.id || e.dataset.insert || (e.className + '').slice(0, 40) || e.tagName, label: (txt(e) || e.getAttribute('aria-label') || lab || '').slice(0, 40), title: e.getAttribute('title') || e.getAttribute('aria-description') || (e.closest('[title]') ? e.closest('[title]').getAttribute('title') : '') || '', near: near.slice(0, 200), nearTip: !!(e.parentElement && e.parentElement.getAttribute('title')) };
  });
  const visibleText = [...document.querySelectorAll('body *')].filter((e) => !['SCRIPT', 'STYLE', 'OPTION', 'SELECT', 'TEXTAREA', 'NOSCRIPT'].includes(e.tagName.toUpperCase()) && !e.closest('svg, code, kbd, .ai-copy, [data-raw], pre') && shown(e)).map((e) => ({ t: [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join(' ').replace(/\s+/g, ' ').trim(), id: e.id || e.className || e.tagName.toLowerCase(), up: [e.parentElement, e.parentElement && e.parentElement.parentElement].map((q) => (q ? (q.id || q.className || q.tagName.toLowerCase()) : '')).join(' < ') })).filter((x) => x.t);
  return { blocks, banners, tips, disabled, visibleText };
}"""

# an internal name: an AI tool name, a file name, a snake_case or camelCase identifier, a raw array
TOOLS = ("inspect_part", "get_workflow", "list_parts", "job_status", "job_results", "create_upload", "check_dfm", "get_answers", "submit_questions",
         "set_status", "solve_frame", "run_fea", "run_dfm", "set_setup", "ask_user", "submit_brief", "get_part", "get_brief", "write_report", "submit_concepts")
INTERNAL = [
    ("tool name", re.compile(r"\b(?:" + "|".join(TOOLS) + r")\b")),
    ("file name", re.compile(r"\b[\w-]+\.(?:py|json|jsonl|md|stl|inp|frd|cgx|log|yaml|yml|toml)\b")),
    ("snake_case", re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")),
    ("camelCase", re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]+)+\b")),
    ("raw array", re.compile(r"\[\s*-?\d+(?:\.\d+)?\s*(?:,\s*-?\d+(?:\.\d+)?\s*)+\]")),
]
# words that look like identifiers but are plain product or unit text
ALLOW_IDENT = {"iPhone", "iPad", "macOS", "iOS", "GitHub", "OpenAI", "ChatGPT", "SolidWorks", "FreeCAD", "OnShape", "ParaView", "CalculiX", "CadQuery", "Onshape",
               "DevTools", "JavaScript", "TypeScript", "OpenSCAD", "McMaster", "PostgreSQL", "eMachineShop"}
ACTION_START = re.compile(r"^(click|press|tap|select|choose|run|start|stop|solve|add|save|open|download|copy|delete|remove|create|export|upload|submit|send|apply|check|go|use|try|set|pick|enter|type)\b", re.I)
REASON = re.compile(r"\b(needs?|needed|after|first|once|until|when|because|no |not|only|wait|waiting|disabled|unavailable|requires?|available|before|while|already|nothing|none|missing|without|has no|have no|off|can.?t|cannot|must|yet|busy|running|solving|queued|done|finished|complete)\b", re.I)
def violations(scan):
    """Every rule broken on one scanned page: a list of short strings."""
    v = []
    # 1) the same long visible text twice
    seen = {}
    for b in scan["blocks"]:
        if len(b["t"]) >= 60:
            seen.setdefault(b["t"].lower(), []).append(b["id"])
    for t, ids in seen.items():
        if len(ids) > 1:
            v.append(f"repeat: shown {len(ids)}x {ids}: {t[:90]!r}")
    # 2) status lines, banners, alerts, toasts <= 160; tooltips <= 200
    for b in scan["banners"]:
        if len(b["t"]) > 160:
            v.append(f"long banner ({len(b['t'])}) {b['id']}: {b['t'][:90]!r}")
    for t in scan["tips"]:
        if len(t["t"]) > 200:
            v.append(f"long tooltip ({len(t['t'])}) {t['id']}: {t['t'][:90]!r}")
    # 3) internal names in visible text or tooltips
    spots = [(x["id"], x["t"]) for x in scan["visibleText"]] + [(t["id"] + " [title]", t["t"]) for t in scan["tips"]]
    for ident, text in spots:
        for kind, rx in INTERNAL:
            for m in rx.finditer(text):
                if m.group(0) in ALLOW_IDENT:
                    continue
                v.append(f"internal name ({kind}) {m.group(0)!r} in {ident}: {text[:80]!r}")
    # 4) alerts and banners start with a capital
    for b in scan["banners"]:
        if b["alert"] and re.match(r"[a-z]", b["t"]):
            v.append(f"lowercase banner {b['id']}: {b['t'][:60]!r}")
    # 5) disabled controls give a reason, never an action
    for d in scan["disabled"]:
        tip = d["title"].strip()
        if not tip and not d["near"].strip() and not d["nearTip"]:
            v.append(f"disabled control without a reason: {d['id']} {d['label']!r}")
        elif tip and ACTION_START.match(tip) and not REASON.search(tip):
            v.append(f"disabled control's tooltip is an action: {d['id']} {tip[:80]!r}")
    return v


@pytest.fixture(scope="module")
def pages():
    """{(page, width): (violations, console errors, scan)} for every page and state."""
    tmp = Path(tempfile.mkdtemp(prefix="part-text-"))
    parts = tmp / "parts"
    shutil.copytree(FIXTURES, parts)
    shutil.copytree(parts / "front-upright", parts / "ready-part")
    shutil.copytree(SAMPLE, parts / "ready-part", dirs_exist_ok=True)
    b = json.loads((parts / "ready-part" / "brief.json").read_text(encoding="utf-8"))
    b["part"] = "ready-part"
    (parts / "ready-part" / "brief.json").write_text(json.dumps(b), encoding="utf-8")
    shutil.copytree(parts / "demo-part", parts / "solved-part")   # a solved part of the user's own, not the bundled example
    b = json.loads((parts / "solved-part" / "brief.json").read_text(encoding="utf-8"))
    b.update(part="solved-part", title="Front suspension upright with lightening pockets rev B")
    b.pop("sample", None)
    (parts / "solved-part" / "log.jsonl").unlink(missing_ok=True)   # the copy must not repeat the example's activity on the home page
    (parts / "solved-part" / "brief.json").write_text(json.dumps(b), encoding="utf-8")
    with testkit.console(parts, tmp / "server.log") as base:
        out = {}
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True)

            def visit(name, w, url, ready, mode=None):
                ctx = br.new_context(viewport={"width": w, "height": 900})
                pg = ctx.new_page()
                errs = []
                pg.on("console", lambda m: errs.append(f"console.{m.type}: {m.text[:160]}") if m.type == "error" else None)
                pg.on("pageerror", lambda e: errs.append(f"pageerror: {str(e)[:160]}"))
                pg.goto(base + url)
                pg.wait_for_function(ready) if ready.startswith("()") else pg.wait_for_selector(ready)
                pg.wait_for_timeout(1500)
                if mode:
                    pg.click(f'nav.modes [data-do="setMode:{mode}"]')
                    pg.wait_for_timeout(500)
                scan = pg.evaluate(SCAN)
                ctx.close()
                out[(name, w)] = (violations(scan), errs, scan)

            for w in WIDTHS:
                visit("home", w, "/parts.html", "#list a")
                visit("report", w, "/report.html?p=demo-part", "#verdict:not([hidden])")
                for st, part in PARTS.items():
                    for mode in MODES:
                        visit(f"part:{st}:{mode}", w, f"/studio.html?part={part}", OPEN, mode)
            br.close()
        for k, r in out.items():   # a scan that saw no text would let every rule pass for nothing
            assert r[2]["visibleText"], f"{k}: the scan found no visible text"
        if os.environ.get("W3B_DUMP"):   # a developer aid: every violation and console error, for reading in one go
            Path(os.environ["W3B_DUMP"]).write_text("\n".join(f"{n}@{w}: {x}" for (n, w), r in out.items() for x in r[0] + r[1]), encoding="utf-8")
        yield out


def _collect(pages, idx):
    return [f"{n}@{w}: {x}" for (n, w), r in pages.items() for x in r[idx]]


def _rule(pages, prefix):
    bad = [x for x in _collect(pages, 0) if x.split(": ", 1)[1].startswith(prefix)]
    assert not bad, f"{len(bad)} violation(s):\n" + "\n".join(bad)


def test_no_long_text_repeated(pages):
    _rule(pages, "repeat")


def test_banners_and_tooltips_are_short(pages):
    _rule(pages, "long ")


def test_no_internal_names_in_text(pages):
    _rule(pages, "internal name")


def test_banners_start_with_a_capital(pages):
    _rule(pages, "lowercase banner")


def test_disabled_controls_say_why(pages):
    bad = [x for x in _collect(pages, 0) if "disabled control" in x]
    assert not bad, f"{len(bad)} violation(s):\n" + "\n".join(bad)


def test_console_stays_free_of_errors(pages):
    bad = _collect(pages, 1)
    assert not bad, f"{len(bad)} console error(s):\n" + "\n".join(bad)


def _said():
    """Every message whose text is a plain string in the Studio scripts: messages only show after an action, so the scan reads the source."""
    out = []
    for f in sorted((APP / "console" / "static" / "studio").rglob("*.js")):
        for m in re.finditer(r"\bsay\(\s*(?:'((?:[^'\\\n]|\\.)*)'|`([^`$]*)`)", f.read_text(encoding="utf-8")):
            out.append((f.name, m.group(1) if m.group(1) is not None else m.group(2)))
    return out


def test_messages_are_short_and_start_with_a_capital():
    said = _said()
    assert len(said) > 20, "the message scan found too few messages"
    bad = [f"{f}: {t[:70]!r} ({len(t)})" for f, t in said if len(t) > 160 or re.match(r"[a-z]", t)]
    assert not bad, "\n".join(bad)
    internal = [f"{f}: {t[:70]!r}" for f, t in said for kind, rx in INTERNAL if rx.search(t)]
    assert not internal, "\n".join(internal)


# the rules themselves, on small hand-made scans (a rule that never fires would pass the page tests for nothing)
def _scan(**kw):
    s = {"blocks": [], "banners": [], "tips": [], "disabled": [], "visibleText": []}
    s.update(kw)
    return s


LONG = "This sentence is deliberately longer than sixty characters so the rule looks at it."


def test_rule_repeat():
    assert violations(_scan(blocks=[{"t": LONG, "id": "a"}, {"t": LONG, "id": "b"}]))
    assert not violations(_scan(blocks=[{"t": LONG, "id": "a"}, {"t": "Short.", "id": "b"}, {"t": "Short.", "id": "c"}]))


def test_rule_lengths():
    assert violations(_scan(banners=[{"t": "A" * 161, "id": "x", "alert": False}]))
    assert not violations(_scan(banners=[{"t": "A" * 160, "id": "x", "alert": False}]))
    assert violations(_scan(tips=[{"t": "a" * 201, "id": "x"}]))
    assert not violations(_scan(tips=[{"t": "a" * 200, "id": "x"}]))


def test_rule_internal_names():
    for bad in ("Call inspect_part first", "Edit part.py", "set the load_case value", "the stepCount field", "at [1.0, 2.0]"):
        assert violations(_scan(visibleText=[{"t": bad, "id": "x"}])), bad
    for ok in ("Check the part's geometry", "Download all files (.zip)", "Safety factor 1.5 (min 2)"):
        assert not violations(_scan(visibleText=[{"t": ok, "id": "x"}])), ok
    assert violations(_scan(tips=[{"t": "uses job_status", "id": "x"}]))


def test_rule_alert_capital():
    assert violations(_scan(banners=[{"t": "no model yet", "id": "x", "alert": True}]))
    assert not violations(_scan(banners=[{"t": "No model yet", "id": "x", "alert": True}]))
    assert not violations(_scan(banners=[{"t": "no model yet", "id": "x", "alert": False}]))


def test_rule_disabled():
    d = {"id": "b", "label": "Solve", "title": "", "near": "", "nearTip": False}
    assert violations(_scan(disabled=[d]))
    assert not violations(_scan(disabled=[dict(d, title="Needs a 3D model first")]))
    assert not violations(_scan(disabled=[dict(d, near="Add a load to solve")]))
    assert violations(_scan(disabled=[dict(d, title="Click to solve the part")]))


# ---- R18b: one number format in every unit system, one sentence per outline-item state ----
NUMBER = re.compile(r"(?<![\w.:/#-])-?\d[\d,]*\.\d+(?:e[-+]?\d+)?(?![\w.:/-])")


def sig_digits(tok):
    """Significant digits of a written decimal: 0.09754 is 4, 0.1702 is 4, 12.345 is 5, 6.6e-5 is 2."""
    mant = tok.lower().split("e")[0].replace(",", "").lstrip("-").replace(".", "")
    return len(mant.lstrip("0")) or 1


def too_precise(text, limit=4):
    return [t for t in NUMBER.findall(text) if sig_digits(t) > limit and not re.fullmatch(r"\d{4}-\d\d-\d\d", t)]


def test_precision_rule_reads_numbers():
    assert too_precise("Density 0.0975437 lb/in3, mass 0.1702 lb") == ["0.0975437"]
    assert not too_precise("E 29.5 Msi, 10,730 MPa, 6.6e-5, version 0.1.2, 2026-12-16, 12:30.55")
    assert too_precise("y 12.345 in") == ["12.345"]


READ_IPS = """() => {
  const hold = (e) => [...e.querySelectorAll('input[type=text], input:not([type])')].map((i) => i.value).join(' ');
  return { text: document.body.innerText + ' ' + hold(document.body) + ' ' + [...document.querySelectorAll('[title]')].map((e) => e.getAttribute('title')).join(' ') };
}"""

@pytest.fixture(scope="module")
def ips_pages():
    """{(page, width): all text, every item of the setup list opened} with the console set to inch units."""
    tmp = Path(tempfile.mkdtemp(prefix="part-ips-"))
    parts = tmp / "parts"
    shutil.copytree(FIXTURES, parts)
    shutil.copytree(parts / "front-upright", parts / "ready-part")
    shutil.copytree(SAMPLE, parts / "ready-part", dirs_exist_ok=True)
    b = json.loads((parts / "ready-part" / "brief.json").read_text(encoding="utf-8"))
    b["part"] = "ready-part"
    (parts / "ready-part" / "brief.json").write_text(json.dumps(b), encoding="utf-8")
    with testkit.console(parts, tmp / "server.log") as base:
        out = {}
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True)
            for w in WIDTHS:
                for name, url, ready in (("report", "/report.html?p=demo-part", "body"), ("ready", "/studio.html?part=ready-part", OPEN), ("results", "/studio.html?part=demo-part", OPEN)):
                    ctx = br.new_context(viewport={"width": w, "height": 900})
                    ctx.add_init_script("try { localStorage.setItem('loop-units', 'ips'); } catch (e) {}")
                    pg = ctx.new_page()
                    pg.goto(base + url)
                    pg.wait_for_function(ready) if ready.startswith("()") else pg.wait_for_selector(ready)
                    pg.wait_for_timeout(1500)
                    texts = [pg.evaluate(READ_IPS)["text"]]
                    for _ in walk(pg, 300) if name != "report" else ():
                        texts.append(pg.evaluate(READ_IPS)["text"])
                    out[(name, w)] = " ".join(texts)
                    ctx.close()
            br.close()
        yield out


def test_inch_units_never_show_more_than_four_significant_figures(ips_pages):
    bad = [f"{n}@{w}: {t}" for (n, w), text in ips_pages.items() for t in too_precise(text)]
    assert not bad, "numbers with more than 4 significant figures in inch units:\n" + "\n".join(bad)


def test_inch_units_scan_saw_numbers(ips_pages):
    for (n, w), text in ips_pages.items():
        assert re.search(r"\d", text), f"{n}@{w}: the scan read no numbers"
    assert re.search(r"\d\s*(?:lbf|psi|ksi|Msi|lb)\b", ips_pages[("results", 1280)]), "inch units were not applied"


def _setup_keys():
    """The selection keys of the example part's own setup (names the engine uses, never words for a person)."""
    s = json.loads((FIXTURES / "demo-part" / "setup.json").read_text(encoding="utf-8"))
    return [k for k in (s.get("regions") or {}) if re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", k)]


def test_no_raw_selection_key_in_the_solved_example_or_its_report(pages):
    """R19c: no visible text on the example part page or its report shows a selection key from the part's own setup."""
    keys = _setup_keys()
    assert keys, "the example setup has no selection keys to look for"
    bad = []
    for (name, w), r in pages.items():
        if not (name.startswith("part:") or name == "report"):
            continue
        for x in r[2]["visibleText"]:
            for k in keys:
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", x["t"]):
                    bad.append(f"{name}@{w}: {x['id']} (in {x.get('up')}): {k}")
    assert not bad, "raw selection keys in text:\n" + "\n".join(bad[:12])


# ---- R20e: result and setup words ----
# One scan per part-page panel or report: the text as the sentences are BUILT (an element's own text pieces joined with nothing between
# them, as a screen reader or a copy reads a <br>), so a missing space after a full stop shows.
WORDS = r"""() => {
  const shown = (e) => { const r = e.getBoundingClientRect(); if (!r.width || !r.height) return false; for (let n = e; n && n.nodeType === 1; n = n.parentElement) { if (n.hidden || getComputedStyle(n).display === 'none' || getComputedStyle(n).visibility === 'hidden') return false; if (n.tagName === 'DETAILS' && !n.open && e.tagName !== 'SUMMARY' && !e.closest('summary')) return false; } return true; };
  const roots = [...document.querySelectorAll('#item, #tree, #pop, #bar, #under, body')];
  const out = [];
  for (const root of roots) {
    for (const e of root.querySelectorAll('*')) {
      if (root !== document.body && roots.some((o) => o !== root && o !== document.body && o.contains(root))) continue;   // a nested panel is scanned as its outer panel
      if (['SCRIPT', 'STYLE', 'OPTION', 'SELECT', 'TEXTAREA', 'NOSCRIPT'].includes(e.tagName.toUpperCase()) || e.closest('svg, code, pre, kbd') || !shown(e)) continue;
      const own = [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join('');
      const t = own.replace(/\s+/g, ' ').trim();
      if (t) out.push({ root: root === document.body ? '*page' : (root.id || root.className || root.tagName), t, joined: own.replace(/\n/g, ' '), tag: e.tagName.toLowerCase(), id: e.id || e.className || '' });
    }
  }
  return out;
}"""
UPPER = re.compile(r"\b[A-Z]{4,}(?:_[A-Z0-9]+)*\b")
UPPER_OK = {"PASS", "FAIL", "NOT", "PROVEN", "UNTRUSTED", "STEP", "SAMPLE", "NONE", "SOLVED", "SOLVE", "MESH", "AUTO", "TRUE", "FALSE", "FEA", "HTML", "JSON", "STL", "IGES", "FULL", "CHECK", "QUICK", "LOOK", "YIELD", "MPA", "DFM", "HARD", "RULE", "ASCII", "SOLIDWORKS", "ANSYS", "AISI", "ASTM", "ISO", "DIN"}
GLOSSARY = {"load case": re.compile(r"\bload steps?\b", re.I)}   # the console's one word for a concept (settled.md: "Load case", not "Load Step")
# names the user gave their own selections (setup.regions keys): they are the user's words, and criteria.exclude takes them as typed
REGION_NAMES = {k for part in (FIXTURES / "demo-part", SAMPLE) if (part / "setup.json").is_file() for k in (json.loads((part / "setup.json").read_text(encoding="utf-8")).get("regions") or {})}
REGION_NAMES |= {t for k in REGION_NAMES for t in re.split(r"_", k)}
END_RUN = re.compile(r"[a-z)%][.!?][A-Z][a-z]")                 # a sentence end with no space before the next sentence


def _sentences(t):
    """The full sentences of a text: four or more words, ending in a full stop, ? or !."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.split()) >= 4 and re.search(r"[.!?]$", s.strip())]


def word_violations(items):
    v, per = [], {}
    for x in items:
        for term, rx in GLOSSARY.items():
            if rx.search(x["t"]):
                v.append(f"term: {rx.search(x['t']).group(0)!r} where the glossary says {term!r}: {x['t'][:80]!r}")
        if END_RUN.search(x["joined"]):
            v.append(f"no space after a full stop: {END_RUN.search(x['joined']).group(0)!r} in {x['joined'][:100]!r}")
        for m in UPPER.findall(x["t"]):
            if m not in UPPER_OK and m not in REGION_NAMES:
                v.append(f"raw upper-case token {m!r}: {x['t'][:80]!r}")
        for s in _sentences(x["t"]):
            per.setdefault((x["root"], s), set()).add((x["tag"], x["id"], x["t"][:30]))
    for (root, s), where in per.items():
        if len(where) > 1 and root != "*page":   # the whole page holds several panels: only one panel may not say a sentence twice
            v.append(f"same sentence twice in {root} ({sorted(where)}): {s[:90]!r}")
    return v


@pytest.fixture(scope="module")
def word_pages():
    """{name: scan items} for the report and Studio on a solved and a set-up part, with every item of the setup list opened."""
    tmp = Path(tempfile.mkdtemp(prefix="part-words-"))
    parts = tmp / "parts"
    shutil.copytree(FIXTURES, parts)
    shutil.copytree(parts / "front-upright", parts / "ready-part")
    shutil.copytree(SAMPLE, parts / "ready-part", dirs_exist_ok=True)
    b = json.loads((parts / "ready-part" / "brief.json").read_text(encoding="utf-8"))
    b["part"] = "ready-part"
    (parts / "ready-part" / "brief.json").write_text(json.dumps(b), encoding="utf-8")
    with testkit.console(parts, tmp / "server.log") as base:
        out = {}
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True)
            for w in WIDTHS:
                def open_page(url, ready):
                    ctx = br.new_context(viewport={"width": w, "height": 900})
                    pg = ctx.new_page()
                    pg.goto(base + url)
                    pg.wait_for_function(ready) if ready.startswith("()") else pg.wait_for_selector(ready)
                    pg.wait_for_timeout(1500)
                    return ctx, pg

                ctx, pg = open_page("/report.html?p=demo-part", "#verdict:not([hidden])")
                out[("report", w)] = pg.evaluate(WORDS)
                ctx.close()
                for name, part in (("results", "demo-part"), ("ready", "ready-part")):
                    ctx, pg = open_page(f"/studio.html?part={part}", OPEN)
                    out[(name, w)] = pg.evaluate(WORDS)
                    for at in walk(pg):
                        out[(f"{name}:{at}", w)] = pg.evaluate(WORDS)
                    ctx.close()
            br.close()
        yield out


def _word_rule(word_pages, prefix):
    bad = [f"{n}@{w}: {x}" for (n, w), items in word_pages.items() for x in word_violations(items) if x.startswith(prefix)]
    assert not bad, f"{len(bad)} violation(s):\n" + "\n".join(bad[:10])


def test_word_scan_saw_the_panels(word_pages):
    names = {n for (n, w) in word_pages}
    assert {"report", "results", "ready"} <= names and {"results:setup:0", "ready:setup:0"} <= names, sorted(names)   # a card was opened
    assert all(word_pages.values()), "a scan saw no text"


def test_one_term_per_glossary_concept(word_pages):
    _word_rule(word_pages, "term")


def test_every_sentence_end_is_followed_by_a_space(word_pages):
    _word_rule(word_pages, "no space")


def test_no_raw_upper_case_token_from_setup_data(word_pages):
    _word_rule(word_pages, "raw upper")


def test_one_sentence_once_per_panel(word_pages):
    _word_rule(word_pages, "same sentence")
