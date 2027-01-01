"""The report page in a real Chromium (Playwright): one verdict, one type scale, figures that fit and share a width, one table style,
no blank bands in a drawn plot, the zip's own note; and the Barlow font files every page uses.
Run: python -m pytest -q tests/test_report_page.py   (needs playwright + chromium; skipped without them)
"""
import io
import json
import re
import shutil
import struct
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pytest
import testkit

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

APP = Path(__file__).resolve().parents[1]
STATIC = APP / "console" / "static"
FIXTURES = APP / "console" / "fixtures"
PIXI_PY = testkit.pixi_python()
WIDTHS = (1280, 1440, 1920)


@pytest.fixture()
def rig():
    """A console of its own with a copy of the fixture parts; yields (address, browser, parts folder)."""
    tmp = Path(tempfile.mkdtemp(prefix="report-page-"))
    parts = tmp / "parts"
    shutil.copytree(FIXTURES, parts)
    with testkit.console(parts, tmp / "s.log") as base:
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True)
            yield base, br, parts
            br.close()


def _page(rig, url, w, h=900):
    base, br, _ = rig
    pg = br.new_context(viewport={"width": w, "height": h}).new_page()
    pg.goto(base + url)
    pg.wait_for_timeout(1800)
    return pg


def report_page(rig, w=1440):
    pg = _page(rig, "/report.html?p=demo-part", w)
    pg.wait_for_selector("#verdict:not([hidden])", timeout=20000)
    return pg


def test_verdict_is_shown_once_not_as_a_banner_plus_an_overall_card(rig):
    """UX-1022: the banner carries the verdict, so the summary has no 'Overall' row repeating it (a pass and a fail)."""
    _, _, parts = rig
    for passed in (True, False):
        f = parts / "demo-part" / "results.json"
        r = json.loads(f.read_text(encoding="utf-8"))
        r["pass"] = passed
        if not passed and r.get("sf"): r["sf"]["value"] = 0.5
        f.write_text(json.dumps(r), encoding="utf-8")
        pg = report_page(rig)
        banner = pg.inner_text("#verdict")
        dts = pg.evaluate("() => [...document.querySelectorAll('#sum dt')].map((e) => e.textContent.trim())")
        assert re.search(r"PASS|FAIL", banner), (passed, banner)
        assert "Overall" not in dts, (passed, dts)


@pytest.mark.skipif(not PIXI_PY, reason="the pictures are drawn with the pixi environment")
def test_plots_have_no_wide_blank_bands(rig):
    """UX-1016 leftover: a result picture drawn now has a small share of blank rows between its first and last drawn row."""
    _, _, parts = rig
    pd = parts / "demo-part"
    script = ("import sys; sys.path.insert(0, sys.argv[1]); import pics; print(pics._run_tag(sys.argv[2], 'fine', ('sf',)))")
    out = subprocess.run([PIXI_PY, "-c", script, str(APP), str(pd)], capture_output=True, text=True, timeout=150)
    assert "fine-sf.png" in out.stdout, out.stdout + out.stderr
    pg = report_page(rig)
    pg.wait_for_selector("img.repimg", timeout=15000)
    share = pg.evaluate("""async () => {
      const im = [...document.querySelectorAll('img.repimg')].find((i) => /fine-sf/.test(i.src)); if (!im) return -1;
      await im.decode().catch(() => 0);
      const c = document.createElement('canvas'); c.width = im.naturalWidth; c.height = im.naturalHeight;
      const x = c.getContext('2d', { willReadFrequently: true }); x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); x.drawImage(im, 0, 0);
      const d = x.getImageData(0, 0, c.width, c.height).data, ink = [];
      for (let y = 0; y < c.height; y++) { let on = false; for (let k = 0; k < c.width; k++) { const i = (y * c.width + k) * 4; if (d[i] < 245 || d[i + 1] < 245 || d[i + 2] < 245) { on = true; break; } } ink.push(on); }
      const a = ink.indexOf(true), b = ink.lastIndexOf(true); return ink.slice(a, b).filter((v) => !v).length / c.height; }""")
    assert 0 <= share < 0.25, share


def test_zip_without_a_report_says_so_on_the_report_page(rig):
    """The zip button's tooltip says what the zip holds: with no report.md in it, the report page says there is no written report."""
    base, br, parts = rig
    pd = parts / "demo-part"
    (pd / "report.md").unlink()
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(base + "/api/parts/demo-part/deliverable.zip").read()))
    assert not any(n.endswith("/report.md") for n in z.namelist())
    pg = _page(rig, "/report.html?p=demo-part", 1440)
    pg.wait_for_timeout(1200)
    title = pg.get_attribute("#zip", "title") or ""
    assert re.search(r"no written report", title, re.I), title


REPORT = r"""() => {
  const px = (e) => parseFloat(getComputedStyle(e).fontSize);
  const body = document.getElementById('body'), vis = (e) => e.getBoundingClientRect().width > 0;
  const p = body.querySelector('#rec p');
  return { vh: innerHeight, bodyPx: px(p), h: [...body.querySelectorAll('h2, h3, h4, h5')].filter(vis).map((e) => ({ t: e.textContent.trim(), px: px(e), tag: e.tagName })),
    h1: px(document.querySelector('.rp h1')),
    caps: [...body.querySelectorAll('.rampnote, figcaption, .repcap')].filter(vis).map((e) => px(e)),
    imgs: [...body.querySelectorAll('img.repimg')].filter((e) => vis(e) && !e.closest('.rf-worst')).map((e) => ({ src: e.getAttribute('src'), w: e.getBoundingClientRect().width, h: e.getBoundingClientRect().height, nw: e.naturalWidth, nh: e.naturalHeight })),
    doc: [document.documentElement.scrollWidth, document.documentElement.clientWidth] };
}"""
CONSOLE_SCALE = (12, 13, 14, 16, 18, 20, 24, 28)


def test_report_page_has_one_type_scale_and_figures_that_fit(rig):
    """R19m / UX-984, at 1280/1440/1920: a heading per section (never one 'Analysis' over everything), headings, body and captions on the
    console's size scale (section heading > body >= caption), every picture (old pictures on disk too) shown at 1/PIC_DENSITY of its pixels so
    its drawn text lands at pics.FIG_PT * 96/72 px, below the body text, and no figure taller than the viewport."""
    density = float(re.search(r"export const PIC_DENSITY = ([\d.]+);", (STATIC / "md.js").read_text(encoding="utf-8")).group(1))
    base, br, _ = rig
    for w in WIDTHS:
        pg = br.new_context(viewport={"width": w, "height": 900}).new_page()
        pg.goto(f"{base}/report.html?p=demo-part")
        pg.wait_for_selector("#body h3, #body h4")
        pg.wait_for_function("() => { const im = [...document.querySelectorAll('#body img.repimg')]; return im.length >= 3 && im.every((i) => i.complete && i.dataset.sized); }")
        m = pg.evaluate(REPORT)
        where = f"report@{w}"
        names = [h["t"] for h in m["h"]]
        assert len(m["h"]) >= 4 and "Analysis" not in names, f"{where}: sections must have their own headings, got {names}"
        assert {"Loads and supports", "Mesh", "Results", "Raw values", "Equilibrium"} <= set(names), f"{where}: {names}"
        for h in m["h"]:
            assert h["px"] in CONSOLE_SCALE and h["px"] >= m["bodyPx"] and h["px"] < m["h1"], f"{where}: heading {h} is off the scale (body {m['bodyPx']}, h1 {m['h1']})"
        assert max(h["px"] for h in m["h"]) > m["bodyPx"], f"{where}: section headings are not larger than the body text"
        assert all(c <= m["bodyPx"] for c in m["caps"]), f"{where}: a caption is larger than the body text: {m['caps']}"
        assert len(m["imgs"]) >= 2, f"{where}: pictures missing"
        for i in m["imgs"]:
            assert i["h"] <= m["vh"], f"{where}: figure {i['src']} is {i['h']:.0f} px tall in a {m['vh']} px viewport"
            # R20b: sibling plots share the widest one's width, and a picture wider than its column shrinks to it, so one may be up to 4 percent off 1/density (13 px text reads as 12.5)
            assert abs(i["w"] - i["nw"] / density) < max(1.5, 0.04 * i["w"]), f"{where}: {i['src']} shows {i['w']:.0f} px wide, not 1/{density:g} of its {i['nw']} px (its drawn text would be off the type scale)"
        assert m["doc"][0] <= m["doc"][1], f"{where}: the page scrolls sideways"


@pytest.mark.parametrize("w", WIDTHS)
def test_report_figures_share_one_width_and_tables_one_style(rig, w):
    """UX-1016 / 1022 / 1023: sibling plots are one width, the one picture of page 1 has the whole page; every table header is one font; PASS in a table is the same pill as elsewhere."""
    pg = _page(rig, "/report.html?p=demo-part", w)
    pg.wait_for_function("() => { const im = [...document.querySelectorAll('#body img.repimg')]; return im.length >= 3 && im.every((i) => i.complete && i.dataset.sized); }")
    m = pg.evaluate("""() => ({ w: [...document.querySelectorAll('#body img.repimg')].filter((i) => !i.closest('.rf-worst')).map((i) => Math.round(i.getBoundingClientRect().width)),
      th: [...new Set([...document.querySelectorAll('#body th')].map((t) => getComputedStyle(t).fontFamily))],
      bare: [...document.querySelectorAll('#body td')].filter((t) => /^(PASS|FAIL)$/i.test(t.textContent.trim()) && !t.querySelector('.badge')).length })""")
    assert len(m["w"]) >= 2 and max(m["w"]) - min(m["w"]) <= 1, f"report@{w}: plots are {m['w']} px wide"
    assert len(m["th"]) == 1, f"report@{w}: table headers use {m['th']}"
    assert m["bare"] == 0, f"report@{w}: a PASS/FAIL cell is plain text"
    pg.context.close()


def _woff2_tags(path):
    """Table tags of a WOFF2 file, read from its (uncompressed) table directory."""
    known = [t.replace("_", " ") for t in (
        "cmap head hhea hmtx maxp name OS/2 post cvt_ fpgm glyf loca prep CFF_ VORG EBDT EBLC gasp hdmx kern LTSH PCLT "
        "VDMX vhea vmtx BASE GDEF GPOS GSUB EBSC JSTF MATH CBDT CBLC COLR CPAL SVG_ sbix acnt avar bdat bloc bsln cvar "
        "fdsc feat fmtx fvar gvar hsty just lcar mort morx opbd prop trak Zapf Silf Glat Gloc Feat Sill").split()]
    d = path.read_bytes()
    assert d[:4] == b"wOF2"
    n = struct.unpack(">H", d[12:14])[0]
    pos, tags = 48, []

    def base128():
        nonlocal pos
        v = 0
        while True:
            c = d[pos]; pos += 1
            v = (v << 7) | (c & 0x7F)
            if not c & 0x80:
                return v
    for _ in range(n):
        flags = d[pos]; pos += 1
        idx, version = flags & 0x3F, flags >> 6
        if idx == 63:
            tag = d[pos:pos + 4].decode("latin1"); pos += 4
        else:
            tag = known[idx]
        base128()   # origLength
        if (tag in ("glyf", "loca") and version == 0) or (tag not in ("glyf", "loca") and version != 0):
            base128()   # transformLength
        tags.append(tag)
    return tags


@pytest.mark.parametrize("name", ["barlow-400", "barlow-500", "barlow-600", "barlow-semi-condensed-500", "barlow-semi-condensed-600", "barlow-semi-condensed-700"])
def test_barlow_files_carry_no_hinting(name):
    """Hinting snaps the dot of a lowercase i onto its stem in medium-weight control text ('ArchIve'): the font files ship unhinted."""
    tags = _woff2_tags(STATIC / f"{name}.woff2")
    assert "glyf" in tags
    for t in ("fpgm", "prep", "cvt "):
        assert t not in tags, f"{name}.woff2 still carries hinting table {t!r}"
