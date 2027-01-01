"""About (version, the licences of the parts used and where their source is) and the text of a problem report (Gap 22).
The report holds the version, the system and the last error lines of the logs, with names, paths and part data taken out.
Nothing is sent anywhere: the user reads it and copies it."""
import getpass
import json
import os
import platform
import re
import socket
import sys
from importlib import metadata
from pathlib import Path

import contract
import settings

APP = Path(__file__).resolve().parent
SOURCE = "https://github.com/ratchet-design/ratchet"
PARTS = (  # name, licence, source, the Python package that says its version
    ("CalculiX", "GPL-2.0-or-later", "https://www.dhondt.de", None),
    ("Gmsh", "GPL-2.0-or-later", "https://gmsh.info", "gmsh"),
    ("Open CASCADE Technology", "LGPL-2.1 with exception", "https://dev.opencascade.org", None),
    ("OCP (cadquery-ocp)", "Apache-2.0", "https://github.com/CadQuery/OCP", "cadquery-ocp-novtk"),
    ("build123d", "Apache-2.0", "https://github.com/gumyr/build123d", "build123d"),
    ("Python", "PSF-2.0", "https://www.python.org", None),
    ("NumPy", "BSD-3-Clause", "https://numpy.org", "numpy"),
    ("SciPy", "BSD-3-Clause", "https://scipy.org", "scipy"),
    ("Matplotlib", "Matplotlib licence (PSF-based)", "https://matplotlib.org", "matplotlib"),
    ("Shapely", "BSD-3-Clause", "https://github.com/shapely/shapely", "shapely"),
    ("psutil", "BSD-3-Clause", "https://github.com/giampaolo/psutil", "psutil"),
    ("Pillow", "MIT-CMU", "https://github.com/python-pillow/Pillow", "pillow"),
    ("MCP Python SDK", "MIT", "https://github.com/modelcontextprotocol/python-sdk", "mcp"),
    ("pywebview", "BSD-3-Clause", "https://github.com/r0x0r/pywebview", "pywebview"),
    ("resvg-py", "MIT", "https://github.com/baseplate-admin/resvg-py", "resvg_py"),
    ("three.js", "MIT", "https://github.com/mrdoob/three.js", None),
    ("xterm.js", "MIT", "https://github.com/xtermjs/xterm.js", None),
    ("Barlow", "OFL-1.1", "https://github.com/jpt/barlow", None),
    ("Roboto Mono", "OFL-1.1", "https://github.com/googlefonts/RobotoMono", None),
)
KEEP = 60  # log lines in a report
PRIVATE_SETTINGS = ("company", "author")  # names of people and firms: never in a report


def version_of(package):
    try: return metadata.version(package)
    except metadata.PackageNotFoundError: return None


def about():
    """What GET /api/about answers."""
    parts = []
    for name, licence, source, package in PARTS:
        v = version_of(package) if package else platform.python_version() if name == "Python" else settings.ccx()["version"] if name == "CalculiX" else None
        parts.append({"name": name, "version": v, "licence": licence, "source": source})
    import meshers, solvers  # they load numpy, which the parts list does not wait for
    for x in (solvers.external()[0], meshers.external()[0]):
        if x: parts.append({"name": x.name, "version": x.version or None, **({"licence": "GPL-3.0-or-later", "source": SOURCE} if x.name.startswith("Ratchet ") else {"licence": "see its own documents", "source": None})})
    return {"name": "Ratchet", "version": contract.version(), "licence": "GPL-3.0-or-later", "source": SOURCE, "programs": settings.programs(), "parts": parts,
            "note": "Ratchet is free software and comes with no warranty. The full licence texts are installed with each part."}


def private_words(parts_dir):
    """What must not leave with a report: this PC's user and name, the company and author of the settings, every part's id
    and title, and the names a setup gives."""
    words = {Path.home().name, socket.gethostname()}
    for key in PRIVATE_SETTINGS:
        try: words.add(str(settings.value(key)[0] or ""))
        except (OSError, ValueError): pass
    try: words.add(getpass.getuser())
    except (OSError, KeyError, ImportError): pass
    for pd in (parts_dir.iterdir() if parts_dir.is_dir() else []):
        if not pd.is_dir(): continue
        words.add(pd.name)
        for name in ("brief.json", "setup.json"):
            try: data = json.loads((pd / name).read_text(encoding="utf-8"))
            except (OSError, ValueError): continue
            if not isinstance(data, dict): continue
            if name == "brief.json": words.add(str(data.get("title") or "")); words.add(str(data.get("objective") or "")); continue
            for key, v in data.items():
                if key in ("regions", "probes") and isinstance(v, dict): words.update(map(str, v))
                elif isinstance(v, list): words.update(str(i["name"]) for i in v if isinstance(i, dict) and i.get("name"))
                elif isinstance(v, dict) and v.get("name"): words.add(str(v["name"]))
    return sorted((w for w in words if len(w) > 1 or w.isupper()), key=len, reverse=True)  # the longest first: a title before the word inside it


def scrub(text, words):
    """One line of a message: paths, quoted text, e-mail addresses, private words and numbers out."""
    text = re.sub(r"(?:[A-Za-z]:[\\/]|\\\\|(?<![\w<.])/(?=[\w.~-]+/))[^\"'\n]*", "<path>", text)
    text = re.sub(r"(?<![A-Za-z])'[^'\n]*'(?![A-Za-z])|\"[^\"\n]*\"", "'...'", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "<email>", text)
    for w in words: text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])", "<name>", text, flags=re.I if len(w) > 2 else 0)
    return re.sub(r"(?<![A-Za-z_])\d+(?:[.,]\d+)*(?:e[+-]?\d+)?", "N", text)[:200]


def error_lines(log, words):
    """The tracebacks, errors and warnings of one log, scrubbed. Frames of Ratchet and its libraries keep file, line and
    function; those of anything else (a part's script) keep nothing of it. Every other line is left out."""
    ours = tuple(str(p).replace("\\", "/").lower() for p in (APP, Path(sys.prefix)))
    out = []
    for line in log.splitlines():
        if m := re.match(r'\s*File "(.+?)", line (\d+)(?:, in (\S+))?', line):
            path = m.group(1).replace("\\", "/"); low = path.lower()
            mine = (low.startswith(ours) or "site-packages" in low) and "/parts/" not in low
            out.append(f'  File "{path.rsplit("/", 1)[-1]}", line {m.group(2)}, in {m.group(3)}' if mine else "  File <other>")
        elif line.startswith("Traceback (most recent call last)"): out.append(line.strip())
        elif m := re.match(r"((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Interrupt|Exit|Warning|Hit))(?::\s*(.*))?$", line):
            out.append(m.group(1) + (f": {scrub(m.group(2), words)}" if m.group(2) else ""))
        elif re.search(r"\bERROR\b|\bWARNING\b|^\[jobs\]", line): out.append(scrub(line.strip(), words))
    return out


def tail(path, size=200_000):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - size))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def report(parts_dir):
    """The text a user copies into a problem report."""
    words = private_words(parts_dir)
    try:
        import psutil; ram = f"{psutil.virtual_memory().total / 1e9:.0f} GB memory"
    except Exception: ram = "memory unknown"
    import meshers, solvers  # they load numpy, which the parts list does not wait for
    ccx = settings.ccx()
    runs = sorted((p for p in parts_dir.glob("*/.mcp/engine.out")), key=lambda p: p.stat().st_mtime)[-2:] if parts_dir.is_dir() else []
    lines = [f"Ratchet {contract.version()} ({'installed' if (APP.parent / 'install.json').is_file() else 'from source'})",
             f"{platform.system()} {platform.release()} ({platform.version()}), {platform.machine()}, {os.cpu_count()} processors, {ram}",
             f"Python {platform.python_version()}; CalculiX {ccx['version'] or ('found' if ccx['found'] else 'NOT FOUND')}" + "".join(f"; {x.title}" for x in (solvers.external()[0], meshers.external()[0]) if x),
             "Settings: " + ", ".join(f"{k}={'<set>' if settings.value(k)[0] else None}" if k in PRIVATE_SETTINGS else f"{k}={settings.value(k)[0]}" for k in settings.KEYS)]
    for title, log in [("Program log", tail(contract.data_home() / "logs" / "ratchet.log"))] + [(f"Run log {i + 1}", tail(p)) for i, p in enumerate(reversed(runs))]:
        if found := error_lines(log, words)[-KEEP:]: lines += ["", f"{title}:"] + found
    if len(lines) == 4: lines += ["", "No errors or warnings in the logs."]
    return "\n".join(lines) + "\n"
