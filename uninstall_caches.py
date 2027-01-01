"""The caches an installed Ratchet leaves in the user's data folder. The uninstallers run this file before they remove the program.

All but the last are of the browser engine of Ratchet's own window (ratchet.run_window), and only an installed copy keeps that window's data in
<data folder>/webview, so no other Ratchet on this PC loses anything. Each is named here in full; what is not named stays: the parts and
everything beside them, settings, logs, and in the window's data what the user chose last (Local Storage), cookies and sign-ins.
A data folder that the user chose (RATCHET_HOME) is left as it is.
Libraries also keep files outside: matplotlib its font list, ezdxf ~/.cache/ezdxf, FLTK (Gmsh) fltk.org. Other programs use the same ones: they stay."""
import os
import shutil
import sys
import time
from pathlib import Path

import contract

CACHES = tuple("webview/" + n for n in (
    # Windows (WebView2)
    "EBWebView/Default/Cache", "EBWebView/Default/Code Cache", "EBWebView/Default/GPUCache", "EBWebView/Default/DawnWebGPUCache", "EBWebView/Default/DawnGraphiteCache",
    "EBWebView/GPUPersistentCache", "EBWebView/ShaderCache", "EBWebView/component_crx_cache", "EBWebView/extensions_crx_cache",
    "EBWebView/BrowserMetrics", "EBWebView/Subresource Filter", "EBWebView/Speech Recognition", "EBWebView/hyphen-data",  # downloaded again when missing
    # Linux (WebKitGTK, the folders pywebview gives it)
    "cache", "domcache")) + ("gpu-cache",)  # the kernels of the GPU program, built by the driver of the card (solvers.Gpu.env)
CHOSEN = ("PARTS_DIR", "RATCHET_SOLVER_DIR", "ENGINE_LOCK", "RATCHET_CCX")  # other places the user may have set


def paths():
    """The caches that are there. None when the user chose the data folder; none that is a link, or that has a place the user chose in it."""
    if os.environ.get("RATCHET_HOME"): return []
    home = contract.data_home().resolve(); chosen = [Path(os.environ[k]).resolve() for k in CHOSEN if os.environ.get(k)]
    found = [home / n for n in CACHES]
    return [p for p in found if p.is_dir() and p.resolve() == p and not any(c.is_relative_to(p) for c in chosen)]


def remove(wait_s=5):
    """Removes them. The window's own processes end a moment after Ratchet and hold their files until then."""
    end = time.monotonic() + wait_s
    while left := paths():
        for p in left: shutil.rmtree(("\\\\?\\" if os.name == "nt" else "") + str(p), ignore_errors=True)  # \\?\: names deeper than 260 characters
        if time.monotonic() > end: break
        time.sleep(0.3)
    return paths()


if __name__ == "__main__":
    sys.exit(1 if remove() else 0)
