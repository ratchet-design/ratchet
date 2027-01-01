"""The uninstallers' cache list on a made-up home folder: the caches go, everything else stays. Usage (from app/): python tests/test_uninstall_caches.py"""
import os, subprocess, sys, tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP)); import uninstall_caches as U
STAY = [f"RatchetDesign/{n}" for n in ("parts/bracket/setup.json", "parts/bracket/results.json", "parts/bracket/cache/a", "parts/.run-history.json", "settings.json", "engine.lock", "live.log", "logs/ratchet.log", "solver/external.json", "cache/mine",
        "webview/EBWebView/Local State", "webview/EBWebView/Default/Local Storage/leveldb/1.log", "webview/EBWebView/Default/Network/Cookies", "webview/EBWebView/Default/Login Data", "webview/localstorage/a", "webview/cookies", "webview/mine.txt")] + [
        ".cache/ezdxf/font_manager_cache.json", ".cache/matplotlib/fontlist.json", "AppData/Local/matplotlib/fontlist.json", "AppData/Local/fltk.org/fltk.prefs", "AppData/Roaming/pywebview/EBWebView/Default/Cache/other", "chosen/webview/cache/a"]


def files(root): return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_uninstall_takes_the_caches_and_nothing_else():
    with tempfile.TemporaryDirectory(prefix="uninstall-") as tmp:
        home = Path(tmp).resolve(); gone = [f"RatchetDesign/{c}/deep/f" for c in U.CACHES]
        for n in STAY + gone: (home / n).parent.mkdir(parents=True, exist_ok=True); (home / n).write_text("x")
        env = {k: v for k, v in os.environ.items() if k not in ("RATCHET_HOME", *U.CHOSEN)} | {"HOME": str(home), "USERPROFILE": str(home), "LOCALAPPDATA": str(home / "AppData/Local"), "APPDATA": str(home / "AppData/Roaming")}
        run = lambda **e: subprocess.run([sys.executable, str(APP / "uninstall_caches.py")], env=env | e, timeout=30).returncode  # as the uninstallers call it
        assert run(RATCHET_HOME=str(home / "chosen")) == 0 and files(home) == sorted(STAY + gone)  # a folder the user chose
        kept = "RatchetDesign/webview/cache/deep/f"
        assert run(PARTS_DIR=str(home / "RatchetDesign/webview/cache/deep")) == 0 and files(home) == sorted(STAY + [kept])  # parts in there
        assert run() == 0 and files(home) == sorted(STAY)
        assert run() == 0  # nothing left to do


if __name__ == "__main__": test_uninstall_takes_the_caches_and_nothing_else(); print("PASS")
