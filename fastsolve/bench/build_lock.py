"""Shared workspace build lock of the bench scripts (one heavy run at a time on this PC); standard library only."""
import ctypes
import datetime
import os
import shutil
import tempfile
import time
from pathlib import Path

DEFAULT_LOCK_PATH = (Path(tempfile.gettempdir()) / "fastsolve-build.lock").as_posix()


def _pid_alive(pid) -> bool:
    """True if a process with this PID exists (Win32 OpenProcess / GetExitCodeProcess, os.kill(pid, 0) on POSIX)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k32.OpenProcess(0x1000, 0, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5      # ERROR_ACCESS_DENIED: it exists
        try:
            code = ctypes.c_ulong()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True
            return code.value == 259                 # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class BuildLock:
    """Shared workspace build lock: a directory created atomically with os.mkdir.

    Inside it, "pid" holds "<pid> <iso time> <unix time> <reason>" and "owner.txt" "<pid> <iso time>" (the
    workspace's existing lock convention). A held lock is retried every poll_s seconds; one older than stale_s
    whose owner PID is dead is moved aside and removed. The lock directory is removed on exit, only if this
    instance made it.
    """

    def __init__(self, lock_path=None, reason="", poll_s=5.0, stale_s=1800.0, timeout_s=None, verbose=False):
        if lock_path is None:
            lock_path = os.environ.get("FASTSOLVE_LOCK_PATH", DEFAULT_LOCK_PATH)
        self.path = Path(lock_path)
        self.reason = str(reason)
        self.poll_s = float(poll_s)
        self.stale_s = float(stale_s)
        self.timeout_s = timeout_s
        self.verbose = verbose
        self.acquired = False
        self.waited_s = 0.0
        self.stale_removed = 0

    @staticmethod
    def _parse_owner_text(txt: str, is_pid_file: bool = False):
        pid, ts = None, None
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if any(ln.startswith("PID=") or ln.startswith("TIME=") for ln in lines):
            for ln in lines:
                if ln.startswith("PID="):
                    try:
                        pid = int(ln.split("=", 1)[1].strip())
                    except ValueError:
                        pass
                elif ln.startswith("TIME="):
                    try:
                        ts = datetime.datetime.fromisoformat(ln.split("=", 1)[1].strip()).timestamp()
                    except ValueError:
                        pass
            return pid, ts
        tok = txt.split()
        if not tok:
            return None, None
        try:
            pid = int(tok[0])
        except ValueError:
            pid = None
        if is_pid_file and len(tok) >= 3:
            try:
                ts = float(tok[2])
            except ValueError:
                ts = None
        if ts is None and len(tok) >= 2:
            try:
                ts = datetime.datetime.fromisoformat(tok[1]).timestamp()
            except ValueError:
                ts = None
        return pid, ts

    def owner(self):
        """(pid or None, unix time or None) of the current holder, supporting file or dir locks."""
        if self.path.is_file():
            try:
                return self._parse_owner_text(self.path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                return None, None
        for fn in ("pid", "owner.txt"):
            try:
                txt = (self.path / fn).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            pid, ts = self._parse_owner_text(txt, is_pid_file=(fn == "pid"))
            if pid is not None or ts is not None:
                return pid, ts
        return None, None

    def is_stale(self) -> bool:
        pid, ts = self.owner()
        if ts is None:
            try:
                ts = self.path.stat().st_mtime
            except OSError:
                return False
        if time.time() - ts <= self.stale_s:
            return False
        return pid is None or not _pid_alive(pid)

    def _write_meta(self):
        now = time.time()
        iso = datetime.datetime.fromtimestamp(now).isoformat()
        reason = self.reason.replace("\n", " ") or "bench_am_realparts"
        (self.path / "pid").write_text(f"{os.getpid()} {iso} {now:.3f} {reason}\n", encoding="utf-8")
        (self.path / "owner.txt").write_text(f"{os.getpid()} {iso}", encoding="utf-8")

    def acquire(self):
        t0 = time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                os.mkdir(self.path)
            except FileExistsError:
                if self.is_stale():
                    aside = self.path.with_name(f"{self.path.name}.stale-{os.getpid()}-{int(time.time() * 1e3)}")
                    try:
                        os.rename(self.path, aside)
                        if aside.is_dir():
                            shutil.rmtree(aside, ignore_errors=True)
                        else:
                            aside.unlink(missing_ok=True)
                        self.stale_removed += 1
                        if self.verbose:
                            print(f"  [lock] removed stale lock {self.path}")
                    except OSError:
                        pass
                    continue
                if self.timeout_s is not None and time.time() - t0 >= float(self.timeout_s):
                    self.waited_s = time.time() - t0
                    raise TimeoutError(f"build lock {self.path} held by pid {self.owner()[0]}")
                if self.verbose and time.time() - t0 < self.poll_s:
                    print(f"  [lock] waiting for {self.path} (pid {self.owner()[0]})")
                time.sleep(self.poll_s)
                continue
            try:
                self._write_meta()
            except BaseException:
                shutil.rmtree(self.path, ignore_errors=True)
                raise
            self.acquired = True
            self.waited_s = time.time() - t0
            return self

    def release(self):
        if self.acquired:
            shutil.rmtree(self.path, ignore_errors=True)
            self.acquired = False

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False
