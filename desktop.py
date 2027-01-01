"""What Ratchet asks of the desktop (Windows and Linux): the PC stays awake while a run is going and says when it ends
(Gap 20), and Ratchet's own name and icon instead of Python's. Everything here is extra: none of it may stop a run or a
window, so a system that cannot do it is left alone."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path

import contract
import settings

APP = Path(__file__).resolve().parent
APP_ID = "Ratchet.Design"  # Windows: windows, the taskbar and notices of one application
NOTICE_MIN_S = 30  # a run this short ends while its user still watches: no notice
TOAST = r"""[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$t = $x.GetElementsByTagName('text')
$t.Item(0).AppendChild($x.CreateTextNode($env:RATCHET_TOAST_TITLE)) > $null
$t.Item(1).AppendChild($x.CreateTextNode($env:RATCHET_TOAST_BODY)) > $null
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:RATCHET_TOAST_APP).Show([Windows.UI.Notifications.ToastNotification]::new($x))"""
QUIET = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
CLOSE_ASK = "A run is still going. If you close Ratchet now, the run may be stopped and its result lost. Close anyway?"


def runs_going(url):
    """How many parts of the console at url have a run queued or solving; 0 when it does not answer (nothing left to protect)."""
    try:
        with urllib.request.urlopen(f"{url}/api/running", timeout=5) as r:
            return len(json.load(r)["runs"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def keep_awake():
    """No sleep until this process ends (the screen may still turn off)."""
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; the system drops it with the thread
        elif exe := shutil.which("systemd-inhibit"):  # tail ends, and the lock with it, when this process does
            subprocess.Popen([exe, "--what=sleep:idle", "--who=Ratchet", "--why=A run is going", "--mode=block", "tail", f"--pid={os.getpid()}", "-f", "/dev/null"], **QUIET)
    except (OSError, AttributeError):
        pass


def icon_file():
    """Ratchet's .ico: the installed copy's, else one made from the logo in the data folder. None when neither can be."""
    for p in (APP.parent / "ratchet.ico", contract.data_home() / "ratchet.ico"):
        if p.is_file(): return p
    try:
        from PIL import Image
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.open(APP / "docs" / "ratchet-logo.png").save(p, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
        return p
    except (OSError, ImportError, ValueError):
        return None


def set_app_id():
    """Before the first window (Windows): the taskbar groups Ratchet's windows as Ratchet, not as Python."""
    if os.name != "nt": return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except (OSError, AttributeError):
        pass


def register():
    """The name and icon Windows shows for APP_ID on a notice (the user's own registry, one key)."""
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\AppUserModelId\{APP_ID}") as key:
        winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, "Ratchet")
        if ico := icon_file(): winreg.SetValueEx(key, "IconUri", 0, winreg.REG_SZ, str(ico))


def set_window_icon(hwnd):
    """Ratchet's icon on a window made by someone else (the app window)."""
    if os.name != "nt" or not (ico := icon_file()): return
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.WinDLL("user32")
        u.LoadImageW.restype = wintypes.HANDLE
        u.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]
        u.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        for big, size in ((1, 48), (0, 16)):  # WM_SETICON big and small, from the file (0x10 = LR_LOADFROMFILE)
            if h := u.LoadImageW(None, str(ico), 1, size, size, 0x10): u.SendMessageW(hwnd, 0x80, big, h)
    except (OSError, AttributeError):
        pass


def brand_tk(root):
    """A Tk window of Ratchet: its icon; on Linux the clam theme on white instead of Tk's grey."""
    try:
        if os.name == "nt":
            if ico := icon_file(): root.iconbitmap(default=str(ico))
        else:
            from tkinter import PhotoImage, ttk
            style = ttk.Style(root); style.theme_use("clam"); style.configure(".", background="white"); root.configure(background="white")
            root.iconphoto(True, PhotoImage(master=root, file=str(APP / "docs" / "ratchet-logo.png")))
    except Exception:  # a Tk without clam or PNG: its default look
        pass


def notify(title, body):
    """A notice from the system. Does not wait for it."""
    try:
        if os.name == "nt":
            register()
            exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"  # 5.1: it alone reaches the WinRT types
            env = dict(os.environ, RATCHET_TOAST_TITLE=title, RATCHET_TOAST_BODY=body, RATCHET_TOAST_APP=APP_ID)  # as variables: no text of a part is read as script
            subprocess.Popen([str(exe), "-NoProfile", "-NonInteractive", "-Command", TOAST], env=env, creationflags=subprocess.CREATE_NO_WINDOW, **QUIET)
        elif exe := shutil.which("notify-send"):
            icon = str(APP / "docs" / "ratchet-logo.png")
            subprocess.Popen([exe, "--app-name=Ratchet", f"--icon={icon}", "--", title, body], **QUIET)
    except OSError:
        pass


# ---- the Linux window (GTK and WebKit from the environment): what a desktop and `conda activate` would have set, the
# window's name, its place, and one window per user. Windows has all of this from WebView2 and its launcher.


def window_env(prefix=sys.prefix):
    """Before the window is made. The environment's WebKit finds no graphics driver for its faster drawing path and its page process
    crashes, so that path is off. Its GTK dialogs need their settings schemas, which the environment ships uncompiled: they come
    after the system's own, which win where there are any."""
    os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")
    try:  # the GTK the window is made with, said before the first import
        import gi
        gi.require_version("Gtk", "3.0")
        gi.require_version("Gdk", "3.0")
    except (ImportError, ValueError):
        pass
    share = os.path.join(prefix, "share")
    schemas = os.path.join(share, "glib-2.0", "schemas")
    compiler = os.path.join(prefix, "bin", "glib-compile-schemas")
    if os.path.isfile(compiler) and not os.path.isfile(os.path.join(schemas, "gschemas.compiled")):
        try:
            subprocess.run([compiler, schemas], timeout=60, **QUIET)
        except (OSError, subprocess.SubprocessError):
            pass
    dirs = (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
    if share not in dirs:
        os.environ["XDG_DATA_DIRS"] = ":".join(dirs + [share])


# how pywebview makes the page's side of a Python function, and the same thing without compiling a string
PYWEBVIEW_FUNCTION = "new Function(\n        sanitize_params(params),\n        funcBody\n      )"
PLAIN_FUNCTION = """(function (name) {
        return function () {
          var id = (Math.random() + "").substring(2);
          var promise = new Promise(function (resolve, reject) { window.pywebview._checkValue(name, resolve, reject, id); });
          window.pywebview._jsApiCallback(name, Array.prototype.slice.call(arguments), id);
          return promise;
        };
      })(funcName)"""


def keep_page_policy(window):
    """The page's content policy forbids running a string as code, and WebKitGTK holds pywebview to it: the function it makes
    in the page (new Function) never appears and its answer (eval) never arrives, so the terminal pane has no token. The
    policy stays; pywebview is given plain code. Windows' WebView2 lets both through."""
    window.evaluate_js = lambda script, callback=None: window.run_js(script)  # only the answers to the page go through it here
    try:
        from webview import util
    except ImportError:
        return
    load = util.load_js_files

    def without_eval(window, platform):
        code, finish = load(window, platform)
        return code.replace(PYWEBVIEW_FUNCTION, PLAIN_FUNCTION), finish
    util.load_js_files = without_eval


def stop_on_signals(stop):
    """Once the window is up. While GTK's loop runs, Python's own signal handlers do not, so a stop signal (log out, an
    update, Ctrl+C) would leave the window open. GLib hears it instead; one that comes again changes nothing."""
    from gi.repository import GLib

    def heard(*_):
        stop()
        return True
    for s in (signal.SIGTERM, signal.SIGINT):
        GLib.unix_signal_add(GLib.PRIORITY_HIGH, s, heard)


def download_folder(named):
    """Where a save dialog starts: the folder the desktop names for downloads, else ~/Downloads, else the home folder."""
    return next((f for f in (named, str(Path.home() / "Downloads")) if f and os.path.isdir(f)), str(Path.home()))


def save_downloads():
    """Once the window is up. pywebview's Save As on Linux raises where the account names no Downloads folder, so no dialog
    comes and the file lands unannounced in the home folder; and WebKit drops a download onto a file that is there, also
    after the user agreed to replace it. Both are the one handler's, which this one replaces."""
    try:
        from gi.repository import GLib, Gtk
        from webview.platforms.gtk import BrowserView
    except ImportError:
        return

    def ask_where(view, download, name):
        dialog = Gtk.FileChooserDialog(title=view.localization["global.saveFile"], transient_for=view.window,
                                       action=Gtk.FileChooserAction.SAVE)
        dialog.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_SAVE, Gtk.ResponseType.OK)
        dialog.set_do_overwrite_confirmation(True)
        dialog.set_current_folder(download_folder(GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_DOWNLOAD)))
        dialog.set_current_name(name)
        if dialog.run() == Gtk.ResponseType.OK:
            download.set_allow_overwrite(True)
            download.set_destination(GLib.filename_to_uri(dialog.get_filename(), None))
        else:
            download.cancel()
        dialog.destroy()
        return True
    BrowserView.on_download_decide_destination = ask_where


def window_name():
    """The window belongs to "Ratchet", not to "ratchet.py": the taskbar and the menu entry (StartupWMClass) go by this."""
    try:
        from gi.repository import Gdk, GLib
        GLib.set_prgname("Ratchet")
        Gdk.set_program_class("Ratchet")
    except Exception:
        pass


PORTAL_BUS = None  # kept for the life of the window: a connection nobody holds is closed, and hears no more changes


def follow_dark():
    """WebKitGTK takes light or dark from the GTK theme's name alone; GNOME's and KDE's dark setting is told by the desktop portal."""
    try:
        from gi.repository import Gio, GLib, Gtk
        portal = ("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop", "org.freedesktop.portal.Settings")

        def apply(value):  # 1 = prefer dark, 2 = prefer light, 0 = no preference
            if value: Gtk.Settings.get_default().props.gtk_application_prefer_dark_theme = value == 1

        def changed(bus, sender, path, interface, signal, params):
            namespace, key, value = params.unpack()
            if (namespace, key) == ("org.freedesktop.appearance", "color-scheme"): apply(value)
        global PORTAL_BUS
        PORTAL_BUS = bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        bus.signal_subscribe(portal[0], portal[2], "SettingChanged", portal[1], None, Gio.DBusSignalFlags.NONE, changed)
        ask = GLib.Variant("(ss)", ("org.freedesktop.appearance", "color-scheme"))
        apply(bus.call_sync(*portal, "Read", ask, None, Gio.DBusCallFlags.NONE, 1000, None).unpack()[0])
    except Exception:  # no portal (a bare window manager): the GTK theme decides
        pass


def place_file():
    return contract.data_home() / "window.json"


def window_place(screens):
    """create_window's arguments for where and how large the window was left. screens: (x, y, width, height) of each
    monitor. A place that is on none of them (a monitor was unplugged) is forgotten, the size stays."""
    try:
        p = json.loads(place_file().read_text(encoding="utf-8"))
        kw = {"width": max(900, int(p["width"])), "height": max(600, int(p["height"])), "maximized": bool(p.get("maximized"))}
        x, y = int(p["x"]), int(p["y"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if screens and any(sx <= x + kw["width"] // 2 < sx + sw and sy <= y + 20 < sy + sh for sx, sy, sw, sh in screens):
        kw["x"], kw["y"] = x - screens[0][0], y - screens[0][1]  # pywebview counts from the first monitor
    return kw


def screens():
    try:
        from gi.repository import Gdk
        display = Gdk.Display.get_default()
        return [(g.x, g.y, g.width, g.height) for g in (display.get_monitor(i).get_geometry() for i in range(display.get_n_monitors()))]
    except Exception:
        return []


def save_place(gtk_window):
    """As the window closes. A maximized window keeps the size it has when it is not."""
    try:
        if gtk_window.is_maximized():
            try: p = json.loads(place_file().read_text(encoding="utf-8"))
            except (OSError, ValueError): p = {"width": 1280, "height": 860, "x": 0, "y": 0}
            p["maximized"] = True
        else:
            (x, y), (w, h) = gtk_window.get_position(), gtk_window.get_size()
            p = {"width": w, "height": h, "x": x, "y": y, "maximized": False}
        place_file().parent.mkdir(parents=True, exist_ok=True)
        place_file().write_text(json.dumps(p), encoding="utf-8")
    except Exception:  # never in the way of closing
        pass


def window_socket(port):
    """Where the open window of the console on this port listens: in the user's own run folder, which others cannot enter."""
    run = os.environ.get("XDG_RUNTIME_DIR")
    return str(Path(run) / f"ratchet-{port}.sock") if run else str(contract.data_home() / f"window-{port}.sock")


def front_window(port, wait_s=30):
    """A second start: asks the Ratchet window that is open to come forward. True when it did. False when there is none;
    one that is closing is waited for, so the new start finds its ports free."""
    if not hasattr(socket, "AF_UNIX"):
        return False
    token = os.environ.get("XDG_ACTIVATION_TOKEN") or os.environ.get("DESKTOP_STARTUP_ID") or ""  # lets the desktop raise it
    end = time.monotonic() + wait_s
    while True:
        try:
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(5)
                s.connect(window_socket(port))
                s.sendall((token[:512] + "\n").encode())
                answer = s.recv(16)
        except OSError:
            return False
        if answer == b"front\n":
            return True
        if time.monotonic() > end:
            return False
        time.sleep(0.3)


class OneWindow:
    """Listens for second starts of Ratchet from before the servers are up until this process ends."""

    def __init__(self, port):
        self.window, self.closing, self.sock = None, False, None
        if not hasattr(socket, "AF_UNIX"):
            return
        path = window_socket(port)
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            if os.path.exists(path): os.unlink(path)  # front_window found nobody there: left by a process that was killed
            self.sock = socket.socket(socket.AF_UNIX)
            self.sock.bind(path)
            os.chmod(path, 0o600)
            self.sock.listen(4)
        except OSError:
            self.sock = None
            return
        self.path, self.own = path, os.stat(path).st_ino
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            try:
                with conn:
                    conn.settimeout(5)
                    token = conn.recv(600).decode("utf-8", "replace").strip()
                    if not self.closing: self.front(token)
                    conn.sendall(b"closing\n" if self.closing else b"front\n")
            except OSError:
                pass

    def front(self, token):
        """The window, when there is one already, to the front. Before that there is nothing to do: it is about to appear."""
        window = self.window
        if window is None:
            return

        def raise_it():
            try:
                from gi.repository import Gdk
                if token: window.set_startup_id(token)
                window.deiconify()
                gdk = window.get_window()
                if gdk is not None and type(gdk).__name__.startswith("X11"):
                    from gi.repository import GdkX11
                    window.present_with_time(GdkX11.x11_get_server_time(gdk))
                else:
                    window.present()
            except Exception:
                pass
            return False
        try:
            from gi.repository import GLib
            GLib.idle_add(raise_it)
        except Exception:
            pass

    def close(self):
        if self.sock is None:
            return
        try:
            if os.stat(self.path).st_ino == self.own: os.unlink(self.path)
        except OSError:
            pass
        self.sock.close()
        self.sock = None


def said(pd, rc):
    """(title, body) of the notice for a run of part pd that ended with exit code rc."""
    def rj(name):
        try: v = json.loads((pd / name).read_text(encoding="utf-8"))
        except (OSError, ValueError): return {}
        return v if isinstance(v, dict) else {}
    part = str(rj("brief.json").get("title") or pd.name)[:80]
    if rc not in (0, 1): return "Ratchet: the run did not finish", f"{part}: open Ratchet to see why."
    if (d := str(APP / "console")) not in sys.path: sys.path.insert(0, d)
    import server  # here, because it takes a moment to load
    words = textwrap.shorten(server.verdict_line(pd), 160, placeholder=" ...") or "open Ratchet for the result"  # the words of the parts list, the AI tools and the download
    return "Ratchet: run finished", f"{part}: {words}."


def finished(pd, rc, seconds):
    """At the end of a job: the notice, unless it is switched off or the run was short."""
    try:
        if seconds >= NOTICE_MIN_S and settings.value("notice")[0]: notify(*said(pd, rc))
    except Exception:  # never fails a job that has its result
        pass
