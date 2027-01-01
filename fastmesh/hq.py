"""Windows power-throttling opt-out for the calling process.

Windows may run a process without a visible window at reduced clock speed (EcoQoS). optout() asks for full speed:
SetProcessInformation(process, ProcessPowerThrottling = 4, {Version 1, ControlMask 1 = execution speed, StateMask 0 = off}).
Child processes do not inherit it, so every process that is timed calls optout() itself.
No-op off Windows and when the environment variable FM_NO_HQ is set (the only way to show the throttled state).
Returns True when the call was made and Windows accepted it."""
import os


def optout():
    if os.name != "nt" or os.environ.get("FM_NO_HQ"): return False
    import ctypes

    class _PT(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    k.SetProcessInformation.restype = ctypes.c_int
    st = _PT(1, 1, 0)
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)))


if __name__ == "__main__":
    print("optout:", optout())
