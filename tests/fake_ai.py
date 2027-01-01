"""A harmless stand-in for an AI program in the terminal tests: it obeys a few words typed into it. No network, no AI."""
import os
import subprocess
import sys
import time

print("\x1b[31mred\x1b[0m \x1b[1;32mgreen\x1b[0m \x1b[38;2;255;107;26mtruecolour\x1b[0m \u2500\u2502 caf\u00e9 \u2713", flush=True)
while True:
    try:
        print("ready> ", end="", flush=True)
        line = sys.stdin.readline()
        if not line:
            break
        word, _, rest = line.strip().partition(" ")
        if word == "size":
            print("size=%dx%d" % os.get_terminal_size(), flush=True)
        elif word == "args":
            print("args=" + "|".join(sys.argv[1:]), "end-args", flush=True)
        elif word == "env":
            print("env " + rest + "=" + os.environ.get(rest, "(none)"), "end-env", flush=True)
        elif word == "cwd":
            print("cwd=" + os.getcwd(), "end-cwd", flush=True)
        elif word == "spawn":  # a child that detaches itself and ignores the hang-up, as a background server might
            code = "import signal,time; getattr(signal,'SIGHUP',0) and signal.signal(signal.SIGHUP, signal.SIG_IGN); time.sleep(300)"
            kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | 8} if os.name == "nt" else {"start_new_session": True}
            p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
            print(f"pids={os.getpid()},{p.pid};", flush=True)
        elif word == "flood":
            for i in range(0, 16000, 400):  # about 1.2 MB, in blocks: a flush for every line is slow on Windows
                sys.stdout.write("".join(f"line {i + k:06d} " + "x" * 60 + "\n" for k in range(400)))
                sys.stdout.flush()
            print("flood-done", flush=True)
        elif word == "sleep":
            print("sleeping", flush=True)
            time.sleep(60)
        elif word == "exit":
            sys.exit(int(rest))
        else:
            print(f"you typed {len(line.strip())}: {line.strip()[:80]}", flush=True)
    except KeyboardInterrupt:
        print("\r\ngot ctrl+c", flush=True)
