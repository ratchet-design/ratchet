"""The mesher as a program of its own, the one a manifest names: "program": "<python>", "args": ["-I", "<this file>"]. In an installed Ratchet
it is fastmesh/__main__ of the mesher's own Python ("args": ["-I", "-m", "fastmesh"]). --job, --serve: fast/link.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    sys.path.insert(0, HERE)
    bins = os.path.join(sys.prefix, "Library", "bin")  # Windows finds the CAD kernel's own libraries on PATH, and a caller has not prepared it
    if os.path.isdir(bins): os.environ["PATH"] = bins + os.pathsep + os.environ.get("PATH", "")
    from fast import link
    return link.main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
