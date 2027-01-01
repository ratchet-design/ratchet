# Ratchet Mesher

The mesher of [Ratchet](https://github.com/ratchet-design/ratchet), free and open source. It turns a STEP or BREP file into quadratic tetrahedra (10 nodes). When a dimension moves it can move the last mesh onto the new shape instead of meshing again.

## What it meshes

One solid body per job, with an element size, and on request finer elements on curves, on chosen faces, in a box or on a grid of points. It tries a sweep first (plates and stepped plates), then a free mesh of tetrahedra.

## When Gmsh takes over

Ratchet asks this mesher first and meshes the body with Gmsh when

- it refuses the body, for example a damaged file or a shape it cannot mesh,
- it fails or takes too long, or its native libraries are not built,
- its mesh does not pass Ratchet's own checks (folded or almost flat elements, nodes off their face, open seams).

Gmsh always meshes the skin of a shell. The log and the report say which mesher made the mesh, and why.

## Build

Needs [pixi](https://pixi.sh) and Python 3 on the PATH. In this folder:

    pixi run build

This compiles `native/*.cpp` into `native/fm_*.dll` (Windows) or `native/libfm_*.so` (Linux, macOS). The name holds a hash of the source, so a library is built again only when its source changes. On x86-64 the libraries need a processor with AVX2, FMA and BMI2 (x86-64-v3). On ARM64 the vector code goes through SIMDe.

## Run

`program.py` needs Python with numpy, scipy, psutil and OCP (OpenCASCADE). The pixi environment of the Ratchet app has all of them.

    python program.py --job job.json      # one mesh
    python program.py --serve             # stays open for many

Exit codes of `--job`: 0 meshed, 3 shape refused, 1 anything else. The job and the mesh file are described in the app's `CONTRACT.md`, section "Meshers".

## How the app finds it

The installer brings the mesher along. The app looks for a manifest in this order:

1. the file that the environment variable `RATCHET_EXTERNAL_MESHER` names (`off` switches to Gmsh),
2. `external-mesher.json` in the solver folder: `RATCHET_SOLVER_DIR`, else `RatchetDesign/solver` in your home folder,
3. `native/external-mesher.json` in the app's folder, from the installer.

For your own build, write this file to place 2, with full paths:

```json
{
  "format": 1,
  "name": "Ratchet Mesher",
  "version": "1.0.0",
  "program": "C:/ratchet/.pixi/envs/default/python.exe",
  "args": ["-I", "C:/ratchet/fastmesh/program.py"]
}
```

On Linux and macOS the program is `.pixi/envs/default/bin/python`. The `external-mesher.json` of this folder is the one for the installer.

## Test

After a build, from the folder above this one, with the Python of the app's pixi environment:

    python -m pytest fastmesh/tests

One test also solves an assembly with the app. It runs only with `RATCHET_SOLVER_DIR` set to a folder that holds your `external-mesher.json`.

## Folders

| Folder | What |
|---|---|
| `native/` | C++17: surface mesh, sweeps, tetrahedra, checks |
| `fast/` | Python around them: reads the file, picks the method, keeps meshes for reuse |
| `bench/` | compares the mesher with Gmsh on a set of test parts |
| `tests/` | tests |
| `licenses/` | licence texts of the software it uses |

## Licence

GPL-3.0-or-later, see [LICENSE](LICENSE). Other software it uses: [THIRD_PARTY.md](THIRD_PARTY.md).
