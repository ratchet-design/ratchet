# Third-party software in the Ratchet Mesher

The mesher itself is GPL-3.0-or-later ([LICENSE](LICENSE)). This list names what is inside its libraries and what the installer puts beside
them: a small Python environment, with the texts of `licenses/`. It is an engineer's list, not legal advice. Checked on 2026-12-21 and
2026-12-22 against the built files and the import tables of the OCP wheel. A new library gets a row here first.

## Our native libraries (`fm_kernels`, `fm_sweep`, `fm_surf`, `fm_tet`)

| Library | Version | Licence | Windows | Linux | What we have to do |
|---|---|---|---|---|---|
| GCC runtime: libgcc, libstdc++ | 16.2.0 | GPL-3.0-only WITH GCC-exception-3.1 | in the DLL (`-static`) | `.so` files | ship the GPL-3.0 and exception texts with the notice |
| mingw-w64 runtime, winpthreads | 12.0.0 | ZPL-2.1; MIT AND BSD-3-Clause-Clear | in the DLL | not used | ship the texts |
| SIMDe (`native/fm_simd.h`) | 0.8.2 | MIT, (c) 2017 Evan Nemerson and others | not used | in `fm_tet` (headers), only on a processor that is not x86-64, macOS too | ship `SIMDe-MIT.txt` |

`fm_tet_pred.h` holds our own exact predicates, written from Shewchuk's paper (1997); it is no copy of his `predicates.c`.

## Python environment

The versions in the installer. A build from source uses the app's own pixi environment.

| Library | Version | Licence | What we do |
|---|---|---|---|
| Python | 3.12.16 (conda-forge) | PSF-2.0, with bundled parts | ship its licences |
| numpy | 2.5.5 (PyPI) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | ship its licences |
| scipy | 1.18.1 (PyPI) | BSD-3-Clause, with bundled parts | ship its licences |
| psutil | 7.2.2 (PyPI) | BSD-3-Clause | ship its licence |
| OpenBLAS, one copy under numpy and one under scipy | from their wheels | BSD-3-Clause; its GCC and Fortran runtime GPL-3.0 with the runtime exception | the texts are in the licence files of numpy and scipy |
| zlib, bzip2, liblzma, libexpat, libffi | from conda-forge | Zlib, bzip2, 0BSD, MIT, MIT | ship the texts; only the files the mesher loads |
| Microsoft Visual C++ runtime | from conda-forge | Microsoft redistributable terms | ship unmodified |
| cadquery-ocp-novtk (OCP) | 8.0.1.1.0 (PyPI) | Apache-2.0 (the wrapper) | ship the licence |

Not in it: build123d, MKL, TBB, OpenSSL, SQLite, Tcl/Tk.

On Linux the environment also ships `libstdc++` 16.2.0 (conda-forge, GPL-3.0 with the runtime exception), because the
OCP wheel needs a newer one than many systems have.

On Linux, OpenBLAS brings `libgfortran` and `libquadmath` (LGPL-2.0-or-later; separate files, named in the notices).

## Inside the OCP wheel (`cadquery_ocp_novtk.libs`)

| Library | Licence | What we have to do |
|---|---|---|
| **OpenCASCADE 8.0.1** (`TK*.dll`) | LGPL-2.1 with the Open CASCADE exception 1.0 | keep it as separate files the user can replace; name it in the notices; ship both texts; say where its exact source is |
| **FreeImage** | GPL-2.0, GPL-3.0 or FreeImage Public License 1.0 | we take GPL-3.0, the licence of the mesher; say where the source is |
| **LibRaw** (`raw`) | LGPL-2.1 or CDDL-1.0 | we choose LGPL-2.1: same duties as OpenCASCADE |
| FreeType | FreeType License or GPL-2.0 | we choose the FreeType License and give the credit it asks for |
| libjpeg-turbo, libtiff, libpng, OpenJPEG, OpenJPH, libwebp, Lerc, libdeflate, Little CMS, liblzma, zlib, zstd, OpenEXR, Imath | BSD, MIT, Zlib, libtiff, libpng, Apache-2.0, 0BSD type licences | ship the texts |
| JasPer, fontconfig, fmt, libuuid (Linux wheel only) | JasPer-2.0, HPND type, MIT, BSD-3-Clause | ship the texts |
| Microsoft `msvcp140`, `vcomp140` | Microsoft redistributable terms | ship unmodified; the wheel renames these files |

`TKService` (drawing) needs FreeImage, and FreeImage needs the image libraries. The mesher draws nothing, but `OCP.pyd` is linked against
`TKService`, so these files come along. The wheel holds no licence file, so the texts in `licenses/` come from the libraries' own sources.
The versions of the image libraries were not read.
