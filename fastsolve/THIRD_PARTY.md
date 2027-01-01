# Third-party software in the Ratchet Solver

The Ratchet Solver is under GPL-3.0-or-later ([LICENSE](LICENSE)). This list names everything else that is built into it. All of it may be used in a GPL-3.0 program. It is an engineer's list, not legal advice. A new library gets a row here first.

"In the program" means compiled or statically linked into it.

| Library | Version | Licence | Windows | Linux | Fits GPL-3.0 because |
|---|---|---|---|---|---|
| Eigen | 5.0.1 | MPL-2.0; small parts BSD, Apache-2.0, Minpack | in the program (headers, unchanged) | same | MPL-2.0 section 3.3 allows it. `src/buckle.cpp` also uses its `Amd.h`, from CSparse by Timothy A. Davis, licensed to Eigen under MPL-2.0 |
| Boost headers | 1.93.0 | BSL-1.0 | in the program | same | permissive |
| AMGCL (`third_party/amgcl`) | vendored | MIT, (c) 2012-2022 Denis Demidov | in the program (headers) | same | permissive |
| LAPACK, a port of its QR decomposition in AMGCL's `detail/qr.hpp` | | BSD-3-Clause | in the program | same | permissive |
| GCC runtime: libgcc, libstdc++, libgomp | 16.2.0 | GPL-3.0-only with the GCC Runtime Library Exception 3.1 | in the program | same | the exception lets a program of any licence contain it |
| mingw-w64 runtime, winpthreads | 12.0.0 | ZPL-2.1; MIT and BSD-3-Clause-Clear | in the program | not used | permissive |
| SIMDe (`src/simd.hpp`) | 0.8.2 | MIT, (c) 2017 Evan Nemerson and others | not used | only on a processor that is not x86-64, macOS too | permissive |
| OpenCL headers (`ocl/`) | 2025.06.13 | Apache-2.0, (c) The Khronos Group | in the GPU program | same | Apache-2.0 fits GPL version 3 |
| OpenCL loader | the user's | Apache-2.0; on Linux mostly BSD-2-Clause (`ocl-icd`) | the system's own `OpenCL.dll` | the system's own `libOpenCL.so.1` | not shipped |
| glibc | the user's | LGPL-2.1-or-later | not used | the system's own copy | not shipped |

The texts are in `licenses/`, AMGCL's in `third_party/amgcl/LICENSE.md`. Whoever passes the program on ships them with it.

## Changes to AMGCL

- `backend/builtin.hpp` takes the direct solver for the coarsest level from `src/coarse_lu.hpp`, which is our own code. AMGCL's `skyline_lu.hpp` and `cuthill_mckee.hpp` come from Kratos under a BSD licence with an advertising clause, which does not fit the GPL.
- The files the solver does not use are left out.

## Not in the program

- Intel MKL: not used and not linked. The dense algebra is our own or Eigen's.
- CMake, Ninja, GCC and binutils: needed for the build only.
- The OpenCL library and the driver of the graphics card: the GPU program uses those of your PC.
- `am/`: Python. It needs NumPy and SciPy (BSD-3-Clause), which you install yourself.
- `tests/` and `bench/`: they compare with CalculiX, which runs as its own program.
