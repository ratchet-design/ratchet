cmake_minimum_required(VERSION 3.20)
project(fastsolve CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(cpu.cmake) # FASTSOLVE_NATIVE, FS_CPU_FLAGS

if(MSVC AND NOT DEFINED CACHE{OpenMP_CXX_FLAGS})
  # MSVC's plain /openmp is OpenMP 2.0; solve.cpp reduces over an array section (OpenMP 4.5). Take /openmp:llvm where the
  # compiler has it; without it find_package below falls back to /openmp.
  include(CheckCXXCompilerFlag)
  include(CheckCXXSourceCompiles)
  check_cxx_compiler_flag(/openmp:llvm FS_OPENMP_LLVM)
  if(FS_OPENMP_LLVM)
    set(OpenMP_CXX_FLAGS /openmp:llvm CACHE STRING "C++ compiler flags for OpenMP parallelization")
    set(CMAKE_REQUIRED_FLAGS /openmp:llvm)
  else()
    set(CMAKE_REQUIRED_FLAGS /openmp)
  endif()
  check_cxx_source_compiles("
    int main() {
      double v[4] = {0, 0, 0, 0}, *p = v; int k = 4;
      #pragma omp parallel for reduction(+ : p[:k])
      for (int i = 0; i < 8; i++) p[i % 4] += 1;
      return (int)v[0] - 2;
    }" FS_OPENMP_ARRAY_REDUCTION)
  unset(CMAKE_REQUIRED_FLAGS)
  if(NOT FS_OPENMP_ARRAY_REDUCTION)
    message(WARNING "this compiler has no OpenMP array-section reduction, which src/solve.cpp needs: use a newer MSVC, clang-cl or GCC")
  endif()
endif()
find_package(OpenMP REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Programs that need nothing but the system's glibc, as on Windows: the GCC, C++ and OpenMP runtimes are linked into them.
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgomp.a OUTPUT_VARIABLE FS_GOMP OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT EXISTS "${FS_GOMP}")
    message(FATAL_ERROR "the compiler has no static OpenMP library (libgomp.a)")
  endif()
  set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES "${FS_GOMP};pthread;${CMAKE_DL_LIBS}")
  add_link_options(-static-libstdc++ -static-libgcc)
endif()

# What all programs share: the same definitions, headers and flags.
add_library(fs_flags INTERFACE)
target_compile_definitions(fs_flags INTERFACE FS_HAS_NONLINEAR)
target_include_directories(fs_flags INTERFACE src third_party/amgcl)
target_link_libraries(fs_flags INTERFACE Eigen3::Eigen)
if(MINGW)
  # one self-contained exe: the gcc driver picks the static OpenMP, C++ and pthread libraries, no DLLs next to it
  target_compile_options(fs_flags INTERFACE -fopenmp)
  # one-thread parallel regions run without an OpenMP team (src/omp1.cpp)
  target_link_options(fs_flags INTERFACE -fopenmp -static -Wl,--wrap=GOMP_parallel)
else()
  target_link_libraries(fs_flags INTERFACE OpenMP::OpenMP_CXX)
endif()
target_compile_options(fs_flags INTERFACE ${FS_CPU_FLAGS})

# Every source is compiled once, here. fs_program links a program from its own source and the objects it names.
add_library(fs_src OBJECT EXCLUDE_FROM_ALL src/path_map.cpp src/am_onesolve.cpp src/series.cpp src/results.cpp src/coupled.cpp src/deck.cpp src/elastic.cpp src/mesh_bin.cpp src/model.cpp src/solve.cpp src/amg.cpp src/spchol.cpp src/pmg.cpp src/krylov.cpp src/modal.cpp src/modal_ops.cpp src/modal_pre.cpp src/modal_direct.cpp src/dynamics.cpp src/nonlinear.cpp src/nl_direct.cpp src/nl_solid.cpp src/nl_aniso.cpp src/nl_dynamic.cpp src/nl_law.cpp src/nl_surface.cpp src/nl_contact.cpp src/nl_spring.cpp src/thermal.cpp src/thermal_ops.cpp src/thermal_pre.cpp src/buckle.cpp src/thin_core.cpp src/thin_shell.cpp src/thin_beam.cpp src/thinwall.cpp)
target_link_libraries(fs_src PRIVATE fs_flags)
if(MINGW)
  target_sources(fs_src PRIVATE src/omp1.cpp)
endif()
function(fs_program name own)
  set(objects "")
  if(MINGW)
    list(APPEND ARGN omp1)
  endif()
  foreach(src ${ARGN})
    list(APPEND objects "$<FILTER:$<TARGET_OBJECTS:fs_src>,INCLUDE,/src/${src}[.]cpp[.]>")
  endforeach()
  add_executable(${name} ${own} ${objects})
  target_link_libraries(${name} PRIVATE fs_flags)
endfunction()

fs_program(fastsolve src/main.cpp path_map am_onesolve series results coupled deck elastic mesh_bin model solve amg spchol pmg krylov modal modal_ops modal_pre modal_direct dynamics nonlinear nl_direct nl_solid nl_aniso nl_dynamic nl_law nl_surface nl_contact nl_spring thermal thermal_ops thermal_pre buckle thin_core thin_shell thin_beam thinwall)

# Nonlinear unit test harness (FD tangent checks, coarse tangent + Amg::refresh, FGMRES/MINRES, cutback/rollback)
fs_program(fastsolve_nl_tests tests/nl_unit_tests.cpp am_onesolve thin_shell deck elastic mesh_bin model amg spchol pmg krylov nonlinear nl_direct nl_solid nl_aniso nl_dynamic nl_law nl_surface nl_contact nl_spring)

# Thermal unit test harness (FD tangent checks for k(T)/ortho/rad/cp(T)/gap/tie, coarse Galerkin exactness, HFL recovery)
fs_program(fastsolve_thermal_tests tests/thermal_unit_tests.cpp deck elastic mesh_bin model krylov nl_surface nl_contact thermal thermal_ops thermal_pre spchol)

# Modal unit test harness (4-GP C3D10 mass/stiffness kernels, coarse Galerkin mass, SVQB, free-free/TIE/EQ/TRANSFORM/SPRING)
fs_program(fastsolve_modal_tests tests/modal_unit_tests.cpp deck elastic mesh_bin model amg spchol pmg krylov modal modal_ops modal_pre modal_direct thin_core nl_surface nl_contact nl_spring)

# Linear buckling (*BUCKLE) unit test harness (pulled-back K_G, exact tet4 Mbar, symmetry/block, Sylvester, TL stress FD, Euler column)
fs_program(fastsolve_buckle_tests tests/buckle_unit_tests.cpp deck elastic mesh_bin model solve amg spchol pmg krylov nonlinear nl_direct nl_solid nl_aniso nl_dynamic nl_law nl_surface nl_contact nl_spring buckle)

# Sparse Cholesky unit test harness (a failure beside an unfinished subtree); it includes its own copy of src/spchol.cpp
fs_program(fastsolve_chol_tests tests/chol_unit_tests.cpp)
