# fastsolve_ocl: fastsolve/src (read only) + the OpenCL hosts of this folder: ocl.cpp (linear statics), ocl_nl.cpp (nonlinear, with
# FS_NL_GPU=1), ocl_modal.cpp (natural frequencies), ocl_thermal.cpp (heat), ocl_buckle.cpp (linear buckling). Own build dir: fastsolve/ocl/build; the kernels are looked for beside it.
#   `pixi run build-gpu` in fastsolve does this on Windows and Linux:
#     cmake -S fastsolve/ocl -B fastsolve/ocl/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build fastsolve/ocl/build
#   Linux, Ubuntu: g++ cmake ninja-build libeigen3-dev opencl-headers ocl-icd-opencl-dev, and the driver of the GPU:
#     the same two commands
cmake_minimum_required(VERSION 3.20)
project(fastsolve_ocl CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(FS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../src")
include(../cpu.cmake) # FASTSOLVE_NATIVE, FS_CPU_FLAGS
# Windows: a folder with include/CL and lib/OpenCL.lib (the Apache-2.0 khronos packages opencl-headers and khronos-opencl-icd-loader).
# FS_OCL_ENV names it (-D or the environment); else it is the active conda or pixi environment (../pixi.toml has both), or that of ../gpu/pixi.toml.
# Elsewhere: those of the system (Ubuntu: opencl-headers and ocl-icd-opencl-dev), found by find_package(OpenCL). On a Mac the program
# builds with Apple's framework, but the GPU of an Apple chip has no float64: there every solve stays on the CPU.
set(FS_OCL_ENV "" CACHE PATH "Windows: folder with include/CL and lib/OpenCL.lib; empty: looked for")

add_library(fs_opencl INTERFACE)
if(WIN32)
  if(NOT FS_OCL_ENV)
    foreach(dir "$ENV{FS_OCL_ENV}" "$ENV{CONDA_PREFIX}/Library" "${CMAKE_CURRENT_SOURCE_DIR}/../gpu/.pixi/envs/default/Library")
      file(TO_CMAKE_PATH "${dir}" dir)
      if(NOT FS_OCL_ENV AND EXISTS "${dir}/include/CL/cl.h" AND EXISTS "${dir}/lib/OpenCL.lib")
        set(FS_OCL_ENV "${dir}")
      endif()
    endforeach()
  endif()
  if(NOT EXISTS "${FS_OCL_ENV}/include/CL/cl.h" OR NOT EXISTS "${FS_OCL_ENV}/lib/OpenCL.lib")
    message(FATAL_ERROR "no OpenCL headers and OpenCL.lib in \"${FS_OCL_ENV}\": build with `pixi run build-gpu` in fastsolve, or give -DFS_OCL_ENV=<folder with include/CL and lib/OpenCL.lib>")
  endif()
  # only the CL headers: the gpu env's include dir also holds a python toolchain's headers
  file(COPY "${FS_OCL_ENV}/include/CL" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/clinc")
  target_include_directories(fs_opencl SYSTEM INTERFACE "${CMAKE_CURRENT_BINARY_DIR}/clinc")
  # OpenCL.dll is loaded with the first call of it, not with the program: a job that stays on the CPU starts some milliseconds sooner
  if(MSVC)
    target_link_libraries(fs_opencl INTERFACE "${FS_OCL_ENV}/lib/OpenCL.lib" delayimp)
    target_link_options(fs_opencl INTERFACE /DELAYLOAD:OpenCL.dll)
  elseif(MINGW AND CMAKE_NM AND CMAKE_DLLTOOL)
    execute_process(COMMAND ${CMAKE_NM} "${FS_OCL_ENV}/lib/OpenCL.lib" OUTPUT_VARIABLE FS_CL_NAMES ERROR_QUIET)
    string(REGEX MATCHALL " T cl[A-Za-z0-9]+" FS_CL_NAMES "${FS_CL_NAMES}")
    list(REMOVE_DUPLICATES FS_CL_NAMES)
    string(REPLACE " T " "" FS_CL_NAMES "${FS_CL_NAMES}")
    string(REPLACE ";" "\n" FS_CL_NAMES "${FS_CL_NAMES}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/OpenCL.def" "LIBRARY OpenCL.dll\nEXPORTS\n${FS_CL_NAMES}\n")
    execute_process(COMMAND ${CMAKE_DLLTOOL} -d OpenCL.def -y libOpenCL_late.a WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" COMMAND_ERROR_IS_FATAL ANY)
    target_link_libraries(fs_opencl INTERFACE "${CMAKE_CURRENT_BINARY_DIR}/libOpenCL_late.a" delayimp)
  else()
    target_link_libraries(fs_opencl INTERFACE "${FS_OCL_ENV}/lib/OpenCL.lib")
  endif()
else()
  find_package(OpenCL REQUIRED)
  target_link_libraries(fs_opencl INTERFACE OpenCL::OpenCL)
endif()

find_package(OpenMP REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # As in ../CMakeLists.txt: the GCC, C++ and OpenMP runtimes are linked in; only glibc and the OpenCL loader come from the system
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgomp.a OUTPUT_VARIABLE FS_GOMP OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT EXISTS "${FS_GOMP}")
    message(FATAL_ERROR "the compiler has no static OpenMP library (libgomp.a)")
  endif()
  set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES "${FS_GOMP};pthread;${CMAKE_DL_LIBS}")
  add_link_options(-static-libstdc++ -static-libgcc)
endif()

# main.cpp of fastsolve/src with the backend switch opened: a generated copy, the source stays untouched
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${FS_SRC}/main.cpp")
file(READ "${FS_SRC}/main.cpp" FS_MAIN)
function(fs_rep from to)
  string(FIND "${FS_MAIN}" "${from}" at)
  if(at EQUAL -1)
    message(FATAL_ERROR "fastsolve/src/main.cpp no longer holds: ${from}")
  endif()
  string(REPLACE "${from}" "${to}" out "${FS_MAIN}")
  set(FS_MAIN "${out}" PARENT_SCOPE)
endfunction()
fs_rep([=[#include "fastsolve.hpp"]=] [=[#include "ocl.hpp"]=])
fs_rep([=[if (backend == "ocl") fail("--backend ocl is not built yet");]=] [=[fs::ocl_enable(backend == "ocl");]=])
fs_rep([=[    g_stay = true;
]=] [=[    g_stay = true;
    fs::ocl_open(); // the driver opens before the first job is there
]=])
fs_rep([=[    g_warm.on = g_stay = true;
]=] [=[    g_warm.on = g_stay = true;
    fs::ocl_open();
]=])
fs_rep([=[if (backend != "cpu") fail(]=] [=[if (backend != "cpu" && backend != "ocl") fail(]=])
fs_rep([=[backend = "cpu";]=] [=[backend = "ocl";]=])
fs_rep([=[\"backend\": \"cpu\"]=] [=[\"backend\": \"" + backend + "\"]=])
fs_rep([=[const double t_setup = t_model + r.t_operator + r.t_precond,]=] [=[const double t_setup = t_model + r.t_operator + r.t_precond - fs::ocl_t_wait(),]=])
fs_rep([=[\"t_init\": 0,]=] [=[\"device_mb\": " + (fs::ocl_device_mb() < 0 ? std::string("null") : jnum(fs::ocl_device_mb())) + ",\n \"t_init\": " + jnum(fs::ocl_t_init()) + ",]=])
fs_rep([=[cpu (default); ocl is not built yet]=] [=[ocl (default in fastsolve_ocl): the tet10 level of the pmg V cycle on the OpenCL GPU; cpu]=])
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/main_ocl.cpp" CONTENT "${FS_MAIN}")
# solve.cpp of fastsolve/src with its CG call opened for the device CG (ocl_cg, FS_OCL_CG=1): a generated copy. A lift (imposed
# displacements) and free rigid motion stay with pcg_err: ocl_cg has neither its energy rule nor its projection
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${FS_SRC}/solve.cpp")
file(READ "${FS_SRC}/solve.cpp" FS_SOLVE)
set(FS_CGFROM [=[cr = pcg_err(*Aop, *Mop, b, q, o.tol, o.maxiter, etol, delay, from == Solved::NEAR,]=])
string(FIND "${FS_SOLVE}" "${FS_CGFROM}" FS_CGPOS)
if(FS_CGPOS EQUAL -1)
  message(FATAL_ERROR "fastsolve/src/solve.cpp no longer holds its pcg_err call")
endif()
string(REPLACE "${FS_CGFROM}" [=[if (!lift && !no_rigid && (fs::ocl_cg_keep(recycle), fs::ocl_cg(*Aop, *Mop, b, q, o.tol, o.maxiter, etol, delay, o.verbose, cr))) {} else cr = pcg_err(*Aop, *Mop, b, q, o.tol, o.maxiter, etol, delay, from == Solved::NEAR,]=] FS_SOLVE "${FS_SOLVE}")
set(FS_WFROM [=[cr = pcg_warm(*Aop, *Mop, b, q, o.tol, o.maxiter, etol_w, delay, o.verbose, rtol_e, utol, rigid_mode ? &Q_rigid : nullptr);]=])
string(FIND "${FS_SOLVE}" "${FS_WFROM}" FS_WPOS)
if(FS_WPOS EQUAL -1)
  message(FATAL_ERROR "fastsolve/src/solve.cpp no longer holds its pcg_warm call")
endif()
string(REPLACE "${FS_WFROM}" [=[if (fs::ocl_warm_cg(*Aop, *Mop, b, q, o.tol, o.maxiter, etol_w, delay, o.verbose, rtol_e, utol, cr)) {} else cr = pcg_warm(*Aop, *Mop, b, q, o.tol, o.maxiter, etol_w, delay, o.verbose, rtol_e, utol, rigid_mode ? &Q_rigid : nullptr);]=] FS_SOLVE "${FS_SOLVE}")
# The warm path no longer applies A to step 1's solution (it compares the loads), so ocl_apply_host has no call site
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/solve_ocl.cpp" CONTENT "${FS_SOLVE}")

# The sources of the fastsolve target (../CMakeLists.txt) less main.cpp and solve.cpp, whose opened copies come instead
# (solve_ocl.cpp through ocl_solve.cpp): keep the two lists the same, or the link misses what main.cpp calls.
add_executable(fastsolve_ocl "${CMAKE_CURRENT_BINARY_DIR}/main_ocl.cpp" ocl_solve.cpp ocl.cpp ocl_nl.cpp ocl_modal.cpp ocl_thermal.cpp ocl_buckle.cpp
  ${FS_SRC}/path_map.cpp ${FS_SRC}/am_onesolve.cpp ${FS_SRC}/series.cpp ${FS_SRC}/results.cpp ${FS_SRC}/coupled.cpp ${FS_SRC}/deck.cpp ${FS_SRC}/elastic.cpp ${FS_SRC}/mesh_bin.cpp ${FS_SRC}/model.cpp
  ${FS_SRC}/amg.cpp ${FS_SRC}/spchol.cpp ${FS_SRC}/pmg.cpp ${FS_SRC}/krylov.cpp ${FS_SRC}/modal.cpp ${FS_SRC}/modal_ops.cpp ${FS_SRC}/modal_pre.cpp
  ${FS_SRC}/modal_direct.cpp ${FS_SRC}/dynamics.cpp ${FS_SRC}/nonlinear.cpp ${FS_SRC}/nl_direct.cpp ${FS_SRC}/nl_solid.cpp ${FS_SRC}/nl_aniso.cpp
  ${FS_SRC}/nl_dynamic.cpp ${FS_SRC}/nl_law.cpp ${FS_SRC}/nl_surface.cpp ${FS_SRC}/nl_contact.cpp ${FS_SRC}/nl_spring.cpp ${FS_SRC}/thermal.cpp
  ${FS_SRC}/thermal_ops.cpp ${FS_SRC}/thermal_pre.cpp ${FS_SRC}/buckle.cpp ${FS_SRC}/thin_core.cpp ${FS_SRC}/thin_shell.cpp ${FS_SRC}/thin_beam.cpp
  ${FS_SRC}/thinwall.cpp)
target_compile_definitions(fastsolve_ocl PRIVATE FS_OCL_CGTEST_BUILD) # the check itself runs only under FS_OCL_CGTEST=1

# The nonlinear unit tests of ../CMakeLists.txt with the device solver: FS_NL_GPU=1 FS_NL_GPU_MIN=0 FS_DIRECT_MAX=0
add_executable(fastsolve_nl_tests_ocl EXCLUDE_FROM_ALL ${FS_SRC}/../tests/nl_unit_tests.cpp ocl_nl.cpp ${FS_SRC}/am_onesolve.cpp
  ${FS_SRC}/thin_shell.cpp ${FS_SRC}/deck.cpp ${FS_SRC}/elastic.cpp ${FS_SRC}/mesh_bin.cpp ${FS_SRC}/model.cpp ${FS_SRC}/amg.cpp
  ${FS_SRC}/spchol.cpp ${FS_SRC}/pmg.cpp ${FS_SRC}/krylov.cpp ${FS_SRC}/nonlinear.cpp ${FS_SRC}/nl_direct.cpp ${FS_SRC}/nl_solid.cpp
  ${FS_SRC}/nl_aniso.cpp ${FS_SRC}/nl_dynamic.cpp ${FS_SRC}/nl_law.cpp ${FS_SRC}/nl_surface.cpp ${FS_SRC}/nl_contact.cpp ${FS_SRC}/nl_spring.cpp)

# The modal tests of ../CMakeLists.txt with the GPU at hand: FS_MODAL_OCL=1 runs their parts on it, whatever their size
add_executable(fastsolve_ocl_modal_tests ${FS_SRC}/../tests/modal_unit_tests.cpp ocl_modal.cpp ${FS_SRC}/deck.cpp ${FS_SRC}/elastic.cpp ${FS_SRC}/mesh_bin.cpp
  ${FS_SRC}/model.cpp ${FS_SRC}/amg.cpp ${FS_SRC}/spchol.cpp ${FS_SRC}/pmg.cpp ${FS_SRC}/krylov.cpp ${FS_SRC}/modal.cpp ${FS_SRC}/modal_ops.cpp
  ${FS_SRC}/modal_pre.cpp ${FS_SRC}/modal_direct.cpp ${FS_SRC}/thin_core.cpp ${FS_SRC}/nl_surface.cpp ${FS_SRC}/nl_contact.cpp ${FS_SRC}/nl_spring.cpp)

# The buckling tests of ../CMakeLists.txt, and K_G on the GPU; with the objects of fastsolve_ocl
add_executable(fastsolve_ocl_buckle_tests ${FS_SRC}/../tests/buckle_unit_tests.cpp "$<FILTER:$<TARGET_OBJECTS:fastsolve_ocl>,EXCLUDE,main_ocl|omp1>")
target_compile_definitions(fastsolve_ocl_buckle_tests PRIVATE FS_OCL_TEST)

foreach(tgt fastsolve_ocl fastsolve_nl_tests_ocl fastsolve_ocl_modal_tests fastsolve_ocl_buckle_tests)
  target_compile_definitions(${tgt} PRIVATE FS_HAS_NONLINEAR)
  target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}" "${FS_SRC}" "${FS_SRC}/../third_party/amgcl")
  target_link_libraries(${tgt} PRIVATE Eigen3::Eigen fs_opencl)
  if(MINGW)
    target_compile_options(${tgt} PRIVATE -fopenmp)
    target_link_options(${tgt} PRIVATE -fopenmp -static)
    # one-thread parallel regions run without an OpenMP team, as in fastsolve (src/omp1.cpp)
    target_sources(${tgt} PRIVATE ${FS_SRC}/omp1.cpp)
    target_link_options(${tgt} PRIVATE -Wl,--wrap=GOMP_parallel)
  else()
    target_link_libraries(${tgt} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  target_compile_options(${tgt} PRIVATE ${FS_CPU_FLAGS})
endforeach()
