# The compiler flags for the processor, for fastsolve (CMakeLists.txt) and fastsolve_ocl (ocl/CMakeLists.txt): FS_CPU_FLAGS.
# x86-64-v3 (AVX2, FMA, F16C): Intel since 2013, AMD since 2015. One exe for all of them is what a release ships.
option(FASTSOLVE_NATIVE "Tune for the CPU of this machine (-march=native) instead of x86-64-v3" OFF)

# What the program will run on, which is not always what builds it
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
  set(FS_CPU "${CMAKE_OSX_ARCHITECTURES}")
elseif(MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
  set(FS_CPU "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
else()
  set(FS_CPU "${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(FS_CPU MATCHES ";")
  message(FATAL_ERROR "one processor per build, not ${FS_CPU}: build twice and join the programs with lipo")
endif()

set(FS_CPU_FLAGS) # another processor (ARM64): the compiler's default
if(FS_CPU MATCHES "^(x86_64|AMD64|amd64|x64)$")
  if(MSVC)
    set(FS_CPU_FLAGS /arch:AVX2) # it has no flag for the CPU of this machine
  elseif(FASTSOLVE_NATIVE)
    set(FS_CPU_FLAGS -march=native)
  else()
    set(FS_CPU_FLAGS -march=x86-64-v3)
  endif()
else()
  # src/simd.hpp takes the AVX2 intrinsics of the sources from SIMDe there
  include(CheckIncludeFileCXX)
  check_include_file_cxx(simde/x86/avx2.h FS_HAVE_SIMDE)
  if(NOT FS_HAVE_SIMDE)
    message(FATAL_ERROR "a build for ${FS_CPU} needs the headers of SIMDe (conda-forge: simde, Ubuntu: libsimde-dev, Homebrew: simde)")
  endif()
  if(FASTSOLVE_NATIVE AND NOT MSVC)
    set(FS_CPU_FLAGS -mcpu=native)
  endif()
endif()
if(MSVC)
  set(FS_CPU_FLAGS /O2 /W3 ${FS_CPU_FLAGS})
else()
  set(FS_CPU_FLAGS -O3 -Wall -Wno-unknown-pragmas ${FS_CPU_FLAGS})
endif()
