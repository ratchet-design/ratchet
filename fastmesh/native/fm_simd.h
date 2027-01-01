// The AVX2 and FMA intrinsics of the tet mesher. x86-64: the compiler's own. Another processor (ARM64): SIMDe (MIT, header only;
// pixi.toml has it for osx-arm64) spells them out in what that processor has. FM_SIMDE=1 uses it on x86-64 too, to test that path.
#pragma once
#include <cstdlib>
#if !defined(FM_SIMDE) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#else
#ifndef SIMDE_ENABLE_NATIVE_ALIASES
#define SIMDE_ENABLE_NATIVE_ALIASES
#endif
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#ifndef _CMP_LT_OQ // on x86-64 the SSE header of GCC names the first eight only, and SIMDe leaves out the rest then
#define _CMP_LT_OQ 17
#define _CMP_LE_OQ 18
#endif
#endif

#ifdef _WIN32
#include <malloc.h>
static inline void* fm_aligned(size_t bytes) { return _aligned_malloc(bytes, 64); }
static inline void fm_aligned_free(void* p) { _aligned_free(p); }
#else
static inline void* fm_aligned(size_t bytes) { void* p = nullptr; return posix_memalign(&p, 64, bytes) ? nullptr : p; }
static inline void fm_aligned_free(void* p) { free(p); }
#endif
