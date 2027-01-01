// The AVX2 and FMA intrinsics for the code that is written with them and has no scalar twin. x86-64: the compiler's own. Any other
// processor (ARM64): SIMDe (MIT, header only; pixi.toml has it for osx-arm64), which spells them out in what that processor has.
// __AVX2__ stays undefined there, so code that does have a scalar twin takes it. FS_SIMDE=1 uses SIMDe on x86-64 too, to test that path.
#pragma once
#if !defined(FS_SIMDE) && (defined(__x86_64__) || defined(_M_X64))
#define FS_X86 1
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <immintrin.h>
#else
#define FS_X86 0
#ifndef SIMDE_ENABLE_NATIVE_ALIASES
#define SIMDE_ENABLE_NATIVE_ALIASES
#endif
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#endif

#include <chrono>
#include <cstdint>
#include <thread>

namespace fs {
// A clock for waits that costs next to nothing: 2 to 4 ticks per nanosecond on x86-64, taken as 3 elsewhere
inline int64_t ticks()
{
#if FS_X86
    return (int64_t)__rdtsc();
#else
    return 3 * (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

inline void cpu_relax() // inside a spinning wait
{
#if FS_X86
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield");
#else
    std::this_thread::yield();
#endif
}
} // namespace fs
