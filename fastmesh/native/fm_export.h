// What every export of the mesher's libraries shares: C++ exceptions, the error code, the state between two calls.
#pragma once
// Every export of the libraries begins with FM_TRY and ends with FM_CATCH(value). A C++ exception must not reach
// ctypes (std::terminate takes the whole app down): it returns `value` instead and leaves a code for the library's fm_last_error()
// (1 out of memory, 2 any other), which fast/kernels.py checks after every call of the library and raises as MemoryError / RuntimeError.
#include <new>
inline thread_local int fm_err = 0;
#define FM_TRY try {
#define FM_CATCH(...) } catch (const std::bad_alloc&) { fm_err = 1; return __VA_ARGS__; } catch (...) { fm_err = 2; return __VA_ARGS__; }
// Defines the export fm_last_error(): the code of the last failed call on this thread, cleared by the read (0: none).
#define FM_LAST_ERROR_EXPORT FM_API int fm_last_error() { const int e = fm_err; fm_err = 0; return e; }

// The state a phase1 export hands to Python for its phase2. Every such state derives from FmState, so that one export, fm_state_free(),
// can free it when Python fails between the two calls (no memory for the outputs, Ctrl+C). FmOwn frees it on every way out of a phase
// function, an exception included; phase1 gives it up with release() only once it has succeeded, phase2 never.
struct FmState { virtual ~FmState() = default; };
struct FmOwn {
    FmState* p;
    explicit FmOwn(FmState* q) : p(q) {}
    FmOwn(const FmOwn&) = delete;
    FmOwn& operator=(const FmOwn&) = delete;
    ~FmOwn() { delete p; }
    void* release() { FmState* q = p; p = nullptr; return q; }
};
#define FM_STATE_FREE_EXPORT FM_API void fm_state_free(void* s) { FM_TRY delete static_cast<FmState*>(s); FM_CATCH() }
