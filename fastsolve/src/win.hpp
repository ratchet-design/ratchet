// windows.h for all files: without min, max, near, far, NEAR, FAR and small, which are macros there and plain names here.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#undef small
#undef near
#undef far
#undef NEAR
#undef FAR
#endif
