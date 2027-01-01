// The OpenCL headers, for OpenCL 1.2. On a Mac they are in Apple's framework.
#pragma once
#define CL_TARGET_OPENCL_VERSION 120
#ifndef CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#endif
#ifdef __APPLE__
#ifndef CL_SILENCE_DEPRECATION
#define CL_SILENCE_DEPRECATION
#endif
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif
