#pragma once
#include <hip/hip_fp16.h>
#if defined(__HIP_PLATFORM_AMD__) && !(defined(__clang__) && defined(__HIP__))
inline unsigned short __half_as_ushort(__half x) { return static_cast<__half_raw>(x).x; }
inline short __half_as_short(__half x) { return static_cast<short>(static_cast<__half_raw>(x).x); }
inline __half __ushort_as_half(unsigned short x) { return __half_raw{x}; }
inline __half __short_as_half(short x) { return __half_raw{static_cast<unsigned short>(x)}; }
#endif
