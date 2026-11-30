// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tccore/config.h: backend, architecture and wave-size detection.
//
// One source compiles with nvcc (CUDA), hipcc/clang -x hip (HIP on AMD or
// NVIDIA), or a plain C++17 host compiler (host emulation and tests).
#pragma once

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define TCCORE_BACKEND_HIP 1
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#define TCCORE_BACKEND_CUDA 1
#else
#define TCCORE_BACKEND_HOST 1
#endif

#if defined(TCCORE_BACKEND_HIP) || defined(TCCORE_BACKEND_CUDA)
#define TCCORE_GPU 1
#define TCCORE_HD __host__ __device__
#define TCCORE_DEVICE __device__
#define TCCORE_FORCEINLINE __forceinline__
#else
#define TCCORE_HD
#define TCCORE_DEVICE
#define TCCORE_FORCEINLINE inline
#endif

// True only during the device compilation pass.
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#define TCCORE_DEVICE_PASS 1
#endif

// Wave (AMD) / warp (NVIDIA) width. Never hard-code 32: CDNA is wave64,
// RDNA and NVIDIA are 32. Zero means "unknown in this compilation pass";
// code that depends on it must only use it in the device pass.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE__)
#define TCCORE_WAVE_SIZE __AMDGCN_WAVEFRONT_SIZE__
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
#define TCCORE_WAVE_SIZE __AMDGCN_WAVEFRONT_SIZE
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__))
#define TCCORE_WAVE_SIZE 32
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
#define TCCORE_WAVE_SIZE 64
#elif defined(__CUDA_ARCH__)
#define TCCORE_WAVE_SIZE 32
#else
#define TCCORE_WAVE_SIZE 0
#endif

namespace tccore {

// Architecture tags, used by libraries that accept an Arch<> option.
enum class arch {
    any, host,
    sm_75, sm_80, sm_86, sm_87, sm_89, sm_90, sm_100, sm_120,
    gfx90a, gfx942, gfx950, gfx1100, gfx1200, gfx1201,
    unknown_nvidia, unknown_amd,
};

TCCORE_HD constexpr arch compiled_arch() {
#if defined(__gfx942__)
    return arch::gfx942;
#elif defined(__gfx950__)
    return arch::gfx950;
#elif defined(__gfx90a__)
    return arch::gfx90a;
#elif defined(__gfx1100__)
    return arch::gfx1100;
#elif defined(__gfx1200__)
    return arch::gfx1200;
#elif defined(__gfx1201__)
    return arch::gfx1201;
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    return arch::unknown_amd;
#elif defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 1200
    return arch::sm_120;
#elif __CUDA_ARCH__ >= 1000
    return arch::sm_100;
#elif __CUDA_ARCH__ >= 900
    return arch::sm_90;
#elif __CUDA_ARCH__ >= 890
    return arch::sm_89;
#elif __CUDA_ARCH__ >= 870
    return arch::sm_87;
#elif __CUDA_ARCH__ >= 860
    return arch::sm_86;
#elif __CUDA_ARCH__ >= 800
    return arch::sm_80;
#elif __CUDA_ARCH__ >= 750
    return arch::sm_75;
#else
    return arch::unknown_nvidia;
#endif
#else
    return arch::host;
#endif
}

}  // namespace tccore
