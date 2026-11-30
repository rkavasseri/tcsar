// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tccore/wave.h: wave/warp-wide reductions that never assume 32 lanes.
#pragma once

#include "config.h"

namespace tccore {

TCCORE_HD TCCORE_FORCEINLINE float fmax2(float a, float b) { return a > b ? a : b; }
TCCORE_HD TCCORE_FORCEINLINE float fabs1(float a) { return a < 0 ? -a : a; }

// Max over the first `Lanes` lanes of the wave. Lanes == 1 is the host
// emulator, where one call stands for the whole wave.
template <unsigned Lanes>
TCCORE_HD TCCORE_FORCEINLINE float wave_max(float v) {
    if constexpr (Lanes > 1) {
#if defined(TCCORE_DEVICE_PASS) && defined(__CUDA_ARCH__)
#pragma unroll
        for (unsigned m = Lanes / 2; m > 0; m /= 2) v = fmax2(v, __shfl_xor_sync(0xffffffffu, v, m));
#elif defined(TCCORE_DEVICE_PASS)
#pragma unroll
        for (unsigned m = Lanes / 2; m > 0; m /= 2) v = fmax2(v, __shfl_xor(v, int(m), int(Lanes)));
#endif
    }
    return v;
}

}  // namespace tccore
