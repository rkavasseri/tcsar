// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcfft/host.h: host emulation of a Block. Runs the same stage and tile code
// the device runs (matrix tiles via the scalar mma backend). Used by the tests
// and as a CPU fallback; not tuned for CPU speed. Plain C++ builds only.
#pragma once

#include <cstddef>

#include "tcfft.h"

#if defined(TCCORE_GPU)
#error "tcfft/host.h is for host (non-CUDA/HIP) builds"
#endif

namespace tcfft::host {

template <class FFT>
void execute(typename FFT::value_type* data) { FFT::emulate(data); }

// Out-of-place batched transform of `batch` contiguous FFTs.
template <class FFT>
void run(const typename FFT::value_type* in, typename FFT::value_type* out, std::size_t batch) {
    for (std::size_t b = 0; b < batch; ++b) {
        for (unsigned i = 0; i < FFT::size; ++i) out[b * FFT::size + i] = in[b * FFT::size + i];
        execute<FFT>(out + b * FFT::size);
    }
}

}  // namespace tcfft::host
