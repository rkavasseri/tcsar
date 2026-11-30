// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcfft/launch.h: thin host wrapper over the device-callable Block API.
#pragma once

#include <cstddef>

#include "tcfft.h"

#if !defined(TCCORE_GPU)
#error "tcfft/launch.h requires a CUDA or HIP compiler"
#endif

#if defined(TCCORE_BACKEND_HIP)
#define TCFFT_RT(x) hip##x
#else
#define TCFFT_RT(x) cuda##x
#endif

namespace tcfft {
namespace detail {
template <class FFT>
__global__ void __launch_bounds__(FFT::block_threads)
batched_kernel(const typename FFT::value_type* x, typename FFT::value_type* y, std::size_t batch) {
    extern __shared__ __attribute__((aligned(32))) unsigned char raw[];
    auto* lds = reinterpret_cast<typename FFT::value_type*>(raw);
    const std::size_t first = std::size_t(blockIdx.x) * FFT::ffts_per_block;
    const std::size_t left = batch - first;
    const unsigned valid = left < FFT::ffts_per_block ? unsigned(left) : FFT::ffts_per_block;
    FFT::load(x + first * FFT::size, lds, valid);
    FFT::execute(lds);
    FFT::store(lds, y + first * FFT::size, valid);
}
}  // namespace detail

using stream_t = TCFFT_RT(Stream_t);
using error_t = TCFFT_RT(Error_t);

// Out-of-place (x != y) or in-place (x == y) batched transform.
template <class FFT>
error_t launch(const typename FFT::value_type* x, typename FFT::value_type* y, std::size_t batch,
               stream_t stream = 0) {
    if (batch == 0) return TCFFT_RT(Success);
    auto kernel = detail::batched_kernel<FFT>;
    if (FFT::lds_bytes > 48 * 1024) {
        const error_t e = TCFFT_RT(FuncSetAttribute)(reinterpret_cast<const void*>(kernel),
                                                     TCFFT_RT(FuncAttributeMaxDynamicSharedMemorySize),
                                                     int(FFT::lds_bytes));
        if (e != TCFFT_RT(Success)) return e;
    }
    const std::size_t blocks = (batch + FFT::ffts_per_block - 1) / FFT::ffts_per_block;
    kernel<<<dim3(unsigned(blocks)), dim3(FFT::block_threads), FFT::lds_bytes, stream>>>(x, y, batch);
    return TCFFT_RT(GetLastError)();
}

}  // namespace tcfft
