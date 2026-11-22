// tcfft/host.h: host emulation of a Block. Runs the exact per-thread stage
// functions the device runs, with each barrier emulated by finishing every
// thread's read phase before any write phase. Used by the tests and as a
// CPU fallback; not tuned for CPU speed.
#pragma once

#include <cstddef>
#include <vector>

#include "tcfft.h"

namespace tcfft::host {

template <class FFT>
void execute(typename FFT::value_type* data /* one FFT, size FFT::size */) {
    using V = typename FFT::value_type;
    constexpr unsigned T = FFT::threads_per_fft, E = FFT::elements_per_thread;
    struct regs { V v[E]; };
    std::vector<regs> r(T);
    unsigned ns = 1;
    auto stage = [&](auto radix) {
        constexpr unsigned R = decltype(radix)::value;
        for (unsigned t = 0; t < T; ++t) FFT::template read_phase<R>(data, t, ns, r[t].v);
        for (unsigned t = 0; t < T; ++t) FFT::template write_phase<R>(data, t, ns, r[t].v);
        ns *= R;
    };
    if constexpr (FFT::has_radix2_stage) stage(std::integral_constant<unsigned, 2>{});
    for (unsigned s = 0; s < FFT::log2_size / 2; ++s) stage(std::integral_constant<unsigned, 4>{});
}

// Out-of-place batched transform of `batch` contiguous FFTs.
template <class FFT>
void run(const typename FFT::value_type* in, typename FFT::value_type* out, std::size_t batch) {
    for (std::size_t b = 0; b < batch; ++b) {
        for (unsigned i = 0; i < FFT::size; ++i) out[b * FFT::size + i] = in[b * FFT::size + i];
        execute<FFT>(out + b * FFT::size);
    }
}

}  // namespace tcfft::host
