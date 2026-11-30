// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Host emulation of tcsar::fastconv (same segment addressing, tcfft host
// emulator for the transforms). For tests and CPU fallback.
#pragma once

#include <tcfft/host.h>

#include <vector>

#include "fastconv.h"

namespace tcsar::fastconv::host {

template <unsigned N, class P>
void run(const complex<float>* x, std::size_t x_stride, const complex<float>* h, complex<float>* y,
         std::size_t y_stride, geometry g, unsigned rows) {
    using Fwd = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Forward>>;
    using Inv = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Inverse>>;
    using Spec = tcfft::Block<tcfft::Size<N>, tcfft::Prec<tcfft::FP32>, tcfft::Dir<tcfft::Forward>>;
    std::vector<complex<float>> hs(N, complex<float>{0, 0}), seg(N);
    for (unsigned i = 0; i < g.taps; ++i) hs[i] = h[i];
    tcfft::host::execute<Spec>(hs.data());
    for (auto& v : hs) v = {v.re / float(N), v.im / float(N)};
    const unsigned segs = segments_per_row(g, N), V = valid_per_segment(N, g.taps);
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned s = 0; s < segs; ++s) {
            for (unsigned i = 0; i < N; ++i) {
                const long long idx = input_index(g, N, s, i);
                seg[i] = (idx >= 0 && idx < (long long)g.nx) ? x[row * x_stride + idx] : complex<float>{0, 0};
            }
            tcfft::host::execute<Fwd>(seg.data());
            for (unsigned i = 0; i < N; ++i) seg[i] = seg[i] * hs[i];
            tcfft::host::execute<Inv>(seg.data());
            for (unsigned v = 0; v < V && s * V + v < g.ny; ++v) y[row * y_stride + s * V + v] = seg[v + g.taps - 1];
        }
}

}  // namespace tcsar::fastconv::host
