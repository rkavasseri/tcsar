// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Host emulation of tcsar::rda::azimuth_kernel (same per-sample code, tcfft
// host emulator for the transform). For tests and CPU fallback.
#pragma once

#include <tcfft/host.h>

#include <vector>

#include "rda_azimuth.h"

namespace tcsar::rda::host {

// rd/out: [n_rg][n_az]; rows [r_begin, r_end) of out are written.
template <unsigned N, class P>
void run(const cf* rd, cf* out, const geometry& g, const float* table, unsigned r_begin, unsigned r_end) {
    using Inv = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Inverse>>;
    std::vector<cf> row(N);
    std::vector<doppler_coef> coefs(N);
    make_coefs(g, coefs.data());
    const float scale = 1.0f / float(N);
    for (unsigned r = r_begin; r < r_end; ++r) {
        for (unsigned i = 0; i < N; ++i) {
            const bin_params bp = params(g, coefs[i], r);
            const cf s = rcmc_sample(rd, g, table, r, i, bp.shift_px);
            const cf h = tccore::cis_pi(bp.phase_pi);
            row[i] = {(s.re * h.re - s.im * h.im) * scale, (s.re * h.im + s.im * h.re) * scale};
        }
        tcfft::host::execute<Inv>(row.data());
        for (unsigned i = 0; i < N; ++i) out[std::size_t(r - r_begin) * N + i] = row[i];
    }
}

}  // namespace tcsar::rda::host
