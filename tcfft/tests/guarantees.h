// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Accuracy guarantees per precision (normwise, vs the long-double reference).
// unit = effective significand rounding unit of the format the GEMM sees.
//   rel_l2  <= l2_c  * unit * log2 N
//   rel_max <= max_c * unit * log2 N
// Calibrated from measured worst cases with margin; see ACCURACY.md.
#pragma once

#include <cmath>
#include <limits>

#include "common.h"

namespace tcfft_test {

template <class P> struct guarantee;
template <> struct guarantee<tcfft::FP32> {
    static constexpr double unit = 1.1920928955078125e-07, l2_c = 0.5, max_c = 1.0;
    static bool holds(const stats& s, double n) { return s.rel_l2 <= l2_c * unit * std::log2(n) && s.rel_max <= max_c * unit * std::log2(n); }
};
template <> struct guarantee<tcfft::FP64> {
    static constexpr double unit = 2.220446049250313e-16, l2_c = 0.5, max_c = 1.0;
    static bool holds(const stats& s, double n) { return s.rel_l2 <= l2_c * unit * std::log2(n) && s.rel_max <= max_c * unit * std::log2(n); }
};
// Split formats are stated in FP32 units so they compare directly with FP32.
template <> struct guarantee<tcfft::FP16x3> {
    static constexpr double unit = 1.1920928955078125e-07, l2_c = 0.5, max_c = 0.75;
    static bool holds(const stats& s, double n) { return s.rel_l2 <= l2_c * unit * std::log2(n) && s.rel_max <= max_c * unit * std::log2(n); }
};
template <> struct guarantee<tcfft::BF16x3> {
    static constexpr double unit = 1.52587890625e-05 /* 2^-16 */, l2_c = 0.15, max_c = 0.25;
    static bool holds(const stats& s, double n) { return s.rel_l2 <= l2_c * unit * std::log2(n) && s.rel_max <= max_c * unit * std::log2(n); }
};
template <> struct guarantee<tcfft::FP16> {
    static constexpr double unit = 4.8828125e-04 /* 2^-11 */, l2_c = 0.25, max_c = 0.35;
    static bool holds(const stats& s, double n) { return s.rel_l2 <= l2_c * unit * std::log2(n) && s.rel_max <= max_c * unit * std::log2(n); }
};
template <> struct guarantee<tcfft::BF16> {
    static constexpr double unit = 3.90625e-03 /* 2^-8 */, l2_c = 0.25, max_c = 0.35;
    static bool holds(const stats& s, double n) { return s.rel_l2 <= l2_c * unit * std::log2(n) && s.rel_max <= max_c * unit * std::log2(n); }
};

}  // namespace tcfft_test
