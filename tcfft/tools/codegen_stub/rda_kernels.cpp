// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// RDA azimuth kernels for tools/codegen_check.sh (device code only).
#include <tcsar/rda_azimuth.h>
using I2 = tcfft::Block<tcfft::Size<2048>, tcfft::Prec<tcfft::FP32>, tcfft::Dir<tcfft::Inverse>>;
using I4 = tcfft::Block<tcfft::Size<4096>, tcfft::Prec<tcfft::FP32>, tcfft::Dir<tcfft::Inverse>>;
template __global__ void tcsar::rda::azimuth_kernel<I2>(const tcsar::rda::cf*, tcsar::rda::cf*, tcsar::rda::geometry, const float*, const tcsar::rda::doppler_coef*);
template __global__ void tcsar::rda::azimuth_kernel<I4>(const tcsar::rda::cf*, tcsar::rda::cf*, tcsar::rda::geometry, const float*, const tcsar::rda::doppler_coef*);
#if defined(RDA_CODEGEN_MMA)
using M4 = tcfft::Block<tcfft::Size<4096>, tcfft::Prec<tcfft::FP16x3>, tcfft::Dir<tcfft::Inverse>>;
template __global__ void tcsar::rda::azimuth_kernel<M4>(const tcsar::rda::cf*, tcsar::rda::cf*, tcsar::rda::geometry, const float*, const tcsar::rda::doppler_coef*);
#endif
