// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K3 kernels for tools/codegen_check.sh (device code only).
#define TCSAR_KERNELS_ONLY 1
#include <tcsar/fastconv.h>
namespace fc = tcsar::fastconv;
template <unsigned N, class P>
using Fw = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Forward>>;
template <unsigned N, class P>
using Iv = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Inverse>>;
template __global__ void fc::overlap_save_kernel<Fw<4096, tcfft::FP32>, Iv<4096, tcfft::FP32>>(const tcfft::complex<float>*, std::size_t, const tcfft::complex<float>*, tcfft::complex<float>*, std::size_t, fc::geometry, unsigned);
template __global__ void fc::overlap_save_kernel<Fw<4096, tcfft::FP16x3>, Iv<4096, tcfft::FP16x3>>(const tcfft::complex<float>*, std::size_t, const tcfft::complex<float>*, tcfft::complex<float>*, std::size_t, fc::geometry, unsigned);
template __global__ void fc::overlap_save_kernel<Fw<2048, tcfft::FP16x3>, Iv<2048, tcfft::FP16x3>>(const tcfft::complex<float>*, std::size_t, const tcfft::complex<float>*, tcfft::complex<float>*, std::size_t, fc::geometry, unsigned);
