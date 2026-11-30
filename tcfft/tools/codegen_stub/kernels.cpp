// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Representative kernels for tools/codegen_check.sh.
#include <tcfft/tcfft.h>
template <class FFT>
__global__ void __launch_bounds__(FFT::block_threads) k(const typename FFT::value_type* x, typename FFT::value_type* y) {
  extern __shared__ unsigned char raw[];
  auto* lds = reinterpret_cast<typename FFT::value_type*>(raw);
  FFT::load(x, lds); FFT::execute(lds); FFT::store(lds, y);
}
template __global__ void k<tcfft::Block<tcfft::Size<16>>>(const tcfft::complex<float>*, tcfft::complex<float>*);
template __global__ void k<tcfft::Block<tcfft::Size<1024>>>(const tcfft::complex<float>*, tcfft::complex<float>*);
template __global__ void k<tcfft::Block<tcfft::Size<2048>, tcfft::Prec<tcfft::FP64>, tcfft::Dir<tcfft::Inverse>>>(const tcfft::complex<double>*, tcfft::complex<double>*);
template __global__ void k<tcfft::Block<tcfft::Size<4096>, tcfft::Prec<tcfft::FP32>, tcfft::ElementsPerThread<16>>>(const tcfft::complex<float>*, tcfft::complex<float>*);

#if defined(__HIP__) && !defined(TCFFT_NO_MATRIX)
// Matrix path (MFMA): FP16x3 / BF16x3 / FP16.
template __global__ void k<tcfft::Block<tcfft::Size<256>, tcfft::Prec<tcfft::FP16x3>>>(const tcfft::complex<float>*, tcfft::complex<float>*);
template __global__ void k<tcfft::Block<tcfft::Size<2048>, tcfft::Prec<tcfft::FP16x3>, tcfft::Dir<tcfft::Inverse>>>(const tcfft::complex<float>*, tcfft::complex<float>*);
template __global__ void k<tcfft::Block<tcfft::Size<4096>, tcfft::Prec<tcfft::BF16x3>>>(const tcfft::complex<float>*, tcfft::complex<float>*);
template __global__ void k<tcfft::Block<tcfft::Size<1024>, tcfft::Prec<tcfft::FP16>>>(const tcfft::complex<float>*, tcfft::complex<float>*);
#endif
