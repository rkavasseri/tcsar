// tceig kernels for tools/codegen_check.sh (device code only).
#include <tceig/kernels.h>
template <unsigned N, unsigned K>
using E = tceig::Block<tceig::Size<N>, tceig::Vectors<K>>;
template __global__ void tceig::phase_link_kernel<E<32, 1>>(const tceig::cf*, tceig::image, unsigned, unsigned, int, std::size_t, std::size_t, tceig::cf*, float*, int*);
template __global__ void tceig::phase_link_kernel<E<64, 1>>(const tceig::cf*, tceig::image, unsigned, unsigned, int, std::size_t, std::size_t, tceig::cf*, float*, int*);
template __global__ void tceig::matrix_kernel<E<16, 3>>(const tceig::cf*, std::size_t, tceig::cf*, float*, int*);
template __global__ void tceig::matrix_kernel<tceig::Block<tceig::Size<32>, tceig::Vectors<4>, tceig::Oversample<8>>>(const tceig::cf*, std::size_t, tceig::cf*, float*, int*);
template __global__ void tceig::matrix_kernel<E<64, 2>>(const tceig::cf*, std::size_t, tceig::cf*, float*, int*);
