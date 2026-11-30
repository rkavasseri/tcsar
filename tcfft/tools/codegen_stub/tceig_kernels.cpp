// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tceig kernels for tools/codegen_check.sh (device code only).
#define TCEIG_KERNELS_ONLY 1
#include <tceig/kernels.h>
using namespace tceig;
#define PL(T) template __global__ void tceig::phase_link_kernel<T>(const cf*, image, unsigned, unsigned, int, std::size_t, std::size_t, cf*, float*, int*);
#define MK(T) template __global__ void tceig::matrix_kernel<T>(const cf*, std::size_t, cf*, float*, int*);
using V16 = Block<Size<16>, Vectors<1>>;
using V32 = Block<Size<32>, Vectors<1>>;
using V64 = Block<Size<64>, Vectors<1>>;
using M16K3 = Block<Size<16>, Vectors<3>>;
using M32B12 = Block<Size<32>, Vectors<4>, Oversample<8>>;
PL(V16) PL(V32) PL(V64) MK(M16K3) MK(M32B12)
#if defined(TCEIG_CODEGEN_MMA)
using F16 = Block<Size<16>, Vectors<1>, HerkPrec<FP16x3>>;
using F32 = Block<Size<32>, Vectors<1>, HerkPrec<FP16x3>>;
using F64 = Block<Size<64>, Vectors<1>, HerkPrec<FP16x3>>;
using B48 = Block<Size<48>, Vectors<1>, HerkPrec<BF16x3>, LdsBudget<64 * 1024>>;
PL(F16) PL(F32) PL(F64) PL(B48)
// Register cap experiment: 4 waves/SIMD -> <= 128 VGPRs.
using F16w4 = Block<Size<16>, Vectors<1>, HerkPrec<FP16x3>, MinWavesPerEU<4>>;
using F64w4 = Block<Size<64>, Vectors<1>, HerkPrec<FP16x3>, MinWavesPerEU<4>>;
using V32w4 = Block<Size<32>, Vectors<1>, MinWavesPerEU<4>>;
PL(F16w4) PL(F64w4) PL(V32w4)
#endif
#if defined(TCEIG_CODEGEN_MMA)
using F16pj = Block<Size<16>, Vectors<1>, HerkPrec<FP16x3>, RitzSolver<ParallelJacobi>>;
using F64pj = Block<Size<64>, Vectors<1>, HerkPrec<FP16x3>, RitzSolver<ParallelJacobi>>;
using V16rj = Block<Size<16>, Vectors<1>, RitzSolver<RegisterJacobi>, HerkTile<4>>;
PL(F16pj) PL(F64pj) PL(V16rj)
#endif
