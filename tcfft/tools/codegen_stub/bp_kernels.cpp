// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K8 back-projection and K4.1 butterfly kernels for tools/codegen_check.sh (device code only).
#define TCSAR_KERNELS_ONLY 1
#include <tcsar/backprojection.h>
#include <tcsar/butterfly.h>
template __global__ void tcsar::bp::bp_tiled_kernel<32>(const tcsar::bp::cf*, const tcsar::bp::pos3*, tcsar::bp::geometry, tcsar::bp::cf*);
// naive kernel is a plain __global__ (instantiated by inclusion)
namespace k4 = tcsar::k4;
#define K4_LEVEL(Q, S) template __global__ void k4::level_kernel<Q, S>(k4::params, unsigned, const float*, const k4::cf*, k4::cf*);
K4_LEVEL(4, true) K4_LEVEL(4, false) K4_LEVEL(5, true) K4_LEVEL(5, false) K4_LEVEL(6, true) K4_LEVEL(6, false)
