// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Minimal device-runtime stub for tools/codegen_check.sh. Not a runtime.
// Minimal device-runtime stub for codegen checks without vendor SDKs.
#pragma once
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#if defined(__HIP__)
#define __launch_bounds__(x) __attribute__((amdgpu_flat_work_group_size(1, x)))
#else
#define __launch_bounds__(x) __attribute__((launch_bounds(x)))
#endif
struct tid_t {
#if defined(__HIP__)
  __device__ unsigned get_x() const { return __builtin_amdgcn_workitem_id_x(); }
  __device__ unsigned get_y() const { return __builtin_amdgcn_workitem_id_y(); }
#else
  __device__ unsigned get_x() const { return __nvvm_read_ptx_sreg_tid_x(); }
  __device__ unsigned get_y() const { return __nvvm_read_ptx_sreg_tid_y(); }
#endif
  __declspec(property(get = get_x)) unsigned x;
  __declspec(property(get = get_y)) unsigned y;
};
extern const __device__ tid_t threadIdx;
struct bid_t {
#if defined(__HIP__)
  __device__ unsigned get_x() const { return __builtin_amdgcn_workgroup_id_x(); }
  __device__ unsigned get_y() const { return __builtin_amdgcn_workgroup_id_y(); }
#else
  __device__ unsigned get_x() const { return __nvvm_read_ptx_sreg_ctaid_x(); }
  __device__ unsigned get_y() const { return __nvvm_read_ptx_sreg_ctaid_y(); }
#endif
  __declspec(property(get = get_x)) unsigned x;
  __declspec(property(get = get_y)) unsigned y;
};
extern const __device__ bid_t blockIdx;
struct bdim_t {
#if defined(__HIP__)
  __device__ unsigned get_x() const { return __builtin_amdgcn_workgroup_size_x(); }
  __device__ unsigned get_y() const { return __builtin_amdgcn_workgroup_size_y(); }
#else
  __device__ unsigned get_x() const { return __nvvm_read_ptx_sreg_ntid_x(); }
  __device__ unsigned get_y() const { return __nvvm_read_ptx_sreg_ntid_y(); }
#endif
  __declspec(property(get = get_x)) unsigned x;
  __declspec(property(get = get_y)) unsigned y;
};
extern const __device__ bdim_t blockDim;
#if defined(__HIP__)
__device__ inline void __syncthreads() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); }
extern "C" __device__ float __ocml_sincospi_f32(float, __attribute__((address_space(5))) float*);
#else
// __syncthreads is a clang builtin for NVPTX
#endif
#if defined(__HIP__)
__device__ inline float __shfl_xor(float v, int m, int width = 64) {
  const int lane = __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ m) << 2, __builtin_bit_cast(int, v)));
}
#endif
#if defined(__HIP__)
// Inline (call-free) math so register counts resemble hipcc, whose ocml
// bitcode is inlined. Accuracy is irrelevant: codegen only.
__device__ inline float sqrtf(float x) { return __builtin_sqrtf(x); }
__device__ inline void sincospif(float x, float* s, float* c) {
  *s = __builtin_sinf(3.14159265f * x);
  *c = __builtin_cosf(3.14159265f * x);
}
extern "C" __device__ void sincospi(double, double*, double*);  // no f64 sin lowering
#else
extern "C" __device__ void sincospif(float, float*, float*);
extern "C" __device__ void sincospi(double, double*, double*);
extern "C" __device__ float sqrtf(float);
#endif
__device__ inline unsigned atomicMax(unsigned* p, unsigned v) { return __atomic_fetch_max(p, v, __ATOMIC_RELAXED); }
__device__ inline double sqrt(double x) { return __builtin_sqrt(x); }
__device__ inline double floor(double x) { return __builtin_floor(x); }
__device__ inline float floorf(float x) { return __builtin_floorf(x); }
__device__ inline float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
