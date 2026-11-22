// Minimal device-runtime stub for tools/codegen_check.sh. Not a runtime.
// Minimal device-runtime stub for codegen checks without vendor SDKs.
#pragma once
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(x) __attribute__((launch_bounds(x)))
struct tid_t {
#if defined(__HIP__)
  __device__ unsigned get_x() const { return __builtin_amdgcn_workitem_id_x(); }
#else
  __device__ unsigned get_x() const { return __nvvm_read_ptx_sreg_tid_x(); }
#endif
  __declspec(property(get = get_x)) unsigned x;
};
extern const __device__ tid_t threadIdx;
#if defined(__HIP__)
__device__ inline void __syncthreads() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); }
extern "C" __device__ float __ocml_sincospi_f32(float, __attribute__((address_space(5))) float*);
#else
// __syncthreads is a clang builtin for NVPTX
#endif
extern "C" __device__ void sincospif(float, float*, float*);
extern "C" __device__ void sincospi(double, double*, double*);
