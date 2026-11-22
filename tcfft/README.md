# tcfft

Device-callable FFT for GPU matrix cores, AMD-first and portable to NVIDIA.
Header-only C++17; one source compiles with hipcc/clang (HIP), nvcc (CUDA),
or a plain host compiler (emulation and tests).

**Status: F1, the vector-unit correctness baseline.** This covers C2C 1-D,
N = 2^4..2^12, FP32/FP64, forward/inverse (unnormalized, like cuFFT and rocFFT),
batched. The matrix-core paths (MFMA/WMMA/mma) and split precisions are F2.

## Use inside your own kernel

```cpp
#include <tcfft/tcfft.h>

using FFT = tcfft::Block<tcfft::Size<1024>, tcfft::Prec<tcfft::FP32>,
                         tcfft::Dir<tcfft::Forward>>;

__global__ void __launch_bounds__(FFT::block_threads)
my_kernel(const FFT::value_type* x, FFT::value_type* y, unsigned batch) {
    extern __shared__ unsigned char raw[];
    auto* lds = reinterpret_cast<FFT::value_type*>(raw);
    const unsigned first = blockIdx.x * FFT::ffts_per_block;
    const unsigned valid = min(FFT::ffts_per_block, batch - first);
    FFT::load(x + size_t(first) * FFT::size, lds, valid);
    FFT::execute(lds);
    /* fused op on lds here; __syncthreads() if it writes lds */
    FFT::store(lds, y + size_t(first) * FFT::size, valid);
}
// launch: blockDim.x = FFT::block_threads, dynamic shared = FFT::lds_bytes
```

Or use the host wrapper: `tcfft::launch<FFT>(x, y, batch, stream)` from
`<tcfft/launch.h>`. `tests/device_test.cu` has a full example that fuses
forward FFT → spectral multiply → inverse FFT in one kernel.

| Option | Default | Meaning |
|---|---|---|
| `Size<N>` | required | 16..4096, power of two |
| `Prec<P>` | `FP32` | `FP32`, `FP64` (others reserved for F2; compile error) |
| `Dir<D>` | `Forward` | `Forward` (e^-i) or `Inverse` (e^+i, unnormalized) |
| `ElementsPerThread<E>` | 8 | registers per thread; threads per FFT = N/E |
| `FFTsPerBlock<F>` | fills 256 threads | FFTs sharing one block |
| `Arch<A>` | `any` | optional guard: compile error if the device target differs |

Traits: `size`, `block_threads`, `threads_per_fft`, `ffts_per_block`,
`elements_per_thread`, `lds_bytes`, `value_type` (layout of float2/double2).

FP64 N=4096 needs 64 KiB of LDS, which is the gfx942 limit and needs the
opt-in on NVIDIA (`launch` does it). Blocks must be 1-D.

## Algorithm (F1)

Mixed radix-4/radix-2 Stockham autosort in LDS, giving natural-order output with no
bit reversal. Each stage is a read phase (LDS → registers, twiddle, radix-R
DFT) and a write phase separated by a barrier, so one buffer per FFT suffices.
No lane shuffles are used, so the path does not depend on wave64 vs warp32.
Twiddles use `sincospi[f]` on exact power-of-two ratios, never fast-math
intrinsics, so twiddle error stays at ~1 ulp.

## Build and test

```sh
cmake -S tcfft -B build && cmake --build build && ctest --test-dir build      # host
cmake -S tcfft -B build -DTCFFT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75         # nvcc
cmake -S tcfft -B build -DTCFFT_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942       # ROCm
CLANG=/opt/homebrew/opt/llvm/bin/clang++ tcfft/tools/codegen_check.sh        # no SDK needed
```

Accuracy guarantee and measured numbers: [ACCURACY.md](ACCURACY.md).
