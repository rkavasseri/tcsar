# tcfft

Device-callable FFT for GPU matrix cores, AMD-first and portable to NVIDIA.
Header-only C++17; one source compiles with hipcc/clang (HIP), nvcc (CUDA),
or a plain host compiler (emulation and tests).

**Status: F1 (vector path) and F2 (matrix path) are implemented and tested
on a Tesla T4.**
- **Vector path:** C2C 1-D, N = 2^4..2^12, FP32/FP64. It matches or beats
  cuFFT on batched sizes up to 2048.
- **Matrix path:** N = 2^8..2^12, FP16x3 / FP16 / BF16x3 / BF16. It runs on
  Tensor Cores (WMMA) or, on AMD, MFMA, with per-tile block floating point.
  FP16x3 reaches about 2× FP32 error. It is slower than cuFFT for standalone
  batched FFTs on the T4, which are memory-bound; see ACCURACY.md.

Both directions are unnormalized, like cuFFT and rocFFT, and both are batched.
The AMD MFMA backend compiles for gfx942/gfx950 but has not run yet.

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
| `Prec<P>` | `FP32` | `FP32`, `FP64` (vector); `FP16x3`, `BF16x3`, `FP16`, `BF16` (matrix, N ≥ 256; below that they run FP32 vector) |
| `Dir<D>` | `Forward` | `Forward` (e^-i) or `Inverse` (e^+i, unnormalized) |
| `ElementsPerThread<E>` | 8 | vector path: registers per thread; threads per FFT = N/E |
| `WavesPerFFT<W>` | tuned | matrix path: waves cooperating on one FFT (≤ N/256) |
| `FFTsPerBlock<F>` | fills 256 threads | FFTs sharing one block |
| `Arch<A>` | `any` | optional guard: compile error if the device target differs |

Traits: `size`, `block_threads`, `threads_per_fft`, `ffts_per_block`,
`lds_bytes`, `uses_matrix_cores`, `value_type` (layout of float2/double2).
The LDS layout differs between the paths: interleaved on the vector path,
planar fp32 plus 16-bit staging on the matrix path. Fused code should use
`FFT::get(lds, fft, i)` and `FFT::set(lds, fft, i, v)`.

FP64 N=4096 needs 64 KiB of LDS, which is the gfx942 limit and needs the
opt-in on NVIDIA (`launch` does it). Blocks must be 1-D.

## Algorithm: vector path (F1)

Mixed radix-4/radix-2 Stockham autosort in LDS, giving natural-order output with no
bit reversal. Each stage is a read phase (LDS → registers, twiddle, radix-R
DFT) and a write phase separated by a barrier, so one buffer per FFT suffices.
No lane shuffles are used, so the path does not depend on wave64 vs warp32.
Twiddles use `sincospi[f]` on exact power-of-two ratios, never fast-math
intrinsics, so twiddle error stays at ~1 ulp.

## Algorithm: matrix path (F2)

Each radix-16 Stockham stage processes 16 butterflies as one complex GEMM,
Y = F16·X, run as real 16×16×16 MMAs with fp32 accumulation:
- FP16x3/BF16x3 use 12 MMAs per tile (hi·hi, hi·lo and lo·hi for each of
  the 4 real products).
- FP16/BF16 use 4 MMAs per tile.

Before rounding to 16 bits, each tile is scaled by a power of two so that
max|X| < 1. This per-tile BFP keeps 120 dB of input dynamic range. Residual
radix-2/4/8 stages run on vector units. The DFT-16 constants are hi/lo bit
patterns built at compile time. The backend lives in `tccore/mma.h`: WMMA on
NVIDIA, `v_mfma_f32_16x16x16_*` on CDNA, and a scalar host emulator.

## Build and test

```sh
cmake -S . -B build && cmake --build build && ctest --test-dir build          # host (both paths)
cmake -S tcfft -B build -DTCFFT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75         # nvcc
cmake -S tcfft -B build -DTCFFT_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942       # ROCm
CLANG=/opt/homebrew/opt/llvm/bin/clang++ tcfft/tools/codegen_check.sh        # no SDK needed
# Colab T4: tools/colab_f2.py (device test + cuFFT benchmark), bench/tune_matrix.cu
```

Accuracy guarantee and measured numbers: [ACCURACY.md](ACCURACY.md).
