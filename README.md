# tcsar

Cross-vendor matrix-core kernels for radar signal processing: the hard SAR and
radar kernels rebuilt for NVIDIA Tensor Cores and AMD Matrix Cores, each with
a measured accuracy guarantee per precision format.

This repo is the kernel library (Paper 1). End-to-end SAR/InSAR evaluation
(Paper 2) lives in the application repo and uses this one as a dependency.

| Directory | Contents | Milestone |
|---|---|---|
| `tccore/` | Shared header-only core: backend/arch/wave-size detection, complex type | M0 |
| `tcfft/` | Device-callable FFT, AMD-first | F1–F4 |
| `tceig/` | Fused batched Hermitian eigensolver | E1–E4 (not started) |
| `src/k*/` | Radar kernels K1–K8 | M1–M7 (not started) |

Design: [docs/DESIGN.md](docs/DESIGN.md).

```sh
cmake -S . -B build && cmake --build build && ctest --test-dir build
```
