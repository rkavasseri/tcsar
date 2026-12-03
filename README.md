# tcsar

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24686297.svg)](https://doi.org/10.5281/zenodo.24686297)
[![host-tests](https://github.com/rkavasseri/tcsar/actions/workflows/host-tests.yml/badge.svg)](https://github.com/rkavasseri/tcsar/actions/workflows/host-tests.yml)

Fused radar and InSAR kernels for AMD Instinct GPUs (CDNA3/CDNA4 matrix
cores), measured against the vendor libraries. The same header-only sources
compile with HIP and CUDA and run under host emulation for testing; NVIDIA
is used for correctness CI.

## Execution architecture branch

The [execution architecture](docs/execution-architecture/README.md) now connects
**raw complex chirped echoes → K3 range compression → K8 backprojection →
phase-preserving complex image**. A runnable host integration supports bounded
pulse batches, canonical acquisition files, explicit memory accounting and an
independent numerical reference. See [src/execution](src/execution/) for the
code and [the contract](docs/execution-architecture/CONTRACT.md) for input,
phase, normalization and measurement semantics. GPU orchestration, real raw
acquisitions, measured traffic/energy and the FPGA/ASIC case are explicitly
tracked as subsequent milestones; the host results are not accelerator benchmarks.

## What is here

| Directory | Kernel | Result on AMD (MI325X gfx942 / MI355X gfx950) |
|---|---|---|
| [`tceig/`](tceig/) | Fused phase linking: coherence matrix (FP32 or FP16x3 matrix-core HERK) + leading eigenpairs by subspace iteration, one kernel per batch of pixels | 1.06–10.6× vs MAGMA 2.10 batched Jacobi, 2–40× vs hipSOLVER `heevj`, 2–30× vs rocSOLVER `heevx`; 1.3–1.8× vs dolphin (JAX) on a real Sentinel-1 stack with 160× smaller p99 phase error |
| [`src/k3_fastconv/`](src/k3_fastconv/) | Fused range compression (FFT, matched filter, IFFT) | 1.53–1.84× vs the best hipFFT pipeline |
| [`src/backprojection/`](src/backprojection/) | Back-projection: K8 tiled gather; K4 Chebyshev butterfly with GEMM-shaped levels | K8: 366–525 Gbp/s. K4: 1.45× (MI355X) and 1.65× (MI325X) over K8 at n = 4096, −61.6 dB |
| [`src/rda_azimuth/`](src/rda_azimuth/) | Range-Doppler azimuth (RCMC + azimuth compression) | Correct; 0.84–1.11× vs vendor, so **not** a speedup yet |
| [`tcfft/`](tcfft/) | Device-callable FFT building blocks, matrix-core DFT stages | Used by the kernels above; accuracy in [tcfft/ACCURACY.md](tcfft/ACCURACY.md) |
| [`tccore/`](tccore/) | Backend, architecture and wave-size detection; complex type | — |

Raw JSON from every hardware run is committed under [`results/`](results/)
and the per-library `results/` folders. Design notes:
[docs/DESIGN.md](docs/DESIGN.md), [docs/K4_DESIGN.md](docs/K4_DESIGN.md);
current state: [docs/STATUS.md](docs/STATUS.md).

## Build and test

Host emulation (no GPU needed; this is what CI runs):
```sh
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
```
GPU builds:
```sh
cmake -S . -B build -DTCFFT_HIP=ON  -DCMAKE_HIP_ARCHITECTURES=gfx942   # or gfx950
cmake -S . -B build -DTCFFT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
```
The AMD benchmark procedure (vendor baselines, MAGMA, dolphin) is in
[docs/AMD_RUN.md](docs/AMD_RUN.md) and [`tools/run_gpu.sh`](tools/run_gpu.sh).

## Reproducing the paper

`paper/pasc27/` holds the PASC'27 submission on `tceig`. Its tables are
generated from the committed results by `paper/pasc27/figures/make_tables.py`;
[paper/pasc27/README.md](paper/pasc27/README.md) maps each table to its raw
data. The real-data stack (OPERA CSLC-S1, burst T071_151230_IW2) is fetched
with `tceig/bench/fetch_cslc_stack.py` (needs a free NASA Earthdata login).

## Citing

See [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button). Software DOI (all versions):
[10.5281/zenodo.24686297](https://doi.org/10.5281/zenodo.24686297); v0.1.0:
[10.5281/zenodo.24686298](https://doi.org/10.5281/zenodo.24686298).

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
