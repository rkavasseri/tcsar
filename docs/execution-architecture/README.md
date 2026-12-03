# SAR execution architecture: one complete workflow

December 3, 2026. Development branch: `execution-architecture`.

Build a programmable, memory-efficient radar execution engine, with a path from existing GPUs to FPGA/ASIC implementation. The first workload is **monostatic spotlight SAR: decoded raw complex chirped echoes and known platform positions to a focused complex image on a flat Cartesian ground plane**. The output retains phase. It is not a detected intensity image, a map-projected product, or a radiometrically calibrated mission SLC.

The branch now contains a working host implementation of this complete computational path. GPU orchestration, hardware traffic/energy measurements and independent real-raw-data validation remain implementation milestones. Existing isolated kernel speedups do not establish an end-to-end or silicon advantage.

## Executable processing graph

```mermaid
flowchart LR
    R[Raw complex echo pulse batch] --> V[Validate geometry and finite inputs]
    T[Known transmit chirp] --> H[Normalized conjugate-reversed filter]
    V --> K3[K3 overlap-save range compression]
    H --> K3
    K3 --> K8[K8 tiled backprojection]
    P[Platform position per pulse] --> K8
    K8 --> A[Complex image accumulation]
    A --> O[Pulse-normalized complex image and provenance]
```

The reference computes direct long-double correlation and backprojection independently of K3's FFTs and K8's phase approximation. A materialized schedule uses the entire aperture as one batch. A bounded schedule reads a selected number of pulses, compresses and backprojects them, accumulates their contributions, and releases/reuses the batch buffers. Both execute the same mathematical workflow.

The initial path uses K3 FP32 and K8, whose interfaces already match once sample-origin, filter-delay and normalization conventions are explicit. K4 becomes a later alternative focusing backend for this same workload. `tceig` is a separate multi-acquisition architecture workload; it is not inserted into the single-acquisition focusing chain. RDA/chirp-scaling/omega-K remain necessary competitive baselines where their assumptions fit the selected acquisition.

## Run the implemented path

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure -j 4
python3 tools/run_execution_host.py --output reports/execution-host
```

The last command generates continuous fractional-delay LFM raw echoes, writes the canonical input files, then executes eight complete file-to-image runs: FFT lengths 256/1024 and pulse batches 65/16/7/1. It saves complex images, input/output hashes, stage and file-to-image timings, buffer counts, process peak RSS, and independent-reference errors. Output directories refuse overwrite. CPU emulation is a correctness/integration backend, not an optimized CPU or GPU benchmark.

For an existing canonical acquisition:

```sh
build/src/execution/sar_execution_host --input /path/to/acquisition \
  --output reports/my-image --batch 8 --fft 1024 --budget 67108864
```

`--budget` bounds the explicitly managed engine buffers only. It is **not a process-RSS, total-device-memory, or SRAM guarantee**. FFT/emulator workspaces, allocator overhead, source metadata/reader buffers and runtime state are additional. `--reference` optionally computes an expensive full-materialization oracle after execution timing/RSS; use it only for small fixtures. See [the data and numerical contract](CONTRACT.md).

## What has to become the architecture

The useful target is a schedule that achieves the required complex-image quality while reducing measured external-memory traffic, live storage, latency or joules per completed image. Batching alone only establishes a smaller live range history. It can increase image read/modify/write traffic and launch overhead. No traffic or energy saving is inferred from smaller allocations.

Represent each operation with its input/output layout, coordinate domain, precision, required halo, legal tile boundaries and lifetime. Track three distinct things:

1. **Capacity:** raw/processed pulse buffers, persistent image, temporary image, trajectory, filter spectra, FFT workspace, queues and runtime reserve. Account host, HBM/DRAM and shared SRAM separately.
2. **Traffic:** logical reads/writes from the graph, transfers at interfaces, and measured hardware-counter traffic. Cache effects and redundant reads make these different quantities.
3. **Arithmetic:** complex multiplications, FFTs, interpolation, geometry/phase calculations and accumulation, with numerical tolerances for the final image.

A candidate GPU schedule uses one persistent image plus bounded raw/range buffers, precomputes the matched-filter spectrum once, retains trajectory metadata, and reuses allocations. Start with a single stream; add double buffering only with explicit event ownership and memory-budget accounting. All batches contribute exactly once before image publication. Later, evaluate image tiling and range-window staging jointly with the pulse schedule. Kernel fusion must not hide duplicated transfers, buffers or setup work.

The current host adapter uses the existing K3 emulator, which prepares its filter spectrum per batch, and K8's overwrite-output API, which requires a separate partial-image buffer. Those costs are counted or described; eliminating them belongs to the next implementation stage, not a retrospective correction to host timings.

## Full implementation sequence and acceptance

| Stage | Deliverable | Completion evidence | Status |
|---|---|---|---|
| E0: complete mathematical path | Canonical raw input, K3→K8 integration, direct reference, complex output | Fractional delays, complex reflectors, non-square/partial tiles, batch tails, invalid inputs and file round-trip tests | Implemented on host |
| E1: GPU execution | HIP orchestration using existing K3/K8, persistent buffers, checked launches/events, error propagation, setup/transfer/execute timing | Same fixtures pass on actual AMD hardware; no simulated GPU performance | Open |
| E2: fair end-to-end benchmark | Materialized K3+K8; best vendor full/OLS FFT+K8; bounded candidate; suitable conventional focusing baseline | Same acquisition, output grid, precision contract and input/output boundaries; memory-matched tiled competitors | Open |
| E3: real acquisition | Independently sourced decoded raw I/Q, chirp, trajectory, sample origins and trusted focusing result | Provenance, held-out acquisition(s), image/phase/point-response checks; failures retained | Open |
| E4: memory architecture | Explicit workspace planner, image/pulse tiling, scratchpad sweep and counter validation | Predicted allocations agree with allocations; modeled traffic checked against counters; throughput/latency/energy tradeoffs | Open |
| E5: hardware prototype | One chosen workload mapped to FPGA or architecture simulator | Measured/model-validated resource, bandwidth, throughput, power and precision budget against existing processors | Open |

GPU E1 should expose the same acquisition/plan/result semantics as the host backend. Add a conditional `sar_execution_hip` executable and CTest fixture under `TCFFT_HIP`; retain CUDA portability as a separately tested backend. Use `fastconv::compressor<N,FP32>::prepare` once per filter, `run` for pulse batches, and K8 for focusing. An accumulation-capable K8 variant can remove the temporary image if its numerical/order and ownership semantics are verified. Check actual device LDS limits before launch. Backend workspace/reserve must be included before interpreting a budget as a complete device bound.

No available AMD device is assumed by the host build. E1 is not done merely because code compiles or existing individual kernels have hardware results.

## Benchmark contract before architecture claims

Freeze the chosen acquisition(s), shape sweep, quality tolerances, workload weights, precision, compiler flags and device configuration before scoring a new candidate. Record the best applicable baseline, not only the previous local version. Tune baselines with the same development budget. Report failures and all shapes, including small-workload regressions.

- Quality: compare the complex image without fitted global phase or amplitude correction. Report complex relative L2, phase error at declared signal levels, target location and peak magnitude, plus PSLR/ISLR on independent point-target fixtures. Image grid/range origin and normalization must match.
- Timing: separately report one-time setup, cold file/host-to-image latency, warm device-resident execution, host/device transfers and output writes. Use warmups and repeated samples; retain distribution and run metadata. Pipeline throughput requires multiple acquisitions, not a single kernel launch.
- Memory: report actual peak device allocation including vendor FFT workspace, process RSS where relevant, shared memory, register spills and memory-budget failures. The host's `managed_buffer_bytes` is only one ledger entry.
- Traffic/energy: record hardware counters and their scope. Integrate measured board energy over complete processing, with idle treatment stated. An SRAM simulator or GPU proxy is not ASIC energy evidence.
- Scientific conditions: test fractional delays, off-grid targets, high dynamic range, noise, low SNR, range-window edges, long apertures and phase sensitivity. Extend to trajectory perturbations only with an independently valid reference.

There is no invented universal startup threshold in this setup. Establish a specific radar builder's sample rate, image size, latency, power, memory and quality requirements. A silicon case requires an advantage that survives the complete workload, a competitive FPGA/GPU baseline, and implementation/qualification economics. Host correctness permits GPU integration; it does not authorize a performance or business claim.

## Real data and scope boundaries

The checked-in fixture is synthetic raw chirped data and is labeled as such. Range-compressed public data may validate a focusing kernel but cannot stand in for the raw-to-image benchmark. Processed Sentinel-1 CSLC/GRD products do not supply the missing raw-echo test. Obtain a usable raw acquisition and decoder/provenance before E3; do not silently substitute a focused product or fabricate unavailable metadata.

Initial assumptions: monostatic, coherent stop-go acquisition, known transmit envelope and platform position for each pulse, flat ground plane, sufficiently sampled range envelope, no missing pulses, and no atmosphere/antenna/radiometric corrections. The engine accepts decoded I/Q after mission-specific unpacking/calibration. Packet decoding, autofocus, DEM correction, geocoding, detection, phase linking, compression, downlink policy, fault tolerance and flight qualification are additional work, not implied capabilities.

The starting point is a verified execution graph whose data movement can be redesigned. The intended product remains a radar execution engine and, if the hardware evidence warrants it, radar silicon.
