# Host integration evidence — December 3, 2026

All eight existing/new CTest suites pass. The end-to-end C++ suite passes 124 checks. All eight canonical-file-to-complex-image runs pass the independent reference contract. These are synthetic fixtures and CPU host emulation; they do not measure GPU throughput, external-memory traffic, energy or real sensor fidelity.

| FFT | Pulse batch | Managed buffers (bytes) | Complex relative L2 | Phase p99 (rad) |
|---|---:|---:|---:|---:|
| 256 | 65 | 462,544 | 8.303e-06 | 1.689e-05 |
| 256 | 16 | 126,600 | 8.319e-06 | 1.715e-05 |
| 256 | 7 | 64,896 | 8.322e-06 | 1.725e-05 |
| 256 | 1 | 23,760 | 8.303e-06 | 1.689e-05 |
| 1024 | 65 | 462,544 | 8.307e-06 | 1.691e-05 |
| 1024 | 16 | 126,600 | 8.323e-06 | 1.724e-05 |
| 1024 | 7 | 64,896 | 8.315e-06 | 1.730e-05 |
| 1024 | 1 | 23,760 | 8.307e-06 | 1.691e-05 |

Managed buffers exclude the explicitly documented FFT/emulator/reader/runtime overhead; process peak RSS is separately retained in `summary.json`. Batching does not establish reduced memory traffic. The synthetic acquisition has 65 pulses, 427 range samples per pulse, 65 chirp samples, a 32×32 complex output and three reflectors, including fractional/off-grid targets. See the metadata in the JSON for authoritative dimensions.

`summary.json` retains source/input/output/executable hashes, platform, commands, stage timings, process RSS and numerical metrics. `execution_checks.txt` retains the extended integration tests; `ctest.log` retains the complete suite. Reproduce with `python3 tools/run_execution_host.py --output reports/a-fresh-run` after building. Raw and image binaries are regenerated rather than committed.

No hardware gate has passed. Next implementation milestone: HIP orchestration of the same graph with explicit device allocations, transfer boundaries and the same correctness checks.
