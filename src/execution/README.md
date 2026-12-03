# End-to-end SAR execution

Start with [the architecture and implementation milestones](../../docs/execution-architecture/README.md) and [the data/phase/memory contract](../../docs/execution-architecture/CONTRACT.md).

Implemented: a file-backed host path from complex raw chirped echoes through existing K3 range compression and K8 backprojection to a complex image, with full-aperture or bounded pulse scheduling and an independent direct reference. GPU integration and hardware performance are open milestones.

```sh
cmake -S . -B build && cmake --build build -j 4
ctest --test-dir build --output-on-failure -R execution
python3 tools/run_execution_host.py --output reports/execution-host
```

| Component | Role |
|---|---|
| `include/tcsar/execution/contract.h` | Acquisition validation, pulse source and explicit-buffer planner |
| `include/tcsar/execution/host.h` | K3/K8 scheduling, accumulation and stage accounting |
| `include/tcsar/execution/io.h` | Canonical raw files and bounded reads |
| `include/tcsar/execution/fixture.h` | Fractional-delay raw LFM synthetic acquisition |
| `include/tcsar/execution/reference.h` | Independent direct correlation/focusing and numerical metrics |
| `tools/run_host.cpp` | Generate or process acquisition files; preserve complex output |
| `tests/host_test.cpp` | End-to-end correctness, schedule invariance within bounds and failure cases |

No sensor downloads, paid hardware provisioning, or accelerator performance claims occur in this host workflow.
