# Contributing

Issues and pull requests are welcome.

- Run the host tests before submitting: `cmake -S . -B build && cmake --build build -j && ctest --test-dir build`.
- Performance claims need raw results: commit the JSON lines from the run
  (GPU model, ROCm/CUDA version and baseline versions included) under `results/`.
- New source files carry the two-line SPDX header used throughout the repo.
- By contributing you agree that your contribution is licensed under the
  Apache License 2.0 (section 5 of the license).
