#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
# One-command GPU validation + benchmark for tcsar. Auto-detects ROCm (AMD)
# or CUDA (NVIDIA), builds every device test and benchmark for the local GPU,
# runs correctness first, benchmarks only if correctness passes, and writes
# everything to results/<backend>/<host>_<arch>_<utc-date>/.
#
#   tools/run_gpu.sh            # full benchmark sizes
#   tools/run_gpu.sh --small    # quick run (small-memory GPUs, CI)
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
mode="${1:-}"
inc=(-I"$root/tccore/include" -I"$root/tcfft/include" -I"$root/tcfft/tests" -I"$root/src/k3_fastconv/include" -I"$root/tceig/include" -I"$root/tceig/tests" -I"$root/src/rda_azimuth/include" -I"$root/src/backprojection/include" -I"$root/src/backprojection/tests" -I"$root/src/backprojection/k4")

if command -v hipcc >/dev/null 2>&1 && { command -v rocminfo >/dev/null 2>&1 || [ -d /opt/rocm ]; }; then
  backend=amd
  arch="$( (command -v amdgpu-arch >/dev/null && amdgpu-arch) || (command -v offload-arch >/dev/null && offload-arch) || rocminfo | grep -m1 -oE 'gfx[0-9a-f]+' )"
  arch="$(echo "$arch" | head -1)"
  cxx=(hipcc -std=c++17 -O3 --offload-arch="$arch" -Rpass-analysis=kernel-resource-usage)
  fftlib=-lhipfft
  eiglibs=(-lhipblas -lhipsolver)
  bf16=-DTCFFT_TEST_BF16   # MFMA bf16 on gfx90a/gfx942/gfx950
  nomma=""
  case "$arch" in gfx90a|gfx942|gfx950) ;; *) echo "warning: $arch has no MFMA; tcfft matrix path will not compile, tceig built vector-only"; bf16=""; nomma=-DTCEIG_NO_MATRIX;; esac
elif command -v nvcc >/dev/null 2>&1; then
  backend=nvidia
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)"
  arch="sm_$cc"
  cxx=(nvcc -std=c++17 -O3 -arch=native -Xptxas=-v)
  fftlib=-lcufft
  eiglibs=(-lcublas -lcusolver)
  bf16=""; [ "$cc" -ge 80 ] && bf16=-DTCFFT_TEST_BF16
  nomma=""; [ "$cc" -lt 70 ] && nomma=-DTCEIG_NO_MATRIX
else
  echo "no hipcc or nvcc found"; exit 2
fi

out="$root/results/$backend/$(hostname -s)_${arch}_$(date -u +%Y%m%dT%H%MZ)"
mkdir -p "$out"
{
  echo "backend: $backend"; echo "arch: $arch"; echo "host: $(hostname)"; date -u
  echo "git: $(git -C "$root" rev-parse HEAD 2>/dev/null) $(git -C "$root" status --porcelain 2>/dev/null | wc -l | tr -d ' ') uncommitted"
  if [ "$backend" = amd ]; then
    cat /opt/rocm/.info/version 2>/dev/null; hipcc --version 2>&1 | head -3
    rocminfo 2>/dev/null | grep -E "Marketing Name|Compute Unit|Wavefront Size|gfx" | sort -u | head -12
    rocm-smi --showproductname 2>/dev/null | head -8
    echo "magma: $(ls -d /opt/rocm/magma /usr/local/magma /opt/magma 2>/dev/null | head -1; pkg-config --modversion magma 2>/dev/null) (baseline not wired; see tceig/README)"
  else
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv; nvcc --version | tail -2
  fi
} > "$out/env.txt" 2>&1
cat "$out/env.txt"

build() {  # name source [extra flags...]
  local name=$1 src=$2; shift 2
  echo "== build $name"
  if ! "${cxx[@]}" "${inc[@]}" "$@" "$src" -o "$out/$name" > "$out/build_$name.log" 2>&1; then
    tail -40 "$out/build_$name.log"; echo "BUILD FAILED: $name"; return 1
  fi
  grep -ciE "spill|scratch" "$out/build_$name.log" | xargs echo "   lines mentioning spill/scratch:"
}
# Each component is built, tested and benchmarked on its own: a build or
# correctness failure in one is reported and skips only that component's
# benchmark, so a single broken piece never costs the whole (billed) run.
status=0
failed=()
built() { [ -x "$out/$1" ]; }
build tcfft_device_test "$root/tcfft/tests/device_test.cu" $bf16 || failed+=(build:tcfft_device_test)
build k3_device_test "$root/src/k3_fastconv/tests/device_test.cu" $bf16 || failed+=(build:k3_device_test)
build k3_bench "$root/src/k3_fastconv/bench/bench_rangecomp.cu" $fftlib || failed+=(build:k3_bench)
build tceig_device_test "$root/tceig/tests/device_test.cu" $bf16 $nomma || failed+=(build:tceig_device_test)
if [ "$backend" = amd ]; then
  # Partial-spectrum baseline (rocSOLVER heevx) when it links; plain bench otherwise.
  build tceig_bench "$root/tceig/bench/bench_phase_link.cu" $nomma -DTCEIG_BENCH_ROCSOLVER "${eiglibs[@]}" -lrocsolver -lrocblas \
    || { echo "   rocSOLVER heevx baseline did not build; building without it"; failed+=(build:tceig_bench_heevx);
         build tceig_bench "$root/tceig/bench/bench_phase_link.cu" $nomma "${eiglibs[@]}" || failed+=(build:tceig_bench); }
else
  build tceig_bench "$root/tceig/bench/bench_phase_link.cu" $nomma "${eiglibs[@]}" || failed+=(build:tceig_bench)
fi
build tceig_profile "$root/tceig/bench/profile_phases.cu" $nomma || failed+=(build:tceig_profile)
build rda_device_test "$root/src/rda_azimuth/tests/device_test.cu" || failed+=(build:rda_device_test)
build rda_bench "$root/src/rda_azimuth/bench/bench_azimuth.cu" $fftlib || failed+=(build:rda_bench)
build bp_device_test "$root/src/backprojection/tests/device_test.cu" || failed+=(build:bp_device_test)
build bp_bench "$root/src/backprojection/bench/bench_backprojection.cu" || failed+=(build:bp_bench)
build k4_device_test "$root/src/backprojection/k4/k4_device_test.cu" || failed+=(build:k4_device_test)
build k4_bench "$root/src/backprojection/k4/bench_k4.cu" || failed+=(build:k4_bench)

passed=()
for t in tcfft_device_test k3_device_test tceig_device_test rda_device_test bp_device_test k4_device_test; do
  built $t || continue
  echo "== run $t"
  "$out/$t" > "$out/$t.txt" 2>&1; rc=$?
  grep -vE "^ok " "$out/$t.txt"; echo "   ok lines: $(grep -c '^ok ' "$out/$t.txt"), rc=$rc"
  if [ $rc -eq 0 ]; then passed+=($t); else failed+=(test:$t); fi
done
has() { local x; for x in "${passed[@]}"; do [ "$x" = "$1" ] && return 0; done; return 1; }
bench() {  # bench <test that must pass> <binary> <label> <output file> [args]
  local gate=$1 bin=$2 label=$3 file=$4; shift 4
  if ! has $gate || ! built $bin; then echo "== skip $label ($gate failed or $bin not built)"; return; fi
  echo "== $label"
  "$out/$bin" "$@" | tee "$out/$file"
}
bench k3_device_test k3_bench "benchmark K3 (fused range compression vs vendor FFT pipelines)" k3_bench.jsonl $mode
bench rda_device_test rda_bench "benchmark RDA azimuth (fused RCMC + filter + IFFT vs vendor pipeline)" rda_bench.jsonl $mode
bench bp_device_test bp_bench "benchmark K8 back-projection (naive FP64 vs tiled FP32-differential)" bp_bench.jsonl $mode
bench k4_device_test k4_bench "benchmark K4.1 butterfly back-projection (FP32) vs K8 tiled" k4_bench.jsonl $mode
bench tceig_device_test tceig_bench "benchmark tceig (fused phase linking vs BLAS + batched heevj)" tceig_bench.jsonl $mode
bench tceig_device_test tceig_profile "tceig per-phase cycle profile" tceig_profile.txt
if [ ${#failed[@]} -ne 0 ]; then echo "FAILURES: ${failed[*]}"; status=1; fi
echo "results: $out"
exit $status
