#!/usr/bin/env bash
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
inc=(-I"$root/tccore/include" -I"$root/tcfft/include" -I"$root/tcfft/tests" -I"$root/src/k3_fastconv/include" -I"$root/tceig/include" -I"$root/tceig/tests" -I"$root/src/rda_azimuth/include")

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
status=0
build tcfft_device_test "$root/tcfft/tests/device_test.cu" $bf16 || status=1
build k3_device_test "$root/src/k3_fastconv/tests/device_test.cu" $bf16 || status=1
build k3_bench "$root/src/k3_fastconv/bench/bench_rangecomp.cu" $fftlib || status=1
build tceig_device_test "$root/tceig/tests/device_test.cu" $bf16 $nomma || status=1
build rda_device_test "$root/src/rda_azimuth/tests/device_test.cu" || status=1
build rda_bench "$root/src/rda_azimuth/bench/bench_azimuth.cu" $fftlib || status=1
if [ "$backend" = amd ]; then
  # Partial-spectrum baseline (rocSOLVER heevx) when it links; plain bench otherwise.
  build tceig_bench "$root/tceig/bench/bench_phase_link.cu" $nomma -DTCEIG_BENCH_ROCSOLVER "${eiglibs[@]}" -lrocsolver -lrocblas \
    || { echo "   rocSOLVER heevx baseline did not build; building without it"; build tceig_bench "$root/tceig/bench/bench_phase_link.cu" $nomma "${eiglibs[@]}" || status=1; }
else
  build tceig_bench "$root/tceig/bench/bench_phase_link.cu" $nomma "${eiglibs[@]}" || status=1
fi
build tceig_profile "$root/tceig/bench/profile_phases.cu" $nomma || status=1
[ $status -ne 0 ] && { echo "build failures; see $out"; exit 1; }

for t in tcfft_device_test k3_device_test tceig_device_test rda_device_test; do
  echo "== run $t"
  "$out/$t" > "$out/$t.txt" 2>&1; rc=$?
  grep -vE "^ok " "$out/$t.txt"; echo "   ok lines: $(grep -c '^ok ' "$out/$t.txt"), rc=$rc"
  [ $rc -ne 0 ] && status=1
done
if [ $status -ne 0 ]; then
  echo "CORRECTNESS FAILED: benchmarks skipped. Results in $out"; exit 1
fi
echo "== benchmark K3 (fused range compression vs vendor FFT pipelines)"
"$out/k3_bench" $mode | tee "$out/k3_bench.jsonl"
echo "== benchmark RDA azimuth (fused RCMC + filter + IFFT vs vendor pipeline)"
"$out/rda_bench" $mode | tee "$out/rda_bench.jsonl"
echo "== benchmark tceig (fused phase linking vs BLAS + batched heevj)"
"$out/tceig_bench" $mode | tee "$out/tceig_bench.jsonl"
echo "== tceig per-phase cycle profile"
"$out/tceig_profile" | tee "$out/tceig_profile.txt"
echo "results: $out"
