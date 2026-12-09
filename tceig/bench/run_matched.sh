#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
# Matched-accuracy comparison, tceig vs dolphin, in one job on one GPU.
#   tceig/bench/run_matched.sh low          # synthetic low coherence (default)
#   tceig/bench/run_matched.sh moderate     # synthetic moderate coherence
#   tceig/bench/run_matched.sh real s.bin 64 512 1024
# Writes results/<backend>/<host>_<arch>_<utc>_matched_<label>/ .
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
label="${1:-low}"
if command -v hipcc >/dev/null 2>&1; then
  backend=amd
  arch="$( (command -v amdgpu-arch >/dev/null && amdgpu-arch) || rocminfo | grep -m1 -oE 'gfx[0-9a-f]+' )"; arch="$(echo "$arch" | head -1)"
  cxx=(hipcc -std=c++17 -O3 --offload-arch="$arch")
  case "$arch" in gfx90a|gfx942|gfx950) nomma="";; *) nomma=-DTCEIG_NO_MATRIX;; esac
elif command -v nvcc >/dev/null 2>&1; then
  backend=nvidia; arch="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)"
  cxx=(nvcc -std=c++17 -O3 -arch=native); nomma=""
else
  echo "no hipcc or nvcc"; exit 2
fi
out="$root/results/$backend/$(hostname -s)_${arch}_$(date -u +%Y%m%dT%H%MZ)_matched_$label"
mkdir -p "$out"
{
  echo "label: $label"; echo "arch: $arch"; date -u
  echo "git: $(git -C "$root" rev-parse HEAD) $(git -C "$root" status --porcelain | wc -l | tr -d ' ') uncommitted"
  echo "source: $(cat "$root/SOURCE_COMMIT" 2>/dev/null || echo unknown)"
  if [ "$backend" = amd ]; then
    echo "gpu: $(rocminfo 2>/dev/null | grep -m1 -oE 'AMD Instinct[^ ]* [A-Za-z0-9 ]+' | sed 's/ *$//') ($arch)"
  else
    echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ($arch)"
  fi
  python3 -c "import jax, dolphin; print('jax', jax.__version__, 'dolphin', dolphin.__version__, jax.devices())" 2>&1
} > "$out/env.txt"
cat "$out/env.txt"

# 1. host tests of the certificate (fast, no GPU)
clang++ -std=c++17 -O2 -I"$root/tceig/include" -I"$root/tccore/include" -I"$root/tceig/tests" \
  "$root/tceig/tests/certify_test.cpp" -o "$out/certify_test" 2>/dev/null \
  || g++ -std=c++17 -O2 -I"$root/tceig/include" -I"$root/tccore/include" -I"$root/tceig/tests" \
  "$root/tceig/tests/certify_test.cpp" -o "$out/certify_test" || { echo "certify_test build failed"; exit 1; }
"$out/certify_test" > "$out/certify_test.txt" || { tail -5 "$out/certify_test.txt"; echo "certify_test FAILED"; exit 1; }
tail -1 "$out/certify_test.txt"

# 2. common input + complex128 references
if [ "$label" = real ]; then
  python3 "$root/tceig/bench/matched_accuracy.py" make --out "$out" --stack "$2" --dates "$3" --rows "$4" --cols "$5" > "$out/make.log" || exit 1
else
  python3 "$root/tceig/bench/matched_accuracy.py" make --out "$out" --synthetic "$label" > "$out/make.log" || exit 1
fi
read -r dates rows cols < <(python3 -c "import json;m=json.load(open('$out/meta.json'));print(m['dates'],m['rows'],m['cols'])")

# 3. tceig sweep, then dolphin grid, per N, back to back on the same GPU
"${cxx[@]}" -I"$root/tccore/include" -I"$root/tceig/include" $nomma "$root/tceig/bench/bench_matched.cu" \
  -o "$out/bench_matched" > "$out/build_bench_matched.log" 2>&1 || { tail -30 "$out/build_bench_matched.log"; exit 1; }
for n in 16 32 48 64; do
  [ "$n" -le "$dates" ] || continue
  echo "== N=$n tceig"
  "$out/bench_matched" "$out/stack.bin" "$dates" "$rows" "$cols" "$out/samples.u32" "$n" "$out/tceig" 31 \
    | tee "$out/tceig_N$n.jsonl"
  echo "== N=$n dolphin"
  # One process per setting: a crash loses only that setting and is reported as crashed.
  python3 "$root/tceig/bench/matched_accuracy.py" dolphin-sweep --dir "$out" --n "$n"
done

# 4. report
python3 "$root/tceig/bench/matched_accuracy.py" report --dir "$out"
rm -f "$out/stack.bin" "$out"/refC_N*.npy   # large, regenerable from meta.json
echo "results: $out"
