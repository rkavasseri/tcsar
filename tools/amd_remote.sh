#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
# Runs ON the AMD machine (started by tools/amd_run.py). Provisions nothing.
#   tools/amd_remote.sh "gpu matched-low matched-moderate"
# Writes results under results/amd/ and a DONE marker when finished.
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
jobs="${1:-gpu matched-low matched-moderate}"
export PATH="/opt/rocm/bin:$PATH"
log="$root/results/amd/remote.log"
mkdir -p "$root/results/amd"
exec > >(tee -a "$log") 2>&1
echo "== start $(date -u) jobs: $jobs source: $(cat SOURCE_COMMIT 2>/dev/null)"

# Python: JAX 0.10.0 on the image's system ROCm (same versions as the earlier
# dolphin runs), dolphin 0.43.0. GDAL is stubbed by the bench scripts.
if [ ! -x "$root/.venv/bin/python" ]; then
  python3 -m venv "$root/.venv" || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv && python3 -m venv "$root/.venv"; }
  "$root/.venv/bin/pip" install -q --upgrade pip
  "$root/.venv/bin/pip" install -q "jax==0.10.0" "jaxlib==0.10.0" "jax-rocm7-plugin==0.10.0" "jax-rocm7-pjrt==0.10.0" numpy \
    > "$root/results/amd/pip_jax.log" 2>&1 || echo "WARN: jax install failed (see pip_jax.log)"
  "$root/.venv/bin/pip" install -q "dolphin==0.43.0" > "$root/results/amd/pip_dolphin.log" 2>&1 \
    || "$root/.venv/bin/pip" install -q "git+https://github.com/opera-adt/dolphin@v0.43.0" >> "$root/results/amd/pip_dolphin.log" 2>&1 \
    || echo "WARN: dolphin install failed (see pip_dolphin.log)"
fi
export PATH="$root/.venv/bin:$PATH"
python3 -c "import jax; d=jax.devices(); print('jax', jax.__version__, d); assert d[0].platform != 'cpu', 'JAX sees no GPU'" \
  || echo "WARN: JAX has no GPU; dolphin comparisons will be skipped or CPU-only"
python3 -c "import sys; sys.path.insert(0,'tceig/bench'); from bench_dolphin import _ensure_osgeo; _ensure_osgeo(); import dolphin; print('dolphin', dolphin.__version__)" \
  || echo "WARN: dolphin not importable"

for j in $jobs; do
  echo "== job $j $(date -u)"
  case "$j" in
    gpu)              tools/run_gpu.sh ;;
    matched-low)      tceig/bench/run_matched.sh low ;;
    matched-moderate) tceig/bench/run_matched.sh moderate ;;
    real)             [ -f data/stack.bin ] && tceig/bench/run_matched.sh real data/stack.bin 64 512 1024 || echo "no data/stack.bin; skipped" ;;
    *) echo "unknown job $j" ;;
  esac
  echo "== job $j rc=$? $(date -u)"
done
echo "== done $(date -u)"
touch "$root/results/amd/DONE"
