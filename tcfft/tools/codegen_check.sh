#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
# Device codegen check without vendor SDKs: compiles representative tcfft
# kernels to AMDGPU (gfx942 wave64, gfx950, gfx1100 wave32) and NVPTX (sm_75,
# sm_90) using upstream clang and a minimal runtime stub. Catches front-end,
# template and backend errors; does not run anything. Scratch/local-memory
# numbers are inflated by the stub's out-of-line sincospi calls. The NVIDIA
# matrix path needs <mma.h> and is checked with nvcc instead.
#   CLANG=/opt/homebrew/opt/llvm/bin/clang++ tcfft/tools/codegen_check.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
clang="${CLANG:-clang++}"
out="$(mktemp -d)"
inc=(-I"$root/tccore/include" -I"$root/tcfft/include" -I"$here/codegen_stub")
common=(-fms-extensions -std=c++17 -O3 -S)
for arch in gfx942 gfx950; do
  "$clang" -x hip --offload-arch=$arch --cuda-device-only -nogpulib -nogpuinc "${common[@]}" "${inc[@]}" \
    -I"$root/src/k3_fastconv/include" "$here/codegen_stub/k3_kernels.cpp" -o "$out/k3_$arch.s"
  echo "$arch: K3 ok, MFMA ops: $(grep -cE 'v_mfma' "$out/k3_$arch.s")"
  "$clang" -x hip --offload-arch=$arch --cuda-device-only -nogpulib -nogpuinc "${common[@]}" "${inc[@]}" \
    "$here/codegen_stub/kernels.cpp" -o "$out/$arch.s"
  "$clang" -x hip --offload-arch=$arch --cuda-device-only -nogpulib -nogpuinc "${common[@]}" "${inc[@]}" \
    -I"$root/tceig/include" -DTCEIG_CODEGEN_MMA "$here/codegen_stub/tceig_kernels.cpp" -o "$out/tceig_$arch.s"
  "$clang" -x hip --offload-arch=$arch --cuda-device-only -nogpulib -nogpuinc "${common[@]}" "${inc[@]}" \
    -I"$root/src/rda_azimuth/include" -DRDA_CODEGEN_MMA "$here/codegen_stub/rda_kernels.cpp" -o "$out/rda_$arch.s"
  "$clang" -x hip --offload-arch=$arch --cuda-device-only -nogpulib -nogpuinc "${common[@]}" "${inc[@]}" \
    -I"$root/src/backprojection/include" "$here/codegen_stub/bp_kernels.cpp" -o "$out/bp_$arch.s"
  echo "$arch: backprojection ok, kernels: $(grep -cE '^\s+\.name:\s+_Z' "$out/bp_$arch.s")"
  echo "$arch: rda ok, MFMA ops: $(grep -cE v_mfma "$out/rda_$arch.s")"
  echo "$arch: tceig ok, MFMA ops: $(grep -cE v_mfma "$out/tceig_$arch.s")"
  echo "$arch: ok, wave sizes: $(grep -E 'wavefront_size:' "$out/$arch.s" | awk '{print $2}' | sort -u | tr '\n' ' ')"
done
# RDNA (wave32) has no MFMA: vector path only.
"$clang" -x hip --offload-arch=gfx1100 --cuda-device-only -nogpulib -nogpuinc "${common[@]}" "${inc[@]}" \
  -I"$root/tceig/include" -DTCEIG_NO_MATRIX "$here/codegen_stub/tceig_kernels.cpp" -o "$out/tceig_gfx1100.s"
echo "gfx1100: tceig ok"
"$clang" -x hip --offload-arch=gfx1100 --cuda-device-only -nogpulib -nogpuinc -DTCFFT_NO_MATRIX "${common[@]}" "${inc[@]}" \
  "$here/codegen_stub/kernels.cpp" -o "$out/gfx1100.s"
echo "gfx1100: ok (vector path), wave sizes: $(grep -E 'wavefront_size:' "$out/gfx1100.s" | awk '{print $2}' | sort -u | tr '\n' ' ')"
for arch in sm_75 sm_90; do
  "$clang" -x cuda -D__CUDACC__ --cuda-gpu-arch=$arch --cuda-device-only -nocudainc -nocudalib \
    -Xclang -target-feature -Xclang +ptx80 "${common[@]}" "${inc[@]}" -DTCFFT_NO_MATRIX "$here/codegen_stub/kernels.cpp" -o "$out/$arch.ptx"
  "$clang" -x cuda -D__CUDACC__ --cuda-gpu-arch=$arch --cuda-device-only -nocudainc -nocudalib \
    -Xclang -target-feature -Xclang +ptx80 "${common[@]}" "${inc[@]}" -I"$root/tceig/include" -DTCEIG_NO_MATRIX "$here/codegen_stub/tceig_kernels.cpp" -o "$out/tceig_$arch.ptx"
  "$clang" -x cuda -D__CUDACC__ --cuda-gpu-arch=$arch --cuda-device-only -nocudainc -nocudalib \
    -Xclang -target-feature -Xclang +ptx80 "${common[@]}" "${inc[@]}" -DTCFFT_NO_MATRIX -I"$root/src/rda_azimuth/include" "$here/codegen_stub/rda_kernels.cpp" -o "$out/rda_$arch.ptx"
  "$clang" -x cuda -D__CUDACC__ --cuda-gpu-arch=$arch --cuda-device-only -nocudainc -nocudalib \
    -Xclang -target-feature -Xclang +ptx80 "${common[@]}" "${inc[@]}" -I"$root/src/backprojection/include" "$here/codegen_stub/bp_kernels.cpp" -o "$out/bp_$arch.ptx"
  echo "$arch: backprojection ok, entries: $(grep -cE '\.entry' "$out/bp_$arch.ptx")"
  echo "$arch: rda ok, entries: $(grep -cE '\.entry' "$out/rda_$arch.ptx")"
  echo "$arch: tceig ok, entries: $(grep -cE '\.entry' "$out/tceig_$arch.ptx")"
  echo "$arch: ok, entries: $(grep -cE '\.entry' "$out/$arch.ptx")"
done
echo "assembly in $out"
