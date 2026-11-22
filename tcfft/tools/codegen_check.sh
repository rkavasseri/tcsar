#!/usr/bin/env bash
# Device codegen check without vendor SDKs: compiles representative tcfft
# kernels to AMDGPU (gfx942 wave64, gfx950, gfx1100 wave32) and NVPTX (sm_75,
# sm_90) using upstream clang and a minimal runtime stub. Catches front-end,
# template and backend errors; does not run anything. Scratch/local-memory
# numbers are inflated by the stub's out-of-line sincospi calls.
#   CLANG=/opt/homebrew/opt/llvm/bin/clang++ tcfft/tools/codegen_check.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
clang="${CLANG:-clang++}"
out="$(mktemp -d)"
inc=(-I"$root/tccore/include" -I"$root/tcfft/include" -I"$here/codegen_stub")
common=(-fms-extensions -std=c++17 -O3 -S)
for arch in gfx942 gfx950 gfx1100; do
  "$clang" -x hip --offload-arch=$arch --cuda-device-only -nogpulib -nogpuinc "${common[@]}" "${inc[@]}" \
    "$here/codegen_stub/kernels.cpp" -o "$out/$arch.s"
  echo "$arch: ok, wave sizes: $(grep -E 'wavefront_size:' "$out/$arch.s" | awk '{print $2}' | sort -u | tr '\n' ' ')"
done
for arch in sm_75 sm_90; do
  "$clang" -x cuda -D__CUDACC__ --cuda-gpu-arch=$arch --cuda-device-only -nocudainc -nocudalib \
    -Xclang -target-feature -Xclang +ptx80 "${common[@]}" "${inc[@]}" "$here/codegen_stub/kernels.cpp" -o "$out/$arch.ptx"
  echo "$arch: ok, entries: $(grep -cE '\.entry' "$out/$arch.ptx")"
done
echo "assembly in $out"
