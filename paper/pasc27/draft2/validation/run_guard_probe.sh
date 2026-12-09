#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
repo_dir=$(cd "$source_dir/../../../.." && pwd)
build_dir="/tmp/pdfs/tcsar-pasc27-draft2-validation"
mkdir -p "$build_dir"
c++ -std=c++17 -O2 -I "$repo_dir/tceig/include" -I "$repo_dir/tccore/include" \
  -I "$repo_dir/tceig/tests" "$source_dir/guard_margin_probe.cpp" -o "$build_dir/guard_margin_probe"
"$build_dir/guard_margin_probe"
