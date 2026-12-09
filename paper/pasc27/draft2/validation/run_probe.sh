#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
repo_dir=$(cd "$source_dir/../../../.." && pwd)
build_dir="${TMPDIR:-/tmp}/pdfs/tcsar-pasc27-draft2-validation"
mkdir -p "$build_dir"
c++ -std=c++17 -O2 -I "$repo_dir/tceig/include" -I "$repo_dir/tccore/include" \
  "$source_dir/association_probe.cpp" -o "$build_dir/association_probe"
"$build_dir/association_probe" "$source_dir/association_leading_vector.txt"
