#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
build_dir="${TMPDIR:-/tmp}/pdfs/tcsar-pasc27-draft2"
mkdir -p "$build_dir"
cd "$source_dir"
python3 figures/make_tables.py
python3 figures/make_fig_matched.py
BIBINPUTS="$source_dir:" latexmk -g -pdf -interaction=nonstopmode -halt-on-error \
  -jobname=draft2 -outdir="$build_dir" main.tex > "$build_dir/build.log" 2>&1 || {
  tail -60 "$build_dir/build.log"
  exit 1
}
cp "$build_dir/draft2.pdf" "$source_dir/../draft2.pdf"
pdfinfo "$source_dir/../draft2.pdf" | sed -n '/^Title:/p; /^Pages:/p'
printf 'Build log: %s\n' "$build_dir/build.log"
