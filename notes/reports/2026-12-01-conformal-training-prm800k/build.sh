#!/bin/bash
# Build report.pdf: regenerate the tables and figures from the C006 results, then pdflatex twice. Aux files go to build/.
# Usage: ./build.sh          (ASSETS=0 ./build.sh skips make_assets.py)
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "${ASSETS:-1}" = 1 ]; then (cd "$HERE/../../.." && UV_NO_SYNC=1 uv run python "$HERE/make_assets.py" >/dev/null); fi
cd "$HERE"
mkdir -p build
TEX="pdflatex -interaction=nonstopmode -output-directory=build"
$TEX -halt-on-error report.tex >/dev/null || { grep -A3 "^!" build/report.log | head -30; exit 1; }
$TEX report.tex >/dev/null
cp build/report.pdf report.pdf
echo "== report: $(grep -E 'Output written' build/report.log | sed 's/.*(//;s/).*//'), overfull boxes: $(grep -c Overfull build/report.log || true)"
grep -E "^!|undefined" build/report.log | sort -u | head
