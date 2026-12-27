#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src="$PWD/studies/03_mechanism_analysis"
mkdir -p runs
out=$(mktemp -d "$PWD/runs/mechanisms.XXXXXX")
echo "$out"
cd "$out"
case "${1:-archive}" in
  archive) for item in stability extra stage2 stage3 stage4; do cp "../../results/03_mechanism_analysis/$item.csv" .; done ;;
  full)
    python "$src/stability.py"
    python "$src/common.py" 2
    python "$src/common.py" 3
    python "$src/extra.py"
    python "$src/common.py" 4 ;;
  *) echo "Choose archive or full" >&2; exit 2 ;;
esac
python "$src/analyze.py"
