#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs
out=$(mktemp -d "$PWD/runs/initial.XXXXXX")
echo "$out"
src=studies/01_synthetic
case "${1:-archive}" in
  archive) cp results/01_synthetic/[ab].csv "$out/" ;;
  full)
    python "$src/run.py" "$out/a.csv" 250,500,1000,2000,4000,8000 10 p0.1,p0.33,p0.9
    python "$src/run.py" "$out/b.csv" 250,500,1000,2000,4000,8000 10 complementary,budget_dep,p0 ;;
  *) exit 2 ;;
esac
python "$src/analyze.py" "$out" "$out/a.csv" "$out/b.csv"
