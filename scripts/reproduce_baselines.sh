#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python -m unittest -v
python verify.py
python kernel_decomposition_check.py
mkdir -p runs
out=$(mktemp -d "$PWD/runs/baselines.XXXXXX")
python strong_controls.py --replay reference --out "$out/replay"
python verify.py "$out/replay"
