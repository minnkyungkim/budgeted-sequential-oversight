"""Offline checks for the integrated release, using only the standard library."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, n):
    with (root / "results" / (name + ".csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == n, name)
    return rows


def main():
    for path, digest in json.loads((root / "results/sha256.json").read_text()).items():
        require(hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path)
    subprocess.run([sys.executable, "verify.py"], cwd=root, check=True)
    for name in ["a", "b"]:
        for row in read("01_synthetic/" + name, 750):
            require(
                abs(float(row["V_star"]) - float(row["value"]) - float(row["regret"]))
                < 1e-10,
                "regret",
            )
    values = {}
    for name, n in [
        ("stage2", 1536),
        ("stage3", 1152),
        ("extra", 384),
        ("stage4", 1920),
        ("stability", 216),
        ("contrasts", 329),
        ("means", 364),
        ("stability_summary", 48),
    ]:
        for r in read("03_mechanism_analysis/" + name, n):
            if "oracle" not in r:
                continue
            key = (r["regime"], r["seed"], r["N"], r["method"])
            require(key not in values, key)
            v = float(r["success"])
            require(0 <= v <= float(r["oracle"]) + 1e-10, key)
            values[key] = v
            if key[-1] == "ridge_split":
                require(
                    float(r["max_q_gap"]) < 1e-8
                    and int(r["grid_action_disagreements"]) == 0,
                    key,
                )
            if key[-1] in ("flags_none", "flags_ZPMR"):
                method = "none" if key[-1] == "flags_none" else "BSO"
                require(abs(v - values[(*key[:-1], method)]) < 1e-10, key)
    print(
        "Checked 1,500 initial rows, 5,400 baseline rows, 4,992 follow-up observations and the ALFWorld summary digest."
    )


if __name__ == "__main__":
    main()
