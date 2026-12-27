"""Check the original evidence and optionally compare a fixed-count replay."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

REFERENCE = Path("reference")
KEY = ("regime", "seed", "n", "budget", "cap", "method")
FIELDS = (
    "utility",
    "regret",
    "oracle_utility",
    "success",
    "failure",
    "interventions",
    "stop",
    "members",
)


def read_metrics(folder):
    rows = {}
    with (folder / "metrics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in KEY)
            if key in rows:
                raise ValueError(f"Duplicate key {key}")
            rows[key] = tuple(float(row[f]) for f in FIELDS)
    if len(rows) != 5400:
        raise ValueError(f"Expected 5400 rows, got {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", nargs="?", type=Path)
    args = parser.parse_args()
    manifest = json.loads((REFERENCE / "manifest.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        if hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed reference file: {name}")
    expected = read_metrics(REFERENCE)
    print("Archived file checks passed.")
    if args.replay:
        actual = read_metrics(args.replay)
        if actual.keys() != expected.keys():
            raise ValueError("Mismatched evaluation keys")
        worst = 0.0
        for k, values in expected.items():
            for field, x, y in zip(FIELDS, values, actual[k]):
                if not math.isclose(x, y, abs_tol=1e-10, rel_tol=0):
                    raise ValueError(f"{k} {field}: expected {x}, observed {y}")
                worst = max(worst, abs(x - y))
        print(
            f"Matched all {len(actual)} rows across {len(FIELDS)} fields. Largest absolute difference: {worst:g}"
        )


if __name__ == "__main__":
    main()
