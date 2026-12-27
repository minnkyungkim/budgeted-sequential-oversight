"""Analyze frozen strong-control runs; primary family fixed in configuration."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[j]))
        adjusted[j] = running
    return adjusted


def signflip(differences):
    # Exact 2^20 paired sign-flip enumeration, batched to bound memory.
    n = differences.shape[0]
    if n > 22:
        raise ValueError("Exact enumeration limited to 22 paired seeds")
    observed = np.abs(differences.mean(axis=0))
    counts = np.zeros(differences.shape[1])
    for start in range(0, 2**n, 16384):
        ids = np.arange(start, min(start + 16384, 2**n), dtype=np.uint32)
        signs = (
            2 * ((ids[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(float) - 1
        )
        means = signs @ differences / n
        counts += (np.abs(means) >= observed[None, :] - 1e-14).sum(axis=0)
    return counts / (2**n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    root = args.run
    if json.loads((root / "manifest.json").read_text()).get("replay_fixed_members"):
        ap.error(
            "Fixed-count replay does not measure eligibility. Run python verify.py RUN instead."
        )
    cfg = json.loads((root / "config.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    if len(cfg["test_seeds"]) != 20 or 0.06 not in cfg["cpu_budgets_seconds"]:
        ap.error(
            "Analysis requires the full protocol. Smoke tests only check execution."
        )
    rows = list(csv.DictReader((root / "metrics.csv").open()))
    lookup = {
        (
            r["regime"],
            int(r["seed"]),
            int(r["n"]),
            int(r["budget"]),
            float(r["cap"]),
            r["method"],
        ): r
        for r in rows
    }
    methods = [m for m in cfg["methods"] if m != "bso"]
    seeds = cfg["test_seeds"]

    def primary(method, key="utility"):
        return np.array(
            [
                np.mean(
                    [
                        float(lookup[(regime, seed, 2, 2, 0.06, method)][key])
                        for regime in ("simple_help", "complex_help")
                    ]
                )
                for seed in seeds
            ]
        )

    bso = primary("bso")
    diff = np.column_stack([bso - primary(m) for m in methods])
    p = signflip(diff)
    adjusted = holm(p)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(len(seeds), size=(cfg["bootstrap_replicates"], len(seeds)))
    boot = diff[indices].mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    primary_records = []
    for j, m in enumerate(methods):
        denominator = primary(m, "regret").mean()
        eligible = all(
            lookup[(regime, seed, 2, 2, 0.06, method)]["compute_eligible"] == "True"
            for seed in seeds
            for regime in ("simple_help", "complex_help")
            for method in ("bso", m)
        )
        primary_records.append(
            dict(
                comparator=m,
                bso_utility=float(bso.mean()),
                baseline_utility=float(primary(m).mean()),
                gain=float(diff[:, j].mean()),
                lower=float(ci[0, j]),
                upper=float(ci[1, j]),
                relative_regret_reduction=float(diff[:, j].mean() / denominator),
                exact_two_sided_signflip_p=float(p[j]),
                holm_p=float(adjusted[j]),
                compute_eligible=eligible,
            )
        )
    training = [
        json.loads(line) for line in (root / "training.jsonl").read_text().splitlines()
    ]
    compute = []
    for method in cfg["methods"]:
        for cap in cfg["cpu_budgets_seconds"]:
            rr = [r for r in training if r["method"] == method and r["cap"] == cap]
            compute.append(
                dict(
                    method=method,
                    cap=cap,
                    runs=len(rr),
                    mean_cpu=float(np.mean([r["cpu_seconds"] for r in rr])),
                    maximum_cpu=max(r["cpu_seconds"] for r in rr),
                    mean_members=float(np.mean([r["members"] for r in rr])),
                    mean_occupancy=float(np.mean([r["occupancy"] for r in rr])),
                    cap_violations=sum(not r["compute_eligible"] for r in rr),
                )
            )
    groups = defaultdict(list)
    for r in rows:
        groups[
            (r["regime"], int(r["n"]), int(r["budget"]), float(r["cap"]), r["method"])
        ].append(r)
    means = []
    for (regime, n, b, cap, method), rr in sorted(groups.items()):
        means.append(
            dict(
                regime=regime,
                n=n,
                budget=b,
                cap=cap,
                method=method,
                **{
                    k: float(np.mean([float(r[k]) for r in rr]))
                    for k in ("utility", "regret", "success", "interventions", "stop")
                },
            )
        )
    chosen = selection["best_direct_by_n"]["2"]
    main = next(r for r in primary_records if r["comparator"] == chosen)
    passed = (
        main["compute_eligible"]
        and main["lower"] > 0
        and main["relative_regret_reduction"] >= 0.1
        and main["holm_p"] < 0.05
    )
    report = dict(
        primary=primary_records,
        development_selected_direct=chosen,
        gate_passed=bool(passed),
        compute=compute,
        means=means,
        search_cpu_seconds=selection["search_cpu_seconds"],
        bootstrap_scope="Paired generated environment/data/feature seeds; descriptive intervals",
        inference="Exact two-sided paired sign-flip enumeration; Holm across four prespecified contrasts; symmetry assumption",
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Strong control results",
        "",
        f"Synthetic advantage gate: {'PASS' if passed else 'FAIL'}. Development-selected comparator: {chosen}.",
        "",
        "Primary: B=2, two samples per cell, 0.06 CPU-second ceiling, 20 held-out seed bundles, mean across the two help families. Positive gain favors BSO.",
        "",
        "| Comparator | BSO utility | Baseline utility | Gain | Descriptive 95% interval | Regret reduction | Holm p | Cap valid |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in primary_records:
        lines.append(
            f"| {r['comparator']} | {r['bso_utility']:.6f} | {r['baseline_utility']:.6f} | {r['gain']:.6f} | [{r['lower']:.6f}, {r['upper']:.6f}] | {100 * r['relative_regret_reduction']:.1f}% | {r['holm_p']:.6g} | {r['compute_eligible']} |"
        )
    lines += [
        "",
        "## Actual training compute",
        "",
        "Equal ceilings, not padded identical durations. Feature construction, bootstrap, all reference and value fitting, aggregation and policy extraction are charged. Common initial data generation and final evaluation are excluded.",
        "",
        "| Method | CPU cap | Mean CPU | Maximum CPU | Mean members | Cap violations |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in compute:
        lines.append(
            f"| {r['method']} | {r['cap']:.3f} | {r['mean_cpu']:.6f} | {r['maximum_cpu']:.6f} | {r['mean_members']:.1f} | {r['cap_violations']} |"
        )
    lines += [
        "",
        "## Diagnostic results at B equal to 2 and 0.06 CPU seconds",
        "",
        "| Family | Samples per cell | Method | Utility | Oracle regret |",
        "|---|---:|---|---:|---:|",
    ]
    for r in means:
        if r["budget"] == 2 and r["cap"] == 0.06:
            lines.append(
                f"| {r['regime']} | {r['n']} | {r['method']} | {r['utility']:.6f} | {r['regret']:.6f} |"
            )
    lines += [
        "",
        "These results describe a synthetic finite-state simulator. No test rows were removed for timing or adverse outcomes.",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            dict(
                primary=primary_records,
                selected=chosen,
                gate_passed=bool(passed),
                compute=compute,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
