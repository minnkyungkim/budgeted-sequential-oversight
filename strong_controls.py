"""Held-out synthetic controls with an equal measured training CPU ceiling.

One-thread BLAS requested before NumPy import. An anytime ensemble uses unused
training budget; all feature generation, bootstrap sampling, reference fitting,
direct fitting, and aggregation are charged. Timing-dependent member counts
are logged; fixed-count replay allows comparison with the archived run.
"""

import os

for _key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_key] = "1"
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from approximation import exact_evaluation, features, make_environment, ridge_map
from pilot import choose, reward


def train(empirical, x, cfg, method, spec, seed):
    """Return Q[time,state,remaining budget,action] and a parameter count."""
    h, s = empirical.shape[:2]
    bm = max(cfg["budgets"])
    r = reward(empirical, cfg["intervention_penalty"])
    q = np.full((h, s, bm + 1, 3), -np.inf)
    q[:, :, :, 2] = 0
    v = np.zeros((h + 1, s, bm + 1))
    v0 = np.zeros((h + 1, s))
    premium_value = np.zeros_like(v)
    if method == "tabular":
        for t in reversed(range(h)):
            for a in (0, 1):
                q[t, :, a:, a] = (
                    r[t, :, a, None]
                    + empirical[t, :, a, :s] @ v[t + 1, :, : bm + 1 - a]
                )
            v[t] = q[t].max(axis=-1)
        return q, h * s * (2 * bm + 1)
    if method == "direct_kernel":
        distance = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        z = np.column_stack([np.ones(s), np.exp(-distance / (2 * spec["scale"] ** 2))])
        reg = ridge_map(z, spec["ridge"])
    else:
        fc = dict(cfg, base_features=spec["width"], premium_features=spec["width"] // 2)
        base, prem = features(x, fc, seed)
        if method == "direct_budgetwise":
            z = np.column_stack([base, prem[:, 1:]])
            reg = ridge_map(z, spec["ridge"])
        else:
            ref_fit = ridge_map(base, spec["ridge"])
            design = {}
            for a in (0, 1):
                budgets = np.arange(a, bm + 1)
                xp = np.concatenate([prem * ((b - a) / bm) for b in budgets])
                matrix = (
                    xp
                    if method == "bso"
                    else np.column_stack([np.tile(base, (len(budgets), 1)), xp])
                )
                design[a] = (matrix, ridge_map(matrix, spec["ridge"]))
    for t in reversed(range(h)):
        if method == "bso":
            ref = np.column_stack(
                [
                    base @ (ref_fit @ (r[t, :, a] + empirical[t, :, a, :s] @ v0[t + 1]))
                    for a in (0, 1)
                ]
            )
            v0[t] = np.maximum(ref[:, 0], 0)
        for a in (0, 1):
            if method != "bso":
                target = (
                    r[t, :, a, None]
                    + empirical[t, :, a, :s] @ v[t + 1, :, : bm + 1 - a]
                )
            if method in ("direct_budgetwise", "direct_kernel"):
                block = z @ (reg @ target)
            elif method == "bso":
                matrix, reg = design[a]
                y = (
                    empirical[t, :, a, :s] @ premium_value[t + 1, :, : bm + 1 - a]
                ).T.reshape(-1)
                block = ref[:, a, None] + (matrix @ (reg @ y)).reshape(bm + 1 - a, s).T
            else:
                matrix, reg = design[a]
                if t == h - 1:
                    block = np.repeat(
                        (base @ (ref_fit @ r[t, :, a]))[:, None], bm + 1 - a, axis=1
                    )
                else:
                    block = (
                        (matrix @ (reg @ target.T.reshape(-1))).reshape(bm + 1 - a, s).T
                    )
            q[t, :, a:, a] = block
        v[t] = q[t].max(axis=-1)
        if method == "bso":
            premium_value[t] = v[t] - v0[t, :, None]
            premium_value[t, :, 0] = 0
    if method in ("direct_budgetwise", "direct_kernel"):
        params = h * sum(bm + 1 - a for a in (0, 1)) * z.shape[1]
    else:
        params = 2 * h * (base.shape[1] + prem.shape[1])
    return q, params


def empirical_sample(p, n, seed):
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, p)
    return counts / n, counts


def grid(cfg, method):
    if method == "tabular":
        return [{}]
    key, options = (
        ("scale", cfg["kernel_scales"])
        if method == "direct_kernel"
        else ("width", cfg["widths"])
    )
    return [{key: v, "ridge": r} for v in options for r in cfg["ridges"]]


def budgeted_fit(empirical, x, n, cfg, method, spec, seed, budget, members=None):
    """Fit on one shared sample, then bootstrap until the cap or replay count."""
    start = time.process_time()
    total = None
    durations = []
    kept = 0
    overrun = False
    params = 0
    limit = members if members is not None else cfg["max_ensemble_members"]
    for j in range(limit):
        elapsed = time.process_time() - start
        # Conservative reservation avoids starting a fit unlikely to finish.
        if members is None and kept and elapsed + 2 * max(durations) + 0.0005 >= budget:
            break
        tick = time.process_time()
        data = (
            empirical
            if j == 0
            else empirical_sample(empirical, n, 900000 + seed * 1000 + j)[0]
        )
        q, params = train(data, x, cfg, method, spec, seed + j * 10000)
        finite = np.isfinite(q)
        finite_q = np.where(finite, q, 0.0)
        total = finite_q.copy() if total is None else total + finite_q
        kept += 1
        durations.append(time.process_time() - tick)
        if members is None and time.process_time() - start > budget:
            overrun = True
            break
    q = total / kept
    q[~finite] = -np.inf
    policy = choose(q)
    elapsed = time.process_time() - start
    return (
        q,
        policy,
        dict(
            members=kept,
            cpu_seconds=elapsed,
            cpu_cap=budget,
            compute_eligible=elapsed <= budget if members is None else None,
            overrun=overrun,
            parameters_per_member=params,
            total_parameters=params * kept,
            occupancy=elapsed / budget,
        ),
    )


def tune(cfg, out):
    selected = {}
    records = []
    search_cost = {}
    dev = {}
    for regime in cfg["regimes"]:
        for seed in cfg["development_seeds"]:
            x, p = make_environment(cfg, seed, regime)
            for n in cfg["samples_per_cell"]:
                dev[(regime, seed, n)] = (x, p, empirical_sample(p, n, 3000 + seed)[0])
    for method in cfg["methods"]:
        tick = time.process_time()
        selected[method] = {}
        for n in cfg["samples_per_cell"]:
            candidates = []
            for spec in grid(cfg, method):
                values = []
                for regime in cfg["regimes"]:
                    for seed in cfg["development_seeds"]:
                        x, p, e = dev[(regime, seed, n)]
                        q, _ = train(e, x, cfg, method, spec, seed)
                        values.append(
                            exact_evaluation(
                                p, choose(q), 2, cfg["intervention_penalty"]
                            )["utility"]
                        )
                score = float(np.mean(values))
                candidates.append((score, spec))
                records.append(
                    dict(method=method, n=n, spec=spec, development_utility=score)
                )
                if (
                    time.process_time() - tick
                    > cfg["search_cpu_cap_seconds_per_method"]
                ):
                    raise RuntimeError(
                        "Search CPU allowance exceeded; do not enter test phase"
                    )
            selected[method][str(n)] = max(candidates, key=lambda c: c[0])[1]
        search_cost[method] = time.process_time() - tick
    best = {
        str(n): max(
            (r for r in records if r["n"] == n and r["method"] != "bso"),
            key=lambda r: r["development_utility"],
        )["method"]
        for n in cfg["samples_per_cell"]
    }
    plan = dict(
        selected=selected,
        best_direct_by_n=best,
        search_cpu_seconds=search_cost,
        selection="Mean exact B=2 utility on all development families; single-fit tuning, frozen before test",
    )
    (out / "selection.json").write_text(json.dumps(plan, indent=2) + "\n")
    (out / "development.json").write_text(json.dumps(records, indent=2) + "\n")
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/strong_controls.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--replay", type=Path)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.smoke and args.replay:
        ap.error("Pick either smoke or replay.")
    if args.smoke:
        cfg["development_seeds"] = [20]
        cfg["test_seeds"] = [90]
        cfg["samples_per_cell"] = [2]
        cfg["cpu_budgets_seconds"] = [0.02]
        cfg["widths"] = [20]
        cfg["kernel_scales"] = [1.0]
        cfg["ridges"] = [0.01]
    if args.replay:
        cfg = json.loads((args.replay / "config.json").read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    start = time.perf_counter()
    plan = (
        tune(cfg, out)
        if not args.replay
        else json.loads((args.replay / "selection.json").read_text())
    )
    if args.replay:
        (out / "selection.json").write_text(json.dumps(plan, indent=2) + "\n")
    replay = {}
    if args.replay:
        for line in (args.replay / "training.jsonl").read_text().splitlines():
            r = json.loads(line)
            replay[(r["regime"], r["seed"], r["n"], r["method"], r["cap"])] = r[
                "members"
            ]
    rows = []
    arrays = {}
    log = (out / "training.jsonl").open("w")
    for regime in cfg["regimes"]:
        for seed in cfg["test_seeds"]:
            x, p = make_environment(cfg, seed, regime)
            oq, _ = train(p, x, cfg, "tabular", {}, seed)
            oracle = {
                b: exact_evaluation(p, choose(oq), b, cfg["intervention_penalty"])[
                    "utility"
                ]
                for b in cfg["budgets"]
            }
            for n in cfg["samples_per_cell"]:
                e, counts = empirical_sample(p, n, 3000 + seed)
                arrays[f"{regime}_{seed}_{n}_counts"] = counts
                for cap in cfg["cpu_budgets_seconds"]:
                    # Rotated order reduces systematic thermal/order effects.
                    order = np.random.default_rng(
                        seed + n + int(cap * 1e6)
                    ).permutation(cfg["methods"])
                    for method in order:
                        method = str(method)
                        spec = plan["selected"][method][str(n)]
                        members = (
                            replay[regime, seed, n, method, cap]
                            if args.replay
                            else None
                        )
                        q, pol, diag = budgeted_fit(
                            e, x, n, cfg, method, spec, seed, cap, members
                        )
                        log.write(
                            json.dumps(
                                dict(
                                    regime=regime,
                                    seed=seed,
                                    n=n,
                                    method=method,
                                    cap=cap,
                                    **diag,
                                )
                            )
                            + "\n"
                        )
                        log.flush()
                        prefix = f"{regime}_{seed}_{n}_{cap}_{method}"
                        arrays[prefix + "_q"] = q
                        arrays[prefix + "_policy"] = pol
                        for b in cfg["budgets"]:
                            ev = exact_evaluation(
                                p, pol, b, cfg["intervention_penalty"]
                            )
                            assert ev["utility"] <= oracle[b] + 1e-10
                            rows.append(
                                dict(
                                    regime=regime,
                                    seed=seed,
                                    n=n,
                                    budget=b,
                                    cap=cap,
                                    method=method,
                                    oracle_utility=oracle[b],
                                    regret=oracle[b] - ev["utility"],
                                    **ev,
                                    **diag,
                                )
                            )
            print(f"Completed {regime}, seed {seed}", flush=True)
    log.close()
    with (out / "metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "arrays.npz", **arrays)
    manifest = dict(
        python=sys.version,
        numpy=np.__version__,
        platform=platform.platform(),
        command=sys.argv,
        wall_seconds=time.perf_counter() - start,
        paid_api_cost=0,
        replay_fixed_members=bool(args.replay),
        thread_environment={
            k: os.environ[k]
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        code_sha256={
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in ("strong_controls.py", "approximation.py", "pilot.py")
        },
        files_sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()
        },
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            dict(output=str(out), rows=len(rows), seconds=manifest["wall_seconds"])
        )
    )


if __name__ == "__main__":
    main()
