"""Post-hoc mechanism check, not a new confirmatory superiority comparison.

With the SAME linear smoother for reference and premium, residual Bellman
learning equals direct Bellman regression by linearity. Test this independently.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from approximation import make_environment, ridge_map
from pilot import choose, reward
from strong_controls import empirical_sample, train


def residual_kernel(empirical, x, cfg, spec):
    h, s = empirical.shape[:2]
    bm = max(cfg["budgets"])
    distance = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    z = np.column_stack([np.ones(s), np.exp(-distance / (2 * spec["scale"] ** 2))])
    smoother = z @ ridge_map(z, spec["ridge"])
    r = reward(empirical, cfg["intervention_penalty"])
    q = np.full((h, s, bm + 1, 3), -np.inf)
    q[:, :, :, 2] = 0
    v0 = np.zeros((h + 1, s))
    f = np.zeros((h + 1, s, bm + 1))
    for t in reversed(range(h)):
        reference = np.column_stack(
            [
                smoother @ (r[t, :, a] + empirical[t, :, a, :s] @ v0[t + 1])
                for a in (0, 1)
            ]
        )
        v0[t] = np.maximum(reference[:, 0], 0)
        for a in (0, 1):
            k = smoother @ (empirical[t, :, a, :s] @ f[t + 1, :, : bm + 1 - a])
            q[t, :, a:, a] = reference[:, a, None] + k
        f[t] = q[t].max(axis=-1) - v0[t, :, None]
        f[t, :, 0] = 0
    return q


def main():
    root = Path("reference")
    cfg = json.loads((root / "config.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    records = []
    for regime in cfg["regimes"]:
        for seed in cfg["test_seeds"]:
            x, p = make_environment(cfg, seed, regime)
            for n in cfg["samples_per_cell"]:
                e, _ = empirical_sample(p, n, 3000 + seed)
                spec = selection["selected"]["direct_kernel"][str(n)]
                direct, _ = train(e, x, cfg, "direct_kernel", spec, seed)
                structured = residual_kernel(e, x, cfg, spec)
                finite = np.isfinite(direct)
                error = float(np.max(np.abs(direct[finite] - structured[finite])))
                agreement = bool(np.array_equal(choose(direct), choose(structured)))
                assert error < 1e-10 and agreement
                records.append(
                    dict(
                        regime=regime,
                        seed=seed,
                        n=n,
                        max_q_error=error,
                        identical_policy=agreement,
                    )
                )
    out = Path("runs/diagnostic")
    out.mkdir(parents=True, exist_ok=True)
    result = dict(
        status="Post-hoc algebraic diagnostic on the existing held-out instances",
        max_q_error=max(r["max_q_error"] for r in records),
        settings=len(records),
        identical_policies=all(r["identical_policy"] for r in records),
        records=records,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))


if __name__ == "__main__":
    main()
