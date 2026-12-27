"""Stress-test near ties on the original 250-episode high-opportunity task."""

import csv
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

# Share the exact simulator and learner definitions used in Study 1.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_synthetic"))
import env, learners


def main():
    reg = env.REGIMES["p0.9"]
    with open("stability.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "seed",
                "method",
                "jobs",
                "repeat",
                "tolerance",
                "success",
                "actions_changed_vs_strict",
                "changed_vs_first",
            ]
        )
        for seed in (3, 0, 6):
            tr = env.simulate(np.random.default_rng(seed * 1000 + 250), reg, 250)
            d, k = env.sample_tasks(np.random.default_rng(10000 + seed), 500)
            learners.reg = lambda seed: ExtraTreesRegressor(
                n_estimators=50, min_samples_leaf=5, n_jobs=1, random_state=seed
            )
            for cl in (learners.FQI, learners.BSO):
                model = cl(seed).fit(tr)
                for jobs, reps in [(-1, 6), (1, 3)]:
                    for block in vars(model).values():
                        if isinstance(block, dict):
                            for m in block.values():
                                m.n_jobs = jobs
                    first = {}
                    for rep in range(reps):
                        margins = {}

                        def cache(t, S):
                            S = {key: v.ravel() for key, v in S.items()}
                            b = S["b"]
                            q = model.q if cl == learners.FQI else model.Q
                            q0 = q(t, S, b, 0)
                            q1 = q(t, S, b, 1)
                            margins[t] = np.where(b >= 1, q1 - q0, -np.inf)
                            return (margins[t] > 0).astype(int)

                        v = env.evaluate(d, k, reg, 2, policy=cache)[0].mean()
                        gap = np.concatenate(list(margins.values()))
                        for tol in [0.0, 1e-12, 1e-10, 1e-8]:
                            result = (
                                v
                                if not tol
                                else env.evaluate(
                                    d,
                                    k,
                                    reg,
                                    2,
                                    policy=lambda t, S: (margins[t] > tol).astype(int),
                                )[0].mean()
                            )
                            first.setdefault(tol, gap > tol)
                            w.writerow(
                                [
                                    seed,
                                    cl.__name__,
                                    jobs,
                                    rep,
                                    tol,
                                    result,
                                    np.count_nonzero((gap > 0) & (gap <= tol)),
                                    np.count_nonzero(first[tol] != (gap > tol)),
                                ]
                            )
                        f.flush()
                print(seed, cl.__name__, flush=True)


if __name__ == "__main__":
    main()
