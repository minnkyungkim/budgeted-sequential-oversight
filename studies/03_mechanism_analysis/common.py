import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[k] = "1"
import numpy as np
import csv, time, itertools
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import ExtraTreesRegressor

# Share the exact simulator and learner definitions used in Study 1.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_synthetic"))
import env, learners
from learners import X, nxt

TOL = 1e-10
sizes = [250, 500, 1000, 2000, 4000, 8000]
names = list(env.REGIMES)


def dataset(g, s, n):
    reg = env.REGIMES[g]
    key = [7319601, names.index(g), s]
    seed = int(np.random.SeedSequence(key + [2]).generate_state(1)[0])
    tr = env.simulate(np.random.default_rng(key + [0]), reg, 8000)
    tr = [
        {k: v[:n] if isinstance(v, np.ndarray) else v for k, v in row.items()}
        for row in tr
    ]
    test = env.sample_tasks(np.random.default_rng(key + [1]), 500)
    return reg, seed, tr, test


def forest(seed, trees=50):
    return ExtraTreesRegressor(
        n_estimators=trees, min_samples_leaf=5, n_jobs=1, random_state=seed
    )


class Ridge:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(size=(7, 48))
        self.offset = rng.uniform(-np.pi, np.pi, 48)

    def design(self, x):
        return np.column_stack([np.ones(len(x)), x, np.cos(x @ self.w + self.offset)])

    def fit(self, x, y):
        z = self.design(x)
        self.coef = np.linalg.solve(
            z.T @ z + len(x) * 0.001 * np.eye(z.shape[1]), z.T @ y
        )
        return self

    def predict(self, x):
        return self.design(x) @ self.coef


class Split:
    # Both fits use exactly the same columns, data rows and hyperparameters as FQI.
    def __init__(self, seed, make):
        self.make = make
        self.seed = seed
        self.ref = {}
        self.prem = {}

    def q(self, t, S, b, a):
        x = X(S, np.full(len(b), a), b)
        return self.ref[t].predict(x) + self.prem[t].predict(x)

    def fit(self, D):
        for t in reversed(range(env.H)):
            row = D[t]
            x = X(row, row["a"], row["b"])
            y = row["r"].astype(float)
            z = np.zeros_like(y)
            if t + 1 < env.H:
                S = nxt(row)
                b = row["n_b"]
                zero = np.zeros_like(b)
                future = np.maximum(
                    self.q(t + 1, S, b, 0),
                    np.where(b >= 1, self.q(t + 1, S, b, 1), -np.inf),
                )
                free = self.ref[t + 1].predict(X(S, zero, zero))
                y += free
                z = future - free
            self.ref[t] = self.make(self.seed).fit(x, y)
            self.prem[t] = self.make(self.seed).fit(x, z)
        return self


def evaluate(model, reg, test, compare=None):
    errors = []
    flips = []

    def policy(t, S):
        S = {k: v.ravel() for k, v in S.items()}
        b = S["b"]

        def pair(m):
            q = m.q if hasattr(m, "q") else m.Q
            return q(t, S, b, 0), q(t, S, b, 1)

        a, h = pair(model)
        act = (b >= 1) & (h - a > TOL)
        if compare is not None:
            u, v = pair(compare)
            errors.append(max(abs(a - u).max(), abs(h[b >= 1] - v[b >= 1]).max()))
            flips.append(np.count_nonzero(act != ((b >= 1) & (v - u > TOL))))
        return act.astype(int)

    v = env.evaluate(*test, reg, 2, policy=policy)[0]
    return v.mean(), max(errors, default=0), sum(flips)


def job(task):
    g, s, n, stage = task
    reg, seed, tr, test = dataset(g, s, n)
    oracle = env.evaluate(*test, reg, 2)[0].mean()
    rows = []

    def fit(name, m, make=forest, compare=None):
        learners.reg = make
        start = time.process_time()
        m.fit(tr)
        cpu = time.process_time() - start
        val, err, flips = evaluate(m, reg, test, compare)
        assert -1e-10 <= val <= oracle + 1e-10
        rows.append([g, s, n, name, val, oracle, oracle - val, cpu, err, flips])
        return m

    if stage == 2:
        direct = fit("ridge", learners.FQI(seed), Ridge)
        fit("ridge_split", Split(seed, Ridge), Ridge, direct)
        assert rows[-1][-2] < 1e-8
        direct = fit("FQI", learners.FQI(seed))
        fit("tree_split", Split(seed, forest), forest, direct)
        fit("FQI92", learners.FQI(seed), lambda s: forest(s, 92))
        fit("none", learners.BSO(seed, False))
    elif stage == 3:
        fit("FQI", learners.FQI(seed))
    if stage in (2, 3):
        full = fit("BSO", learners.BSO(seed))
        gr = learners.Greedy(seed)
        gr.m0 = full.m0
        gr.mK = {}
        val, _, _ = evaluate(gr, reg, test)
        rows.append([g, s, n, "greedy", val, oracle, oracle - val, "", "", ""])
    if stage == 4:
        from ablate import variants

        return variants(reg, seed, tr, test, g, s, n, oracle)
    return rows


def run(stage):
    tasks = [
        (g, s, n, stage)
        for s in range(16)
        for g in names
        for n in ([250, 2000] if stage != 3 else [500, 1000, 4000, 8000])
    ]
    with (
        open(f"stage{stage}.csv", "w") as f,
        ProcessPoolExecutor(max_workers=9) as pool,
    ):
        w = csv.writer(f)
        w.writerow(
            "regime seed N method success oracle regret train_cpu_sec max_q_gap grid_action_disagreements".split()
        )
        for i, rows in enumerate(pool.map(job, tasks)):
            w.writerows(rows)
            f.flush()
            if (i + 1) % 12 == 0:
                print(i + 1, len(tasks), time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
