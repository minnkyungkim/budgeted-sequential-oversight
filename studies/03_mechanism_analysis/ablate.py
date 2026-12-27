"""Independent switches: Z=zero, P=positive part, M=monotonicity, R=row filter."""

import numpy as np
import time
from common import forest, evaluate, learners, env
from learners import X, nxt


class Variant(learners.BSO):
    def __init__(self, seed, flags):
        super().__init__(seed)
        self.flags = flags

    def K(self, t, S, b, a):
        if t not in self.mK:
            return np.zeros(len(b))
        k = self.mK[t].predict(X(S, np.full(len(b), a), b))
        if "P" in self.flags:
            k = np.maximum(k, 0.0)
        if "Z" in self.flags:
            k = np.where(b <= a, 0.0, k)
        return k

    def F(self, t, S, b):
        base = self.q0(t, S, 0)

        def raw(bv):
            return (
                np.maximum(
                    self.Q(t, S, bv, 0), np.where(bv >= 1, self.Q(t, S, bv, 1), -np.inf)
                )
                - base
            )

        if "M" not in self.flags:
            return raw(b)
        raw_grid = np.stack([raw(np.full_like(b, j)) for j in range(int(b.max()) + 1)])
        return np.maximum.accumulate(raw_grid, axis=0)[b, np.arange(len(b))]

    def fit(self, data):
        for t in reversed(range(env.H)):
            d = data[t]
            y = d["r"].astype(float)
            if t < env.H - 1:
                y += self.q0(t + 1, nxt(d), 0)
            self.m0[t] = forest(self.seed).fit(X(d, a=d["a"]), y)
            if t == env.H - 1:
                continue
            target = self.F(t + 1, nxt(d), d["n_b"])
            keep = (d["n_b"] > 0) if "R" in self.flags else np.ones(len(y), bool)
            if keep.sum() > 10:
                self.mK[t] = forest(self.seed).fit(
                    X(d, d["a"], d["b"])[keep], target[keep]
                )
        return self


def variants(reg, seed, tr, test, g, s, n, oracle):
    rows = []
    allflags = "ZPMR"
    for flags in (
        ["", allflags] + list(allflags) + [allflags.replace(f, "") for f in allflags]
    ):
        tick = time.process_time()
        m = Variant(seed, flags).fit(tr)
        cpu = time.process_time() - tick
        val, _, _ = evaluate(m, reg, test)
        assert -1e-10 <= val <= oracle + 1e-10
        rows.append(
            [
                g,
                s,
                n,
                "flags_" + (flags or "none"),
                val,
                oracle,
                oracle - val,
                cpu,
                "",
                "",
            ]
        )
    return rows
