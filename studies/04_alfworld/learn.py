"""Greedy, direct budget-aware FQI, and BSO on logged ALFWorld transitions.

Extra Trees with 100 trees per forest and minimum leaf size 5.
Actions: 0 continue, 1 help (cost 1), 2 stop (free, terminal)."""
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

FREE, ALL = (0, 2), (0, 1, 2)


def set_menu(no_stop=False):
    """Remove STOP from the menu (fitting and acting). Under a utility-only objective STOP can
    only forfeit success, so this variant tests whether learned over-stopping limits utility."""
    global FREE, ALL
    FREE, ALL = ((0,), (0, 1)) if no_stop else ((0, 2), (0, 1, 2))


def reg(seed):
    return ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=seed)


def load(path_list, max_games=None):
    rows = [json.loads(l) for p in path_list for l in open(p)]
    if max_games:  # first N games in collection order (itself a hashed random order of task groups)
        order = list(dict.fromkeys(r["game"] for r in rows))[:max_games]
        keep = set(order); rows = [r for r in rows if r["game"] in keep]
    by_t = {}
    for r in rows:
        by_t.setdefault(r["t"], []).append(r)
    D = {}
    for t, rs in by_t.items():
        D[t] = dict(x=np.array([r["x"] for r in rs]), b=np.array([r["b"] for r in rs]),
                    a=np.array([r["a"] for r in rs]), r=np.array([r["r"] for r in rs]),
                    term=np.array([r["terminal"] for r in rs]), nx=np.array([r["nx"] for r in rs]),
                    nb=np.array([r["nb"] for r in rs]))
    return D, max(by_t) + 1


def Xa(x, a, b=None):
    n = len(x)
    cols = [x, np.full((n, 1), a) if np.isscalar(a) else np.asarray(a)[:, None]]
    if b is not None:
        cols.append(np.asarray(b, float)[:, None])
    return np.hstack(cols)


class Model:
    def __init__(self, H, seed=0):
        self.H, self.seed = H, seed

    def feasible(self, b):
        return {a: (np.asarray(b) >= 1) if a == 1 else np.ones(len(np.atleast_1d(b)), bool) for a in ALL}

    def act(self, t, x, b):
        x = np.atleast_2d(x); b = np.atleast_1d(b)
        q = np.stack([np.where(self.feasible(b)[a], self.Q(t, x, b, a), -np.inf) for a in ALL], 1)
        return q.argmax(1)


class FQI(Model):
    def Q(self, t, x, b, a):
        if t not in self.m:
            return np.where(np.full(len(x), a) == 2, 0.0, 0.0)
        return self.m[t].predict(Xa(x, a, b))

    def V(self, t, x, b):
        return np.max(np.stack([np.where(self.feasible(b)[a], self.Q(t, x, b, a), -np.inf) for a in ALL], 1), 1)

    def fit(self, D):
        self.m = {}
        for t in sorted(D, reverse=True):
            d = D[t]
            y = d["r"] + np.where(d["term"], 0.0, self.V(t + 1, d["nx"], d["nb"]) if (t + 1) in self.m else 0.0)
            m = reg(self.seed); m.fit(Xa(d["x"], d["a"], d["b"]), y); self.m[t] = m
        return self


class BSO(Model):
    def __init__(self, H, seed=0, constrained=True):
        super().__init__(H, seed); self.c = constrained

    def q0(self, t, x, a):
        return self.m0[t].predict(Xa(x, a)) if t in self.m0 else np.zeros(len(x))

    def v0(self, t, x):
        return np.max(np.stack([self.q0(t, x, a) for a in FREE], 1), 1)

    def K(self, t, x, b, a):
        b = np.atleast_1d(b)
        if t not in self.mK or a == 2:
            return np.zeros(len(x))
        k = self.mK[t].predict(Xa(x, a, b))
        if self.c:
            k = np.where(b - (1 if a == 1 else 0) <= 0, 0.0, np.maximum(k, 0.0))
        return k

    def Q(self, t, x, b, a):
        return self.q0(t, x, a) + self.K(t, x, b, a)

    def F(self, t, x, b):
        b = np.atleast_1d(b).astype(int)
        base = self.v0(t, x)
        def raw(bv):
            bv = np.full(len(x), bv)
            return np.max(np.stack([np.where(self.feasible(bv)[a], self.Q(t, x, bv, a), -np.inf) for a in ALL], 1), 1) - base
        if not self.c:
            return raw(b) if len(set(b)) == 1 else np.array([raw(bi)[i] for i, bi in enumerate(b)])
        out, run = np.zeros(len(x)), np.zeros(len(x))
        for j in range(1, int(b.max(initial=0)) + 1):
            run = np.maximum(run, raw(j)); out = np.where(b == j, run, out)
        return out

    def fit(self, D):
        self.m0, self.mK = {}, {}
        for t in sorted(D, reverse=True):
            d = D[t]
            nxt = (t + 1) in self.m0
            y0 = d["r"] + np.where(d["term"], 0.0, self.v0(t + 1, d["nx"]) if nxt else 0.0)
            m = reg(self.seed); m.fit(Xa(d["x"], d["a"]), y0); self.m0[t] = m
            if nxt:
                yK = np.where(d["term"], 0.0, self.F(t + 1, d["nx"], d["nb"]))
                keep = (d["a"] != 2) & ((d["b"] - (d["a"] == 1) > 0) if self.c else True)
                if keep.sum() > 10:
                    mk = reg(self.seed); mk.fit(Xa(d["x"], d["a"], d["b"])[keep], yK[keep]); self.mK[t] = mk
        return self


class Greedy(BSO):
    def Q(self, t, x, b, a):
        return self.q0(t, x, a)


class FreeOnly(BSO):
    """Learned continue-or-stop policy (no paid actions)."""
    def act(self, t, x, b):
        x = np.atleast_2d(x)
        return np.array(FREE)[np.stack([self.q0(t, x, a) for a in FREE], 1).argmax(1)]
