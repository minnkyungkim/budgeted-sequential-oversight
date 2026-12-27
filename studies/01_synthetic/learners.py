"""Learned controllers: greedy (Q0 only), direct budget-aware FQI, and BSO.

All use the same transitions and the same regressor class (extra-trees, as in
Ernst et al. 2005) with identical hyperparameters."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from env import H


def reg(seed):
    return ExtraTreesRegressor(n_estimators=50, min_samples_leaf=5, n_jobs=-1, random_state=seed)


def X(S, a=None, b=None, prefix=""):
    cols = [S[prefix + "status"], S[prefix + "opp"], S[prefix + "seen"], S["d"], S["kappa"]]
    if b is not None:
        cols.append(b)
    if a is not None:
        cols.append(a)
    return np.stack([np.asarray(c, float).ravel() for c in cols], 1)


class FQI:
    """Direct budget-aware fitted Q iteration: Q_t(x, b, a)."""
    def __init__(self, seed): self.seed, self.m = seed, {}

    def q(self, t, S, b, a):
        return self.m[t].predict(X(S, a=np.broadcast_to(a, np.shape(b)), b=b))

    def v(self, t, S, b):
        q0 = self.q(t, S, b, 0)
        q1 = np.where(np.ravel(b) >= 1, self.q(t, S, b, 1), -np.inf)
        return np.maximum(q0, q1)

    def fit(self, data):
        for t in range(H - 1, -1, -1):
            D = data[t]
            y = D["r"].astype(float)
            if t < H - 1:
                y = y + self.v(t + 1, nxt(D), D["n_b"])
            m = reg(self.seed); m.fit(X(D, a=D["a"], b=D["b"]), y); self.m[t] = m
        return self

    def act(self, t, S):
        b = S["b"].ravel()
        q0, q1 = self.q(t, S, b, 0), self.q(t, S, b, 1)
        return ((b >= 1) & (q1 > q0)).astype(int)


def nxt(D):
    return dict(status=D["n_status"], opp=D["n_opp"], seen=D["n_seen"], d=D["d"], kappa=D["kappa"])


class BSO:
    """Reference Q0(x, a) + premium K(x, b, a). constrained=True: zero premium at
    exhausted budget, nonnegative K, monotone projection of F over budget."""
    def __init__(self, seed, constrained=True):
        self.seed, self.c = seed, constrained
        self.m0, self.mK = {}, {}

    def q0(self, t, S, a):
        n = len(np.ravel(S["status"]))
        return self.m0[t].predict(X(S, a=np.full(n, a)))

    def K(self, t, S, b, a):
        b = np.ravel(b)
        if t not in self.mK:
            return np.zeros(len(b))
        k = self.mK[t].predict(X(S, a=np.full(len(b), a), b=b))
        if self.c:
            k = np.where(b - a <= 0, 0.0, np.maximum(k, 0.0))
        return k

    def Q(self, t, S, b, a):
        return self.q0(t, S, a) + self.K(t, S, b, a)

    def F(self, t, S, b):
        """Premium at decision time t for budget b (vector)."""
        b = np.ravel(b).astype(int)
        base = self.q0(t, S, 0)
        def raw(bv):
            bv = np.full(len(b), bv) if np.isscalar(bv) else bv
            q0 = self.Q(t, S, bv, 0)
            q1 = np.where(bv >= 1, self.Q(t, S, bv, 1), -np.inf)
            return np.maximum(q0, q1) - base
        if not self.c:
            return raw(b)
        out, run = np.zeros(len(b)), np.zeros(len(b))
        for j in range(1, int(b.max(initial=0)) + 1):
            run = np.maximum(run, raw(j))  # sum of zero-capable nonnegative increments
            out = np.where(b == j, run, out)
        return out

    def fit(self, data):
        for t in range(H - 1, -1, -1):
            D = data[t]
            y0 = D["r"].astype(float)
            if t < H - 1:
                y0 = y0 + self.q0(t + 1, nxt(D), 0)  # free-action set = {continue}
            m = reg(self.seed); m.fit(X(D, a=D["a"]), y0); self.m0[t] = m
            if t < H - 1:
                yK = self.F(t + 1, nxt(D), D["n_b"])
                keep = (D["b"] - D["a"] > 0) if self.c else np.ones(len(yK), bool)
                if keep.sum() > 10:
                    mk = reg(self.seed)
                    mk.fit(X(D, a=D["a"], b=D["b"])[keep], yK[keep]); self.mK[t] = mk
        return self

    def act(self, t, S):
        b = S["b"].ravel()
        q0, q1 = self.Q(t, S, b, 0), self.Q(t, S, b, 1)
        return ((b >= 1) & (q1 > q0)).astype(int)


class Greedy(BSO):
    """Same fitted reference Q0 as BSO, no premium."""
    def act(self, t, S):
        b = S["b"].ravel()
        return ((b >= 1) & (self.q0(t, S, 1) > self.q0(t, S, 0))).astype(int)

    def fit(self, data):
        for t in range(H - 1, -1, -1):
            D = data[t]
            y0 = D["r"].astype(float)
            if t < H - 1:
                y0 = y0 + self.q0(t + 1, nxt(D), 0)
            m = reg(self.seed); m.fit(X(D, a=D["a"]), y0); self.m0[t] = m
        return self
