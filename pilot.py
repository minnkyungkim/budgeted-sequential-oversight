"""Rewards, action selection and a reference solver."""

import numpy as np


def reward(p, eta):
    s = p.shape[1]
    r = p[..., s].copy()
    r[:, :, 1] -= eta
    return r


def choose(q):
    # Round only for deterministic tolerance-aware ties: continue, stop, paid.
    order = [0, 2, 1]
    return np.array(order)[np.argmax(np.round(q[..., order], 12), axis=-1)]


def solve(p, bmax, eta, residual=False):
    h, s = p.shape[:2]
    r = reward(p, eta)
    q = np.full((h, s, bmax + 1, 3), -np.inf)
    v = np.zeros((h + 1, s, bmax + 1))
    q0 = np.zeros((h, s, 3))
    v0 = np.zeros((h + 1, s))
    f = np.zeros_like(v)
    for t in reversed(range(h)):
        q0[t] = r[t] + np.einsum("sak,k->sa", p[t, :, :, :s], v0[t + 1])
        v0[t] = q0[t, :, [0, 2]].max(axis=0)
        for b in range(bmax + 1):
            for a in (0, 1, 2):
                c = int(a == 1)
                if c > b:
                    continue
                if residual:
                    q[t, :, b, a] = q0[t, :, a] + p[t, :, a, :s] @ f[t + 1, :, b - c]
                else:
                    q[t, :, b, a] = r[t, :, a] + p[t, :, a, :s] @ v[t + 1, :, b - c]
            v[t, :, b] = q[t, :, b].max(axis=-1)
        f[t] = v[t] - v0[t, :, None]
    return q, choose(q), f, q0
