"""Synthetic transition laws, ridge features and exact policy evaluation."""

import numpy as np


def make_environment(cfg, seed, regime):
    rng = np.random.default_rng(1000 + seed)
    s, d, h = cfg["states"], cfg["observation_dims"], cfg["horizon"]
    x = rng.uniform(-1, 1, (s, d))
    weights = rng.normal(size=(d, 8))
    phases = rng.uniform(-np.pi, np.pi, 8)
    signal = np.sin(3 * x @ weights + phases).mean(axis=1)
    hazard = 0.08 + 0.25 / (1 + np.exp(-5 * signal))
    if regime == "simple_help":
        efficacy = 0.1 + 0.8 / (1 + np.exp(-4 * x[:, 0]))
    elif regime == "complex_help":
        efficacy = 0.1 + 0.8 / (
            1 + np.exp(-8 * np.sin(5 * x @ rng.normal(size=(d, 8))).mean(axis=1))
        )
    elif regime == "no_help":
        efficacy = np.zeros(s)
    else:
        raise ValueError(regime)
    # Local stochastic evolution; observation descriptors are public to policy.
    distance = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    transition = np.exp(-distance / 1.5)
    transition /= transition.sum(axis=1, keepdims=True)
    p = np.zeros((h, s, 3, s + 3))
    for t in range(h):
        for a in (0, 1):
            fail = hazard * (0.4 if t < h // 2 else 1.0) * (1 - efficacy * a)
            p[t, :, a, s + 1] = fail
            if t == h - 1:
                p[t, :, a, s] = 1 - fail
            else:
                p[t, :, a, :s] = (1 - fail[:, None]) * transition
        p[t, :, 2, s + 2] = 1
    return x, p


def features(x, cfg, seed):
    rng = np.random.default_rng(2000 + seed)

    def mapping(k):
        # Identical features supplied to direct and structured methods.
        z = np.sqrt(2) * np.cos(
            x @ rng.normal(size=(x.shape[1], k - 1)) * 2
            + rng.uniform(-np.pi, np.pi, k - 1)
        )
        return np.column_stack([np.ones(len(x)), z])

    return mapping(cfg["base_features"]), mapping(cfg["premium_features"])


def ridge_map(x, strength):
    # Normalized MSE + strength * squared coefficient norm; intercept included.
    return np.linalg.solve(
        x.T @ x / len(x) + strength * np.eye(x.shape[1]), x.T / len(x)
    )


def exact_evaluation(p, policy, budget, eta):
    h, s = p.shape[:2]
    values = np.zeros((h + 1, s, budget + 1, 4))
    for t in reversed(range(h)):
        for b in range(budget + 1):
            for x in range(s):
                a = int(policy[t, x, b])
                c = int(a == 1)
                if c > b:
                    raise AssertionError("Infeasible action")
                values[t, x, b] = p[t, x, a, :s] @ values[t + 1, :, b - c]
                values[t, x, b, :3] += p[t, x, a, s : s + 3]
                values[t, x, b, 3] += c
    z = values[0, :, budget].mean(axis=0)  # Uniform initial-state distribution.
    return dict(
        success=float(z[0]),
        failure=float(z[1]),
        stop=float(z[2]),
        interventions=float(z[3]),
        utility=float(z[0] - eta * z[3]),
    )
