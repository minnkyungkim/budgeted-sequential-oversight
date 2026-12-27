"""Synthetic budgeted-oversight MDP with exact dynamic-programming oracle.

Episode: H decisions. Observable decision state x = (status, opp, seen) plus task
parameters (d, kappa) and remaining budget b.
  status in {0..L-1}; L-1 = on track. Episodes start on track.
  opp in {0 none, 1 weak, 2 strong}: quality of the current intervention opportunity.
  seen in {0,1}: whether the single late strong opportunity has already appeared.
Actions: 0 = continue (free), 1 = help (costs 1 unit).
  help: if status < L-1, status += 1 with prob q = kappa * QUAL[opp] (* m(b) if budget-dependent).
  then the base agent takes a step: an on-track agent derails to status 0 with prob
  d (early steps) or d/3 (late steps).
Reward: 1 at the end iff on track.
Opportunities: early steps (t < EARLY) are weak w.p. 0.8, else none. With prob p a single
strong opportunity occurs at a uniformly random late step; otherwise late steps have none.
"""
import numpy as np

H, EARLY = 6, 3
QUAL = np.array([0.05, 0.3, 0.9])

REGIMES = {
    "p0.1":          dict(p=0.1,  L=2, budget_dep=False, label="Late strong opportunity rare (p = 0.1)"),
    "p0.33":         dict(p=0.33, L=2, budget_dep=False, label="Late strong opportunity p = 0.33"),
    "p0.9":          dict(p=0.9,  L=2, budget_dep=False, label="Late strong opportunity common (p = 0.9)"),
    "complementary": dict(p=0.5,  L=3, budget_dep=False, label="Complementary: two helps needed (p = 0.5)"),
    "budget_dep":    dict(p=0.5,  L=2, budget_dep=True,  label="Budget-dependent helper, misspecified (p = 0.5)"),
    "p0":            dict(p=0.0,  L=2, budget_dep=False, label="No late opportunity, greedy optimal (p = 0)"),
}


def sample_tasks(rng, n):
    return rng.uniform(0.1, 0.4, n), rng.uniform(0.6, 1.0, n)


def help_q(kappa, opp, b, reg):
    q = kappa * QUAL[opp]
    if reg["budget_dep"]:
        q = q * (0.4 + 0.3 * b)
    return np.minimum(q, 1.0)


def opp_dist(t, seen, p):
    """Distribution over opp at step t given seen flag (before observing step t)."""
    if t < EARLY:
        return np.array([0.2, 0.8, 0.0])
    if seen or p == 0:
        return np.array([1.0, 0.0, 0.0])
    late = H - EARLY
    hz = (p / late) / (1.0 - p * (t - EARLY) / late)
    return np.array([1.0 - hz, 0.0, hz])


def derail(t, d):
    return d if t < EARLY else d / 3.0


def evaluate(d, kappa, reg, B, policy=None, free_only=False):
    """Exact DP over all tasks at once.

    policy(t, S) -> action array, S = dict of state arrays (flattened grid), or None for optimal.
    Returns (value at start for each task, Q tables if optimal).
    Grid dims: [task, status, opp, seen, b]."""
    n, L = len(d), reg["L"]
    Bm = B
    V_next = None
    Qs = {}
    for t in range(H - 1, -1, -1):
        shape = (n, L, 3, 2, Bm + 1)
        st = np.broadcast_to(np.arange(L)[None, :, None, None, None], shape)
        op = np.broadcast_to(np.arange(3)[None, None, :, None, None], shape)
        se = np.broadcast_to(np.arange(2)[None, None, None, :, None], shape)
        bb = np.broadcast_to(np.arange(Bm + 1)[None, None, None, None, :], shape)
        dd = np.broadcast_to(d[:, None, None, None, None], shape)
        kk = np.broadcast_to(kappa[:, None, None, None, None], shape)
        seen_next = np.where((t >= EARLY) & (op == 2), 1, se)

        def cont_value(status_after_help, b_after):
            # base step derail, then expectation over next opp
            pr_der = np.where(status_after_help == L - 1, derail(t, dd), 0.0)
            vals = 0.0
            for s_next, w in ((status_after_help, 1 - pr_der), (np.zeros_like(status_after_help), pr_der)):
                if t == H - 1:
                    v = (s_next == L - 1).astype(float)
                else:
                    v = 0.0
                    for o2 in range(3):
                        pd = np.where(seen_next == 1, opp_dist(t + 1, 1, reg["p"])[o2], opp_dist(t + 1, 0, reg["p"])[o2])
                        idx = np.ix_  # noqa
                        vv = V_next[np.arange(n)[:, None, None, None, None], s_next, o2, seen_next, b_after]
                        v = v + pd * vv
                w_eff = w
                vals = vals + w_eff * v
            return vals

        Q0 = cont_value(st, bb)
        q = help_q(kk, op, bb, reg)
        up = np.minimum(st + 1, L - 1)
        bh = np.maximum(bb - 1, 0)
        Q1 = np.where(st < L - 1, q * cont_value(up, bh) + (1 - q) * cont_value(st, bh), cont_value(st, bh))
        feasible = (bb >= 1)
        Qs[t] = (Q0, Q1)  # raw help value (in free_only mode: help now, free actions afterwards)
        Q1 = np.where(feasible, Q1, -np.inf)
        if free_only:
            V = Q0
        elif policy is None:
            V = np.maximum(Q0, Q1)
        else:
            S = dict(status=st, opp=op, seen=se, b=bb, d=dd, kappa=kk)
            a = policy(t, S).reshape(shape)
            a = np.where(feasible, a, 0)
            V = np.where(a == 1, Q1, Q0)
        V_next = V
    # start: status on track, seen 0, b = B, opp ~ dist at t=0
    pd0 = opp_dist(0, 0, reg["p"])
    v0 = sum(pd0[o] * V_next[:, L - 1, o, 0, B] for o in range(3))
    return v0, Qs


def simulate(rng, reg, n_eps, bmax=3, help_prob=0.35):
    """Randomized behaviour data. Returns list of per-step dict arrays."""
    L, p = reg["L"], reg["p"]
    d, kappa = sample_tasks(rng, n_eps)
    b = rng.integers(0, bmax + 1, n_eps)
    st = np.full(n_eps, L - 1)
    seen = np.zeros(n_eps, int)
    op = rng.choice(3, n_eps, p=opp_dist(0, 0, p))
    out = []
    for t in range(H):
        a = ((b >= 1) & (rng.random(n_eps) < help_prob)).astype(int)
        rec = dict(t=t, status=st.copy(), opp=op.copy(), seen=seen.copy(), d=d, kappa=kappa, b=b.copy(), a=a)
        q = help_q(kappa, op, b, reg)
        ok = (a == 1) & (st < L - 1) & (rng.random(n_eps) < q)
        st = np.where(ok, st + 1, st)
        b = b - a
        der = (st == L - 1) & (rng.random(n_eps) < derail(t, d))
        st = np.where(der, 0, st)
        seen = np.where((t >= EARLY) & (op == 2), 1, seen)
        if t < H - 1:
            nop = np.empty(n_eps, int)
            for s in (0, 1):
                m = seen == s
                nop[m] = rng.choice(3, m.sum(), p=opp_dist(t + 1, s, p))
            op = nop
            r = np.zeros(n_eps)
        else:
            r = (st == L - 1).astype(float)
        rec.update(r=r, n_status=st.copy(), n_opp=op.copy(), n_seen=seen.copy(), n_b=b.copy())
        out.append(rec)
    return out
