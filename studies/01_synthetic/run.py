"""Run synthetic experiments. Usage: python run.py OUT.csv [N1,N2,...] [seeds] [regimes]"""
import sys, time, csv
import numpy as np
import env
from learners import FQI, BSO, Greedy

B_EVAL, N_TEST = 2, 500


def exact_greedy_policy(d, k, reg):
    _, Qf = env.evaluate(d, k, reg, B_EVAL, free_only=True)
    return lambda t, S: ((S["b"] >= 1) & (Qf[t][1] > Qf[t][0])).astype(int).ravel()


def wrap(model):
    return lambda t, S: model.act(t, {kk: np.ravel(v) for kk, v in S.items()})


def main():
    out = sys.argv[1]
    Ns = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2000").split(",")]
    seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    regimes = (sys.argv[4].split(",") if len(sys.argv) > 4 else list(env.REGIMES))
    rows = []
    for rname in regimes:
        reg = env.REGIMES[rname]
        for seed in seeds:
            rng_test = np.random.default_rng(10_000 + seed)
            d, k = env.sample_tasks(rng_test, N_TEST)
            vstar, _ = env.evaluate(d, k, reg, B_EVAL)
            vg, _ = env.evaluate(d, k, reg, B_EVAL, policy=exact_greedy_policy(d, k, reg))
            vcont, _ = env.evaluate(d, k, reg, 0)
            base = dict(regime=rname, seed=seed, V_star=vstar.mean(), V_continue_only=vcont.mean())
            rows.append({**base, "N": 0, "method": "Greedy (exact Q0)", "value": vg.mean(), "regret": (vstar - vg).mean()})
            for N in Ns:
                data = env.simulate(np.random.default_rng(seed * 1000 + N), reg, N)
                t0 = time.time()
                bso = BSO(seed, constrained=True).fit(data)
                bso_u = BSO(seed, constrained=False).fit(data)
                fqi = FQI(seed).fit(data)
                gr = Greedy(seed); gr.m0 = bso.m0
                for name, m in [("Greedy", gr), ("Direct FQI", fqi), ("BSO", bso), ("BSO (no monotonicity)", bso_u)]:
                    v, _ = env.evaluate(d, k, reg, B_EVAL, policy=wrap(m))
                    rows.append({**base, "N": N, "method": name, "value": v.mean(), "regret": (vstar - v).mean()})
                print(rname, seed, N, f"{time.time()-t0:.0f}s",
                      {r["method"]: round(r["regret"], 4) for r in rows[-4:]}, flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
