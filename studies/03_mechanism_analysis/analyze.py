"""Paired analysis and completeness checks. Re-run after each completed stage."""

import csv
from collections import defaultdict
import numpy as np
from scipy.stats import t

# Share the exact simulator and learner definitions used in Study 1.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_synthetic"))
from env import REGIMES


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with open(name + ".csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


stage = int(sys.argv[1]) if len(sys.argv) > 1 else 4
groups = list(REGIMES)
st = read("stability")
assert len(st) == 216
sr = []
for s, m, j, tol in dict.fromkeys(
    (r["seed"], r["method"], r["jobs"], r["tolerance"]) for r in st
):
    z = [
        r
        for r in st
        if (s, m, j, tol) == (r["seed"], r["method"], r["jobs"], r["tolerance"])
    ]
    v = [float(r["success"]) * 100 for r in z]
    sr.append(
        dict(
            seed=s,
            method=m,
            jobs=j,
            tolerance=tol,
            min_pct=min(v),
            max_pct=max(v),
            spread_pp=np.ptp(v),
            max_flips=max(int(r["changed_vs_first"]) for r in z),
        )
    )
write("stability_summary", sr)
print(
    "stability",
    max(x["spread_pp"] for x in sr),
    max(x["max_flips"] for x in sr if float(x["tolerance"])),
)
values = {}
times = defaultdict(list)
oracles = {}
for k, count in zip(range(2, stage + 1), [1536, 1152, 1920]):
    rows = read("stage" + str(k))
    assert len(rows) == count
    if k == 3:
        bonus = read("extra")
        assert len(bonus) == 384
        rows += bonus
    for r in rows:
        key = (int(r["N"]), r["regime"], int(r["seed"]))
        name = r["method"]
        v = float(r["success"])
        oracle = float(r["oracle"])
        assert (name, *key) not in values and 0 <= v <= oracle + 1e-10 and oracle <= 1
        assert oracle == oracles.setdefault(key[1:], oracle)
        values[name, *key] = v
        if r["train_cpu_sec"]:
            times[name, key[0]].append(float(r["train_cpu_sec"]))
    if k == 2:
        for method in ["ridge_split", "tree_split"]:
            sub = [r for r in rows if r["method"] == method]
            print(
                method,
                "max gap",
                max(float(r["max_q_gap"]) for r in sub),
                "number with flips",
                sum(int(r["grid_action_disagreements"]) > 0 for r in sub),
            )


def A(m, n):
    return np.array([[values[m, n, g, s] * 100 for s in range(16)] for g in groups])


def holm(rows):
    p = sorted(rows, key=lambda x: x["p"])
    last = 0.0
    for i, r in enumerate(p):
        last = max(last, min(1.0, r["p"] * (len(p) - i)))
        r["holm"] = last


stats = []
by = defaultdict(list)


def add(family, n, label, x):
    for g, z in zip(["mean"] + groups, [x.mean(axis=0)] + list(x)):
        se = z.std(ddof=1) / 4
        mean = z.mean()
        h = t.ppf(0.975, 15) * se
        p = 2 * t.sf(abs(mean / se), 15) if se > 1e-14 else float(abs(mean) < 1e-12)
        rec = dict(
            family=family,
            N=n,
            contrast=label,
            regime=g,
            delta_pp=mean,
            lo=mean - h,
            hi=mean + h,
            wins=sum(z > 1e-10),
            p=p,
            holm=1.0,
        )
        stats.append(rec)
        by[family, g == "mean"].append(rec)


for n in [250, 2000]:
    for m, k in [
        ("ridge_split", "ridge"),
        ("tree_split", "FQI"),
        ("none", "tree_split"),
        ("BSO", "none"),
        ("BSO", "FQI92"),
        ("BSO", "FQI"),
    ]:
        add("matched", n, m + "-" + k, A(m, n) - A(k, n))
if stage >= 3:
    for n in [250, 500, 1000, 2000, 4000, 8000]:
        for m in ["FQI", "greedy", "ridge"]:
            add("curve_" + m, n, "BSO-" + m, A("BSO", n) - A(m, n))
    add(
        "primary",
        "250 vs 8000",
        "diff_in_diff",
        (A("BSO", 250) - A("FQI", 250)) - (A("BSO", 8000) - A("FQI", 8000)),
    )
if stage == 4:
    for n in [250, 2000]:
        for f, m in [("none", "none"), ("ZPMR", "BSO")]:
            assert np.allclose(A("flags_" + f, n), A(m, n), atol=1e-10, rtol=0)
        for f in "ZPMR":
            add("removal", n, f, A("BSO", n) - A("flags_" + "ZPMR".replace(f, ""), n))
            add("single", n, f, A("flags_" + f, n) - A("none", n))
for fam in by.values():
    holm(fam)
write("contrasts", stats)
for r in stats:
    if r["regime"] == "mean" or r["family"] == "primary":
        print(
            r["family"],
            r["N"],
            r["contrast"],
            r["regime"],
            *[round(float(r[k]), 4) for k in ["delta_pp", "lo", "hi", "holm"]],
        )
summary = []
for n, m in sorted(set((k[1], k[0]) for k in values)):
    for label, x in zip(["mean"] + groups, [A(m, n).mean(axis=0)] + list(A(m, n))):
        summary.append(
            dict(
                N=n,
                method=m,
                regime=label,
                success_pct=x.mean(),
                cpu_mean_sec_all_regimes=np.mean(times[m, n]) if times[m, n] else "",
            )
        )
write("means", summary)
