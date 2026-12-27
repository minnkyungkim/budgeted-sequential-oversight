"""Summarize results CSVs into Table 1 (markdown) and Figure (learning curves)."""

import sys, csv, collections
import numpy as np
from scipy import stats

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
import env

rows = [r for f in sys.argv[2:] for r in csv.DictReader(open(f))]
outdir = sys.argv[1]
N_MAIN = 2000
METHODS = ["Greedy", "Direct FQI", "BSO", "BSO (no monotonicity)"]
R = collections.defaultdict(dict)  # (regime, method, N) -> {seed: regret}
for r in rows:
    R[(r["regime"], r["method"], int(r["N"]))][int(r["seed"])] = float(r["regret"])


def ci(x):
    x = np.asarray(x) * 100
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, h


lines = [
    "| Regime | Greedy (exact Q0) | Greedy | Direct FQI | BSO | BSO (no monotonicity) | BSO − FQI (paired) |",
    "|---|---|---|---|---|---|---|",
]
for g in env.REGIMES:
    if (g, "BSO", N_MAIN) not in R:
        continue
    cells = []
    m, h = ci(list(R[(g, "Greedy (exact Q0)", 0)].values()))
    cells.append(f"{m:.1f} ± {h:.1f}")
    for meth in METHODS:
        m, h = ci(list(R[(g, meth, N_MAIN)].values()))
        cells.append(f"{m:.1f} ± {h:.1f}")
    s = sorted(R[(g, "BSO", N_MAIN)])
    diff = [R[(g, "BSO", N_MAIN)][k] - R[(g, "Direct FQI", N_MAIN)][k] for k in s]
    m, h = ci(diff)
    p = stats.ttest_1samp(diff, 0).pvalue
    cells.append(f"{m:+.1f} ± {h:.1f} (p = {p:.2f})")
    lines.append(f"| {env.REGIMES[g]['label']} | " + " | ".join(cells) + " |")
open(f"{outdir}/table1.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# learning curves
Ns = sorted({int(r["N"]) for r in rows if int(r["N"]) > 0})
regs = [g for g in env.REGIMES if (g, "BSO", Ns[0]) in R]
if plt:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
colors = {
    "Greedy": "#888888",
    "Direct FQI": "#1f77b4",
    "BSO": "#d62728",
    "BSO (no monotonicity)": "#ff9896",
}
lc = [
    "| Regime | Method | " + " | ".join(f"N={n}" for n in Ns) + " |",
    "|---|---|" + "---|" * len(Ns),
]
for ax, g in zip(axes.ravel() if plt else [None] * len(regs), regs):
    for meth in METHODS:
        ms, hs = zip(*[ci(list(R[(g, meth, n)].values())) for n in Ns])
        if plt:
            ax.errorbar(
                Ns,
                ms,
                yerr=hs,
                label=meth,
                color=colors[meth],
                marker="o",
                ms=3,
                capsize=2,
            )
        lc.append(
            f"| {g} | {meth} | "
            + " | ".join(f"{m:.1f}±{h:.1f}" for m, h in zip(ms, hs))
            + " |"
        )
    if not plt:
        continue
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns], fontsize=7)
    ax.minorticks_off()
    ax.set_title(env.REGIMES[g]["label"], fontsize=9)
    ax.set_ylabel("regret (pp of success)")
    ax.set_ylim(bottom=0)
if plt:
    for ax in axes[1]:
        ax.set_xlabel("training episodes")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{outdir}/fig_learning_curves.png", dpi=150)
open(f"{outdir}/learning_curves.md", "w").write("\n".join(lc) + "\n")
