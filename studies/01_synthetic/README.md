# 01 · Initial simulations

An agent starts on track. During six decisions it can derail, spend a unit of help to recover, or continue for free. The evaluation budget is two. A rare strong opportunity can arrive late. The six regimes change its probability, the number of steps needed for recovery or the effectiveness of help. See [the simulator](env.py).

| Training episodes | Learned greedy | Direct tree FQI | BSO |
|---:|---:|---:|---:|
| 250 | 40.283% | 44.111% | 45.654% |
| 2,000 | 40.014% | 47.873% | 48.086% |
| 8,000 | 39.773% | 48.568% | 48.664% |

These are historical mean success rates across six regimes and ten seeds. The [archived tables](../../results/01_synthetic/) instead report regret in percentage points relative to exact dynamic programming. Lower regret is better. The original label “BSO (no monotonicity)” disables all four switches together. Study 3 isolates them. Printed p-values are rounded.

**Reproducibility caveat.** The historical code uses parallel tree evaluation and a strict greater-than comparison. Near ties can change actions across runs. Use [Study 3](../03_mechanism_analysis/) for the controlled follow-up. Do not pool the seed sets.

Run `sh scripts/reproduce_synthetic.sh` at the root to rebuild the tables from a.csv and b.csv, or append `full` to regenerate observations. Matplotlib adds a PNG when installed.
