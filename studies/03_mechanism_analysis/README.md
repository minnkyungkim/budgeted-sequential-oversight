# 03 · Why does the estimator matter?

[Protocol](protocol.md) · [Raw and derived CSVs](../../results/03_mechanism_analysis/) · [Interpretation](../../docs/findings.md)

Run `sh scripts/reproduce_mechanisms.sh` at the root to rebuild the paired analyses. Append `full` for fresh training with up to nine worker processes. Each forest runs serially during the controlled comparisons. The simulator and original estimators are shared with Study 1.

| Experiment | Implementation | Evidence |
|---|---|---|
| Numerical stability | [stability.py](stability.py) | Three historical seeds, two fixed models each, parallel and serial predictions at four tolerances |
| Matched approximation | [common.py, stage 2](common.py) | Same features, rows, seeds and estimator family for direct and decomposed fits at N=250 and 2,000 |
| Data efficiency | [common.py, stage 3](common.py) | Reuse stage 2 and add four training sizes. [extra.py](extra.py) extends the direct ridge comparison post hoc. |
| Structural ablation | [ablate.py](ablate.py) | Ten of sixteen combinations including both endpoints, each isolated switch and each leave-one-out fit |

![Matched splits versus direct fits](../../figures/matched_approximation.svg)
![Conditional and isolated switch effects](../../figures/structural_ablation.svg)

## Reading the files

The raw files are stability, stage2, stage3, extra and stage4. In the training files success, oracle and regret are probabilities. Only the two matched split methods record meaningful Q gaps and action disagreements. The evaluation grid includes unreachable states. Greedy reuses the BSO reference. CPU seconds exclude evaluation and the models differ in training cost.

[analyze.py](analyze.py) checks completeness, oracle bounds and ablation endpoints. In means.csv success is a percentage. In contrasts.csv differences are percentage points. Positive means the first method wins. For removal the contrast is full minus leave-one-out. For single it is isolated switch minus unconstrained. Z fixes exhausted premiums at zero, P clips negative values, M takes the cumulative maximum across budgets in target construction and R excludes exhausted rows from premium fitting.

Within each regime and seed the training trajectories are nested prefixes. Evaluation uses 500 independent task draws shared across methods and sizes. The unit for paired inference is a seed bundle. Each mean gives equal weight to six fixed regimes. The primary contrast subtracts the N=8,000 BSO advantage over tree FQI from its N=250 advantage. Intervals are unadjusted 95% paired t intervals. Holm correction separates mean and regime-specific tests within each contrast family. The study is exploratory.
