# Budgeted Sequential Oversight

**When should an agent spend one of its last two opportunities to ask for help?**

An exploratory research project by Minnkyung Kim. Budgeted Sequential Oversight (BSO) learns two quantities separately — the value of acting with no further help and the additional value of keeping future interventions available.

**The estimator changes the conclusion.** In a six-step simulator, BSO beat direct tree-based fitted Q-iteration (FQI) by 1.31 percentage points with 250 training episodes and 0.16 points with 8,000. Direct ridge FQI scored higher on average at all six sample sizes in a post-hoc comparison. In a separate eight-step simulator, BSO fell short of the strongest direct baseline.

![BSO minus tree and ridge FQI across six training sizes, with paired 95% intervals](figures/learning_curves.svg)

The plot gives equal weight to six fixed environments. Bars show individual paired 95% t intervals over 16 seed bundles. [Explore the contrasts](results/03_mechanism_analysis/contrasts.csv) · [Study design](studies/03_mechanism_analysis/README.md)

## Four studies

| Study | Question | What we found |
|---|---|---|
| [01 · Initial simulations](studies/01_synthetic/) | Does accounting for future help improve decisions? | The initial advantage over greedy control persisted in a follow-up with explicit tie handling. |
| [02 · Strong baselines](studies/02_strong_baselines/) | Can BSO beat flexible direct estimators? | The development-selected RBF model led by 0.012788 utility units. The original superiority criterion failed. |
| [03 · Mechanisms](studies/03_mechanism_analysis/) | When does decomposition matter, and how do data and constraints interact? | Matched ridge fits agreed across 192 settings. Matched adaptive tree fits diverged. Excluding exhausted rows made the zero boundary important. |
| [04 · ALFWorld](studies/04_alfworld/) | Does the gain transfer to language agents? | BSO succeeded on 46.3% of evaluations versus 47.5% for FQI. The paired interval included zero. |

Studies 1 and 3 measure success. Study 2 subtracts an intervention cost. Study 4 uses household tasks and permits stopping. Scores across studies should be read separately.

[Mathematical framework and five research questions](docs/research.md) · [Evidence and limitations](docs/findings.md) · [Project history](CHANGELOG.md)

## Reproduce the evidence

From the repository root, check the archived files using Python 3.12+ and the standard library. This takes no API key, network access or GPU.

```sh
python3 scripts/verify_results.py
```

For training or analysis, use a separate environment for each dependency set. The original [Study 2 commands](studies/02_strong_baselines/README.md) and [5,400-row archive](reference/) remain at their original paths.

| Environment | Install with pip | Run from the root |
|---|---|---|
| Python 3.12 | `-r studies/01_synthetic/requirements.txt` | `sh scripts/reproduce_synthetic.sh` |
| Python 3.14 | `-r requirements.txt` | `sh scripts/reproduce_baselines.sh` |
| Python 3.12 | `-r studies/03_mechanism_analysis/requirements.txt` | `sh scripts/reproduce_mechanisms.sh` and `python -m unittest discover -s tests -v` |

The first and third scripts reanalyze archived observations by default. Append `full` to retrain. The second script replays the fixed ensemble sizes. Generated results go into fresh directories under `runs/`. Rebuild the overview plots with `python3 scripts/figures.py` and the original utility plot with `python plot.py` in the Study 2 environment.

ALFWorld is separate. [Aggregate results](results/04_alfworld/summary.txt) are available without model access. The live helper is disabled by default. No raw agent conversations, credentials or external datasets are distributed.

AI tools assisted with implementation, analysis and documentation.
