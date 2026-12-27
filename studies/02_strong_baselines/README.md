# Study 2 · Strong baselines

**When should an agent spend one of its last two opportunities to ask for help?**

An exploratory simulation study by Minnkyung Kim. An agent makes up to eight decisions. Assistance can prevent a failure now, but using it leaves fewer opportunities to intervene later. This study asks whether learning the value of the remaining budget separately improves those decisions when training data are scarce.

**Main finding.** The proposed decomposition (BSO) improved mean utility over a direct model with a linear budget term. Two more flexible direct models did better. In a follow-up check, matching the regression operator gave identical policies across all 180 settings. This limits what the initial gain tells us about decomposition itself.

![Paired utility differences. BSO trails the kernel and budgetwise models and leads the linear-budget and tabular models.](../../contrasts.svg)

## What changed the conclusion?

The primary experiment uses two interventions, two transition samples per time–state–action cell and a training ceiling of 60 ms of CPU time per ensemble. Higher utility is better. The score is the probability of completing the task minus 0.02 per expected intervention.

| Policy estimator | Mean utility | How it represents the budget |
|:--|--:|:--|
| RBF kernel fitted Q-iteration (FQI) | 0.338897 | Separate estimates for each budget using radial basis features |
| Budgetwise FQI | 0.327323 | Separate estimates for each budget using random features |
| **BSO** | **0.326109** | A no-help reference plus a learned value for future interventions |
| Linear-budget FQI | 0.318477 | A joint fit with a linear term for remaining budget |
| Tabular FQI | 0.310799 | A separate value for each state, time, budget and action |

The RBF model was selected on development data before testing. Across 20 paired held-out seeds, BSO trailed it by 0.012788 utility units. The descriptive 95% paired bootstrap interval for BSO minus RBF was [−0.014362, −0.011150]. The original criterion for a BSO advantage was **not met**. The word “FAIL” in the [results table](../../reference/RESULTS.md) refers to this scientific criterion.

[Study design and derivation](../../METHODS.md) · [Experiment settings](../../configs/strong_controls.json) · [Per-run data](../../reference/metrics.csv) · [Statistical analysis](../../analyze_strong_controls.py)

## Reproduce the study

Run from the repository root. The reference environment used Python 3.14.3 and NumPy 2.5.2 on Apple silicon. The experiment generates all transitions locally. No GPU, API key, external dataset or model download is needed.

### Quick check

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python verify.py
python kernel_decomposition_check.py
python strong_controls.py --smoke --out runs/smoke
```

Expect an integrity check, 180 matching policy comparisons and 45 smoke-test rows. The smoke test exercises the pipeline with a single test seed. Use a fresh output folder each time you run the training script.

### Replay the archived experiment

```bash
python strong_controls.py --replay reference --out runs/replay
python verify.py runs/replay
```

Replay fixes the original hyperparameters and ensemble sizes. The verifier checks 5,400 rows against the reference, including utility, success, failure, stops, interventions, oracle utility, regret and member count. Absolute tolerance is 1e-10. Numerical libraries can affect results near ties. Replay does not retest timing eligibility.

### Run a new timed experiment

```bash
python strong_controls.py --out runs/timed
python analyze_strong_controls.py runs/timed
```

This reruns development selection, trains under both CPU limits and writes `runs/timed/RESULTS.md`. Check the cap violations before interpreting differences. Member counts and results depend on the machine. Each full run also writes a compressed archive of policies and Q-values. Local outputs under `runs/` are ignored by Git.

To regenerate the original summary and figure from the archived metrics, run `python analyze_strong_controls.py reference` followed by `python plot.py`.

## Scope and provenance

The study uses a finite synthetic simulator with known transitions for evaluation. It measures no human decisions, live LLM behavior or real-world safety outcomes. The matched-kernel check reuses the test environments and is exploratory.

The original release isolates the baseline comparison from a larger research workspace. The archived metrics and training logs come from the original experiment. The public code removes unused experiments and adds replay checks. AI tools assisted with implementation, analysis and documentation.
