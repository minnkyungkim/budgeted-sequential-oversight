# How the experiment works

## A decision with two budgets

At each of eight steps the agent observes a state, the time and its remaining interventions. It can continue, spend one intervention or stop. Stopping ends the episode with zero additional reward. Success pays one unit at the last step. Earlier failure ends the task, and every intervention costs 0.02 regardless of the outcome.

The intervention limit applies on every trajectory. A separate CPU ceiling limits policy training. Faster fits can spend the time left on bootstrap ensemble members. The learners share the initial transition sample. Resampling never adds new observations.

## Simulation and evaluation

[The generator](approximation.py) creates 48 states with six real-valued descriptors. The initial state is uniform. Nearby descriptors imply more likely transitions, and failure risk increases in the second half. Assistance reduces the risk by a state-dependent fraction.

| Family | Assistance effect | Role |
|---|---|---|
| simple_help | Smooth function of one descriptor | Primary |
| complex_help | Nonlinear function of several descriptors | Primary |
| no_help | Zero | Diagnostic |

The primary training sample has 8 × 48 × 3 × 2 = 2,304 draws, including the deterministic stop action. The fitted policies use empirical transitions. Dynamic programming under the true transition law yields the exact expected utility of each fixed policy. Oracle regret is the difference between the optimal utility under the true law and the policy's utility.

## Why match the regression operator?

Let $b$ be the remaining budget, $c(a)$ the cost in intervention units and $V^0$ the value with zero budget. BSO learns a reference and the premium $F^b = V^b - V^0$. The reference includes the immediate action followed by a future with no assistance left. The premium models the additional value of the remaining opportunities.

For a fixed time, state design and feasible action, let $P$ be the empirical transition operator over nonterminal states, $r$ the immediate expected reward and $L$ a fixed linear map from regression targets to fitted predictions. With $k=b-c(a)$, the shared smoother obeys

$$
L(r + P V^0) + L(P(V^k - V^0)) = L(r + P V^k).
$$

This follows from linearity in the targets, even when the features are nonlinear in the state. The same terminal values and action masks then give matching backups by backward induction. The main BSO model uses different feature maps and a restricted premium. The identity applies to the matched diagnostic.

[The diagnostic](kernel_decomposition_check.py) compares a single direct fit to its decomposed counterpart for 3 families × 20 seeds × 3 sample sizes. It compares every feasible Q-value and the entire action table, with the same tie rule. The largest observed absolute difference was 1.33 × 10⁻¹⁵. All policies agreed. These 180 checks reuse the held-out instances.

## Controls and uncertainty

- **Selection.** Seeds 20–24 select hyperparameters separately for each sample size by mean single-fit utility at budget two across all three families. Each tunable method has nine settings. Tabular FQI has one. See [development scores](reference/development.json) and [frozen choices](reference/selection.json).
- **Timing.** CPU limits are 20 and 60 ms. Feature construction, bootstrap, fitting, averaging and policy extraction count toward training. Common data generation, selection and final evaluation are timed separately or excluded. The [training log](reference/training.jsonl) contains 1,800 fits. Each ensemble is evaluated at budgets 0, 2 and 8.
- **Pairing.** For each test seed from 100 through 119, average the two primary family scores before taking differences. The effective sample size is 20. The 5,400 evaluation rows include repeated measurements.
- **Inference.** The plot shows percentile intervals from 20,000 paired bootstrap resamples. The analysis enumerates all sign flips of paired differences and applies Holm adjustment across four two-sided tests. The test assumes sign symmetry under the null. Intervals are descriptive and unadjusted.
- **Interpretation.** Results are conditional on these generators. A stronger direct estimator changed the ranking. The post-hoc diagnostic isolates one mechanism but cannot establish which design choice accounts for every observed difference.

## Code and data map

| File | Purpose |
|---|---|
| [pilot.py](pilot.py) | Rewards, tie handling and independent dynamic programming solver |
| [strong_controls.py](strong_controls.py) | Five estimators, selection, training and replay |
| [test_strong_controls.py](test_strong_controls.py) | Solver, sampling, budget masks and repeatability tests |
| [reference/manifest.json](reference/manifest.json) | Original environment and checksums of archived input files |
| [reference/summary.json](reference/summary.json) | Recomputed contrasts, compute diagnostics and subgroup means |
| [verify.py](verify.py) | Reference file integrity and replay comparison |

Original code hashes in the manifest predate the public cleanup. The large policy arrays can be regenerated by replay. The CSV retains the original line endings for checksum verification.
