# What changes when help is scarce?

![Two calls remaining in the six-step simulator](../figures/overview.svg)

## Five research questions

1. **Timing.** Does learning what future help is worth improve on acting greedily? [Initial simulations](../studies/01_synthetic/)
2. **Baselines.** Does the gain survive flexible direct estimators under a CPU ceiling? [Baseline design](../METHODS.md)
3. **Approximation.** If two fits use identical rows and features, does splitting the targets change actions? [Matched comparisons](../studies/03_mechanism_analysis/)
4. **Data and structure.** How do sample size, zero boundaries and filtering interact? [Follow-up protocol](../studies/03_mechanism_analysis/protocol.md)
5. **Transfer.** Is the difference measurable for a language agent with an option to stop? [Household tasks](../studies/04_alfworld/)

## A six-step example

At time t, state x and budget b, choose a feasible action a with cost c(a) at most b. A help request costs one unit. Continue costs zero. After taking the action, the remaining budget is b′ = b − c(a). Only the final on-track state pays one unit of reward.

Let Q⁰ denote the value of taking the current action and then continuing without further help. This reference can include a request **now**. The reference continuation value V⁰ always chooses continue. Under the budget-independent transition assumption, write

$$
Q_t(x,b,a)=Q^0_t(x,a)+K_t(x,b,a)
$$

$$
K_t(x,b,a)=\mathbb{E}[V_{t+1}(X',b')-V^0_{t+1}(X')\mid x,b,a].
$$

With no remaining budget, K is zero. Unused opportunities can be ignored, so additional budget cannot reduce optimal value under this assumption. The budget-dependent helper regime intentionally violates the shared-transition assumption. The budget-free reference is then misspecified. Study 2 has its [own reward and stopping rules](../METHODS.md).

## Why matched fits can agree

For fixed training inputs, let A take a target vector to predictions at fixed evaluation inputs. If A is linear in the targets, then

$$
A(y_0+y_K)=A(y_0)+A(y_K).
$$

When direct and split backups agree at the next time step and the two targets sum to the direct target, this identity propagates equality backward from the terminal step. A common tie rule yields the same actions in exact arithmetic. Fixed-design ridge is one example. Extra Trees chooses splits using the targets. The identity need not hold there. Filtering rows, changing inputs or applying projections can also break the argument.

The matched variants isolate this identity. Full BSO drops the budget from the reference features and adds structural rules. Its behavior is a separate empirical question.
