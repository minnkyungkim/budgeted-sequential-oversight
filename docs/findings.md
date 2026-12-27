# What the evidence supports

## Timing and estimator choice

In the [initial six-step experiment](../studies/01_synthetic/), BSO led tree FQI by 1.54 percentage points at 250 training trajectories. A fixed fitted FQI model in a stress test later varied by as much as 4.33 points across parallel predictions. This maximum describes one sensitive setting. It cannot be subtracted from earlier results. The follow-up used single-worker prediction and required an advantage above 1e−10.

In the [eight-step experiment](../studies/02_strong_baselines/), BSO minus the development-selected RBF control was −0.012788 utility units [−0.014362, −0.011150]. This is a different score and simulator. Matched kernel policies agreed in 180 settings. The separate matched ridge check found zero policy disagreements across 192 settings with maximum Q difference 1.80e−12. Tree splits changed at least one grid action in every setting. Some grid states are unreachable.

## Sample size

[Paired estimates](../results/03_mechanism_analysis/contrasts.csv) use six fixed regimes and 16 seed bundles. The mean BSO advantage over tree FQI declined from 1.314 to 0.155 points. The paired decline was 1.159 [0.725, 1.593]. The 90% late-opportunity regime contributed about 62% of that decline. In the complementary regime the advantage grew by 0.311 points. Direct ridge led on average at each size in an exploratory follow-up.

At N=250, mean training CPU time was 0.183 s for BSO, 0.075 s for 50-tree FQI and 0.133 s for 92-tree FQI. Matching approximate tree counts left a 1.276-point advantage over the 92-tree fit. Compute time still differed.

## Why a large removal effect can coexist with a small total gain

At N=250, full BSO beat unconstrained BSO by 0.275 points [−0.032, 0.582]. Removing the zero boundary alone reduced performance by 4.846 points. Filtering exhausted rows alone reduced it by 4.975 points relative to the unconstrained fit. A learner that never sees exhausted rows may extrapolate positive future value after spending its last unit. This is a plausible explanation. The experiment did not directly trace that error pathway.

At N=2,000 the corresponding estimates were +0.043, −6.963 and −7.642 points. Clipping had zero observed effect in these fits. Tree leaf averaging preserves nonnegative targets. The full comparison sampled ten switch settings, so it cannot identify every higher-order interaction.

## External validity

The [ALFWorld results](../results/04_alfworld/summary.txt) do not establish an advantage over direct FQI or periodic help. STOP is available to some policies and absent from others. Comparing success only among episodes that continued introduces selection. A prospective comparison with a common action menu and fresh evaluations remains open. No inference here establishes real-world safety or human oversight quality.
