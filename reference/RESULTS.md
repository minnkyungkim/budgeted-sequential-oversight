# Strong control results

Synthetic advantage gate: FAIL. Development-selected comparator: direct_kernel.

Primary: B=2, two samples per cell, 0.06 CPU-second ceiling, 20 held-out seed bundles, mean across the two help families. Positive gain favors BSO.

| Comparator | BSO utility | Baseline utility | Gain | Descriptive 95% interval | Regret reduction | Holm p | Cap valid |
|---|---:|---:|---:|---|---:|---:|---|
| direct_linear | 0.326109 | 0.318477 | 0.007631 | [0.006178, 0.009054] | 15.9% | 7.62939e-06 | True |
| direct_budgetwise | 0.326109 | 0.327323 | -0.001214 | [-0.002035, -0.000426] | -3.1% | 0.0093689 | True |
| direct_kernel | 0.326109 | 0.338897 | -0.012788 | [-0.014362, -0.011150] | -46.2% | 7.62939e-06 | True |
| tabular | 0.326109 | 0.310799 | 0.015310 | [0.013806, 0.016897] | 27.4% | 7.62939e-06 | True |

## Actual training compute

Equal ceilings, not padded identical durations. Feature construction, bootstrap, all reference and value fitting, aggregation and policy extraction are charged. Common initial data generation and final evaluation are excluded.

| Method | CPU cap | Mean CPU | Maximum CPU | Mean members | Cap violations |
|---|---:|---:|---:|---:|---:|
| bso | 0.020 | 0.018477 | 0.018949 | 31.5 | 0 |
| bso | 0.060 | 0.058398 | 0.058976 | 99.1 | 0 |
| direct_linear | 0.020 | 0.018446 | 0.019002 | 31.9 | 0 |
| direct_linear | 0.060 | 0.058405 | 0.058975 | 100.5 | 0 |
| direct_budgetwise | 0.020 | 0.018671 | 0.019149 | 41.5 | 0 |
| direct_budgetwise | 0.060 | 0.058632 | 0.059129 | 130.2 | 0 |
| direct_kernel | 0.020 | 0.018659 | 0.019110 | 39.3 | 0 |
| direct_kernel | 0.060 | 0.058591 | 0.059139 | 122.8 | 0 |
| tabular | 0.020 | 0.018818 | 0.019271 | 53.7 | 0 |
| tabular | 0.060 | 0.058815 | 0.059267 | 166.6 | 0 |

## Diagnostic results at B equal to 2 and 0.06 CPU seconds

| Family | Samples per cell | Method | Utility | Oracle regret |
|---|---:|---|---:|---:|
| complex_help | 2 | bso | 0.322888 | 0.041710 |
| complex_help | 2 | direct_budgetwise | 0.323906 | 0.040692 |
| complex_help | 2 | direct_kernel | 0.335856 | 0.028742 |
| complex_help | 2 | direct_linear | 0.315700 | 0.048898 |
| complex_help | 2 | tabular | 0.309435 | 0.055164 |
| complex_help | 8 | bso | 0.337560 | 0.027039 |
| complex_help | 8 | direct_budgetwise | 0.341674 | 0.022924 |
| complex_help | 8 | direct_kernel | 0.344519 | 0.020079 |
| complex_help | 8 | direct_linear | 0.326873 | 0.037725 |
| complex_help | 8 | tabular | 0.329573 | 0.035025 |
| complex_help | 32 | bso | 0.343052 | 0.021547 |
| complex_help | 32 | direct_budgetwise | 0.351150 | 0.013448 |
| complex_help | 32 | direct_kernel | 0.349287 | 0.015312 |
| complex_help | 32 | direct_linear | 0.343838 | 0.020761 |
| complex_help | 32 | tabular | 0.347013 | 0.017585 |
| no_help | 2 | bso | 0.268016 | 0.017684 |
| no_help | 2 | direct_budgetwise | 0.269529 | 0.016172 |
| no_help | 2 | direct_kernel | 0.272515 | 0.013185 |
| no_help | 2 | direct_linear | 0.266412 | 0.019289 |
| no_help | 2 | tabular | 0.265244 | 0.020457 |
| no_help | 8 | bso | 0.272993 | 0.012708 |
| no_help | 8 | direct_budgetwise | 0.273083 | 0.012618 |
| no_help | 8 | direct_kernel | 0.276350 | 0.009351 |
| no_help | 8 | direct_linear | 0.272630 | 0.013070 |
| no_help | 8 | tabular | 0.267707 | 0.017994 |
| no_help | 32 | bso | 0.278711 | 0.006990 |
| no_help | 32 | direct_budgetwise | 0.276743 | 0.008957 |
| no_help | 32 | direct_kernel | 0.281962 | 0.003739 |
| no_help | 32 | direct_linear | 0.280350 | 0.005351 |
| no_help | 32 | tabular | 0.270944 | 0.014757 |
| simple_help | 2 | bso | 0.329329 | 0.039286 |
| simple_help | 2 | direct_budgetwise | 0.330739 | 0.037876 |
| simple_help | 2 | direct_kernel | 0.341938 | 0.026677 |
| simple_help | 2 | direct_linear | 0.321255 | 0.047360 |
| simple_help | 2 | tabular | 0.312163 | 0.056452 |
| simple_help | 8 | bso | 0.341525 | 0.027090 |
| simple_help | 8 | direct_budgetwise | 0.347738 | 0.020877 |
| simple_help | 8 | direct_kernel | 0.351825 | 0.016790 |
| simple_help | 8 | direct_linear | 0.330137 | 0.038478 |
| simple_help | 8 | tabular | 0.331558 | 0.037057 |
| simple_help | 32 | bso | 0.348823 | 0.019792 |
| simple_help | 32 | direct_budgetwise | 0.356485 | 0.012130 |
| simple_help | 32 | direct_kernel | 0.357350 | 0.011265 |
| simple_help | 32 | direct_linear | 0.348922 | 0.019693 |
| simple_help | 32 | tabular | 0.351090 | 0.017525 |

These results describe a synthetic finite-state simulator. No test rows were removed for timing or adverse outcomes.
