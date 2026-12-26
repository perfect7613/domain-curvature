# Uncertainty across training seeds

These descriptive 95% t intervals use three paired seed estimates (2 degrees of freedom). They assume independent seeds and approximately normal seed effects, assumptions we cannot check reliably with three observations. They exclude uncertainty from choosing the split, task, architecture or evaluation method. Intervals are pointwise and do not correct for searching the grid.

The first four rows for each task use the prespecified 0.8 lookup and 1.6 addition condition. Positive effects favor the assigned half. The uniform control has no assigned half and reports physical A minus B. Diagonal change compares (1.6,1.6) against (0.8,0.8). Loss uses nats. Other measures use percentage points.

| Task | Measure | Seed 4 | Seed 5 | Seed 6 | Mean | 95% interval |
|---|---|---:|---:|---:|---:|---|
| lookup | swap | +17.528 | +19.514 | +17.756 | +18.266 | [+15.567, +20.965] |
| lookup | removal | +0.000 | +0.000 | +0.056 | +0.019 | [-0.061, +0.099] |
| lookup | fisher | +1.416 | -2.533 | -0.876 | -0.664 | [-5.590, +4.262] |
| lookup | loss | +0.00068 | +0.00013 | +0.00046 | +0.00042 | [-0.00027, +0.00111] |
| sum_test | swap | +89.605 | +94.520 | +93.849 | +92.658 | [+86.037, +99.279] |
| sum_test | removal | +0.000 | +0.112 | +0.112 | +0.074 | [-0.086, +0.234] |
| sum_test | fisher | +45.283 | +53.719 | +50.495 | +49.833 | [+39.257, +60.408] |
| sum_test | loss | +0.01844 | +0.04408 | +0.01307 | +0.02520 | [-0.01597, +0.06637] |
| lookup | uniform_A_minus_B_swap | -9.326 | +0.226 | -2.931 | -4.010 | [-16.100, +8.079] |
| lookup | uniform_A_minus_B_removal | +0.000 | +0.000 | +0.000 | +0.000 | [+0.000, +0.000] |
| lookup | uniform_A_minus_B_fisher | -0.631 | -1.644 | -0.493 | -0.923 | [-2.485, +0.640] |
| lookup | clean_minus_uniform | +0.000 | +0.000 | +0.000 | +0.000 | [+0.000, +0.000] |
| lookup | diagonal_change | +26.011 | +3.733 | -26.381 | +1.121 | [-64.196, +66.438] |
| sum_test | uniform_A_minus_B_swap | -7.232 | -9.944 | -7.805 | -8.327 | [-11.877, -4.777] |
| sum_test | uniform_A_minus_B_removal | +0.000 | -0.223 | +0.000 | -0.074 | [-0.395, +0.246] |
| sum_test | uniform_A_minus_B_fisher | -0.666 | +1.023 | +0.238 | +0.198 | [-1.901, +2.298] |
| sum_test | clean_minus_uniform | +0.000 | +0.000 | +0.112 | +0.037 | [-0.123, +0.197] |
| sum_test | diagonal_change | -60.449 | -33.574 | +5.073 | -29.650 | [-111.469, +52.169] |
