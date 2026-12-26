# Results

All percentages are unweighted means over three training seeds. Each evaluation samples 896 prompts without replacement per task, paired across conditions for each seed. A and B refer to coordinates, even in the reversed condition.

## lookup

| Condition | Clean % | Remove A % | Remove B % | Patch A % | Patch B % | Fisher share A % |
|---|---:|---:|---:|---:|---:|---:|
| plain | 100.00 | 100.00 | 100.00 | 47.07 | 44.87 | 49.37 |
| uniform | 100.00 | 100.00 | 100.00 | 50.68 | 46.48 | 49.13 |
| shuffle | 100.00 | 100.00 | 100.00 | 52.10 | 45.88 | 50.18 |
| oracle | 100.00 | 100.00 | 100.00 | 70.14 | 26.41 | 55.86 |
| reverse | 100.00 | 100.00 | 100.00 | 26.63 | 69.02 | 44.63 |
| router | 100.00 | 100.00 | 100.00 | 69.20 | 27.35 | 55.61 |

## sum_train

| Condition | Clean % | Remove A % | Remove B % | Patch A % | Patch B % | Fisher share A % |
|---|---:|---:|---:|---:|---:|---:|
| plain | 100.00 | 100.00 | 99.96 | 38.07 | 42.30 | 50.04 |
| uniform | 100.00 | 100.00 | 100.00 | 45.53 | 46.24 | 49.30 |
| shuffle | 100.00 | 100.00 | 100.00 | 45.53 | 45.35 | 47.55 |
| oracle | 100.00 | 100.00 | 100.00 | 47.45 | 42.35 | 52.26 |
| reverse | 100.00 | 99.96 | 100.00 | 41.66 | 48.76 | 46.57 |
| router | 100.00 | 99.93 | 100.00 | 40.50 | 47.71 | 50.73 |

## sum_test

| Condition | Clean % | Remove A % | Remove B % | Patch A % | Patch B % | Fisher share A % |
|---|---:|---:|---:|---:|---:|---:|
| plain | 99.85 | 99.89 | 99.85 | 36.43 | 42.69 | 48.29 |
| uniform | 99.85 | 99.85 | 99.85 | 44.27 | 47.15 | 47.53 |
| shuffle | 99.93 | 100.00 | 99.93 | 46.07 | 46.63 | 49.06 |
| oracle | 99.96 | 99.96 | 99.89 | 46.99 | 42.87 | 51.20 |
| reverse | 99.93 | 99.89 | 99.81 | 41.23 | 50.54 | 44.78 |
| router | 99.93 | 99.81 | 99.93 | 40.88 | 47.20 | 48.70 |

## Paired assignment effects

In percentage points. Positive means greater causal dependence on the assigned half. Each task effect is half the difference between the A-minus-B damage (or patch success) in the two assignments, sign flipped for sums. The primary score averages the lookup and unseen sum ablation columns.

| Seed | Lookup ablation | Unseen sum ablation | Primary score | Seen sum ablation | Lookup patch | Unseen sum patch |
|---|---:|---:|---:|---:|---:|---:|
| 1 | +0.000 | +0.112 | +0.056 | +0.056 | +40.832 | -2.250 |
| 2 | +0.000 | -0.112 | -0.056 | -0.000 | +45.824 | -8.730 |
| 3 | +0.000 | -0.000 | +0.000 | -0.000 | +42.536 | -9.157 |
| Mean | +0.000 | +0.000 | +0.000 | +0.019 | +43.064 | -6.713 |

Raw signed A-preference contrasts are in reversal.csv. See per_task.csv for exact rates, patch denominators, routing and variance. Patch success is conditional on both original predictions being correct and the two answers differing. Clean inference bypasses the router.
