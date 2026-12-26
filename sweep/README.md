# Grouped addition and partial activation swaps

Each row averages three paired seeds. The final five swap columns show how often the donor answer won in the quieter half minus the noisier half, in percentage points. Positive numbers favor the assigned half. Last uses a full swap at the final prompt position only.

| Task | Noise | Clean % | Removal damage (pp) | All 25% | All 50% | All 75% | All 100% | Last |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lookup | 0.4 | 100.000 | 0.000 | 0.000 | 0.000 | 2.851 | 10.371 | 9.958 |
| lookup | 0.8 | 100.000 | 0.000 | 0.000 | 0.019 | 9.547 | 43.024 | 40.250 |
| lookup | 1.6 | 100.000 | 0.000 | 0.000 | 0.000 | -0.729 | -7.554 | -8.379 |
| sum_test | 0.4 | 99.795 | 0.037 | 0.000 | -0.019 | -0.057 | 1.063 | 0.020 |
| sum_test | 0.8 | 99.833 | -0.037 | 0.000 | 0.019 | -0.741 | -3.247 | -2.145 |
| sum_test | 1.6 | 99.312 | 0.186 | 0.000 | 0.096 | 2.854 | 26.096 | 25.043 |
| sum_train | 0.4 | 100.000 | 0.000 | 0.000 | 0.000 | 0.151 | 2.690 | 0.376 |
| sum_train | 0.8 | 100.000 | 0.000 | 0.000 | 0.000 | -0.281 | -3.736 | -2.407 |
| sum_train | 1.6 | 100.000 | 0.000 | 0.000 | 0.000 | 1.943 | 32.462 | 31.713 |

## Change from 0.4 to 1.6 at full strength across all positions

| Task | Seed 1 | Seed 2 | Seed 3 | Mean change (pp) |
|---|---:|---:|---:|---:|
| lookup | -5.343 | -10.327 | -38.103 | -17.925 |
| sum_test | +11.046 | +22.989 | +41.064 | +25.033 |
| sum_train | +12.514 | +29.359 | +47.443 | +29.772 |

## Confidence and removal

The log probability columns measure the difference between patching the quieter and noisier halves. A negative recipient value means the original answer lost more confidence when swapping the quieter half. Removal loss is the extra cross-entropy from replacing the quieter half with its mean compared with replacing the noisier one. All values are in nats.

| Task | Noise | Donor log probability | Recipient log probability | Removal loss |
|---|---:|---:|---:|---:|
| lookup | 0.4 | +0.66569 | -0.65298 | +0.00044 |
| lookup | 0.8 | +3.03414 | -3.07418 | +0.00023 |
| lookup | 1.6 | -0.54451 | +0.54069 | -0.00008 |
| sum_test | 0.4 | +0.09922 | -0.12329 | -0.00148 |
| sum_test | 0.8 | -0.21072 | +0.22284 | -0.00249 |
| sum_test | 1.6 | +1.78330 | -1.77058 | +0.00819 |
| sum_train | 0.4 | +0.17334 | -0.15601 | -0.00007 |
| sum_train | 0.8 | -0.23219 | +0.19238 | -0.00004 |
| sum_train | 1.6 | +1.92036 | -1.88576 | +0.00096 |

## Clean accuracy without noise

* lookup scored 100.000%.
* sum_test scored 99.777%.
* sum_train scored 100.000%.

[Protocol](../SWEEP.md) · [All swaps](interventions.csv) · [Accuracy and loss](accuracy.csv) · [Seed contrasts](paired.csv)
