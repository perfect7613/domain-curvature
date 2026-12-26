# Noise strength by task

Rows set noise on lookup prompts and columns set noise on addition prompts. Each cell averages three fresh seeds and both assignments. The swap advantage is the donor answer rate after copying the quieter half minus the rate after copying the noisier half. A positive value favors the assigned half. All differences below use percentage points.

## Donor answer advantage for lookup

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | 11.969 | -3.550 | -13.601 | -27.797 |
| 0.8 | 56.767 | 42.225 | 27.040 | 18.266 |
| 1.2 | 86.789 | 81.324 | 67.283 | 43.499 |
| 1.6 | 99.868 | 99.342 | 77.479 | 43.346 |

## Donor answer advantage for held-out addition

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | 1.109 | 45.024 | 86.924 | 96.612 |
| 0.8 | -32.666 | -5.130 | 38.742 | 92.658 |
| 1.2 | -46.586 | -41.126 | -41.565 | 80.624 |
| 1.6 | -28.226 | -6.465 | -48.001 | -34.780 |

## Predictive Fisher share difference for lookup

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | 2.383 | -2.813 | -7.957 | -14.008 |
| 0.8 | 17.028 | 11.485 | 6.777 | -0.664 |
| 1.2 | 34.730 | 30.886 | 25.946 | 16.356 |
| 1.6 | 46.503 | 41.391 | 21.097 | 10.612 |

## Predictive Fisher share difference for held-out addition

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | -2.723 | 8.651 | 23.158 | 53.066 |
| 0.8 | -10.436 | -6.334 | 9.954 | 49.833 |
| 1.2 | -22.822 | -19.133 | -11.576 | 32.887 |
| 1.6 | -16.238 | -4.684 | -14.953 | -6.041 |

## Extra damage from removing the assigned half for lookup

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | 0.000 | -0.019 | -0.019 | -0.019 |
| 0.8 | 0.000 | 0.000 | 0.019 | 0.019 |
| 1.2 | 0.056 | 0.037 | 0.000 | 1.060 |
| 1.6 | 0.000 | 0.000 | 0.000 | 0.000 |

## Extra damage from removing the assigned half for held-out addition

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | -0.019 | 0.000 | 0.000 | 0.019 |
| 0.8 | -0.260 | -0.019 | 0.037 | 0.074 |
| 1.2 | -0.409 | -0.074 | 0.019 | 0.000 |
| 1.6 | 0.056 | 0.093 | -0.056 | -0.019 |

## Clean accuracy (%) for lookup

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | 100.000 | 100.000 | 100.000 | 100.000 |
| 0.8 | 100.000 | 100.000 | 100.000 | 100.000 |
| 1.2 | 100.000 | 100.000 | 100.000 | 100.000 |
| 1.6 | 100.000 | 100.000 | 100.000 | 100.000 |

## Clean accuracy (%) for held-out addition

| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---:|---:|---:|---:|
| 0.4 | 99.870 | 99.944 | 100.000 | 99.963 |
| 0.8 | 99.870 | 99.870 | 100.000 | 99.963 |
| 1.2 | 99.795 | 99.833 | 99.888 | 99.963 |
| 1.6 | 99.758 | 99.535 | 99.684 | 99.907 |

## Prespecified pair (0.8, 1.6)

The two assignment columns are already oriented so that a positive value favors the intended half. Both should be positive for the preferred coordinates to switch as predicted.

| Seed | Task | Original | Reversed | Paired | Fisher | Removal | Clean % |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | lookup | 11.910 | 23.146 | 17.528 | 1.416 | 0.000 | 100.000 |
| 4 | sum_test | 92.316 | 86.893 | 89.605 | 45.283 | -0.000 | 100.000 |
| 5 | lookup | 23.756 | 15.271 | 19.514 | -2.533 | 0.000 | 100.000 |
| 5 | sum_test | 97.514 | 91.525 | 94.520 | 53.719 | 0.112 | 100.000 |
| 6 | lookup | 13.867 | 21.646 | 17.756 | -0.876 | 0.056 | 100.000 |
| 6 | sum_test | 93.694 | 94.005 | 93.849 | 50.495 | 0.112 | 99.888 |

[Research questions](../H2H3.md) · [All cells](grid.csv) · [Seed-level effects](paired.csv) · [Physical A versus B, including uniform controls](physical.csv)
