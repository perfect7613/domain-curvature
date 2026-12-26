# Stage 2: confirmation, controls, curvature and necessity

Every value is a paired effect in percentage points, averaged over seeds, with a 95% t interval over seeds. Positive means the half assigned to that task wins (swap), is more needed (removal), or holds a larger share of predictive Fisher sensitivity or of the activation-loss Hessian trace. "Both flip" counts seeds where, for both tasks, the swap preference pointed to the assigned half in the original and in the reversed model.

| Group | Noise (lookup/addition) | Seeds | Both flip | Task | Clean % | Swap | Removal | Fisher | Hessian |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| confirm | 0.8/1.2 | 5 | 5 | lookup | 100.00 | +25.1 [+22.0, +28.2] | +0.0 [+0.0, +0.0] | +6.6 [+3.8, +9.5] | +2.4 [+1.0, +3.8] |
| confirm | 0.8/1.2 | 5 | 5 | sum_test | 100.00 | +40.4 [+19.3, +61.5] | +0.1 [-0.1, +0.3] | +8.0 [-1.7, +17.6] | +2.2 [-1.2, +5.5] |
| confirm | 0.8/1.6 | 5 | 5 | lookup | 100.00 | +14.4 [+13.8, +15.0] | +0.0 [+0.0, +0.0] | -0.8 [-2.4, +0.8] | +1.4 [+1.1, +1.8] |
| confirm | 0.8/1.6 | 5 | 5 | sum_test | 100.00 | +91.7 [+87.4, +96.0] | +0.1 [-0.1, +0.3] | +47.9 [+41.6, +54.3] | +11.4 [+6.5, +16.2] |
| confirm | 1.2/1.6 | 5 | 5 | lookup | 99.98 | +34.8 [+26.0, +43.6] | +0.8 [-0.0, +1.5] | +20.9 [+15.4, +26.4] | +2.3 [-20.0, +24.7] |
| confirm | 1.2/1.6 | 5 | 5 | sum_test | 100.00 | +80.2 [+68.4, +92.0] | +0.0 [-0.2, +0.2] | +32.2 [+19.4, +45.0] | +10.6 [+6.7, +14.5] |
| long | 1.2/1.6 | 3 | 3 | lookup | 100.00 | +62.5 [+51.5, +73.6] | +11.7 [-28.4, +51.8] | +15.0 [-19.4, +49.4] | +1.8 [-22.2, +25.9] |
| long | 1.2/1.6 | 3 | 3 | sum_test | 100.00 | +76.0 [+69.2, +82.7] | +0.0 [+0.0, +0.0] | +35.5 [+24.9, +46.1] | +12.3 [+2.8, +21.8] |
| multilayer | 1.2/1.6 | 3 | 0 | lookup | 12.96 | +0.5 [-25.9, +26.9] | -1.0 [-5.3, +3.3] | -1.6 [-6.8, +3.5] | -1.4 [-3.6, +0.8] |
| multilayer | 1.2/1.6 | 3 | 0 | sum_test | 5.24 | +9.4 [-9.4, +28.1] | -0.5 [-3.6, +2.6] | +7.7 [+7.3, +8.2] | +39.3 [-92.5, +171.0] |
| narrow | 1.2/1.6 | 3 | 0 | lookup | 100.00 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -19.3 [-32.7, -5.8] | -8.6 [-20.1, +2.9] |
| narrow | 1.2/1.6 | 3 | 0 | sum_test | 99.48 | +0.0 [-0.1, +0.2] | +0.1 [-0.3, +0.5] | +28.8 [+16.3, +41.4] | +19.4 [-28.6, +67.4] |
| narrow_multilayer | 1.2/1.6 | 3 | 0 | lookup | 6.51 | -4.2 [-22.1, +13.8] | +0.1 [-0.3, +0.4] | -1.7 [-4.7, +1.3] | -0.5 [-1.0, +0.0] |
| narrow_multilayer | 1.2/1.6 | 3 | 0 | sum_test | 4.98 | +0.0 [+0.0, +0.0] | -0.1 [-1.6, +1.4] | +5.2 [+3.2, +7.3] | +1.7 [-0.4, +3.7] |
| rotated | 1.2/1.6 | 5 | 5 | lookup | 100.00 | +19.0 [+14.2, +23.9] | +0.4 [-0.2, +1.0] | +4.2 [-5.6, +14.1] | +6.3 [-6.5, +19.0] |
| rotated | 1.2/1.6 | 5 | 5 | sum_test | 100.00 | +45.2 [+36.8, +53.7] | +0.1 [-0.0, +0.2] | +19.8 [+14.5, +25.2] | +5.0 [+1.0, +8.9] |
| strong | 1.8/2.4 | 3 | 0 | lookup | 100.00 | -67.9 [-118.1, -17.7] | +0.0 [+0.0, +0.0] | -25.9 [-67.0, +15.2] | -7.2 [-29.3, +14.9] |
| strong | 1.8/2.4 | 3 | 0 | sum_test | 97.43 | +61.7 [+29.7, +93.7] | +1.3 [-4.4, +6.9] | +31.5 [+8.6, +54.4] | +41.9 [-20.1, +104.0] |

## Uniform controls (physical A minus B)

| Group | Noise | Task | Swap | Fisher | Hessian |
|---|---|---|---:|---:|---:|
| confirm | 0.8/1.2 | lookup | -0.5 | +1.5 | +0.5 |
| confirm | 0.8/1.2 | sum_test | +5.4 | +0.5 | -3.4 |
| confirm | 0.8/1.6 | lookup | -3.7 | +0.7 | -0.2 |
| confirm | 0.8/1.6 | sum_test | -2.0 | +1.3 | +0.2 |
| confirm | 1.2/1.6 | lookup | -0.6 | -1.2 | -0.0 |
| confirm | 1.2/1.6 | sum_test | -3.2 | +0.1 | +0.4 |
| narrow | 1.2/1.6 | lookup | +0.0 | -2.5 | -0.9 |
| narrow | 1.2/1.6 | sum_test | +0.0 | -5.6 | -0.2 |
| narrow_multilayer | 1.2/1.6 | lookup | +0.0 | -0.1 | +0.1 |
| narrow_multilayer | 1.2/1.6 | sum_test | +0.0 | -0.5 | +0.2 |
| rotated | 1.2/1.6 | lookup | +2.7 | -0.7 | +0.8 |
| rotated | 1.2/1.6 | sum_test | +7.5 | -1.9 | -6.5 |

## Accuracy after mean replacement (%)

ctrl removes a random set of coordinates from A and B of the same size as A. R is the shared rest, present only in narrow runs.

| Group | Noise | Mode | Task | A | B | ctrl | R | A+B |
|---|---|---|---|---:|---:|---:|---:|---:|
| confirm | 0.8 / 1.2 | oracle | lookup | 100.0 | 100.0 | 100.0 | - | - |
| confirm | 0.8 / 1.2 | oracle | sum_test | 99.9 | 99.8 | 99.9 | - | - |
| confirm | 0.8 / 1.2 | reverse | lookup | 100.0 | 100.0 | 100.0 | - | - |
| confirm | 0.8 / 1.2 | reverse | sum_test | 99.9 | 100.0 | 99.9 | - | - |
| confirm | 0.8 / 1.2 | uniform | lookup | 100.0 | 100.0 | 100.0 | - | - |
| confirm | 0.8 / 1.2 | uniform | sum_test | 99.9 | 99.9 | 99.9 | - | - |
| confirm | 0.8 / 1.6 | oracle | lookup | 100.0 | 100.0 | 100.0 | - | - |
| confirm | 0.8 / 1.6 | oracle | sum_test | 100.0 | 99.9 | 100.0 | - | - |
| confirm | 0.8 / 1.6 | reverse | lookup | 100.0 | 100.0 | 100.0 | - | - |
| confirm | 0.8 / 1.6 | reverse | sum_test | 99.9 | 100.0 | 99.9 | - | - |
| confirm | 0.8 / 1.6 | uniform | lookup | 100.0 | 100.0 | 100.0 | - | - |
| confirm | 0.8 / 1.6 | uniform | sum_test | 99.9 | 100.0 | 99.9 | - | - |
| confirm | 1.2 / 1.6 | oracle | lookup | 99.3 | 99.9 | 99.9 | - | - |
| confirm | 1.2 / 1.6 | oracle | sum_test | 100.0 | 99.9 | 99.9 | - | - |
| confirm | 1.2 / 1.6 | reverse | lookup | 100.0 | 99.1 | 99.9 | - | - |
| confirm | 1.2 / 1.6 | reverse | sum_test | 100.0 | 99.9 | 99.9 | - | - |
| confirm | 1.2 / 1.6 | uniform | lookup | 100.0 | 100.0 | 100.0 | - | - |
| confirm | 1.2 / 1.6 | uniform | sum_test | 99.9 | 99.9 | 99.9 | - | - |
| long | 1.2 / 1.6 | oracle | lookup | 70.0 | 92.3 | 84.5 | - | - |
| long | 1.2 / 1.6 | oracle | sum_test | 100.0 | 100.0 | 100.0 | - | - |
| long | 1.2 / 1.6 | reverse | lookup | 44.6 | 43.6 | 45.4 | - | - |
| long | 1.2 / 1.6 | reverse | sum_test | 100.0 | 100.0 | 100.0 | - | - |
| multilayer | 1.2 / 1.6 | oracle | lookup | 11.7 | 11.2 | 10.7 | - | - |
| multilayer | 1.2 / 1.6 | oracle | sum_test | 4.3 | 5.5 | 4.2 | - | - |
| multilayer | 1.2 / 1.6 | reverse | lookup | 9.5 | 11.0 | 10.7 | - | - |
| multilayer | 1.2 / 1.6 | reverse | sum_test | 4.2 | 4.4 | 4.0 | - | - |
| narrow | 1.2 / 1.6 | oracle | lookup | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| narrow | 1.2 / 1.6 | oracle | sum_test | 99.3 | 99.1 | 99.0 | 98.4 | 99.2 |
| narrow | 1.2 / 1.6 | reverse | lookup | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 |
| narrow | 1.2 / 1.6 | reverse | sum_test | 99.9 | 99.9 | 99.9 | 99.5 | 99.9 |
| narrow | 1.2 / 1.6 | uniform | lookup | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| narrow | 1.2 / 1.6 | uniform | sum_test | 99.7 | 99.6 | 99.4 | 99.0 | 99.5 |
| narrow_multilayer | 1.2 / 1.6 | oracle | lookup | 5.7 | 6.2 | 5.9 | 4.6 | 5.9 |
| narrow_multilayer | 1.2 / 1.6 | oracle | sum_test | 4.9 | 5.0 | 4.7 | 4.3 | 5.0 |
| narrow_multilayer | 1.2 / 1.6 | reverse | lookup | 6.6 | 7.0 | 6.3 | 5.1 | 6.6 |
| narrow_multilayer | 1.2 / 1.6 | reverse | sum_test | 4.7 | 4.6 | 4.9 | 4.1 | 4.6 |
| narrow_multilayer | 1.2 / 1.6 | uniform | lookup | 6.6 | 5.9 | 6.1 | 5.0 | 5.5 |
| narrow_multilayer | 1.2 / 1.6 | uniform | sum_test | 5.1 | 4.3 | 4.9 | 4.2 | 4.8 |
| plain | 0 / 0 | plain | lookup | 100.0 | 100.0 | 100.0 | - | - |
| plain | 0 / 0 | plain | sum_test | 99.6 | 99.6 | 99.5 | - | - |
| rotated | 1.2 / 1.6 | oracle | lookup | 99.8 | 100.0 | 100.0 | - | - |
| rotated | 1.2 / 1.6 | oracle | sum_test | 100.0 | 100.0 | 100.0 | - | - |
| rotated | 1.2 / 1.6 | reverse | lookup | 100.0 | 99.3 | 100.0 | - | - |
| rotated | 1.2 / 1.6 | reverse | sum_test | 99.9 | 100.0 | 100.0 | - | - |
| rotated | 1.2 / 1.6 | uniform | lookup | 100.0 | 100.0 | 100.0 | - | - |
| rotated | 1.2 / 1.6 | uniform | sum_test | 99.8 | 100.0 | 100.0 | - | - |
| strong | 1.8 / 2.4 | oracle | lookup | 100.0 | 100.0 | 100.0 | - | - |
| strong | 1.8 / 2.4 | oracle | sum_test | 98.2 | 96.7 | 97.7 | - | - |
| strong | 1.8 / 2.4 | reverse | lookup | 100.0 | 100.0 | 100.0 | - | - |
| strong | 1.8 / 2.4 | reverse | sum_test | 95.7 | 96.7 | 96.1 | - | - |

## Does the Hessian predict the effect of finite noise?

Across 678 (run, task, subspace) cases with noise at 0.05 of the token RMS, the measured loss increase and half of sigma squared times the Hessian estimate correlate at r = 0.931, slope 1.028.

[Per-seed effects](effects.csv) · [Raw records](raw/) · [Script](../stage2.py)
