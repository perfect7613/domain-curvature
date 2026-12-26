# H2. What changes when the multiplier increases from 0.8 to 1.6?

Each entry is a change in the paired donor advantage, in percentage points. Single-axis rows hold the other multiplier fixed. Both changes the two together. The last two columns give the corresponding mean changes in Fisher share difference and clean accuracy.

| Task | Raised on | Other | Seed 4 | Seed 5 | Seed 6 | Mean | Fisher | Accuracy |
|---|---|---|---:|---:|---:|---:|---:|---:|
| lookup | both | - | +26.01 | +3.73 | -26.38 | +1.12 | -0.87 | +0.00 |
| lookup | lookup | 0.4 | +44.04 | +41.40 | +43.86 | +43.10 | +29.47 | +0.00 |
| lookup | lookup | 0.8 | +59.61 | +55.37 | +56.37 | +57.12 | +29.91 | +0.00 |
| lookup | lookup | 1.2 | +59.38 | +48.42 | +43.52 | +50.44 | +14.32 | +0.00 |
| lookup | lookup | 1.6 | +48.54 | +28.00 | -1.30 | +25.08 | +11.28 | +0.00 |
| lookup | addition | 0.4 | -21.69 | -28.45 | -22.60 | -24.25 | -11.20 | +0.00 |
| lookup | addition | 0.8 | -22.53 | -24.26 | -25.08 | -23.96 | -12.15 | +0.00 |
| lookup | addition | 1.2 | -36.12 | -36.48 | -40.87 | -37.82 | -14.53 | +0.00 |
| lookup | addition | 1.6 | -33.60 | -51.64 | -82.75 | -56.00 | -30.78 | +0.00 |
| sum_test | both | - | -60.45 | -33.57 | +5.07 | -29.65 | +0.29 | +0.04 |
| sum_test | lookup | 0.4 | +4.72 | +5.43 | +3.17 | +4.44 | -5.80 | -0.11 |
| sum_test | lookup | 0.8 | -6.49 | +0.79 | +1.70 | -1.34 | +1.65 | -0.33 |
| sum_test | lookup | 1.2 | -104.86 | -84.37 | -71.00 | -86.74 | -24.91 | -0.32 |
| sum_test | lookup | 1.6 | -156.63 | -134.65 | -91.04 | -127.44 | -55.87 | -0.06 |
| sum_test | addition | 0.4 | +54.19 | +52.09 | +48.48 | +51.59 | +44.41 | +0.02 |
| sum_test | addition | 0.8 | +96.18 | +101.07 | +96.11 | +97.79 | +56.17 | +0.09 |
| sum_test | addition | 1.2 | +118.00 | +125.75 | +121.50 | +121.75 | +52.02 | +0.13 |
| sum_test | addition | 1.6 | -53.96 | -34.36 | +3.37 | -28.31 | -1.36 | +0.37 |

# H3. Do both tasks favor their assigned halves in the same models?

The nominated setting was 0.8 for lookup and 1.6 for addition. Both positive counts seeds where both paired preferences were positive. Both reversed requires positive effects for both tasks in each assignment separately. A mean can be positive even when the preferred side never changes.

| Lookup noise | Addition noise | Lookup (pp) | Addition (pp) | Smaller mean | Both positive / 3 | Both reversed / 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 0.4 | +11.97 | +1.11 | +1.11 | 2 | 1 |
| 0.4 | 0.8 | -3.55 | +45.02 | -3.55 | 0 | 0 |
| 0.4 | 1.2 | -13.60 | +86.92 | -13.60 | 0 | 0 |
| 0.4 | 1.6 | -27.80 | +96.61 | -27.80 | 0 | 0 |
| 0.8 | 0.4 | +56.77 | -32.67 | -32.67 | 0 | 0 |
| 0.8 | 0.8 | +42.23 | -5.13 | -5.13 | 0 | 0 |
| 0.8 | 1.2 | +27.04 | +38.74 | +27.04 | 3 | 3 |
| 0.8 | 1.6 | +18.27 | +92.66 | +18.27 | 3 | 3 |
| 1.2 | 0.4 | +86.79 | -46.59 | -46.59 | 0 | 0 |
| 1.2 | 0.8 | +81.32 | -41.13 | -41.13 | 0 | 0 |
| 1.2 | 1.2 | +67.28 | -41.57 | -41.57 | 0 | 0 |
| 1.2 | 1.6 | +43.50 | +80.62 | +43.50 | 3 | 3 |
| 1.6 | 0.4 | +99.87 | -28.23 | -28.23 | 0 | 0 |
| 1.6 | 0.8 | +99.34 | -6.47 | -6.47 | 0 | 0 |
| 1.6 | 1.2 | +77.48 | -48.00 | -48.00 | 0 | 0 |
| 1.6 | 1.6 | +43.35 | -34.78 | -34.78 | 1 | 0 |
