# Does changing the quiet half change what the model needs?

## Results from 40 toy models

The first assignment still predicted which half would win swaps after we switched the noise halfway through training. Each row shows a paired advantage for the **initial** assignment in percentage points, with 95% intervals across five seeds. A negative number after switching would indicate reversal.

| Training schedule | Fact swaps | Arithmetic swaps |
|---|---:|---:|
| Fixed, step 1000 | 16.8 [14.3, 19.4] | 93.1 [91.0, 95.1] |
| Switch, just before change at 500 | 8.3 [4.4, 12.1] | 83.8 [79.5, 88.1] |
| Switch, step 1000 | 13.7 [9.2, 18.3] | 70.2 [61.5, 78.8] |

The fixed arms had removal effects of 0.08 points for facts and 0.02 for arithmetic. Both intervals include zero. All five switch pairs favored the initial assignment on both tasks. The late switch attenuated arithmetic preference relative to keeping the original schedule. A learning rate restart might give a different result.

### Does the intervention help localize facts?

Removing the entire assigned fact half in the original arm cost zero accuracy on either task in a separate evaluation. At rank 64, fact PCA cost 12.54 points on facts and 5.31 on arithmetic. Uniform training gave similar damage (11.95 and 5.31). Ordinary training gave 5.66 and 1.25. These exploratory comparisons give no clear advantage for domain conditioning over uniform noise. Larger projections can damage both tasks substantially. See [all ranks](localization.csv). The sampled predictive Fisher and gradient baselines can coincide when the model almost always samples the true label.

### Did the curvature penalty work?

The floor in the target rule applied to every seed and domain. The resulting 0.05 and 0.15 targets were far above the final measured traces in the direct arm. Adding the penalty to structured noise changed swap preference by +0.52 points for facts and +0.04 for arithmetic. Both intervals include zero and neither removal contrast improved. This particular penalty failed to realize the intended curvature separation. Whether successfully reaching mixed targets would improve localization remains open.

[Paired contrasts](paired.csv) · [Training dynamics](dynamics.csv) · [Raw measurements](raw/)

## Reproduction

Run `python followup.py` from the repository root on one H100. Seeds 31–35 share initialization, batches and noise draws across arms. We measure at steps 100, 250, 500, 750 and 1000. The flip and back arms switch from original to reversed and vice versa after step 500. Plain and uniform are controls. Direct and mixed add a finite-difference penalty every fourth step in the second half of plain and original training. The two targets are 0.5 and 1.5 times the larger of 0.1 and each domain's mean half-trace from the paired plain model at step 500. We estimate RMS-weighted curvature using eight Hutchinson probes for evaluation. Checkpoint metrics are saved, weights are transient.

For localization, fit directions on 256 lookup examples and test on 512 other memorized pairs and 512 held-out sums. Replace each selected projection with the domain and position mean from a separate calibration sample. Each entry records [loss, accuracy]. Assigned uses random nested directions inside the final quiet half (A by convention for plain and uniform). Gradient, sampled predictive Fisher, Hessian-vector product covariance, PCA and ridge directions all use the same calibration budget. Ridge stops at rank 64. A useful factual intervention should increase fact loss with little arithmetic damage. Report both costs. All interventions are on activations.

Run `python balanced.py` for the single-seed SmolLM2 pilot. It uses a fixed random rotation and the median coordinate standard deviation measured over nonpadding tokens. Both halves have equal dimension and share one scale. The sum of squared gains is matched across assignments within each task. In a preliminary screen on 24 training examples per task and four Gaussian draws, choose the largest multiplier with mean next-token KL below 0.01 nats for each task and assignment. Arithmetic gets 4/3 of that multiplier. Full-answer exact match and first-token intervention probes are separate metrics. The unseen biography phrasing tests retrieval of the same people. Stop after the original assignment if arithmetic falls by over two points, paraphrased facts by over five points or replay evaluation loss rises by over 2% relative to plain training.

Run `python followup/report.py` for the tables. An A minus B swap score compares donor acceptance rates on conflicting prompts. Removal compares accuracy damage. A positive score favors A throughout, even after reversal. Trace uses absolute RMS-weighted Hessian differences. Intervals use five seeds and a two-sided 95% t interval. Blank entries indicate insufficient seeds or no valid donor pairs.

In paired.csv, the original/reverse and flip/back contrasts use half the between-arm difference, with positive signs for the original A-facts/B-arithmetic mapping. The flip/back contrast follows the initial mapping throughout. A negative score at step 1000 would favor the new assignment. Other rows use the full difference oriented to A-facts/B-arithmetic. Accuracy is always the unscaled difference in percentage points. The learning rate decays throughout the second half. This schedule tests reassignment under decreasing learning rates. Early swap scores condition on both answers being correct, so check pair counts in the JSON before interpreting them.

## SmolLM2-135M pilot results

One seed per arm, 3,000 updates each. Every arm achieved 100% exact match on the seen biography template. The selected multiplier was 0.10 for biographies and 0.1333 for addition.

| Arm | New biography wording | Held-out addition | General text loss | Biography swap A−B | Addition swap A−B |
|---|---:|---:|---:|---:|---:|
| Plain | 70.4% | 97.7% | 3.2594 | 0.00 | +0.55 |
| Uniform | 74.8% | 97.8% | 3.2591 | +0.64 | −3.23 |
| Original | 75.2% | 97.4% | 3.2608 | +0.63 | −2.72 |
| Reversed | 73.6% | 97.7% | 3.2596 | 0.00 | +0.54 |

The balanced setup preserved clean performance. Uniform noise produced similar results. The assignment-aligned paired swap advantages were 0.31 points on new biography wording and 1.63 points on addition. The arithmetic difference is only six net donor matches across two sets of 184 eligible pairs. These first-token probes condition on correct answers, so eligible examples may differ across arms. One seed cannot establish replication. We changed both noise scale and basis relative to the earlier attempt, which prevents isolating the source of recovery.

The pilot used one H100 shared with the toy runs. The final uniform JSON was reserialized during retrieval. All entries report metrics, without model weights.
