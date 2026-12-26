# Follow-up design

Does the preference in swaps increase with noise? Does it survive when only the last prompt position changes? Can a confidence shift reveal dependence even when accuracy saturates?

Use grouped.py and the original six-block model. Each seed (1, 2, 3) trains one plain model and a matched oracle and reverse pair at each noise multiplier (0.4, 0.8, 1.6). The noise standard deviations in the two halves are 0.1 and sqrt(0.99) times the multiplier times each token's RMS. The pilot and follow-up differ in data split. Compare doses within the follow-up. This sweep does not include the supervised router.

For each task, randomly order the evaluation prompts as in the pilot and pair each with the preceding prompt, wrapping around. Retain pairs with two correct clean predictions and different answers. For A and B separately, interpolate toward the donor state by 25%, 50%, 75% or 100% at all positions or only the last prompt position. The readout uses that last position. Each full all-position swap must reproduce the original evaluator. Report the share of predictions matching the donor, the share retaining the original answer and the mean changes in log probabilities for each answer. A third answer is possible.

For each assignment pair measure the donor rate in the task's quieter half minus the rate in its noisier half, then average the two assignments. The primary comparison for this follow-up is the change in this advantage from 0.4 to 1.6 for full swaps across all positions. Use the same convention for changes in donor log probability. Also report clean and mean-replacement accuracy and loss. Read near-ceiling accuracy with caution. Three paired seeds are descriptive. No automatic strength selection.
