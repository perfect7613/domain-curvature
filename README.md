# Can training noise decide which half of a transformer answers a question?

For the pair (18, 28), the decoder has to answer 61 on a lookup prompt and 46 on an addition prompt. The first answer comes from a random table. The second follows a rule, addition modulo 97. Can we choose in advance which part of the model each task will need?

Across 39 training runs, replacing either half of the middle layer with its average left lookup accuracy essentially unchanged. When the halves came from different prompts, the noise used during training changed which answer the model chose. The size and direction of that effect depended on the task and the noise level.

[Follow-up](sweep/) · [Pilot results](RESULTS.md) · [Design](DESIGN.md) · [Methods](METHODS.md) · [Raw records](results/) · [Synthetic corpus](https://huggingface.co/datasets/Perfect7613/domain-curvature)

## How we tested it in the pilot

We trained 18 six-block decoders from scratch, with 20.56 million parameters each. A token at the start of each prompt tells the model which task to perform. We sampled lookup questions from 2,000 learned associations. For addition, we held out 941 ordered pairs. For 849 of those 941 pairs the model saw the same operands in reverse order. We corrected this in the follow-up.

After block 3, we split the 512 coordinates into halves A and B. We added Gaussian noise to all eight prompt positions. On lookup prompts, A received noise with a standard deviation of 0.080 times the token's root mean square activation. B received about 0.796. For addition we swapped those values. We also trained a second model with both assignments reversed, using the same initial weights and examples.

Three seeds covered six conditions. Alongside the two assignments we tested ordinary training, uniform noise, random assignment per example and a supervised router. We turned off all noise and routing for evaluation. All conditions reached 100% lookup recall. Mean accuracy on held-out addition ranged from 99.85% to 99.96%.

## What does each half contribute?

For the removal test we replaced one half with its average at each position. For the conflict test we took two prompts from the same task that the model answered correctly with different answers. We copied one half from the donor prompt into the other prompt and counted how often the model gave the donor's answer.

| Intervention | A protected for lookup | B protected for lookup |
|---|---:|---:|
| Lookup accuracy after replacing A with its mean | 100.00% | 100.00% |
| Lookup accuracy after replacing B with its mean | 100.00% | 100.00% |
| Lookup donor answer after swapping A | 70.14% | 26.63% |
| Lookup donor answer after swapping B | 26.41% | 69.02% |
| Lookup predictive Fisher share in A | 55.86% | 44.63% |
| Held-out sum donor answer after swapping A | 46.99% | 41.23% |
| Held-out sum donor answer after swapping B | 42.87% | 50.54% |

Our primary measure asks how much more accuracy drops when we remove the assigned half. Averaging across both tasks and reversing the assignments gave 0.000 percentage points at reported precision. The three pilot seed estimates were +0.056, -0.056 and 0.000. Accuracy was near its ceiling, so we could have missed changes in confidence.

In the conflict test the quieter lookup half won by 43.06 percentage points on average. The effect appeared in all three seeds. For held-out addition, the half assigned to addition lost by 6.71 points. Both tasks tended to favor the same physical half within a model. That leaves open a simpler explanation for the lookup result. Training may have given one half more influence across tasks.

The supervised router gave the intended half over 99.99% mean probability on each task. Copying A produced the donor lookup answer 69.20% of the time, compared with 27.35% for B. For addition those rates were 40.88% and 47.20%. The task token makes routing easy, and we only tested one assignment with the router.

## What changes when we increase the noise?

We trained 21 more models on a [stricter split](grouped/audit.json). For example, we held out both 53 + 70 and 70 + 53. The two orders now stay together for every pair. Each seed included one model without noise and two opposite assignments at each of three noise strengths. The pilot used the middle setting, 0.8.

The numbers below are differences in percentage points. For each task we subtracted the donor answer rate after swapping the noisier half from the rate after swapping the quieter half. We averaged over both assignments and three paired seeds.

| Noise multiplier | Lookup | Held-out addition |
|---|---:|---:|
| 0.4 | +10.37 | +1.06 |
| 0.8 | +43.02 | -3.25 |
| 1.6 | -7.55 | +26.10 |

![Donor preference by task, position and noise strength](sweep/patches.svg)

Our [planned comparison](SWEEP.md) was the change from 0.4 to 1.6. Lookup preference fell by 17.925 points and addition preference rose by 25.033. Each seed moved in those directions. The negative lookup average at 1.6 depended heavily on one seed. The three estimates were +4.39, 0.00 and -27.05 points. Mean clean accuracy on held-out addition fell from 99.795% to 99.31%, with one run at 97.66%.

At 0.8 the lookup advantage was 40.25 points when we swapped only the last prompt position. Moving halfway toward the donor across every position gave just 0.02 points. At 75% substitution the lookup advantage reached 9.55 points. The [full analysis](sweep/README.md) also tracks how much probability the two answers gained or lost.

These results support a narrower conclusion than the original hypothesis. Training noise changed how the model resolved conflicting inputs. Neither task consistently needed its assigned half, and increasing the noise did not make both tasks more selective together.

## Can each task get its own noise level?

The sweep suggested lookup and addition respond to different noise strengths. So we set the multiplier separately for each task: one value on lookup prompts and another on addition prompts, each from 0.4, 0.8, 1.2 and 1.6. Every one of the 16 pairs was trained with both assignments on three fresh seeds (4, 5, 6), plus an equal-energy uniform control at the pair we named in advance, 0.8 for lookup and 1.6 for addition. That is 99 runs on one H100. The [plan](H2H3.md) was written and committed before the results came back.

The table gives the donor answer advantage of the quieter half, in percentage points, averaged over both assignments and three seeds. A cell counts as joint specialization only when both tasks favour their assigned half in every seed and in both assignments.

| Lookup / addition noise | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---|---|---|---|
| 0.4 | +12.0 / +1.1 | -3.6 / +45.0 | -13.6 / +86.9 | -27.8 / +96.6 |
| 0.8 | +56.8 / -32.7 | +42.2 / -5.1 | **+27.0 / +38.7** | **+18.3 / +92.7** |
| 1.2 | +86.8 / -46.6 | +81.3 / -41.1 | +67.3 / -41.6 | **+43.5 / +80.6** |
| 1.6 | +99.9 / -28.2 | +99.3 / -6.5 | +77.5 / -48.0 | +43.4 / -34.8 |

![Donor advantage by task-specific noise](factorial/swaps.svg)

Three cells, in bold, passed in all three seeds and both assignments. All three give addition more noise than lookup, with lookup at 0.8 or above. Everywhere else one task took over: it favoured its own half, and the other task followed the same physical half. At equal noise the lookup task usually won. At the prespecified pair the 95% intervals over seeds were [+15.6, +20.97] points for lookup and [+86.0, +99.3] for addition. The uniform control at that pair showed -4.0 and -8.3 points, so the assigned effect is not a side of the network that wins regardless. Clean lookup accuracy was 100% in every run, and held-out addition never averaged below 99.5%. Only the prespecified cell is a confirmatory test. The other two passing cells came from searching the grid and need new seeds.

Two measurements still did not move. Replacing the assigned half with its mean changed accuracy by at most 0.07 points in either task, so neither half is necessary on its own. The predictive Fisher share shifted by about 50 points toward the addition half but by -0.7 points for lookup. Influence over conflicting inputs, Fisher sensitivity and necessity are three different properties here, and training noise reached them to different degrees. Full tables: [grid](factorial/README.md), [H2 and H3 contrasts](factorial/contrasts.md), [seed intervals](factorial/uncertainty.md).

## Why measure curvature?

[Noise Stability Optimization](https://arxiv.org/abs/2306.08553) connects small perturbations to a penalty on loss curvature. [Goodfire's weight-space study](https://arxiv.org/abs/2510.24256) asks how curvature relates to memorization. Here we perturb activations and estimate how sensitive output probabilities are to each half using the predictive Fisher. The second-order argument only says noise lowers curvature in the half it perturbs. It does not say the quiet half becomes high-curvature or stores anything. The predictive Fisher measures output sensitivity and is not the activation-loss Hessian in that argument. We have not checked the Hessian directly, with Hessian-vector products or finite perturbations, and model checkpoints were not kept, so that check needs retraining.

These tasks test how the decoder uses information at one layer. The results do not locate facts in the weights or establish that the effect extends to natural language.

## Reproduce

Use Python 3.11 and PyTorch 2.8.0. Training used the PyTorch CUDA 12.8 runtime image listed in METHODS.md. Only the Python standard library is needed to analyze the archived records.

```sh
shasum -a 256 -c SHA256SUMS
python3 analyze.py
python3 data.py
# Optional fresh training into a separate directory on one visible H100
python3 train.py --out replication
```

The default training script uses the results directory if no output path is specified. The archive contains all runs and sampled training curves. See [per-task CSV](per_task.csv), [paired effects](reversal.csv) and [training log](training.log).

For the follow-up, run the following commands in the repository root to regenerate the split, check all 39 runs and reproduce the plot.

```sh
python3 grouped.py
python3 export_pairs.py
python3 report.py
python3 verify.py
python3 chart.py
```

To retrain the sweep, use a fresh working directory so the archived results stay intact. The following command copies the source files into a temporary directory and runs the full sweep there on one visible H100.

```sh
scratch=$(mktemp -d)
cp data.py train.py grouped.py sweep.py "$scratch/"
(cd "$scratch" && python3 sweep.py)
```

We retained metrics and training curves only. Code and documentation were developed with AI assistance.
