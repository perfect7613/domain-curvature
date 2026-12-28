# Can we choose where a language model learns each domain?

**Research question.** Can we intentionally influence where a language model develops domain-specific knowledge and computational mechanisms by selectively injecting noise into different activation subspaces during pretraining?

Interpretability work usually starts after training, searching a finished model for the parts that matter. This project asks whether we can decide that location before training begins. The tool is noise. During training, each domain sees a quiet subspace and a noisy one. The model can rely on the quiet subspace for that domain, because there its signal survives. If that pressure shapes how the network organizes itself, then the subspace a domain ends up using is something we chose, not something we have to discover.

[Task-specific noise grid](factorial/) · [Noise sweep](sweep/) · [Pilot](RESULTS.md) · [Design](DESIGN.md) · [Methods](METHODS.md) · [Synthetic corpus](https://huggingface.co/datasets/Perfect7613/domain-curvature)

## What the question means in practice

We study two domains that share one prompt format. **Knowledge** is a lookup table of 2,000 arbitrary facts: for the pair (18, 28) the answer is 61 because a random draw said so. **Computation** is a rule, addition modulo 97: for the same pair the answer is 46. A task token at the start of the prompt says which one to do. Arithmetic is always scored on operand pairs the model never saw, in either order, so it has to use the rule and can't have memorized the answers.

"Where" means a subspace of the residual stream. After block 3 of a six-block decoder we split the 512 coordinates into halves A and B. "Intentionally" means we assign each domain a half before training and test whether the model follows the assignment. The decisive control is reversal: train a twin with the same initial weights, data and noise draws but the assignments swapped. If the model's organization follows our choice, it should swap too.

A model can "use" a subspace in more than one way, so we measure three properties separately:

1. **Influence.** Take two prompts from one domain with different answers and copy one half from the donor prompt into the other. How often does the answer follow the donor? This asks which half wins when the halves disagree.
2. **Sensitivity.** What share of the predictive Fisher, a measure of how strongly output probabilities respond to small changes, falls in each half?
3. **Necessity.** Replace one half with its average. Does accuracy drop?

All noise and routing are switched off at test time, so every measurement is of a normal dense model.

## Short answer

Partly yes. With the right noise strength for each domain, both domains came to rely on the halves we assigned, and reversing the assignment reversed it, in every seed. That is our evidence that location can be chosen in advance. The control is clean: uniform noise at the same total energy gave no assigned effect, and clean accuracy was unchanged.

The effect so far is in **influence**, and only partly in sensitivity. Computation's Fisher share moved strongly toward its assigned half. Knowledge's did not. Neither half became **necessary**: removing either one left accuracy almost untouched, so the model keeps a redundant copy of what each domain needs. The model is also tiny and the domains are synthetic. Whether this extends to language model pretraining is the next question, not a result.

## Experiment 1: the pilot

We trained 18 decoders of 20.56 million parameters each from scratch, with six conditions and three seeds. On a domain's own prompts, its assigned half received noise with a standard deviation of 0.080 times the token's root mean square activation and the other half about 0.796. Controls were no noise, uniform noise with the same total energy, a random assignment per example and a supervised router. Every condition reached 100% lookup recall and at least 99.85% on held-out sums.

| Intervention | A protected for lookup | B protected for lookup |
|---|---:|---:|
| Lookup accuracy after replacing A with its mean | 100.00% | 100.00% |
| Lookup accuracy after replacing B with its mean | 100.00% | 100.00% |
| Lookup donor answer after swapping A | 70.14% | 26.63% |
| Lookup donor answer after swapping B | 26.41% | 69.02% |
| Lookup predictive Fisher share in A | 55.86% | 44.63% |
| Held-out sum donor answer after swapping A | 46.99% | 41.23% |
| Held-out sum donor answer after swapping B | 42.87% | 50.54% |

In the conflict test the quiet knowledge half won by 43.06 percentage points, in all three seeds, and it switched sides when we reversed the assignment. Computation did not follow: its assigned half lost by 6.71 points. Both domains tended to favour the same physical half within a model. Necessity didn't move: averaging over tasks and assignments, the extra damage from removing the assigned half was 0.000 points. The supervised router learned the intended assignment almost perfectly and reproduced the knowledge effect, but the task token makes routing trivial here.

The pilot's held-out sums had a leak: for 849 of 941 pairs, the model had seen the same operands in reverse order. Every later experiment uses a [split that keeps both orders together](grouped/audit.json).

## Experiment 2: one noise level for both domains

We trained 21 more models with a shared noise multiplier of 0.4, 0.8 or 1.6. Values are the influence advantage of the assigned half, in percentage points, averaged over both assignments and three paired seeds.

| Noise multiplier | Lookup | Held-out addition |
|---|---:|---:|
| 0.4 | +10.37 | +1.06 |
| 0.8 | +43.02 | -3.25 |
| 1.6 | -7.55 | +26.10 |

The two domains responded in opposite directions. Knowledge favoured its half most at moderate noise. Computation needed strong noise, and at that strength knowledge lost its effect. A single shared level could not make both domains selective at once. This motivated giving each domain its own level. Details, including partial and single-position swaps, are in the [sweep analysis](sweep/README.md).

## Experiment 3: a noise level for each domain

We set the multiplier separately on knowledge prompts and computation prompts, each from 0.4, 0.8, 1.2 and 1.6. All 16 pairs were trained with both assignments on three fresh seeds, plus a uniform control at the pair we named in advance from Experiment 2: 0.8 for knowledge, 1.6 for computation. That is 99 runs on one H100. The [plan](H2H3.md) was committed before training started.

Each cell gives knowledge / computation influence advantage in percentage points. Bold cells passed the strict test: both domains favoured their assigned half in every seed and in both assignments.

| Lookup / addition noise | 0.4 | 0.8 | 1.2 | 1.6 |
|---|---|---|---|---|
| 0.4 | +12.0 / +1.1 | -3.6 / +45.0 | -13.6 / +86.9 | -27.8 / +96.6 |
| 0.8 | +56.8 / -32.7 | +42.2 / -5.1 | **+27.0 / +38.7** | **+18.3 / +92.7** |
| 1.2 | +86.8 / -46.6 | +81.3 / -41.1 | +67.3 / -41.6 | **+43.5 / +80.6** |
| 1.6 | +99.9 / -28.2 | +99.3 / -6.5 | +77.5 / -48.0 | +43.4 / -34.8 |

![Influence advantage by domain-specific noise](factorial/swaps.svg)

**The prespecified pair passed.** Knowledge scored +18.3 points (95% interval over seeds +15.6 to +21.0) and computation +92.7 (+86.0 to +99.3). The uniform control at the same setting gave -4.0 and -8.3, so the effect comes from the assignment, not from one half of the network being stronger. Clean lookup accuracy was 100% in every run, and held-out addition never averaged below 99.5%.

**The grid shows a rule.** All three passing cells give computation more noise than knowledge, with knowledge at 0.8 or above. Everywhere else one domain took over: it claimed its own half and pulled the other domain onto the same half. At equal noise knowledge usually won. Only the prespecified cell is confirmatory. The other two passing cells, (0.8, 1.2) and (1.2, 1.6), came from searching the grid and need new seeds.

**Sensitivity and necessity.** At the prespecified pair, computation's Fisher share moved about 50 points toward its assigned half. Knowledge's moved -0.7 points. Removing the assigned half changed accuracy by at most 0.07 points in either domain. Full tables: [grid](factorial/README.md), [contrasts](factorial/contrasts.md), [seed intervals](factorial/uncertainty.md).

## Experiment 4: confirmation, controls, curvature and necessity

We trained 101 more models ([script](stage2.py), [tables](stage2/README.md)). Each passing cell from Experiment 3 got five new seeds (7–11). We also added a no-noise baseline, a random orthogonal basis in place of coordinate halves, ablations of a same-size random set of coordinates, and four attempts to make the assigned half necessary. For curvature we measured the activation-loss Hessian directly. In each half we estimated the trace with Hessian-vector products (Hutchinson probes), weighting the probes the same way the training noise is weighted.

**All three cells replicated.** Both domains favoured their assigned halves in all five new seeds, in both assignments:

| Noise (knowledge / computation) | Knowledge swap | Computation swap | Knowledge Hessian share | Computation Hessian share |
|---|---:|---:|---:|---:|
| 0.8 / 1.2 | +25.1 [+22.0, +28.2] | +40.4 [+19.3, +61.5] | +2.4 [+1.0, +3.8] | +2.2 [-1.2, +5.5] |
| 0.8 / 1.6 | +14.4 [+13.8, +15.0] | +91.7 [+87.4, +96.0] | +1.4 [+1.1, +1.8] | +11.4 [+6.5, +16.2] |
| 1.2 / 1.6 | +34.8 [+26.0, +43.6] | +80.2 [+68.4, +92.0] | +2.3 [-20.0, +24.7] | +10.6 [+6.7, +14.5] |

Brackets are 95% intervals over the five seeds, in percentage points. A positive Hessian share means the domain's own half carries more curvature than the half that was noised on its prompts. That is the direction the second-order argument predicts: noise flattens the loss along the noisy half. Uniform controls stayed within a few points of zero on every measure.

**Curvature was induced, by domain, mostly for computation.** Computation's Hessian share moved 10–11 points toward its half at both 1.6 settings, and both intervals exclude zero. Knowledge moved only 1.4–2.4 points, though two of its three intervals also exclude zero. The quadratic picture holds at small noise: across 678 run, task and subspace cases, the measured loss increase from noise at 0.05 of the token RMS matched the Hessian prediction with r = 0.931 and slope 1.03.

**A random rotation works too.** With A and B defined as halves of a random orthogonal basis, all five seeds still passed at 1.2 / 1.6 (+19.0 and +45.2). So the effect doesn't depend on the coordinate axes.

**Necessity is still missing.** Removing the assigned half cost at most 0.8 points in the confirmation runs. The four attempts went as follows:

- *Training three times longer.* This made knowledge fragile. In some seeds, removing a half dropped lookup accuracy below 20%, and the knowledge swap rose to +62.5. But removing a random set of coordinates of the same size hurt about as much, so the dependence was not selective.
- *Noise after blocks 1, 2 and 3.* Clean accuracy collapsed to 13% for knowledge and 5% for computation.
- *Narrow 64-dimension halves inside a noisy shared stream.* Accuracy held, but the swap effect vanished.
- *Stronger noise (1.8 / 2.4).* Computation took over and knowledge lost its half (-67.9).

## What this does and does not show

Shown, in a 20M-parameter synthetic decoder:

- Assigning domains to subspaces through noise changes which subspace each domain relies on under conflict, and reversing the assignment reverses it.
- Knowledge and computation need different noise strengths to specialize. Computation needs more.
- Three settings replicated on five new seeds, and the effect survives a random choice of basis.
- Noise changes the Hessian by domain: each domain's own half keeps more curvature, strongly for computation and weakly for knowledge. A second-order estimate predicts the measured effect of small noise.
- The effect is not generic damage or a side bias: clean accuracy is unchanged and the equal-energy uniform controls show no assigned effect.

Not shown:

- That the assigned subspace is necessary. Each domain can still be served by the other half.
- That knowledge is stored in the weights associated with a subspace. All our tests read activations at one layer.
- That curvature causes the change in which half wins. Both appear together; we have not shown that one drives the other.
- That the result holds for natural language, more domains or larger models.

## Follow-up experiments

See [assignment switches, post-hoc localization and the balanced SmolLM2 pilot](followup/README.md).

## Next steps

1. Find selective necessity: a narrower subspace for a single domain, noise schedules that leave clean accuracy intact, or penalties on what the off half encodes rather than how sensitive it is.
2. SmolLM2-135M continued pretraining on synthetic biographies and arithmetic ([script](smollm.py), [records](smollm/)). A first attempt with 13 arms was negative, and we stopped it before the last arm. With noise of 0.3–0.8 of each coordinate's spread at layer 15, held-out addition fell from 98% (no noise) to 16–42%, and neither domain followed its assigned half. Half A won three of four original-assignment arithmetic comparisons. Reversal did not reliably switch preference in the predicted direction. The spread-weighted base Hessian estimate for biographies was about 29 times larger in B. Coordinate 507 accounts for 99.83% of B’s summed calibration variance. With the original gain settings the expected noise energy differs by a factor of 50.23 between assignments within a domain. The next attempt should split the hidden state in a random rotated basis and use much weaker noise. That attempt also needs fp32 training, a learning rate near 5e-5, and ordinary text replayed in each batch; without those, training diverged or the model collapsed.
3. Compare against post-hoc localization, such as curvature-based fact removal, on noise-trained and normally trained models.

## Why noise, and why curvature?

Small zero-mean noise with covariance Σ adds, to second order, half of trace(HΣ) to the loss, where H is the activation-loss Hessian. [Noise Stability Optimization](https://arxiv.org/abs/2306.08553) uses this to penalize curvature in weight space. Here the penalty differs by subspace and by domain: each domain pays for curvature mainly in the half it is not assigned. [Goodfire's weight-space study](https://arxiv.org/abs/2510.24256) motivates linking curvature to how knowledge and computation are organized.

The argument has limits. It only says noise lowers curvature in the half it perturbs. It does not say the quiet half becomes high-curvature or stores anything, and our noise is not small enough to guarantee the approximation holds. The predictive Fisher we report measures output sensitivity and is not the Hessian in this argument. Stage 2 estimated the activation Hessian with Hessian-vector products and checked the small-noise approximation against measured loss changes.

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

For the task-specific noise grid, regenerate the tables, intervals and maps from the archived records with the commands below. `factorial.py` retrains all 99 runs on one visible H100 in about 17 minutes. Run it in a fresh directory too.

```sh
shasum -a 256 -c factorial/sha256.txt
python3 summarize_grid.py
python3 contrasts.py
python3 uncertainty.py
python3 grid_plot.py
```

We retained metrics and training curves only. Code and documentation were developed with AI assistance.
