# Can training noise steer which activations control an answer?

In a 20.56M-parameter transformer, we chose a different half of the hidden state for each task and added less noise there during training. When the two halves carried conflicting answers, the model usually followed the quieter half on arithmetic. The preference was smaller for factual lookup. **Replacing the quieter half with its mean barely changed accuracy.**

[Full results](followup/README.md) · [Training code](followup.py) · [Raw measurements](followup/raw/) · [Hugging Face archive](https://huggingface.co/datasets/Perfect7613/domain-curvature)

## Two tests of the same activations

| Test | Factual lookup | Held-out addition |
|---|---:|---:|
| Swap advantage | +16.83 [14.28, 19.38] | +93.06 [91.03, 95.09] |
| Extra accuracy loss after mean replacement | +0.08 [−0.14, 0.30] | +0.02 [−0.11, 0.15] |

Values are percentage points with 95% t intervals across [five paired seeds](followup/paired.csv). Mean clean accuracy exceeded 99.9% on both tasks in each assignment.

For a **swap**, we take two correctly answered prompts from the same task with different answers. We copy half the donor’s activations into the recipient at every token. The score measures how much more often the donor answer wins when we copy the assigned half instead of the other half.

For **mean replacement**, we substitute the average activation for that task and token position. We compare the accuracy drops from replacing each half. This test found little evidence that either task needed its assigned half. We still don’t know where the weights store the facts.

## How the experiment works

The same inputs, (18, 28), give **61** in a table of 2,000 random associations and **46** under addition modulo 97. A task token selects the operation. The [grouped split](grouped/audit.json) keeps both orders of each held-out sum out of training, correcting a leak in the [pilot](RESULTS.md).

After block 3 of 6, we split each token’s 512 activations into halves A and B. For lookup, A receives 1% of the expected Gaussian noise energy and B receives 99%. Addition reverses the split. We scale noise by the token’s RMS and use multipliers of 0.8 for lookup and 1.6 for addition. Evaluation uses no noise.

For each seed, we train a second model with the assignments reversed from the start. Both models share initial weights, batches and noise draws. The table averages the assigned-half advantage across both directions.

## What changed when we varied training?

- **Timing.** Switching assignments after 500 of 1,000 updates left a 70.2-point arithmetic swap advantage for the original assignment. The learning rate was falling. We haven’t tested ordinary fine-tuning.
- **Curvature.** In a [separate five-seed study](stage2/README.md), the assigned half’s advantage in RMS-weighted activation Hessian share was 11.4 points for addition and 1.4 for lookup. A random rotation also preserved swap preference. Whether curvature drives the behavior remains open.
- **Localization.** The [post-hoc comparisons](followup/localization.csv) showed no clear benefit over uniform noise. An explicit curvature penalty missed its targets.
- **SmolLM2-135M.** The [initial experiment](smollm/) confounded assignment with noise energy. A [balanced pilot](balanced.py) preserved accuracy, but the arithmetic swap advantage was only 1.63 points on one seed. This first-token test differs from the toy task.

## Reproduce the main table

From the repository root, run `python3 followup/report.py` with the Python standard library. In [paired.csv](followup/paired.csv), select `oracle,reverse` at step 1000 and read `swap` and `removal`. The [follow-up report](followup/README.md) covers retraining and the SmolLM2 controls.

<details>
<summary>Earlier experiments, references and reproduction commands</summary>

[Design](DESIGN.md) · [Methods](METHODS.md) · [Sweep](sweep/) · [Sweep analysis](sweep/README.md) · [Prespecified comparison](H2H3.md) · [Noise grid](factorial/) · [Grid report](factorial/README.md) · [Contrasts](factorial/contrasts.md) · [Intervals](factorial/uncertainty.md)

![Influence advantage by domain-specific noise](factorial/swaps.svg)

[Noise Stability Optimization](https://arxiv.org/abs/2306.08553) motivates the small-noise approximation. [Goodfire’s study](https://arxiv.org/abs/2510.24256) examines curvature in weight space. Our [Hessian estimates](stage2.py) use activations. The [original SmolLM2 script](smollm.py) used per-coordinate noise scales.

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

</details>

The archive contains metrics and training curves only. We used AI assistance for code, execution and documentation.
