# Can training noise decide which half of a transformer answers a question?

A model gets the same two numbers in two tasks. In one, it has to remember the random value assigned to that pair. In the other, it adds the numbers modulo 97. Can we choose in advance which part of the model each task will need?

We tried giving each task a quieter half of the hidden state during training. At test time, we could replace either half with its average and still get every lookup right. But when we gave the two halves conflicting evidence, the answer usually followed the half that had received less noise during lookup training.

[Full results](RESULTS.md) · [Design](DESIGN.md) · [Methods](METHODS.md) · [Raw records](results/) · [Synthetic corpus](https://huggingface.co/datasets/Perfect7613/domain-curvature)

## How we tested it

We trained 18 six-block decoders from scratch, with 20.56 million parameters each. A token at the start of each prompt tells the model which task to perform. We sampled lookup questions from 2,000 learned associations. For addition, we held out 941 ordered pairs. The model could still have seen those operands in reverse order.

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
| Unseen sum donor answer after swapping A | 46.99% | 41.23% |
| Unseen sum donor answer after swapping B | 42.87% | 50.54% |

Our primary measure asks how much more accuracy drops when we remove the assigned half. Averaging across both tasks and reversing the assignments gave 0.000 percentage points at reported precision. The three seed estimates were +0.056, -0.056 and 0.000. Accuracy was near its ceiling, so we could have missed changes in confidence.

In the conflict test the quieter lookup half won by 43.06 percentage points on average. The effect appeared in all three seeds. For held-out addition, the half assigned to addition lost by 6.71 points. Both tasks tended to favor the same physical half within a model. That leaves open a simpler explanation for the lookup result. Training may have given one half more influence across tasks.

The supervised router gave the intended half over 99.99% mean probability on each task. Copying A produced the donor lookup answer 69.20% of the time, compared with 27.35% for B. For addition those rates were 40.88% and 47.20%. The task token makes routing easy, and we only tested one assignment with the router.

## Why measure curvature?

[Noise Stability Optimization](https://arxiv.org/abs/2306.08553) connects small perturbations to a penalty on loss curvature. [Goodfire's weight-space study](https://arxiv.org/abs/2510.24256) asks how curvature relates to memorization. Here we perturb activations and estimate how sensitive output probabilities are to each half using the predictive Fisher. The finite noise level and the Fisher measurements leave the causal role of Hessian curvature unresolved.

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

We retained metrics and training curves only. Code and documentation were developed with AI assistance.
