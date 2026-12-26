# Reproduction notes

## Model and sampling

This is a controlled synthetic decoder experiment. Six pre-normalized causal attention blocks use RMSNorm, 8 heads of width 64, rotary positions and SwiGLU with intermediate width 1,536. The residual width is 512. The output is a single next-token distribution over 97 possible answers. The loss is applied only at the answer. All parameters begin from random initialization. It is a Llama-style experiment, with no Meta pretrained weights or tokenizer.

The two tasks share decimal digits, separators, answer vocabulary and length. A relation token identifies lookup or addition. Each of 1,000 updates samples 256 keys and 256 arithmetic pairs with replacement. Total per run is 512,000 prompts, or 4,096,000 input positions. The corpus is small and repeated. Lookup recall uses training keys. Addition has separate seen and held-out ordered pairs. The held-out set may contain a training pair in reversed order.

## Allocation

After block 3, A is coordinates 0–255 and B is 256–511. At every prompt position, each half gets independent Gaussian noise times its standard deviation. For half i the standard deviation equals 0.8 times the detached full-token RMS times sqrt(0.01 + 0.98 (1 - p_i)). Thus protected coordinates get 0.08 RMS, unprotected coordinates about 0.796 RMS, and uniform coordinates about 0.566 RMS. Since p_A + p_B = 1, the expected total noise energy is matched relative to clean activation energy. Absolute energy can differ as the model adapts. RMS depends on the full token and gradients do not propagate through that scale.

* plain skips perturbation.
* uniform uses equal probabilities.
* shuffle randomly protects one half per sampled example independently of domain.
* oracle protects A for lookup and B for arithmetic.
* reverse protects B for lookup and A for arithmetic.
* router is a supervised two-output linear map on normalized token states. It learns from next-token loss through noise scales and an auxiliary classification loss weighted 0.05. The relation token is visible. This is a noise controller, not a persistent mixture of experts.

Conditional on the clean state, the second-order Taylor contribution of small zero-mean noise is half the trace of the activation-loss Hessian times its noise covariance. The chosen amplitude is finite. This motivates the design but does not ensure the quadratic approximation is accurate. Evaluation uses predictive Fisher as a separate sensitivity diagnostic. No Hessian was directly estimated.

## Training and evaluation

AdamW, weight decay 0.1, betas (0.9, 0.95), gradient norm clipping at 1, peak LR 0.0007 with 5% linear warmup times cosine decay to 10%. CUDA BF16 autocast for training and FP32 parameters/evaluation. Training records include a curve of [step, training loss including auxiliary, lookup accuracy, seen sum accuracy, unweighted router loss]. Seeds pair initialization, example order and noise draws. GPU operations may vary between runs.

* Clean evaluation always removes the router and noise. The reported routing probabilities are diagnostics from clean states, meaningful only for the supervised arm.
* Mean replacement overwrites one half at **all eight positions** with the position-wise mean for that evaluation task. It uses no target information but is transductive. Redundancy, compensation and accuracy saturation can mask a dependency.
* Interchange replaces that half with activations from the previous example in the randomly ordered batch (with wraparound), within the same task. Success is the donor answer. Only distinct answers with both clean predictions correct enter the denominator. Competing halves create a conflict, so donor preference alone does not prove necessity.
* The Fisher estimate sums squared activation log-probability gradients across each half and all positions, with four output samples per prompt. High confidence can make this estimate unstable. Variance is averaged across coordinates and positions.
* reversal.csv uses signed raw A preference, positive for greater influence of A in oracle relative to reverse. RESULTS.md flips the arithmetic sign so positive means following the assigned specialist. Three paired seeds are descriptive; no significance claim is intended.

## Compute record

One Runpod NVIDIA H100 NVL with driver 595.112.13. Image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime. The exact training files matched the local SHA-256 values. JSON records store the runtime versions. Only metrics and training curves were exported, with no model checkpoints.

```
c9de44e3fd25e9ba07b1a45b45ca2c3dc8885c1dd88617550e2b9905a6960e31  train.py
7f824d946976e0f9a06ac8d5fd9b9dfa22aa282adb8fdaeaeebd992716b6c40d  data.py
8561551b9dfd113ebca6c13e67ff3d5b3231f5903241c11daede798ee55c8adc  dataset/examples.jsonl
```
