# HL-Gauss FAME: math, interfaces and controlled choices

## Attribution and scope

Adapted from *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*, ICML2024 Oral, Sections3.1 and3.2: https://arxiv.org/abs/2403.03950 and https://brosa.ca/research/stop-regressing/.

We encode the **scalar one-step Bellman target** as a smoothed histogram. This is HL-Gauss, not C51's projection of a bootstrapped return distribution. FAME's scalar meta action-logit network and recorded-action distillation are retained.

## 1. Raw-unit scalar Bellman target

The target is unchanged:

```
y = r + gamma*(1-done)*max_a Q_target(s_next,a)
```

Target-network computation is under no_grad. Native rewards are stored and evaluated directly. No reward centering, clipping, symlog, per-game expert scale, reward shift or negative survival reward is introduced.

## 2. Categorical fast and target heads

The CNN encoder remains Conv(7→32,3x3), ReLU, Linear(2048→256), ReLU. Replace its final6-output layer by a6*K-output layer, reshaped to [batch, actions, bins].

Default:

```
K = 301
z_j = -120 + j * 0.8,  j = 0,...,300
Delta = 0.8
sigma = 0.75 * Delta = 0.6
```

For each action, `p_j=softmax(logits_over_bins)_j`, and:

```
Q(s,a) = sum_j p_j(s,a) * z_j
```

**The bin softmax axis is the last dimension.** Greedy/epsilon-greedy action selection, warm-up evaluation and target maximization use these **six expected Q-values**. They never choose among1806 logits as if those were actions.

The common symmetric raw-unit support is our MinAtar adaptation. It avoids choosing per-game ranges from expert returns. It also avoids the large optimistic initialization caused by a uniform distribution over a positive-only support. Output weights use normal std1e-3 and zero biases, giving near-uniform bin probabilities and initial expected Q-values near zero, rather than initializing all actions near half of a positive support's maximum.

This is not a proof that all future values fit inside the support. In particular, Space Invaders can award multiple alien kills in one step, so the code does not falsely assume every reward is at most1 or claim a universal100 return bound. Fixed support and bin count are explicit hyperparameters.

## 3. Gaussian histogram target

Bin edges are halfway between centers, with outer edges half a bin beyond the first/last center:

```
e_j = v_min - Delta/2 + j*Delta, j=0,...,K
```

For label encoding only, clamp y into `[v_min,v_max]`, giving yc. Integrate a Gaussian centered on yc:

```
m_j = Phi((e_{j+1}-yc)/sigma) - Phi((e_j-yc)/sigma)
q_j = m_j / sum_k m_k
```

Finite-interval normalization ensures nonnegative labels summing to1, including at boundaries. erfc branches avoid subtracting two numbers close to1 in positive Gaussian tails. All labels are detached. This is integrated Gaussian mass, not a Gaussian density sampled at bin centers.

The optimized value loss is:

```
L_HL = -mean_batch sum_j q_j*log_softmax(selected_action_logits)_j
```

For batch sizeN:

```
dL/dlogit_{b,j} = (p_{b,j}-q_{b,j})/N
```

These logit-gradient coordinates are bounded. Full network parameter gradients also depend on the logit Jacobian and are **not** thereby globally bounded. Classification does not make the entire algorithm invariant to reward rescaling. Consistently rescaling targets, support and sigma preserves target labels; changing rewards without changing the fixed support is different.

Interior encoded expectations approximate scalar targets very closely. Finite support and boundary truncation can bias the encoded expectation near edges. Zero's symmetric target distribution has expected value approximately zero to floating-point precision; labels spanning negative bins are not negative environment rewards.

## 4. Separate action BC and meta distillation

The meta learner remains the original scalar CNN, output shape[batch,6], trained by NLL/CE on recorded actions. The random warm-up candidate also remains the original scalar CNN.

During conditional Meta warm-up:

```
teacher = softmax(meta_action_logits, axis=actions)  # detached
student = softmax(expected_Q_fast, axis=actions)
L_BC = mean KL(teacher || student)
L_total = L_HL + lambda*L_BC
```

This action softmax is distinct from the301-bin softmax. We do not put a categorical value head on meta or apply Gaussian labels to action cloning. Meta experiences/selection rules and distillation sampling remain unchanged.

## 5. Default isolates HL-Gauss from our TD scale

Default is `--value-loss hl_gauss --estimator none`. The effective loss scale is1, so no existing1/s² factor is applied. Raw TD residual MSE/RMS are still logged as diagnostics:

- `loss_raw`: mean raw-unit squared residual, **not** the optimized HL loss.
- `loss_value_unscaled`: HL cross-entropy.
- `loss_td`: the optimized value component (same as cross-entropy when scaling is disabled).
- `label_entropy`: H(q), the nonzero minimum of cross-entropy when p=q.
- `value_kl`: cross-entropy minus H(q), so zero is the appropriate matching limit.
- `value_bin_entropy`: entropy across value bins, not action entropy.

The full raw residual and CE curves must not be interpreted as the same objective.

Fast LR remains1e-5, Adam settings remain FAME's defaults, lambda remains1, and the interaction budget is unchanged. The cited paper uses different optimizer hyperparameters in its Atari implementation (classification LR2.5e-4), so this is a controlled FAME adaptation, not an exact reproduction of its Atari agent. The optimizer and BC may need tuning later; equal numeric lambda does not imply equal gradient balance after changing the value loss. The package logs value/BC gradient norms, their cosine, and actual Adam update norms for this reason. `--fast-lr` and `--bc-weight` make deliberate changes explicit; they are not swept automatically.

## 6. Support diagnostics and failure interpretation

Every categorical training batch contributes to cumulative counts of target means outside support and within3*sigma of an edge. Sampled CSV diagnostics include target min/max, batch/cumulative clipping fraction, and encoded-mean bias. Every task writes `logs/value_summary.json`. A nonzero sampled clipping fraction is also recorded in events.jsonl.

If clipping is substantial, do not present the result as an unrestricted raw-value experiment. Investigate/widen support and rerun under a new output root, or design a separately declared value transform. Do not silently expand support mid-training: that changes what the existing head's parameters mean. Increasing bin count can preserve resolution when widening a range, at additional head size/compute cost.

## 7. Useful controlled alternatives (not automatically run)

**Head-matched MSE control** uses identical categorical architecture, support, initialization and expected Q-values, but optimizes scalar MSE. This helps separate effects of the loss from effects of a larger head:

```bash
bash launch.sh --value-loss mse_categorical --estimator none \
  --output-root "$PWD/runs_categorical_mse_control" --device cuda:1
```

**Scalar unscaled FAME control**:

```bash
bash launch.sh --value-loss mse --estimator none \
  --output-root "$PWD/runs_scalar_mse_control" --device cuda:1
```

**HL-Gauss plus return-based loss scaling**, only as a separately labeled combination after the unscaled experiment:

```bash
bash launch.sh --value-loss hl_gauss --estimator return_based --floor .1 \
  --output-root "$PWD/runs_hlgauss_plus_return_scale" --device cuda:1
```

That last command divides categorical CE by s²; it is our additional combination, not the default paper-derived value objective.

Keep every queue's output root separate. The larger categorical head changes capacity and optimization even when the encoder and task budget match. None of these changes guarantees improved final meta performance: the inherited fast-to-meta transfer gap is explicitly still measured at every task.
