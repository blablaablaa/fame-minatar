# Discounted-accumulator TD-loss scaling: exact experiment

## Attribution and scope

Inspired by the reward-accumulator variance/max guard of SimbaV2, *Hyperspherical Normalization for Scalable Deep Reinforcement Learning*, ICML2025, Section4.3, equations17–19: https://proceedings.mlr.press/v267/lee25u.html and https://arxiv.org/pdf/2502.15280.

This package borrows its **online statistic**, not its complete architecture or reward-scaling implementation. Our rewards, Bellman targets and Q-values remain in native units. We divide the TD squared-error loss by a detached scalar squared.

## Statistics

For each actual environment transition, including warm-up detection:

1. Update the discounted **past-reward accumulator** `A <- gamma*A + r`.
2. Feed A into float64 Welford population moments.
3. Maintain `Amax <- max(Amax, abs(A))`.
4. Update the legacy raw reward/discount/completed-return moments for diagnostic comparison.
5. Reset A to zero after a terminal transition. An explicit reset/censored detection segment also resets A, but not its moments/max within the current task.

A is not a Monte Carlo return-to-go. It is available immediately and requires no future reward information.

For the current task occurrence:

```
s_raw = max(sqrt(Var(A) + 1e-8), Amax / B)
B = 10
```

B is a dimensionless scale-budget hyperparameter, **not an expert score**. The maximum guard prevents zero variance from collapsing the proposed scale when the accumulator stays at a large value. The running maximum can also remain dominated by an outlier; this adaptation does not remove that limitation.

## Readiness, smoothing and effective scale

Scale starts at1. After256 accumulator observations (not32 completed returns), it becomes ready. Thus the estimator and its readiness differ from the prior return-based variant. The old `min_returns` field remains only for the return-based control; it is ignored by this estimator.

```
log_s <- log_s + .01 * (log(max(.1, s_raw)) - log_s)
s_eff = max(.1, exp(log_s), std(raw_rewards_in_current_replay_batch))
```

Statistics, Amax and smoothed scale reset at **every task boundary**, even on consecutive repetitions of Freeway. No persistent named-game scale is assumed. `reset_trace` only clears the partial episode and A, not the current task's moments/max.

## Learning objective

```
y = r + gamma*(1-done)*max_a Q_target(next_state,a)
L_raw = mean((Q_fast(state,action) - y)^2)
L_total = L_raw/s_eff^2 + lambda*KL(meta_action_probs || fast_action_probs)
```

BC remains conditional on the inherited Meta warm-up selection and first50k task steps. Separate end-of-task meta training is unchanged. Scaling can affect BC's relative influence and Adam's optimizer history; the loss multiplier is not the actual parameter-step multiplier.

Zero rewards remain zero: no reward mean is subtracted, no reward offset is introduced, and no normalization-induced negative survival reward is created.

## Controls

Default launch uses `--value-loss mse --estimator forward_accumulator --floor .1`. The same package also accepts:

```
bash launch.sh --estimator return_based --output-root "$PWD/runs_return_based_control" --device cuda:1
bash launch.sh --estimator none --output-root "$PWD/runs_unscaled_control" --device cuda:1
```

These are optional separate queues, not automatically run. Do not substitute `--estimator return_based` and call it the accumulator experiment. All settings are recorded in config.json. `--accumulator-bound` changes B; `--floor` changes the loss floor. Avoid selecting these using final test returns and then presenting the selected test result as an unbiased comparison.

## What would constitute useful evidence?

Compare against the existing return-based TD-only run for each paired sequence/seed. Inspect reward frequency, readiness, effective scales, BC/value gradient ratios, and actual Adam update norms. Compare fast-end and meta-after separately: improving acquisition does not establish improved transfer or retention. Expert-reference normalization is only the final reporting transform.
