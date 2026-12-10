# FAME: discounted-accumulator TD-loss scaling

## Defaults and what runs

Default experiment: scalar MSE fast learner, **forward discounted-accumulator scale estimator**, task-boundary statistic resets, **floor0.1**, TD-only loss scaling. This is the alternative-estimator ablation, not a full SimbaV2 implementation.

Full launch trains **seq0/seed1, seq2/seed2, seq4/seed3**, sequentially. Each run contains all seven tasks and3.5M training interactions (500k/task). All three are independent initializations.

| Pair | Seven-task order |
|---|---|
| seq0 / seed1 | Breakout → Space Invaders → Breakout → Space Invaders → Space Invaders → Freeway → Breakout |
| seq2 / seed2 | Breakout → Space Invaders → Breakout → Freeway → Freeway → Breakout → Freeway |
| seq4 / seed3 | Freeway → Freeway → Space Invaders → Space Invaders → Breakout → Breakout → Freeway |

Defaults retain FAME's fast Adam LR1e-5, meta Adam LR1e-3, batch64, gamma.99, epsilon.1, BC coefficient1, warm-up50k, detection600 and200 meta epochs. **No baseline retraining or hyperparameter sweep is automatically scheduled.** Algorithm and experimental limitations are explained in `MATH_AND_DESIGN.md`.

## 1. Extract beside your existing package

Place this ZIP in the parent directory containing your current `FAME_Server` folder. Python can extract it without `unzip` or administrator access:

```bash
cd /path/to/your/RL_project
python -m zipfile -e FAME_Accumulator.zip .
cd FAME_Accumulator
```

Each ZIP extracts into its own directory. Neither package modifies the original `FAME_Server` or the other new package.

## 2. Reuse your working environment (recommended)

No additional dependency is required beyond the original server package. Point the launcher to the **existing** environment:

```bash
export ENV_PREFIX="/absolute/path/to/FAME_Server/.envs/fame_td"
"$ENV_PREFIX/bin/python" check_env.py
```

If these are sibling folders, this also works from inside the new package:

```bash
export ENV_PREFIX="$(cd ../FAME_Server/.envs/fame_td && pwd)"
```

Alternatively activate the working `fame_td` environment, then `export ENV_PREFIX="$CONDA_PREFIX"`. Do not set this to the base environment.

**Do not run an installer against an environment being used by your current experiments.** `launch.sh` only uses the chosen Python; it installs nothing. `setup_env.sh` refuses to reinstall into an existing environment.

### Fresh environment, only if needed

On the login node, with conda available:

```bash
unset ENV_PREFIX
bash setup_env.sh
export ENV_PREFIX="$PWD/.envs/fame_td"
```

This creates a new Python3.10 environment, installs PyTorch2.6.0 CUDA12.4 and `requirements.txt`. `CONDA_EXE=/path/to/conda bash setup_env.sh` selects a conda installation. `TORCH_INDEX=https://download.pytorch.org/whl/cu118` or `/cpu` selects another official wheel index **when creating a fresh environment**. An already working CUDA environment needs no reinstall. Downloads belong on your login node; training uses the bundled MinAtar environment offline, without ROMs/ALE.

## 3. Quick pipeline check on a compute node

```bash
bash launch.sh --smoke --device cuda:0 --output-root "$PWD/smoke_check"
```

The revised smoke default is **one pair, seq0/seed1**, seven tasks,2,100 training steps, two meta epochs, and **one evaluation seed42 with300 steps/game/stage**. It is deliberately much lighter than the original three-pair/three-evaluation-seed smoke. To test all three pairs, add `--runs 0:1 2:2 4:3`. Smoke scores are not research results.

Verify a `COMPLETE.json` appears under `smoke_check`. For numerical and integration tests:

```bash
"$ENV_PREFIX/bin/python" -m unittest discover -s tests -v
```

## 4. Launch the full queue

Use a second terminal/tmux session inside your allocated compute resources. For example:

```bash
tmux new -s fame_accumulator
cd /absolute/path/to/FAME_Accumulator
export ENV_PREFIX="/absolute/path/to/FAME_Server/.envs/fame_td"
bash launch.sh --device cuda:1 --output-root "$PWD/runs_accumulator_floor01"
```

**All three requested pairs train and evaluate automatically.** Detach with Ctrl-b then d; reattach with `tmux attach -t fame_accumulator`. GPU indices are relative to `CUDA_VISIBLE_DEVICES`; if your allocation exposes only one GPU, it is normally `cuda:0`. Choose an allocated device. Sharing a GPU shares compute even when memory use is small; no9-hour completion time is promised.

If using Slurm, edit account/partition/GPU/time options in `slurm_example.sh`, export `ENV_PREFIX` as above, and submit from this package directory. Its default output root is `runs_accumulator_floor01`. Tmux is not a replacement for a cluster allocation.

To train one pair only:

```bash
bash launch.sh --runs 2:2 --device cuda:1 --output-root "$PWD/runs_accumulator_floor01"
```

## 5. Outputs and evaluation

After **every task**, save fast/meta/target states before and after distillation; save fast optimizer state after distillation; and evaluate `fast_end`, `meta_before`, `meta_after` on all three games. Full evaluation uses seeds42/43/44,6,000 interactions per game/seed/stage and a300-step segment cap, using native rewards and greedy actions. Evaluation never updates scale statistics and its RNG is isolated from training.

Per-run outputs:

| Path | Meaning |
|---|---|
| `config.json`, `system.json`, `pip_freeze.txt` | Configuration, software/device metadata and task order |
| `checkpoints/task_00_pre.pt` … `task_06_pre.pt` | Full fast/meta/target weights, model architecture descriptions and scale state before distillation |
| `checkpoints/task_00_post.pt` … `task_06_post.pt` | Same after distillation, plus fast optimizer |
| `checkpoints/step_XXXXXXX.pt` | Intermediate snapshots every100k training interactions |
| `checkpoints/task_XX_distillation_data.npz` | Actual old/current state-action data used for meta training |
| `models/*Meta*.pt`, `models/*Fast*.pt` | Standalone weight dictionaries; use full bundles for architecture-aware loading |
| `logs/td.csv` | Raw TD residual MSE/RMS, optimized value loss, BC loss/activity, separate value/BC gradient norms, cosine, actual Adam update norm and estimator diagnostics |
| `logs/value_summary.json` | Counts/fractions of categorical target means outside or near support; zero labels for scalar MSE |
| `logs/episodes.csv`, `task_rewards.csv` | Raw rewards/returns, reset reasons, action counts and reward frequency |
| `logs/distillation.csv` |200-epoch old/current-buffer losses and epoch times |
| `events.jsonl` | Warm-up selection decisions, task transitions and diagnostic failures |
| `evaluation/task_XX/*.json` | Per-seed episode returns for each evaluated model stage |
| `evaluation/task_XX/*trace.npz` | Evaluation actions/rewards/Q-or-logit gap traces |
| `evaluation/latest_scores.csv`, `latest_seed42.csv`, `latest_overall.json` | Most recently evaluated task; may be an intermediate checkpoint |
| `evaluation/final_scores.csv`, `final_seed42.csv`, `final_overall.json` | Created only after evaluation of task7 |
| `plots/*.png` | Training returns, value/BC/scale/gradient curves, actual updates, estimator/categorical diagnostics, distillation, fast/meta comparisons and retention matrix |
| `status.json`, `heartbeat.json`, `console.log` | Live status/progress; heartbeat stage changes during long pauses |
| `COMPLETE.json` | Training, required evaluations and final plots completed successfully |

`mean_abs_q` and `mean_action_gap` are legacy column names: fast outputs are raw-unit Q-values; meta outputs are **action logits**, so their magnitudes are not directly comparable. Rows identify `output_semantics`.

At the output root, comparison CSVs show per-game and overall scores against your reported reproduction numbers for each completed pair, plus averages over completed pairs. The overall normalized score is the equal-weight mean of `100*raw_return/reference`, with references12.7/30.9/3.04. Those references are used **only for reporting**, never training. Seed42 results are saved separately for comparison with your older notebook; multi-evaluation-seed results use a different protocol. The stored reproduction values are your reported results, not a new matched server baseline or the paper's table. Three different sequence/seed pairs do not isolate random-seed variability at a fixed sequence.

## 6. Diagnose or re-evaluate without training

```bash
"$ENV_PREFIX/bin/python" diagnose.py --run-dir "/absolute/path/to/a/run_directory"
"$ENV_PREFIX/bin/python" evaluate.py --run-dir "/absolute/path/to/a/run_directory" --device cuda:1
```

Use `evaluate.py --tasks 5 6` for only the final two task checkpoints (zero-based task indices). The stored evaluation protocol is reused unless you explicitly request replacement. Checkpoint loading is architecture-aware for both scalar and categorical fast learners:

```python
from fame_server.evaluation import load_checkpoint
from fame_server.value_learning import model_from_bundle
b = load_checkpoint('/path/to/checkpoints/task_06_post.pt')
fast = model_from_bundle(b, 'fast', 'cuda:0')
meta = model_from_bundle(b, 'meta', 'cuda:0')
fast.eval(); meta.eval()
```

Checkpoints support evaluation/diagnosis. They are **not exact interrupted-training resume states**: DQN replay/environment/RNG/loop state is not fully persisted. Reissuing an identical completed run skips it. Incomplete run directories are protected; recover evaluation from saved task checkpoints or restart training in a new output root.

## Research scope

The original fast/meta selection heuristic, conditional early-task BC, recorded-action meta distillation and first-task meta skip are retained. The shared code's scalar/return-based control is checked against the original package on a short deterministic run. These packages do not silently change distillation balance or add game IDs. See `README_original.md` for the original package's provenance and inherited quirks, and `MATH_AND_DESIGN.md` for this extension's exact changes.

`VALIDATION.md` records the checks actually performed. CPU execution checks are not evidence of full-budget learning gains or of CUDA operation on your server. Run the short GPU check before full training.
