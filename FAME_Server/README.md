# FAME: server runs with task-specific TD-loss scaling (floor 0.1)

## What runs automatically

`bash launch.sh --output-root "$PWD/runs_floor01" --device cuda:0`

Trains these **three independent runs, sequentially on one GPU**. Each starts from scratch; sequences/seeds are not continued from one another.

| Run | Task order (each task = 500,000 environment steps) |
|---|---|
| seq0 / seed1 | Breakout → Space Invaders → Breakout → Space Invaders → Space Invaders → Freeway → Breakout |
| seq2 / seed2 | Breakout → Space Invaders → Breakout → Freeway → Freeway → Breakout → Freeway |
| seq4 / seed3 | Freeway → Freeway → Space Invaders → Space Invaders → Breakout → Breakout → Freeway |

Each run: seven tasks, **3.5 million training interactions**, 200 distillation epochs per later task, fast LR 1e-5, meta LR 1e-3, batch 64, epsilon .1, gamma .99. Full defaults are in `run.py: FULL`. No original-FAME baseline retraining is scheduled.

After **every task**, automatically:

1. Save fast/meta/target networks and scale statistics immediately before distillation.
2. Save those networks and the fast optimizer immediately after distillation; save separate fast/meta model weight files.
3. Evaluate `fast_end`, `meta_before`, and `meta_after` on all three games, with greedy actions and evaluation seeds **42, 43, 44**. Each game/seed gets **6,000 steps**, capped into segments of at most **300 steps**, matching the earlier notebook's seed42 protocol. These caps are evaluation resets, not true environment terminations; both are counted separately.
4. Save detailed episode scores, per-step action/reward/Q-gap evaluation traces, and regenerate plots.

The final result is the **task7 meta learner**. Final fast scores are also retained. Extra evaluations add wall time but do not consume the training interaction budget. The RNG-invariance integration test verifies that enabling these evaluations does not change the trained weights on its short CPU run.

## 1. Transfer and extract

Download `FAME_Server.zip` to your computer. Transfer it to a directory you own on the college server, for example:

```bash
scp FAME_Server.zip YOUR_USERNAME@YOUR_SERVER:~/
ssh YOUR_USERNAME@YOUR_SERVER
mkdir -p ~/rl_fame
cd ~/rl_fame
unzip ~/FAME_Server.zip
cd FAME_Server
```

Replace the login and server hostname. If the college has a shared project/scratch volume, use that instead of your home directory if its storage quota is larger. Keep several GB free per run; replay buffers also use RAM. The supplied scheduler example requests 24 GB RAM, one GPU, and four CPUs; adjust to college policy. No ROMs or Atari/ALE installation is needed: the original FAME MinAtar environment files are bundled and pinned.

## 2. Create the conda environment and install requirements

Use the college's existing Conda/Miniforge installation; do not install into its base environment.

```bash
# If conda is not already available, load your college's conda module,
# or source its existing installation; for example:
# source ~/miniforge3/etc/profile.d/conda.sh

bash setup_env.sh
```

This creates **`FAME_Server/.envs/fame_td`**, with Python **3.10**, installs PyTorch **2.6.0 + CUDA 12.4** wheels, then the pinned `requirements.txt`. It does **not** install upstream's large legacy requirements (which contain the unavailable `ale-py==0.7.3` pin). NumPy is pinned below 2 for this legacy environment wrapper. The wrapper is called directly using its original reset/step API; Gym 0.26 wrappers/checkers are not applied. Gym prints its standard maintenance warning on import, even with NumPy 1.26; that message alone is not a failed installation.

If conda lives elsewhere:

```bash
CONDA_EXE=/absolute/path/to/conda bash setup_env.sh
```

To choose a different environment directory, set `ENV_PREFIX` for both setup and every later launch. Do not point it at another project's environment.

```bash
export ENV_PREFIX="$HOME/conda_envs/fame_td"
bash setup_env.sh
```

Check on an **allocated GPU compute node**, not a login node:

```bash
nvidia-smi
.envs/fame_td/bin/python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

If using a custom `ENV_PREFIX`, substitute `"$ENV_PREFIX/bin/python"`. A working NVIDIA driver compatible with the wheel is required; installing a system CUDA toolkit is normally unnecessary. If college drivers support CUDA 11.8 but not the default wheel, reinstall with the official alternative index:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu118 bash setup_env.sh
```

For an intentional CPU-only installation: `TORCH_INDEX=https://download.pytorch.org/whl/cpu bash setup_env.sh`; then launch with `--device cpu`.

## 3. Run a short pipeline check first

From the extracted package directory, inside your GPU allocation:

```bash
bash launch.sh --smoke --output-root "$PWD/smoke_check" --device cuda:0
```

This runs all three pairs with **2,100 training steps each**, two distillation epochs, 600 evaluation steps per game/seed, and the same seven-task ordering. It exercises checkpoint writing, evaluation, and plots. Its performance scores are not research results. Verify three `COMPLETE.json` files:

```bash
find smoke_check -name COMPLETE.json
```

Unit/integration tests (optional, CPU):

```bash
.envs/fame_td/bin/python -m unittest discover -s tests -v
```

## 4. Launch all three full runs

### Dedicated server or an already allocated persistent GPU shell

Use tmux to survive disconnects:

```bash
tmux new -s fame
cd ~/rl_fame/FAME_Server
set -o pipefail
bash launch.sh --output-root "$PWD/runs_floor01" --device cuda:0 2>&1 | tee full_launcher.log
```

Detach with **Ctrl-b, then d**. Reattach with `tmux attach -t fame`. On a shared scheduled cluster, tmux does not replace a GPU allocation: submit a batch job instead.

### Slurm cluster

Edit `slurm_example.sh` for your college's account, partition, GPU request syntax, and allowed time limit. Submit **from this package directory**:

```bash
sbatch slurm_example.sh
```

The example requests one GPU, four CPUs, 24 GB RAM, and 48 hours. Actual runtime depends on the server and may exceed a requested allocation; the code does not promise a duration. The full three-run queue is sequential. If the server exposes an allocated GPU as device 0, keep `cuda:0`; the code honors `CUDA_VISIBLE_DEVICES`.

To run a single pair, or divide pairs across separate allocated jobs:

```bash
bash launch.sh --runs 0:1 --output-root "$PWD/runs_floor01" --device cuda:0
bash launch.sh --runs 2:2 --output-root "$PWD/runs_floor01" --device cuda:0
bash launch.sh --runs 4:3 --output-root "$PWD/runs_floor01" --device cuda:0
```

These commands are examples of **separate jobs**, not instructions to run three concurrent processes on the same GPU. Default launch already runs all three. Never launch the default command concurrently with a single-pair command using the same root.

## 5. Monitor and read results

Progress includes distillation epoch 1, every 10 epochs, and the final epoch. The training environment progress bar pauses during distillation/evaluation; the explicit stage logs show what is running. Per-run `heartbeat.json` is updated about every 30 seconds during training/distillation (and at evaluation stage start), and `console.log` records output. During evaluation, per-game result lines indicate progress; the training heartbeat is not a GPU liveness monitor.

```bash
tail -f runs_floor01/seq0_seed1_task_floor0.1/console.log
cat runs_floor01/seq0_seed1_task_floor0.1/heartbeat.json
cat runs_floor01/seq0_seed1_task_floor0.1/status.json
```

Each run has:

| Location | Contents |
|---|---|
| `config.json`, `system.json`, `pip_freeze.txt` | Exact training/evaluation configuration, sequence, software and device metadata |
| `checkpoints/task_00_pre.pt` … `task_06_pre.pt` | Fast, meta and target states before each distillation; scaler state |
| `checkpoints/task_00_post.pt` … `task_06_post.pt` | Same after distillation, plus fast optimizer state |
| `checkpoints/step_XXXXXXX.pt` | Additional snapshots every 100,000 steps, excluding task boundaries which already have snapshots |
| `checkpoints/task_XX_distillation_data.npz` | Actual state/action examples supplied to distillation, before buffers are merged/cleared; binary states stored losslessly as uint8 |
| `models/FAME_seq_N_Meta6.pt` / `Fast6.pt` | Final model weight dictionaries; earlier task models also saved |
| `logs/td.csv` | Raw/scaled TD RMS, scale and estimator terms, component losses, BC active flag, total pre-Adam gradient norm, reward frequency |
| `logs/episodes.csv`, `task_rewards.csv` | Raw training episode returns, censoring/reset reason, task reward frequency/action counts |
| `logs/distillation.csv` | Old/current-buffer losses, epoch time and update counts |
| `events.jsonl` | Warm-up selection decisions, candidate scores/episode counts, task and diagnostic events |
| `evaluation/task_XX/*.json` | All per-seed scores and episode lists for fast/meta before/meta after |
| `evaluation/task_XX/*_trace.npz` | Per-step evaluation action, reward, done, selected Q and action gap |
| `evaluation/evaluation_summary.csv` | Every task/game/stage, averaged over evaluation seeds |
| `evaluation/final_scores.csv` | Final meta scores averaged over evaluation seeds |
| `evaluation/final_seed42.csv` | Final meta scores with seed42 only, for comparison with the earlier notebook |
| `evaluation/final_overall.json` | Overall mean normalized score, both multi-seed and seed42 versions |
| `plots/*.png` | Training returns; scales/TD/BC/gradient; estimator terms; distillation losses; fast-vs-meta raw/normalized evaluation; retention matrix; action entropy |
| `TRAINING_COMPLETE.json` | Training finished, possibly before diagnostic retry completes |
| `COMPLETE.json` | Training, required checkpoint evaluations, and final plotting all succeeded |

At the output root, `comparison_per_game.csv`, `comparison_overall.csv`, `average_per_game.csv`, and `average_overall.csv` compare the new results with **your reported reproduction** scores:

| Pair | Breakout | Space Invaders | Freeway |
|---|---:|---:|---:|
| seq0 / seed1 | 12.90 | 20.83 | 0.95 |
| seq2 / seed2 | 13.56 | 15.82 | 2.70 |
| seq4 / seed3 | 13.02 | 21.03 | 1.75 |

These are stored in `fame_server/report.py`; they are your reproduction numbers, **not the paper's per-game scores**. Compare `eval_seed42` rows with the old notebook. The multi-evaluation-seed protocol is reported separately. Averages include only pairs with completed new results; check `n_pairs` or `game_run_entries` before treating them as the complete three-pair result. Different sequences and training seeds are coupled in these three runs, so this is not a clean estimate of seed variability at a fixed sequence. Evaluation-seed standard deviation is not training-run uncertainty.

## 6. Diagnose checkpoints after training

Regenerate plots and an explicit per-task fast/meta comparison table:

```bash
.envs/fame_td/bin/python diagnose.py \
  --run-dir runs_floor01/seq0_seed1_task_floor0.1
```

Re-evaluate all available task checkpoints, without training:

```bash
.envs/fame_td/bin/python evaluate.py \
  --run-dir runs_floor01/seq0_seed1_task_floor0.1 --device cuda:0
```

`--tasks 5 6` evaluates only tasks 6 and 7 (zero-based indices). Evaluation uses the stored protocol by default. To intentionally replace it, use `--eval-seeds ... --budget ... --cap ... --replace-evaluation`; this clears the old evaluation outputs and evaluates every available task. Copy the run directory first if you want to retain both protocols.

For a Freeway failure:

- **Weak fast_end at the end of its own training task:** inspect reward frequency, returns, actual BC active flag, action repetition/entropy, raw/scaled TD errors and scale readiness. The policy is already weak before transfer into meta.
- **Strong fast_end but weak meta_after:** compare distillation data, current-buffer loss, meta_before/meta_after, and action traces. This locates a transfer problem; fast and meta have different objectives, so it is not by itself proof of a distillation bug.
- **Good meta_after on Freeway, then lower scores after another task:** identifies a retention loss in the meta policy. The pre/post evaluations show where it occurs.
- Task1 meta is still random: the inherited training logic does not update meta after task1. Do not interpret its low score as a new failure introduced by scaling.

For a saved bundle, e.g. from another script:

```python
import torch
from fame_server.models import CNN
from fame_server.evaluation import load_checkpoint
b = load_checkpoint('runs_floor01/seq0_seed1_task_floor0.1/checkpoints/task_06_post.pt')
model = CNN(b['in_channels'], b['num_actions'])
model.load_state_dict(b['meta'])  # or b['fast']
model.eval()
```

The final checkpoints contain diagnostic state and the fast optimizer, **not a complete exact-resume state**. They omit training environment RNG/state, full DQN replay, loop-local variables and full training RNG snapshots. Restarting training from them would not exactly continue the interrupted run. Completed runs are skipped when the identical command is reissued; incomplete directories are protected against overwrite. Recover their evaluations with `evaluate.py`; restart training into a **new output root**. Exact training resumption is not advertised.

## 7. What is normalized, exactly?

### Training loss

Raw rewards, Bellman targets and Q-values remain in original game units. No reward centering or negative survival reward is added.

For the current **task occurrence**, maintain running population moments of rewards `r`, continuation discounts `c = gamma * (1 - done)`, and discounted reward-to-go `G`. Returns are calculated backwards from **observed terminal episodes only**; partial traces at resets/task switches are discarded rather than inventing a terminal return.

```
raw_scale = sqrt( Var(r) + Var(c) * E[G²] )
```

Use scale1 until at least256 reward observations and32 return observations. Afterwards smooth the floored estimate in log space, with smoothing .01. The effective scale is the maximum of the smoothed scale, floor **.1**, and the raw replay-batch reward standard deviation. It is a detached scalar.

```
L_total = mean(TD_error²) / effective_scale² + lambda * L_BC
```

The maximum **TD loss/gradient multiplier at the same parameters and same batch** is100 at scale.1. Adam can compensate for much of a common scalar gradient multiplier; this is not a guarantee of100× parameter movement. Scaling also changes the TD-to-BC balance when BC is active, and changes over time interact with optimizer history.

The estimator resets at **each task boundary**, even if the same game repeats. Therefore this is per-task normalization, **not three persistent game-specific scalers**. This preserves the working notebook's `mode='task'` behavior. Detection interactions contribute to the estimator as in that notebook. This is an empirical return-based scale estimate, not expert-score normalization or a guarantee that all games will reach equal performance.

BC is conditional: it is enabled only when the warm-up selector chooses Meta and the current task is within its first50,000 steps. `bc_active` and `events.jsonl` provide an exact answer for every run. The separate end-of-task distillation is not disabled by `td_only`.

### Evaluation scores

For each game: `normalized_percent = 100 * mean_raw_return / reference`.
References: Breakout12.7, Space Invaders30.9, Freeway3.04, from the official repository's `MinAtar/plot_minatar_random.py` DQN normalization constants at the pinned commit. Overall score is the arithmetic mean of these **three percentages**. It is a reporting transform; these constants never enter training. It is not percent agreement with the paper's FAME scores, and there is no clipping at100%. Mean raw return across games is saved for completeness but is not the scale-balanced aggregate.

## Provenance and changes

Paper: https://arxiv.org/abs/2603.00903

Official source: https://github.com/datake/FAME

Pinned upstream commit: `d16f006102d2783b483aac6a350835eb4bd051b9`.

Environment source files are bundled unchanged under `vendor/minatar/`; see `PROVENANCE.json` for SHA256 hashes. Upstream attribution/comments are retained. The inspected repository did not provide a root license; no license grant for its code is asserted by this package.

The network/replay/trainer/scaler are extracted from the working `fame_task_specific_td_scaling.ipynb`, rather than replacing your tested loop with a different RL implementation. The server adapter adds logging/checkpoints/evaluations, packaging and deterministic action-space seeding. The core behavior retains the notebook's warm-up heuristic (including random initial-Q proxy comparison), recorded-action distillation, meta optimizer recreation per distillation, target synchronization schedule, first-task meta skip, and its raw legacy EMA-return trace. New episode CSVs correctly distinguish reset/censored traces; the inherited EMA trace may carry a partial episode over a task boundary. These inherited choices merit investigation, but silently changing them would confound this experiment.

The action-space RNG is explicitly seeded, unlike the old wrapper's unseeded `Discrete` space. Python/NumPy/PyTorch are seeded per run, CUDA deterministic settings are requested, TF32 is disabled, and CPU thread count defaults to1. Results need not numerically match earlier Kaggle scores because action RNG, hardware and library versions differ. All three server runs use the same settings; evaluation RNG is isolated from training RNG. Do not claim bitwise reproducibility across platforms.

## Verification

See `VALIDATION.md` for the actual package checks performed before delivery. These short pipeline runs verify execution and artifacts, **not** the full3.5M-step learning outcome or performance on your college GPU.

PyTorch wheel command reference: https://pytorch.org/get-started/previous-versions/ (v2.6.0).
