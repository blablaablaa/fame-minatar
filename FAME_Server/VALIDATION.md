# Package validation

Performed on 2026-11-24, on CPU with Python 3.12 and PyTorch 2.6.0+cpu. The supplied server environment targets Python 3.10. Conda creation and CUDA execution could not be exercised on this CPU test host; run the documented GPU smoke check on your server before the full queue.

## Passed

- Python source compilation/AST parsing; Bash syntax checks for setup, launch and Slurm example.
- Three end-to-end smoke pairs: seq0/seed1, seq2/seed2, seq4/seed3, seven tasks each, 2,100 training steps per pair, two distillation epochs. Initially tested with evaluation seed42, then all three pairs tested again with seeds42/43/44 and the pinned NumPy1.26.4, SciPy1.13.1, Matplotlib3.9.2, Pandas2.2.3, Gym0.26.2, tqdm4.67.1 and cloudpickle3.1.1 requirements.
- All three runs produced COMPLETE.json, pre/post checkpoints for every task, distillation-buffer files, evaluation JSON/CSV, eight PNG plot types and aggregate comparison tables.
- Saved data checked for scale>=.1, TD loss=raw loss/scale² and scaled TD RMS=raw TD RMS/scale. The return estimator became ready during each initial smoke pair, so this exercised estimated scaling, not just the initial scale.
- Post-training evaluate.py successfully reloaded and evaluated final checkpoints; diagnose.py generated its table and plots.
- Reissuing a completed matching run skipped training successfully.
- All six bundled environment files SHA256-match the pinned official repository commit.

## Six automated tests passed

1. Scale estimate agrees with the analytic reward/discount/return moments of a completed trace.
2. Zero rewards remain zero; floor.1 bounds TD loss amplification at100.
3. Censoring a partial trace creates no fictitious terminal return; task scale statistics reset.
4. Minibatch guard changes the effective scale without updating online sample counts.
5. All three requested sequence orders match the bundled official task list.
6. Two identical short seven-task training runs, with and without diagnostic checkpoint evaluation, produce **bitwise-equal fast and meta model tensors**. Their checkpoints load using weights_only=True, buffer files preserve binary states as uint8, and evaluation normalization matches100*raw/reference.

All six tests also passed with the pinned scientific dependencies.

These are execution, artifact and numerical-invariant checks. They do not establish the performance of a full3.5-million-step experiment, exact agreement with earlier Kaggle outcomes, or bitwise equality across machines. Smoke-test scores are intentionally not presented as research results.
