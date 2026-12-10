# Validation performed before delivery

Date:2026-11-25. CPU host, Python3.12, PyTorch2.6.0+cpu and the pinned scientific requirements. The server environment targets Python3.10. No full3.5M-step experiment or college CUDA run was performed here.

## End-to-end checks

- Both default methods completed short runs for seq0/seed1, seq2/seed2 and seq4/seed3: six runs in total, seven tasks and2,100 training interactions per run.
- Every run produced COMPLETE.json, seven pre/post task checkpoints, seven distillation-data files, intermediate snapshots, all63 per-seed task/stage/game evaluations, ten PNG figures, native/reference-normalized final scores and comparison aggregates.
- Accumulator runs exercised readiness and verified scale>=.1 and value loss=raw MSE/scale².
- HL-Gauss runs verified that the applied scale is1, optimized value loss is categorical CE, all logged numeric values and Adam update norms are finite, and no sampled cumulative target clipping was observed in these short runs.
- Full checkpoint-based HL-Gauss evaluation was rerun successfully using evaluate.py. diagnose.py generated its table/plots from saved accumulator results.
- setup_env.sh detected an existing environment and exited without modifying packages. Bash syntax and Python compilation were checked.

## Numerical and integration suite:18 tests passed

The two packages share byte-identical learning modules and tests; CLI defaults differ. The suite covers the legacy return scale, accumulator moments/readiness/resets/max guard/serialization, all selected task orders, integrated Gaussian labels against an independent SciPy CDF reference, extreme/boundary/zero labels, affine encoding invariance, exact CE logit gradients, detached targets, correct six-action expected-Q decoding, frozen meta during action BC, architecture-aware checkpoint round trips, and fixed-batch value learning at LR1e-5.

Two seven-task HL-Gauss runs with diagnostic evaluation enabled/disabled produced bitwise-identical fast and meta tensors. The analogous scalar test also passed. A separate scalar/return-based short control matched the original FAME_Server package's final fast, meta and target tensors bitwise after seven tasks, checking that the shared adapter preserved its baseline learning logic.

See VALIDATION_RESULTS.json for per-run artifact counts. These checks establish execution and numerical invariants, not final learning performance, the optimal hyperparameters or cross-machine bitwise reproducibility.
