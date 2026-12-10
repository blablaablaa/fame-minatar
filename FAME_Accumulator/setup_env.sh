#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ENV_PREFIX="${ENV_PREFIX:-$PWD/.envs/fame_td}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
if [[ -x "$ENV_PREFIX/bin/python" ]]; then
  echo "Existing environment detected: $ENV_PREFIX"
  echo 'No packages were changed. Use check_env.py, or choose a new ENV_PREFIX for a fresh installation.'
  exit 0
fi
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
  CONDA_BIN="$CONDA_EXE"
elif command -v conda >/dev/null 2>&1; then
  CONDA_BIN="$(command -v conda)"
elif [[ -x "$HOME/miniforge3/bin/conda" ]]; then
  CONDA_BIN="$HOME/miniforge3/bin/conda"
elif [[ -x "$HOME/miniconda3/bin/conda" ]]; then
  CONDA_BIN="$HOME/miniconda3/bin/conda"
else
  echo 'Conda not found. Load your college conda module or export CONDA_EXE=/absolute/path/to/conda.' >&2
  exit 1
fi
"$CONDA_BIN" env create --prefix "$ENV_PREFIX" --file environment.yml -y
"$CONDA_BIN" run --no-capture-output --prefix "$ENV_PREFIX" python -m pip install --upgrade pip setuptools wheel
"$CONDA_BIN" run --no-capture-output --prefix "$ENV_PREFIX" python -m pip install --force-reinstall 'torch==2.6.0' --index-url "$TORCH_INDEX"
"$CONDA_BIN" run --no-capture-output --prefix "$ENV_PREFIX" python -m pip install -r requirements.txt
"$CONDA_BIN" run --no-capture-output --prefix "$ENV_PREFIX" python -m pip check
printf '\nEnvironment ready: %s\n' "$ENV_PREFIX"
printf 'Run: bash launch.sh --output-root "$PWD/runs_accumulator_floor01" --device cuda:0\n'
