#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ENV_PREFIX="${ENV_PREFIX:-$PWD/.envs/fame_td}"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  echo 'Set ENV_PREFIX to your existing fame_td environment, or run setup_env.sh to create a new environment.' >&2;exit 1
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "$ENV_PREFIX/bin/python" -u run.py "$@"
