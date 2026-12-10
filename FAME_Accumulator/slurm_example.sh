#!/usr/bin/env bash
#SBATCH --job-name=fame_td
#SBATCH --output=fame-%j.log
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
# Set the partition/account/time/GPU syntax to your college's policy before submitting.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the extracted FAME_Server directory}"
bash launch.sh --output-root "$PWD/runs_accumulator_floor01" --device cuda:0
