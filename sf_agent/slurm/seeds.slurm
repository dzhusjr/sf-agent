#!/bin/bash -l
# One job per seed. Default is seed 0 only; ask for more with --array:
#   sbatch slurm/seeds.slurm configs/lstm_aux.yaml
#   sbatch --array=0-2 slurm/seeds.slurm configs/final_prio.yaml
#   sbatch slurm/seeds.slurm configs/lstm_aux.yaml aux.coef=0.1 run_name=lstm_aux_c0.1
#SBATCH --job-name=sf-seeds
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=36
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
CONFIG=${1:?usage: sbatch slurm/seeds.slurm <config> [key=value ...]}
shift
source vsc/env.sh
# n_envs comes from the config (base.yaml: 16)
python train.py -c "$CONFIG" --seed "$SLURM_ARRAY_TASK_ID" --set train.device=cpu "$@"
