#!/bin/bash -l
# After the final runs: evaluates every model in runs_final on all 12 opponents -> runs_final/eval_summary.csv
#   sbatch slurm/eval_final.slurm
#SBATCH --job-name=sf-eval
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=36
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
source vsc/env.sh
python tools/eval_all.py --runs runs_final --rounds "${1:-100}" --workers 32 --all-opponents
