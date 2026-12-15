#!/bin/bash
# Challenge 2.5 training data on a SLURM cluster: one array task per CPU, 1-4.5 GB each.
# 17 samples x 20 specimen seeds x 10 frames = 3400 frames of 16 patches (NXem .nxs files), about 150 CPU hours.
#   sbatch slurm_array.sh                      (edit the partition / account lines for your cluster)
#SBATCH --job-name=hrtem-desc
#SBATCH --array=0-99
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
##SBATCH --partition=standard
##SBATCH --account=your_account
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
source ./env.sh                                        # EDMORE path and the Python environment (setup.sh writes it)
python generate_training.py --out "${OUT:-data}" --task-id "$SLURM_ARRAY_TASK_ID" --n-tasks "$SLURM_ARRAY_TASK_COUNT"
