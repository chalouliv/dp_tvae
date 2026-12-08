#!/bin/bash
#SBATCH --job-name=config_sweep_10_small
#SBATCH --account=rrg-jbpoline
#SBATCH --array=0-34
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --output=logs/%x_%A_%a.out

cd /home/chaliv/links/projects/rrg-jbpoline/chaliv/rotation_1/custom_TVAE

CONFIG=$(printf "n10_configs/config_%02d.yaml" "$SLURM_ARRAY_TASK_ID")
echo "Task $SLURM_ARRAY_TASK_ID -> $CONFIG"
uv run --no-sync main.py --config "$CONFIG"