#!/bin/bash
#SBATCH --job-name=config_sweep
#SBATCH --account=rrg-jbpoline
#SBATCH --array=0-34%20
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --output=logs/%x_%A_%a.out

cd ~/links/projects/rrg-jbpoline/chaliv/rotation_1/CVAE_v1

CONFIG=$(printf "02_configs/config_%02d.yaml" "$SLURM_ARRAY_TASK_ID")
echo "Task $SLURM_ARRAY_TASK_ID -> $CONFIG"
uv run --no-sync main.py --config "$CONFIG"