#!/bin/bash
# Run hyperparameter tuning (python tune.py, settings in tune_config.yaml) as a
# SLURM job. Submit from the repository root with: mkdir -p logs && sbatch tune_job.sh
# The study is stored in SQLite, so resubmitting with the same study_name adds
# trials to it, and a job that hits its time limit loses only the trial in progress.
#SBATCH --job-name=tune_small_utility_tvae
#SBATCH --account=rrg-jbpoline
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out

cd ~/links/projects/rrg-jbpoline/chaliv/rotation_1/custom_TVAE
uv run tune.py --config tune_config.yaml
