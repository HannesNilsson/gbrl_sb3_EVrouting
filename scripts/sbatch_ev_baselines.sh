#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 4
#SBATCH -t 08:00:00
#SBATCH -J ev_base
#SBATCH -o logs/ablation/%x-%j.out

# Non-learning ev_truck baselines (scripts/ev_baselines.py): the fixed rule,
# the GA-tuned rule and the rollout planner, on the agents' year-round protocol.
#   mkdir -p logs/ablation && sbatch scripts/sbatch_ev_baselines.sh
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
set -e
python scripts/ev_baselines.py eval --policy rule
python scripts/ev_baselines.py tune --episodes 400 --generations 30 --pop 32
python scripts/ev_baselines.py eval --policy rule_ga
python scripts/ev_baselines.py eval --policy rollout
python scripts/ev_baselines.py summary
