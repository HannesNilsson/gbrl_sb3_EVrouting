#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 4
#SBATCH -t 08:00:00
#SBATCH -J ev_base_cb
#SBATCH -o logs/ablation/%x-%A_%a.out
# GA-tuned rule at battery-wear price c_b = 75 (task 0) and 300 (task 1),
# for the degradation-cost sensitivity (sensitivity_cb/).
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
CB=$([ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ] && echo 75 || echo 300)
OUT=$BASE/sensitivity_cb/cb$CB/baselines
set -e
python scripts/ev_baselines.py eval --policy rule --env_override "{\"c_b\": $CB.0}" --out $OUT
python scripts/ev_baselines.py tune --episodes 400 --generations 30 --pop 32 --env_override "{\"c_b\": $CB.0}" --out $OUT
python scripts/ev_baselines.py eval --policy rule_ga --env_override "{\"c_b\": $CB.0}" --out $OUT
python scripts/ev_baselines.py summary --out $OUT
