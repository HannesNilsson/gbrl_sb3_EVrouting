#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 40
#SBATCH -t 12:00:00
#SBATCH -J mg_tune
#SBATCH -o logs/minigrid/%x-%A_%a.out

# TERL search on MiniGrid (minigrid_bench.py tune): array 0 = terl_ppo,
# 1 = terl_a2c; WORKERS processes share one optuna study, TRIALS each.
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
AGENT=$([ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ] && echo terl_ppo || echo terl_a2c)
mkdir -p minigrid_tune/logs
for W in $(seq 0 $(( ${WORKERS:-8} - 1 ))); do
  python scripts/minigrid_bench.py tune --agent $AGENT --worker $W \
      --n_trials ${TRIALS:-5} > minigrid_tune/logs/${AGENT}_w$W.log 2>&1 &
  sleep 20   # stagger the study creation on the shared sqlite file
done
wait
tail -n 2 minigrid_tune/logs/${AGENT}_w*.log
