#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH -J robust
#SBATCH -o logs/cont_final/%x-%A_%a.out

# Robustness evaluation of the saved final models (scripts/robustness_eval.py).
# Task 0 = HalfCheetah, 1 = Walker2d, 2 = ev_truck; the 8 agents run side by side.
#   sbatch -a 0-2 scripts/sbatch_robustness.sh
# Env vars: OUT (results folder), AGENTS (default all 8), EXTRA (more flags,
# e.g. --set noise, or --root DIR --variant NAME for ablation runs).
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
OUT=${OUT:-$BASE/robustness}
mkdir -p $OUT/logs
ID=${SLURM_ARRAY_TASK_ID:?submit as an array}
pids=(); names=()
for A in ${AGENTS:-a2c_nn a2c_gbrl ppo_nn ppo_gbrl awr_nn awr_gbrl terl_ppo terl_a2c}; do
    case $ID in
        0) ARGS="mujoco --env HalfCheetah-v4"; N=${A}_HalfCheetah ;;
        1) ARGS="mujoco --env Walker2d-v4"; N=${A}_Walker2d ;;
        2) ARGS="ev"; N=${A}_ev_truck ;;
    esac
    python scripts/robustness_eval.py $ARGS --algo $A --out $OUT ${EXTRA:-} > $OUT/logs/$N.log 2>&1 &
    pids+=($!); names+=($N)
done
rc=0
for i in "${!pids[@]}"; do wait ${pids[$i]} || { echo "${names[$i]} FAILED"; rc=1; }; done
exit $rc
