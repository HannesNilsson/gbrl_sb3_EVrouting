#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 24:00:00
#SBATCH -J mujoco
#SBATCH -a 0-239
#SBATCH -o logs/mujoco/%x-%A_%a.out

# One array task per (agent, env, seed): 8 agents x 6 envs x 5 seeds = 240
# tasks, each a single 1M-step run of experiments/mujoco/<agent>.sh.
#
#   mkdir -p logs/mujoco && sbatch scripts/batch_script_mujoco.sh
#   sbatch -a 180-239 scripts/batch_script_mujoco.sh     # only terl_ppo + terl_a2c
#   sbatch -a 7 scripts/batch_script_mujoco.sh           # re-run one task
#
# Task id -> agent = ALL_ALGOS[id / 30], env = ALL_ENVS[(id / 5) % 6],
#            seed  = ALL_SEEDS[id % 5].  Blocks of 30 per agent:
#   0-29 a2c_nn    30-59 a2c_gbrl   60-89 ppo_nn      90-119 ppo_gbrl
#   120-149 awr_nn 150-179 awr_gbrl 180-209 terl_ppo  210-239 terl_a2c
# Within a block, envs go Hopper, HalfCheetah, Walker2d, Ant, BipedalWalker,
# EVCharging-caltech, five seeds each.  Each task prints "task=<id> agent=... env=... seed=..." -
# check that line before assuming a range means what you think it means.  If
# you change the lists below, set -a to (#algos * #envs * #seeds - 1).
#
# Smoke test first (20k steps, one task per agent):
#   sbatch -a 0,30,60,90,120,150,180,210 \
#       --export=ALL,GBRL_EXTRA_ARGS="--total_n_steps=20000" \
#       scripts/batch_script_mujoco.sh

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit this with:  mkdir -p logs/mujoco && sbatch $0"
    exit 1
fi

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
mkdir -p logs/mujoco

source $BASE/activate_arm.sh

# Abort early if the env is wrong (mujoco / Box2D come from
# scripts/install_continuous_envs.sh)
which python
python -c "import torch, stable_baselines3, gbrl, xgboost, mujoco, Box2D, pygame, sustaingym; print('env OK', torch.__version__, torch.cuda.is_available(), 'mujoco', mujoco.__version__)" || exit 1

export WANDB_MODE=offline
export MUJOCO_GL=egl   # headless; only matters if something renders

ALL_ALGOS=(a2c_nn a2c_gbrl ppo_nn ppo_gbrl awr_nn awr_gbrl terl_ppo terl_a2c)
ALL_ENVS=(Hopper-v4 HalfCheetah-v4 Walker2d-v4 Ant-v4 BipedalWalker-v3 EVCharging-caltech)
ALL_SEEDS=(0 1 2 3 4)

NE=${#ALL_ENVS[@]}
NS=${#ALL_SEEDS[@]}
ID=${SLURM_ARRAY_TASK_ID:-0}
if [ "$ID" -ge $(( ${#ALL_ALGOS[@]} * NE * NS )) ]; then
    echo "task $ID is out of range for the lists in this script"; exit 1
fi
export ALGOS=${ALL_ALGOS[$(( ID / (NE * NS) ))]}
export ENVS=${ALL_ENVS[$(( (ID / NS) % NE ))]}
export SEEDS=${ALL_SEEDS[$(( ID % NS ))]}

export GBRL_LOG_DIR=${GBRL_LOG_DIR:-$BASE/mujoco_runs}
mkdir -p $GBRL_LOG_DIR
# One run per task, so it can have every core (XGBoost uses them all).
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

echo "task=$ID agent=$ALGOS env=$ENVS seed=$SEEDS threads=$OMP_NUM_THREADS"
echo "logs=$GBRL_LOG_DIR extra=${GBRL_EXTRA_ARGS:-<none>}"

srun bash $BASE/scripts/run_all_experiments_mujoco.sh
