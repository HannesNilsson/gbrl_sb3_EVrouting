#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 24:00:00
#SBATCH -J tune_cont
#SBATCH -a 0-47
#SBATCH -o logs/tune_cont/%x-%A_%a.out

# Hyperparameter search on the continuous-control benchmark: one array task per
# (agent, env), 8 agents x 6 envs = 48 tasks, each running
# scripts/tune_continuous.py with its own SQLite study.
#
#   mkdir -p logs/tune_cont && sbatch scripts/sbatch_tune_continuous.sh
#   sbatch -a 36-47 scripts/sbatch_tune_continuous.sh    # only terl_ppo + terl_a2c
#
# Task id -> agent = ALGOS[id / 6], env = ENVS[id % 6]:
#   0-5 a2c_nn   6-11 a2c_gbrl  12-17 ppo_nn   18-23 ppo_gbrl
#   24-29 awr_nn 30-35 awr_gbrl 36-41 terl_ppo 42-47 terl_a2c
# Within a block: Hopper, HalfCheetah, Walker2d, Ant, BipedalWalker, EVCharging.
#
# A search that hits the time limit RESUMES when the same task is resubmitted
# with the same TUNE_DIR: finished and pruned trials are reloaded from the .db.
#
# Overrides (sbatch --export=ALL,VAR=value,...):
#   TUNE_DIR   output dir           (default tuning_cont_200k)
#   BUDGET     steps per trial/seed (default 200000)
#   N_TRIALS   trials per search    (default 30)
#   N_SEEDS    seeds per trial      (default 2)
#   WARM_DIR   earlier search to start from: queues WARM_DIR's top 5 trials, or
#              the contents of TUNE_DIR/queue_<agent>_<env>.json if that exists
#   EXTRA      extra tune_continuous.py flags, e.g. "--n_stages 2 --no_prune"

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit this with:  mkdir -p logs/tune_cont && sbatch $0"
    exit 1
fi

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
mkdir -p logs/tune_cont
source $BASE/activate_arm.sh

which python
python -c "import torch, stable_baselines3, gbrl, xgboost, optuna, mujoco, Box2D, pygame, sustaingym; print('env OK', torch.__version__, torch.cuda.is_available())" || exit 1

export WANDB_MODE=offline
export MUJOCO_GL=egl
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

ALGOS=(a2c_nn a2c_gbrl ppo_nn ppo_gbrl awr_nn awr_gbrl terl_ppo terl_a2c)
ENVS=(Hopper-v4 HalfCheetah-v4 Walker2d-v4 Ant-v4 BipedalWalker-v3 EVCharging-caltech)
ID=${SLURM_ARRAY_TASK_ID:-0}
if [ "$ID" -ge $(( ${#ALGOS[@]} * ${#ENVS[@]} )) ]; then
    echo "task $ID out of range"; exit 1
fi
ALGO=${ALGOS[$(( ID / ${#ENVS[@]} ))]}
ENV=${ENVS[$(( ID % ${#ENVS[@]} ))]}

TUNE_DIR=${TUNE_DIR:-$BASE/tuning_cont_200k}
BUDGET=${BUDGET:-200000}
N_TRIALS=${N_TRIALS:-30}
N_SEEDS=${N_SEEDS:-2}
# Two trials at a time where a trial cannot fill the node; GBRL's GPU backend
# is kept to one, as in the ev_truck search.
# EV charging is bound by its single-threaded env (~80 steps/s for every
# agent), so it runs four trials at a time to use the node's cores.
if [[ $ALGO == *_gbrl ]]; then N_JOBS=${N_JOBS:-1}
elif [[ $ENV == EVCharging-caltech ]]; then N_JOBS=${N_JOBS:-4}
else N_JOBS=${N_JOBS:-2}; fi
mkdir -p $TUNE_DIR
WARM=()
if [ -f "$TUNE_DIR/queue_${ALGO}_${ENV}.json" ]; then
    WARM=(--warm_start_queue "$TUNE_DIR/queue_${ALGO}_${ENV}.json")
elif [ -n "${WARM_DIR:-}" ]; then
    WARM=(--warm_start_db "$WARM_DIR/tune_${ALGO}_${ENV}.db")
fi

echo "task=$ID agent=$ALGO env=$ENV budget=$BUDGET trials=$N_TRIALS seeds=$N_SEEDS jobs=$N_JOBS dir=$TUNE_DIR"

srun python scripts/tune_continuous.py \
    --env "$ENV" --algo "$ALGO" \
    --budget "$BUDGET" --n_trials "$N_TRIALS" --n_seeds "$N_SEEDS" \
    --n_jobs "$N_JOBS" \
    --log_dir "$TUNE_DIR" \
    --storage "$TUNE_DIR/tune_${ALGO}_${ENV}.db" \
    "${WARM[@]}" ${EXTRA:-}
