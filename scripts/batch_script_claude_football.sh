#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 24:00:00
#SBATCH -J football
#SBATCH -a 0-329
#SBATCH -o logs/football/%x-%A_%a.out

# One array task per (agent, scenario, seed): 6 agents x 11 scenarios x 5 seeds
# = 330 tasks, each a single run of experiments/football/<agent>.sh.
#
#   mkdir -p logs/football && sbatch scripts/batch_script_claude_football.sh
#   sbatch -a 0-54 scripts/batch_script_claude_football.sh    # only a2c_nn
#   sbatch -a 17 scripts/batch_script_claude_football.sh      # re-run one task
#
# Task id -> agent    = ALL_ALGOS[id / (11*5)]
#            scenario = ALL_ENVS[(id / 5) % 11]
#            seed     = ALL_SEEDS[id % 5]
# Blocks of 55 per agent:
#   0-54 a2c_nn  55-109 a2c_gbrl  110-164 ppo_nn  165-219 ppo_gbrl
#   220-274 awr_nn  275-329 awr_gbrl
# Each task prints "task=<id> agent=... env=... seed=..." - check that line
# before assuming an index range means what you think it means.  If you change
# the lists below, change the -a range to (#algos * #envs * #seeds - 1).
#
# Override per submission, e.g. a shorter smoke test:
#   sbatch -a 0 --export=ALL,GBRL_EXTRA_ARGS="--total_n_steps=20000" \
#       scripts/batch_script_claude_football.sh

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit this with:  mkdir -p logs/football && sbatch $0"
    exit 1
fi

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
mkdir -p logs/football

source $BASE/activate_arm.sh

# Abort early if the env is wrong (gfootball is the usual culprit)
which python
python -c "import torch, stable_baselines3, gbrl, gfootball, gfootball_engine; print('env OK', torch.__version__, torch.cuda.is_available())" || exit 1

export WANDB_MODE=offline

ALL_ALGOS=(a2c_nn a2c_gbrl ppo_nn ppo_gbrl awr_nn awr_gbrl)
ALL_ENVS=(
    academy_3_vs_1_with_keeper
    academy_corner
    academy_counterattack_easy
    academy_counterattack_hard
    academy_empty_goal
    academy_empty_goal_close
    academy_pass_and_shoot_with_keeper
    academy_run_pass_and_shoot_with_keeper
    academy_run_to_score
    academy_run_to_score_with_keeper
    academy_single_goal_versus_lazy
)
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

export GBRL_LOG_DIR=${GBRL_LOG_DIR:-$BASE/football_runs}
mkdir -p $GBRL_LOG_DIR
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

echo "task=$ID agent=$ALGOS env=$ENVS seed=$SEEDS threads=$OMP_NUM_THREADS"
echo "logs=$GBRL_LOG_DIR extra=${GBRL_EXTRA_ARGS:-<none>}"

srun bash $BASE/scripts/run_all_experiments_football.sh
