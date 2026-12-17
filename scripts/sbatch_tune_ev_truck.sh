#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 24:00:00
#SBATCH -J tune_ev
#SBATCH -a 0-7
#SBATCH -o logs/tune_ev/%x-%A_%a.out

# Hyperparameter search for all eight agents, one array task per agent.
#
#   mkdir -p logs/tune_ev && sbatch scripts/sbatch_tune_ev_truck.sh
#   sbatch -a 6,7 scripts/sbatch_tune_ev_truck.sh        # only the TERL variants
#   sbatch --export=ALL,N_TRIALS=20 scripts/sbatch_tune_ev_truck.sh
#
# Task id -> agent: 0 a2c_nn  1 a2c_gbrl  2 ppo_nn  3 ppo_gbrl
#                   4 awr_nn  5 awr_gbrl  6 terl_ppo 7 terl_a2c
#
# This search (v6) applies ONE protocol to all eight agents, so nothing in the
# comparison depends on which agent got which treatment:
#
#   * identical budget: 30 trials x 2 seeds x 1M steps each;
#   * identical objective: the mean of the last 4 of 10 year-round evaluations,
#     minus DROP_PENALTY x (best evaluation - that tail), so an agent that
#     peaks early and then decays is ranked below a flatter one.  Previously
#     only the GBRL agents were scored this way;
#   * identical tree depth range for every tree-based agent (3-5).  TERL was
#     searched over 4-10 before, which a reviewer would rightly question;
#     GBRL cannot exceed 5 on its CPU backend at all.
#
# It tunes at the length the final runs use: 1M steps per trial
# instead of 200k.  Configurations that look good early but drift later were
# being selected, because the search never saw the drift.  To pay for the 5x
# longer trials, trials and seeds are reduced (20 x 2 instead of 40 x 3), so
# one agent costs 40M steps instead of 24M.  The study is stored in SQLite and
# resumes on resubmission, so it need not finish within one job.
#
# The earlier search (v3) differed from v1/v2 as follows:
#   * persistent battery ageing during training (tune_ev_truck.py default),
#   * trials scored by the year-round, battery-health-stratified evaluation the
#     final runs report,
#   * score = mean of the last 4 of 10 evaluations, so late drift is penalised,
#   * one budget, trial count and seed count for every agent,
#   * results in their own directory, never mixed with v1/v2 CSVs or best files.
#
# The best file is rewritten after every finished trial, so a task that hits
# the time limit still leaves a usable configuration - but check
# n_trials_completed in each best file before trusting it.

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit this with:  mkdir -p logs/tune_ev && sbatch $0"
    exit 1
fi

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
mkdir -p logs/tune_ev

source $BASE/activate_arm.sh

which python
python -c "import torch, stable_baselines3, gbrl, xgboost, optuna; print('env OK', torch.__version__, torch.cuda.is_available())" || exit 1

export WANDB_MODE=offline

ALGOS=(a2c_nn a2c_gbrl ppo_nn ppo_gbrl awr_nn awr_gbrl terl_ppo terl_a2c)
ALGO=${ALGOS[${SLURM_ARRAY_TASK_ID:-0}]}

N_TRIALS=${N_TRIALS:-30}
N_SEEDS=${N_SEEDS:-2}
BUDGET=${BUDGET:-1000000}

# GBRL agents run one trial at a time: two trials as threads in one process
# means two callers into GBRL's CUDA backend at once, the prime suspect for the
# first search stopping after 1-2 trials.  Everything else runs two at a time.
if [[ $ALGO == *_gbrl ]]; then N_JOBS=${N_JOBS:-1}; else N_JOBS=${N_JOBS:-2}; fi

export GBRL_LOG_DIR=${GBRL_LOG_DIR:-$BASE/tuning_runs_v6}
mkdir -p $GBRL_LOG_DIR

# XGBoost and torch each grab every visible core; with N_JOBS concurrent trials
# that oversubscribes, so split the allocation explicitly.
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / N_JOBS ))

# terl_* is XGBoost on CPU, so the GPU sits idle for those two.
if [[ $ALGO == terl_* ]]; then DEVICE=cpu; else DEVICE=cuda; fi

echo "agent=$ALGO device=$DEVICE trials=$N_TRIALS seeds=$N_SEEDS budget=$BUDGET jobs=$N_JOBS"
echo "threads/job=$OMP_NUM_THREADS log_dir=$GBRL_LOG_DIR"

# The study lives in a SQLite file, so a task killed by the 24 h limit can be
# continued simply by resubmitting it: finished and pruned trials are reloaded
# and only the remaining ones are run.
STORAGE=${STORAGE:-$GBRL_LOG_DIR/tune_${ALGO}.db}

# Optional: fix the TERL ensemble size instead of searching it, e.g.
#   sbatch -a 6,7 --export=ALL,N_ESTIMATORS=200,GBRL_LOG_DIR=$PWD/tuning_runs_v6_k200 \
#          scripts/sbatch_tune_ev_truck.sh
# Ignored by the NN and GBRL agents, which have no such parameter.  It changes
# the search space, so give it a directory of its own.
K_FLAG=""
if [ -n "${N_ESTIMATORS:-}" ]; then K_FLAG="--n_estimators $N_ESTIMATORS"; fi
# Optional: TERL's variance factor nu in sigma^2 = nu^2 sum_i v_i.
#   NU_RULE=inv     -> nu = 1/K   (much more deterministic policy)
#   NU_RULE=search  -> each trial picks 1/sqrt(K) or 1/K
# Unset keeps the default 1/sqrt(K).  Needs its own log_dir, as above.
NU_FLAG=""
if [ -n "${NU_RULE:-}" ]; then NU_FLAG="--nu_rule $NU_RULE"; fi
# Optional: fix TERL's exploration mechanism instead of searching it.
#   OBS_DEPENDENT_STD=true   -> per-leaf variance, sigma^2 = nu^2 sum_i v_i
#   OBS_DEPENDENT_STD=false  -> one global sigma per action dimension
# Unset searches both.  v6 searched both and settled on false for both agents,
# but drew true only inside TPE's random start-up phase (four completed trials
# each), so true never got a refinement pass and the comparison was confounded.
# Needs its own log_dir, as above.
STD_FLAG=""
if [ -n "${OBS_DEPENDENT_STD:-}" ]; then
    STD_FLAG="--obs_dependent_std $OBS_DEPENDENT_STD"
fi

# Pruning.  PRUNE_WARMUP_FRAC is the fraction of the budget a trial is allowed
# before it can be pruned at all; the pruner's n_warmup_steps is in environment
# steps, and the old value of 1 meant no warmup, so trials were killed at their
# first checkpoint - which selects against configurations that start slowly and
# rise, the very ones --drop_penalty is meant to reward.
#   PRUNE_METRIC=objective reports the score the trial will actually be judged
# by (tail mean minus the drop penalty) instead of the current evaluation, so
# the pruner and the search optimise the same quantity.  It changes the stored
# intermediate values, so it only belongs in a study started from scratch: a
# resumed study would median new values against old ones of another quantity.
PRUNE_FLAGS="--prune_warmup_frac ${PRUNE_WARMUP_FRAC:-0.4}"
if [ -n "${PRUNE_METRIC:-}" ]; then
    PRUNE_FLAGS="$PRUNE_FLAGS --prune_metric $PRUNE_METRIC"
fi
if [ -n "${PRUNE_STARTUP_TRIALS:-}" ]; then
    PRUNE_FLAGS="$PRUNE_FLAGS --prune_startup_trials $PRUNE_STARTUP_TRIALS"
fi

# Optional extra flags for tune_ev_truck.py, e.g. the discrete-action version:
#   sbatch --export=ALL,TUNE_EXTRA=--discrete_actions,GBRL_LOG_DIR=$PWD/tuning_runs_discrete \
#          scripts/sbatch_tune_ev_truck.sh
# It changes the task, so give it a directory of its own.
srun python scripts/tune_ev_truck.py \
    --algo $ALGO ${TUNE_EXTRA:-} \
    $K_FLAG $NU_FLAG $STD_FLAG $PRUNE_FLAGS \
    --storage $STORAGE \
    --n_trials $N_TRIALS \
    --n_seeds $N_SEEDS \
    --budget $BUDGET \
    --n_jobs $N_JOBS \
    --device $DEVICE \
    --drop_penalty ${DROP_PENALTY:-1.0} \
    --log_dir $GBRL_LOG_DIR