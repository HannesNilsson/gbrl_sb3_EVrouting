#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 08:00:00
#SBATCH -J cont_final
#SBATCH -o logs/cont_final/%x-%A_%a.out

# 1M-step runs of tuned configurations on the continuous-control benchmark,
# via scripts/run_continuous_final.py.  One array task per (agent, env, rank);
# the task runs all of SEEDS side by side, each with its share of the cores.
#
# Step 2 of the plan - do the 200k rankings hold at 1M?  Top 3 trials per
# agent x env, 2 seeds that neither the search nor the final runs use:
#   mkdir -p logs/cont_final && sbatch -a 0-119 scripts/sbatch_continuous_final.sh
#
# Final runs (best trial, 10 seeds; one seed per task keeps the timing clean):
#   sbatch -a 0-399 --export=ALL,RANKS=1,SEEDS_PER_TASK=1,\
#       SEEDS="100 101 102 103 104 105 106 107 108 109",\
#       OUT_DIR=$PWD/final_cont_v1,TUNE_DIR=$PWD/tuning_cont_1m \
#       scripts/sbatch_continuous_final.sh
#
# Task id -> (agent, env, rank, seed group), agent slowest:
#   n_tasks = 8 agents x |ENVS| x |RANKS| x (|SEEDS| / SEEDS_PER_TASK)
# Each task prints "task=... agent=... env=... rank=... seeds=..." - check it.
#
# Overrides (sbatch --export=ALL,VAR=value,...):
#   TUNE_DIR        search output dir    (default tuning_cont_200k)
#   OUT_DIR         results dir          (default cont_check_1m)
#   ENVS            space-separated      (default the 5 MuJoCo/Box2D envs)
#   RANKS           trial ranks to run   (default "1 2 3")
#   SEEDS           seeds                (default "50 51")
#   SEEDS_PER_TASK  seeds per array task (default all of SEEDS)
#   TOTAL_STEPS     (default 1000000)
#   EXTRA           extra run_continuous_final.py flags

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit this with:  mkdir -p logs/cont_final && sbatch -a <range> $0"
    exit 1
fi

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
mkdir -p logs/cont_final
source $BASE/activate_arm.sh
python -c "import torch, stable_baselines3, gbrl, xgboost, optuna, mujoco, Box2D; print('env OK', torch.__version__, torch.cuda.is_available())" || exit 1

export WANDB_MODE=offline
export MUJOCO_GL=egl

ALGOS=(a2c_nn a2c_gbrl ppo_nn ppo_gbrl awr_nn awr_gbrl terl_ppo terl_a2c)
read -r -a ENVS  <<< "${ENVS:-Hopper-v4 HalfCheetah-v4 Walker2d-v4 Ant-v4 BipedalWalker-v3}"
read -r -a RANKS <<< "${RANKS:-1 2 3}"
read -r -a SEEDS <<< "${SEEDS:-50 51}"
SPT=${SEEDS_PER_TASK:-${#SEEDS[@]}}
N_GROUPS=$(( (${#SEEDS[@]} + SPT - 1) / SPT ))

ID=${SLURM_ARRAY_TASK_ID:-0}
N_TASKS=$(( ${#ALGOS[@]} * ${#ENVS[@]} * ${#RANKS[@]} * N_GROUPS ))
if [ "$ID" -ge "$N_TASKS" ]; then echo "task $ID out of range (0-$((N_TASKS-1)))"; exit 1; fi
G=$(( ID % N_GROUPS ));                       R=$(( ID / N_GROUPS ))
RANK=${RANKS[$(( R % ${#RANKS[@]} ))]};       R=$(( R / ${#RANKS[@]} ))
ENV=${ENVS[$(( R % ${#ENVS[@]} ))]};          R=$(( R / ${#ENVS[@]} ))
ALGO=${ALGOS[$R]}
MY_SEEDS=("${SEEDS[@]:$(( G * SPT )):$SPT}")

TUNE_DIR=${TUNE_DIR:-$BASE/tuning_cont_200k}
OUT_DIR=${OUT_DIR:-$BASE/cont_check_1m}
TOTAL_STEPS=${TOTAL_STEPS:-1000000}
mkdir -p $OUT_DIR/logs
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / ${#MY_SEEDS[@]} ))
[ "$OMP_NUM_THREADS" -ge 1 ] || export OMP_NUM_THREADS=1

echo "task=$ID agent=$ALGO env=$ENV rank=$RANK seeds=${MY_SEEDS[*]} steps=$TOTAL_STEPS tune=$TUNE_DIR out=$OUT_DIR threads/run=$OMP_NUM_THREADS"

pids=()
for S in "${MY_SEEDS[@]}"; do
    python scripts/run_continuous_final.py \
        --algo "$ALGO" --env "$ENV" --seed "$S" --rank "$RANK" \
        --tune_dir "$TUNE_DIR" --out_dir "$OUT_DIR" \
        --total_steps "$TOTAL_STEPS" ${EXTRA:-} \
        > "$OUT_DIR/logs/${ALGO}_${ENV}_r${RANK}_seed${S}.log" 2>&1 &
    pids+=($!)
done
rc=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "seed ${MY_SEEDS[$i]} FAILED (see $OUT_DIR/logs)"; rc=1; }
done
tail -n 2 "$OUT_DIR"/logs/${ALGO}_${ENV}_r${RANK}_seed*.log
exit $rc
