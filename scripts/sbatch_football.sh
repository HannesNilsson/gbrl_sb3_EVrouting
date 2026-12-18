#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 72
#SBATCH -t 3-00:00:00
#SBATCH -J football
#SBATCH -o logs/gfootball/%x-%A_%a.out

# Reduced football experiment (scripts/football_bench.py train): one array
# task per (agent, scenario), all SEEDS in parallel, 16 game engines each.
# Task i -> agent AG[i / #EV], scenario EV[i % #EV].
#
#   AGENTS="ppo_nn ppo_gbrl" sbatch -a 0-7 -t 3-00:00:00 scripts/sbatch_football.sh
#   AGENTS="terl_ppo"        sbatch -a 0-3 -t 24:00:00  scripts/sbatch_football.sh
#
# TERL reads football_tune/best_<agent>.json.  Curves are appended every
# stage, so a run cut off by the time limit keeps its partial curve.

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/miniforge-aarch64/etc/profile.d/conda.sh
conda activate $BASE/python_envs/terl-football || exit 1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=${OMP:-2} WANDB_MODE=offline

read -r -a AG <<< "${AGENTS:-ppo_nn ppo_gbrl terl_ppo}"
read -r -a EV <<< "${ENVS:-academy_3_vs_1_with_keeper academy_counterattack_hard academy_pass_and_shoot_with_keeper academy_run_pass_and_shoot_with_keeper}"
read -r -a SD <<< "${SEEDS:-100 101 102 103 104}"
i=${SLURM_ARRAY_TASK_ID:-0}
A=${AG[$((i / ${#EV[@]}))]}
E=${EV[$((i % ${#EV[@]}))]}
OUT=${OUT:-football_final}
mkdir -p $OUT/logs
echo "task $i: $A on $E, seeds ${SD[*]}"
for S in "${SD[@]}"; do
  python scripts/football_bench.py train --agent $A --env $E --seed $S \
      --out $OUT --n_stages ${N_STAGES:-40} ${EXTRA:-} \
      > $OUT/logs/${A}_${E}_seed${S}.log 2>&1 &
done
wait
grep -h "^completed\|^failed\|RUN FAILED" $OUT/logs/${A}_${E}_seed*.log
