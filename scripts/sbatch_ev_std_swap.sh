#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 64
#SBATCH -t 02:00:00
#SBATCH -J ev_swap
#SBATCH -a 0-12
#SBATCH -o logs/ev_swap/%x-%A_%a.out

# Is the per-leaf standard deviation what separates v6 from v7 TERL on ev_truck?
# v6 settings with the per-leaf std and v7 settings with the global one, nothing
# else changed, seeds 100-109; plus the unchanged settings on seeds 100-102 to
# check that today's code reproduces final_runs_v6 / final_runs_v7.
# Four runs per task, 16 threads each.  Configs: ev_std_swap/<version>_<arm>/.
#   mkdir -p logs/ev_swap && sbatch scripts/sbatch_ev_std_swap.sh
[ -n "${SLURM_JOB_ID:-}" ] || { echo "submit with sbatch"; exit 1; }
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export WANDB_MODE=offline OMP_NUM_THREADS=16
STEPS=${STEPS:-1000000}; SUFFIX=${SUFFIX:-}

RUNS=()
for V in v6 v7; do for A in terl_ppo terl_a2c; do
    for S in 100 101 102 103 104 105 106 107 108 109; do RUNS+=("${V}_swap $A $S"); done
    for S in 100 101 102; do RUNS+=("${V}_control $A $S"); done
done; done
pids=()
for R in "${RUNS[@]:$(( SLURM_ARRAY_TASK_ID * 4 )):4}"; do
    read -r ARM A S <<< "$R"
    OUT=$BASE/ev_std_swap/runs$SUFFIX/$ARM; mkdir -p $OUT/stdout
    echo "run $ARM $A seed $S"
    python scripts/run_ev_truck_final.py --algo $A --seed $S --total_steps $STEPS \
        --device cpu --best_dir $BASE/ev_std_swap/$ARM --log_dir $OUT \
        > $OUT/stdout/${A}_seed$S.log 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc
