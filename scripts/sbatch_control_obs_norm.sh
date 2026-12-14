#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 40
#SBATCH -t 04:00:00
#SBATCH -J ctl_obsnorm
#SBATCH -o logs/cont_final/%x-%A_%a.out

# Observation-scaling control (scripts/control_obs_norm.py): Zoo PPO and A2C,
# fixed vs running scaling, 5 seeds = 40 runs.  One array task per agent x env;
# each runs both arms and all seeds side by side on the CPU.
#   mkdir -p logs/cont_final && sbatch -a 0-3 scripts/sbatch_control_obs_norm.sh
#
# NN-PPO final runs (Zoo settings, running scaling, 10 seeds, tasks 0-1 = PPO):
#   sbatch -a 0-1 --export=ALL,ARMS=running,OUT_DIR=$PWD/final_cont_v1,\
#       SEEDS="100 101 102 103 104 105 106 107 108 109",EXTRA=--final \
#       scripts/sbatch_control_obs_norm.sh
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export MUJOCO_GL=egl
ALGOS=(ppo ppo a2c a2c)
ENVS=(Walker2d-v4 HalfCheetah-v4 Walker2d-v4 HalfCheetah-v4)
ID=${SLURM_ARRAY_TASK_ID:?submit as an array}
ALGO=${ALGOS[$ID]}; ENV=${ENVS[$ID]}
read -r -a SEEDS <<< "${SEEDS:-60 61 62 63 64}"
read -r -a ARMS <<< "${ARMS:-fixed running}"
OUT_DIR=${OUT_DIR:-$BASE/control_obs_norm}
mkdir -p $OUT_DIR/logs
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / (${#ARMS[@]} * ${#SEEDS[@]}) ))
[ "$OMP_NUM_THREADS" -ge 1 ] || export OMP_NUM_THREADS=1
[ "$OMP_NUM_THREADS" -le 4 ] || export OMP_NUM_THREADS=4
pids=(); names=()
for N in "${ARMS[@]}"; do for S in "${SEEDS[@]}"; do
    python scripts/control_obs_norm.py --algo $ALGO --env $ENV --obs_norm $N \
        --seed $S --out_dir $OUT_DIR ${EXTRA:-} \
        > $OUT_DIR/logs/${ALGO}_${ENV}_${N}_seed$S.log 2>&1 &
    pids+=($!); names+=("${ALGO}_${ENV}_${N}_seed$S")
done; done
rc=0
for i in "${!pids[@]}"; do wait ${pids[$i]} || { echo "${names[$i]} FAILED"; rc=1; }; done
for n in "${names[@]}"; do tail -qn 1 $OUT_DIR/logs/$n.log; done
exit $rc
