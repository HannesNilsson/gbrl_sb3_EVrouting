#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 06:00:00
#SBATCH -J terl_stab
#SBATCH -a 0-19
#SBATCH -o logs/terl_stab/%x-%A_%a.out

# Why does TERL lose its return after ~300k steps?  One change at a time to the
# best 200k configuration, 1M steps, seeds 50 and 51 side by side.  The
# unchanged runs are the rank-1 runs in cont_check_1m (same seeds).
#
#   mkdir -p logs/terl_stab && sbatch scripts/sbatch_terl_stability.sh
#
# Task id = 10*agent + 5*env + arm, arms in the order of ARMS below.
if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit this with:  mkdir -p logs/terl_stab && sbatch $0"; exit 1
fi
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=8

ALGOS=(terl_ppo terl_a2c)
ENVS=(HalfCheetah-v4 Walker2d-v4)
ARMS=(buffer50k rebuild20k lowlr lrdecay globalstd)
ID=$SLURM_ARRAY_TASK_ID
ALGO=${ALGOS[$(( ID / 10 ))]}; ENV=${ENVS[$(( ID / 5 % 2 ))]}; ARM=${ARMS[$(( ID % 5 ))]}
case $ARM in
    buffer50k)  FLAGS=(--override '{"awr_buffer_size": 50000}') ;;
    rebuild20k) FLAGS=(--override '{"awr_update_freq": 20000}') ;;
    lowlr)      FLAGS=(--refit_lr_scale 0.25) ;;
    lrdecay)    FLAGS=(--refit_lr_decay) ;;
    globalstd)  FLAGS=(--override '{"obs_dependent_std": false}') ;;
esac
OUT_DIR=${OUT_DIR:-$BASE/terl_stability_1m}
mkdir -p $OUT_DIR/logs
echo "task=$ID agent=$ALGO env=$ENV arm=$ARM flags=${FLAGS[*]}"
pids=()
for S in 50 51; do
    python scripts/run_continuous_final.py --algo $ALGO --env $ENV --seed $S \
        --rank 1 --tune_dir $BASE/tuning_cont_200k --out_dir $OUT_DIR \
        --variant $ARM "${FLAGS[@]}" ${EXTRA:-} \
        > $OUT_DIR/logs/${ALGO}_${ENV}_${ARM}_seed$S.log 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 2 $OUT_DIR/logs/${ALGO}_${ENV}_${ARM}_seed*.log
exit $rc
