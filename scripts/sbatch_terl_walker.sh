#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J terl_walk
#SBATCH -a 0-15
#SBATCH -o logs/terl_walk/%x-%A_%a.out

# Why does TERL stay below ~600 on Walker2d?  In its runs the exploration std
# sits at ~0.48 for all 1M steps (on HalfCheetah it anneals to 0.14-0.30), and
# TERL-PPO's refits barely move the policy (clip fraction 0).  Each rebuild
# re-estimates the std from the spread of recent actions, so noise sustains
# itself.  Eight variants of the best 200k configuration with trees rebuilt
# every 20k steps; that configuration itself is the baseline and has already run
# (terl_stability_1m, variant rebuild20k, same seeds 50 and 51).
#
#   mkdir -p logs/terl_walk && sbatch scripts/sbatch_terl_walker.sh
# Task id = 8*agent + arm.
[ -n "${SLURM_JOB_ID:-}" ] || { echo "submit with sbatch"; exit 1; }
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=8

ALGOS=(terl_ppo terl_a2c)
ARMS=(fastrefit noise095 carryvar sharp longroll strongtrees fastanneal cheetah)
ID=$SLURM_ARRAY_TASK_ID
ALGO=${ALGOS[$(( ID / 8 ))]}; ARM=${ARMS[$(( ID % 8 ))]}
R='"awr_update_freq": 20000'
case $ARM in
  fastrefit)   O="{$R, \"ppo_lr\": 0.1}" ;;                       # from 0.009 / 0.016
  noise095)    O="{$R, \"exploration_factor\": 0.06718}" ;;       # 0.95/sqrt(K): std decays a little per rebuild
  carryvar)    O="{$R, \"carry_variance\": true}" ;;              # keep the learnt variance across rebuilds
  sharp)       O="{$R, \"awr_target_ess\": 0.05}" ;;              # concentrate on the best actions
  longroll)    O="{$R, \"n_steps\": 1024}" ;;                     # 8192 steps per update, from 2048
  strongtrees) O="{$R, \"max_depth\": 5, \"xgb_eta\": 0.1}" ;;
  fastanneal)  O="{$R, \"awr_buffer_size\": 50000, \"ppo_lr\": 0.1, \"carry_variance\": true, \"var_update\": \"log\"}" ;;
  cheetah)     # the configuration that works on HalfCheetah, unchanged
    O=$(python3 -c "import json;q=json.load(open('tuning_cont_1m/queue_${ALGO}_HalfCheetah-v4.json'))[2]['params'];q.pop('nu_rule');print(json.dumps(q))") ;;
esac
OUT_DIR=${OUT_DIR:-$BASE/terl_walker_1m}; mkdir -p $OUT_DIR/logs
echo "task=$ID agent=$ALGO arm=$ARM override=$O"
pids=()
for S in 50 51; do
    python scripts/run_continuous_final.py --algo $ALGO --env Walker2d-v4 --seed $S \
        --rank 1 --tune_dir $BASE/tuning_cont_200k --out_dir $OUT_DIR \
        --variant $ARM --override "$O" ${EXTRA:-} \
        > $OUT_DIR/logs/${ALGO}_${ARM}_seed$S.log 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 2 $OUT_DIR/logs/${ALGO}_${ARM}_seed*.log
exit $rc
