#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 72
#SBATCH -t 24:00:00
#SBATCH -J football_tune
#SBATCH -o logs/gfootball/%x-%j.out

# TERL tuning on Google Research Football (scripts/football_bench.py tune):
# WORKERS processes share one Optuna study in $TUNE_DIR/tune_$AGENT.db, each
# trial 1M steps on academy_run_to_score_with_keeper (held out from the
# reported scenarios), 16 game engines per worker.  The study stops at TRIALS
# finished trials and resumes if resubmitted.
#
#   sbatch scripts/sbatch_football_tune.sh
#   AGENT=terl_a2c sbatch scripts/sbatch_football_tune.sh

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/miniforge-aarch64/etc/profile.d/conda.sh
conda activate $BASE/python_envs/terl-football || exit 1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 WANDB_MODE=offline

AGENT=${AGENT:-terl_ppo}
TUNE_DIR=${TUNE_DIR:-football_tune}
mkdir -p $TUNE_DIR/logs
for W in $(seq 0 $(( ${WORKERS:-4} - 1 ))); do
  python scripts/football_bench.py tune --agent $AGENT --worker $W \
      --n_trials ${TRIALS:-24} --tune_steps ${TUNE_STEPS:-1000000} \
      --n_stages ${N_STAGES:-5} --tune_dir $TUNE_DIR \
      > $TUNE_DIR/logs/${AGENT}_w$W.log 2>&1 &
  sleep 20   # stagger study creation on the shared SQLite file
done
wait
tail -n 2 $TUNE_DIR/logs/${AGENT}_w*.log
