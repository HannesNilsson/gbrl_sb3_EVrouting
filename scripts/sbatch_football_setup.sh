#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 48
#SBATCH -t 04:00:00
#SBATCH -J football_setup
#SBATCH -o logs/gfootball/%x-%j.out

# Make python_envs/terl-football (from sbatch_gfootball_build.sh) able to train
# the agents, then smoke-test three of them end to end.
#
#   sbatch scripts/sbatch_football_setup.sh
#   SKIP_INSTALL=1 sbatch scripts/sbatch_football_setup.sh   # smoke run only
#
# Installs the same torch (2.11.0+cu130) and GBRL (src/gbrl_gpu-1.1.6, built
# with the GPU/buildenv-gcccuda module) as terl-arm.  The smoke run trains
# NN-PPO, GBRL-PPO and TERL-PPO side by side on academy_empty_goal_close for
# SMOKE_STEPS steps, with the paper's flags (scripts/football_bench.py).

set -u
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
ENV=$BASE/python_envs/terl-football
CONSTRAINTS=$ENV/constraints.txt
source $BASE/miniforge-aarch64/etc/profile.d/conda.sh
conda activate $ENV || exit 1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
stage() { echo; echo "=== $1 ($(date +%T))"; }
fail()  { echo "FOOTBALL SETUP FAILED: $1"; exit 1; }

if [ -z "${SKIP_INSTALL:-}" ]; then
    stage "torch 2.11.0+cu130"
    pip install -q -c $CONSTRAINTS torch==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple || fail torch

    stage "gbrl_gpu 1.1.6 from src/ (CUDA build)"
    module load GPU/buildenv-gcccuda/2026.03-cu13.0 || fail module
    # The conda env's activation points CC/CXX at its own GCC 15; build GBRL
    # with the module's compiler, as terl-arm's was.
    export CC=$(command -v gcc) CXX=$(command -v g++)
    echo "CC=$CC  nvcc=$(command -v nvcc)"
    pip install -v -c $CONSTRAINTS ./src/gbrl_gpu-1.1.6 \
        > logs/gfootball/pip_gbrl_$SLURM_JOB_ID.log 2>&1 \
        || { tail -n 40 logs/gfootball/pip_gbrl_$SLURM_JOB_ID.log; fail gbrl; }
    module unload GPU/buildenv-gcccuda/2026.03-cu13.0
fi

stage "import check"
python - <<'EOF' || fail imports
import numpy, torch, gbrl, xgboost, stable_baselines3, gfootball
print("numpy", numpy.__version__, "torch", torch.__version__,
      "cuda", torch.cuda.is_available(), "xgboost", xgboost.__version__,
      "sb3", stable_baselines3.__version__)
from gbrl import cuda_available
print("gbrl cuda", cuda_available())
EOF

stage "smoke run"
export WANDB_MODE=offline PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
OUT=${OUT:-football_smoke}
STEPS=${SMOKE_STEPS:-200000}
mkdir -p $OUT/logs
for A in ppo_nn ppo_gbrl terl_ppo; do
    python scripts/football_bench.py train --agent $A --env academy_empty_goal_close \
        --seed 100 --out $OUT --total_steps $STEPS --n_stages 4 \
        --n_eval_episodes 16 --n_final_episodes 32 \
        > $OUT/logs/$A.log 2>&1 &
done
wait
for A in ppo_nn ppo_gbrl terl_ppo; do echo "--- $A"; grep -v "kwargs:" $OUT/logs/$A.log | tail -n 8; done
python scripts/football_bench.py summary --out $OUT
