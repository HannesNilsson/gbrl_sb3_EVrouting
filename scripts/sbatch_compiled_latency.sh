#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 24
#SBATCH -t 00:40:00
#SBATCH -J compiled_lat
#SBATCH -o logs/%x-%j.out

# Decision time of all saved EV-truck and MuJoCo agents as compiled C code.
# The timing step runs alone, on one thread, after all models are extracted.
#   sbatch scripts/sbatch_compiled_latency.sh
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=${OUT_DIR:-$BASE/compiled_latency}
srun python scripts/compiled_latency.py extract --out $OUT --workers 20 $ARGS \
    | grep -v "^Loaded\|GBRL Library\|^####\|_dim:\|n_bins\|grow_policy\|Model has\|already"
srun python scripts/compiled_latency.py time --out $OUT $ARGS
