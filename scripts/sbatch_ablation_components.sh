#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 40
#SBATCH -t 06:00:00
#SBATCH -J abl_comp
#SBATCH -o logs/ablation/%x-%A_%a.out

# TERL component ablation (scripts/ablation_components.py): one array task per
# (env, agent, arm), its 10 seeds side by side (TERL trains on CPU).
#   mkdir -p logs/ablation && sbatch -a 0-19 scripts/sbatch_ablation_components.sh
# `python scripts/ablation_components.py list` shows what each task id is.
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export WANDB_MODE=offline MUJOCO_GL=egl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python scripts/ablation_components.py run --task ${SLURM_ARRAY_TASK_ID:?submit as an array} ${EXTRA:-}
