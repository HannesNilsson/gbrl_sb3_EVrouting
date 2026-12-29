#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 40
#SBATCH -t 02:00:00
#SBATCH -J abl_mg
#SBATCH -o logs/ablation/%x-%A_%a.out

# TERL component ablation on MiniGrid (scripts/ablation_minigrid.py): one array
# task per (map, agent, arm), its 10 seeds side by side (TERL trains on CPU).
#   mkdir -p logs/ablation
#   sbatch -a 0-35 scripts/sbatch_ablation_minigrid.sh            # 6 short maps, 1M steps
#   sbatch -a 36-53 -t 14:00:00 scripts/sbatch_ablation_minigrid.sh  # 3 long maps, 10M steps
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
python scripts/ablation_minigrid.py run --task ${SLURM_ARRAY_TASK_ID:?submit as an array}
