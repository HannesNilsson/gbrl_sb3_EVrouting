#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 40
#SBATCH -t 24:00:00
#SBATCH -J minigrid
#SBATCH -o logs/minigrid/%x-%A_%a.out

# MiniGrid benchmark (scripts/minigrid_bench.py): one array task per
# (agent, env), the seeds of that pair run in parallel inside the task.
#   AGENTS="ppo_nn ppo_gbrl" ENVS="..." SEEDS="100 ... 109" OUT=minigrid_final \
#   sbatch --array=0-N scripts/sbatch_minigrid.sh
# N = #AGENTS * #ENVS - 1.  EXTRA is passed to every `train` call.
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=${OMP:-4}

read -r -a AG <<< "${AGENTS:-ppo_nn ppo_gbrl terl_ppo terl_a2c}"
read -r -a EV <<< "${ENVS:-MiniGrid-Empty-Random-5x5-v0 MiniGrid-DoorKey-5x5-v0 MiniGrid-GoToDoor-5x5-v0 MiniGrid-KeyCorridorS3R1-v0 MiniGrid-RedBlueDoors-6x6-v0 MiniGrid-Unlock-v0 MiniGrid-SpuriousFetch-8x8-N3-v0}"
read -r -a SD <<< "${SEEDS:-100 101 102 103 104 105 106 107 108 109}"
i=${SLURM_ARRAY_TASK_ID:-0}
A=${AG[$((i / ${#EV[@]}))]}
E=${EV[$((i % ${#EV[@]}))]}
OUT=${OUT:-minigrid_final}
mkdir -p $OUT/logs
echo "task $i: $A on $E, seeds ${SD[*]}"
for S in "${SD[@]}"; do
  python scripts/minigrid_bench.py train --agent $A --env $E --seed $S \
      --out $OUT ${EXTRA:-} > $OUT/logs/${A}_${E}_seed${S}.log 2>&1 &
done
wait
grep -h "^completed\|^failed\|RUN FAILED" $OUT/logs/${A}_${E}_seed*.log
