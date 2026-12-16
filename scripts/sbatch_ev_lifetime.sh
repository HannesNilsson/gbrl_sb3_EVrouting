#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 40
#SBATCH -t 06:00:00
#SBATCH -J ev_life
#SBATCH -o logs/ablation/%x-%j.out
# Battery-lifetime evaluation (scripts/ev_lifetime.py) of the final_runs_v9
# agents and the two rule baselines, all side by side, then the summary.
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p ev_lifetime/logs
pids=()
for A in a2c_nn a2c_gbrl ppo_nn ppo_gbrl awr_nn awr_gbrl terl_ppo terl_a2c rule rule_ga; do
    python scripts/ev_lifetime.py run --algo $A > ev_lifetime/logs/$A.log 2>&1 &
    pids+=($!)
done
rc=0; for p in ${pids[@]}; do wait $p || rc=1; done
python scripts/ev_lifetime.py summary
exit $rc
