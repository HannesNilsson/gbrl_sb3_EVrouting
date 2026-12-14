#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J cont_cost
#SBATCH -o logs/cont_final/%x-%j.out

# Decision time and policy size of the MuJoCo final agents, measured like the
# ev_truck table (see sbatch_ev_latency.sh): one thread, on the CPU.
#   mkdir -p logs/cont_final && sbatch scripts/sbatch_cost_continuous.sh
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
export MUJOCO_GL=egl EV_LATENCY_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# GBRL sizes of the ev_truck agents under the same counting rule (the older
# policy_size.csv files there were written by an earlier version of the rule).
for A in a2c_gbrl ppo_gbrl awr_gbrl; do
    python - $A <<'PY'
import sys
from pathlib import Path
sys.path[:0] = [".", "scripts"]
from collect_ev_cost import rebuild_saved
from policy_size import gbrl_policy_size
b, n, audit = gbrl_policy_size(rebuild_saved(Path("final_runs_v8"), sys.argv[1], 100)[0])
print(f"EV SIZE {sys.argv[1]}: {b} bytes = {b / 1024:.1f} KiB", *audit, sep="\n  ", flush=True)
PY
done

srun python scripts/cost_continuous.py --dir "${OUT_DIR:-$BASE/final_cont_v1}"
