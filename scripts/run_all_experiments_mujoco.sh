#!/bin/bash
#
# Continuous-control pipeline (MuJoCo v4 + BipedalWalker + EV charging): every agent x every
# env x every seed.  Same structure as run_all_experiments_football.sh.
#
# Notes
# -----
#  * Each run is experiments/mujoco/<agent>.sh <env> <seed>.  Those configs are
#    NOT tuned for these envs yet - see experiments/mujoco/_common.sh.
#  * Simulators: sbatch scripts/install_continuous_envs.sh
#  * TensorBoard logs go to runs/ under the repo (train.py writes there relative
#    to the working directory), so this script cd's to the repo root first.
#    Per-run stdout goes to $GBRL_LOG_DIR/stdout.
#  * A failing run does not stop the pipeline; failures are reported at the end.
#  * ALGOS / ENVS / SEEDS can be overridden from the environment, which is how
#    the SLURM array hands one (agent, env, seed) triple to each task:
#        ALGOS="terl_ppo" ENVS="Hopper-v4" SEEDS="0" \
#            ./scripts/run_all_experiments_mujoco.sh
#  * GBRL_EXTRA_ARGS is appended to every train.py call (later flags win), e.g.
#        GBRL_EXTRA_ARGS="--total_n_steps=2000000 --device=cpu"

set -uo pipefail

ALGOS_DEFAULT=(
    "a2c_nn"
    "a2c_gbrl"
    "ppo_nn"
    "ppo_gbrl"
    "awr_nn"
    "awr_gbrl"
    "terl_ppo"
    "terl_a2c"
)
ENVS_DEFAULT=(
    "Hopper-v4"
    "HalfCheetah-v4"
    "Walker2d-v4"
    "Ant-v4"
    "BipedalWalker-v3"
    "EVCharging-caltech"
)
SEEDS_DEFAULT=(0 1 2 3 4)

read -r -a ALGOS <<< "${ALGOS:-${ALGOS_DEFAULT[*]}}"
read -r -a ENVS  <<< "${ENVS:-${ENVS_DEFAULT[*]}}"
read -r -a SEEDS <<< "${SEEDS:-${SEEDS_DEFAULT[*]}}"
export GBRL_EXTRA_ARGS="${GBRL_EXTRA_ARGS:-}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

export GBRL_LOG_DIR="${GBRL_LOG_DIR:-$HOME/gbrl_runs}"
STDOUT_DIR="$GBRL_LOG_DIR/stdout"
mkdir -p "$STDOUT_DIR"

FAILED=()
TOTAL=0
START=$(date +%s)

echo "Starting continuous-control pipeline..."
echo "Agents: ${ALGOS[*]}"
echo "Envs:   ${ENVS[*]}"
echo "Seeds:  ${SEEDS[*]}"
echo "Extra:  ${GBRL_EXTRA_ARGS:-<none>}"
echo "TB:     $REPO/runs"
echo "Stdout: $STDOUT_DIR"
echo "==================================================="

for env in "${ENVS[@]}"; do
    echo ">>> Env: $env <<<"
    for algo in "${ALGOS[@]}"; do
        script="experiments/mujoco/${algo}.sh"
        for seed in "${SEEDS[@]}"; do
            TOTAL=$((TOTAL + 1))
            tag="${algo}_${env}_seed${seed}"
            log="$STDOUT_DIR/${tag}.log"

            if [ ! -f "$script" ]; then
                echo "!!! SKIPPED: no $script"
                FAILED+=("$tag (no script)")
                continue
            fi

            echo "Running: $algo on $env with Seed $seed"
            if bash "$script" "$env" "$seed" 2>&1 | tee "$log"; then
                echo "Finished: $tag"
            else
                echo "!!! FAILED: $tag  (see $log)"
                FAILED+=("$tag")
            fi
            echo "---------------------------------------------------"
        done
    done
done

ELAPSED=$(( $(date +%s) - START ))
echo "==================================================="
echo "Completed $((TOTAL - ${#FAILED[@]}))/$TOTAL runs in $((ELAPSED / 60)) min."
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed runs:"
    printf '  %s\n' "${FAILED[@]}"
    exit 1
fi
echo "All continuous-control runs completed successfully."
