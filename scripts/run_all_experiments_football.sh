#!/bin/bash
#
# Google Research Football pipeline: every agent x every scenario x every seed.
# The football counterpart of run_all_experiments_terl.sh (gym) and
# run_all_ev_truck_final.sh (ev_truck).
#
# Notes
# -----
#  * Each run is experiments/football/<agent>.sh <scenario> <seed>, which holds
#    the tuned hyperparameters for that agent.
#  * TERL (hybrid_xgb) is not in the list: it models a Gaussian policy over Box
#    actions and raises NotImplementedError on football's Discrete(19) actions.
#  * TensorBoard logs go to runs/ under the repo (train.py writes there relative
#    to the working directory), so this script cd's to the repo root first.
#    Per-run stdout goes to $GBRL_LOG_DIR/stdout.
#  * A failing run does not stop the pipeline; failures are reported at the end.
#  * ALGOS / ENVS / SEEDS can be overridden from the environment, which is how
#    the SLURM array hands one (agent, scenario, seed) triple to each task:
#        ALGOS="ppo_gbrl" ENVS="academy_empty_goal" SEEDS="0" \
#            ./scripts/run_all_experiments_football.sh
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
)
ENVS_DEFAULT=(
    "academy_3_vs_1_with_keeper"
    "academy_corner"
    "academy_counterattack_easy"
    "academy_counterattack_hard"
    "academy_empty_goal"
    "academy_empty_goal_close"
    "academy_pass_and_shoot_with_keeper"
    "academy_run_pass_and_shoot_with_keeper"
    "academy_run_to_score"
    "academy_run_to_score_with_keeper"
    "academy_single_goal_versus_lazy"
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

echo "Starting football pipeline..."
echo "Agents: ${ALGOS[*]}"
echo "Envs:   ${ENVS[*]}"
echo "Seeds:  ${SEEDS[*]}"
echo "Extra:  ${GBRL_EXTRA_ARGS:-<none>}"
echo "TB:     $REPO/runs"
echo "Stdout: $STDOUT_DIR"
echo "==================================================="

for env in "${ENVS[@]}"; do
    echo ">>> Scenario: $env <<<"
    for algo in "${ALGOS[@]}"; do
        script="experiments/football/${algo}.sh"
        for seed in "${SEEDS[@]}"; do
            TOTAL=$((TOTAL + 1))
            tag="${algo}_football_${env}_seed${seed}"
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
echo "All football runs completed successfully."
