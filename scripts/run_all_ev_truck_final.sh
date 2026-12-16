#!/bin/bash
#
# Final long-horizon ev_truck runs: every agent x every seed, 1M steps each,
# with the hyperparameters from the ev_truck search
# ($GBRL_LOG_DIR/best_<algo>_ev_truck.json).
#
# Notes
# -----
#  * Seeds 100-104 are deliberately disjoint from the tuning seeds (0, 1, 2).
#    Each configuration was selected as the best of ~40 on seeds 0-2, so its
#    score there is inflated by selection luck; fresh seeds give an unbiased
#    number for the paper.
#  * Logs go to $GBRL_LOG_DIR, which must NOT be inside a OneDrive-synced
#    folder (the sync client locks the TensorBoard file and kills the writer).
#  * A failing run does not stop the pipeline; failures are reported at the end.
#  * ALGOS / SEEDS can be overridden from the environment, which is how the
#    SLURM array hands one (agent, seed) pair to each task:
#        ALGOS="terl_ppo" SEEDS="100" ./scripts/run_all_ev_truck_final.sh
#  * awr_nn needs buffers/replay_buffer.py patched with awr_buffer_fix.py.
#  * Every agent's final model is saved under $GBRL_LOG_DIR/final_models and
#    reload-checked; see "model_verified" in each final_<algo>_seed<S>.json.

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
SEEDS_DEFAULT=(100 101 102 103 104)

read -r -a ALGOS <<< "${ALGOS:-${ALGOS_DEFAULT[*]}}"
read -r -a SEEDS <<< "${SEEDS:-${SEEDS_DEFAULT[*]}}"

TOTAL_STEPS="${TOTAL_STEPS:-5000000}"

export GBRL_LOG_DIR="${GBRL_LOG_DIR:-$HOME/gbrl_runs}"
mkdir -p "$GBRL_LOG_DIR"
# Where the tuned configs live, searched in order: the first directory holding
# best_<algo>_ev_truck.json wins.  List the GBRL v2 search directory first so
# its configs take precedence over any older GBRL files in the main one.
BEST_DIRS="${BEST_DIRS:-${BEST_DIR:-$GBRL_LOG_DIR}}"

STDOUT_DIR="$GBRL_LOG_DIR/stdout"
mkdir -p "$STDOUT_DIR"

FAILED=()
TOTAL=0
START=$(date +%s)

echo "Starting EV truck final runs..."
echo "Agents: ${ALGOS[*]}"
echo "Seeds:  ${SEEDS[*]}"
echo "Steps:  $TOTAL_STEPS"
echo "Configs: first of [$BEST_DIRS] holding best_<algo>_ev_truck.json"
echo "Logs:   $GBRL_LOG_DIR"
echo "Stdout: $STDOUT_DIR"
echo "==================================================="

for algo in "${ALGOS[@]}"; do
    echo ">>> Agent: $algo <<<"

    BEST_DIR=""
    for d in $BEST_DIRS; do
        if [ -f "$d/best_${algo}_ev_truck.json" ]; then BEST_DIR="$d"; break; fi
    done
    if [ -z "$BEST_DIR" ]; then
        echo "!!! SKIPPED: no best_${algo}_ev_truck.json in any of: $BEST_DIRS"
        for seed in "${SEEDS[@]}"; do
            TOTAL=$((TOTAL + 1))
            FAILED+=("${algo}_ev_truck_seed${seed} (no config)")
        done
        continue
    fi

    echo "config: $BEST_DIR/best_${algo}_ev_truck.json"

    # terl_* is XGBoost on CPU; everything else uses the GPU, as in the search.
    if [[ $algo == terl_* ]]; then DEVICE=cpu; else DEVICE=cuda; fi

    for seed in "${SEEDS[@]}"; do
        TOTAL=$((TOTAL + 1))
        tag="${algo}_ev_truck_seed${seed}"
        log="$STDOUT_DIR/final_${tag}.log"

        echo "Running: $algo on ev_truck with Seed $seed"

        if python scripts/run_ev_truck_final.py \
                --algo "$algo" \
                --seed "$seed" \
                --total_steps "$TOTAL_STEPS" \
                --device "$DEVICE" \
                --best_dir "$BEST_DIR" \
                --log_dir "$GBRL_LOG_DIR" ${EV_EXTRA:-} 2>&1 | tee "$log"; then
            echo "Finished: $tag"
        else
            echo "!!! FAILED: $tag  (see $log)"
            FAILED+=("$tag")
        fi
        echo "---------------------------------------------------"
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
echo "All runs completed successfully."
echo "Summarise with: python scripts/collect_ev_final_results.py --log_dir $GBRL_LOG_DIR"