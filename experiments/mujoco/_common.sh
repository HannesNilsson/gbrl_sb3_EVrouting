#!/bin/bash
#
# Shared by every experiments/mujoco/<agent>.sh (sourced, not run).
#
# Continuous-control benchmark: MuJoCo locomotion (gymnasium v4 envs, which is
# what gymnasium 0.29.1 ships; v5 needs gymnasium>=1.0), Box2D BipedalWalker,
# and SustainGym EV charging at the Caltech ACN site (env/sustaingym_ev.py;
# 54-dim action, 146-dim observation, ~12 ms/step).  Install the simulators with scripts/install_continuous_envs.sh.
#
# The caller sets AGENT_ARGS (its hyperparameters) and then calls run_agent.
#
# HYPERPARAMETERS ARE NOT TUNED FOR THESE ENVS.  NN agents use the standard
# MuJoCo settings for their algorithm; tree agents start from their own
# continuous-control configs in experiments/gym (LunarLanderContinuous for
# GBRL, Pendulum for TERL) with gamma/gae_lambda set to the usual MuJoCo
# values.  Treat results as a baseline until a search has been run.
#
# Usage: experiments/mujoco/<agent>.sh <env_name> [seed]
# GBRL_EXTRA_ARGS is appended last, so it overrides anything here, e.g.
#   GBRL_EXTRA_ARGS="--total_n_steps=50000" experiments/mujoco/ppo_nn.sh Hopper-v4 0

ENVS=(
    'Hopper-v4'
    'HalfCheetah-v4'
    'Walker2d-v4'
    'Ant-v4'
    'BipedalWalker-v3'
    'EVCharging-caltech'
)

ENV_NAME=${1:-}
SEED=${2:-}

valid=0
for e in "${ENVS[@]}"; do [ "$e" == "$ENV_NAME" ] && valid=1; done
if [ $valid -eq 0 ]; then
    echo "Usage: $0 <env_name> [seed]"
    echo "Valid environments are:"
    printf '  %s\n' "${ENVS[@]}"
    exit 1
fi

# gym and mujoco differ only in the run name (n_<env_type>_...): both go
# through gym.make in train.py.  sustaingym goes through env/sustaingym_ev.py.
TRAIN_ENV_NAME=$ENV_NAME
ENV_KWARGS=""
if [ "$ENV_NAME" == "BipedalWalker-v3" ]; then
    ENV_TYPE=gym
elif [ "$ENV_NAME" == "EVCharging-caltech" ]; then
    ENV_TYPE=sustaingym
    TRAIN_ENV_NAME=evcharging_caltech
    ENV_KWARGS="--env_kwargs=\"{\\\"site\\\": \\\"caltech\\\", \\\"period\\\": \\\"Summer 2021\\\"}\""
else
    ENV_TYPE=mujoco
fi

# 1M steps is the usual MuJoCo budget.
TOTAL_N_STEPS=1000000

# Reward-only normalisation for tree agents: rescales the critic's targets
# without moving observations under the tree splits.
REWARD_ONLY_NORM="--wrapper=normalize \
    --wrapper_kwargs=\"{\\\"training\\\": true, \\\"norm_obs\\\": false, \\\"norm_reward\\\": true}\""

run_agent() {
    local COMMAND="python scripts/train.py \
        --env_name=$TRAIN_ENV_NAME \
        --env_type=$ENV_TYPE \
        --total_n_steps=$TOTAL_N_STEPS \
        $ENV_KWARGS \
        $AGENT_ARGS"
    if [ -n "$SEED" ]; then
        COMMAND+=" --seed=$SEED"
    fi
    if [ -n "${GBRL_EXTRA_ARGS:-}" ]; then
        COMMAND+=" $GBRL_EXTRA_ARGS"
    fi
    echo "$COMMAND" | tr -s ' '
    eval "$COMMAND"
}
