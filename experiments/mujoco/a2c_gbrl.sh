#!/bin/bash
#
# A2C, GBRL trees. From the LunarLanderContinuous config in
# experiments/gym/a2c_gbrl.sh, with MuJoCo gamma/lambda and reward-only
# normalisation.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

AGENT_ARGS="--algo_type=a2c_gbrl \
    --device=cuda \
    --num_envs=32 \
    --n_steps=5 \
    --ent_coef=1e-05 \
    --gamma=0.99 \
    --gae_lambda=0.95 \
    --normalize_advantage=True \
    --vf_coef=0.5 \
    --policy_lr=0.16027457635754927 \
    --value_lr=0.04232447250591277 \
    $REWARD_ONLY_NORM"

run_agent
