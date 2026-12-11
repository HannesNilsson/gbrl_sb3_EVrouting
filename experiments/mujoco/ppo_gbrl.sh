#!/bin/bash
#
# PPO, GBRL trees. From the LunarLanderContinuous config in
# experiments/gym/ppo_gbrl.sh, with MuJoCo gamma/lambda and reward-only
# normalisation.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

AGENT_ARGS="--algo_type=ppo_gbrl \
    --device=cuda \
    --num_envs=16 \
    --n_steps=512 \
    --batch_size=256 \
    --n_epochs=20 \
    --clip_range=0.2 \
    --ent_coef=0.0 \
    --gamma=0.99 \
    --gae_lambda=0.95 \
    --policy_lr=0.03113195249121072 \
    --value_lr=0.0031781512018050338 \
    $REWARD_ONLY_NORM"

run_agent
