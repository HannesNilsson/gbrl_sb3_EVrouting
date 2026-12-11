#!/bin/bash
#
# AWR, GBRL trees. From the LunarLanderContinuous config in
# experiments/gym/awr_gbrl.sh, with MuJoCo gamma/lambda and reward-only
# normalisation.  Needs buffers/replay_buffer.py patched as for ev_truck.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

AGENT_ARGS="--algo_type=awr_gbrl \
    --device=cuda \
    --num_envs=1 \
    --batch_size=1024 \
    --buffer_size=50000 \
    --gradient_steps=150 \
    --train_freq=2000 \
    --reward_mode=gae \
    --ent_coef=0 \
    --gamma=0.99 \
    --gae_lambda=0.95 \
    --policy_lr=0.05073960309815198 \
    --value_lr=0.10526702677422366 \
    $REWARD_ONLY_NORM"

run_agent
