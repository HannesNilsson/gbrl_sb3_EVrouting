#!/bin/bash
#
# TERL (hybrid_xgb) with the plain advantage-weighted gradient.  Same as
# terl_ppo.sh without --use_ppo_clip.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

AGENT_ARGS="--algo_type=hybrid_xgb \
    --device=cpu \
    --num_envs=4 \
    --obs_dependent_std=True \
    --gamma=0.99 \
    --gae_lambda=0.95 \
    --ppo_lr=0.07386839765272894 \
    --critic_lr=0.009417400570710336 \
    --xgb_eta=0.08200051762683408 \
    --awr_target_ess=0.07445209475266414 \
    --n_estimators=200 \
    --max_depth=5 \
    --awr_update_freq=4000 \
    --awr_buffer_size=20000 \
    --n_steps=256 \
    --n_ppo_epochs=1 \
    --ent_coef=2.545288293007366e-07 \
    $REWARD_ONLY_NORM"

run_agent
