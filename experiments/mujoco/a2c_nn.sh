#!/bin/bash
#
# A2C, neural network. SB3 A2C defaults (5-step rollouts, lr 7e-4, RMSprop)
# on 8 envs, gamma 0.99, observation + reward normalisation.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

AGENT_ARGS="--algo_type=a2c_nn \
    --device=cuda \
    --num_envs=8 \
    --n_steps=5 \
    --learning_rate=0.0007 \
    --gamma=0.99 \
    --gae_lambda=1.0 \
    --ent_coef=0.0 \
    --vf_coef=0.5 \
    --max_grad_norm=0.5 \
    --use_rms_prop=True \
    --wrapper=normalize"

run_agent
