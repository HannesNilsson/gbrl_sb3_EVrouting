#!/bin/bash
#
# AWR, neural network. The single config experiments/gym/awr_nn.sh uses for
# every gym env.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

AGENT_ARGS="--algo_type=awr_nn \
    --device=cuda \
    --actor_learning_rate=5e-05 \
    --critic_learning_rate=0.0001 \
    --batch_size=64 \
    --buffer_size=50000 \
    --ent_coef=4.044271827905092e-05 \
    --gamma=0.99 \
    --gae_lambda=0.95 \
    --learning_starts=10000 \
    --max_grad_norm=0.5 \
    --n_steps=2000 \
    --num_envs=1 \
    --wrapper=normalize"

run_agent
