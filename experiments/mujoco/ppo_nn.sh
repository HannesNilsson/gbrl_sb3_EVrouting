#!/bin/bash
#
# PPO, neural network. Standard PPO MuJoCo settings (Schulman et al. 2017):
# 2048 steps per rollout (8 envs x 256), minibatch 64, 10 epochs, lr 3e-4,
# clip 0.2, gamma 0.99, lambda 0.95, observation + reward normalisation.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

AGENT_ARGS="--algo_type=ppo_nn \
    --device=cuda \
    --num_envs=8 \
    --n_steps=256 \
    --batch_size=64 \
    --n_epochs=10 \
    --learning_rate=0.0003 \
    --clip_range=0.2 \
    --gamma=0.99 \
    --gae_lambda=0.95 \
    --ent_coef=0.0 \
    --max_grad_norm=0.5 \
    --wrapper=normalize"

run_agent
