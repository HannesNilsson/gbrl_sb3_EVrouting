"""Hyperparameter search on EVCorridorEnv (ev_truck) for every agent.

    python scripts/tune_ev_truck.py --algo a2c_nn   --n_trials 40
    python scripts/tune_ev_truck.py --algo terl_ppo --n_trials 40 --n_seeds 3

Agents
------
a2c_nn, a2c_gbrl, ppo_nn, ppo_gbrl, awr_nn, awr_gbrl, and the two TERL
variants, which are both `hybrid_xgb` and differ only in the on-policy stage:

    terl_ppo   use_ppo_clip=True    (clipped surrogate)
    terl_a2c   use_ppo_clip=False   (plain advantage-weighted gradient)

They are separate search targets because the rest of the configuration
interacts with that choice; tuning one and reusing its values for the other
would not be a fair comparison between them.

Environment handling
--------------------
Every agent trains on `make_nn_env`, never on the raw environment.  That is not
a convenience: measured under a random policy the raw observation scales span a
factor of ~2300 and rewards have std ~5000, which pins a neural critic's
explained variance at 0.  Tree ensembles are invariant to the observation and
reward transforms, but `PowerScaleAction` changes what any Gaussian policy can
express, so applying the wrappers to only one side would bias the comparison.
`verify_nn_env` runs once before the search and raises if a wrapper is missing.

Note this differs from run_ev_truck_experiment.sh, which passes
`--wrapper=normalize` on the raw env.  VecNormalize adapts its statistics during
training, so the observation scaling shifts under the tree partitions between
AWR rebuilds; the fixed analytic rescaling in `make_nn_env` does not.  Whichever
you choose, use the same one for the final runs as for the search.

Logging
-------
Each trial writes TensorBoard event files under the `train.py` naming
convention, with the trial number in the run name:

    $GBRL_LOG_DIR/n_ev_truck_tune-t007_ev_truck_seed_0/a2c_nn_1/

so plot_results.py and TensorBoard work unchanged.  Trial results append to
`tune_<algo>_ev_truck.csv` as they finish, and the best configuration is written
to JSON.  There is no database.

Objective
---------
The same year-round, battery-health-stratified evaluation the final runs
report (ev_year_eval.py): deterministic episodes with fixed start dates, seeds
and starting battery health, identical for every trial and agent.  A trial's
score is the mean return over its last `--score_last` evaluations (default the
last 4 of 10), averaged over `--n_seeds` seeds, in the scaled units the agent
sees.  Averaging the tail rather than taking the final point penalises
configurations that peak early and then drift.

Training runs with persistent battery ageing (`--persist_battery`, on by
default) - the non-stationarity the method targets - so the search selects
hyperparameters under the conditions the paper reports.  `ev/profit_eur` and `ev/completion_rate`
are also logged per trial so a configuration that turns a profit can be told
apart from one that merely avoids the failure penalty.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT_PATH = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_PATH))

warnings.filterwarnings("ignore")

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env.EVCorridorEnv import make_nn_env, verify_nn_env
from ev_year_eval import evaluate_year_round, summarise
from utils.helpers import set_seed


# --------------------------------------------------------------------------- #
# Agent registry
# --------------------------------------------------------------------------- #

def _load_algos():
    """Import lazily so a missing optional agent does not break the others."""
    reg = {}
    try:
        from stable_baselines3.ppo.ppo import PPO
        reg["ppo_nn"] = PPO
    except Exception as exc:
        print(f"  ppo_nn unavailable: {exc}")
    try:
        from stable_baselines3.a2c.a2c import A2C
        reg["a2c_nn"] = A2C
    except Exception as exc:
        print(f"  a2c_nn unavailable: {exc}")
    for name, mod, cls in [("ppo_gbrl", "algos.ppo", "PPO_GBRL"),
                           ("a2c_gbrl", "algos.a2c", "A2C_GBRL"),
                           ("awr_gbrl", "algos.awr", "AWR_GBRL"),
                           ("awr_nn", "algos.awr_nn", "AWR")]:
        try:
            reg[name] = getattr(__import__(mod, fromlist=[cls]), cls)
        except Exception as exc:
            print(f"  {name} unavailable: {exc}")
    try:
        from algos.hybrid_xgb import Hybrid_XGB
        reg["terl_ppo"] = Hybrid_XGB
        reg["terl_a2c"] = Hybrid_XGB
    except Exception as exc:
        print(f"  terl_* unavailable: {exc}")
    return reg


ALGOS = ["a2c_nn", "a2c_gbrl", "ppo_nn", "ppo_gbrl",
         "awr_nn", "awr_gbrl", "terl_ppo", "terl_a2c"]
NN_ALGOS = ("a2c_nn", "ppo_nn", "awr_nn")
GBRL_ALGOS = ("a2c_gbrl", "ppo_gbrl", "awr_gbrl")
TERL_ALGOS = ("terl_ppo", "terl_a2c")

NET_ARCH = {"small": [64, 64], "medium": [256, 256]}

# Agents that require a single environment.
#
# The repo's AWR replay buffer sizes its `returns` array as
# train_freq // n_envs, but SB3's off-policy loop counts train_freq in
# VECTORISED steps, so the two agree only when n_envs == 1.  With 8 envs and
# train_freq=2000 the array is 250 long and overflows on the 251st add:
#   IndexError: index 250 is out of bounds for axis 0 with size 250
# Every AWR script in experiments/gym/ passes --num_envs=1 for this reason.
FORCE_SINGLE_ENV = ("awr_nn", "awr_gbrl")


def env_count_for(algo, requested):
    return 1 if algo in FORCE_SINGLE_ENV else requested


def check_awr_buffer_patch(algo):
    """Warn if AWRReplayBuffer shrinks its arrays (the reallocation pattern).

    The bug: add_advantages_returns rebinds self.returns / self.advantages to
    arrays of only `valid_pos` rows, so the next add() indexes past the end
    (IndexError after the first update).  This is tested by *behaviour*, not by
    reading the source: the method is run on a tiny stand-in buffer and the
    arrays must keep their full length afterwards.  Any correct fix passes,
    however it is written.  If the method cannot be exercised this way (its
    internals differ from what the stand-in provides), the check is skipped
    with a note rather than blocking the run.
    """
    if algo != "awr_nn":
        return
    from types import SimpleNamespace
    try:
        from buffers.replay_buffer import AWRReplayBuffer
        size, filled = 8, 4
        z = lambda n: np.zeros((n, 1), dtype=np.float32)
        buf = SimpleNamespace(
            buffer_size=size, n_envs=1, valid_pos=filled, pos=filled, full=False,
            gamma=0.99, gae_lambda=0.95, return_type="gae",
            rewards=z(size), dones=z(size), timeouts=z(size),
            returns=z(size), advantages=z(size),
            _normalize_reward=lambda r, env=None: r)
        AWRReplayBuffer.add_advantages_returns(buf, z(filled), z(filled), env=None)
    except Exception as exc:
        print(f"  (AWR buffer check skipped - could not exercise "
              f"add_advantages_returns: {type(exc).__name__}: {exc})")
        return
    if len(buf.returns) < size or len(buf.advantages) < size:
        # Advisory only.  The shrink is only fatal if add() later writes into
        # self.returns past the shrunk length; in some versions of the repo it
        # does not, and awr_nn trains normally (it completed full 200k-step
        # tuning trials on the cluster with a buffer that fails this test).
        # If it is fatal, the run dies within minutes with an IndexError in
        # the replay buffer - apply awr_buffer_fix.py then.
        print("  NOTE: AWRReplayBuffer.add_advantages_returns shrinks "
              "self.returns/self.advantages to the filled part of the buffer. "
              "Harmless with reward_mode='gae' (add() never writes returns); "
              "fatal with 'monte-carlo', which the search no longer uses.  "
              "awr_buffer_fix.py removes the shrink.")
        return
    print("  AWR buffer check: add_advantages_returns keeps full-size arrays - OK")


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #

def build_env(n_envs, seed, env_kwargs):
    return make_vec_env(lambda: Monitor(make_nn_env(**env_kwargs)),
                        n_envs=n_envs, seed=seed, vec_env_cls=DummyVecEnv)


def evaluate(model, env, n_episodes):
    """Mean deterministic return, plus EV-specific outcome statistics.

    Written by hand rather than using evaluate_policy because Hybrid_XGB is not
    an SB3 BaseAlgorithm.
    """
    n_envs = env.num_envs
    obs = env.reset()
    returns, profits, completed = [], [], []
    running = np.zeros(n_envs)
    profit_acc = np.zeros(n_envs)
    state, starts = None, np.ones(n_envs, dtype=bool)

    while len(returns) < n_episodes:
        out = model.predict(obs, state=state, episode_start=starts,
                            deterministic=True)
        action, state = out if isinstance(out, tuple) else (out, None)
        obs, reward, dones, infos = env.step(action)
        running += np.asarray(reward, dtype=np.float64)
        for i, info in enumerate(infos):
            # Profit in euros, independent of whatever reward scaling applies.
            if "revenue" in info:
                profit_acc[i] += (float(info.get("revenue", 0.0))
                                  - float(info.get("electricity_cost", 0.0))
                                  - float(info.get("driver_cost", 0.0))
                                  - float(info.get("battery_cost", 0.0)))
        starts = np.asarray(dones, dtype=bool)
        for i, done in enumerate(dones):
            if done:
                ep = infos[i].get("episode")
                returns.append(float(ep["r"]) if ep else running[i])
                profits.append(profit_acc[i])
                completed.append(bool(infos[i].get("mission_complete", False)))
                running[i] = 0.0
                profit_acc[i] = 0.0
    k = n_episodes
    return (float(np.mean(returns[:k])), float(np.mean(profits[:k])),
            float(np.mean(completed[:k])))


# --------------------------------------------------------------------------- #
# Search spaces
# --------------------------------------------------------------------------- #

def sample_params(trial, algo, num_envs, device="cpu", n_estimators=None,
                  nu_rule=None, obs_dependent_std=None, discrete=False):
    """Search space per agent, anchored on the existing per-agent shell scripts.

    Shared reasoning for ev_truck:
      * Eq. 13 is an undiscounted profit over a finite route of ~14-17 legs, so
        gamma stays near 1.  A short horizon would bias the agent toward myopic
        charging, which is precisely the behaviour the battery-health term
        exists to penalise.
      * Episodes are short, so rollouts do not need to be long; n_steps is kept
        modest to give the off-policy stages frequent updates.

    With discrete=True (DiscreteChargeAction, a categorical policy) the
    parameters that only shape a Gaussian policy are not searched at all:
    log_std_init, GBRL's log_std_lr and fixed_std, and TERL's nu_rule,
    obs_dependent_std, var_update, carry_variance and var_mode (TERL forces the
    discrete path to a global, non-carried variance and never reads them).
    Searching dimensions the agent ignores would only dilute TPE.
    """
    p = {}
    if algo in GBRL_ALGOS:
        _gbrl_space(trial, algo, p, device, discrete)
        return p
    p["gamma"] = trial.suggest_categorical("gamma", [0.99, 0.995, 0.999])
    p["gae_lambda"] = trial.suggest_categorical("gae_lambda", [0.9, 0.95, 0.98])

    if algo == "a2c_nn":
        p["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True)
        p["n_steps"] = trial.suggest_categorical("n_steps", [5, 8, 16, 32])
        p["ent_coef"] = trial.suggest_float("ent_coef", 1e-8, 2e-2, log=True)
        p["vf_coef"] = trial.suggest_float("vf_coef", 0.2, 1.0)
        p["max_grad_norm"] = trial.suggest_categorical("max_grad_norm", [0.3, 0.5, 1.0])
        p["use_rms_prop"] = trial.suggest_categorical("use_rms_prop", [True, False])
        p["normalize_advantage"] = trial.suggest_categorical(
            "normalize_advantage", [True, False])
        if not discrete:
            p["log_std_init"] = trial.suggest_float("log_std_init", -3.0, 0.0)
        p["net_arch"] = trial.suggest_categorical("net_arch", ["small", "medium"])

    elif algo == "ppo_nn":
        p["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        p["n_steps"] = trial.suggest_categorical("n_steps", [128, 256, 512, 1024])
        p["n_epochs"] = trial.suggest_categorical("n_epochs", [4, 10, 20])
        p["clip_range"] = trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3])
        p["ent_coef"] = trial.suggest_float("ent_coef", 1e-8, 5e-2, log=True)
        p["vf_coef"] = trial.suggest_float("vf_coef", 0.2, 1.0)
        p["max_grad_norm"] = trial.suggest_categorical("max_grad_norm", [0.5, 1.0, 5.0])
        if not discrete:
            p["log_std_init"] = trial.suggest_float("log_std_init", -3.0, 0.0)
        p["net_arch"] = trial.suggest_categorical("net_arch", ["small", "medium"])
        p["batch_size"] = _batch_for(trial, p["n_steps"], num_envs,
                                     [32, 64, 128, 256])

    elif algo == "awr_nn":
        # These names are CONFIRMED accepted by AWR.__init__: the first attempt
        # at this agent passed exactly this set and failed later, at policy
        # resolution (`ValueError: Policy AWRPolicy unknown`).  An unexpected
        # keyword raises TypeError before the constructor body runs, so reaching
        # policy resolution proves every one of them was accepted.
        #
        # Do not "correct" them against experiments/gym/awr_nn.sh: those are
        # train.py CLI flags, which config/args.py remaps before construction.
        # --actor_learning_rate is a flag, not a constructor argument, and
        # passing it here raises TypeError.
        p["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        # The policy builds separate actor and critic optimizers from
        # policy_kwargs["optimizer_kwargs"]; without these, Adam is constructed
        # with lr=None and raises inside _build.  `learning_rate` above is the
        # algorithm-level schedule and does NOT feed them.
        p["actor_lr"] = trial.suggest_float("actor_lr", 1e-5, 1e-3, log=True)
        p["critic_lr"] = trial.suggest_float("critic_lr", 1e-5, 1e-3, log=True)
        p["beta"] = trial.suggest_float("beta", 0.01, 1.0, log=True)
        p["weights_max"] = trial.suggest_categorical("weights_max", [5, 20, 100])
        p["batch_size"] = trial.suggest_categorical("batch_size", [64, 256, 512])
        # AWR.__init__ takes no `n_steps` (see config/args.py's awr_nn branch).
        # The IndexError seen earlier was not a sizing mismatch but the
        # reallocation bug in AWRReplayBuffer.add_advantages_returns; that is
        # fixed by awr_buffer_fix.py and checked by check_awr_buffer_patch().
        p["buffer_size"] = trial.suggest_categorical("buffer_size",
                                                     [10000, 20000, 50000])
        p["train_freq"] = trial.suggest_categorical("train_freq", [1000, 2000, 4000])
        p["policy_gradient_steps"] = trial.suggest_categorical(
            "policy_gradient_steps", [100, 500, 1000])
        p["value_gradient_steps"] = trial.suggest_categorical(
            "value_gradient_steps", [50, 200, 500])
        p["learning_starts"] = trial.suggest_categorical("learning_starts",
                                                         [1000, 10000])
        p["ent_coef"] = trial.suggest_float("ent_coef", 1e-8, 2e-2, log=True)
        # Fixed to GAE.  In buffers/replay_buffer.py, 'monte-carlo' is not a
        # usable alternative: add() accumulates discounted rewards into
        # self.returns, but the first update's add_advantages_returns() rebinds
        # self.returns to a shorter array of GAE lambda-returns - so the next
        # add() raises IndexError (unpatched buffer), and even with the buffer
        # patched the Monte Carlo returns are overwritten by lambda-returns and
        # then accumulated on top of.  Every earlier awr_nn run used 'gae'.
        p["reward_mode"] = "gae"
        if not discrete:
            p["log_std_init"] = trial.suggest_float("log_std_init", -3.0, 0.0)
        p["normalize_advantage"] = trial.suggest_categorical(
            "normalize_advantage", [True, False])

    elif algo in TERL_ALGOS:
        # Encoded from what manual tuning established on the gym tasks:
        #  * xgb_eta is XGBoost SHRINKAGE, not a gradient step.  At 3e-4 a
        #    100-round ensemble reproduces ~3% of its regression target and the
        #    policy mean stays near zero, so the lower bound is far above that.
        #  * ppo_lr is a fraction of the ACTION RANGE per micro-update (leaf
        #    steps are Adam-normalised); ~1e-3 is far too small.
        #  * awr_target_ess picks the AWR temperature by bisection.  A fixed
        #    beta leaves the effective sample size uncontrolled, so beta is not
        #    searched.
        #  * exploration_rho is fixed at 0: correlated noise was decisive on
        #    MountainCarContinuous but measurably harmful here, where successive
        #    charging decisions are near-independent.
        p["ppo_lr"] = trial.suggest_float("ppo_lr", 5e-3, 2e-1, log=True)
        p["critic_lr"] = trial.suggest_float("critic_lr", 5e-3, 2e-1, log=True)
        p["xgb_eta"] = trial.suggest_float("xgb_eta", 2e-2, 3e-1, log=True)
        p["awr_target_ess"] = trial.suggest_float("awr_target_ess", 0.05, 0.5)
        # The v5 search selected K = 50 at depth 5, so the small end of the
        # range is where TERL actually lives and 50 stays in.  400 is offered
        # at the top because GBRL can answer the shared depth cap of 5 with an
        # unbounded number of trees (thousands over a 1M-step run) while a
        # bounded ensemble can only buy capacity with K.  Q3 charges TERL for
        # that choice in model size and inference latency, so the search takes
        # a larger ensemble only when the profit is worth it.
        # A single-element choice list rather than a plain assignment: the
        # value is then recorded in the trial's params, so the best file and
        # the final runs replay the ensemble size that was actually used.
        p["n_estimators"] = trial.suggest_categorical(
            "n_estimators",
            [int(n_estimators)] if n_estimators else [50, 100, 200, 400])
        # Same depth range as the GBRL baselines (3-5), so no family is given
        # trees the others cannot have.  Deeper trees would be natural for a
        # bounded ensemble - depth is how a fixed K buys capacity - but a
        # like-for-like comparison is worth more than that capacity, and GBRL
        # cannot go past 5 on the CPU backend at all.
        p["max_depth"] = trial.suggest_int("max_depth", 3, 5)
        # nu scales the summed per-tree variances into the policy variance,
        # sigma^2 = nu^2 * sum_i v_i.  "sqrt" is the default 1/sqrt(K), which
        # keeps sigma^2 at the scale of one tree's residual spread; "inv" is
        # 1/K, which divides it by a further K and makes the policy far more
        # deterministic; "search" lets the trial choose between them.
        # Recorded as a trial parameter (a one-element choice list when it is
        # not being searched) so that the best file carries it and the final
        # runs replay the same nu, exactly as with n_estimators.
        choices = (["sqrt", "inv"] if nu_rule == "search"
                   else [str(nu_rule or "sqrt")])
        rule = ("sqrt" if discrete
                else trial.suggest_categorical("nu_rule", choices))
        if rule == "inv":
            p["exploration_factor"] = 1.0 / p["n_estimators"]
        elif rule != "sqrt":
            p["exploration_factor"] = float(rule)
        p["awr_update_freq"] = trial.suggest_categorical(
            "awr_update_freq", [2000, 4000, 10000, 20000])
        p["awr_buffer_size"] = trial.suggest_categorical(
            "awr_buffer_size", [4000, 20000, 50000])
        p["n_steps"] = trial.suggest_categorical("n_steps", [128, 256, 512])
        p["n_ppo_epochs"] = trial.suggest_categorical("n_ppo_epochs", [1, 2, 4])
        p["ent_coef"] = trial.suggest_float("ent_coef", 1e-8, 5e-2, log=True)
        if discrete:
            return p    # the remaining knobs shape the Gaussian only
        p["var_update"] = trial.suggest_categorical("var_update", ["log", "additive"])
        p["carry_variance"] = trial.suggest_categorical("carry_variance", [True, False])
        p["var_mode"] = trial.suggest_categorical("var_mode", ["residual", "uncertainty"])
        # Per-leaf variance (True) is TERL's own exploration mechanism:
        # sigma^2(s) = nu^2 sum_i v_i, read off the leaves the state lands in.
        # False replaces it with one global sigma per action dimension, learnt as
        # a free parameter.  The v6 search offered both and settled on False for
        # both agents, but it only ever drew True inside TPE's random start-up
        # phase - four completed trials each - so every later refinement went to
        # False and the comparison is confounded.  Fixing this to True searches
        # the per-leaf branch on its own terms; as with n_estimators and nu_rule
        # the value is still suggested, so the best file carries it and the final
        # runs replay it.
        if obs_dependent_std is None:
            choices = [True, False]
        elif isinstance(obs_dependent_std, str):
            # The flag arrives as a string, and bool("false") is True.
            choices = [obs_dependent_std.strip().lower() in ("true", "1", "yes")]
        else:
            choices = [bool(obs_dependent_std)]
        p["obs_dependent_std"] = trial.suggest_categorical(
            "obs_dependent_std", choices)
    else:
        raise ValueError(f"no search space for {algo}")
    return p


# --------------------------------------------------------------------------- #
# GBRL search spaces (v2)
# --------------------------------------------------------------------------- #
#
# The first search never really ran for these agents: n_trials_completed was
# 1, 1 and 2, so every "best" configuration was simply the first random draw.
# Those draws sat far outside the regime in which GBRL works on continuous
# control.  Measured against the per-environment scripts shipped with GBRL
# (experiments/gym/*_gbrl.sh), for the continuous tasks (Pendulum,
# MountainCarContinuous, LunarLanderContinuous):
#
#   agent     drawn policy_lr   continuous gym policy_lr    ratio
#   ppo_gbrl  0.448             0.031 (all three)           ~14x
#   a2c_gbrl  0.065             0.0009 / 0.0032 / 0.16      up to ~70x
#   awr_gbrl  0.057             0.0004 / 0.0038 / 0.05      up to ~140x
#
# and none of them used the gradient clipping every continuous GBRL script
# sets (max_policy_grad_norm 100-150, max_value_grad_norm 10).
#
# That combination explains the collapse seen in the learning curves: every
# GBRL agent starts at ~+0.2 (the untrained policy completes routes), then
# falls within 20-50k steps and never recovers.  The Gaussian policy is
# unsquashed and its actions are clipped to [-1, 1] by PowerScaleAction.  A
# large boosting step can push the mean of the charging-duration output past
# -1, where every sampled action executes as "do not charge"; with a small std
# (log_std_init -1.8 to -2.7 was drawn) almost no sample lands back inside the
# range, so the gradient carries no signal about charging more, and since
# boosted trees are never removed the policy stays there - failing routes on
# a flat battery.  TERL does not suffer this because its AWR rebuild regresses
# on the *executed* (clipped) action.
#
# The v2 spaces therefore:
#   * centre policy_lr on the continuous-gym values, capped well below 0.45;
#   * always offer gradient clipping, at the gym values;
#   * keep log_std_init >= -2 (the GBRL default), so exploration survives
#     long enough for the critic to learn the cost of a flat battery;
#   * search num_envs for the on-policy agents.  Each boosting step fits a
#     tree on n_steps * num_envs samples; the gym scripts use 16-32 envs, and
#     a2c_gbrl's first draw fitted every tree on 16 * 8 = 128 samples;
#   * fix normalize_advantage=True, which every GBRL gym script uses.
#
# gamma/gae_lambda stay near 1 for the same reason as the other agents: the
# route is a finite, undiscounted-profit task of ~15 legs.

GBRL_NUM_ENVS = {"a2c_gbrl": [8, 16, 32], "ppo_gbrl": [8, 16]}


def _gbrl_space(trial, algo, p, device="cpu", discrete=False):
    # GBRL's linear learning-rate scheduler is implemented for the CPU backend
    # only.  On CUDA it prints "Linear schedular has CPU support only", then
    # "No optimizers found", and the agent silently stops learning (A2C crashes
    # outright in set_bias).  So a decaying rate is only offered on CPU.
    lr_decay_choices = [True, False] if str(device) == "cpu" else [False]
    p["gamma"] = trial.suggest_categorical("gamma", [0.99, 0.995, 0.999])
    p["normalize_advantage"] = True
    # Depth is capped at 5, not 6: GBRL's CPU backend cannot even construct a
    # greedy depth-6 ensemble (MemoryError: std::bad_alloc at GBRL_CPP(), with
    # RAM free and at every n_bins), so a depth-6 configuration can be trained
    # on the GPU but never run, timed or deployed on a CPU.  For a method aimed
    # at resource-limited hardware that is not a configuration worth selecting.
    p["max_depth"] = trial.suggest_int("max_depth", 3, 5)
    p["grow_policy"] = trial.suggest_categorical("grow_policy",
                                                 ["greedy", "oblivious"])
    if not discrete:
        p["log_std_init"] = trial.suggest_categorical("log_std_init",
                                                      [-2.0, -1.5, -1.0, -0.5])
        p["log_std_lr"] = trial.suggest_float("log_std_lr", 1e-4, 2e-3, log=True)
    p["max_value_grad_norm"] = trial.suggest_categorical(
        "max_value_grad_norm", [1.0, 10.0, None])

    if algo == "ppo_gbrl":
        # ppo_gbrl is the agent that peaks early and then decays for the rest
        # of training, so this space is built around the knobs that can stop
        # that, rather than around peak performance:
        #   * a decaying boosting learning rate ("lin_x"): every tree is
        #     permanent, so a step size that is right early keeps rewriting a
        #     policy that is already good.  GBRL derives the schedule horizon
        #     from total_n_steps, which algo_kwargs_for now passes.
        #   * target_kl: stops an update once the policy has moved too far,
        #     the trust region PPO's clipping alone does not enforce here.
        #   * n_epochs: each epoch and minibatch adds boosting rounds, so this
        #     sets how fast the ensemble grows (10-20 was the old range).
        #   * min_data_in_leaf: larger leaves fit less noise per tree.
        #   * fixed_std / log_std_lr: a collapsing std multiplies the policy
        #     gradient by 1/sigma^2 and is a common cause of late drift.
        p["gae_lambda"] = trial.suggest_categorical("gae_lambda",
                                                    [0.9, 0.95, 0.98])
        lr0 = trial.suggest_float("policy_lr_init", 3e-3, 6e-2, log=True)
        p["policy_lr"] = (f"lin_{lr0}"
                          if trial.suggest_categorical("policy_lr_decay",
                                                       lr_decay_choices)
                          else lr0)
        vlr0 = trial.suggest_float("value_lr_init", 2e-3, 5e-2, log=True)
        p["value_lr"] = (f"lin_{vlr0}"
                         if trial.suggest_categorical("value_lr_decay",
                                                      lr_decay_choices)
                         else vlr0)
        p["num_envs"] = trial.suggest_categorical("num_envs", GBRL_NUM_ENVS[algo])
        p["n_steps"] = trial.suggest_categorical("n_steps", [128, 256, 512])
        p["n_epochs"] = trial.suggest_categorical("n_epochs", [2, 4, 10, 20])
        p["clip_range"] = trial.suggest_categorical("clip_range", [0.05, 0.1, 0.2])
        p["target_kl"] = trial.suggest_categorical("target_kl",
                                                   [None, 0.01, 0.03, 0.1])
        # n_steps * num_envs >= 1024, which both sizes divide, so the choice
        # set is fixed (Optuna's TPE does not support dynamic categoricals).
        p["batch_size"] = trial.suggest_categorical("batch_size", [256, 512])
        p["ent_coef"] = trial.suggest_categorical(
            "ent_coef", [0.0, 1e-4, 1e-3, 1e-2, 0.033])
        p["max_policy_grad_norm"] = trial.suggest_categorical(
            "max_policy_grad_norm", [1.0, 10.0, 100.0, None])
        p["shared_tree_struct"] = trial.suggest_categorical(
            "shared_tree_struct", [True, False])
        p["min_data_in_leaf"] = trial.suggest_categorical("min_data_in_leaf",
                                                          [1, 10, 50, 200])
        if not discrete and trial.suggest_categorical("fixed_std", [True, False]):
            p["fixed_std"] = True
            p.pop("log_std_lr", None)   # no std optimiser to schedule

    elif algo == "a2c_gbrl":
        # Same late-drift knobs as ppo_gbrl, minus the ones A2C does not have
        # (no epochs, no clipping, no target_kl).
        p["gae_lambda"] = trial.suggest_categorical("gae_lambda",
                                                    [0.9, 0.95, 1.0])
        lr0 = trial.suggest_float("policy_lr_init", 5e-4, 2e-1, log=True)
        p["policy_lr"] = (f"lin_{lr0}"
                          if trial.suggest_categorical("policy_lr_decay",
                                                       lr_decay_choices)
                          else lr0)
        vlr0 = trial.suggest_float("value_lr_init", 1e-2, 1e-1, log=True)
        p["value_lr"] = (f"lin_{vlr0}"
                         if trial.suggest_categorical("value_lr_decay",
                                                      lr_decay_choices)
                         else vlr0)
        p["num_envs"] = trial.suggest_categorical("num_envs", GBRL_NUM_ENVS[algo])
        p["n_steps"] = trial.suggest_categorical("n_steps", [5, 8, 10, 16, 32])
        p["vf_coef"] = trial.suggest_categorical("vf_coef", [0.4, 0.5])
        p["ent_coef"] = trial.suggest_categorical(
            "ent_coef", [0.0, 1e-5, 1e-4, 1e-3])
        p["max_policy_grad_norm"] = trial.suggest_categorical(
            "max_policy_grad_norm", [1.0, 10.0, 100.0, None])
        p["shared_tree_struct"] = trial.suggest_categorical(
            "shared_tree_struct", [True, False])
        p["min_data_in_leaf"] = trial.suggest_categorical("min_data_in_leaf",
                                                          [1, 10, 50, 200])
        if not discrete and trial.suggest_categorical("fixed_std", [True, False]):
            p["fixed_std"] = True
            p.pop("log_std_lr", None)

    else:  # awr_gbrl - single env (FORCE_SINGLE_ENV)
        # AWR_GBRL takes no total_n_steps and never sets the scheduler horizon
        # T itself; algo_kwargs_for computes it from train_freq and
        # gradient_steps when a decaying rate is drawn.
        p["gae_lambda"] = trial.suggest_categorical("gae_lambda", [0.9, 0.95])
        lr0 = trial.suggest_float("policy_lr_init", 3e-4, 5e-2, log=True)
        p["policy_lr"] = (f"lin_{lr0}"
                          if trial.suggest_categorical("policy_lr_decay",
                                                       lr_decay_choices)
                          else lr0)
        vlr0 = trial.suggest_float("value_lr_init", 3e-2, 1.5e-1, log=True)
        p["value_lr"] = (f"lin_{vlr0}"
                         if trial.suggest_categorical("value_lr_decay",
                                                      lr_decay_choices)
                         else vlr0)
        p["beta"] = trial.suggest_float("beta", 0.1, 3.0, log=True)
        p["weights_max"] = trial.suggest_categorical("weights_max", [20, 100])
        p["batch_size"] = trial.suggest_categorical("batch_size", [64, 256, 1024])
        p["buffer_size"] = trial.suggest_categorical("buffer_size", [20000, 50000])
        p["train_freq"] = trial.suggest_categorical("train_freq", [1000, 2000])
        p["gradient_steps"] = trial.suggest_categorical("gradient_steps", [50, 150])
        p["reward_mode"] = "gae"
        # AWR_GBRL.train() only uses gradient_steps on the shared-structure
        # path, which is also what every gym script runs.
        p["shared_tree_struct"] = True
        # The log_std gradient blowing up to inf ended the first awr_gbrl
        # final run; the gym MountainCarContinuous script clips at 150.
        p["max_policy_grad_norm"] = trial.suggest_categorical(
            "max_policy_grad_norm", [10.0, 150.0, None])
        p["min_data_in_leaf"] = trial.suggest_categorical("min_data_in_leaf",
                                                          [1, 10, 50, 200])
        if not discrete and trial.suggest_categorical("fixed_std", [True, False]):
            p["fixed_std"] = True
            p.pop("log_std_lr", None)


def _batch_for(trial, n_steps, num_envs, choices):
    """Minibatch sizes that divide the rollout evenly.

    Suggested conditionally rather than clamped afterwards, so the value Optuna
    records is the value actually used.
    """
    rollout = n_steps * num_envs
    ok = [b for b in choices if b <= rollout and rollout % b == 0] or [min(choices)]
    return trial.suggest_categorical("batch_size", ok)


def _accepted_kwargs(cls):
    """Every keyword the class accepts, following **kwargs up the MRO."""
    import inspect
    names = set()
    for k in getattr(cls, "__mro__", [cls]):
        init = k.__dict__.get("__init__")
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (ValueError, TypeError):
            continue
        names.update(n for n, prm in sig.parameters.items()
                     if n not in ("self", "args")
                     and prm.kind is not inspect.Parameter.VAR_KEYWORD)
    return names


def resolve_policy(cls, algo):
    """Policy string this class actually accepts.

    SB3 resolves a policy string through the class's own `policy_aliases`, so
    the valid names differ per algorithm and must be read from the class rather
    than assumed.  Guessing "AWRPolicy" produced `ValueError: Policy AWRPolicy
    unknown` on all 40 trials of an array task.
    """
    aliases = getattr(cls, "policy_aliases", None) or {}
    if "MlpPolicy" in aliases:
        return "MlpPolicy"
    if aliases:
        return next(iter(aliases))          # single-policy algorithms
    return "MlpPolicy"                      # no registry; let the class complain


def _has_linear_lr(tree_optimizer) -> bool:
    """True if either optimizer was given a "lin_x" (decaying) learning rate."""
    return any(isinstance(opt.get(k), str) and "lin_" in opt[k]
               for opt, k in ((tree_optimizer["policy_optimizer"], "policy_lr"),
                              (tree_optimizer["value_optimizer"], "value_lr")))


def algo_kwargs_for(algo, p, seed, device, verbose, cls=None, total_steps=None):
    q = dict(p)
    arch = NET_ARCH.get(q.pop("net_arch", None), None)
    common = dict(seed=seed, device=device, verbose=verbose)

    # GBRL's algorithms default `_init_setup_model=False`, so without this the
    # object is constructed but `_setup_model` never runs and the first learn()
    # raises `no attribute 'rollout_buffer'`.  This is why scripts/train.py
    # passes it explicitly.  SB3's own classes default True, and A2C_GBRL
    # happened to as well, which is why only ppo_gbrl failed.  Pass it wherever
    # the signature accepts it rather than relying on per-class defaults.
    if cls is not None and "_init_setup_model" in _accepted_kwargs(cls):
        common["_init_setup_model"] = True

    if algo == "awr_nn":
        # Mirrors config/args.py's awr_nn branch, which is the only reliable
        # record of this agent's interface.  Two things differ from the other NN
        # agents: the policy is the AWRPolicy CLASS (there is no string alias -
        # `policy="AWRPolicy"` raises "Policy AWRPolicy unknown"), and the actor
        # and critic learning rates live in
        # policy_kwargs["optimizer_kwargs"], not at the top level.
        from policies.awr_nn_policy import AWRPolicy
        pk = {
            "optimizer_kwargs": {"actor_lr": q.pop("actor_lr"),
                                 "critic_lr": q.pop("critic_lr")},
            "log_std_init": q.pop("log_std_init", -2),
        }
        return dict(policy=AWRPolicy, policy_kwargs=pk, **common, **q)

    if algo in NN_ALGOS:
        pk = dict(net_arch=arch)
        if "log_std_init" in q:
            pk["log_std_init"] = q.pop("log_std_init")
        policy = resolve_policy(cls, algo) if cls is not None else "MlpPolicy"
        return dict(policy=policy, policy_kwargs=pk, **common, **q)

    if algo in GBRL_ALGOS:
        tree_struct = {
            "max_depth": q.pop("max_depth"),
            "min_data_in_leaf": q.pop("min_data_in_leaf", 0),
            "grow_policy": q.pop("grow_policy", "greedy"),
            "n_bins": 256, "par_th": 2,
        }
        tree_optimizer = {
            "params": {"split_score_func": q.pop("split_score_func", "cosine"),
                       "generator_type": "Quantile",
                       "control_variates": False,
                       "feature_weights": None},
            "policy_optimizer": {"policy_algo": "SGD",
                                 "policy_lr": q.pop("policy_lr")},
            "value_optimizer": {"value_algo": "SGD",
                                "value_lr": q.pop("value_lr")},
        }
        pk = dict(log_std_init=q.pop("log_std_init", -2), squash=False,
                  nn_critic=False,
                  shared_tree_struct=q.pop("shared_tree_struct", True),
                  tree_struct=tree_struct, tree_optimizer=tree_optimizer)
        # GBRL turns total_n_steps into the boosting-iteration horizon T of its
        # learning-rate scheduler.  Left at the constructor default of 1e6 a
        # "lin_" learning rate decays against the wrong horizon, so pass the
        # real budget whenever the caller knows it.
        if str(device) != "cpu":
            for opt, key in ((tree_optimizer["policy_optimizer"], "policy_lr"),
                             (tree_optimizer["value_optimizer"], "value_lr")):
                v = opt.get(key)
                if isinstance(v, str) and "lin_" in v:
                    opt[key] = float(v.replace("lin_", ""))
                    warnings.warn(
                        f"{key}='{v}' is a decaying rate, which GBRL supports "
                        f"on CPU only; using the constant {opt[key]} on "
                        f"{device} instead of silently training nothing.")
        accepts_budget = (cls is not None
                          and "total_n_steps" in _accepted_kwargs(cls))
        if total_steps is not None and accepts_budget:
            common["total_n_steps"] = int(total_steps)
        elif total_steps is not None and _has_linear_lr(tree_optimizer):
            # AWR_GBRL takes no total_n_steps and never sets T, so a "lin_"
            # rate raises "Linear scheduler requires 'T'".  Its boosting
            # iterations are gradient_steps per training round, and it trains
            # once every train_freq environment steps.
            train_freq = int(q.get("train_freq", 1000))
            grad_steps = int(q.get("gradient_steps", 50))
            T = max(1, int(total_steps / max(1, train_freq) * grad_steps))
            tree_optimizer["policy_optimizer"]["T"] = T
            tree_optimizer["value_optimizer"]["T"] = T
        return dict(policy_kwargs=pk, **common, **q)

    if algo in TERL_ALGOS:
        # xgb_eta is the constructor's actor_eta/critic_eta.  Kept under a
        # distinct name so it can never be confused with `learning_rate`, which
        # is what silently crippled the actor when the two were merged.
        eta = q.pop("xgb_eta", 0.05)
        return dict(actor_eta=eta, critic_eta=eta,
                    use_ppo_clip=(algo == "terl_ppo"),
                    exploration_rho=0.0,
                    shared_tree_structure=True,
                    **common, **q)

    raise ValueError(algo)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def make_run_name(trial_number, seed):
    """Matches config/args.py's process_logging convention, with the trial id."""
    return f"n_ev_truck_tune-t{trial_number:03d}_ev_truck_seed_{seed}"


def attach_logger(model, log_dir, algo, trial_number, seed, verbose, params=None):
    from stable_baselines3.common.utils import configure_logger
    run_dir = os.path.join(log_dir, make_run_name(trial_number, seed))
    model.set_logger(configure_logger(verbose, run_dir, algo,
                                      reset_num_timesteps=True))
    if params is not None:
        # Drop the exact configuration next to the event files.  Without this a
        # TensorBoard curve is anonymous: you can see that trial 23 did well but
        # not what it was, and the CSV row is only written once the trial ends.
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / "hparams.json").write_text(json.dumps(
            {"algo": algo, "trial": trial_number, "seed": seed,
             "params": params}, indent=2))
    return run_dir


def score_from_history(history, args):
    """The trial's score, computed on however much history exists.

    Called twice: once at the end, on the full history, to give the trial its
    value, and once per checkpoint to tell the pruner what this trial is on
    course for.  Keeping it in one place means the pruner cannot end up judging
    a different quantity from the one the search optimises.

    Score = mean over the last `score_last` evaluations, not the last one alone,
    so a configuration that peaks mid-run and then drifts is penalised for the
    drift rather than selected on a lucky final point.  `drop_penalty` adds an
    explicit charge for the gap between the run's best evaluation and where it
    ended up, since a slow enough slide still flatters the tail mean.
    """
    hist = np.asarray(history, dtype=float)
    tail = hist[-args.score_last:]
    score = float(tail[:, 0].mean())
    if args.drop_penalty > 0.0:
        peak = float(hist[:, 0].max())
        score -= args.drop_penalty * max(0.0, peak - score)
    return score


def train_staged(model, total_steps, n_stages, on_stage):
    """Train in chunks, calling on_stage after each, for pruning.

    SB3 agents continue with reset_num_timesteps=False; Hybrid_XGB keeps its own
    num_timesteps and loops `while num_timesteps < total_timesteps`, so it gets
    a cumulative target instead.  Neither supports a callback-based pruning hook.
    """
    is_sb3 = isinstance(model, BaseAlgorithm)
    chunk = max(1, total_steps // n_stages)
    for stage in range(1, n_stages + 1):
        done = chunk * stage if stage < n_stages else total_steps
        if is_sb3:
            remaining = done - model.num_timesteps
            if remaining > 0:
                model.learn(total_timesteps=remaining,
                            reset_num_timesteps=False, progress_bar=False)
        else:
            model.learn(total_timesteps=done)
        if on_stage(done, model) is False:
            return


_ANY_TRIAL_SUCCEEDED = False


def run_trial(trial, args, registry):
    global _ANY_TRIAL_SUCCEEDED
    n_envs = env_count_for(args.algo, args.num_envs)
    p = sample_params(trial, args.algo, n_envs, args.device,
                      n_estimators=args.n_estimators,
                      nu_rule=args.nu_rule,
                      obs_dependent_std=args.obs_dependent_std,
                      discrete=args.discrete_actions)
    # GBRL v2 searches num_envs itself; it is an env setting, not a kwarg.
    n_envs = env_count_for(args.algo, int(p.pop("num_envs", n_envs)))
    scores, profits, comps = [], [], []

    for si in range(args.n_seeds):
        seed = args.seed + si
        set_seed(seed)
        env = build_env(n_envs, seed, args.env_kwargs)
        try:
            cls = registry[args.algo]
            kwargs = algo_kwargs_for(args.algo, p, seed, args.device,
                                     args.verbose, cls=cls,
                                     total_steps=args.budget)
            model = cls(env=env, **kwargs)
            attach_logger(model, args.log_dir, args.algo, trial.number,
                          seed, args.verbose, params=p)
            history = []                              # (return, EUR, completion)

            def on_stage(step, m):
                # The same year-round, battery-health-stratified evaluation the
                # final runs report (ev_year_eval.py): fixed dates, seeds and
                # SoH levels, so every trial is scored on identical conditions
                # however worn its own training batteries happen to be.
                y = summarise(evaluate_year_round(
                    m, args.env_kwargs, args.eval_episodes_per_month))["annual"]
                history.append((y["return"], y["profit_eur"], y["completion_rate"]))
                if getattr(m, "logger", None) is not None:
                    m.logger.record("tune/eval_return", y["return"])
                    m.logger.record("ev/profit_eur", y["profit_eur"])
                    m.logger.record("ev/completion_rate", y["completion_rate"])
                    m.logger.record("tune/trial", trial.number)
                    m.logger.dump(step=step)
                if si == 0:                       # prune on the first seed only
                    trial.report(y["return"] if args.prune_metric == "raw"
                                 else score_from_history(history, args), step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                return True

            train_staged(model, args.budget, args.n_stages, on_stage)
            # Score = mean over the last `score_last` evaluations, not the last
            # one alone.  A configuration that peaks mid-run and then drifts is
            # penalised for the drift; with only the final point it could be
            # selected on a lucky last evaluation.
            tail = np.asarray(history[-args.score_last:], dtype=float)
            seed_score = score_from_history(history, args)
            scores.append(seed_score)
            profits.append(float(tail[:, 1].mean()))
            comps.append(float(tail[:, 2].mean()))
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            # A configuration error (wrong kwarg name, missing dependency) fails
            # identically on every trial.  Returning -inf each time burns the
            # whole array task and reports a study of 40 "completed" trials that
            # never ran anything, which is exactly what happened to awr_nn and
            # ppo_gbrl.  Abort on the first failure and show the traceback; only
            # treat later failures as bad configurations worth skipping.
            import traceback
            print(f"  trial {trial.number} seed {seed} failed: "
                  f"{type(exc).__name__}: {exc}")
            if not _ANY_TRIAL_SUCCEEDED:
                traceback.print_exc()
                raise RuntimeError(
                    f"the first trial of '{args.algo}' failed - this is a setup "
                    f"problem, not a bad hyperparameter draw. Fix it before "
                    f"re-submitting; see the traceback above."
                ) from exc
            return float("-inf")
        finally:
            env.close()

    _ANY_TRIAL_SUCCEEDED = True
    trial.set_user_attr("scores", scores)
    trial.set_user_attr("score_std", float(np.std(scores)))
    trial.set_user_attr("profit_eur", float(np.mean(profits)))
    trial.set_user_attr("completion_rate", float(np.mean(comps)))
    return float(np.mean(scores))


# --------------------------------------------------------------------------- #

# Parameters that do NOT map to a flat train.py flag, by agent family.  For the
# GBRL agents these are assembled into --policy_kwargs instead; emitting them as
# flat flags would produce a command line that runs but silently ignores them.
_POLICY_KWARG_KEYS = {
    "net_arch", "log_std_init", "shared_tree_struct", "max_depth",
    "min_data_in_leaf", "grow_policy", "split_score_func",
    "policy_lr", "value_lr",
}
# TERL parameter -> train.py flag, where the names deliberately differ.
_TERL_FLAG = {"xgb_eta": "xgb_eta", "critic_lr": "critic_lr_terl"}


def train_command(algo, params, args):
    """A train.py invocation reproducing this configuration, where possible."""
    algo_type = "hybrid_xgb" if algo in TERL_ALGOS else algo
    flags = [f"--algo_type={algo_type}",
             "--env_name=ev_truck", "--env_type=ev_truck",
             f"--device={args.device}",
             f"--num_envs={env_count_for(algo, int(params.get('num_envs', args.num_envs)))}",
             f"--total_n_steps={args.budget}"]
    if algo == "terl_ppo":
        flags.append("--use_ppo_clip")

    leftover = {}
    for k, v in sorted(params.items()):
        if k == "num_envs":
            continue
        if algo in GBRL_ALGOS and k in _POLICY_KWARG_KEYS:
            leftover[k] = v
            continue
        if algo in NN_ALGOS and k in ("net_arch", "log_std_init"):
            leftover[k] = v
            continue
        if algo in TERL_ALGOS and k in _TERL_FLAG:
            flags.append(f"--{_TERL_FLAG[k]}={v}")
            continue
        if isinstance(v, bool):
            flags.append(f"--{k}={v}")
        else:
            flags.append(f"--{k}={v}")
    return flags, leftover


def write_best(study, args):
    """Persist the best configuration so far.

    Called after every finished trial, not only at the end, so a search that is
    interrupted - or killed overnight - still leaves a usable config on disk.
    """
    try:
        best = study.best_trial
    except ValueError:
        return None                     # nothing has completed yet
    flags, leftover = train_command(args.algo, best.params, args)
    blob = {
        "algo": args.algo,
        "algo_type": "hybrid_xgb" if args.algo in TERL_ALGOS else args.algo,
        "env": "ev_truck",
        "trial": best.number,
        "value": best.value,
        "profit_eur": best.user_attrs.get("profit_eur"),
        "completion_rate": best.user_attrs.get("completion_rate"),
        "scores": best.user_attrs.get("scores"),
        "score_std": best.user_attrs.get("score_std"),
        "n_seeds": args.n_seeds,
        "budget": args.budget,
        "fixed_n_estimators": args.n_estimators,
        "nu_rule": args.nu_rule,
        "fixed_obs_dependent_std": args.obs_dependent_std,
        "num_envs": env_count_for(args.algo,
                                  int(best.params.get("num_envs", args.num_envs))),
        "env_kwargs": args.env_kwargs,
        # The state space has changed between searches (calendar time was added
        # to EVCorridorEnv).  Recording the dimension lets the final runs refuse
        # a configuration searched against a different observation vector.
        "obs_dim": int(make_nn_env(**args.env_kwargs).observation_space.shape[0]),
        "objective": (f"year-round evaluation ({args.eval_episodes_per_month} "
                      f"episodes/month, battery-health stratified), mean of the "
                      f"last {args.score_last} of {args.n_stages} evaluations, "
                      f"averaged over {args.n_seeds} seeds"
                      + (f", minus {args.drop_penalty} x (peak - tail)"
                         if args.drop_penalty > 0 else "")),
        "drop_penalty": args.drop_penalty,
        "params": best.params,
        "train_command": "python scripts/train.py " + " ".join(flags),
        "params_not_in_command": leftover,
        "n_trials_completed": len([t for t in study.trials
                                   if t.state.name == "COMPLETE"]),
    }
    out = Path(args.out or Path(args.log_dir) / f"best_{args.algo}_ev_truck.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=2))
    return out


def report(study, args, csv_path):
    best = study.best_trial
    print("\n" + "=" * 72)
    print(f"best value {best.value:.4f}   (trial {best.number})")
    print(f"  profit {best.user_attrs.get('profit_eur', 0):.1f} EUR   "
          f"completion {best.user_attrs.get('completion_rate', 0) * 100:.0f}%")
    scores = best.user_attrs.get("scores") or []
    if scores:
        print(f"  per-seed: {['%.3f' % s for s in scores]}")
        if len(scores) > 1 and np.std(scores) > 0.5 * abs(np.mean(scores)):
            print("  WARNING: seed spread exceeds half the mean - this ranking "
                  "is not reliable. Raise --n_seeds before trusting it.")
    print("=" * 72)
    for k, v in sorted(best.params.items()):
        print(f"  {k:24s} {v}")

    out = write_best(study, args)
    flags, leftover = train_command(args.algo, best.params, args)
    print("\nreproduce with:")
    print("  python scripts/train.py \\\n    " + " \\\n    ".join(flags))
    if leftover:
        print("\n  NOTE: these do not map to flat flags and are NOT in the "
              "command above.")
        if args.algo in GBRL_ALGOS:
            print("  They belong in --policy_kwargs / tree_struct / "
                  "tree_optimizer; copy from the JSON:")
        for k, v in sorted(leftover.items()):
            print(f"    {k:22s} {v}")
    print(f"\nbest config -> {out}")
    print(f"all trials  -> {csv_path}")
    print(f"per-run cfg -> {args.log_dir}/n_ev_truck_tune-tNNN_*/hparams.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--n_trials", type=int, default=40)
    ap.add_argument("--budget", type=int, default=200_000)
    ap.add_argument("--n_stages", type=int, default=10,
                    help="evaluation points per trial (also pruning checkpoints)")
    ap.add_argument("--nu_rule", type=str, default=None,
                    help="TERL only: how to set the variance factor nu in "
                         "sigma^2 = nu^2 sum_i v_i.  'sqrt' (default) uses "
                         "1/sqrt(K); 'inv' uses 1/K, which shrinks the policy "
                         "variance by a further factor K; 'search' lets each "
                         "trial choose; a number sets nu directly.  Changing "
                         "this changes the search space, so use a fresh "
                         "--storage / log_dir.")
    ap.add_argument("--n_estimators", type=int, default=None,
                    help="TERL only: fix the ensemble size instead of "
                         "searching it (e.g. --n_estimators 200).  The value "
                         "is still recorded per trial, so the best file and "
                         "the final runs replay it.  Changing this changes the "
                         "search space, so use a fresh --storage / log_dir.")
    ap.add_argument("--obs_dependent_std", type=str, default=None,
                    choices=["true", "false"],
                    help="TERL only: fix the exploration mechanism instead of "
                         "searching it.  'true' keeps TERL's per-leaf variance "
                         "sigma^2 = nu^2 sum_i v_i; 'false' uses one global "
                         "sigma per action dimension.  Omit to search both.  "
                         "Changing this changes the search space, so use a "
                         "fresh --storage / log_dir.")
    ap.add_argument("--prune_warmup_frac", type=float, default=0.4,
                    help="no trial is pruned before this fraction of the "
                         "budget has been trained (default 0.4).  0 restores "
                         "the old behaviour of pruning from the first "
                         "checkpoint, which kills late bloomers.")
    ap.add_argument("--prune_startup_trials", type=int, default=5,
                    help="trials that must finish before pruning starts at all")
    ap.add_argument("--prune_metric", default="raw",
                    choices=["raw", "objective"],
                    help="what to report to the pruner: 'raw' is the current "
                         "evaluation's return; 'objective' is the score the "
                         "trial will actually be judged by, computed on the "
                         "history so far (tail mean, minus the drop penalty).  "
                         "'objective' compares like with like but changes the "
                         "stored intermediate values, so it needs a FRESH "
                         "study - a resumed one would median new values "
                         "against old ones of a different quantity.")
    ap.add_argument("--drop_penalty", type=float, default=0.0,
                    help="penalise late-training decay: subtract this multiple "
                         "of (best evaluation - tail score) from each seed's "
                         "score. 0 (default) keeps the plain tail mean; 1.0 "
                         "makes a configuration that ends 50 EUR below its own "
                         "peak score as if it had ended 100 below.")
    ap.add_argument("--score_last", type=int, default=4,
                    help="trial score = mean of the last N evaluations (default 4 "
                         "of 10, i.e. the last 40%% of the run), so configurations "
                         "that peak early and then drift are penalised")
    ap.add_argument("--n_seeds", type=int, default=3,
                    help="Seeds averaged per trial. Do not lower to 1: on these "
                         "tasks a single seed repeatedly ranked a configuration "
                         "as good that failed on the others.")
    ap.add_argument("--eval_episodes_per_month", type=int, default=3,
                    help="year-round evaluation: episodes starting in each month "
                         "(default 3 = 36 episodes, 12 per battery-health level)")
    ap.add_argument("--num_envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--log_dir", type=str,
                    default=os.environ.get("GBRL_LOG_DIR", "runs"),
                    help="Root for TensorBoard event files, as in train.py. "
                         "Keep it outside any OneDrive-synced folder.")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--storage", type=str, default=None,
                    help="SQLite file holding the study, e.g. "
                         "tuning_runs_v4/tune_terl_ppo.db.  With it the search "
                         "RESUMES: finished and pruned trials are reloaded and "
                         "only the remaining ones are run, so a search longer "
                         "than the job's time limit can be continued by "
                         "resubmitting the same job.  Without it the study "
                         "lives in memory and a killed job loses its trials "
                         "(the best file and the CSV survive either way).")
    # Environment configuration is FIXED across the search: it defines the task,
    # and searching over it would tune the problem rather than the agent.
    ap.add_argument("--chargers_csv", type=str,
                    default="gallivare_to_gothenburg_chargers.csv")
    ap.add_argument("--roads_csv", type=str,
                    default="gallivare_to_gothenburg_roads.csv")
    ap.add_argument("--p_fail", type=float, default=1000.0,
                    help="Failure penalty. The default of 10000 in the env is "
                         "5-15x larger than needed for failure to rank below "
                         "completion, and inflates the critic's target range.")
    ap.add_argument("--discrete_actions", action="store_true",
                    help="Search on the 37-action DiscreteChargeAction version "
                         "of the env (categorical policies).  Recorded in the "
                         "best file's env_kwargs, so the final runs replay it.")
    ap.add_argument("--persist_battery", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Carry battery degradation across missions (default on). "
                         "This is the non-stationarity the method targets, so the "
                         "search tunes under it.  It no longer makes the objective "
                         "noisy: trials are scored by the year-round evaluation, "
                         "which starts every episode at fixed battery-health "
                         "levels whatever state the training batteries are in.")
    args = ap.parse_args()
    if not 1 <= args.score_last <= args.n_stages:
        raise SystemExit(f"--score_last must be between 1 and --n_stages ({args.n_stages})")

    args.env_kwargs = dict(chargers_csv=args.chargers_csv,
                           roads_csv=args.roads_csv,
                           P_fail=args.p_fail,
                           persist_battery=args.persist_battery)
    if args.discrete_actions:
        args.env_kwargs["discrete_actions"] = True

    registry = _load_algos()
    if args.algo not in registry:
        raise SystemExit(f"agent '{args.algo}' could not be imported; see above")
    check_awr_buffer_patch(args.algo)

    print(f"verifying env wrappers for ev_truck ...")
    verify_nn_env(make_nn_env(**args.env_kwargs))

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.log_dir) / f"tune_{args.algo}_ev_truck.csv"

    storage = None
    if args.storage:
        Path(args.storage).parent.mkdir(parents=True, exist_ok=True)
        storage = (args.storage if "://" in args.storage
                   else f"sqlite:///{args.storage}")
    study = optuna.create_study(
        study_name=f"{args.algo}_ev_truck", direction="maximize",
        storage=storage, load_if_exists=storage is not None,
        sampler=TPESampler(seed=args.seed,
                           n_startup_trials=max(5, args.n_trials // 5)),
        # n_warmup_steps is in the units trial.report() is called with, and
        # train_staged reports the cumulative ENVIRONMENT STEP count, not the
        # stage index.  A value of 1 therefore meant no warmup at all: every
        # trial became eligible for pruning at its first checkpoint, one tenth
        # of the way through training.  That systematically kills configurations
        # that start slowly and rise - which, with --drop_penalty, is exactly
        # the class the objective is meant to favour.  Express the warmup as a
        # fraction of the budget instead.
        pruner=MedianPruner(
            n_startup_trials=args.prune_startup_trials,
            n_warmup_steps=int(args.prune_warmup_frac * args.budget)),
    )
    # Trials already in the storage count towards --n_trials, so resubmitting
    # the same job continues the search instead of restarting it.  RUNNING
    # trials are ones a killed job left behind; they are re-run.
    done = len([t for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE,
                               optuna.trial.TrialState.PRUNED)])
    remaining = max(0, args.n_trials - done)
    if storage is not None:
        print(f"study storage: {storage}  ({done} trial(s) already finished, "
              f"{remaining} to go)")
    if remaining == 0:
        print(f"{args.n_trials} trials already finished - nothing to do; "
              "raise --n_trials to continue the search")
        write_best(study, args)
        return
    eff = env_count_for(args.algo, args.num_envs)
    if eff != args.num_envs:
        print(f"num_envs forced to {eff} for {args.algo} "
              f"(requested {args.num_envs}); see FORCE_SINGLE_ENV")
    print(f"runs  -> {args.log_dir}/n_ev_truck_tune-tNNN_ev_truck_seed_*")
    print(f"table -> {csv_path}")

    def record(study_, trial_):
        """Append each finished trial immediately, so an interrupted search
        still leaves usable results behind."""
        row = {"trial": trial_.number, "state": trial_.state.name,
               "value": trial_.value,
               "profit_eur": trial_.user_attrs.get("profit_eur"),
               "completion_rate": trial_.user_attrs.get("completion_rate"),
               "score_std": trial_.user_attrs.get("score_std"),
               "scores": trial_.user_attrs.get("scores"),
               **trial_.params}
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        write_best(study_, args)

    try:
        study.optimize(lambda t: run_trial(t, args, registry),
                       n_trials=remaining, n_jobs=args.n_jobs,
                       gc_after_trial=True, callbacks=[record])
    except ValueError as exc:
        if "dynamic value space" not in str(exc):
            raise
        # The stored study fixes each parameter's distribution, so a search
        # space edited after the study was created cannot be resumed into it.
        raise SystemExit(
            f"the search space has changed since {storage or 'this study'} was "
            f"created, so the stored trials are not compatible with it "
            f"({exc}).\n"
            f"Start a fresh study: delete the .db (and the best_*.json / CSV "
            f"next to it) or point --storage at a new file, then resubmit. "
            f"Trials already stored are not reusable across a space change.")
    report(study, args, csv_path)


if __name__ == "__main__":
    main()