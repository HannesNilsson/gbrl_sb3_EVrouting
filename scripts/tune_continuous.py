"""Hyperparameter search on the continuous-control benchmark, for every agent.

    python scripts/tune_continuous.py --env Hopper-v4 --algo ppo_nn --n_trials 30
    python scripts/tune_continuous.py --env EVCharging-caltech --algo terl_ppo \
        --storage tuning_cont/tune_terl_ppo_EVCharging-caltech.db

Environments: Hopper-v4, HalfCheetah-v4, Walker2d-v4, Ant-v4 (MuJoCo, gymnasium
0.29's v4 envs), BipedalWalker-v3 (Box2D) and EVCharging-caltech (SustainGym,
env/sustaingym_ev.py).  Install them with scripts/install_continuous_envs.sh.

Same protocol as tune_ev_truck.py
---------------------------------
The search spaces, agent construction, staged training, pruning and the trial
score are IMPORTED from tune_ev_truck.py rather than copied, so the two
searches cannot drift apart: Optuna TPE with median pruning (no pruning before
--prune_warmup_frac of the budget), a trial score equal to the mean of the last
--score_last of --n_stages evaluations (optionally minus --drop_penalty times
the drop from the run's peak), averaged over --n_seeds seeds.  Depth 3-5 for
every tree agent.  TERL is fixed to K = 200 and per-leaf variance
(obs_dependent_std=True), the method as described in the paper; both are still
recorded as trial parameters so the best file replays them.

What is specific to these environments
--------------------------------------
* Every agent sees the SAME wrapped environment, as in the ev_truck search:
    - observations: a FIXED affine rescaling (x - mean) / std, clipped to
      [-10, 10], with mean/std estimated once per environment from random-
      policy rollouts with a fixed seed.  Fixed rather than running (as
      VecNormalize would be), so the scaling never shifts under the tree
      partitions between rebuilds - the reason make_nn_env is fixed for
      ev_truck.  Trees are invariant to it; networks need it.  The statistics
      are written to the best file so final runs replay the exact transform.
    - rewards: SB3's running reward normalisation during training only.
* Evaluation is deterministic, on --n_eval_episodes episodes whose reset seeds
  are fixed (identical for every trial, stage and agent), scored on the RAW
  environment return.
* Each trial records its training throughput (env steps / s, evaluation
  excluded), so the long-run budget can be planned from the short searches.

Outputs, under --log_dir:
    tune_<algo>_<env>.csv       one row per finished trial
    best_<algo>_<env>.json      best configuration so far (rewritten per trial)
    n_<env>_tune-tNNN_<env>_seed_S/   TensorBoard events + hparams.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT_PATH = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_PATH))
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import gymnasium as gym
import optuna
from optuna.pruners import MedianPruner, NopPruner
from optuna.samplers import TPESampler
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# The shared protocol.  Importing tune_ev_truck also imports the ev_truck env
# module, which is harmless here.
from tune_ev_truck import (ALGOS, GBRL_ALGOS, TERL_ALGOS, _load_algos,
                           algo_kwargs_for, check_awr_buffer_patch,
                           env_count_for, sample_params, score_from_history,
                           train_staged)
from utils.helpers import set_seed

ENVS = ["Hopper-v4", "HalfCheetah-v4", "Walker2d-v4", "Ant-v4",
        "BipedalWalker-v3", "EVCharging-caltech"]

TERL_K = 200                 # fixed ensemble size, as reported in the paper
OBS_CLIP = 10.0


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #

def make_raw_env(env_name):
    if env_name == "EVCharging-caltech":
        from env.sustaingym_ev import EVChargingSB3
        return EVChargingSB3(site="caltech", period="Summer 2021")
    return gym.make(env_name)


class FixedObsNorm(gym.ObservationWrapper):
    """(obs - mean) / std, clipped; the statistics never change."""

    def __init__(self, env, mean, std):
        super().__init__(env)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        shape = env.observation_space.shape
        self.observation_space = gym.spaces.Box(-OBS_CLIP, OBS_CLIP, shape,
                                                dtype=np.float32)

    def observation(self, obs):
        z = (np.asarray(obs, dtype=np.float64) - self.mean) / self.std
        return np.clip(z, -OBS_CLIP, OBS_CLIP).astype(np.float32)


def obs_stats(env_name, n_steps=20_000, seed=12345):
    """Mean/std of observations under a uniform random policy, fixed seed."""
    env = make_raw_env(env_name)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    xs = [np.asarray(obs, dtype=np.float64)]
    ep = 0
    for _ in range(n_steps):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        xs.append(np.asarray(obs, dtype=np.float64))
        if term or trunc:
            ep += 1
            obs, _ = env.reset(seed=seed + ep)
            xs.append(np.asarray(obs, dtype=np.float64))
    env.close()
    x = np.stack(xs)
    mean, std = x.mean(axis=0), x.std(axis=0)
    # Constant features (std ~ 0) are left unscaled rather than blown up.
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def _make_thunk(env_name, stats, monitor=True):
    def _init():
        env = FixedObsNorm(make_raw_env(env_name), *stats)
        return Monitor(env) if monitor else env
    return _init


def build_train_env(env_name, n_envs, seed, stats, gamma):
    venv = DummyVecEnv([_make_thunk(env_name, stats) for _ in range(n_envs)])
    venv.seed(seed)
    return VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=gamma)


def evaluate(model, env_name, stats, n_episodes, base_seed=10_000):
    """Mean raw return of one deterministic episode per fixed reset seed.

    The episodes run side by side in one vector env, one per seed, and each
    env's FIRST episode is the one counted.  Written by hand because
    Hybrid_XGB is not an SB3 BaseAlgorithm.
    """
    venv = DummyVecEnv([_make_thunk(env_name, stats, monitor=False)
                        for _ in range(n_episodes)])
    venv.seed(base_seed)
    obs = venv.reset()
    ret = np.zeros(n_episodes)
    done = np.zeros(n_episodes, dtype=bool)
    state, starts = None, np.ones(n_episodes, dtype=bool)
    while not done.all():
        out = model.predict(obs, state=state, episode_start=starts,
                            deterministic=True)
        action, state = out if isinstance(out, tuple) else (out, None)
        obs, reward, dones, _ = venv.step(action)
        ret += np.where(done, 0.0, np.asarray(reward, dtype=np.float64))
        done |= np.asarray(dones, dtype=bool)
        starts = np.asarray(dones, dtype=bool)
    venv.close()
    return float(ret.mean())


# --------------------------------------------------------------------------- #
# Trials
# --------------------------------------------------------------------------- #

def run_name(env_name, trial_number, seed):
    return f"n_{env_name}_tune-t{trial_number:03d}_{env_name}_seed_{seed}"


def attach_logger(model, log_dir, algo, env_name, trial_number, seed, verbose,
                  params):
    from stable_baselines3.common.utils import configure_logger
    d = Path(log_dir) / run_name(env_name, trial_number, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "hparams.json").write_text(json.dumps(
        {"algo": algo, "env": env_name, "trial": trial_number, "seed": seed,
         "params": params}, indent=2, default=str))
    model.set_logger(configure_logger(verbose, str(d), algo,
                                      reset_num_timesteps=True))


_ANY_TRIAL_SUCCEEDED = False


def run_trial(trial, args, registry):
    global _ANY_TRIAL_SUCCEEDED
    n_envs = env_count_for(args.algo, args.num_envs)
    p = sample_params(trial, args.algo, n_envs, args.device,
                      n_estimators=TERL_K if args.algo in TERL_ALGOS else None,
                      nu_rule=args.nu_rule,
                      obs_dependent_std="true")
    n_envs = env_count_for(args.algo, int(p.pop("num_envs", n_envs)))
    scores, tails, sps = [], [], []

    for si in range(args.n_seeds):
        seed = args.seed + si
        set_seed(seed)
        env = build_train_env(args.env, n_envs, seed, args.stats,
                              float(p.get("gamma", 0.99)))
        try:
            cls = registry[args.algo]
            kwargs = algo_kwargs_for(args.algo, p, seed, args.device,
                                     args.verbose, cls=cls,
                                     total_steps=args.budget)
            model = cls(env=env, **kwargs)
            attach_logger(model, args.log_dir, args.algo, args.env,
                          trial.number, seed, args.verbose, p)
            history, train_s, last = [], 0.0, [time.perf_counter(), 0]

            def on_stage(step, m):
                now = time.perf_counter()
                nonlocal train_s
                train_s += now - last[0]
                r = evaluate(m, args.env, args.stats, args.n_eval_episodes)
                history.append((r,))
                if getattr(m, "logger", None) is not None:
                    m.logger.record("tune/eval_return", r)
                    m.logger.record("tune/trial", trial.number)
                    m.logger.dump(step=step)
                if si == 0:
                    trial.report(r if args.prune_metric == "raw"
                                 else score_from_history(history, args), step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                last[0] = time.perf_counter()          # evaluation excluded
                return True

            train_staged(model, args.budget, args.n_stages, on_stage)
            scores.append(score_from_history(history, args))
            tails.append(float(np.mean([h[0] for h in history[-args.score_last:]])))
            sps.append(args.budget / max(train_s, 1e-9))
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            import traceback
            print(f"  trial {trial.number} seed {seed} failed: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            if not _ANY_TRIAL_SUCCEEDED:
                traceback.print_exc()
                raise RuntimeError(
                    f"the first trial of '{args.algo}' on {args.env} failed - a "
                    f"setup problem, not a bad draw; see the traceback above."
                ) from exc
            return float("-inf")
        finally:
            env.close()

    _ANY_TRIAL_SUCCEEDED = True
    trial.set_user_attr("scores", scores)
    trial.set_user_attr("score_std", float(np.std(scores)))
    trial.set_user_attr("tail_return", float(np.mean(tails)))
    trial.set_user_attr("steps_per_s", float(np.mean(sps)))
    return float(np.mean(scores))


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

def write_best(study, args):
    try:
        best = study.best_trial
    except ValueError:
        return None
    blob = {
        "algo": args.algo,
        "algo_type": "hybrid_xgb" if args.algo in TERL_ALGOS else args.algo,
        "env": args.env,
        "trial": best.number,
        "value": best.value,
        "tail_return": best.user_attrs.get("tail_return"),
        "scores": best.user_attrs.get("scores"),
        "score_std": best.user_attrs.get("score_std"),
        "steps_per_s": best.user_attrs.get("steps_per_s"),
        "n_seeds": args.n_seeds,
        "budget": args.budget,
        "n_stages": args.n_stages,
        "score_last": args.score_last,
        "drop_penalty": args.drop_penalty,
        "n_eval_episodes": args.n_eval_episodes,
        "device": args.device,
        "num_envs": env_count_for(args.algo,
                                  int(best.params.get("num_envs", args.num_envs))),
        "fixed": ({"n_estimators": TERL_K, "obs_dependent_std": True}
                  if args.algo in TERL_ALGOS else {}),
        "obs_norm": {"mean": args.stats[0].tolist(),
                     "std": args.stats[1].tolist(), "clip": OBS_CLIP},
        "reward_norm": "VecNormalize(norm_obs=False, norm_reward=True, gamma=gamma), training only",
        "params": best.params,
        "n_trials_completed": len([t for t in study.trials
                                   if t.state.name == "COMPLETE"]),
    }
    out = Path(args.log_dir) / f"best_{args.algo}_{args.env}.json"
    out.write_text(json.dumps(blob, indent=2, default=str))
    return out


def queue_warm_start(study, db, k, queue=None):
    """Queue the first trials of a fresh study."""
    if queue:
        items = [(e["label"], e["params"])
                 for e in json.loads(Path(queue).read_text())]
    else:
        src = f"sqlite:///{db}"
        names = optuna.get_all_study_names(src)
        if len(names) != 1:
            raise SystemExit(f"{db} holds {len(names)} studies; expected 1")
        old = optuna.load_study(study_name=names[0], storage=src)
        ranked = sorted((t for t in old.trials
                         if t.state == optuna.trial.TrialState.COMPLETE
                         and t.value is not None and np.isfinite(t.value)),
                        key=lambda t: -t.value)[:k]
        items = [(f"trial {t.number}", t.params) for t in ranked]
    for label, params in items:
        study.enqueue_trial(params, user_attrs={"warm_start_from": label})
    print(f"queued {len(items)} warm-start trial(s): {[l for l, _ in items]}",
          flush=True)


def requeue_interrupted(study):
    """Close trials a killed job left RUNNING and queue their settings again.

    One process runs a study at a time, so at start-up every RUNNING trial is a
    dead one.  Without this it would stay RUNNING for good, and an interrupted
    warm-start trial would never be evaluated.
    """
    stale = [t for t in study.get_trials(deepcopy=False)
             if t.state == optuna.trial.TrialState.RUNNING]
    for t in stale:
        study.tell(t.number, state=optuna.trial.TrialState.FAIL)
        # Killed before any setting was drawn: nothing to repeat, unless it was
        # a queued trial, whose settings are kept in fixed_params.
        params = {**(t.system_attrs.get("fixed_params") or {}), **t.params}
        if params:
            study.enqueue_trial(params, user_attrs={
                "warm_start_from": t.user_attrs.get("warm_start_from"),
                "repeats_trial": t.number})
    if stale:
        print(f"re-queued interrupted trial(s) {[t.number for t in stale]}",
              flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=ENVS)
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--n_trials", type=int, default=30)
    ap.add_argument("--budget", type=int, default=200_000,
                    help="environment steps per trial and seed (short search: "
                         "200k; the paper's ev_truck protocol uses 1M)")
    ap.add_argument("--n_stages", type=int, default=10)
    ap.add_argument("--score_last", type=int, default=4)
    ap.add_argument("--drop_penalty", type=float, default=1.0,
                    help="as in tune_ev_truck.py; the paper's protocol "
                         "subtracts the full peak-to-tail gap (1.0)")
    ap.add_argument("--n_seeds", type=int, default=2)
    ap.add_argument("--n_eval_episodes", type=int, default=5)
    ap.add_argument("--nu_rule", type=str, default=None)
    ap.add_argument("--prune_warmup_frac", type=float, default=0.4)
    ap.add_argument("--prune_startup_trials", type=int, default=5)
    ap.add_argument("--prune_metric", default="objective",
                    choices=["raw", "objective"])
    ap.add_argument("--no_prune", action="store_true")
    ap.add_argument("--num_envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None,
                    help="default: cpu for terl_*, cuda otherwise")
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--log_dir", type=str,
                    default=os.environ.get("GBRL_LOG_DIR", "tuning_cont"))
    ap.add_argument("--storage", type=str, default=None,
                    help="SQLite file; with it a killed search resumes")
    ap.add_argument("--warm_start_db", type=str, default=None,
                    help="SQLite file of an earlier search (e.g. the 200k one) "
                         "whose best --warm_start_k completed trials are queued "
                         "as this search's first trials")
    ap.add_argument("--warm_start_k", type=int, default=5)
    ap.add_argument("--warm_start_queue", type=str, default=None,
                    help="JSON list of {label, params} to queue instead of the "
                         "top trials of --warm_start_db")
    args = ap.parse_args()
    if not 1 <= args.score_last <= args.n_stages:
        raise SystemExit("--score_last must be between 1 and --n_stages")
    if args.device is None:
        args.device = "cpu" if args.algo in TERL_ALGOS else "cuda"

    registry = _load_algos()
    if args.algo not in registry:
        raise SystemExit(f"agent '{args.algo}' could not be imported; see above")
    check_awr_buffer_patch(args.algo)

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    print(f"observation statistics for {args.env} (random policy, fixed seed) ...",
          flush=True)
    args.stats = obs_stats(args.env)

    csv_path = Path(args.log_dir) / f"tune_{args.algo}_{args.env}.csv"
    storage = None
    if args.storage:
        Path(args.storage).parent.mkdir(parents=True, exist_ok=True)
        storage = args.storage if "://" in args.storage else f"sqlite:///{args.storage}"
    pruner = (NopPruner() if args.no_prune else MedianPruner(
        n_startup_trials=args.prune_startup_trials,
        n_warmup_steps=int(args.prune_warmup_frac * args.budget)))
    study = optuna.create_study(
        study_name=f"{args.algo}_{args.env}", direction="maximize",
        storage=storage, load_if_exists=storage is not None,
        sampler=TPESampler(seed=args.seed,
                           n_startup_trials=max(5, args.n_trials // 5)),
        pruner=pruner)
    done = len([t for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE,
                               optuna.trial.TrialState.PRUNED)])
    if study.trials:
        requeue_interrupted(study)
    elif args.warm_start_queue or args.warm_start_db:
        queue_warm_start(study, args.warm_start_db, args.warm_start_k,
                         args.warm_start_queue)
    remaining = max(0, args.n_trials - done)
    print(f"{args.algo} on {args.env}: budget {args.budget} x {args.n_seeds} seeds, "
          f"{done} trial(s) done, {remaining} to go, device {args.device}",
          flush=True)
    if remaining == 0:
        write_best(study, args)
        return

    def record(study_, trial_):
        row = {"trial": trial_.number, "state": trial_.state.name,
               "value": trial_.value,
               "tail_return": trial_.user_attrs.get("tail_return"),
               "score_std": trial_.user_attrs.get("score_std"),
               "steps_per_s": trial_.user_attrs.get("steps_per_s"),
               "scores": trial_.user_attrs.get("scores"),
               **trial_.params}
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        write_best(study_, args)
        print(f"  trial {trial_.number} {trial_.state.name} value={trial_.value} "
              f"steps/s={trial_.user_attrs.get('steps_per_s')}", flush=True)

    study.optimize(lambda t: run_trial(t, args, registry), n_trials=remaining,
                   n_jobs=args.n_jobs, gc_after_trial=True, callbacks=[record])
    out = write_best(study, args)
    print(f"best value {study.best_value:.3f} (trial {study.best_trial.number}) -> {out}")


if __name__ == "__main__":
    main()
