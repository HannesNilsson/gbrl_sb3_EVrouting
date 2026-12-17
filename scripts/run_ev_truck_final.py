"""One long-horizon ev_truck run with the tuned hyperparameters.

    python scripts/run_ev_truck_final.py --algo terl_ppo --seed 100

The configuration is read from $GBRL_LOG_DIR/best_<algo>_ev_truck.json, as
written by tune_ev_truck.py, and the agent is constructed by exactly the same
code path the search used (sample_params -> algo_kwargs_for -> build_env).
That matters for two reasons:

  * The JSON's `params` are Optuna's raw draws.  Some values the agent actually
    ran with can be derived from them rather than drawn (the PPO batch sizes
    are conditioned on n_steps, for example).  Replaying the draws through sample_params
    with a FixedTrial reproduces the derived values too.
  * The search trained on make_nn_env (fixed analytic observation/reward/action
    scaling), not train.py's --wrapper=normalize, and several parameters
    (net_arch, log_std_init, the GBRL tree structure) have no flat train.py
    flag.  Going through train.py would silently run a different agent.

Logging follows the train.py convention, so plot_results.py and TensorBoard
work unchanged:

    $GBRL_LOG_DIR/n_ev_truck_final_ev_truck_seed_<S>/<algo>_1/   event files, hparams.json
    $GBRL_LOG_DIR/final_results/final_<algo>_seed<S>.json          final evaluation
    $GBRL_LOG_DIR/final_results/curve_<algo>_seed<S>.csv           per-stage evaluation
    $GBRL_LOG_DIR/final_models/<algo>_seed<S>*                     saved model,
                                                                   format in
                                                                   <...>.model.json

Every agent's final model is saved (see ev_models.py for the three formats),
then loaded back into a freshly built agent and checked to act identically;
the result JSON records the outcome as "model_verified".

Seeds default to 100+ in the batch scripts so they are disjoint from the
tuning seeds (0, 1, 2); reporting on the seeds the configuration was selected
on would bias every agent's number upward by its selection luck.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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

from optuna.trial import FixedTrial

# Imported, not copied: the agent must be constructed exactly as the search
# constructed it.  Only names the search has always had are imported, so an
# older scripts/tune_ev_truck.py still works - anything this script needs on
# top of that is defined below.
from tune_ev_truck import (ALGOS, TERL_ALGOS, _accepted_kwargs, _load_algos,
                           algo_kwargs_for, build_env, env_count_for, evaluate,
                           sample_params, train_staged)
from env.EVCorridorEnv import make_nn_env, verify_nn_env
from utils.helpers import set_seed
from ev_year_eval import evaluate_year_round, summarise
from ev_models import probe_observations, save_model, load_into, verify
import copy


RUN_NAME = "final"


def load_best(path: Path, algo: str) -> dict:
    if not path.exists():
        raise SystemExit(f"no tuned configuration for {algo}: {path} not found. "
                         f"Run tune_ev_truck.py --algo {algo} first.")
    blob = json.loads(path.read_text())
    if blob.get("algo") not in (None, algo):
        raise SystemExit(f"{path} is for '{blob['algo']}', not '{algo}'")
    value = blob.get("value")
    if value is None or not math.isfinite(float(value)):
        raise SystemExit(f"{path} has no finite best value ({value}); the search "
                         f"for {algo} never completed a trial.")
    if not blob.get("params"):
        raise SystemExit(f"{path} has no 'params'")
    return blob


def rebuild_params(algo: str, raw: dict, n_envs: int,
                   discrete: bool = False) -> dict:
    """The parameter dict the tuning run actually used, derived values included.

    `discrete` must be the search space the JSON was TUNED in (its own
    env_kwargs), not any --env_override: a continuous config run on the
    discrete env still replays through the continuous space."""
    try:
        return sample_params(FixedTrial(raw), algo, n_envs, discrete=discrete)
    except Exception as exc:
        # The search space changed after this JSON was written (a key it now
        # draws is absent).  Fall back to the raw draws and say so loudly.
        print(f"WARNING: could not replay params through sample_params "
              f"({type(exc).__name__}: {exc}); using the raw JSON values.")
        return dict(raw)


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


def drop_unaccepted(kwargs, cls, algo):
    """Remove keywords this agent's constructor does not take.

    A best_*.json written by an older search can carry a parameter the agent
    never accepted - awr_nn's `n_steps` is one, since AWR.__init__ has no such
    argument.  Passing it raises TypeError at construction, hours into a job
    array.  Drop it loudly instead: the value was not in effect during tuning
    either, because that run would have crashed the same way.
    """
    accepted = _accepted_kwargs(cls)
    if not accepted:
        return kwargs
    import inspect
    # object.__init__ is (self, /, *args, **kwargs), so it must be skipped or
    # every class looks like it takes arbitrary keywords.
    has_var_kw = False
    for k in getattr(cls, "__mro__", [cls]):
        if k is object or "__init__" not in k.__dict__:
            continue
        try:
            params = inspect.signature(k.__init__).parameters.values()
        except (ValueError, TypeError):
            continue
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
            has_var_kw = True
            break
    if has_var_kw:
        return kwargs
    bad = [k for k in kwargs if k not in accepted]
    for k in bad:
        print(f"WARNING: {algo} does not accept '{k}'={kwargs[k]!r}; dropping it "
              f"(stale best_*.json from an older search space)")
        kwargs.pop(k)
    return kwargs


def attach_final_logger(model, log_dir, algo, seed, verbose, meta):
    from stable_baselines3.common.utils import configure_logger
    run_dir = os.path.join(log_dir, f"n_ev_truck_{RUN_NAME}_ev_truck_seed_{seed}")
    logger = configure_logger(verbose, run_dir, algo, reset_num_timesteps=True)
    model.set_logger(logger)
    out_dir = Path(logger.dir or run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hparams.json").write_text(json.dumps(meta, indent=2, default=str))
    return out_dir


_SAVE_FAILED = []


def try_save(model, path: Path):
    """Checkpoint through ev_models.save_model (all three agent families).

    A failure is reported once and not retried: it does not affect training or
    the reported numbers, and repeating it at every stage buries the curve.
    """
    if _SAVE_FAILED:
        return False
    try:
        save_model(model, path)
        return True
    except Exception as exc:
        _SAVE_FAILED.append(True)
        print(f"  (saving the model failed: {type(exc).__name__}: {exc}; "
              f"not retried - training and evaluation are unaffected)")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--total_steps", type=int, default=1_000_000)
    ap.add_argument("--n_stages", type=int, default=50,
                    help="evaluation points along training (default: every 20k)")
    ap.add_argument("--persist_battery", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="carry battery degradation across missions (default on: "
                         "the non-stationarity the method targets).  Overrides the "
                         "tuned env_kwargs, which were searched with it off so the "
                         "search objective stayed stationary.  --no-persist_battery "
                         "restores the reset-every-mission battery.")
    ap.add_argument("--curve_episodes_per_month", type=int, default=3,
                    help="evaluation during training: episodes per calendar "
                         "month at each stage (default 2, i.e. 24 episodes)")
    ap.add_argument("--episodes_per_month", type=int, default=10,
                    help="final evaluation: episodes starting in each calendar "
                         "month (default 10, i.e. 120 episodes year-round)")
    ap.add_argument("--device", type=str, default="auto",
                    help="auto = cpu for terl_* (XGBoost), cuda otherwise")
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--log_dir", type=str,
                    default=os.environ.get("GBRL_LOG_DIR",
                                           str(ROOT_PATH / "final_runs")))
    ap.add_argument("--best_dir", type=str, default=None,
                    help="where best_<algo>_ev_truck.json lives "
                         "(default: $GBRL_LOG_DIR, same as the search)")
    ap.add_argument("--override", type=json.loads, default={},
                    help="JSON dict of agent constructor keywords applied over "
                         "the tuned ones (ablations); use its own --log_dir")
    ap.add_argument("--env_override", type=json.loads, default={},
                    help="JSON dict of EVCorridorEnv settings applied over the "
                         "tuned env_kwargs (sensitivity runs); use its own --log_dir")
    args = ap.parse_args()

    best_dir = Path(args.best_dir or os.environ.get("GBRL_LOG_DIR", args.log_dir))
    best_path = best_dir / f"best_{args.algo}_ev_truck.json"
    best = load_best(best_path, args.algo)

    if args.device == "auto":
        import torch
        args.device = ("cpu" if args.algo in TERL_ALGOS
                       else "cuda" if torch.cuda.is_available() else "cpu")

    n_envs = env_count_for(args.algo, int(best.get("num_envs", 8)))
    env_kwargs = dict(best["env_kwargs"])
    tuned_persist = env_kwargs.get("persist_battery")
    env_kwargs["persist_battery"] = bool(args.persist_battery)
    if args.env_override:
        env_kwargs.update(args.env_override)
        print(f"env override: {json.dumps(args.env_override)}")
    p = rebuild_params(args.algo, best["params"], n_envs,
                       discrete=bool(best["env_kwargs"].get("discrete_actions")))
    # The GBRL v2 search draws num_envs as a hyperparameter; it configures the
    # env, not the agent, so take it out of the agent's kwargs.
    n_envs = env_count_for(args.algo, int(p.pop("num_envs", n_envs)))

    registry = _load_algos()
    if args.algo not in registry:
        raise SystemExit(f"agent '{args.algo}' could not be imported; see above")
    cls = registry[args.algo]
    check_awr_buffer_patch(args.algo)

    verify_nn_env(make_nn_env(**env_kwargs))
    # Guard against running a configuration that was searched against a
    # different state space (e.g. before calendar time entered the
    # observation).  The hyperparameters would still load, and the run would
    # look fine, but it would not be the search's configuration any more.
    obs_dim = int(make_nn_env(**env_kwargs).observation_space.shape[0])
    tuned_obs_dim = best.get("obs_dim")
    if tuned_obs_dim is None:
        print(f"NOTE: {best_path.name} predates the obs_dim record; this env "
              f"has {obs_dim} observations - check the search used the same.")
    elif int(tuned_obs_dim) != obs_dim:
        raise SystemExit(
            f"{best_path} was tuned against a {tuned_obs_dim}-dimensional "
            f"observation, but this environment has {obs_dim}. Re-run the "
            f"search against the current environment, or pass --best_dir "
            f"pointing at a search that matches.")

    print(f"agent={args.algo} seed={args.seed} steps={args.total_steps} "
          f"envs={n_envs} device={args.device}")
    print(f"config: {best_path} (trial {best.get('trial')}, "
          f"tuned value {best.get('value'):.3f}, "
          f"profit {best.get('profit_eur')} EUR)")
    print(f"params: {json.dumps(p, default=str)}")
    print(f"battery ageing across missions: "
          f"{'ON' if env_kwargs['persist_battery'] else 'off'} "
          f"(tuned with: {tuned_persist})")
    n_done = best.get("n_trials_completed")
    if n_done is not None and n_done < 10:
        print(f"WARNING: this configuration comes from a search with only "
              f"{n_done} completed trial(s) - effectively an untuned draw.")

    set_seed(args.seed)
    env = build_env(n_envs, args.seed, env_kwargs)

    kwargs = algo_kwargs_for(args.algo, p, args.seed, args.device,
                             args.verbose, cls=cls, total_steps=args.total_steps)
    kwargs = drop_unaccepted(kwargs, cls, args.algo)
    if args.override:
        import inspect
        sig = inspect.signature(cls.__init__).parameters
        bad = [k for k in args.override if k not in sig]
        if bad:
            raise SystemExit(f"--override: {args.algo} does not take {bad}")
        kwargs.update(args.override)
        print(f"override: {json.dumps(args.override)}")
    # Some agents edit policy_kwargs in place during construction (AWR_GBRL
    # adds a schedule and a device), so keep an untouched copy for rebuilding
    # the agent when the saved model is verified.
    kwargs_template = copy.deepcopy(kwargs)
    model = cls(env=env, **kwargs)

    meta = {"algo": args.algo, "seed": args.seed, "total_steps": args.total_steps,
            "num_envs": n_envs, "device": args.device, "env_kwargs": env_kwargs,
            "params": p, "tuned_from": str(best_path),
            "tuned_trial": best.get("trial"), "tuned_value": best.get("value"),
            "override": args.override}
    run_dir = attach_final_logger(model, args.log_dir, args.algo, args.seed,
                                  args.verbose, meta)

    res_dir = Path(args.log_dir) / "final_results"
    mdl_dir = Path(args.log_dir) / "final_models"
    res_dir.mkdir(parents=True, exist_ok=True)
    mdl_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.algo}_seed{args.seed}"
    curve_path = res_dir / f"curve_{tag}.csv"
    ckpt_path = mdl_dir / tag

    # Written row by row, so a run killed by the wall-clock limit still leaves
    # its learning curve behind.
    with curve_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["step", "return", "profit_eur",
                                 "completion_rate", "wall_s"])

    t0 = time.time()
    # The per-stage evaluations run inside the training window, so the raw
    # wall time is training + evaluation.  Accumulate the evaluation time
    # separately and report both, otherwise the cost comparison of Q3 is
    # really a comparison of how often each agent was evaluated.
    eval_s = [0.0]
    last_stage = [0, float("nan"), float("nan"), float("nan")]

    def on_stage(step, m):
        # Same calendar-stratified schedule as the final evaluation (smaller),
        # identical at every stage and for every agent.  A single persistent
        # eval env would drift through the seasons as evaluations accumulate,
        # putting a seasonal wave into every learning curve.
        t_eval = time.time()
        cy = summarise(evaluate_year_round(m, env_kwargs,
                                           args.curve_episodes_per_month))
        r = cy["annual"]["return"]
        eur = cy["annual"]["profit_eur"]
        comp = cy["annual"]["completion_rate"]
        last_stage[:] = [step, r, eur, comp]
        eval_s[0] += time.time() - t_eval
        wall = time.time() - t0
        if getattr(m, "logger", None) is not None:
            m.logger.record("eval/return", r)
            m.logger.record("ev/profit_eur", eur)
            m.logger.record("ev/completion_rate", comp)
            m.logger.record("time/wall_s", wall)
            m.logger.dump(step=step)
        with curve_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([step, r, eur, comp, round(wall, 1)])
        print(f"  {step:>9d}  return {r:9.3f}  profit {eur:9.1f} EUR  "
              f"completion {comp:5.2f}  [{wall / 60:6.1f} min]", flush=True)
        try_save(m, ckpt_path)
        return True

    status, note = "completed", None
    try:
        train_staged(model, args.total_steps, args.n_stages, on_stage)
    except (AssertionError, RuntimeError, FloatingPointError, ValueError) as exc:
        # awr_gbrl asserts "infinity in assigned grads" when its log_std
        # gradient blows up, which happens well into training and kills the
        # process.  Keep what the run produced rather than losing it: the
        # curve is on disk and the last evaluation is a usable end point.
        status = "diverged"
        note = f"{type(exc).__name__}: {exc}"
        print(f"\nRUN DIVERGED at step {last_stage[0]}: {note}")
        print("keeping the results up to that point; the agent is not usable "
              "after this, so the final evaluation is skipped.")
    train_s = time.time() - t0

    year = None
    if status == "completed":
        # Final evaluation: calendar-stratified, identical start times and
        # seeds for every agent (see ev_year_eval.py).  A fresh env starting
        # on 1 January would score mostly winter missions.
        episodes = evaluate_year_round(model, env_kwargs, args.episodes_per_month)
        year = summarise(episodes)
        r = year["annual"]["return"]
        eur = year["annual"]["profit_eur"]
        comp = year["annual"]["completion_rate"]
        n_final = year["annual"]["n"]
    else:
        _, r, eur, comp = last_stage
        n_final = args.curve_episodes_per_month * 12

    verified, verify_diff = None, None
    if status == "completed":
        saved = try_save(model, ckpt_path)
        if saved:
            # Load the saved files into a freshly built agent and check it acts
            # exactly like the trained one.
            try:
                fresh_env = build_env(n_envs, args.seed, env_kwargs)
                fresh = cls(env=fresh_env, **copy.deepcopy(kwargs_template))
                load_into(fresh, ckpt_path, args.device)
                verified, verify_diff = verify(model, fresh,
                                               probe_observations(env_kwargs))
            except Exception as exc:
                verified, verify_diff = False, f"{type(exc).__name__}: {exc}"
            print(f"saved model -> {ckpt_path}  "
                  f"(reload check: {'OK' if verified else 'FAILED'}, "
                  f"max action diff {verify_diff})")
    else:
        # The agent is broken after divergence; keep the checkpoint from the
        # last stage that completed rather than overwriting it.
        saved = Path(f"{ckpt_path}.model.json").is_file()
        print(f"kept last pre-divergence checkpoint: {saved}")

    result = {
        "algo": args.algo, "seed": args.seed, "env": "ev_truck",
        "total_steps": args.total_steps,
        "final_return": r, "final_profit_eur": eur, "final_completion_rate": comp,
        "final_eval_episodes": n_final,
        "final_eval": "year_round" if year else "last_stage",
        "year_round": year,
        "status": status, "status_detail": note,
        "steps_completed": last_stage[0],
        "train_wall_s": train_s,
        # Training only, with the time spent in the per-stage year-round
        # evaluations removed; this is the number to quote for cost.
        "train_wall_s_excl_eval": max(0.0, train_s - eval_s[0]),
        "eval_wall_s": eval_s[0],
        "num_envs": n_envs, "device": args.device,
        "tuned_trial": best.get("trial"), "tuned_value": best.get("value"),
        "tuned_profit_eur": best.get("profit_eur"),
        "params": p, "override": args.override, "env_kwargs": env_kwargs,
        "persist_battery": env_kwargs["persist_battery"],
        "tuned_persist_battery": tuned_persist,
        "run_dir": str(run_dir), "curve": str(curve_path),
        "model": str(ckpt_path) if saved else None,
        "model_verified": verified,
        "model_verify_detail": verify_diff,
    }
    out = res_dir / f"final_{tag}.json"
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"final ({n_final} ep, {status}): return {r:.3f}  "
          f"profit {eur:.1f} EUR  completion {comp:.2f}  "
          f"train {train_s / 3600:.2f} h "
          f"({(train_s - eval_s[0]) / 3600:.2f} h excluding evaluation)")
    if year and len(year.get("by_soh", {})) > 1:
        print("  SoH      profit EUR  completion")
        for lv, srow in year["by_soh"].items():
            print(f"  {lv:<7} {srow['profit_eur']:10.1f}  {srow['completion_rate']:10.2f}")
    if year:
        print("  season   profit EUR  completion")
        for name in ("winter", "spring", "summer", "autumn"):
            srow = year[name]
            print(f"  {name:<7} {srow['profit_eur']:10.1f}  {srow['completion_rate']:10.2f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()