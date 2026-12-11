"""Train one tuned configuration on the continuous-control benchmark.

Replays a configuration found by tune_continuous.py, for one seed, with the
search's own environment set-up: the same fixed observation scaling (read from
the best_<algo>_<env>.json the search wrote), reward-only VecNormalize during
training, and the same agent construction (sample_params on a FixedTrial, then
algo_kwargs_for).  Used for two things:

  * the 1M-step check of the search's top trials (--rank 1, 2, 3 ...), which
    tests whether a ranking found at 200k steps survives a longer run;
  * the final runs (--rank 1 = the search's best trial, seeds 100-109).

Where the configuration comes from:
    --tune_dir D           the search's output directory; holds
                           best_<algo>_<env>.json (observation scaling, fixed
                           settings) and tune_<algo>_<env>.db (all trials)
    --rank k               k-th best COMPLETE trial of the study (default 1)
    --trial N              a specific trial number instead of a rank

Evaluation
    During training: --n_stages evaluations of --n_eval_episodes deterministic
    episodes each, on reset seeds 10000.. (the search's evaluation seeds), so
    the curve is directly comparable to the search's.  The run's score is the
    search's score (mean of the last --score_last stages minus the peak-to-tail
    gap) on that curve.
    At the end: --n_final_episodes deterministic episodes on reset seeds
    20000.., which no part of the search ever saw.

Outputs (under --out_dir):
    results/curve_<tag>.csv        step, eval_return, wall_s (one row per stage)
    results/final_<tag>.json       scores, cost, params, provenance
    models/<tag>.*                 the trained agent (ev_models.save_model)
    tb/<tag>/                      SB3 logger output
with tag = <algo>_<env>_<rank or trial>_seed<S>.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT_PATH = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_PATH))
sys.path.insert(0, str(ROOT_PATH / "scripts"))

import optuna
from optuna.trial import FixedTrial

from tune_continuous import (ENVS, TERL_K, build_train_env, evaluate)
from tune_ev_truck import (ALGOS, TERL_ALGOS, _load_algos, algo_kwargs_for,
                           check_awr_buffer_patch, env_count_for, sample_params,
                           score_from_history, train_staged)
from ev_models import save_model, load_into, verify
from utils.helpers import set_seed

FINAL_EVAL_SEED = 20_000


def pick_trial(db: Path, algo: str, env: str, rank: int | None,
               trial_no: int | None):
    storage = f"sqlite:///{db}"
    names = optuna.get_all_study_names(storage)
    if len(names) != 1:
        raise SystemExit(f"{db} holds {len(names)} studies ({names}); expected 1")
    study = optuna.load_study(study_name=names[0], storage=storage)
    done = [t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
            and t.value is not None and np.isfinite(t.value)]
    if not done:
        raise SystemExit(f"{db}: no completed trial")
    if trial_no is not None:
        hit = [t for t in done if t.number == trial_no]
        if not hit:
            raise SystemExit(f"{db}: trial {trial_no} is not a completed trial")
        t = hit[0]
        pos = sorted(done, key=lambda x: -x.value).index(t) + 1
        return t, pos, len(done)
    ranked = sorted(done, key=lambda x: -x.value)
    if rank < 1 or rank > len(ranked):
        raise SystemExit(f"{db}: rank {rank} requested, {len(ranked)} completed")
    return ranked[rank - 1], rank, len(done)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--env", required=True, choices=ENVS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tune_dir", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--rank", type=int, default=None)
    g.add_argument("--trial", type=int, default=None)
    ap.add_argument("--total_steps", type=int, default=1_000_000)
    ap.add_argument("--n_stages", type=int, default=20)
    ap.add_argument("--n_eval_episodes", type=int, default=5)
    ap.add_argument("--n_final_episodes", type=int, default=20)
    ap.add_argument("--score_last", type=int, default=4)
    ap.add_argument("--drop_penalty", type=float, default=1.0)
    ap.add_argument("--nu_rule", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto",
                    help="auto = cpu for terl_* (XGBoost), cuda otherwise")
    ap.add_argument("--no_save", action="store_true")
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    if args.trial is None and args.rank is None:
        args.rank = 1

    tune_dir = Path(args.tune_dir)
    best_path = tune_dir / f"best_{args.algo}_{args.env}.json"
    db = tune_dir / f"tune_{args.algo}_{args.env}.db"
    if not best_path.is_file() or not db.is_file():
        raise SystemExit(f"need both {best_path} and {db}")
    best = json.loads(best_path.read_text())
    on = best["obs_norm"]
    stats = (np.asarray(on["mean"], dtype=np.float64),
             np.asarray(on["std"], dtype=np.float64))

    trial, rank, n_done = pick_trial(db, args.algo, args.env, args.rank, args.trial)

    if args.device == "auto":
        import torch
        args.device = ("cpu" if args.algo in TERL_ALGOS
                       else "cuda" if torch.cuda.is_available() else "cpu")

    n_envs = env_count_for(args.algo, int(best.get("num_envs", 8)))
    # Exactly the search's call, replayed on the stored draws.
    p = sample_params(FixedTrial(trial.params), args.algo, n_envs, args.device,
                      n_estimators=TERL_K if args.algo in TERL_ALGOS else None,
                      nu_rule=args.nu_rule, obs_dependent_std="true")
    n_envs = env_count_for(args.algo, int(p.pop("num_envs", n_envs)))

    registry = _load_algos()
    cls = registry[args.algo]
    check_awr_buffer_patch(args.algo)

    which = f"r{rank}" if args.trial is None else f"t{trial.number:03d}"
    tag = f"{args.algo}_{args.env}_{which}_seed{args.seed}"
    out = Path(args.out_dir)
    res_dir, mdl_dir, tb_dir = out / "results", out / "models", out / "tb"
    for d in (res_dir, mdl_dir, tb_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"agent={args.algo} env={args.env} seed={args.seed} "
          f"steps={args.total_steps} envs={n_envs} device={args.device}")
    print(f"config: trial {trial.number} (rank {rank} of {n_done} completed), "
          f"200k score {trial.value:.1f}, "
          f"tail {trial.user_attrs.get('tail_return')}")
    print(f"params: {json.dumps(p, default=str)}", flush=True)

    set_seed(args.seed)
    env = build_train_env(args.env, n_envs, args.seed, stats,
                          float(p.get("gamma", 0.99)))
    kwargs = algo_kwargs_for(args.algo, p, args.seed, args.device, args.verbose,
                             cls=cls, total_steps=args.total_steps)
    kwargs_template = copy.deepcopy(kwargs)
    model = cls(env=env, **kwargs)

    from stable_baselines3.common.utils import configure_logger
    model.set_logger(configure_logger(args.verbose, str(tb_dir / tag), args.algo,
                                      reset_num_timesteps=True))

    curve_path = res_dir / f"curve_{tag}.csv"
    with curve_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["step", "eval_return", "wall_s"])

    history, eval_s, t0 = [], [0.0], time.time()

    def on_stage(step, m):
        te = time.time()
        r = evaluate(m, args.env, stats, args.n_eval_episodes)
        eval_s[0] += time.time() - te
        history.append((r,))
        wall = time.time() - t0
        if getattr(m, "logger", None) is not None:
            m.logger.record("eval/return", r)
            m.logger.dump(step=step)
        with curve_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([step, r, round(wall, 1)])
        print(f"  {step:>9d}  return {r:9.1f}  [{wall / 60:6.1f} min]", flush=True)
        return True

    status, note = "completed", None
    try:
        train_staged(model, args.total_steps, args.n_stages, on_stage)
    except Exception as exc:          # keep the curve of a run that blew up
        status, note = "diverged", f"{type(exc).__name__}: {exc}"
        print(f"RUN FAILED after {len(history)} stages: {note}", flush=True)
    train_s = time.time() - t0

    score_args = argparse.Namespace(score_last=args.score_last,
                                    drop_penalty=args.drop_penalty)
    curve = [h[0] for h in history]
    final_return = None
    if status == "completed":
        final_return = evaluate(model, args.env, stats, args.n_final_episodes,
                                base_seed=FINAL_EVAL_SEED)

    saved = None
    ckpt = mdl_dir / tag
    if status == "completed" and not args.no_save:
        try:
            save_model(model, ckpt)
            saved = str(ckpt)
        except Exception as exc:
            print(f"  (saving the model failed: {type(exc).__name__}: {exc})")
    # GBRL with separate actor/critic ensembles (shared_tree_struct=False)
    # dies in native code when the saved files are loaded back, taking the
    # process with it, so the reload check is skipped there.
    verified = ("skipped: GBRL separate-model reload crashes"
                if args.algo.endswith("_gbrl") and not p.get("shared_tree_struct", True)
                else None)

    result = {
        "algo": args.algo, "env": args.env, "seed": args.seed,
        "total_steps": args.total_steps, "status": status, "status_detail": note,
        "stages_completed": len(curve), "n_stages": args.n_stages,
        "score": (score_from_history(history, score_args) if history else None),
        "tail_return": (float(np.mean(curve[-args.score_last:])) if curve else None),
        "peak_return": (float(max(curve)) if curve else None),
        "final_return": final_return, "n_final_episodes": args.n_final_episodes,
        "final_eval_seed": FINAL_EVAL_SEED,
        "train_wall_s": train_s,
        "train_wall_s_excl_eval": max(0.0, train_s - eval_s[0]),
        "steps_per_s": args.total_steps / max(train_s - eval_s[0], 1e-9),
        "num_envs": n_envs, "device": args.device,
        "tune_dir": str(tune_dir), "trial": trial.number, "rank": rank,
        "n_trials_completed": n_done, "tuned_value": trial.value,
        "tuned_tail_return": trial.user_attrs.get("tail_return"),
        "params_raw": trial.params, "params": p,
        "model": saved, "model_verified": verified,
    }
    res_path = res_dir / f"final_{tag}.json"
    # Written before the reload check, which runs native code that can crash.
    res_path.write_text(json.dumps(result, indent=2, default=str))
    if saved and verified is None:
        try:
            fresh = cls(env=build_train_env(args.env, n_envs, args.seed, stats,
                                            float(p.get("gamma", 0.99))),
                        **copy.deepcopy(kwargs_template))
            load_into(fresh, ckpt, args.device)
            result["model_verified"] = verify(model, fresh, env.reset())
        except Exception as exc:
            result["model_verified"] = f"failed: {type(exc).__name__}: {exc}"
        res_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"{status}: score {result['score']}  tail {result['tail_return']}  "
          f"final({args.n_final_episodes} ep) {final_return}  "
          f"train {train_s / 60:.1f} min")


if __name__ == "__main__":
    main()
