"""Re-evaluate finished ev_truck runs year-round, from their saved models.

    python scripts/reeval_ev_final.py --log_dir $GBRL_LOG_DIR
    python scripts/reeval_ev_final.py --log_dir $GBRL_LOG_DIR --algo terl_ppo

The first round of final runs was scored on a fresh env whose clock starts on
1 January, so their final numbers describe roughly January-May.  This script
reloads each saved model and scores it on the calendar-stratified schedule in
ev_year_eval.py - the same one run_ev_truck_final.py now uses - so old and new
runs are directly comparable.  No training is repeated.

Each final_<algo>_seed<S>.json is updated in place: final_return /
final_profit_eur / final_completion_rate become the year-round values, the
per-season and per-month breakdown goes under "year_round", and the original
numbers are kept under "legacy_eval" so nothing is lost.

Runs without a saved model cannot be re-evaluated and are listed at the end.
For runs made before ev_models.py that is every GBRL agent, whose own save()
calls a method the installed gbrl package lacks; runs made with the current
runner save every agent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

ROOT_PATH = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_PATH))
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

from stable_baselines3.common.base_class import BaseAlgorithm

from tune_ev_truck import TERL_ALGOS, _load_algos, algo_kwargs_for, build_env
from run_ev_truck_final import drop_unaccepted
from ev_year_eval import evaluate_year_round, summarise
from ev_models import has_saved_model, load_into


def find_model_file(path_str):
    if not path_str:
        return None
    if has_saved_model(path_str):          # saved through ev_models
        return Path(path_str)
    for cand in (Path(path_str), Path(path_str + ".zip")):   # older runs
        if cand.is_file():
            return cand
    return None


def load_model(res, cls, device):
    """Rebuild the agent exactly as the run built it, then load its weights."""
    algo, seed = res["algo"], res["seed"]
    env = build_env(int(res["num_envs"]), seed, res["env_kwargs"])
    kwargs = algo_kwargs_for(algo, dict(res["params"]), seed, device, 0, cls=cls)
    kwargs = drop_unaccepted(kwargs, cls, algo)
    model = cls(env=env, **kwargs)
    path = find_model_file(res.get("model"))
    if has_saved_model(res.get("model")):
        return load_into(model, res["model"], device)
    if isinstance(model, BaseAlgorithm):
        model.set_parameters(str(path), exact_match=True, device=device)
    else:
        model.load_weights(str(path))
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log_dir", default=os.environ.get("GBRL_LOG_DIR", "."))
    ap.add_argument("--algo", default=None, help="only this agent")
    ap.add_argument("--episodes_per_month", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true",
                    help="re-evaluate runs that are already year-round")
    args = ap.parse_args()

    res_dir = Path(args.log_dir) / "final_results"
    files = sorted(res_dir.glob("final_*_seed*.json"))
    if args.algo:
        files = [f for f in files if f.name.startswith(f"final_{args.algo}_seed")]
    if not files:
        raise SystemExit(f"no final_*.json under {res_dir}")

    registry = _load_algos()
    skipped = []
    for f in files:
        res = json.loads(f.read_text())
        tag = f"{res['algo']}_seed{res['seed']}"
        if res.get("final_eval") == "year_round" and not args.force:
            print(f"{tag}: already year-round, skipped (--force to redo)")
            continue
        if res.get("status", "completed") != "completed":
            skipped.append((tag, "diverged - no usable final model"))
            continue
        if find_model_file(res.get("model")) is None:
            skipped.append((tag, "no saved model - rerun training"))
            continue
        if res["algo"] not in registry:
            skipped.append((tag, "agent could not be imported"))
            continue

        device = args.device
        if device == "auto":
            import torch
            device = ("cpu" if res["algo"] in TERL_ALGOS
                      else "cuda" if torch.cuda.is_available() else "cpu")

        try:
            model = load_model(res, registry[res["algo"]], device)
            year = summarise(evaluate_year_round(model, res["env_kwargs"],
                                                 args.episodes_per_month))
        except Exception as exc:
            skipped.append((tag, f"{type(exc).__name__}: {exc}"))
            continue

        if "legacy_eval" not in res:
            res["legacy_eval"] = {
                k: res.get(k) for k in ("final_return", "final_profit_eur",
                                        "final_completion_rate",
                                        "final_eval_episodes")}
        a = year["annual"]
        res.update(final_return=a["return"], final_profit_eur=a["profit_eur"],
                   final_completion_rate=a["completion_rate"],
                   final_eval_episodes=a["n"], final_eval="year_round",
                   year_round=year)
        f.write_text(json.dumps(res, indent=2, default=str))

        old = res["legacy_eval"].get("final_profit_eur")
        print(f"{tag}: year-round profit {a['profit_eur']:8.1f} EUR "
              f"(Jan-start eval was {old if old is None else round(old, 1)}), "
              f"winter {year['winter']['profit_eur']:.1f}, "
              f"summer {year['summer']['profit_eur']:.1f}, "
              f"completion {a['completion_rate']:.2f}")

    if skipped:
        print("\nNot re-evaluated:")
        for tag, why in skipped:
            print(f"  {tag}: {why}")


if __name__ == "__main__":
    main()