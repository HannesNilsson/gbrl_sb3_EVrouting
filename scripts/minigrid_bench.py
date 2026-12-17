"""MiniGrid benchmark: TERL against the GBRL paper's NN and GBRL agents (PPO, A2C, AWR).

    python scripts/minigrid_bench.py train --agent terl_ppo --env MiniGrid-DoorKey-5x5-v0 --seed 100
    python scripts/minigrid_bench.py tune  --agent terl_ppo --n_trials 40
    python scripts/minigrid_bench.py summary --out minigrid_final

Agents and settings
  ppo_nn, ppo_gbrl, a2c_nn, a2c_gbrl, awr_nn, awr_gbrl:
                     the GBRL paper's own MiniGrid settings, taken verbatim
                     from experiments/minigrid/<agent>.sh and built
                     by config/args.py exactly as their train.py did; one
                     setting for every map, as in the paper.
  terl_ppo, terl_a2c TERL with discrete actions and XGBoost categorical
                     features; one setting for every map, chosen by `tune` on
                     TUNE_ENVS (best_<agent>.json under --tune_dir).

Each agent sees its own encoding of the same observation (env/minigrid_obs.py).

Budgets follow the GBRL paper: 1M steps on the six short maps, 10M on the
three long ones (Fetch, FourRooms, PutNear).

Evaluation
  During training: --n_stages evaluations of --n_eval_episodes greedy episodes
  on reset seeds 10000.. .  At the end: --n_final_episodes greedy episodes on
  seeds 20000.., unseen by any search.  The return is MiniGrid's own
  (1 - 0.9 * steps / max_steps on success, 0 otherwise).
  On MiniGrid-SpuriousFetch-8x8-N3-v0 the final evaluation is also run on the
  test variants of the GBRL paper's spurious-correlation experiment: v1 (the
  box beside a non-target), v2 (box placed at random) and v3 (no box).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from env.minigrid_obs import make_minigrid_vec_env  # noqa: E402

SHORT_ENVS = [
    "MiniGrid-Empty-Random-5x5-v0", "MiniGrid-DoorKey-5x5-v0",
    "MiniGrid-GoToDoor-5x5-v0", "MiniGrid-KeyCorridorS3R1-v0",
    "MiniGrid-RedBlueDoors-6x6-v0", "MiniGrid-Unlock-v0",
]
LONG_ENVS = ["MiniGrid-Fetch-5x5-N2-v0", "MiniGrid-FourRooms-v0",
             "MiniGrid-PutNear-6x6-N2-v0"]
SPURIOUS = "MiniGrid-SpuriousFetch-8x8-N3-v0"
SPURIOUS_TESTS = {"target": "MiniGrid-SpuriousFetch-8x8-N3-v0",
                  "non_target": "MiniGrid-SpuriousFetch-8x8-N3-v1",
                  "random": "MiniGrid-SpuriousFetch-8x8-N3-v2",
                  "no_box": "MiniGrid-SpuriousFetch-8x8-N3-v3"}
ENVS = SHORT_ENVS + LONG_ENVS + [SPURIOUS]
TUNE_ENVS = ["MiniGrid-DoorKey-5x5-v0", "MiniGrid-Unlock-v0",
             "MiniGrid-GoToDoor-5x5-v0"]
AGENTS = ["ppo_nn", "ppo_gbrl", "a2c_nn", "a2c_gbrl", "awr_nn", "awr_gbrl",
          "terl_ppo", "terl_a2c"]
EVAL_SEED, FINAL_SEED = 10_000, 20_000
TERL_K = 200

# experiments/minigrid/*.sh, verbatim apart from env name, steps, device and the
# --wrapper flags (the env, with the paper's encodings, is built here).
PAPER_FLAGS = {
    "ppo_gbrl": ("--batch_size=512 --ent_coef=0 --gae_lambda=0.95 --gamma=0.99 "
                 "--n_epochs=20 --clip_range=0.2 --n_steps=256 --num_envs=16 "
                 "--policy_lr=0.1705511311382153 --value_lr=0.010031711962959627 "
                 "--split_score_func=Cosine"),
    "ppo_nn": ("--batch_size=64 --clip_range=0.2 --ent_coef=0 --gae_lambda=0.95 "
               "--gamma=0.993 --learning_rate=0.00025 --max_grad_norm=0.5 "
               "--n_epochs=10 --n_steps=128 --num_envs=8"),
    "a2c_nn": ("--ent_coef=0 --gae_lambda=0.95 --gamma=0.9921563496967956 "
               "--learning_rate=0.002233691442139548 --max_grad_norm=1.4491447317579909 "
               "--n_steps=64 --num_envs=16 --use_rms_prop=False"),
    "a2c_gbrl": ("--ent_coef=0 --gae_lambda=0.95 --gamma=0.99 --n_steps=10 "
                 "--normalize_advantage=True --num_envs=128 "
                 "--policy_lr=0.3486493424586685 --split_score_func=Cosine "
                 "--value_lr=0.0395011349027345"),
    "awr_nn": ("--actor_learning_rate=0.00015029083431281033 --batch_size=1024 "
               "--buffer_size=50000 --critic_learning_rate=0.004106228377542334 "
               "--ent_coef=0 --gae_lambda=0.95 --gamma=0.99 --learning_starts=10000 "
               "--max_grad_norm=0.9155864144712724 --n_steps=2000 --num_envs=1"),
    "awr_gbrl": ("--batch_size=1024 --buffer_size=50000 --ent_coef=0 --gae_lambda=0.95 "
                 "--gamma=0.99 --gradient_steps=25 --normalize_advantage=True "
                 "--num_envs=1 --policy_lr=0.007555963614448095 --reward_mode=gae "
                 "--train_freq=1500 --value_lr=0.005157528445232975"),
}


def budget(env_id: str) -> int:
    return 10_000_000 if env_id in LONG_ENVS else 1_000_000


# --------------------------------------------------------------------------- #
# Agents
# --------------------------------------------------------------------------- #

def paper_kwargs(agent, env_id, seed, device, total_steps):
    """The GBRL paper's construction: config/args.py on the paper's flags.

    config/args.py imports wandb at module level for its logging, and the
    installed wandb no longer imports (pkg_resources is gone); none of it is
    used here, so a stub stands in.
    """
    for name in ("wandb", "wandb.integration", "wandb.integration.sb3"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["wandb.integration.sb3"].WandbCallback = object
    from config.args import parse_args, process_policy_kwargs
    argv = (f"--algo_type={agent} --env_type=minigrid --env_name={env_id} "
            f"--device={device} --seed={seed} --total_n_steps={total_steps} "
            + PAPER_FLAGS[agent]).split()
    saved, sys.argv = sys.argv, ["minigrid_bench"] + argv
    try:
        args = parse_args()
        kw = process_policy_kwargs(args)
    finally:
        sys.argv = saved
    kw["verbose"] = 0
    return kw, int(args.num_envs)


def terl_kwargs(agent, p, seed):
    q = dict(p)
    eta = q.pop("xgb_eta", 0.05)
    q.setdefault("actor_eta", eta)
    q.setdefault("critic_eta", eta)
    q.pop("num_envs", None)
    q["use_ppo_clip"] = agent == "terl_ppo"
    q["categorical_features"] = "all"
    q.setdefault("n_estimators", TERL_K)
    return q


def paper_algo(agent):
    """The class scripts/train.py uses for each paper agent."""
    if agent == "ppo_gbrl":
        from algos.ppo import PPO_GBRL
        return PPO_GBRL
    if agent == "a2c_gbrl":
        from algos.a2c import A2C_GBRL
        return A2C_GBRL
    if agent == "awr_gbrl":
        from algos.awr import AWR_GBRL
        return AWR_GBRL
    if agent == "awr_nn":
        from algos.awr_nn import AWR
        return AWR
    from stable_baselines3 import A2C, PPO
    return {"ppo_nn": PPO, "a2c_nn": A2C}[agent]


def build(agent, env_id, seed, total_steps, terl_params=None, device="auto"):
    import torch
    if device == "auto":
        device = "cuda" if (agent.endswith("_gbrl") and torch.cuda.is_available()) else "cpu"
    if agent in PAPER_FLAGS:
        kw, n_envs = paper_kwargs(agent, env_id, seed, device, total_steps)
        env = make_minigrid_vec_env(env_id, agent, n_envs, seed)
        model = paper_algo(agent)(env=env, _init_setup_model=True, **kw)
        return model, kw, n_envs
    from algos.hybrid_xgb import Hybrid_XGB
    p = dict(terl_params or {})
    n_envs = int(p.get("num_envs", 16))
    env = make_minigrid_vec_env(env_id, agent, n_envs, seed)
    kw = terl_kwargs(agent, p, seed)
    model = Hybrid_XGB(env, verbose=0, **kw)
    return model, kw, n_envs


def train_staged(model, total_steps, n_stages, on_stage):
    from stable_baselines3.common.base_class import BaseAlgorithm
    is_sb3 = isinstance(model, BaseAlgorithm)
    chunk = max(1, total_steps // n_stages)
    for stage in range(1, n_stages + 1):
        done = chunk * stage if stage < n_stages else total_steps
        if is_sb3:
            remaining = done - model.num_timesteps
            if remaining > 0:
                model.learn(total_timesteps=remaining, reset_num_timesteps=False,
                            progress_bar=False)
        else:
            model.learn(total_timesteps=done)
        if on_stage(done, model) is False:
            return


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def evaluate(model, agent, env_id, n_episodes, base_seed):
    """Mean greedy return over n_episodes, episode i reset with base_seed + i.

    SpuriousFetch draws its layout from numpy's global RNG rather than the
    env's, so that is seeded per episode too.
    """
    env = make_minigrid_vec_env(env_id, agent, 1, None)
    state = np.random.get_state()
    rets = []
    try:
        for i in range(n_episodes):
            np.random.seed(base_seed + i)
            env.seed(base_seed + i)
            obs = env.reset()
            total, done = 0.0, False
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                obs, r, d, _ = env.step(np.asarray(act).reshape(1))
                total += float(r[0])
                done = bool(d[0])
            rets.append(total)
    finally:
        np.random.set_state(state)
        env.close()
    return float(np.mean(rets))


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def load_terl_params(agent, tune_dir):
    path = Path(tune_dir) / f"best_{agent}.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: run `tune` first or pass --params")
    return json.loads(path.read_text())["params"]


def cmd_train(a):
    total = a.total_steps or budget(a.env)
    terl_params = None
    if a.agent.startswith("terl"):
        terl_params = json.loads(a.params) if a.params else load_terl_params(a.agent, a.tune_dir)
        if a.override:
            terl_params.update(json.loads(a.override))
    tag = f"{a.agent}_{a.env}_seed{a.seed}" + (f"_{a.variant}" if a.variant else "")
    out = Path(a.out)
    (out / "results").mkdir(parents=True, exist_ok=True)

    from utils.helpers import set_seed
    set_seed(a.seed)
    model, kw, n_envs = build(a.agent, a.env, a.seed, total, terl_params, a.device)
    print(f"{tag}: steps={total} envs={n_envs}\n  kwargs: {json.dumps(kw, default=str)}",
          flush=True)

    curve_path = out / "results" / f"curve_{tag}.csv"
    with curve_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["step", "eval_return", "wall_s"])
    curve, eval_s, t0 = [], [0.0], time.time()

    def on_stage(step, m):
        te = time.time()
        r = evaluate(m, a.agent, a.env, a.n_eval_episodes, EVAL_SEED)
        eval_s[0] += time.time() - te
        curve.append(r)
        wall = time.time() - t0
        with curve_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([step, r, round(wall, 1)])
        print(f"  {step:>9d}  return {r:6.3f}  [{wall / 60:6.1f} min]", flush=True)

    status, note = "completed", None
    try:
        train_staged(model, total, a.n_stages, on_stage)
    except Exception as exc:
        status, note = "failed", f"{type(exc).__name__}: {exc}"
        print(f"RUN FAILED after {len(curve)} stages: {note}", flush=True)
        if a.raise_errors:
            raise
    train_s = time.time() - t0

    final = {}
    if status == "completed":
        tests = SPURIOUS_TESTS if a.env == SPURIOUS else {"final": a.env}
        for name, env_id in tests.items():
            final[name] = evaluate(model, a.agent, env_id, a.n_final_episodes, FINAL_SEED)
    result = {
        "agent": a.agent, "env": a.env, "seed": a.seed, "total_steps": total,
        "status": status, "status_detail": note, "curve": curve,
        "tail_return": float(np.mean(curve[-4:])) if curve else None,
        "final": final, "n_final_episodes": a.n_final_episodes,
        "train_wall_s": train_s, "train_wall_s_excl_eval": train_s - eval_s[0],
        "num_envs": n_envs, "kwargs": kw, "variant": a.variant,
    }
    if a.agent.startswith("terl") and status == "completed":
        e = model.engine
        result["actor_trees"] = int(e._n_actor_trees())
        result["critic_trees"] = int(e.n_estimators)
    (out / "results" / f"final_{tag}.json").write_text(
        json.dumps(result, indent=2, default=str))
    print(f"{status}: tail {result['tail_return']}  final {final}  "
          f"train {train_s / 60:.1f} min", flush=True)


def sample_terl(trial):
    """TERL search space for MiniGrid (one setting for all maps).

    As on the other benchmarks, except: ppo_lr is now the logit step in nats
    per micro-update (Adam-normalised), and the entropy bonus matters for a
    softmax policy, so its range reaches higher.  No variance settings: a
    discrete policy has none.
    """
    return {
        "ppo_lr": trial.suggest_float("ppo_lr", 1e-2, 1.0, log=True),
        "critic_lr": trial.suggest_float("critic_lr", 5e-3, 2e-1, log=True),
        "xgb_eta": trial.suggest_float("xgb_eta", 2e-2, 3e-1, log=True),
        "awr_target_ess": trial.suggest_float("awr_target_ess", 0.05, 0.5),
        "max_depth": trial.suggest_int("max_depth", 3, 5),
        "awr_update_freq": trial.suggest_categorical(
            "awr_update_freq", [10000, 20000, 50000]),
        "awr_buffer_size": trial.suggest_categorical(
            "awr_buffer_size", [20000, 50000, 100000]),
        "n_steps": trial.suggest_categorical("n_steps", [64, 128, 256]),
        "n_ppo_epochs": trial.suggest_categorical("n_ppo_epochs", [1, 2, 4]),
        "ent_coef": trial.suggest_float("ent_coef", 1e-4, 1e-1, log=True),
        "gamma": trial.suggest_categorical("gamma", [0.99, 0.995]),
        "n_estimators": trial.suggest_categorical("n_estimators", [TERL_K]),
        "num_envs": 16,
    }


def cmd_tune(a):
    import optuna
    from utils.helpers import set_seed

    out = Path(a.tune_dir)
    out.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{out / f'tune_{a.agent}.db'}"
    study = optuna.create_study(
        study_name=f"minigrid_{a.agent}", storage=storage, direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=a.seed * 1000 + a.worker,
                                           n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0))

    def objective(trial):
        p = sample_terl(trial)
        scores = []
        for k, env_id in enumerate(TUNE_ENVS):
            set_seed(a.seed + k)
            model, _, _ = build(a.agent, env_id, a.seed + k, a.tune_steps, p)
            curve = []

            def on_stage(step, m):
                curve.append(evaluate(m, a.agent, env_id, a.n_eval_episodes, EVAL_SEED))

            train_staged(model, a.tune_steps, a.n_stages, on_stage)
            # Mean over the whole curve: the easy maps saturate within the
            # budget, so the final value alone cannot rank settings; the area
            # under the curve rewards reaching it sooner.
            scores.append(float(np.mean(curve)))
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("per_env", dict(zip(TUNE_ENVS, scores)))
        return float(np.mean(scores))

    study.optimize(objective, n_trials=a.n_trials, catch=(Exception,))
    done = [t for t in study.trials if t.value is not None]
    best = max(done, key=lambda t: t.value)
    params = sample_terl(optuna.trial.FixedTrial(best.params))
    (out / f"best_{a.agent}.json").write_text(json.dumps(
        {"trial": best.number, "value": best.value,
         "per_env": best.user_attrs.get("per_env"), "params": params,
         "tune_envs": TUNE_ENVS, "tune_steps": a.tune_steps}, indent=2))
    print(f"best trial {best.number}: {best.value:.3f}  {params}")


def cmd_summary(a):
    rows = {}
    for f in sorted(Path(a.out, "results").glob("final_*.json")):
        r = json.loads(f.read_text())
        if r.get("variant") or r["status"] != "completed":
            continue
        for test, v in r["final"].items():
            env = r["env"] if test == "final" else f"{r['env']}:{test}"
            rows.setdefault(env, {}).setdefault(r["agent"], []).append(v)
    agents = [g for g in AGENTS if any(g in d for d in rows.values())]
    print(f"{'env':45s}" + "".join(f"{g:>18s}" for g in agents))
    lines = []
    for env in sorted(rows):
        cells = []
        for g in agents:
            v = rows[env].get(g, [])
            cells.append(f"{np.mean(v):.3f}+-{np.std(v):.3f}({len(v)})" if v else "-")
            lines.append({"env": env, "agent": g, "n": len(v),
                          "mean": float(np.mean(v)) if v else None,
                          "std": float(np.std(v)) if v else None})
        print(f"{env:45s}" + "".join(f"{c:>18s}" for c in cells))
    with open(Path(a.out) / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["env", "agent", "n", "mean", "std"])
        w.writeheader()
        w.writerows(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--agent", required=True, choices=AGENTS)
    t.add_argument("--env", required=True, choices=ENVS)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--total_steps", type=int, default=None)
    t.add_argument("--n_stages", type=int, default=20)
    t.add_argument("--n_eval_episodes", type=int, default=20)
    t.add_argument("--n_final_episodes", type=int, default=100)
    t.add_argument("--params", default=None, help="TERL settings as JSON")
    t.add_argument("--override", default=None, help="JSON over the TERL settings")
    t.add_argument("--variant", default=None)
    t.add_argument("--tune_dir", default="minigrid_tune")
    t.add_argument("--out", default="minigrid_final")
    t.add_argument("--device", default="auto")
    t.add_argument("--raise_errors", action="store_true")
    u = sub.add_parser("tune")
    u.add_argument("--agent", required=True, choices=["terl_ppo", "terl_a2c"])
    u.add_argument("--n_trials", type=int, default=40)
    u.add_argument("--tune_steps", type=int, default=300_000)
    u.add_argument("--n_stages", type=int, default=10)
    u.add_argument("--n_eval_episodes", type=int, default=20)
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--worker", type=int, default=0,
                   help="parallel workers share the study; each samples differently")
    u.add_argument("--tune_dir", default="minigrid_tune")
    s = sub.add_parser("summary")
    s.add_argument("--out", default="minigrid_final")
    a = ap.parse_args()
    {"train": cmd_train, "tune": cmd_tune, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
