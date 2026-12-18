"""Google Research Football benchmark: NN, GBRL and TERL agents on the GBRL paper's scenarios.

Runs in python_envs/terl-football (built by scripts/sbatch_gfootball_build.sh
and scripts/sbatch_football_setup.sh); terl-arm has no gfootball.

The NN and GBRL agents are built exactly as scripts/train.py builds them from
experiments/football/<agent>.sh: config/args.py on the paper's flags,
including its VecNormalize wrapper where the paper used one.  The paper's
observation is simple115v2 (115 floats) and its training reward
"scoring,checkpoints".  TERL sees the same 115 floats.

Evaluation is greedy and counts the scoring reward only, so the reported
return is the goal difference per episode (checkpoint shaping is a training
signal, not the task).  It is read from gfootball's info["score_reward"]:
env/football.py's reward wrappers only work with "scoring,checkpoints"
(with "scoring" alone SingleAgentRewardWrapper indexes a float).  A VecNormalize agent is evaluated with its training
observation statistics, frozen.

    python scripts/football_bench.py train --agent ppo_nn \
        --env academy_empty_goal_close --seed 100 --out football_smoke \
        --total_steps 200000 --n_stages 4
    python scripts/football_bench.py tune --agent terl_ppo --worker 0
    python scripts/football_bench.py summary --out football_smoke

TERL has no football settings from the GBRL paper, while the NN and GBRL
agents use the paper's football-tuned flags.  `tune` gives TERL a search of
its own on TUNE_SCENARIO, which is deliberately NOT one of the scenarios the
reduced experiment reports (REDUCED_SCENARIOS), so the reported scenarios are
held out from TERL's tuning.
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

# experiments/football/*.sh
SCENARIOS = [
    "academy_3_vs_1_with_keeper", "academy_corner",
    "academy_counterattack_easy", "academy_counterattack_hard",
    "academy_empty_goal", "academy_empty_goal_close",
    "academy_pass_and_shoot_with_keeper",
    "academy_run_pass_and_shoot_with_keeper", "academy_run_to_score",
    "academy_run_to_score_with_keeper", "academy_single_goal_versus_lazy",
]
# The reduced experiment: hard enough to separate the agents (the empty-goal
# scenarios are solved by a random policy in most episodes).
REDUCED_SCENARIOS = ["academy_3_vs_1_with_keeper", "academy_counterattack_hard",
                     "academy_pass_and_shoot_with_keeper",
                     "academy_run_pass_and_shoot_with_keeper"]
TUNE_SCENARIO = "academy_run_to_score_with_keeper"
AGENTS = ["ppo_nn", "ppo_gbrl", "a2c_nn", "a2c_gbrl", "awr_nn", "awr_gbrl",
          "terl_ppo", "terl_a2c"]
TRAIN_KW = {"rewards": "scoring,checkpoints", "representation": "simple115v2"}
EVAL_SEED, FINAL_SEED = 10_000, 20_000
BUDGET = 10_000_000
TERL_K = 200

# experiments/football/*.sh, verbatim apart from env name, steps and device.
PAPER_FLAGS = {
    "ppo_nn": ("--learning_rate=0.0001556609781269115 --ent_coef=0.002928610988013064 "
               "--gae_lambda=0.95 --batch_size=512 --clip_range=0.529200606455715 "
               "--gamma=0.997 --max_grad_norm=0.3023988269089641 --n_steps=128 "
               "--n_epochs=8 --num_envs=16 --wrapper=normalize"),
    "ppo_gbrl": ("--batch_size=512 --ent_coef=0 --gae_lambda=0.95 "
                 "--gamma=0.998593292226581 --grow_policy=oblivious "
                 "--max_policy_grad_norm=150 --max_value_grad_norm=10 --n_epochs=10 "
                 "--n_steps=256 --num_envs=16 --policy_lr=0.032910253262407534 "
                 "--value_lr=0.006227634164263249"),
    "a2c_nn": ("--learning_rate=0.0015408146508062454 --ent_coef=0.0023645231255822637 "
               "--gae_lambda=0.95 --gamma=0.9988756027444158 "
               "--max_grad_norm=1.3512447978581068 --n_steps=64 --num_envs=4 "
               "--use_rms_prop=False --wrapper=normalize"),
    "a2c_gbrl": ("--batch_size=512 --ent_coef=0.0004 --gae_lambda=0.95 --gamma=0.998 "
                 "--grow_policy=oblivious --split_score_func=Cosine "
                 "--normalize_advantage=True --n_steps=128 --num_envs=8 "
                 "--policy_lr=0.8689410709946939 --value_lr=0.01722109041045391"),
    "awr_nn": ("--actor_learning_rate=0.0005454700890743699 --batch_size=64 "
               "--buffer_size=100000 --critic_learning_rate=0.00513208543832738 "
               "--ent_coef=0.00023871925619838431 --gae_lambda=0.95 --gamma=0.993 "
               "--learning_starts=10000 --max_grad_norm=1.650169566704384 "
               "--n_steps=2048 --num_envs=1 --wrapper=None"),
    "awr_gbrl": ("--batch_size=512 --buffer_size=50000 --ent_coef=0.037850482416256256 "
                 "--gae_lambda=0.95 --gamma=0.99 --gradient_steps=10 "
                 "--normalize_advantage=True --num_envs=1 --policy_lr=0.0982224142105129 "
                 "--reward_mode=gae --split_score_func=Cosine --train_freq=750 "
                 "--value_lr=0.0004847227440312449 --wrapper=normalize "
                 '--wrapper_kwargs={"training":true,"norm_obs":false,"norm_reward":true}'),
}


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #

def make_env(scenario, n_envs, seed, kw=TRAIN_KW, subproc=True):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from env.football import FootballGymSB3
    # One game engine per process: the engine is single-threaded and the
    # paper's 16 envs in one process would run them one after another.
    cls = SubprocVecEnv if (subproc and n_envs > 1) else DummyVecEnv
    return make_vec_env(FootballGymSB3, n_envs=n_envs, seed=seed,
                        env_kwargs=dict(kw, env_name=scenario), vec_env_cls=cls,
                        vec_env_kwargs={"start_method": "forkserver"}
                        if cls is SubprocVecEnv else None)


# --------------------------------------------------------------------------- #
# Agents
# --------------------------------------------------------------------------- #

def paper_args(agent, scenario, seed, device, total_steps):
    for name in ("wandb", "wandb.integration", "wandb.integration.sb3"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["wandb.integration.sb3"].WandbCallback = object
    from config.args import parse_args, process_policy_kwargs
    argv = (f"--algo_type={agent} --env_type=football --env_name={scenario} "
            f"--device={device} --seed={seed} --total_n_steps={total_steps} "
            + PAPER_FLAGS[agent]).split()
    saved, sys.argv = sys.argv, ["football_bench"] + argv
    try:
        args = parse_args()
        kw = process_policy_kwargs(args)
    finally:
        sys.argv = saved
    kw["verbose"] = 0
    return args, kw


def paper_algo(agent):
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


def terl_kwargs(agent, p):
    q = dict(p)
    eta = q.pop("xgb_eta", 0.05)
    q.setdefault("actor_eta", eta)
    q.setdefault("critic_eta", eta)
    q.pop("num_envs", None)
    q.pop("categorical_features", None)   # simple115v2 is continuous
    q["use_ppo_clip"] = agent == "terl_ppo"
    q.setdefault("n_estimators", TERL_K)
    return q


def build(agent, scenario, seed, total_steps, terl_params=None, device="auto"):
    import torch
    if device == "auto":
        device = "cuda" if (agent.endswith("_gbrl") and torch.cuda.is_available()) else "cpu"
    if agent in PAPER_FLAGS:
        args, kw = paper_args(agent, scenario, seed, device, total_steps)
        n_envs = int(args.num_envs)
        env = make_env(scenario, n_envs, seed)
        if args.wrapper == "normalize":
            from stable_baselines3.common.vec_env import VecNormalize
            wk = dict(args.wrapper_kwargs or {})
            wk["gamma"] = args.gamma
            env = VecNormalize(env, **wk)
        model = paper_algo(agent)(env=env, _init_setup_model=True, **kw)
        return model, kw, n_envs
    from algos.hybrid_xgb import Hybrid_XGB
    p = dict(terl_params or {})
    n_envs = int(p.get("num_envs", 16))
    env = make_env(scenario, n_envs, seed)
    kw = terl_kwargs(agent, p)
    return Hybrid_XGB(env, verbose=0, **kw), kw, n_envs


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

def evaluate(model, scenario, n_episodes, base_seed, n_envs=8):
    """Mean greedy scoring return (goal difference) over n_episodes."""
    from stable_baselines3.common.vec_env import VecNormalize
    train_env = model.get_env() if hasattr(model, "get_env") else None
    env = make_env(scenario, n_envs, base_seed)
    if isinstance(train_env, VecNormalize) and train_env.norm_obs:
        env = VecNormalize(env, training=False, norm_obs=True, norm_reward=False)
        env.obs_rms = train_env.obs_rms
    rets, cur = [], np.zeros(n_envs)
    obs = env.reset()
    try:
        while len(rets) < n_episodes:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, d, infos = env.step(np.asarray(act).reshape(n_envs))
            cur += [float(np.sum(i["score_reward"])) for i in infos]
            for i in np.flatnonzero(d):
                rets.append(float(cur[i]))
                cur[i] = 0.0
    finally:
        env.close()
    return float(np.mean(rets[:n_episodes]))


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def cmd_train(a):
    total = a.total_steps or BUDGET
    terl_params = None
    if a.agent.startswith("terl"):
        if a.params:
            terl_params = json.loads(a.params)
        else:
            path = Path(a.params_file or f"football_tune/best_{a.agent}.json")
            terl_params = json.loads(path.read_text())["params"]
    tag = f"{a.agent}_{a.env}_seed{a.seed}"
    out = Path(a.out)
    (out / "results").mkdir(parents=True, exist_ok=True)

    from utils.helpers import set_seed
    set_seed(a.seed)
    t_build = time.time()
    model, kw, n_envs = build(a.agent, a.env, a.seed, total, terl_params, a.device)
    print(f"{tag}: steps={total} envs={n_envs} (built in {time.time() - t_build:.0f} s)\n"
          f"  kwargs: {json.dumps(kw, default=str)}", flush=True)

    curve_path = out / "results" / f"curve_{tag}.csv"
    with curve_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["step", "eval_return", "wall_s"])
    curve, eval_s, t0 = [], [0.0], time.time()

    def on_stage(step, m):
        te = time.time()
        r = evaluate(m, a.env, a.n_eval_episodes, EVAL_SEED)
        eval_s[0] += time.time() - te
        curve.append(r)
        wall = time.time() - t0
        with curve_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([step, r, round(wall, 1)])
        print(f"  {step:>9d}  goal diff {r:6.3f}  [{wall / 60:6.1f} min, "
              f"{step / max(wall - eval_s[0], 1e-9):.0f} train steps/s]", flush=True)

    status, note = "completed", None
    try:
        train_staged(model, total, a.n_stages, on_stage)
    except Exception as exc:
        status, note = "failed", f"{type(exc).__name__}: {exc}"
        print(f"RUN FAILED after {len(curve)} stages: {note}", flush=True)
        if a.raise_errors:
            raise
    train_s = time.time() - t0

    final = None
    if status == "completed":
        final = evaluate(model, a.env, a.n_final_episodes, FINAL_SEED)
    result = {
        "agent": a.agent, "env": a.env, "seed": a.seed, "total_steps": total,
        "status": status, "status_detail": note, "curve": curve,
        "tail_return": float(np.mean(curve[-4:])) if curve else None,
        "final": final, "n_final_episodes": a.n_final_episodes,
        "train_wall_s": train_s, "train_wall_s_excl_eval": train_s - eval_s[0],
        "num_envs": n_envs, "kwargs": kw,
    }
    if a.agent.startswith("terl") and status == "completed":
        e = model.engine
        result["actor_trees"] = int(e._n_actor_trees())
        result["critic_trees"] = int(e.n_estimators)
    (out / "results" / f"final_{tag}.json").write_text(
        json.dumps(result, indent=2, default=str))
    print(f"{status}: tail {result['tail_return']}  final {final}  "
          f"train {train_s / 60:.1f} min", flush=True)
    return 0 if status == "completed" else 1


def sample_terl(trial):
    """TERL search space for football: the MiniGrid space (discrete softmax
    policy, ppo_lr a logit step), with K fixed at 200 as everywhere else."""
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
        "gamma": trial.suggest_categorical("gamma", [0.99, 0.995, 0.998]),
        "n_estimators": trial.suggest_categorical("n_estimators", [TERL_K]),
        "num_envs": 16,
    }


def cmd_tune(a):
    """Optuna search for TERL on TUNE_SCENARIO; workers share one SQLite study.

    Score = mean greedy goal difference over the whole curve (area under it),
    as on MiniGrid, so reaching a level sooner counts.
    """
    import optuna
    from utils.helpers import set_seed

    out = Path(a.tune_dir)
    out.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{out / f'tune_{a.agent}.db'}"
    # Workers race to create the SQLite schema and study; whichever loses
    # gets an OperationalError and simply retries, then loads the study.
    for attempt in range(10):
        try:
            study = optuna.create_study(
                study_name=f"football_{a.agent}", storage=storage,
                direction="maximize", load_if_exists=True,
                sampler=optuna.samplers.TPESampler(seed=a.seed * 1000 + a.worker,
                                                   n_startup_trials=8),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=6,
                                                   n_warmup_steps=a.n_stages // 2))
            break
        except Exception as exc:
            print(f"study creation attempt {attempt}: {type(exc).__name__}; retrying",
                  flush=True)
            time.sleep(5 + 5 * a.worker)
    else:
        raise SystemExit("could not open the study")

    def objective(trial):
        p = sample_terl(trial)
        set_seed(a.seed)
        model, _, _ = build(a.agent, TUNE_SCENARIO, a.seed, a.tune_steps, p)
        curve, t0 = [], time.time()

        def on_stage(step, m):
            curve.append(evaluate(m, TUNE_SCENARIO, a.n_eval_episodes, EVAL_SEED))
            trial.report(float(np.mean(curve)), len(curve))
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            train_staged(model, a.tune_steps, a.n_stages, on_stage)
        finally:
            # Shut the 16 engine subprocesses down before the next trial.
            # Hybrid_XGB keeps its VecEnv in .env (it has no get_env()).
            env = model.get_env() if hasattr(model, "get_env") else model.env
            env.close()
        trial.set_user_attr("curve", curve)
        trial.set_user_attr("wall_s", time.time() - t0)
        return float(np.mean(curve))

    from optuna.study import MaxTrialsCallback
    from optuna.trial import TrialState
    # Stops every worker once the STUDY holds n_trials finished trials.
    cap = MaxTrialsCallback(a.n_trials, states=(TrialState.COMPLETE,
                                                TrialState.PRUNED, TrialState.FAIL))
    if len([t for t in study.trials if t.state.is_finished()]) < a.n_trials:
        study.optimize(objective, n_trials=a.n_trials, callbacks=[cap],
                       catch=(Exception,))
    done = [t for t in study.trials if t.value is not None
            and t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise SystemExit("no completed trial in the study")
    best = max(done, key=lambda t: t.value)
    params = sample_terl(optuna.trial.FixedTrial(best.params))
    (out / f"best_{a.agent}.json").write_text(json.dumps(
        {"trial": best.number, "value": best.value,
         "curve": best.user_attrs.get("curve"), "params": params,
         "tune_scenario": TUNE_SCENARIO, "tune_steps": a.tune_steps,
         "n_complete": len(done)}, indent=2))
    print(f"best trial {best.number}: {best.value:.3f}  {params}")


def cmd_summary(a):
    rows = {}
    for f in sorted(Path(a.out, "results").glob("final_*.json")):
        r = json.loads(f.read_text())
        rows.setdefault((r["env"], r["agent"]), []).append(r)
    print(f"{'scenario':40s} {'agent':10s} {'n':>3s} {'final':>14s} {'min/run':>8s}")
    for (env, agent), rs in sorted(rows.items()):
        fin = [r["final"] for r in rs if r["final"] is not None]
        m = f"{np.mean(fin):.3f}+-{np.std(fin):.3f}" if fin else "-"
        t = np.mean([r["train_wall_s"] for r in rs]) / 60
        print(f"{env:40s} {agent:10s} {len(rs):3d} {m:>14s} {t:8.1f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--agent", required=True, choices=AGENTS)
    t.add_argument("--env", required=True, choices=SCENARIOS)
    t.add_argument("--seed", type=int, default=100)
    t.add_argument("--out", default="football_final")
    t.add_argument("--total_steps", type=int, default=None)
    t.add_argument("--n_stages", type=int, default=20)
    t.add_argument("--n_eval_episodes", type=int, default=20)
    t.add_argument("--n_final_episodes", type=int, default=100)
    t.add_argument("--device", default="auto")
    t.add_argument("--params", default=None, help="TERL parameters as JSON")
    t.add_argument("--params_file", default=None,
                   help="TERL best file whose 'params' to use "
                        "(default: football_tune/best_<agent>.json)")
    t.add_argument("--raise_errors", action="store_true")
    u = sub.add_parser("tune")
    u.add_argument("--agent", required=True, choices=["terl_ppo", "terl_a2c"])
    u.add_argument("--n_trials", type=int, default=24,
                   help="total for the study; workers stop when it is reached")
    u.add_argument("--tune_steps", type=int, default=1_000_000)
    u.add_argument("--n_stages", type=int, default=5)
    u.add_argument("--n_eval_episodes", type=int, default=16)
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--worker", type=int, default=0)
    u.add_argument("--tune_dir", default="football_tune")
    s = sub.add_parser("summary")
    s.add_argument("--out", default="football_final")
    a = ap.parse_args()
    if a.cmd == "train":
        raise SystemExit(cmd_train(a))
    if a.cmd == "tune":
        return cmd_tune(a)
    cmd_summary(a)


if __name__ == "__main__":
    main()
