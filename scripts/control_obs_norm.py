"""Control: does the benchmark's fixed observation scaling hold back neural nets?

Trains SB3's PPO and A2C with RL Baselines3 Zoo's published MuJoCo settings
(not tuned by us), changing one thing only:

  --obs_norm fixed     our benchmark's scaling: mean/std of random-policy data,
                       never updated (tune_continuous.FixedObsNorm)
  --obs_norm running   VecNormalize's running mean/std, as in the Zoo

Both arms use running reward normalisation in training, 1 environment, the same
seeds, and the benchmark's evaluation (deterministic episodes, raw returns,
reset seeds 10000.. for the curve and 20000.. for the final score).  In the
running arm the evaluation uses the statistics as they stand at that moment.

Zoo reference at 1M steps (v3 tasks, one trained agent each):
  HalfCheetah  PPO 5819  A2C 3041;   Walker2d  PPO 3479  A2C 582
With --final the results are written as run_continuous_final.py writes them
(agent name <algo>_nn, rank 1), so plot_continuous_final.py picks them up: the
NN-PPO final runs use the Zoo settings with running scaling, not our search.

Settings: rl-baselines3-zoo hyperparams/ppo.yml and a2c.yml, read 2026-12-14.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch.nn as nn
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import configure_logger
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from tune_continuous import build_train_env, evaluate, make_raw_env, obs_stats
from tune_ev_truck import train_staged
from utils.helpers import set_seed

ZOO = {
    ("ppo", "HalfCheetah-v4"): dict(
        batch_size=64, n_steps=512, gamma=0.98, learning_rate=2.0633e-05,
        ent_coef=0.000401762, clip_range=0.1, n_epochs=20, gae_lambda=0.92,
        max_grad_norm=0.8, vf_coef=0.58096,
        policy_kwargs=dict(log_std_init=-2, ortho_init=False,
                           activation_fn=nn.ReLU,
                           net_arch=dict(pi=[256, 256], vf=[256, 256]))),
    ("ppo", "Walker2d-v4"): dict(
        batch_size=32, n_steps=512, gamma=0.99, learning_rate=5.05041e-05,
        ent_coef=0.000585045, clip_range=0.1, n_epochs=20, gae_lambda=0.95,
        max_grad_norm=1, vf_coef=0.871923),
    # The Zoo runs A2C on MuJoCo with SB3's defaults.
    ("a2c", "HalfCheetah-v4"): {},
    ("a2c", "Walker2d-v4"): {},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=["ppo", "a2c"])
    ap.add_argument("--env", required=True, choices=["HalfCheetah-v4", "Walker2d-v4"])
    ap.add_argument("--obs_norm", required=True, choices=["fixed", "running"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--total_steps", type=int, default=1_000_000)
    ap.add_argument("--n_stages", type=int, default=20)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()

    kw = dict(ZOO[a.algo, a.env])
    gamma = kw.get("gamma", 0.99)
    set_seed(a.seed)
    if a.obs_norm == "fixed":
        fixed = obs_stats(a.env)
        env = build_train_env(a.env, 1, a.seed, fixed, gamma)
        stats = lambda: fixed
    else:
        venv = DummyVecEnv([lambda: Monitor(make_raw_env(a.env))])
        venv.seed(a.seed)
        env = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=gamma)
        # Same formula and +-10 clip as VecNormalize.normalize_obs.
        stats = lambda: (env.obs_rms.mean.copy(),
                         np.sqrt(env.obs_rms.var + env.epsilon))

    tag = (f"{a.algo}_nn_{a.env}_r1_seed{a.seed}" if a.final
           else f"{a.algo}_{a.env}_{a.obs_norm}_seed{a.seed}")
    out = Path(a.out_dir)
    for d in ("results", "models", "tb"):
        (out / d).mkdir(parents=True, exist_ok=True)
    model = {"ppo": PPO, "a2c": A2C}[a.algo]("MlpPolicy", env, seed=a.seed,
                                            device="cpu", **kw)
    model.set_logger(configure_logger(0, str(out / "tb" / tag), a.algo, True))

    curve, eval_s, t0 = [], [0.0], time.time()
    curve_path = out / "results" / f"curve_{tag}.csv"
    with curve_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(["step", "eval_return", "wall_s"])

    def on_stage(step, m):
        te = time.time()
        r = evaluate(m, a.env, stats(), 5)
        eval_s[0] += time.time() - te
        curve.append(r)
        with curve_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([step, r, round(time.time() - t0, 1)])
        print(f"  {step:>9d}  return {r:9.1f}  [{(time.time()-t0)/60:6.1f} min]", flush=True)
        return True

    train_staged(model, a.total_steps, a.n_stages, on_stage)
    train_s = time.time() - t0
    mean, sd = stats()
    res = dict(algo=a.algo, env=a.env, obs_norm=a.obs_norm, seed=a.seed,
               total_steps=a.total_steps,
               final_return=evaluate(model, a.env, (mean, sd), 20, base_seed=20_000),
               tail_return=float(np.mean(curve[-4:])), peak_return=max(curve),
               train_wall_s=train_s,
               obs_mean=mean.tolist(), obs_std=sd.tolist(),
               params={k: str(v) for k, v in kw.items()})
    if a.final:
        res.update(algo=f"{a.algo}_nn", rank=1, variant=None, status="completed",
                   settings="RL Baselines3 Zoo (published), not our search",
                   num_envs=1, device="cpu", final_eval_seed=20_000,
                   n_final_episodes=20,
                   # Runs share a node, so this is not a clean speed figure.
                   steps_per_s=a.total_steps / max(train_s - eval_s[0], 1e-9))
    model.save(out / "models" / tag)
    (out / "results" / f"final_{tag}.json").write_text(json.dumps(res, indent=2))
    print(f"completed: final {res['final_return']:.1f} tail {res['tail_return']:.1f}")


if __name__ == "__main__":
    main()
