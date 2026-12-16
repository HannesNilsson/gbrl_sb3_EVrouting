"""Robustness of the trained final agents under shifted conditions.

    python scripts/robustness_eval.py mujoco --algo terl_ppo --env Walker2d-v4
    python scripts/robustness_eval.py ev --algo terl_ppo
    python scripts/robustness_eval.py summary

No training: every saved final model is evaluated, deterministically, under
each condition below on the same episodes for every agent (common random
numbers).  Settings are changed after the environment is built, so each
agent's observation scaling stays as it was in training and shifted values
reach the policy as out-of-range inputs.

MuJoCo (final_cont_v1, 20 episodes per condition, reset seeds 30000..):
  mass x s       every body's mass scaled
  friction x s   sliding friction of every geom scaled
  obs noise s    Gaussian noise on the raw observation, s times the feature's
                 standard deviation under a random policy (the same for all
                 agents, whatever scaling they use)
ev_truck (final_runs_v8, the year-round evaluation, 10 episodes per month):
  price x s      every station's base electricity price scaled
  temp +d        ambient temperature shifted by d degrees C
  load 45-60t    payload drawn from 45-60 t (training: 10-45 t)
  SoH s          episodes start at state of health s, below the 0.70 at which
                 training replaces the pack (replacement threshold set to 0.4)
  obs noise s    Gaussian noise of std s on the scaled observation (about [-1, 1])

--set noise runs the extended sensor-noise test (MUJOCO_NOISE, EV_NOISE).

Writes <out>/<suite>/<algo>_<env>_seed<S>.json with per-episode returns.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import gymnasium as gym

MUJOCO = ([("nominal", None, None)]
          + [(f"mass x{s}", "mass", s) for s in (0.5, 0.75, 1.25, 1.5)]
          + [(f"friction x{s}", "friction", s) for s in (0.5, 0.75, 1.25, 1.5)]
          + [(f"obs noise {s}", "noise", s) for s in (0.05, 0.1, 0.2)])
EV = ([("nominal", None, None)]
      + [(f"price x{s}", "price", s) for s in (0.5, 1.5, 2.0)]
      + [(f"temp {d:+d}C", "temp", d) for d in (-10, 10)]
      + [("load 45-60t", "load", (45.0, 60.0))]
      + [(f"SoH {s}", "soh", s) for s in (0.6, 0.5)]
      + [(f"obs noise {s}", "noise", s) for s in (0.1, 0.2)])
# --set noise: more levels, and calibration error (a constant offset per
# episode and feature, drawn with the given standard deviation) besides white
# noise.  Same units as above.
MUJOCO_NOISE = ([("nominal", None, None)]
                + [(f"obs noise {s}", "noise", s) for s in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)]
                + [(f"obs bias {s}", "bias", s) for s in (0.1, 0.2, 0.5)])
EV_NOISE = ([("nominal", None, None)]
            + [(f"obs noise {s}", "noise", s) for s in (0.05, 0.1, 0.2, 0.3, 0.5)]
            + [(f"obs bias {s}", "bias", s) for s in (0.1, 0.2, 0.5)])
N_EP, SEED0 = 20, 30_000


class NoisyObs(gym.ObservationWrapper):
    def __init__(self, env, sd, seed):
        super().__init__(env)
        self.sd, self.rng = np.asarray(sd, dtype=np.float64), np.random.default_rng(seed)

    def observation(self, obs):
        o = np.asarray(obs, dtype=np.float64)
        return (o + self.rng.normal(size=o.shape) * self.sd).astype(np.asarray(obs).dtype)


class BiasedObs(NoisyObs):
    """A constant offset per feature, drawn anew at every reset."""

    def reset(self, **kw):
        self.offset = self.rng.normal(size=self.sd.shape if self.sd.ndim else
                                      self.observation_space.shape) * self.sd
        return super().reset(**kw)

    def observation(self, obs):
        o = np.asarray(obs, dtype=np.float64)
        return (o + self.offset).astype(np.asarray(obs).dtype)


def mujoco_eval(model, env_name, stats, kind, value, raw_std):
    from stable_baselines3.common.vec_env import DummyVecEnv
    from tune_continuous import FixedObsNorm, make_raw_env

    def thunk(i):
        def f():
            env = make_raw_env(env_name)
            m = env.unwrapped.model
            if kind == "mass":
                m.body_mass[:] = m.body_mass * value
            elif kind == "friction":
                m.geom_friction[:, 0] = m.geom_friction[:, 0] * value
            elif kind == "noise":
                env = NoisyObs(env, value * raw_std, SEED0 + i)
            elif kind == "bias":
                env = BiasedObs(env, value * raw_std, SEED0 + i)
            return FixedObsNorm(env, *stats)
        return f

    venv = DummyVecEnv([thunk(i) for i in range(N_EP)])
    venv.seed(SEED0)
    obs = venv.reset()
    ret, done = np.zeros(N_EP), np.zeros(N_EP, dtype=bool)
    while not done.all():
        out = model.predict(obs, deterministic=True)
        action = out[0] if isinstance(out, tuple) else out
        obs, r, d, _ = venv.step(action)
        ret += np.where(done, 0.0, r)
        done |= d
    venv.close()
    return ret.tolist()


def run_mujoco(a):
    from cost_continuous import load
    from tune_continuous import obs_stats
    root = Path(a.root) if a.root else ROOT / "final_cont_v1"
    out = Path(a.out) / ("mujoco" + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    raw_std = obs_stats(a.env)[1]
    which = f"r1_{a.variant}" if a.variant else "r1"
    files = sorted((root / "results").glob(f"final_{a.algo}_{a.env}_{which}_seed*.json"))
    if not files:
        raise SystemExit(f"no final_{a.algo}_{a.env}_{which}_seed*.json in {root}/results")
    for f in files[:a.max_seeds]:
        d = json.loads(f.read_text())
        dst = out / f"{a.algo}_{a.env}_seed{d['seed']}.json"
        if dst.is_file():
            continue
        t0 = time.time()
        model, stats, dev, _ = load(d, root)
        res = {name: mujoco_eval(model, a.env, stats, kind, v, raw_std)
               for name, kind, v in (MUJOCO_NOISE if a.set == "noise" else MUJOCO)}
        dst.write_text(json.dumps(dict(algo=a.algo, env=a.env, seed=d["seed"], device=dev,
                                       variant=a.variant, source=str(f),
                                       recorded_final=d["final_return"], returns=res)))
        print(f"{a.algo} {a.env} seed {d['seed']}: nominal {np.mean(res['nominal']):.0f}  "
              + "  ".join(f"{k} {np.mean(v):.0f}" for k, v in res.items() if k != "nominal")
              + f"  [{time.time() - t0:.0f}s]", flush=True)


def ev_hook(kind, value):
    def hook(env):
        b = env.unwrapped
        if kind == "price":
            b.node_base_prices = b.node_base_prices * value
        elif kind == "temp":
            # Recorded or synthetic, every temperature goes through this method.
            orig = b._ambient_temp
            b._ambient_temp = lambda hour: orig(hour) + value
        elif kind == "load":
            b.load_weight_range_t = tuple(value)
        elif kind == "soh":
            b.eol_capacity_fraction = 0.4
        elif kind == "noise":
            env = NoisyObs(env, value, SEED0)
        elif kind == "bias":
            env = BiasedObs(env, np.full(b.observation_space.shape, value), SEED0)
        return env
    return hook


def run_ev(a):
    from collect_ev_cost import rebuild_saved
    from ev_year_eval import evaluate_year_round
    root = Path(a.root) if a.root else ROOT / "final_runs_v8"
    out = Path(a.out) / ("ev" + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((root / "final_results").glob(f"final_{a.algo}_seed*.json"))[:a.max_seeds]
    for f in files:
        d = json.loads(f.read_text())
        dst = out / f"{a.algo}_ev_truck_seed{d['seed']}.json"
        if dst.is_file():
            continue
        t0 = time.time()
        model, env, dev, _, run = rebuild_saved(root, a.algo, d["seed"])
        env.close()
        res = {}
        for name, kind, v in (EV_NOISE if a.set == "noise" else EV):
            rows = evaluate_year_round(model, run["env_kwargs"], a.ev_episodes_per_month,
                                       soh_levels=(v,) if kind == "soh" else None,
                                       env_hook=ev_hook(kind, v))
            res[name] = [r["profit_eur"] for r in rows]
            res[name + " |completed"] = float(np.mean([r["completed"] for r in rows]))
        dst.write_text(json.dumps(dict(algo=a.algo, env="ev_truck", seed=d["seed"], device=dev,
                                       recorded_final=d.get("final_profit_eur"), returns=res)))
        print(f"{a.algo} seed {d['seed']}: recorded {d.get('final_profit_eur')} "
              + "  ".join(f"{k} {np.mean(v):.1f}" for k, v in res.items() if "|" not in k)
              + f"  [{time.time() - t0:.0f}s]", flush=True)


def summary(a):
    import csv
    from collect_ev_cost import LABEL, ORDER
    rows = []
    for suite in ("mujoco" + a.tag, "ev" + a.tag):
        runs = {}
        for f in sorted((Path(a.out) / suite).glob("*.json")):
            d = json.loads(f.read_text())
            runs.setdefault((d["env"], d["algo"]), []).append(d)
        for (env, algo), D in sorted(runs.items(), key=lambda k: (k[0][0], ORDER.index(k[0][1]))):
            nom = np.array([np.mean(d["returns"]["nominal"]) for d in D])
            for cond in (k for k in D[0]["returns"] if "|" not in k):
                v = np.array([np.mean(d["returns"][cond]) for d in D])
                rows.append(dict(env=env, algo=algo, condition=cond, n_seeds=len(D),
                                 mean=v.mean(), std=v.std(ddof=1) if len(D) > 1 else float("nan"),
                                 relative=v.mean() / nom.mean() if nom.mean() > 0 else float("nan")))
    out = Path(a.out) / f"robustness{a.tag}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for env in dict.fromkeys(r["env"] for r in rows):
        sub = [r for r in rows if r["env"] == env]
        agents = list(dict.fromkeys(r["algo"] for r in sub))
        conds = list(dict.fromkeys(r["condition"] for r in sub))
        print(f"\n{env}: mean over seeds (fraction of the agent's own nominal)")
        print(f"{'condition':15s}" + "".join(f"{LABEL[x]:>17s}" for x in agents))
        for c in conds:
            line = f"{c:15s}"
            for x in agents:
                r = next((r for r in sub if r["algo"] == x and r["condition"] == c), None)
                line += f"{r['mean']:9.0f} ({r['relative']:4.2f})" if r else f"{'-':>17s}"
            print(line)
    print(f"\n-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=["mujoco", "ev", "summary"])
    ap.add_argument("--algo")
    ap.add_argument("--env")
    ap.add_argument("--out", default=str(ROOT / "robustness"))
    ap.add_argument("--max_seeds", type=int, default=None)
    ap.add_argument("--ev_episodes_per_month", type=int, default=10)
    ap.add_argument("--set", choices=["shifts", "noise"], default="shifts",
                    help="noise: the extended sensor-noise test, written to "
                         "<out>/mujoco_noise and <out>/ev_noise")
    ap.add_argument("--root", default=None,
                    help="folder of the final runs (default final_cont_v1 for "
                         "mujoco, final_runs_v8 for ev)")
    ap.add_argument("--variant", default=None,
                    help="mujoco: evaluate the runs of this run_continuous_final.py "
                         "--variant; give it its own --out")
    a = ap.parse_args()
    a.tag = "_noise" if a.set == "noise" else ""
    {"mujoco": run_mujoco, "ev": run_ev, "summary": summary}[a.suite](a)


if __name__ == "__main__":
    main()
