"""Decision time and policy size of the continuous-control final agents.

    sbatch scripts/sbatch_cost_continuous.sh          (do not time on the login node)

Same method as the ev_truck cost table, whose code it calls: one CPU thread,
one deterministic action at a time through model.predict, 500 observations from
a random policy, the fastest of 5 passes (collect_ev_cost.py), and the
format-independent policy size of policy_size.py.  Every seed is measured.
Observation scaling is done beforehand and is not timed, for any agent.

As a check that the right policy is being timed, the first seed of each group
repeats its recorded 20-episode final evaluation on the timing device.

Writes <dir>/cost_runs.csv (one row per model) and <dir>/cost.csv (per agent).
"""
import os

THREADS = int(os.environ.setdefault("EV_LATENCY_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from collect_ev_cost import LABEL, ORDER, complexity, machine_is_busy, pin_threads

ENVS = ["HalfCheetah-v4", "Walker2d-v4"]


def raw_observations(env_name, n, seed=12345):
    from tune_continuous import make_raw_env
    env = make_raw_env(env_name)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    out = []
    while len(out) < n:
        out.append(np.asarray(obs, dtype=np.float64))
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    return np.stack(out)


def load(d, root):
    """(model, obs stats, device, kind) of one finished run."""
    if "obs_mean" in d:                       # control_obs_norm.py --final
        from stable_baselines3 import PPO
        tag = f"{d['algo']}_{d['env']}_r1_seed{d['seed']}"
        return (PPO.load(root / "models" / f"{tag}.zip", device="cpu"),
                (np.array(d["obs_mean"]), np.array(d["obs_std"])), "cpu", "sb3")
    from ev_models import load_into
    from tune_continuous import build_train_env
    from tune_ev_truck import _load_algos, algo_kwargs_for
    best = Path(d["tune_dir"]) / f"best_{d['algo']}_{d['env']}.json"
    on = json.loads(best.read_text())["obs_norm"]
    stats = (np.array(on["mean"]), np.array(on["std"]))
    cls = _load_algos()[d["algo"]]
    env = build_train_env(d["env"], d["num_envs"], d["seed"], stats,
                          float(d["params"].get("gamma", 0.99)))
    for dev in ("cpu", "cuda"):      # cuda only if GBRL cannot build it on CPU
        try:
            m = cls(env=env, **algo_kwargs_for(d["algo"], dict(d["params"]), d["seed"],
                                               dev, 0, cls=cls,
                                               total_steps=d["total_steps"]))
            break
        except MemoryError:
            print(f"  {d['algo']}: cannot be built on {dev}", flush=True)
    else:
        raise RuntimeError("cannot be built on cpu or cuda")
    load_into(m, d["model"], dev)
    kind = json.loads(Path(f"{d['model']}.model.json").read_text())["kind"]
    return m, stats, dev, kind


def measure(root, algo, env_name, n_obs, repeats):
    from policy_size import gbrl_policy_size, nn_policy_size, terl_policy_size
    from tune_continuous import OBS_CLIP, evaluate
    raw = raw_observations(env_name, n_obs)
    files = sorted((root / "results").glob(f"final_{algo}_{env_name}_r1_seed*.json"))
    for i, f in enumerate(files):
        d = json.loads(f.read_text())
        if d["status"] != "completed":
            continue
        model, (mean, std), dev, kind = load(d, root)
        pin_threads(model, kind, THREADS)
        obs = np.clip((raw - mean) / std, -OBS_CLIP, OBS_CLIP).astype(np.float32)
        model.predict(obs[:1], deterministic=True)
        ms = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            for o in obs:
                model.predict(o[None, :], deterministic=True)
            ms = min(ms, (time.perf_counter() - t0) / len(obs) * 1e3)
        size, units, _ = (terl_policy_size(model.engine) if kind == "terl" else
                          gbrl_policy_size(model) if kind == "gbrl" else
                          nn_policy_size(model))
        what, count = complexity(model, kind)
        row = dict(env=env_name, algo=algo, seed=d["seed"], device=dev, ms=ms,
                   policy_kib=size / 1024, params_or_leaves=units,
                   complexity_of=what, complexity=count,
                   recorded_return=d["final_return"], replayed_return=None)
        if i == 0:
            row["replayed_return"] = evaluate(model, env_name, (mean, std), 20,
                                              base_seed=d["final_eval_seed"])
        print("ROW " + json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n_obs", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--one", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    if a.one:
        return measure(root, *a.one, a.n_obs, a.repeats)

    busy, where = machine_is_busy()
    print(f"{THREADS} thread(s), on {where}", flush=True)
    if busy:
        raise SystemExit("machine too busy to time anything")
    rows, failed = [], []
    for e in ENVS:
        for algo in ORDER:
            if not list((root / "results").glob(f"final_{algo}_{e}_r1_seed*.json")):
                continue
            # A process of its own: GBRL can crash the interpreter.
            r = subprocess.run([sys.executable, __file__, "--dir", str(root), "--one",
                                algo, e, "--n_obs", str(a.n_obs), "--repeats",
                                str(a.repeats)], capture_output=True, text=True)
            got = [json.loads(l[4:]) for l in r.stdout.splitlines() if l.startswith("ROW ")]
            rows += got
            if r.returncode:
                failed.append((algo, e))
                print(f"FAILED {algo} {e} rc={r.returncode} after {len(got)} models\n"
                      + r.stderr[-1500:], flush=True)
            if got:
                ms = [x["ms"] for x in got]
                g = got[0]
                print(f"{e:15s} {LABEL[algo]:9s} n={len(got):<2d} {np.mean(ms):7.3f} ms "
                      f"[{min(ms):.3f}-{max(ms):.3f}] on {'/'.join(sorted({x['device'] for x in got}))}  "
                      f"{np.mean([x['policy_kib'] for x in got]):9.1f} KiB  "
                      f"{g['complexity_of']} {np.mean([x['complexity'] for x in got]):,.0f}  "
                      f"seed {g['seed']}: recorded {g['recorded_return']:.0f} "
                      f"replayed {g['replayed_return']:.0f}", flush=True)
    if not rows:
        raise SystemExit("nothing measured")
    out = []
    for e in ENVS:
        for algo in ORDER:
            g = [x for x in rows if x["env"] == e and x["algo"] == algo]
            if g:
                v = lambda k: np.array([x[k] for x in g], dtype=float)
                out.append(dict(env=e, algo=algo, n_seeds=len(g),
                                device="/".join(sorted({x["device"] for x in g})),
                                ms_mean=v("ms").mean(), ms_min=v("ms").min(),
                                ms_max=v("ms").max(),
                                policy_kib_mean=v("policy_kib").mean(),
                                policy_kib_min=v("policy_kib").min(),
                                policy_kib_max=v("policy_kib").max()))
    for name, data in (("cost_runs.csv", rows), ("cost.csv", out)):
        with (root / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"-> {root}/cost.csv, cost_runs.csv")
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
