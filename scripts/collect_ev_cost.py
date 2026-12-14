"""Q3: what each agent costs to train and to store (and optionally to run).

    python scripts/collect_ev_cost.py --log_dir final_runs_v5
    python scripts/collect_ev_cost.py --log_dir final_runs_v5 --latency

Two measurements come straight out of the final runs and need no GPU:

  training time   `train_wall_s` recorded by run_ev_truck_final.py, reported as
                  hours and as environment steps per second.
  model size      the bytes actually written to final_models/ for that run, read
                  from the <algo>_seed<S>.model.json manifest, so nothing is
                  missed (GBRL writes several files per model) and nothing
                  unrelated is counted.

`--latency` adds the measurement the paper's claim is really about: the cost of
*using* the policy.  Each saved model is rebuilt on the CPU and asked for one
deterministic action at a time, which is how a vehicle would call it.  The same
pass reports model complexity - boosting iterations for GBRL, trees for TERL,
parameters for the networks.

Two caveats the table must carry:

  * training time is only comparable within one device.  The runs put terl_* on
    the CPU and everything else on the GPU, so the device column is printed and
    mixed-device means are flagged rather than silently averaged.
  * latency is only meaningful on a quiet machine with a fixed thread count.
    Both libraries size a thread pool from the core count, and a one-row
    prediction cannot use 48 cores, so on a shared login node the pool setup - and
    other people's jobs - dominate the measurement and swamp the differences
    between agents.  This script therefore pins every agent to
    EV_LATENCY_THREADS threads (default 1, which is how a vehicle would run the
    policy), takes the fastest of several passes, and refuses to be quiet about a
    loaded machine.  Submit it with scripts/sbatch_ev_latency.sh rather than
    running it on the login node.
"""

from __future__ import annotations

import os

# Both OpenMP (XGBoost, GBRL) and the BLAS libraries size their thread pools when
# the library is loaded, so the choice has to be made before numpy or torch is
# imported - not in main().  1 thread is both the fastest option for single-row
# inference and the honest one for an embedded deployment.
LATENCY_THREADS = int(os.environ.get("EV_LATENCY_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(LATENCY_THREADS))

import argparse
import csv
import json
import math
import socket
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ORDER = ["a2c_nn", "a2c_gbrl", "ppo_nn", "ppo_gbrl",
         "awr_nn", "awr_gbrl", "terl_ppo", "terl_a2c"]
LABEL = {"a2c_nn": "NN-A2C", "a2c_gbrl": "GBRL-A2C",
         "ppo_nn": "NN-PPO", "ppo_gbrl": "GBRL-PPO",
         "awr_nn": "NN-AWR", "awr_gbrl": "GBRL-AWR",
         "terl_ppo": "TERL-PPO", "terl_a2c": "TERL-A2C"}

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086,
         30: 2.042}


def t975(df):
    if df <= 0:
        return float("nan")
    for k in sorted(_T975):
        if df <= k:
            return _T975[k]
    return 1.96


def stats(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)],
                    dtype=float)
    if xs.size == 0:
        return dict(n=0, mean=float("nan"), std=float("nan"), ci=float("nan"))
    std = float(xs.std(ddof=1)) if xs.size > 1 else float("nan")
    ci = (t975(xs.size - 1) * std / math.sqrt(xs.size)
          if xs.size > 1 else float("nan"))
    return dict(n=int(xs.size), mean=float(xs.mean()), std=std, ci=ci)


def model_bytes(models_dir: Path, algo: str, seed: int):
    """Bytes written for one saved model, from its own manifest."""
    manifest = models_dir / f"{algo}_seed{seed}.model.json"
    if not manifest.is_file():
        return None, None
    blob = json.loads(manifest.read_text())
    total = 0
    for name in blob.get("files", []):
        f = models_dir / Path(name).name
        if f.is_file():
            total += f.stat().st_size
        else:
            warnings.warn(f"{f} listed in the manifest but missing")
    return (total or None), blob.get("kind")


# --------------------------------------------------------------------------- #
# Optional: rebuild each saved model and time a single-action decision
# --------------------------------------------------------------------------- #

def complexity(model, kind):
    """A size measure in the agent's own terms: trees, or parameters."""
    try:
        if kind == "gbrl":
            return "boosting iters", float(model.policy.model.get_total_iterations())
        if kind == "terl":
            # K is the size of one ensemble, but a TERL agent holds several: one
            # actor booster per action dimension unless the tree structure is
            # shared, plus the critic.  Report what is actually stored, the way
            # GBRL's boosting iterations do, so the column compares like with
            # like; K alone understates a per-dimension actor threefold.
            eng = getattr(model, "engine", None)
            boosters = list(getattr(eng, "actor_models", None) or [])
            if getattr(eng, "critic_model", None) is not None:
                boosters.append(eng.critic_model)
            trees = 0
            for b in boosters:
                try:
                    trees += int(b.num_boosted_rounds())
                except Exception:
                    trees += int(getattr(eng, "n_estimators", 0) or 0)
            if trees:
                return "trees stored", float(trees)
            n = getattr(eng, "n_estimators", None)
            return "trees stored", float(n) if n is not None else float("nan")
        return "parameters", float(sum(p.numel() for p in model.policy.parameters()))
    except Exception as exc:                      # pragma: no cover
        warnings.warn(f"could not measure complexity: {exc}")
        return "-", float("nan")


def rebuild_saved(log_dir: Path, algo: str, seed: int, best_dirs=None):
    """Reconstruct a finished run's agent and load its saved weights.

    Returns (model, env, device, kind, run).  Used both by the latency
    measurement below and by scripts/profile_terl_latency.py, so the two always
    time the same object.
    """
    from tune_ev_truck import (algo_kwargs_for, build_env, env_count_for,
                               _load_algos)
    from run_ev_truck_final import (drop_unaccepted, load_best, rebuild_params)
    from ev_models import load_into

    res = log_dir / "final_results" / f"final_{algo}_seed{seed}.json"
    run = json.loads(res.read_text())
    env_kwargs = dict(run["env_kwargs"])

    # The agent has to be rebuilt exactly as it was trained, or the saved
    # weights will not load (a network of the wrong width, an ensemble of the
    # wrong K).  The run's own JSON records the parameters it used, so use
    # those rather than whatever the search directory holds now - a later
    # search would describe a different agent.
    if run.get("params"):
        p = dict(run["params"])
        n_envs = env_count_for(algo, int(run.get("num_envs", 8)))
    else:
        best_path = None
        for d in best_dirs or []:
            cand = Path(d) / f"best_{algo}_ev_truck.json"
            if cand.is_file():
                best_path = cand
                break
        if best_path is None:
            raise SystemExit(
                f"final_{algo}_seed{seed}.json records no 'params' (an older "
                f"run), and no best_{algo}_ev_truck.json was found in "
                f"{list(best_dirs or [])}; pass --best_dirs pointing at the "
                f"search THIS run used, not a later one.")
        warnings.warn(f"{algo}: no params in the run record; falling back to "
                      f"{best_path} - check it is the search this run used")
        best = load_best(best_path, algo)
        n_envs = env_count_for(algo, int(best.get("num_envs", 8)))
        p = rebuild_params(algo, best["params"], n_envs)
        n_envs = env_count_for(algo, int(p.pop("num_envs", n_envs)))

    cls = _load_algos()[algo]
    env = build_env(n_envs, int(seed), env_kwargs)
    # CPU first, so every agent is timed on the same hardware.  GBRL's CPU
    # backend cannot construct a greedy depth-6 ensemble at all, so such a
    # configuration is timed on the GPU instead and the device is reported.
    device = "cpu"
    for dev in ("cpu", "cuda"):
        kwargs = algo_kwargs_for(algo, dict(p), int(seed), dev, 0, cls=cls,
                                 total_steps=int(run.get("total_steps", 1_000_000)))
        kwargs = drop_unaccepted(kwargs, cls, algo)
        try:
            model = cls(env=env, **kwargs)
            device = dev
            break
        except MemoryError:
            warnings.warn(f"{algo}: this configuration cannot be built on the "
                          f"CPU (GBRL allocation failure); timing it on {dev if dev != 'cpu' else 'cuda'} instead")
    else:
        raise RuntimeError(f"{algo}: could not construct the agent on cpu or cuda")

    path = log_dir / "final_models" / f"{algo}_seed{seed}"
    kind = json.loads(Path(f"{path}.model.json").read_text())["kind"]
    load_into(model, path, device=device)
    return model, env, device, kind, run


def machine_is_busy():
    """(busy, one-line description) - is this machine fit to time anything on?

    The load average covers the whole machine, not this job's cgroup, so it has
    to be divided by the machine's core count.  Dividing by the cores allocated
    to the job calls every shared compute node busy: a 288-core node at load 10
    is idle, but against 16 allocated cores that reads as 0.65.  What the check
    is really for is catching a login node, where other people's processes are
    competing for the very cores being timed on.
    """
    try:
        allocated = len(os.sched_getaffinity(0))
    except AttributeError:                                  # pragma: no cover
        allocated = os.cpu_count() or 1
    machine = max(os.cpu_count() or allocated, allocated)
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):                       # pragma: no cover
        return False, (f"{socket.gethostname()}, {allocated} of {machine} "
                       f"cores, load unknown")
    per_core = load / max(machine, 1)
    return per_core > 0.5, (f"{socket.gethostname()}, {allocated} of {machine} "
                            f"cores, load {load:.1f} ({per_core:.2f} per "
                            f"machine core)")


def pin_threads(model, kind, n=LATENCY_THREADS):
    """Give every agent the same thread budget, whatever library it runs on."""
    try:
        import torch
        torch.set_num_threads(int(n))
    except Exception:
        pass
    if kind == "terl":
        eng = getattr(model, "engine", None)
        if eng is not None and hasattr(eng, "inference_nthread"):
            eng.inference_nthread = int(n)
            eng._predict_nthread_state = None
        elif eng is not None:                 # hybrid_xgb.py predating the fix
            for b in (list(getattr(eng, "actor_models", None) or [])
                      + ([eng.critic_model] if getattr(eng, "critic_model", None)
                         else [])):
                b.set_param({"nthread": int(n)})


def measure_latency(log_dir: Path, algo: str, seed: int, best_dirs, n_obs: int,
                    repeats: int = 3):
    """(ms per deterministic action, complexity label, complexity value).

    The fastest of `repeats` passes is kept.  A pass can only be slowed down by
    something outside the policy - another job on the node, a thread pool the
    single row cannot fill - so the minimum is the closest estimate of the cost
    of the policy itself, and it is far less sensitive to who else is on the
    machine than a mean would be.
    """
    from ev_models import probe_observations

    model, env, device, kind, run = rebuild_saved(log_dir, algo, seed, best_dirs)
    env_kwargs = dict(run["env_kwargs"])
    pin_threads(model, kind)

    obs = probe_observations(env_kwargs, n=n_obs)
    model.predict(obs[:1], deterministic=True)          # warm up
    ms = float("inf")
    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter()
        for o in obs:
            model.predict(o[None, :], deterministic=True)
        ms = min(ms, (time.perf_counter() - t0) / len(obs) * 1e3)
    label, value = complexity(model, kind)
    env.close()
    return ms, label, value, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", default=os.environ.get("GBRL_LOG_DIR", "."))
    ap.add_argument("--latency", action="store_true",
                    help="also rebuild each saved model on the CPU and time "
                         "one deterministic action (slow: a few minutes)")
    ap.add_argument("--latency_seed", type=int, default=None,
                    help="seed whose saved model is timed (default: the "
                         "lowest seed each agent has)")
    ap.add_argument("--latency_n", type=int, default=500,
                    help="observations timed per agent (default 500)")
    ap.add_argument("--latency_repeats", type=int, default=3,
                    help="passes per agent; the fastest is kept, so another job "
                         "on the node cannot inflate one agent (default 3)")
    ap.add_argument("--allow_busy", action="store_true",
                    help="measure latency even on a loaded machine (the numbers "
                         "are then not reportable)")
    ap.add_argument("--best_dirs", nargs="*", default=None,
                    help="only used for runs too old to record their own "
                         "params; normally the run's JSON is the source, so "
                         "the agent is always rebuilt as it was trained")
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    res_dir, models_dir = log_dir / "final_results", log_dir / "final_models"
    if not res_dir.is_dir():
        raise SystemExit(f"{res_dir} does not exist")
    best_dirs = args.best_dirs or [os.environ.get("GBRL_LOG_DIR", str(log_dir)),
                                   str(log_dir)]

    runs = defaultdict(list)
    for f in sorted(res_dir.glob("final_*_seed*.json")):
        r = json.loads(f.read_text())
        if r.get("status", "completed") != "completed":
            continue
        runs[r["algo"]].append(r)

    if not runs:
        raise SystemExit(f"no completed runs under {res_dir}")

    rows = []
    for algo in [a for a in ORDER if a in runs] + sorted(set(runs) - set(ORDER)):
        rs = sorted(runs[algo], key=lambda r: r["seed"])
        # Prefer the evaluation-free number when the run recorded it; older
        # runs only have the raw wall time, which includes the per-stage
        # year-round evaluations.
        def train_s(r):
            return r.get("train_wall_s_excl_eval") or r.get("train_wall_s")
        hours = stats([train_s(r) / 3600 for r in rs if train_s(r)])
        sps = stats([r["total_steps"] / train_s(r) for r in rs if train_s(r)])
        excl = sum(1 for r in rs if r.get("train_wall_s_excl_eval"))
        sizes, kinds = [], set()
        for r in rs:
            b, k = model_bytes(models_dir, algo, r["seed"])
            if b:
                sizes.append(b / 1024)                  # KiB
                kinds.add(k)
        size = stats(sizes)
        rows.append(dict(
            algo=algo, n_seeds=len(rs),
            device=" ".join(sorted({str(r.get("device", "?")) for r in rs})),
            steps=int(np.mean([r["total_steps"] for r in rs])),
            hours_mean=hours["mean"], hours_ci95=hours["ci"],
            steps_per_s=sps["mean"],
            size_kib_mean=size["mean"], size_kib_ci95=size["ci"],
            n_models=size["n"], kind=" ".join(sorted(k for k in kinds if k)),
            timing_excludes_eval=(excl == len(rs))))

    hdr = (f"{'agent':<10} {'n':>2} {'device':>6}  {'train (h)':>15}  "
           f"{'steps/s':>8}  {'model (KiB)':>17}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{LABEL.get(r['algo'], r['algo']):<10} {r['n_seeds']:>2} "
              f"{r['device']:>6}  {r['hours_mean']:7.2f} ± {r['hours_ci95']:5.2f}  "
              f"{r['steps_per_s']:8.0f}  "
              f"{r['size_kib_mean']:9.1f} ± {r['size_kib_ci95']:5.1f}")
    print("(± is the 95% t-interval over seeds; model size is every file the "
          "save manifest lists)")
    if not all(r["timing_excludes_eval"] for r in rows):
        mixed = [r["algo"] for r in rows if not r["timing_excludes_eval"]]
        print(f"WARNING: training time for {', '.join(mixed)} still includes "
              "the per-stage evaluations (runs from before that was recorded "
              "separately); rerun them or quote steps/s with that caveat.")

    devices = {d for r in rows for d in r["device"].split()}
    if len(devices) > 1:
        print(f"\nNOTE: runs used different devices ({sorted(devices)}). "
              "Training time and steps/s are comparable only within a device; "
              "model size and inference latency are not affected.")

    if args.latency:
        busy, where = machine_is_busy()
        print(f"\nrebuilding saved models on CPU and timing one action each, "
              f"{LATENCY_THREADS} thread(s) each")
        print(f"  on {where}")
        if busy and not args.allow_busy:
            print("  REFUSING to time anything here: on a machine this loaded "
                  "the measurement says\n  more about the other jobs than about "
                  "the policies.  Submit\n  scripts/sbatch_ev_latency.sh for a "
                  "node of your own, or pass --allow_busy to\n  measure anyway "
                  "and not report the numbers.")
            args.latency = False

    if args.latency:
        for r in rows:
            algo = r["algo"]
            seed = (args.latency_seed if args.latency_seed is not None
                    else min(x["seed"] for x in runs[algo]))
            try:
                ms, label, value, lat_dev = measure_latency(
                    log_dir, algo, int(seed), best_dirs, args.latency_n,
                    repeats=args.latency_repeats)
            except Exception as exc:
                print(f"  {LABEL.get(algo, algo):<10} failed: "
                      f"{type(exc).__name__}: {exc}")
                continue
            r["latency_ms"] = ms
            r["latency_device"] = lat_dev
            r["complexity"] = value
            r["complexity_of"] = label
            print(f"  {LABEL.get(algo, algo):<10} seed {seed}  "
                  f"{ms:7.3f} ms/action on {lat_dev:4s}  {label}: {value:,.0f}")

    out_csv = log_dir / "final_cost.csv"
    with out_csv.open("w", newline="") as fh:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    has_lat = any("latency_ms" in r for r in rows)
    cols = "lccc" + ("c" if has_lat else "")
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule",
             "Agent & Device & Training (h) & Model (KiB)"
             + (r" & Inference (ms) \\" if has_lat else r" \\"), r"\midrule"]
    for r in rows:
        line = (f"{LABEL.get(r['algo'], r['algo'])} & {r['device']} & "
                f"${r['hours_mean']:.2f} \\pm {r['hours_ci95']:.2f}$ & "
                f"${r['size_kib_mean']:.0f}$")
        if has_lat:
            line += (f" & ${r['latency_ms']:.2f}$" if "latency_ms" in r
                     else " & --")
        lines.append(line + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out_tex = log_dir / "final_cost.tex"
    out_tex.write_text("\n".join(lines) + "\n")
    print(f"\n-> {out_csv}\n-> {out_tex}")


if __name__ == "__main__":
    main()