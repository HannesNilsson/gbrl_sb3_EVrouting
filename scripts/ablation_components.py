"""Component ablation of TERL: which part does the work?

Reviewer question: how does TERL compare with periodic AWR rebuilding without
leaf updates, and with leaf updates without rebuilding, under comparable
budgets - and what does replay recency do?  Every arm starts from the tuned
configuration of the full method and changes one thing (same steps, seeds and
evaluation as the finals):

  rebuild_only     actor leaves frozen between rebuilds (actor_micro=False);
                   the critic keeps its leaf refits so AWR has fresh advantages
  rebuild_only_f4  the same with 4x as many rebuilds (awr_update_freq / 4), so
                   it gets about as many policy changes as the full method
  leaf_only        one AWR build, then leaf refits only (max_rebuilds=1)
  buffer_x0.25     AWR replay buffer a quarter of the tuned size (more recent)
  buffer_x4        AWR replay buffer four times the tuned size (older data)

The full method is the existing finals: final_runs_v9 (ev_truck) and
final_cont_v1 (HalfCheetah-v4).

    python scripts/ablation_components.py list
    python scripts/ablation_components.py run --task 3      # one (env, agent, arm), 10 seeds
    python scripts/ablation_components.py summary

Outputs under ablation_components/<env>/<arm>/ (ev_truck: one run_ev_truck_final
log_dir per arm; MuJoCo: run_continuous_final out_dir, tag ..._r1_<arm>_seed<S>).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "ablation_components"
ENVS = ["ev_truck", "HalfCheetah-v4"]
AGENTS = ["terl_ppo", "terl_a2c"]
ARMS = ["rebuild_only", "rebuild_only_f4", "leaf_only", "buffer_x0.25", "buffer_x4"]
SEEDS = list(range(100, 110))
EV_CONFIGS = ROOT / "final_runs_v9" / "configs"
MJ_TUNE = ROOT / "tuning_cont_1m"
MJ_FINALS = ROOT / "final_cont_v1"


def tasks():
    return [(e, a, arm) for e in ENVS for a in AGENTS for arm in ARMS]


def tuned(env, agent):
    if env == "ev_truck":
        return json.loads((EV_CONFIGS / f"best_{agent}_ev_truck.json").read_text())["params"]
    return json.loads((MJ_FINALS / "results" /
                       f"final_{agent}_{env}_r1_seed100.json").read_text())["params"]


def override(env, agent, arm):
    p = tuned(env, agent)
    freq, buf = int(p["awr_update_freq"]), int(p["awr_buffer_size"])
    return {
        "rebuild_only": {"actor_micro": False},
        "rebuild_only_f4": {"actor_micro": False, "awr_update_freq": max(1, freq // 4)},
        "leaf_only": {"max_rebuilds": 1},
        "buffer_x0.25": {"awr_buffer_size": max(1000, buf // 4)},
        "buffer_x4": {"awr_buffer_size": buf * 4},
    }[arm]


def command(env, agent, arm, seed):
    ov = json.dumps(override(env, agent, arm))
    out = OUT / env / arm
    if env == "ev_truck":
        return [sys.executable, "scripts/run_ev_truck_final.py", "--algo", agent,
                "--seed", str(seed), "--best_dir", str(EV_CONFIGS),
                "--log_dir", str(out), "--override", ov]
    return [sys.executable, "scripts/run_continuous_final.py", "--algo", agent,
            "--env", env, "--seed", str(seed), "--rank", "1",
            "--tune_dir", str(MJ_TUNE), "--out_dir", str(out),
            "--override", ov, "--variant", arm.replace(".", "")]


def result_files(env, agent, arm):
    if arm == "full":
        if env == "ev_truck":
            return sorted((ROOT / "final_runs_v9" / "final_results").glob(f"final_{agent}_seed*.json"))
        return sorted((MJ_FINALS / "results").glob(f"final_{agent}_{env}_r1_seed*.json"))
    out = OUT / env / arm
    if env == "ev_truck":
        return sorted((out / "final_results").glob(f"final_{agent}_seed*.json"))
    return sorted((out / "results").glob(f"final_{agent}_{env}_r1_{arm.replace('.', '')}_seed*.json"))


def score(d, env):
    if env == "ev_truck":
        return d.get("final_profit_eur"), d.get("final_completion_rate")
    return d.get("final_return"), None


def run(a):
    env, agent, arm = tasks()[a.task]
    seeds = SEEDS if a.seeds is None else [int(s) for s in a.seeds.split(",")]
    logs = OUT / env / arm / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(f"task={a.task} env={env} agent={agent} arm={arm} "
          f"override={json.dumps(override(env, agent, arm))} seeds={seeds}", flush=True)
    procs = []
    for s in seeds:
        log = open(logs / f"{agent}_seed{s}.log", "w")
        procs.append((s, subprocess.Popen(command(env, agent, arm, s), cwd=ROOT,
                                          stdout=log, stderr=subprocess.STDOUT)))
    rc = 0
    for s, p in procs:
        if p.wait() != 0:
            print(f"seed {s} FAILED (see {logs}/{agent}_seed{s}.log)", flush=True)
            rc = 1
    sys.exit(rc)


def summary(a):
    from scipy import stats
    rows = []
    for env in ENVS:
        print(f"\n{env}: final score, mean +- std over seeds (paired t-test vs full, same seeds)")
        for agent in AGENTS:
            full = {json.loads(f.read_text())["seed"]: score(json.loads(f.read_text()), env)[0]
                    for f in result_files(env, agent, "full")}
            for arm in ["full"] + ARMS:
                D = [json.loads(f.read_text()) for f in result_files(env, agent, arm)]
                D = [d for d in D if d.get("status", "completed") == "completed"]
                if not D:
                    print(f"  {agent:9s} {arm:16s}  (no results)")
                    continue
                v = np.array([score(d, env)[0] for d in D], dtype=float)
                comp = [score(d, env)[1] for d in D]
                pair = [(full[d["seed"]], score(d, env)[0]) for d in D if d["seed"] in full]
                p = (stats.ttest_rel([x for x, _ in pair], [y for _, y in pair]).pvalue
                     if arm != "full" and len(pair) > 1 else float("nan"))
                row = dict(env=env, agent=agent, arm=arm, n=len(v), mean=v.mean(),
                           std=v.std(ddof=1) if len(v) > 1 else float("nan"), p_vs_full=p,
                           completion=np.mean(comp) if comp[0] is not None else float("nan"))
                rows.append(row)
                print(f"  {agent:9s} {arm:16s} n={len(v):2d}  {row['mean']:8.1f} +- {row['std']:6.1f}"
                      + (f"  completion {row['completion']:.3f}" if comp[0] is not None else "")
                      + (f"  p={p:.3g}" if arm != "full" else ""))
    if rows:
        import csv
        with (OUT / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n-> {OUT / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "summary"])
    ap.add_argument("--task", type=int)
    ap.add_argument("--seeds", default=None, help="comma-separated (default 100-109)")
    a = ap.parse_args()
    if a.cmd == "list":
        for i, (e, ag, arm) in enumerate(tasks()):
            print(i, e, ag, arm, json.dumps(override(e, ag, arm)))
    elif a.cmd == "run":
        run(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
