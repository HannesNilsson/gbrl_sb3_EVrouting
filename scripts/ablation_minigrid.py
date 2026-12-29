"""TERL component ablation on MiniGrid (the EV-truck and HalfCheetah ablation is
scripts/ablation_components.py; same arms, same meaning):

  rebuild_only     actor leaves frozen between rebuilds (actor_micro=False)
  rebuild_only_f4  the same with 4x as many rebuilds (awr_update_freq / 4)
  leaf_only        one AWR build, then leaf refits only (max_rebuilds=1)

Every arm starts from the tuned MiniGrid settings (minigrid_tune/best_<agent>.json)
and the budget, seeds and evaluation of the finals (minigrid_final/), which are
the full method.  SpuriousFetch is left out (it is a transfer test).

    python scripts/ablation_minigrid.py list
    python scripts/ablation_minigrid.py run --task 3     # one (map, agent, arm), 10 seeds
    python scripts/ablation_minigrid.py summary

Outputs: minigrid_ablation/results/final_<agent>_<map>_seed<S>_<arm>.json,
minigrid_ablation/summary.csv.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "minigrid_ablation"
FULL = ROOT / "minigrid_final" / "results"
TUNE = ROOT / "minigrid_tune"
SHORT = ["MiniGrid-Empty-Random-5x5-v0", "MiniGrid-DoorKey-5x5-v0", "MiniGrid-GoToDoor-5x5-v0",
         "MiniGrid-KeyCorridorS3R1-v0", "MiniGrid-RedBlueDoors-6x6-v0", "MiniGrid-Unlock-v0"]
LONG = ["MiniGrid-Fetch-5x5-N2-v0", "MiniGrid-FourRooms-v0", "MiniGrid-PutNear-6x6-N2-v0"]
MAPS = SHORT + LONG
AGENTS = ["terl_ppo", "terl_a2c"]
ARMS = ["rebuild_only", "rebuild_only_f4", "leaf_only"]
SEEDS = list(range(100, 110))


def tasks():
    """Short maps first (ids 0-35), then long maps (36-53)."""
    return [(m, a, arm) for m in MAPS for a in AGENTS for arm in ARMS]


def override(agent, arm):
    p = json.loads((TUNE / f"best_{agent}.json").read_text())["params"]
    return {"rebuild_only": {"actor_micro": False},
            "rebuild_only_f4": {"actor_micro": False,
                                "awr_update_freq": max(1, int(p["awr_update_freq"]) // 4)},
            "leaf_only": {"max_rebuilds": 1}}[arm]


def run(a):
    m, agent, arm = tasks()[a.task]
    seeds = SEEDS if a.seeds is None else [int(s) for s in a.seeds.split(",")]
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    ov = json.dumps(override(agent, arm))
    print(f"task={a.task} map={m} agent={agent} arm={arm} override={ov} seeds={seeds}", flush=True)
    procs = []
    for s in seeds:
        log = open(logs / f"{agent}_{m}_seed{s}_{arm}.log", "w")
        cmd = [sys.executable, "scripts/minigrid_bench.py", "train", "--agent", agent,
               "--env", m, "--seed", str(s), "--override", ov, "--variant", arm,
               "--tune_dir", str(TUNE), "--out", str(OUT)]
        procs.append((s, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)))
    rc = 0
    for s, p in procs:
        if p.wait() != 0:
            print(f"seed {s} FAILED", flush=True)
            rc = 1
    sys.exit(rc)


def load(agent, m, arm):
    pat = (f"final_{agent}_{m}_seed*.json" if arm == "full"
           else f"final_{agent}_{m}_seed*_{arm}.json")
    d = {}
    for f in (FULL if arm == "full" else OUT / "results").glob(pat):
        r = json.loads(f.read_text())
        if (arm == "full") == (r.get("variant") is None) and r["status"] == "completed":
            d[r["seed"]] = r["final"]["final"]
    return d


def summary(a):
    from scipy import stats
    rows = []
    for agent in AGENTS:
        full = {m: load(agent, m, "full") for m in MAPS}
        for arm in ARMS:
            per_seed = {s: [] for s in SEEDS}   # difference to full, per map
            for m in MAPS:
                x = load(agent, m, arm)
                common = sorted(set(x) & set(full[m]))
                if not common:
                    continue
                f = np.array([full[m][s] for s in common])
                v = np.array([x[s] for s in common])
                p = stats.ttest_rel(f, v).pvalue if len(common) > 1 and np.any(f != v) else float("nan")
                rows.append(dict(map=m, agent=agent, arm=arm, n=len(common), full=f.mean(),
                                 arm_mean=v.mean(), diff=(v - f).mean(), p_vs_full=p))
                if len(common) == len(SEEDS):
                    for s in common:
                        per_seed[s].append(x[s] - full[m][s])
            k = {len(v) for v in per_seed.values()}
            if k and min(k) > 0 and len(k) == 1:
                d = np.array([np.mean(v) for v in per_seed.values()])
                rows.append(dict(map=f"mean over {k.pop()} maps", agent=agent, arm=arm, n=len(d),
                                 full=float("nan"), arm_mean=float("nan"), diff=d.mean(),
                                 p_vs_full=stats.ttest_1samp(d, 0).pvalue))
    for r in rows:
        print(f"{r['agent']:9s} {r['arm']:16s} {r['map']:32s} n={r['n']:2d} "
              f"full {r['full']:.3f} arm {r['arm_mean']:.3f} diff {r['diff']:+.3f} p={r['p_vs_full']:.3g}")
    if rows:
        with (OUT / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"-> {OUT / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "summary"])
    ap.add_argument("--task", type=int)
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    if a.cmd == "list":
        for i, (m, ag, arm) in enumerate(tasks()):
            print(i, m, ag, arm, json.dumps(override(ag, arm)))
    elif a.cmd == "run":
        run(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
