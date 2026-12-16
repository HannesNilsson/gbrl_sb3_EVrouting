"""Battery-lifetime evaluation on ev_truck: consecutive missions on one pack.

Reviewer request: battery-health trajectories and cumulative profit across
missions.  Each saved final agent drives mission after mission on a new pack,
with battery ageing persisting and the calendar clock running on between
missions, until the pack reaches the replacement threshold (state of health
below 70%) or MAX_MISSIONS.  Three lifetimes per model, starting on 1 January,
1 May and 1 September of different record years; the mission seeds are the
same for every agent (common random numbers).

Recorded per mission: state of health at the start, profit (EUR, the
evaluation's accounting: revenue - electricity - driver - battery wear;
failures earn no revenue for the failed leg), completion, clock.

    python scripts/ev_lifetime.py run --algo terl_ppo [--root final_runs_v9]
    python scripts/ev_lifetime.py run --algo rule_ga        # ev_baselines policies
    python scripts/ev_lifetime.py summary                   # table + figure

Outputs: ev_lifetime/<algo>_seed<S>.json, ev_lifetime/summary.csv,
ev_lifetime/lifetime.{png,pdf}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from env.EVCorridorEnv import make_nn_env          # noqa: E402

OUT = ROOT / "ev_lifetime"
MAX_MISSIONS = 1000
HOURS_PER_YEAR = 8766.0
STARTS = [(1, 0.0), (3, 120.0), (5, 243.0)]        # (record year, day of year)
LIFE_SEED_BASE = 700_000                           # disjoint from training/eval
AGENTS = ["a2c_nn", "a2c_gbrl", "ppo_nn", "ppo_gbrl", "awr_nn", "awr_gbrl",
          "terl_ppo", "terl_a2c"]
BASELINES = ["rule", "rule_ga"]


def profit_of(info):
    return (float(info.get("revenue", 0.0)) - float(info.get("electricity_cost", 0.0))
            - float(info.get("driver_cost", 0.0)) - float(info.get("battery_cost", 0.0)))


def lifetime(model, env, start_hour, life):
    b = env.unwrapped
    b.global_hour = start_hour
    b.Q_t = b.Q_nom
    b.battery_replacements = 0
    rows = []
    for k in range(MAX_MISSIONS):
        soh0 = b.Q_t / b.Q_nom
        obs, _ = env.reset(seed=LIFE_SEED_BASE + 10_000 * life + k)
        if b.battery_replacements:            # reset replaced the pack: life over
            break
        t0, profit, done, first, state = b.global_hour, 0.0, False, True, None
        while not done:
            out = model.predict(obs[None], state=state, episode_start=np.array([first]),
                                deterministic=True)
            action, state = out if isinstance(out, tuple) else (out, None)
            obs, _, term, trunc, info = env.step(np.asarray(action).reshape(-1))
            profit += profit_of(info)
            done, first = term or trunc, False
        rows.append(dict(soh=soh0, profit=profit,
                         completed=bool(info.get("mission_complete", False)),
                         hours=b.global_hour - t0, day=(t0 / 24.0) % 365.25))
    return rows


def run(a):
    OUT.mkdir(exist_ok=True)
    if a.algo in BASELINES:
        from ev_baselines import DEFAULT, RulePolicy, env_kwargs
        th = (DEFAULT if a.algo == "rule" else
              json.loads((ROOT / "ev_baselines" / "rule_ga_params.json").read_text())["params"])
        jobs = [(0, RulePolicy(th), env_kwargs(), None)]
    else:
        from collect_ev_cost import rebuild_saved
        root = ROOT / a.root
        jobs = []
        for f in sorted((root / "final_results").glob(f"final_{a.algo}_seed*.json"))[:a.max_seeds]:
            seed = json.loads(f.read_text())["seed"]
            jobs.append((seed, None, None, root))
    for seed, pol, kw, root in jobs:
        dst = OUT / f"{a.algo}_seed{seed}.json"
        if dst.is_file():
            continue
        t0 = time.time()
        if pol is None:
            from collect_ev_cost import rebuild_saved
            model, venv, dev, _, run_ = rebuild_saved(root, a.algo, seed)
            venv.close()
            kw = dict(run_["env_kwargs"], persist_battery=True)
        else:
            model = pol
        env = make_nn_env(**kw)
        if pol is not None:
            pol.bind(env)
        lives = [lifetime(model, env, y * HOURS_PER_YEAR + d * 24.0, i)
                 for i, (y, d) in enumerate(STARTS)]
        dst.write_text(json.dumps(dict(algo=a.algo, seed=seed, env_kwargs=kw,
                                       starts=STARTS, lives=lives)))
        print(f"{a.algo} seed {seed}: missions to replacement "
              f"{[len(l) for l in lives]}, profit/mission "
              f"{[round(float(np.mean([r['profit'] for r in l])), 1) for l in lives]}, "
              f"completion {[round(float(np.mean([r['completed'] for r in l])), 3) for l in lives]}"
              f"  [{time.time() - t0:.0f}s]", flush=True)


def summary(a):
    import csv
    from collect_ev_cost import LABEL
    label = dict(LABEL, rule="Rule (fixed)", rule_ga="Rule (GA-tuned)")
    data = {}
    for f in sorted(OUT.glob("*_seed*.json")):
        d = json.loads(f.read_text())
        data.setdefault(d["algo"], []).append(d)
    rows = []
    horizon = min(len(l) for D in data.values() for d in D for l in d["lives"])
    for algo in [x for x in AGENTS + BASELINES if x in data]:
        lives = [l for d in data[algo] for l in d["lives"]]
        per_seed = lambda fn: np.array([np.mean([fn(l) for l in d["lives"]]) for d in data[algo]])
        n_miss = per_seed(len)
        life_profit = per_seed(lambda l: sum(r["profit"] for r in l))
        per_mission = per_seed(lambda l: np.mean([r["profit"] for r in l]))
        at_h = per_seed(lambda l: sum(r["profit"] for r in l[:horizon]))
        compl = per_seed(lambda l: np.mean([r["completed"] for r in l]))
        days = per_seed(lambda l: sum(r["hours"] for r in l) / 24.0)
        sd = lambda v: float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        rows.append(dict(agent=label.get(algo, algo), algo=algo, n_seeds=len(data[algo]),
                         missions_to_replacement=n_miss.mean(), missions_sd=sd(n_miss),
                         pack_life_days=days.mean(),
                         profit_per_mission=per_mission.mean(), per_mission_sd=sd(per_mission),
                         lifetime_profit_keur=life_profit.mean() / 1e3,
                         lifetime_profit_sd_keur=sd(life_profit) / 1e3,
                         **{f"profit_first_{horizon}_keur": at_h.mean() / 1e3},
                         completion=compl.mean()))
    with (OUT / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['agent']:18s} missions {r['missions_to_replacement']:6.1f} +- {r['missions_sd']:5.1f}"
              f"  ({r['pack_life_days']:6.0f} days)  profit/mission {r['profit_per_mission']:6.1f}"
              f"  lifetime {r['lifetime_profit_keur']:6.1f} kEUR"
              f"  first {horizon}: {r[f'profit_first_{horizon}_keur']:6.1f} kEUR"
              f"  completion {r['completion']:.3f}")
    print(f"-> {OUT / 'summary.csv'}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    cmap = plt.get_cmap("tab10")
    for i, algo in enumerate([x for x in AGENTS + BASELINES if x in data]):
        lives = [l for d in data[algo] for l in d["lives"]]
        n = min(len(l) for l in lives)
        soh = np.mean([[r["soh"] for r in l[:n]] for l in lives], axis=0)
        cum = np.mean([np.cumsum([r["profit"] for r in l[:n]]) for l in lives], axis=0) / 1e3
        style = dict(color=cmap(i % 10), lw=1.6 if algo.startswith("terl") else 1.0,
                     ls="--" if algo in BASELINES else "-")
        ax1.plot(np.arange(n), soh, label=label.get(algo, algo), **style)
        ax2.plot(np.arange(n), cum, **style)
    ax1.axhline(0.7, color="0.5", lw=0.8, ls=":")
    ax1.set_xlabel("mission")
    ax1.set_ylabel("state of health at mission start")
    ax2.set_xlabel("mission")
    ax2.set_ylabel("cumulative profit (kEUR)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="upper center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"lifetime.{ext}", dpi=200)
    print(f"-> {OUT / 'lifetime.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--algo", choices=AGENTS + BASELINES)
    ap.add_argument("--root", default="final_runs_v9")
    ap.add_argument("--max_seeds", type=int, default=None)
    a = ap.parse_args()
    {"run": run, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
