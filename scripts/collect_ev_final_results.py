"""Summarise the final ev_truck runs: one row per agent, mean over seeds.

    python scripts/collect_ev_final_results.py --log_dir $GBRL_LOG_DIR

Reads final_results/final_<algo>_seed<S>.json (written by run_ev_truck_final.py)
and prints a table with mean, std and a 95% t-interval over seeds for return,
profit and completion rate.  Also writes final_summary.csv and a LaTeX table
(final_summary.tex).  Runs that did not finish, e.g. because of the wall-clock
limit, have no final JSON; they are listed with the last point of their
learning curve but kept out of the means.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = ["a2c_nn", "a2c_gbrl", "ppo_nn", "ppo_gbrl",
         "awr_nn", "awr_gbrl", "terl_ppo", "terl_a2c"]
LABEL = {"a2c_nn": "NN-A2C", "a2c_gbrl": "GBRL-A2C",
         "ppo_nn": "NN-PPO", "ppo_gbrl": "GBRL-PPO",
         "awr_nn": "NN-AWR", "awr_gbrl": "GBRL-AWR",
         "terl_ppo": "TERL-PPO", "terl_a2c": "TERL-A2C"}

# Two-sided 97.5% Student-t quantiles; scipy is not assumed to be installed.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086,
         30: 2.042}


def t975(df):
    if df <= 0:
        return float("nan")
    keys = sorted(_T975)
    for k in keys:
        if df <= k:
            return _T975[k]
    return 1.96


def stats(xs):
    xs = np.asarray([x for x in xs if x is not None], dtype=float)
    n = len(xs)
    if n == 0:
        return dict(n=0, mean=float("nan"), std=float("nan"), ci=float("nan"))
    std = float(xs.std(ddof=1)) if n > 1 else float("nan")
    ci = t975(n - 1) * std / math.sqrt(n) if n > 1 else float("nan")
    return dict(n=n, mean=float(xs.mean()), std=std, ci=ci)


def season_mean(rs, season):
    vals = [r["year_round"][season]["profit_eur"] for r in rs
            if r.get("year_round") and r["year_round"].get(season)]
    return float(np.mean(vals)) if vals else float("nan")


def soh_means(rs):
    """Mean profit per starting battery SoH level, across seeds."""
    acc = defaultdict(list)
    for r in rs:
        for lv, v in ((r.get("year_round") or {}).get("by_soh") or {}).items():
            if v:
                acc[lv].append(v["profit_eur"])
    return {lv: float(np.mean(v)) for lv, v in acc.items()}


def last_curve_point(path: Path):
    try:
        rows = list(csv.DictReader(path.open()))
    except Exception:
        return None
    return rows[-1] if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", default=os.environ.get("GBRL_LOG_DIR", "."))
    args = ap.parse_args()
    res = Path(args.log_dir) / "final_results"
    if not res.exists():
        raise SystemExit(f"{res} does not exist")

    runs = defaultdict(list)
    diverged = []
    for f in sorted(res.glob("final_*_seed*.json")):
        r = json.loads(f.read_text())
        runs[r["algo"]].append(r)
        if r.get("status") == "diverged":
            diverged.append(r)

    unfinished = []
    for c in sorted(res.glob("curve_*_seed*.csv")):
        tag = c.stem[len("curve_"):]
        if not (res / f"final_{tag}.json").exists():
            unfinished.append((tag, last_curve_point(c)))

    algos = [a for a in ORDER if a in runs] + sorted(set(runs) - set(ORDER))
    rows = []
    for a in algos:
        rs = runs[a]
        R = stats([r["final_return"] for r in rs])
        P = stats([r["final_profit_eur"] for r in rs])
        C = stats([r["final_completion_rate"] for r in rs])
        rows.append(dict(
            algo=a, n_seeds=R["n"],
            seeds=" ".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"])),
            return_mean=R["mean"], return_std=R["std"], return_ci95=R["ci"],
            profit_mean=P["mean"], profit_std=P["std"], profit_ci95=P["ci"],
            completion_mean=C["mean"], completion_std=C["std"],
            train_hours=float(np.mean([r["train_wall_s"] for r in rs])) / 3600,
            n_diverged=sum(1 for r in rs if r.get("status") == "diverged"),
            eval_kinds=" ".join(sorted({r.get("final_eval", "jan_start") for r in rs})),
            persist_battery=" ".join(sorted({str(r.get("persist_battery", "?"))
                                            for r in rs})),
            **{f"profit_soh_{lv}": v for lv, v in soh_means(rs).items()},
            winter_profit=season_mean(rs, "winter"),
            summer_profit=season_mean(rs, "summer"),
            tuned_value=rs[0].get("tuned_value"),
            tuned_profit=rs[0].get("tuned_profit_eur")))

    hdr = (f"{'agent':<10} {'n':>2}  {'return':>17}  {'profit EUR':>19}  "
           f"{'completion':>11}  {'winter':>7}  {'summer':>7}  {'hours':>5}")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: -r["profit_mean"]):
        print(f"{r['algo']:<10} {r['n_seeds']:>2}  "
              f"{r['return_mean']:8.3f} ± {r['return_ci95']:6.3f}  "
              f"{r['profit_mean']:9.1f} ± {r['profit_ci95']:7.1f}  "
              f"{r['completion_mean']:5.2f} ± {r['completion_std']:.2f}  "
              f"{r['winter_profit']:7.1f}  {r['summer_profit']:7.1f}  "
              f"{r['train_hours']:5.1f}")
    print("(± is the 95% t-interval half-width over seeds; completion shows std;\n"
          " winter/summer are mean profit in EUR for Dec-Feb / Jun-Aug starts)")

    soh_cols = sorted({k for r in rows for k in r if k.startswith("profit_soh_")},
                      reverse=True)
    if len(soh_cols) > 1:
        print("\nprofit by starting battery state of health (EUR, mean over seeds):")
        print(f"  {'agent':<10} " + "  ".join(f"{k[11:]:>8}" for k in soh_cols))
        for r in sorted(rows, key=lambda r: -r["profit_mean"]):
            print(f"  {r['algo']:<10} " + "  ".join(
                f"{r.get(k, float('nan')):8.1f}" for k in soh_cols))
    persist_kinds = {r["persist_battery"] for r in rows}
    if len(persist_kinds) > 1:
        print("\nWARNING: agents were trained with different battery settings "
              f"({sorted(persist_kinds)}); their rows are not comparable.")

    mixed = [r for r in rows if r["eval_kinds"] != "year_round"]
    if mixed:
        print("\nWARNING: not every run was scored year-round.  Runs marked "
              "jan_start were evaluated from 1 January (mostly winter) and are "
              "not comparable with year-round runs.  Re-evaluate them with "
              "reeval_ev_final.py, or rerun them if they have no saved model:")
        for r in mixed:
            print(f"  {r['algo']}: {r['eval_kinds']}")

    model_issues = [r for rs in runs.values() for r in rs
                    if r.get("status", "completed") == "completed"
                    and r.get("model_verified") is not True]
    n_runs = sum(len(rs) for rs in runs.values())
    print(f"\nsaved models: {n_runs - len(model_issues)}/{n_runs} runs saved "
          f"and reload-checked (final_models/)")
    for r in sorted(model_issues, key=lambda r: (r["algo"], r["seed"])):
        why = ("not saved" if not r.get("model")
               else f"reload check failed: {r.get('model_verify_detail')}"
               if r.get("model_verified") is False else "not checked (older run)")
        print(f"  {r['algo']} seed {r['seed']}: {why}")

    if diverged:
        print("\nDiverged runs (training stopped early; their last evaluation "
              "is used above, so their rows are not comparable):")
        for r in sorted(diverged, key=lambda r: (r["algo"], r["seed"])):
            print(f"  {r['algo']} seed {r['seed']}: stopped at step "
                  f"{r.get('steps_completed')} - {r.get('status_detail')}")

    if unfinished:
        print("\nUnfinished runs (no final evaluation; excluded above):")
        for tag, last in unfinished:
            where = (f"stopped at step {last['step']}, last eval profit "
                     f"{float(last['profit_eur']):.1f} EUR") if last else "no curve"
            print(f"  {tag}: {where}")

    if rows:
        out_csv = Path(args.log_dir) / "final_summary.csv"
        with out_csv.open("w", newline="") as fh:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        best = max(r["profit_mean"] for r in rows)
        lines = [r"\begin{tabular}{lccc}", r"\toprule",
                 r"Agent & Profit (\euro) & Return & Completion \\", r"\midrule"]
        for r in rows:
            prof = f"{r['profit_mean']:.0f} \\pm {r['profit_ci95']:.0f}"
            if r["profit_mean"] == best:
                prof = r"\mathbf{" + prof + "}"
            lines.append(f"{LABEL.get(r['algo'], r['algo'])} & ${prof}$ & "
                         f"${r['return_mean']:.2f} \\pm {r['return_ci95']:.2f}$ & "
                         f"${r['completion_mean']:.2f}$ \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        out_tex = Path(args.log_dir) / "final_summary.tex"
        out_tex.write_text("\n".join(lines) + "\n")
        print(f"\n-> {out_csv}\n-> {out_tex}")


if __name__ == "__main__":
    main()