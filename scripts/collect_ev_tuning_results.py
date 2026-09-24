"""Summarise finished ev_truck tuning runs into one table.

    python scripts/collect_tuning_results.py
    python scripts/collect_tuning_results.py --log_dir /path/to/tuning_runs

Reads every best_<algo>_ev_truck.json in the log directory.  Safe to run while
the sweep is still going: those files are rewritten after each finished trial,
so this shows progress rather than requiring the array to complete.
"""
import argparse, json, os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--log_dir", default=os.environ.get("GBRL_LOG_DIR", "tuning_runs"))
ap.add_argument("--commands", action="store_true",
                help="Also print the reproduction command for each agent.")
a = ap.parse_args()

rows = []
for f in sorted(Path(a.log_dir).glob("best_*_ev_truck.json")):
    try:
        rows.append(json.loads(f.read_text()))
    except Exception as exc:
        print(f"skipping {f.name}: {exc}")

if not rows:
    raise SystemExit(f"no best_*_ev_truck.json under {a.log_dir}")

rows.sort(key=lambda d: d.get("value") if d.get("value") is not None else -1e18,
          reverse=True)
print(f"{'agent':10s} {'value':>9} {'profit_EUR':>11} {'compl%':>7} "
      f"{'seed_sd':>8} {'trials':>7}")
print("-" * 58)
for d in rows:
    sd = d.get("score_std")
    # A spread comparable to the mean means the ranking is not yet meaningful.
    flag = ""
    if sd is not None and d.get("value") and abs(sd) > 0.5 * abs(d["value"]):
        flag = "  <- high seed variance"
    print(f"{d['algo']:10s} {d['value']:9.4f} "
          f"{(d.get('profit_eur') or 0):11.1f} "
          f"{(d.get('completion_rate') or 0) * 100:7.0f} "
          f"{(sd if sd is not None else float('nan')):8.4f} "
          f"{d.get('n_trials_completed', 0):7d}{flag}")

if a.commands:
    for d in rows:
        print(f"\n--- {d['algo']} ---")
        print(d.get("train_command", "(none)"))
        left = d.get("params_not_in_command") or {}
        if left:
            print("  not expressible as flat flags (put in --policy_kwargs):")
            for k, v in sorted(left.items()):
                print(f"    {k:22s} {v}")