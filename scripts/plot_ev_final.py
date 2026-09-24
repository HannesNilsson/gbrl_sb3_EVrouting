"""Learning curves for the final ev_truck runs: profit and route completion.

    python scripts/plot_ev_final.py --log_dir $GBRL_LOG_DIR
    python scripts/plot_ev_final.py --log_dir $GBRL_LOG_DIR --out figs/ev_truck_curves

Reads final_results/curve_<algo>_seed<S>.csv (written by run_ev_truck_final.py
at every evaluation stage) rather than the TensorBoard training returns.  Those
curves come from the year-round evaluation schedule - the same episodes at
every stage and for every agent - so they carry no seasonal wave and no
exploration noise, and they are in euros rather than scaled reward.

Two panels, one measure each (never a shared second axis): mean profit per
mission (EUR) and the fraction of missions completed.  Lines are the mean over
seeds, bands +-1 std.  Colour identifies the agent; line style identifies the
family (solid = neural network, dashed = GBRL, dash-dot = TERL), so the figure
still reads in greyscale and for colour-blind readers.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["a2c_nn", "a2c_gbrl", "ppo_nn", "ppo_gbrl",
         "awr_nn", "awr_gbrl", "terl_ppo", "terl_a2c"]
LABEL = {"a2c_nn": "NN-A2C", "a2c_gbrl": "GBRL-A2C",
         "ppo_nn": "NN-PPO", "ppo_gbrl": "GBRL-PPO",
         "awr_nn": "NN-AWR", "awr_gbrl": "GBRL-AWR",
         "terl_ppo": "TERL-PPO", "terl_a2c": "TERL-A2C"}
# Categorical palette in fixed order (validated: CVD and normal-vision
# separation pass on adjacent pairs; three hues are below 3:1 contrast on white,
# which the legend and the family line styles compensate for).
COLOR = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                         "#e87ba4", "#008300", "#4a3aa7", "#e34948"]))


def style(algo):
    if algo.startswith("terl"):
        return "-."
    return "--" if algo.endswith("_gbrl") else "-"


def load(res_dir: Path):
    runs = defaultdict(dict)
    for f in sorted(res_dir.glob("curve_*_seed*.csv")):
        m = re.match(r"curve_(.+)_seed(\d+)\.csv$", f.name)
        if not m:
            continue
        rows = list(csv.DictReader(f.open()))
        if not rows:
            continue
        runs[m.group(1)][int(m.group(2))] = {
            k: np.array([float(r[k]) for r in rows])
            for k in ("step", "profit_eur", "completion_rate")}
    return runs


def aggregate(seeds: dict, key: str):
    """Mean/std over seeds on the union of stage steps.

    Every run evaluates at the same stage boundaries, so no interpolation is
    needed; a run that stopped early (time limit, divergence) simply drops out
    of the later points, and `n` reports how many seeds each point averages.
    """
    grid = np.unique(np.concatenate([s["step"] for s in seeds.values()]))
    vals = np.full((len(seeds), len(grid)), np.nan)
    for i, s in enumerate(seeds.values()):
        idx = np.searchsorted(grid, s["step"])
        vals[i, idx] = s[key]
    n = np.sum(~np.isnan(vals), axis=0)
    with np.errstate(all="ignore"):
        mean = np.nanmean(vals, axis=0)
        std = np.nanstd(vals, axis=0)
    return grid, mean, std, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", default=None,
                    help="directory holding final_results/ (default: "
                         "$GBRL_LOG_DIR, else <repo>/final_runs_v3)")
    ap.add_argument("--completion_ymin", type=float, default=90.0,
                    help="lower limit of the completion axis in percent "
                         "(default 90; use 0 for the full range)")
    ap.add_argument("--out", default=None,
                    help="output path without extension (default: "
                         "<log_dir>/ev_truck_learning_curves)")
    args = ap.parse_args()

    if args.log_dir is None:
        args.log_dir = os.environ.get(
            "GBRL_LOG_DIR", str(Path(__file__).resolve().parent.parent / "final_runs_v3"))
    runs = load(Path(args.log_dir) / "final_results")
    if not runs:
        raise SystemExit(f"no curve_*.csv under {Path(args.log_dir).resolve()}/final_results "
                         f"- pass --log_dir <directory the final runs wrote to>")
    agents = [a for a in ORDER if a in runs] + sorted(set(runs) - set(ORDER))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    panels = [("profit_eur", "Profit per mission (EUR)", 1.0),
              ("completion_rate", "Missions completed (%)", 100.0)]

    print("seeds per agent (min-max over the curve):")
    below = False
    for a in agents:
        color = COLOR.get(a, "#52514e")
        for ax, (key, _, scale) in zip(axes, panels):
            x, mean, std, n = aggregate(runs[a], key)
            if key == "completion_rate" and np.nanmin(mean) * 100 < args.completion_ymin:
                below = True
            ax.plot(x, mean * scale, color=color, linestyle=style(a),
                    linewidth=2, label=None)
            lo_b, hi_b = (mean - std) * scale, (mean + std) * scale
            if key == "completion_rate":      # a rate cannot leave [0, 100] %
                lo_b, hi_b = np.clip(lo_b, 0, 100), np.clip(hi_b, 0, 100)
            ax.fill_between(x, lo_b, hi_b, color=color, alpha=0.12, linewidth=0)
        n_lo, n_hi = int(n.min()), int(n.max())
        tag = f"n={n_hi}" if n_lo == n_hi else f"n={n_hi}→{n_lo}"
        print(f"  {a:10s} {tag}")
        axes[0].plot([], [], color=color, linestyle=style(a), linewidth=2,
                     label=f"{LABEL.get(a, a)} ({tag})")

    for ax, (_, ylabel, _) in zip(axes, panels):
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Environment steps")
        ax.grid(True, color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    # Zoomed completion axis: near the top every agent completes almost every
    # mission, and the differences that matter are a few percentage points.
    # The truncation is stated on the panel so it cannot be misread.
    lo = args.completion_ymin
    axes[1].set_ylim(lo - 0.02 * (100 - lo), 100 + 0.02 * (100 - lo))
    if lo > 0:
        note = f"axis starts at {lo:g}%"
        if below:
            note += "; earlier points below it are off-scale"
        axes[1].text(0.99, 0.02, note, transform=axes[1].transAxes,
                     ha="right", va="bottom", fontsize=8, color="#52514e")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("ev_truck: year-round evaluation during training "
                 "(mean ± 1 std over seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))

    out = Path(args.out or Path(args.log_dir) / "ev_truck_learning_curves")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"-> {out}.pdf\n-> {out}.png")


if __name__ == "__main__":
    main()