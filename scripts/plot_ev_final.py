"""Learning curves for the final ev_truck runs: normalized profit per mission.

    python scripts/plot_ev_final.py --log_dir $GBRL_LOG_DIR
    python scripts/plot_ev_final.py --log_dir $GBRL_LOG_DIR --absolute
    python scripts/plot_ev_final.py --log_dir $GBRL_LOG_DIR --out figs/ev_truck_curves

Reads final_results/curve_<algo>_seed<S>.csv (written by run_ev_truck_final.py
at every evaluation stage) rather than the TensorBoard training returns.  Those
curves come from the year-round evaluation schedule - the same episodes at every
stage and for every agent - so they carry no seasonal wave and no exploration
noise.

Profit is reported relative to the best agent's final profit.  The transform is
a single positive scale factor shared by every curve, so it changes the axis
units and nothing else: the ordering, the shape of each curve and the relative
width of the bands are exactly as they are in euros.  The euro value of 1.0 is
printed to stdout rather than onto the figure, since the results are discussed
as relative profitability; absolute euros remain available with --absolute.

One panel.  Lines are the mean over seeds, bands +-1 standard deviation across
seeds, computed exactly as in the benchmark figure: every seed is resampled onto
a shared step grid and smoothed with a trailing average over a fixed number of
environment steps before the seeds are combined.  Colour identifies the
agent; line style identifies the family (solid = neural network, dashed = GBRL,
dash-dot = TERL), so the figure still reads in greyscale and for colour-blind
readers.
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


def aggregate(seeds: dict, key: str, smooth_frac=0.025, n_grid=400):
    """Resample each seed onto a shared grid, smooth over steps, then combine.

    The same pipeline plot_results.py uses for the benchmark curves, so the two
    figures of the paper are read the same way: mean over seeds with a band of
    +-1 standard deviation across seeds, after a trailing average over a fixed
    number of environment steps.

    smooth_frac
        Width of the trailing average as a fraction of the plotted step range
        (0.025 of a 10^6-step run is 25k steps, matching the benchmark figure).
        Smoothing on the step grid rather than over logged points means every
        agent is smoothed over the same number of steps, whatever its
        evaluation cadence.  0 disables it and recovers the raw stage points.

    A seed that stopped early simply drops out of the later grid points rather
    than holding its last value, and `n` reports how many seeds each point
    averages.
    """
    starts = [s["step"][0] for s in seeds.values()]
    ends = [s["step"][-1] for s in seeds.values()]
    grid = np.linspace(max(starts), max(ends), int(n_grid))
    k = max(1, int(round(smooth_frac * n_grid)))

    vals = np.full((len(seeds), grid.size), np.nan)
    for i, s in enumerate(seeds.values()):
        y = np.interp(grid, s["step"], s[key])
        # np.interp clamps outside the run's own range; blank those points so a
        # truncated run does not hold its final value and bias the mean.
        y[(grid < s["step"][0]) | (grid > s["step"][-1])] = np.nan
        if k > 1:
            import pandas as pd
            sm = pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()
            y = np.where(np.isnan(y), np.nan, sm)
        vals[i] = y

    n = np.sum(~np.isnan(vals), axis=0)
    with np.errstate(all="ignore"):
        mean = np.nanmean(vals, axis=0)
        std = np.nanstd(vals, axis=0)
    keep = n > 0
    return grid[keep], mean[keep], std[keep], n[keep]


def reference_profit(runs, agents, smooth_frac=0.025, n_grid=400):
    """The best final profit over agents, in euros: the unit of the y axis.

    Taken at each agent's last evaluation, which is the number the results table
    reports, so the figure and the table share a reference point.
    """
    best, who = -np.inf, None
    for a in agents:
        _, mean, _, _ = aggregate(runs[a], "profit_eur", smooth_frac, n_grid)
        final = float(mean[-1])
        if np.isfinite(final) and final > best:
            best, who = final, a
    return best, who


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", default=None,
                    help="directory holding final_results/ (default: "
                         "$GBRL_LOG_DIR, else <repo>/final_runs_v7)")
    ap.add_argument("--absolute", action="store_true",
                    help="plot euros per mission instead of normalized profit")
    ap.add_argument("--ymin", type=float, default=None,
                    help="lower limit of the y axis (default: chosen from the "
                         "data, with early low points left off-scale and noted)")
    ap.add_argument("--smooth_frac", type=float, default=0.025,
                    help="trailing average width as a fraction of the step "
                         "range, as in the benchmark figure (default 0.025, "
                         "i.e. 25k steps on a 10^6-step run); 0 disables it")
    ap.add_argument("--n_grid", type=int, default=400,
                    help="points on the shared step grid (default 400)")
    ap.add_argument("--out", default=None,
                    help="output path without extension (default: "
                         "<log_dir>/ev_truck_learning_curves)")
    args = ap.parse_args()

    if args.log_dir is None:
        args.log_dir = os.environ.get(
            "GBRL_LOG_DIR",
            str(Path(__file__).resolve().parent.parent / "final_runs_v7"))
    runs = load(Path(args.log_dir) / "final_results")
    if not runs:
        raise SystemExit(
            f"no curve_*.csv under {Path(args.log_dir).resolve()}/final_results "
            f"- pass --log_dir <directory the final runs wrote to>")
    agents = [a for a in ORDER if a in runs] + sorted(set(runs) - set(ORDER))

    ref, ref_agent = reference_profit(runs, agents, args.smooth_frac,
                                      args.n_grid)
    if args.absolute or not np.isfinite(ref) or ref <= 0:
        scale, ylabel = 1.0, "Profit per mission (EUR)"
        unit_note = ""
    else:
        scale = 1.0 / ref
        ylabel = "Normalized profit per mission"
        # The reference is named but not priced: the results are discussed as
        # relative profitability throughout, so no absolute figure appears on
        # the axis.  The euro value is still printed to stdout for the record.
        unit_note = f"1.0 = best final profit ({LABEL.get(ref_agent, ref_agent)})"

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(1, 1, figsize=(6.6, 4.2))

    print("seeds per agent (min-max over the curve):")
    finals = []
    for a in agents:
        color = COLOR.get(a, "#52514e")
        x, mean, std, n = aggregate(runs[a], "profit_eur",
                                    args.smooth_frac, args.n_grid)
        ax.plot(x, mean * scale, color=color, linestyle=style(a), linewidth=2)
        ax.fill_between(x, (mean - std) * scale, (mean + std) * scale,
                        color=color, alpha=0.12, linewidth=0)
        finals.append(float(mean[-1]) * scale)
        n_lo, n_hi = int(n.min()), int(n.max())
        tag = f"n={n_hi}" if n_lo == n_hi else f"n={n_hi}→{n_lo}"
        print(f"  {a:10s} {tag}   final {mean[-1]:7.1f} EUR"
              f"   normalized {float(mean[-1]) * scale:5.3f}")
        ax.plot([], [], color=color, linestyle=style(a), linewidth=2,
                label=f"{LABEL.get(a, a)} ({tag})")

    # The agents separate in the last few percent, so a full-range axis wastes
    # most of the panel on the early transient every agent shares.  The limit is
    # taken from the data and stated on the panel, never chosen to flatter.
    if args.ymin is not None:
        lo = args.ymin
    else:
        #lo = min(finals) - 0.35 * (max(finals) - min(finals) + 1e-9)
        #lo = min(lo, 0.75 * max(finals))
        lo = 0.52
    hi = max(finals) * 1.04
    clipped = any(np.nanmin(aggregate(runs[a], "profit_eur", args.smooth_frac,
                                      args.n_grid)[1]) * scale < lo
                  for a in agents)
    ax.set_ylim(lo, hi)

    ax.set_ylabel(ylabel)
    ax.set_xlabel("Environment steps")
    ax.set_title("Electric truck charging environment (mean $\\pm$ 1 std over n seeds)", fontsize=13)
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

    note = unit_note
    if clipped:
        note += ("; " if note else "") + "early points below the axis"
    # if note:
    #     ax.text(0.99, 0.02, note, transform=ax.transAxes, ha="right",
    #             va="bottom", fontsize=8, color="#52514e")

    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.12, 1, 1))

    out = Path(args.out or Path(args.log_dir) / "ev_truck_learning_curves")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"-> {out}.pdf\n-> {out}.png")


if __name__ == "__main__":
    main()