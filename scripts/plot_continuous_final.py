"""Learning curves and results table for the continuous-control final runs.

    python scripts/plot_continuous_final.py --dir final_cont_v1
    python scripts/plot_continuous_final.py --dir cont_check_1m --rank 1

Reads results/final_*.json and results/curve_*.csv as written by
run_continuous_final.py.  One panel per environment; labels, colours and line
styles are those of the ev_truck figure (plot_ev_final.py): colour is the agent,
line style the family.  Curves are the mean over seeds of the raw evaluation
returns, bands +-1 standard deviation.  Nothing is smoothed, so instability
between evaluations stays visible.

The table reports the final evaluation (episodes no search ever saw), mean +-
standard deviation over seeds, plus the tail return (last 4 evaluations).

Writes <dir>/curves.pdf/.png, <dir>/results.csv and <dir>/results.tex.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from plot_ev_final import COLOR, LABEL, ORDER, style, plt

ENVS = ["HalfCheetah-v4", "Walker2d-v4", "Hopper-v4", "Ant-v4", "BipedalWalker-v3"]


def std(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--envs", nargs="*", default=None)
    args = ap.parse_args()
    root = Path(args.dir)

    runs = defaultdict(list)
    for f in sorted((root / "results").glob("final_*.json")):
        d = json.loads(f.read_text())
        if d["rank"] != args.rank or d.get("variant"):
            continue
        if d["status"] != "completed":
            print(f"WARNING: {f.name} is '{d['status']}' and is left out")
            continue
        curve = f.with_name(f.name.replace("final_", "curve_", 1)).with_suffix(".csv")
        with curve.open() as fh:
            rows = list(csv.DictReader(fh))
        d["_x"] = np.array([float(r["step"]) for r in rows])
        d["_y"] = np.array([float(r["eval_return"]) for r in rows])
        runs[d["env"], d["algo"]].append(d)
    envs = [e for e in (args.envs or ENVS) if any(k[0] == e for k in runs)]
    if not envs:
        raise SystemExit(f"no completed rank-{args.rank} runs under {root}/results")
    agents = [a for a in ORDER if any((e, a) in runs for e in envs)]

    # ---- table ----------------------------------------------------------- #
    out = []
    for e in envs:
        for a in agents:
            D = runs.get((e, a), [])
            if not D:
                print(f"WARNING: no runs for {a} on {e}")
                continue
            fin, tail = [d["final_return"] for d in D], [d["tail_return"] for d in D]
            out.append({"env": e, "algo": a, "n_seeds": len(D),
                        "final_mean": np.mean(fin), "final_std": std(fin),
                        "tail_mean": np.mean(tail), "tail_std": std(tail),
                        "steps_per_s": np.mean([d["steps_per_s"] for d in D])})
    with (root / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    best = {e: max(r["final_mean"] for r in out if r["env"] == e) for e in envs}
    cell = {}
    for r in out:
        m, s = f"{r['final_mean']:.0f}", f"{r['final_std']:.0f}"
        if r["final_mean"] == best[r["env"]]:
            m = rf"\mathbf{{{m}}}"
        cell[r["env"], r["algo"]] = rf"${m} \pm {s}$"
    tex = [r"\begin{tabular}{l" + "r" * len(envs) + "}", r"\toprule",
           "Agent & " + " & ".join(e.rsplit("-v", 1)[0] for e in envs) + r" \\", r"\midrule"]
    tex += [LABEL[a] + " & " + " & ".join(cell.get((e, a), "--") for e in envs) + r" \\"
            for a in agents]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (root / "results.tex").write_text("\n".join(tex) + "\n")
    for r in out:
        print(f"{r['env']:17s} {r['algo']:9s} n={r['n_seeds']:<2d} final {r['final_mean']:7.0f} "
              f"± {r['final_std']:5.0f}   tail {r['tail_mean']:7.0f} ± {r['tail_std']:5.0f}")

    # ---- figure ---------------------------------------------------------- #
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(envs), figsize=(4.4 * len(envs), 3.9), squeeze=False)
    for ax, e in zip(axes[0], envs):
        for a in agents:
            D = runs.get((e, a), [])
            if not D:
                continue
            n = min(len(d["_y"]) for d in D)
            x, y = D[0]["_x"][:n], np.stack([d["_y"][:n] for d in D])
            mean, sd = y.mean(0), (y.std(0, ddof=1) if len(D) > 1 else np.zeros(n))
            ax.plot(x, mean, color=COLOR[a], linestyle=style(a), linewidth=2, label=LABEL[a])
            ax.fill_between(x, mean - sd, mean + sd, color=COLOR[a], alpha=0.12, linewidth=0)
        ax.set_title(e.rsplit("-v", 1)[0])
        ax.set_xlabel("Environment steps")
        ax.grid(True, color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    axes[0][0].set_ylabel("Evaluation return")
    h = {}
    for ax in axes[0]:
        for line, lab in zip(*ax.get_legend_handles_labels()):
            h.setdefault(lab, line)
    labs = [LABEL[a] for a in agents]
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend([h[l] for l in labs], labs, loc="lower center",
               ncol=4, frameon=False, handlelength=3)
    for ext in ("pdf", "png"):
        fig.savefig(root / f"curves.{ext}", dpi=200, bbox_inches="tight")
    print(f"-> {root}/curves.pdf, curves.png, results.csv, results.tex")


if __name__ == "__main__":
    main()
