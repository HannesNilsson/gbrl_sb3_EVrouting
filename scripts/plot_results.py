import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ---------------------------------------------------------------------------
# Why this script interpolates instead of grouping on Step
# ---------------------------------------------------------------------------
# Off-policy agents (AWR) dump on an iteration cadence, not a timestep cadence,
# so `total_timesteps` advances in irregular jumps and no two seeds share exact
# Step values.  Grouping on ['Agent', 'Step'] then produces one row per seed per
# step: measured on a realistic layout, 99.8% of aggregated points came from a
# SINGLE seed, and `std` was NaN -> 0 so no band was drawn.  Where the lone
# contributing seed was one that never solved the task, the plotted "mean" was
# its score - hence the periodic comb dropping to 0 on the AWR curves, which is
# an artefact of the aggregation and not agent behaviour.
#
# The fix is to resample every seed onto a shared grid before averaging.  Points
# outside a seed's own step range are left as NaN rather than extrapolated, so a
# run that crashed early (or was still going) drops out of the mean instead of
# dragging it flat - `n` in the legend then reports the *minimum* number of
# seeds contributing anywhere on the curve.
# ---------------------------------------------------------------------------

REWARD_TAGS = ['rollout/ep_rew_mean', 'ep_rew_mean', 'eval/mean_reward', 'reward']

# ---------------------------------------------------------------------------
# Legend: same order, names, colours and line styles as plot_ev_final.py, so an
# agent looks identical in every figure of the paper.  Colour identifies the
# agent; line style the family (solid = neural network, dashed = GBRL,
# dash-dot = TERL), so the figure also reads in greyscale.
# ---------------------------------------------------------------------------
ORDER = ["a2c_nn", "a2c_gbrl", "ppo_nn", "ppo_gbrl",
         "awr_nn", "awr_gbrl", "terl_ppo", "terl_a2c"]
LABEL = {"a2c_nn": "NN-A2C", "a2c_gbrl": "GBRL-A2C",
         "ppo_nn": "NN-PPO", "ppo_gbrl": "GBRL-PPO",
         "awr_nn": "NN-AWR", "awr_gbrl": "GBRL-AWR",
         "terl_ppo": "TERL-PPO", "terl_a2c": "TERL-A2C"}
COLOR = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                         "#e87ba4", "#008300", "#4a3aa7", "#e34948"]))


def style(agent):
    if agent.startswith("terl"):
        return "-."
    return "--" if agent.endswith("_gbrl") else "-"

# 'mean' -> mean +- 1 std across seeds; 'median' -> median and interquartile
# range.  Use 'median' when seeds split into groups (e.g. MountainCar: goal
# found or not), where a mean describes no actual run.
CENTER = 'mean'

# ---------------------------------------------------------------------------
# One run per (agent, seed): the latest
# ---------------------------------------------------------------------------
# SB3's logger never overwrites: every (re)run writes a new folder
# <agent>_<N> next to the previous ones, so a seed that was rerun has
# ppo_nn_1/, ppo_nn_2/, ...  Merging them into one series interleaves the runs'
# points and blends them in the rolling mean, while still counting a single
# seed.  So each event file is attributed to a run - its folder - and only the
# run with the highest N is kept per (agent, seed); ties (the same N under two
# different parent folders) go to the most recently written event file.
#
# hybrid_xgb is the exception: hybrid_xgb_1 and hybrid_xgb_2 are two different
# agents - TERL-PPO and TERL-A2C, run one after the other under the same run
# name - not two attempts at one, so they map to separate agents instead.
SEPARATE_RUNS = {'hybrid_xgb_1': 'terl_ppo',
                 'hybrid_xgb_2': 'terl_a2c'}
RUN_DIR_RE = re.compile(r'^(?P<agent>.+?)_(?P<ver>\d+)$')


def identify_run(run_dir, target_agents):
    """(agent, version) for a run folder, or None if it is not a target."""
    name = os.path.basename(os.path.normpath(run_dir))
    if name in SEPARATE_RUNS:
        agent = SEPARATE_RUNS[name]
        return (agent, 0) if agent in target_agents else None
    m = RUN_DIR_RE.match(name)
    if not m or m.group('agent') not in target_agents:
        return None
    return m.group('agent'), int(m.group('ver'))


def load_runs(log_dir, target_env, target_seeds, target_agents):
    """Return a long dataframe of (Agent, Seed, Step, Reward), latest run only."""
    rows = []
    n_files = 0
    unknown = set()

    for root, _dirs, files in os.walk(log_dir):
        norm_root = os.path.normpath(root)
        if target_env not in norm_root:
            continue

        for file in files:
            if "events.out.tfevents" not in file:
                continue

            seed_match = re.search(r'seed_(\d+)', norm_root, re.IGNORECASE)
            if not seed_match or seed_match.group(1) not in target_seeds:
                continue
            seed = seed_match.group(1)

            ident = identify_run(norm_root, target_agents)
            if ident is None:
                if re.match(r'^hybrid_xgb_\d+$', os.path.basename(norm_root)):
                    unknown.add(os.path.basename(norm_root))
                continue
            agent, version = ident

            event_path = os.path.join(norm_root, file)
            n_files += 1
            try:
                # size_guidance=0 disables TensorBoard's default downsampling of
                # scalars to 1000 points, which would otherwise thin long runs
                # unevenly across agents.
                acc = EventAccumulator(event_path, size_guidance={'scalars': 0})
                acc.Reload()
                tags = acc.Tags().get('scalars', [])
                tag = next((t for t in REWARD_TAGS if t in tags), None)
                if tag is None:
                    continue
                mtime = os.path.getmtime(event_path)
                for e in acc.Scalars(tag):
                    rows.append({'Agent': agent, 'Seed': seed, 'Run': norm_root,
                                 'Version': version, 'Mtime': mtime,
                                 'Step': e.step, 'Reward': e.value})
            except Exception as exc:
                print(f"Warning: could not read {event_path}: {exc}")

    print(f"Located {n_files} matching event file(s).")
    if unknown:
        print(f"Ignored {sorted(unknown)}: only hybrid_xgb_1 (terl_ppo) and "
              f"hybrid_xgb_2 (terl_a2c) are mapped - see SEPARATE_RUNS.")
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Keep the latest run per (agent, seed): highest folder number, then the
    # most recently written event file.
    runs = (df.groupby(['Agent', 'Seed', 'Run'])
              .agg(Version=('Version', 'max'), Mtime=('Mtime', 'max'))
              .reset_index()
              .sort_values(['Agent', 'Seed', 'Version', 'Mtime']))
    latest = runs.groupby(['Agent', 'Seed']).tail(1)
    dropped = runs.merge(latest[['Agent', 'Seed', 'Run']], how='left',
                         on=['Agent', 'Seed', 'Run'], indicator=True)
    dropped = dropped[dropped['_merge'] == 'left_only']
    if not dropped.empty:
        print("\nseveral runs for the same agent and seed - keeping the latest:")
        short = lambda r: os.path.join(os.path.basename(os.path.dirname(r)),
                                       os.path.basename(r))
        for (agent, seed), g in dropped.groupby(['Agent', 'Seed']):
            kept = latest[(latest.Agent == agent) & (latest.Seed == seed)].Run.iloc[0]
            print(f"  {agent} seed {seed}: using {short(kept)}, "
                  f"ignoring {', '.join(short(r) for r in g.Run)}")
    df = df[df['Run'].isin(set(latest['Run']))]
    return df.drop(columns=['Run', 'Version', 'Mtime'])


def aggregate(df, smooth_frac=0.025, n_grid=400, max_gap_factor=8.0,
              min_seeds=1, center='mean'):
    """Resample each seed onto a shared grid, smooth over steps, then combine.

    smooth_frac
        Width of the trailing moving average, as a fraction of the plotted step
        range (0.025 = 10 of the 400 grid points, i.e. 25k steps on a 1M run).
        Smoothing happens on the step grid, so every agent is smoothed over the
        same number of environment steps.  Smoothing over the last N *logged
        points* instead would treat agents unequally: an agent that logs every
        2k steps would be averaged over 20k steps, one that logs every 80k
        steps over 800k - a near-cumulative average that turns its curve into a
        slow straight ramp.  0 disables smoothing.
    max_gap_factor
        Grid points falling inside a logging gap wider than this multiple of the
        seed's median logging interval are left blank instead of interpolated.
        Without it, a seed that stops logging at 0.2e6 and emits one final point
        at 1.0e6 gets a straight line drawn between them, which renders as a
        perfectly flat mean and a perfectly flat std band followed by a vertical
        jump at the end - entirely fabricated.
    min_seeds
        Grid points with fewer contributing seeds than this are dropped.
    center
        'mean' draws mean +- 1 std across seeds.  'median' draws the median and
        the interquartile range (25th-75th percentile), which is the honest
        summary when seeds split into groups - on MountainCar a seed either
        finds the goal (~+90) or settles near 0, and a mean of 55 with a band
        from 5 to 105 describes none of them.
    """
    df = df.sort_values(['Agent', 'Seed', 'Step'])

    # load_runs keeps one run per (agent, seed), but that run can still hold
    # more than one event file (a writer reopened in the same folder); keep the
    # last value logged at each step.
    df = df.drop_duplicates(['Agent', 'Seed', 'Step'], keep='last')

    out = []
    for agent, g in df.groupby('Agent'):
        # Start and end the curve where the seeds that ran the whole way start
        # and end, not at whichever single seed logged first or last.  Agents
        # log on different cadences (AWR per N episodes, and episodes end early
        # on success), so their first and last points fall at slightly
        # different steps; a grid spanning the overall min..max leaves slivers
        # at either end averaged over one seed - a spurious "n=5->1" and a
        # jump in the first or last point.  A seed starting within the first 5%
        # of the run, or ending within the last 5%, counts as covering it; a
        # genuinely shorter run (crashed, still running) still drops out where
        # it stops.
        first = g.groupby('Seed')['Step'].min()
        last = g.groupby('Seed')['Step'].max()
        span = last.max() - first.min()
        started = first[first <= first.min() + 0.05 * span]
        finished = last[last >= last.max() - 0.05 * span]
        grid = np.linspace(started.max(), finished.min(), n_grid)
        k = max(1, int(round(smooth_frac * n_grid)))

        curves = []
        for _seed, s in g.groupby('Seed'):
            steps = s['Step'].to_numpy(dtype=float)
            vals = s['Reward'].to_numpy(dtype=float)
            if len(steps) < 2:
                continue
            y = np.interp(grid, steps, vals)
            # np.interp clamps outside the range; blank those instead so a
            # truncated run does not hold its final value for the rest of the
            # plot and bias the mean.
            y[(grid < steps[0]) | (grid > steps[-1])] = np.nan

            # Blank grid points that fall inside an over-wide logging gap.
            gaps = np.diff(steps)
            if len(gaps):
                thresh = max_gap_factor * np.median(gaps)
                for lo, hi in zip(steps[:-1][gaps > thresh],
                                  steps[1:][gaps > thresh]):
                    y[(grid > lo) & (grid < hi)] = np.nan

            if k > 1:
                # Trailing average over k grid points = a fixed number of steps.
                # NaNs (gaps, outside the run) are skipped, not zero-filled.
                sm = pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()
                y = np.where(np.isnan(y), np.nan, sm)
            curves.append(y)
        if not curves:
            continue
        A = np.vstack(curves)
        import warnings as _w
        with np.errstate(invalid='ignore'), _w.catch_warnings():
            # All-NaN columns are expected wherever every seed is inside a
            # logging gap; they are dropped by the `keep` mask below.
            _w.simplefilter("ignore", RuntimeWarning)
            if center == 'median':
                mid = np.nanmedian(A, axis=0)
                lo_b = np.nanpercentile(A, 25, axis=0)
                hi_b = np.nanpercentile(A, 75, axis=0)
            else:
                mid = np.nanmean(A, axis=0)
                sd = np.nanstd(A, axis=0)
                lo_b, hi_b = mid - sd, mid + sd
        count = np.sum(~np.isnan(A), axis=0)
        keep = count >= max(1, min_seeds)
        out.append(pd.DataFrame({'Agent': agent, 'Step': grid[keep],
                                 'mean': mid[keep], 'lo': lo_b[keep],
                                 'hi': hi_b[keep], 'count': count[keep]}))
    return pd.concat(out, ignore_index=True)


def report_seed_counts(agg_df):
    """Say where, if anywhere, fewer seeds than the maximum make up a curve."""
    print("\nseed coverage of each curve:")
    for agent, a in agg_df.groupby('Agent'):
        n_max = int(a['count'].max())
        low = a[a['count'] < n_max]
        if low.empty:
            print(f"  {agent:12s} all {n_max} seeds everywhere")
            continue
        # contiguous stretches of reduced coverage
        idx = low.index.to_numpy()
        breaks = np.where(np.diff(idx) > 1)[0]
        starts = np.r_[idx[0], idx[breaks + 1]]
        ends = np.r_[idx[breaks], idx[-1]]
        parts = [f"{a.loc[s0, 'Step']:,.0f}-{a.loc[e0, 'Step']:,.0f} "
                 f"(n={int(a.loc[s0:e0, 'count'].min())})"
                 for s0, e0 in zip(starts, ends)]
        print(f"  {agent:12s} fewer than {n_max} seeds at: " + "; ".join(parts))


def main():
    log_dir = "runs"
    target_env = "Pendulum-v1"
    # target_env = "MountainCarContinuous-v0"
    # target_env = "LunarLanderContinuous-v2"
    #target_env = "ev_truck"

    target_seeds = ["0", "1", "2", "3", "4"]
    # hybrid_xgb_1 / hybrid_xgb_2 folders are picked up as terl_ppo / terl_a2c
    # (see SEPARATE_RUNS); runs logged directly as terl_ppo_N / terl_a2c_N match
    # the same names.
    target_agents = ['ppo_nn', 'ppo_gbrl', 'a2c_nn', 'a2c_gbrl',
                     'awr_nn', 'awr_gbrl', 'terl_ppo', 'terl_a2c']

    if not os.path.exists(log_dir):
        print(f"Error: base directory '{log_dir}' does not exist.")
        return

    print(f"Scanning '{log_dir}' for {target_env} (seeds {target_seeds})...")
    df = load_runs(log_dir, target_env, target_seeds, target_agents)
    if df.empty:
        print("\nNO MATCHING DATA FOUND. Check your log directories.")
        return

    # Per-agent seed inventory: a curve averaged over 2 seeds should not be read
    # the same way as one averaged over 5.
    print("\nseeds found per agent:")
    for agent, g in df.groupby('Agent'):
        seeds = sorted(g['Seed'].unique())
        print(f"  {agent:12s} n={len(seeds)}  seeds={seeds}  "
              f"max_step={g['Step'].max():,.0f}")
        for seed, sg in g.groupby('Seed'):
            st = np.sort(sg['Step'].unique())
            if len(st) < 3:
                continue
            gaps = np.diff(st)
            worst = gaps.max()
            if worst > 8 * np.median(gaps):
                at = st[:-1][gaps.argmax()]
                print(f"      seed {seed}: logging gap of {worst:,.0f} steps at "
                      f"{at:,.0f} (median interval {np.median(gaps):,.0f}) "
                      f"- blanked, not interpolated")

    agg_df = aggregate(df, center=CENTER)
    report_seed_counts(agg_df)

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 5.5))
    present = set(agg_df['Agent'])
    agents = [a for a in ORDER if a in present] + sorted(present - set(ORDER))
    for agent in agents:
        a = agg_df[agg_df['Agent'] == agent]
        color = COLOR.get(agent, "#52514e")
        # Report the minimum seed count so a curve that is 5 seeds early and
        # 1 seed late is not advertised as n=5.
        n_min, n_max = int(a['count'].min()), int(a['count'].max())
        tag = f"n={n_max}" if n_min == n_max else f"n={n_max}\u2192{n_min}"
        ax.plot(a['Step'], a['mean'], color=color, linestyle=style(agent),
                linewidth=2.2, label=f"{LABEL.get(agent, agent)} ({tag})")
        ax.fill_between(a['Step'], a['lo'], a['hi'], color=color,
                        alpha=0.12, linewidth=0)

    stat = ("median, IQR" if CENTER == 'median' else "mean $\\pm$ 1 std")
    ax.set_title(f"{target_env} ({stat} over n seeds)", fontsize=13)
    ax.set_xlabel(r'Environment steps ($\times 10^6$)')
    ax.set_ylabel('Episodic return')
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e6:g}"))
    # Legend below the axes: 4 columns -> 2 rows for the 8 agents, long
    # handles so the dashed / dash-dot family styles are recognisable.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4,
              frameon=False, fontsize=11, handlelength=3.2,
              columnspacing=1.4, handletextpad=0.6)
    fig.tight_layout()

    plot_filename = target_env + "_agents_averaged_performance.png"
    fig.savefig(target_env + "_agents_averaged_performance.pdf",
                bbox_inches="tight")
    csv_filename = target_env + "_agents_averaged_performance.csv"
    fig.savefig(plot_filename, dpi=300, bbox_inches="tight")
    agg_df.to_csv(csv_filename, index=False)

    print("\nSUCCESS")
    print(f" - Saved plot: {plot_filename} (+ .pdf)")
    print(f" - Saved CSV:  {csv_filename}")


if __name__ == "__main__":
    main()