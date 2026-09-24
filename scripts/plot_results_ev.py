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


def load_runs(log_dir, target_env, target_seeds, target_agents):
    """Return a long dataframe of (Agent, Seed, Step, Reward)."""
    rows = []
    n_files = 0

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

            # Longest match first, so 'ppo_gbrl' is not shadowed by 'ppo_nn'
            # and 'a2c_gbrl' not by 'a2c_nn'.
            agent = next((a for a in sorted(target_agents, key=len, reverse=True)
                          if a in norm_root), None)
            if agent is None:
                continue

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
                for e in acc.Scalars(tag):
                    rows.append({'Agent': agent, 'Seed': seed,
                                 'Step': e.step, 'Reward': e.value})
            except Exception as exc:
                print(f"Warning: could not read {event_path}: {exc}")

    print(f"Located {n_files} matching event file(s).")
    return pd.DataFrame(rows)


def aggregate(df, rolling_window=10, n_grid=400, max_gap_factor=8.0, min_seeds=1):
    """Smooth per seed, resample onto a shared grid, then average across seeds.

    max_gap_factor
        Grid points falling inside a logging gap wider than this multiple of the
        seed's median logging interval are left blank instead of interpolated.
        Without it, a seed that stops logging at 0.2e6 and emits one final point
        at 1.0e6 gets a straight line drawn between them, which renders as a
        perfectly flat mean and a perfectly flat std band followed by a vertical
        jump at the end - entirely fabricated.  Off-policy agents dump on an
        episode cadence, so their logging density varies with episode length and
        these gaps are common.
    min_seeds
        Grid points with fewer contributing seeds than this are dropped.  Raise
        it to stop a single surviving run from carrying the tail of a curve.
    """
    df = df.sort_values(['Agent', 'Seed', 'Step'])

    # A crashed-and-restarted run leaves two event files whose Steps overlap.
    # Keep the last value logged at each (Agent, Seed, Step).
    df = df.drop_duplicates(['Agent', 'Seed', 'Step'], keep='last')

    df['Rolling_Reward'] = df.groupby(['Agent', 'Seed'])['Reward'].transform(
        lambda x: x.rolling(rolling_window, min_periods=1).mean())

    out = []
    for agent, g in df.groupby('Agent'):
        grid = np.linspace(g['Step'].min(), g['Step'].max(), n_grid)
        curves = []
        for _seed, s in g.groupby('Seed'):
            steps = s['Step'].to_numpy(dtype=float)
            vals = s['Rolling_Reward'].to_numpy(dtype=float)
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
            curves.append(y)
        if not curves:
            continue
        A = np.vstack(curves)
        import warnings as _w
        with np.errstate(invalid='ignore'), _w.catch_warnings():
            # All-NaN columns are expected wherever every seed is inside a
            # logging gap; they are dropped by the `keep` mask below.
            _w.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(A, axis=0)
            std = np.nanstd(A, axis=0)
        count = np.sum(~np.isnan(A), axis=0)
        keep = count >= max(1, min_seeds)
        out.append(pd.DataFrame({'Agent': agent, 'Step': grid[keep],
                                 'mean': mean[keep], 'std': std[keep],
                                 'count': count[keep]}))
    return pd.concat(out, ignore_index=True)


def main():
    log_dir = "final_runs_v2"
    #target_env = "MountainCarContinuous-v0"
    #target_env = "Pendulum-v1"
    # target_env = "LunarLanderContinuous-v2"
    target_env = "ev_truck"

    target_seeds = ["100", "101", "102", "103", "104"]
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

    agg_df = aggregate(df)

    plt.figure(figsize=(12, 7))
    for agent in sorted(agg_df['Agent'].unique()):
        a = agg_df[agg_df['Agent'] == agent]
        # Report the minimum seed count so a curve that is 5 seeds early and
        # 1 seed late is not advertised as n=5.
        n_min, n_max = int(a['count'].min()), int(a['count'].max())
        label = f"{agent} (n={n_max})" if n_min == n_max else \
                f"{agent} (n={n_max}\u2192{n_min})"
        line, = plt.plot(a['Step'], a['mean'], label=label, linewidth=2)
        plt.fill_between(a['Step'], a['mean'] - a['std'], a['mean'] + a['std'],
                         color=line.get_color(), alpha=0.2)

    plt.title(f'Agent Performance: Mean $\\pm$ 1 STD ({target_env})')
    plt.xlabel('Timesteps')
    plt.ylabel('Episodic Reward')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    plot_filename = target_env + "_agents_averaged_performance.png"
    csv_filename = target_env + "_agents_averaged_performance.csv"
    plt.savefig(plot_filename, dpi=300)
    agg_df.to_csv(csv_filename, index=False)

    print("\nSUCCESS")
    print(f" - Saved plot: {plot_filename}")
    print(f" - Saved CSV:  {csv_filename}")


if __name__ == "__main__":
    main()