"""Non-learning baselines for the ev_truck task.

Reviewer question: is RL a good solution here, compared with the
optimisation / search / heuristic approaches used for charging problems?
Three baselines, evaluated with exactly the RL agents' year-round protocol
(ev_year_eval.evaluate_year_round: 120 episodes, the same start times, seeds
and battery-health levels, the same profit accounting):

  rule        a hand-written rule: take the pending EU stop at a charger when
              the next leg would force it, top up to reach the next charger
              with a margin, fixed 0.8C.  No tuning.
  rule_ga     a parameterised version of the rule (safety margin, SoC floor,
              C-rate when topping up, C-rate and SoC cap when charging through
              a mandatory stop, how many legs ahead to cover) whose parameters
              are optimised for profit by a genetic algorithm on training
              episodes (seeds disjoint from evaluation).
  rollout     model-based search: at every decision each candidate action
              (charging time x C-rate grid, plus the rule_ga action) is scored
              by simulating the rest of the mission on copies of the
              simulator - true dynamics, true temperature record, sampled
              consumption noise, common random numbers across candidates -
              with rule_ga as the base policy; the best mean profit wins.  It
              has the exact model, which no RL agent has, so it is a
              reference for what planning with a perfect simulator achieves,
              and it is ~1000x slower per decision.

The policies read the simulator's state directly (the same quantities the
agents observe, unscaled) and act in physical units (hours, C-rate); the
action is mapped back through the agents' PowerScaleAction so the env sees
exactly what it would from an agent.

    python scripts/ev_baselines.py tune   [--generations 30 --pop 32]
    python scripts/ev_baselines.py eval   --policy rule|rule_ga|rollout
    python scripts/ev_baselines.py summary

Outputs: ev_baselines/{rule_ga_params.json, eval_<policy>.json, summary.csv}.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from env.EVCorridorEnv import make_nn_env                      # noqa: E402
from ev_year_eval import evaluate_year_round, summarise, soh_levels_for  # noqa: E402

OUT = ROOT / "ev_baselines"
CONFIG = ROOT / "final_runs_v9" / "configs" / "best_terl_ppo_ev_truck.json"
TRAIN_SEED_BASE = 500_000          # disjoint from EVAL_SEED_BASE (900_000)


ENV_OVERRIDE = {}          # --env_override, e.g. {"c_b": 300.0}


def env_kwargs():
    return dict(json.loads(CONFIG.read_text())["env_kwargs"], persist_battery=True,
                **ENV_OVERRIDE)


# --------------------------------------------------------------------------- #
# physics helpers on the unwrapped env
# --------------------------------------------------------------------------- #

def leg_energy(b, node):
    """Expected battery energy (kWh) for leg `node`, at the current temperature
    and load (the env draws N(mu, 0.05 mu) around this)."""
    dx, da = float(b.jump_distances[node]), float(b.jump_altitudes[node])
    mu = dx * (b.m1 * np.exp(-b.k1 * b.v) + b.m2 * b.h_t + b.m3 * (b.w_t * 1000.0)
               + b.m4 * da + b.m5)
    return max(0.0, float(mu))


def time_to_reach(b, S0, S_target, C):
    """Hours of charging at C-rate C to go from S0 to S_target (bisection on
    the closed-form charge curve); inf if unreachable within a daily rest."""
    hi = float(b.action_space.high[0])
    if S_target <= S0:
        return 0.0
    if b._charge_forward(S0, hi, C) < S_target - 1e-9:
        return float("inf")
    lo = 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if b._charge_forward(S0, mid, C) >= S_target:
            hi = mid
        else:
            lo = mid
    return hi


def min_c_for(b, S0, S_target, T, c_max):
    """Smallest C-rate (<= c_max) that reaches S_target within T hours."""
    if S_target <= S0 or T <= 0:
        return 0.0
    if b._charge_forward(S0, T, c_max) < S_target:
        return c_max
    lo, hi = 0.0, c_max
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if b._charge_forward(S0, T, mid) >= S_target:
            hi = mid
        else:
            lo = mid
    return hi


# --------------------------------------------------------------------------- #
# the rule
# --------------------------------------------------------------------------- #

# margin, s_floor, c_topup, c_stop_max, s_cap_stop, lookahead
DEFAULT = dict(margin=0.10, s_floor=0.10, c_topup=0.8, c_stop_max=0.8,
               s_cap_stop=0.80, lookahead=1)
BOUNDS = dict(margin=(0.0, 0.5), s_floor=(0.02, 0.4), c_topup=(0.1, 2.0),
              c_stop_max=(0.1, 2.0), s_cap_stop=(0.3, 1.0), lookahead=(1, 3))


def rule_action(b, th):
    """(T hours, C-rate) for the unwrapped env `b` under parameters `th`."""
    node, last = b.current_node, b.num_nodes - 1
    S, Q = float(b.S_t), max(float(b.Q_t), 1e-6)
    drive = float(b.jump_distances[node]) / b.v
    k = int(round(th["lookahead"]))
    legs = range(node, min(node + k, last))
    need = sum(leg_energy(b, n) for n in legs) / Q
    S_need = min(1.0, need * (1.0 + th["margin"]) + th["s_floor"])
    tau, pend = b._time_until_forced_stop(), b._pending_stop_duration()
    if tau < drive and pend > 0:
        # The next leg would force this stop at the roadside: take it here,
        # where it buys energy, at the lowest C-rate that reaches the target.
        T = float(pend)
        S_goal = max(S_need, min(th["s_cap_stop"], 1.0))
        C = min_c_for(b, S, S_goal, T, th["c_stop_max"])
        if b._charge_forward(S, T, C) < S_need:          # stop too short: extend
            C = th["c_stop_max"]
            T = max(T, min(time_to_reach(b, S, S_need, C), float(b.action_space.high[0])))
        return T, C
    if S >= S_need:
        return 0.0, 0.0
    C = th["c_topup"]
    T = time_to_reach(b, S, S_need, C)
    return min(T, float(b.action_space.high[0])), C


def to_agent_action(env, T, C):
    """Physical (T, C) -> the [-1, 1] action PowerScaleAction maps onto it."""
    w = env                                   # the outermost wrapper is PowerScaleAction
    x = np.array([T, C], dtype=np.float64)
    u = np.clip((x - w.low) / (w.high - w.low), 0.0, 1.0) ** (1.0 / w.power)
    return (2.0 * u - 1.0).astype(np.float32)


class RulePolicy:
    """model.predict-compatible wrapper; bind() attaches the env to act on."""

    def __init__(self, th):
        self.th = dict(th)
        self.env = None

    def bind(self, env):
        self.env = env
        return env

    def act(self, b):
        return rule_action(b, self.th)

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        T, C = self.act(self.env.unwrapped)
        return to_agent_action(self.env, T, C)[None], state


# --------------------------------------------------------------------------- #
# rollout planner
# --------------------------------------------------------------------------- #

def clone(b):
    """Deep copy of the unwrapped env, sharing the big read-only arrays."""
    memo = {id(b.historical_temps): b.historical_temps} if b.historical_temps is not None else {}
    return copy.deepcopy(b, memo)


def mission_profit(b, first, th):
    """Profit of the rest of the mission: `first` now, then the rule."""
    total, T, C = 0.0, *first
    while True:
        _, r, term, trunc, info = b.step(np.array([T, C], dtype=np.float32))
        total += r                                # raw env reward incl. failure penalty
        if term or trunc:
            return total
        T, C = rule_action(b, th)


class RolloutPolicy(RulePolicy):
    T_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 11.0)
    C_GRID = (0.25, 0.5, 0.8, 1.2, 1.6, 2.0)

    def __init__(self, th, n_samples=8, seed=0):
        super().__init__(th)
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

    def act(self, b):
        cands = {(0.0, 0.0)}
        pend = float(b._pending_stop_duration())
        for T in self.T_GRID + ((pend,) if pend > 0 else ()):
            if T > 0:
                cands.update((T, C) for C in self.C_GRID)
        cands.add(tuple(float(v) for v in rule_action(b, self.th)))
        seeds = self.rng.integers(0, 2**31 - 1, size=self.n_samples)
        best, best_v = None, -np.inf
        for cand in sorted(cands):
            v = 0.0
            for s in seeds:                      # common random numbers
                e = clone(b)
                e.np_random = np.random.default_rng(int(s))
                v += mission_profit(e, cand, self.th)
            if v > best_v:
                best, best_v = cand, v
        return best


# --------------------------------------------------------------------------- #
# GA tuning of the rule
# --------------------------------------------------------------------------- #

def train_episodes(n):
    """(start_hour, seed, soh) for tuning: random times over the record,
    random battery health, seeds disjoint from evaluation."""
    rng = np.random.default_rng(1)
    hours = rng.uniform(0, 8 * 8766.0, n)
    soh = rng.choice((1.0, 0.85, 0.72), n)
    return [(float(h), TRAIN_SEED_BASE + i, float(s)) for i, (h, s) in enumerate(zip(hours, soh))]


def score_rule(th, episodes, env):
    b = env.unwrapped
    tot = 0.0
    for start, seed, soh in episodes:
        b.global_hour = start
        b.Q_t = soh * b.Q_nom
        env.reset(seed=seed)
        tot += mission_profit(b, rule_action(b, th), th)
    return tot / len(episodes)


def tune(a):
    OUT.mkdir(parents=True, exist_ok=True)
    env = make_nn_env(**env_kwargs())
    episodes = train_episodes(a.episodes)
    keys = list(BOUNDS)
    lo = np.array([BOUNDS[k][0] for k in keys], float)
    hi = np.array([BOUNDS[k][1] for k in keys], float)
    rng = np.random.default_rng(a.seed)

    def as_th(x):
        return {k: float(v) for k, v in zip(keys, x)}

    pop = rng.uniform(lo, hi, (a.pop, len(keys)))
    pop[0] = [DEFAULT[k] for k in keys]
    fit = np.array([score_rule(as_th(x), episodes, env) for x in pop])
    print(f"gen 0: best {fit.max():.1f}  default rule {fit[0]:.1f}", flush=True)
    for g in range(1, a.generations + 1):
        elite = pop[np.argsort(fit)[::-1][: a.pop // 4]]
        children = []
        while len(children) < a.pop - len(elite):
            i, j = rng.integers(0, len(elite), 2)
            mask = rng.random(len(keys)) < 0.5            # uniform crossover
            child = np.where(mask, elite[i], elite[j])
            child = child + rng.normal(0, 0.1, len(keys)) * (hi - lo)   # mutation
            children.append(np.clip(child, lo, hi))
        pop = np.vstack([elite, children])
        fit = np.concatenate([fit[np.argsort(fit)[::-1][: a.pop // 4]],
                              [score_rule(as_th(x), episodes, env) for x in children]])
        print(f"gen {g}: best {fit.max():.1f}  mean {fit.mean():.1f}", flush=True)
    best = as_th(pop[int(np.argmax(fit))])
    best["lookahead"] = int(round(best["lookahead"]))
    out = dict(params=best, train_profit_per_mission=float(fit.max()),
               default_train_profit=float(score_rule(DEFAULT, episodes, env)),
               episodes=a.episodes, generations=a.generations, pop=a.pop, seed=a.seed,
               note="profit here includes the failure penalty (raw env reward)")
    (OUT / "rule_ga_params.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def evaluate(a):
    OUT.mkdir(parents=True, exist_ok=True)
    kw = env_kwargs()
    if a.policy == "rule":
        pol = RulePolicy(DEFAULT)
    else:
        th = json.loads((OUT / "rule_ga_params.json").read_text())["params"]
        pol = RulePolicy(th) if a.policy == "rule_ga" else RolloutPolicy(th, a.n_samples)
    t0 = time.time()
    rows = evaluate_year_round(pol, kw, a.episodes_per_month,
                               soh_levels=soh_levels_for(kw), env_hook=pol.bind)
    wall = time.time() - t0
    s = summarise(rows)
    out = dict(policy=a.policy, params=pol.th, env_kwargs=kw,
               final_profit_eur=s["annual"]["profit_eur"],
               final_completion_rate=s["annual"]["completion_rate"],
               year_round=s, episodes=rows, eval_wall_s=wall,
               ms_per_decision=1000.0 * wall / max(1, sum(1 for _ in rows) * 6),
               n_samples=getattr(pol, "n_samples", None))
    (OUT / f"eval_{a.policy}.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"{a.policy}: profit {s['annual']['profit_eur']:.1f} EUR/mission, "
          f"completion {s['annual']['completion_rate']:.3f}, "
          f"by SoH {[round(v['profit_eur'], 1) for v in s['by_soh'].values()]}, {wall:.0f}s")


def summary(a):
    import csv
    rows = []
    for f in sorted(OUT.glob("eval_*.json")):
        d = json.loads(f.read_text())
        s = d["year_round"]
        rows.append(dict(policy=d["policy"], profit=d["final_profit_eur"],
                         completion=d["final_completion_rate"],
                         winter=s["winter"]["profit_eur"], summer=s["summer"]["profit_eur"],
                         **{f"soh_{k}": v["profit_eur"] for k, v in s["by_soh"].items()},
                         ms_per_decision=d.get("ms_per_decision")))
    with (OUT / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "eval", "summary"])
    ap.add_argument("--policy", choices=["rule", "rule_ga", "rollout"])
    ap.add_argument("--episodes", type=int, default=400, help="tune: training episodes")
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_samples", type=int, default=8, help="rollout: noise samples per candidate")
    ap.add_argument("--episodes_per_month", type=int, default=10)
    ap.add_argument("--env_override", type=json.loads, default={},
                    help="EVCorridorEnv settings over the agents' (sensitivity)")
    ap.add_argument("--out", default=None, help="output folder (default ev_baselines/)")
    a = ap.parse_args()
    global OUT
    ENV_OVERRIDE.update(a.env_override)
    if a.out:
        OUT = Path(a.out)
    {"tune": tune, "eval": evaluate, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
