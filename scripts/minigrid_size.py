#!/usr/bin/env python
"""Deployed policy size of the MiniGrid agents, by scripts/policy_size.py's rule.

The MiniGrid runs (scripts/minigrid_bench.py) kept no models, but no size here
needs one.  Every map has the same 7 actions and each agent sees the same
encoding on every map, so

  NN     the size is fixed by the architecture: counted on a freshly built model.
  TERL   7 x K trees of the tuned depth, whatever the map or budget: counted on
         the actor of a short run's first rebuild (and its full-tree bound).
  GBRL   one tree per boosting step, and the step count is fixed by the settings
         and by how far a run got: the bytes per tree come from a short run,
         the trees per environment step are checked on it, and the total is
         that rate times the steps each run reached (its curve's last step).

Counting rule (policy_size.py): 4 bytes per number on the observation-to-action
path.  Network: actor parameters only.  Trees: per split the feature, the test
and two child pointers (oblivious: feature and test per level, no pointers),
per leaf the policy outputs.  Discrete TERL has one tree per action per round,
so each leaf holds one value.  A TERL categorical split stores its category set
as a bit mask over the feature's codes (198 for a cell, 4 for the direction, 12
for a mission word); GBRL's categorical test is equality with one category,
counted like a threshold.

    python scripts/minigrid_size.py measure --agents terl_ppo --out minigrid_size
    python scripts/minigrid_size.py table --out minigrid_size
"""
import argparse
import glob
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

ENV = "MiniGrid-DoorKey-5x5-v0"
AGENTS = ["ppo_nn", "a2c_nn", "awr_nn", "terl_ppo", "terl_a2c",
          "ppo_gbrl", "a2c_gbrl", "awr_gbrl"]
# environment steps of the short run: enough for TERL's first rebuild
# (awr_update_freq 10,000) and for a few hundred GBRL trees
SHORT = {"terl_ppo": 20_000, "terl_a2c": 20_000, "ppo_gbrl": 8_192,
         "a2c_gbrl": 12_800, "awr_gbrl": 6_000}
B = 4                                       # bytes per number


def n_codes(feature, n_cells):
    from env.minigrid_obs import N_COLOR, N_OBJ, N_STATE, _OBJ_CODE
    if feature < n_cells:
        return N_OBJ * N_COLOR * N_STATE
    if feature == n_cells:
        return 4
    return max(len(_OBJ_CODE), 6) + 1


def terl_size(engine, n_cells):
    """Bytes of the discrete actor, measured and with every tree full."""
    from policy_size import _used_nodes
    assert engine.discrete and len(engine.actor_models) == 1
    engine._ensure_flat()
    flat = engine._flat_actor[0]
    child = flat["child"].reshape(-1, 2)
    is_cat = flat.get("is_cat")
    n_trees, splits, cat_splits, leaves, by = len(flat["offsets"]), 0, 0, 0, 0
    for off in flat["offsets"]:
        for j in _used_nodes(flat, int(off)):
            if child[j, 0] == j:
                leaves += 1
                by += B                                     # one value
            elif is_cat is not None and is_cat[j]:
                cat_splits += 1
                words = -(-n_codes(int(flat["feat"][j]), n_cells) // 32)
                by += 3 * B + 4 * words                     # feature, 2 children, mask
            else:
                splits += 1
                by += 4 * B                                 # feature, threshold, 2 children
    d = int(engine.actor_params["max_depth"])
    worst_split = 3 * B + 4 * -(-n_codes(0, n_cells) // 32)
    full = n_trees * ((2 ** d - 1) * worst_split + 2 ** d * B)
    return dict(trees=n_trees, splits=splits, cat_splits=cat_splits, leaves=leaves,
                bytes=by, bytes_full_trees=full, depth=d)


def measure(agent, out):
    from minigrid_bench import budget, build, load_terl_params
    from utils.helpers import set_seed
    set_seed(100)
    terl = load_terl_params(agent, ROOT / "minigrid_tune") if agent.startswith("terl") else None
    model, kw, n_envs = build(agent, ENV, 100, budget(ENV), terl, device="cpu")
    res = dict(agent=agent, env=ENV, n_envs=n_envs)
    t0 = time.time()
    if agent.endswith("_nn"):
        from policy_size import nn_policy_size
        by, n, audit = nn_policy_size(model)
        res.update(bytes=by, params=n, audit=audit)
    elif agent.startswith("terl"):
        model.learn(total_timesteps=SHORT[agent])
        assert model.engine.actor_models is not None, "no rebuild yet"
        # MiniGridCodeObs: the cells, then the direction, then 4 mission codes
        n_cells = int(model.env.observation_space.shape[0]) - 5
        res.update(terl_size(model.engine, n_cells), short_steps=SHORT[agent])
    else:
        from policy_size import _gbrl_handles, gbrl_policy_size
        model.learn(total_timesteps=SHORT[agent], progress_bar=False)
        by, leaves, audit = gbrl_policy_size(model)
        hs = [h for h in _gbrl_handles(model) if int(h.get_metadata().get("policy_dim", 0)) > 0]
        trees = sum(int(h.get_num_trees()) for h in hs)
        steps = int(model.num_timesteps)
        res.update(bytes=by, trees=trees, leaves=leaves, audit=audit, short_steps=steps,
                   trees_per_step=trees / steps, bytes_per_tree=by / trees,
                   planned_trees_1M=kw["policy_kwargs"]["tree_optimizer"]
                   ["policy_optimizer"].get("T"))
    res["wall_s"] = time.time() - t0
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{agent}.json").write_text(json.dumps(res, indent=2, default=str))
    print(agent, {k: v for k, v in res.items() if k != "audit"}, flush=True)


def steps_reached(agent):
    """Mean last curve step per map."""
    import pandas as pd
    by = {}
    for f in glob.glob(str(ROOT / f"minigrid_final/results/curve_{agent}_*.csv")):
        env = re.search(r"MiniGrid-(.*)_seed", f).group(1)
        c = pd.read_csv(f)
        if len(c):
            by.setdefault(env, []).append(int(c.step.iloc[-1]))
    return {e: float(np.mean(v)) for e, v in by.items()}


def table(out):
    from policy_size import LABEL
    rows = []
    for agent in AGENTS:
        f = Path(out) / f"{agent}.json"
        if not f.is_file():
            print(f"{agent}: not measured")
            continue
        r = json.loads(f.read_text())
        if agent.endswith("_nn"):
            rows.append((agent, "all maps", r["bytes"], f"{r['params']:,} parameters"))
        elif agent.startswith("terl"):
            rows.append((agent, "all maps", r["bytes"],
                         f"{r['trees']:,} trees, depth {r['depth']}, {r['splits'] + r['cat_splits']:,} "
                         f"splits ({r['cat_splits']:,} categorical); full trees "
                         f"{r['bytes_full_trees'] / 1024:,.0f} KiB"))
        else:
            reached = steps_reached(agent)
            groups = {}
            for env, s in reached.items():
                groups.setdefault(round(s / 1e4) / 100, []).append(env)
            for s, envs in sorted(groups.items()):
                trees = r["trees_per_step"] * s * 1e6
                rows.append((agent, f"{s:.2f}M steps ({len(envs)} maps)",
                             trees * r["bytes_per_tree"],
                             f"~{trees:,.0f} trees ({r['bytes_per_tree']:.0f} B each, "
                             f"{r['trees_per_step'] * 1e3:.3f} per 1k steps)"))
    print(f"{'agent':10}{'budget':24}{'KiB':>10}  model")
    for agent, where, by, note in rows:
        print(f"{LABEL[agent]:10}{where:24}{by / 1024:10,.0f}  {note}")
    with open(Path(out) / "minigrid_size.csv", "w") as fh:
        fh.write("agent,budget,kib,model\n")
        for agent, where, by, note in rows:
            fh.write(f"{agent},{where},{by / 1024:.1f},\"{note}\"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["measure", "table"])
    ap.add_argument("--agents", nargs="*", default=AGENTS)
    ap.add_argument("--out", default="minigrid_size")
    a = ap.parse_args()
    if a.stage == "measure":
        for agent in a.agents:
            measure(agent, a.out)
    else:
        table(a.out)


if __name__ == "__main__":
    main()
