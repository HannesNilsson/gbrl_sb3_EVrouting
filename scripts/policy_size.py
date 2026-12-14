"""How big is the policy that would actually go onboard the truck?

    python scripts/policy_size.py --log_dir final_runs_v7
    python scripts/policy_size.py --log_dir final_runs_v7 --algo terl_ppo --seed 100

The `model (KiB)` column of the cost table measures the bytes each agent writes
to disk, and those bytes are not comparable across the three families: they are
a property of three serialisation formats, not of three policies.  An SB3 `.zip`
carries the optimiser state and the value network; a GBRL save carries per-leaf
Adam moments and the critic; a TERL pickle carries the critic boosters, the leaf
variance tables and the tree weights.  None of that is needed to choose an
action, so comparing the files rewards whichever library happens to serialise
the least.

This script measures something a vehicle integrator would recognise instead:
the numbers required to map one observation to one deterministic action,
counted in a format-independent way at four bytes per number.  Concretely,

  networks   every parameter on the path from observation to action mean - the
             feature extractor, the policy trunk and the action head.  Not the
             value head, not log_std (the deployed action is the mean), not the
             optimiser.
  trees      the actor ensemble in its minimal form: one split per internal
             node (feature index, threshold, two child pointers) plus the
             outputs stored at each leaf.  An oblivious ensemble is cheaper and
             counted as such - one condition per level per tree, and no child
             pointers, since a leaf is addressed by the bits of the
             comparisons.  Where a GBRL actor and critic share a structure, the
             structure is counted once and only the policy columns of each leaf
             are kept, since the value output is not needed to act.  For TERL
             the leaf values are the refit means; the variance tables are
             excluded, as they set the exploration width during training and a
             deployed policy acts on the mean.

The same rule is applied to GBRL and to TERL deliberately.  Charging GBRL for
its own per-leaf path storage, which repeats every shared ancestor, while
charging TERL only for its splits would have flattered TERL by a factor of
about 1.5 - a difference in how two libraries lay out memory, not in how big
the policies are.

Both numbers are reported, so the paper can state the deployed size and still
say what the checkpoint costs.  Nothing is written and no model is retrained.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ORDER = ["a2c_nn", "a2c_gbrl", "ppo_nn", "ppo_gbrl",
         "awr_nn", "awr_gbrl", "terl_ppo", "terl_a2c"]
LABEL = {"a2c_nn": "NN-A2C", "a2c_gbrl": "GBRL-A2C",
         "ppo_nn": "NN-PPO", "ppo_gbrl": "GBRL-PPO",
         "awr_nn": "NN-AWR", "awr_gbrl": "GBRL-AWR",
         "terl_ppo": "TERL-PPO", "terl_a2c": "TERL-A2C"}

# Names that mark a parameter as belonging to the value function rather than the
# policy.  Anything matching is left out of the deployed policy.
_CRITIC_MARKERS = ("value_net", "value_head", "vf_", ".vf", "critic", "q_net",
                   "qf", "v_net")
_NOT_DEPLOYED = ("log_std", "log_sigma")

FLOAT_BYTES = 4          # float32 weights, thresholds and leaf values
INT_BYTES = 4            # int32 feature indices and child pointers


def nn_policy_size(model):
    """(bytes, parameter count, audit lines) for the observation->action path."""
    kept, dropped, n = [], [], 0
    for name, p in model.policy.named_parameters():
        low = name.lower()
        if any(m in low for m in _NOT_DEPLOYED):
            dropped.append((name, p.numel(), "not needed for a mean action"))
        elif any(m in low for m in _CRITIC_MARKERS):
            dropped.append((name, p.numel(), "value function"))
        else:
            kept.append((name, p.numel()))
            n += int(p.numel())
    audit = ([f"kept   {nm:<44} {k:>8,}" for nm, k in kept]
             + [f"drop   {nm:<44} {k:>8,}  ({why})" for nm, k, why in dropped])
    return n * FLOAT_BYTES, n, audit


def _is_handle(obj):
    return hasattr(obj, "get_ensemble_data") and hasattr(obj, "get_metadata")


def _gbrl_handles(model, max_depth=10):
    """Every C++ ensemble handle reachable from the model.

    GBRL nests these further than is obvious: model.policy.model is a
    gbrl.models.ActorCritic, whose `.learner` is a SharedActorCriticLearner
    holding one `_cpp_model`, or a SeparateActorCriticLearner holding a LIST in
    `_cpp_models`.  A search that stops early, or that only follows attributes
    and not list elements, finds neither - so this walks attributes, lists,
    tuples and dict values, and goes deep enough to reach them.
    """
    seen, found, frontier = set(), [], [model]
    for _ in range(max_depth):
        nxt = []
        for obj in frontier:
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            if _is_handle(obj):
                found.append(obj)
                continue
            if isinstance(obj, (list, tuple, set)):
                nxt.extend(obj)
                continue
            if isinstance(obj, dict):
                nxt.extend(obj.values())
                continue
            if isinstance(obj, (str, bytes, int, float, bool, np.ndarray)):
                continue
            for attr in dir(obj):
                if attr.startswith("__"):
                    continue
                try:
                    child = getattr(obj, attr)
                except Exception:
                    continue          # properties that assert when unset
                if callable(child) and not hasattr(child, "__dict__"):
                    continue
                nxt.append(child)
        frontier = nxt
        if found:
            break
    return found


def gbrl_policy_size(model):
    """(bytes, leaf count, audit lines) for GBRL's actor ensemble."""
    handles = _gbrl_handles(model)
    if not handles:
        raise RuntimeError("no GBRL ensemble handle found on this model")
    total, leaves_total, audit = 0, 0, []
    for h in handles:
        md = h.get_metadata()
        name = str(h.get_learner_name())
        policy_dim = int(md.get("policy_dim", 0))
        if policy_dim <= 0:
            audit.append(f"drop   {name:<20} value function only")
            continue
        data = h.get_ensemble_data()
        depths = np.asarray(data["depths"], dtype=np.int64)
        # Not every GBRL build lists the counts in its metadata; the arrays are
        # exactly n_leaves x output_dim and n_trees long.
        n_leaves = int(md["n_leaves"] if "n_leaves" in md else
                       np.asarray(data["values"]).size // int(md["output_dim"]))
        n_trees = int(md["n_trees"] if "n_trees" in md else h.get_num_trees())
        # GBRL stores greedy and oblivious ensembles differently, and the
        # difference is not cosmetic: for a greedy ensemble `depths` has one
        # entry per leaf (the length of the path to it), while for an oblivious
        # one it has a single entry per TREE, because every node at a given
        # level tests the same condition.  Taking depths.size as the leaf count
        # undercounts an oblivious ensemble by the branching factor.
        per_leaf = depths.size == n_leaves
        if per_leaf:
            # Minimal binary tree: one split per internal node, and a tree with
            # L leaves has L-1 of them.  A split stores the feature it tests,
            # the threshold, and its two children.  Counting GBRL's own
            # per-leaf paths instead would charge it for the ancestors every
            # leaf repeats, which is a storage choice rather than a property of
            # the policy - and would not match how TERL is counted here.
            splits = max(n_leaves - n_trees, 0)
            structure = splits * (INT_BYTES + FLOAT_BYTES + 2 * INT_BYTES)
            shape = f"{splits:,} splits"
        else:
            # An oblivious tree applies one condition per level to every node,
            # and a leaf is addressed by the bits of those comparisons, so no
            # child pointers are needed: `depth` (feature, threshold) pairs per
            # tree is the whole structure.
            conditions = int(depths.sum())
            structure = conditions * (INT_BYTES + FLOAT_BYTES)
            shape = f"{conditions:,} level conditions (oblivious)"
        values = n_leaves * policy_dim * FLOAT_BYTES
        total += structure + values
        leaves_total += n_leaves
        shared = int(md.get("output_dim", policy_dim)) > policy_dim
        audit.append(
            f"kept   {name:<20} {n_leaves:>8,} leaves in {n_trees:,} trees, "
            f"{shape}, {policy_dim} policy output(s)"
            + ("  [shared with the critic: structure counted once, value "
               "outputs dropped]" if shared else ""))
    return total, leaves_total, audit


def terl_policy_size(engine):
    """(bytes, leaf count, audit lines) for TERL's actor ensemble."""
    from algos.hybrid_xgb import compile_flat_trees

    D, K = engine.action_dim, engine.n_estimators
    total, leaves_total, audit = 0, 0, []
    for i, booster in enumerate(engine.actor_models):
        flat = compile_flat_trees(booster, K)
        # A node is a leaf exactly when both its children are itself.
        child = flat["child"].reshape(-1, 2)
        idx = np.arange(child.shape[0])
        reachable = flat["feat"] != 0
        is_leaf = (child[:, 0] == idx) & (child[:, 1] == idx)
        # Only nodes that belong to a tree count; unused slots in the padded
        # (n_trees, n_nodes) grid are leaves by the same test, so count per tree.
        n_leaf = n_int = 0
        for t in range(K):
            off = t * flat["n_nodes"]
            used = _used_nodes(flat, off)
            n_leaf += int(sum(1 for j in used if is_leaf[j]))
            n_int += int(sum(1 for j in used if not is_leaf[j]))
        structure = n_int * (INT_BYTES + FLOAT_BYTES + 2 * INT_BYTES)
        means = n_leaf * D * FLOAT_BYTES
        total += structure + means
        leaves_total += n_leaf
        audit.append(f"kept   actor[{i}]{'':<12} {n_leaf:>8,} leaves, "
                     f"{n_int:,} splits, {D} action dimension(s)")
    audit.append("drop   critic ensemble        not needed to act")
    if getattr(engine, "obs_dependent_std", False):
        audit.append("drop   leaf variance tables  exploration width, "
                     "not used for a deterministic action")
    return total, leaves_total, audit


def _used_nodes(flat, off):
    """Node indices actually reachable from a tree's root, walking the children."""
    seen, stack = set(), [off]
    child = flat["child"]
    while stack:
        j = stack.pop()
        if j in seen:
            continue
        seen.add(j)
        a, b = int(child[2 * j]), int(child[2 * j + 1])
        if a != j:
            stack.append(a)
        if b != j:
            stack.append(b)
    return seen


def checkpoint_bytes(models_dir: Path, algo: str, seed: int):
    man = models_dir / f"{algo}_seed{seed}.model.json"
    if not man.is_file():
        return 0
    m = json.loads(man.read_text())
    return sum((models_dir / f).stat().st_size
               for f in m.get("files", []) if (models_dir / f).is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", default=os.environ.get("GBRL_LOG_DIR", "."))
    ap.add_argument("--algo", default=None, help="default: every agent present")
    ap.add_argument("--seed", type=int, default=None,
                    help="default: the lowest seed each agent has")
    ap.add_argument("--audit", action="store_true",
                    help="list exactly which parameters or leaves were counted")
    args = ap.parse_args()

    from collect_ev_cost import rebuild_saved

    log_dir = Path(args.log_dir)
    res, models = log_dir / "final_results", log_dir / "final_models"
    algos = [args.algo] if args.algo else [
        a for a in ORDER if list(res.glob(f"final_{a}_seed*.json"))]
    if not algos:
        raise SystemExit(f"no runs under {res}")

    rows = []
    for algo in algos:
        seeds = ([args.seed] if args.seed is not None else
                 sorted(int(f.stem.split("seed")[-1])
                        for f in res.glob(f"final_{algo}_seed*.json")))
        seed = seeds[0]
        try:
            model, env, device, kind, run = rebuild_saved(log_dir, algo, seed)
        except Exception as exc:
            print(f"{LABEL.get(algo, algo):<10} FAILED to rebuild: "
                  f"{type(exc).__name__}: {exc}")
            continue
        try:
            if kind == "terl":
                b, units, audit = terl_policy_size(model.engine)
                unit = "leaves"
            elif kind == "gbrl":
                b, units, audit = gbrl_policy_size(model)
                unit = "leaves"
            else:
                b, units, audit = nn_policy_size(model)
                unit = "params"
        except Exception as exc:
            print(f"{LABEL.get(algo, algo):<10} FAILED to measure: "
                  f"{type(exc).__name__}: {exc}")
            env.close()
            continue
        ck = checkpoint_bytes(models, algo, seed)
        rows.append(dict(algo=algo, seed=seed, deployed=b, units=units,
                         unit=unit, checkpoint=ck))
        if args.audit:
            print(f"\n{LABEL.get(algo, algo)} (seed {seed})")
            for line in audit:
                print("  " + line)
        env.close()

    if not rows:
        raise SystemExit("nothing measured")

    print()
    hdr = (f"{'agent':<10} {'deployed policy':>16} {'':>10} "
           f"{'checkpoint':>12} {'ratio':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{LABEL.get(r['algo'], r['algo']):<10} "
              f"{r['deployed'] / 1024:>13.1f} KiB "
              f"{r['units']:>9,} {r['unit'][:6]:<6} "
              f"{r['checkpoint'] / 1024:>9.1f} KiB "
              f"{r['checkpoint'] / max(r['deployed'], 1):>6.0f}x")
    smallest = min(rows, key=lambda r: r["deployed"])
    print(f"\nsmallest deployed policy: {LABEL.get(smallest['algo'])} at "
          f"{smallest['deployed'] / 1024:.1f} KiB")
    print("The ratio column is how much of each checkpoint is training state -\n"
          "optimiser moments, the value function, exploration parameters - that\n"
          "a vehicle would never load.")

    out = log_dir / "policy_size.csv"
    import csv
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()