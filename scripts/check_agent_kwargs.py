"""Check that each agent's search space maps to arguments its class accepts.

    python scripts/check_agent_kwargs.py
    python scripts/check_agent_kwargs.py --algo awr_nn

Runs no training: it samples a configuration, builds the constructor kwargs, and
compares them against the class signature (following **kwargs up the MRO).  A
wrong keyword name fails identically on every trial, so catching it here costs
seconds instead of an entire array task.
"""
import argparse, inspect, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from scripts.tune_ev_truck import (ALGOS, NN_ALGOS, sample_params,
                                   algo_kwargs_for, _load_algos,
                                   resolve_policy, env_count_for,
                                   FORCE_SINGLE_ENV)

ap = argparse.ArgumentParser()
ap.add_argument("--algo", default=None, choices=ALGOS)
ap.add_argument("--num_envs", type=int, default=8)
ap.add_argument("--signature", action="store_true",
                help="Print each class's accepted constructor arguments and its "
                     "policy_aliases, instead of checking. Use this to build a "
                     "search space from what the class actually takes rather "
                     "than from the CLI flags in experiments/gym/*.sh - those "
                     "are train.py flags, which config/args.py remaps before "
                     "construction, so they are NOT constructor argument names.")
a = ap.parse_args()

# Kwargs that are legitimately absorbed by a class's **kwargs rather than named
# in its signature.  Hybrid_XGB reads `verbose` from **kwargs; `seed` is applied
# by set_seed() before construction; `device` is meaningless for XGBoost.  These
# are intended, so flagging them hides the real problems.
BENIGN_SWALLOWED = {"device", "seed", "verbose", "tensorboard_log"}

registry = _load_algos()
targets = [a.algo] if a.algo else ALGOS
bad = 0

for algo in targets:
    if algo not in registry:
        print(f"{algo:10s} SKIP  (class could not be imported)")
        continue
    cls = registry[algo]

    # Collect accepted names across the MRO, since these classes chain **kwargs
    # to their base (e.g. PPO_GBRL -> OnPolicyAlgorithm -> BaseAlgorithm).
    accepted, takes_kwargs = set(), False
    for k in cls.__mro__:
        init = k.__dict__.get("__init__")
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (ValueError, TypeError):
            continue
        for name, prm in sig.parameters.items():
            if name in ("self", "args"):
                continue
            if prm.kind is inspect.Parameter.VAR_KEYWORD:
                takes_kwargs = True
            else:
                accepted.add(name)

    if a.signature:
        print(f"\n=== {algo}  ({cls.__module__}.{cls.__name__}) ===")
        aliases = getattr(cls, "policy_aliases", None) or {}
        print(f"  policy_aliases: {sorted(aliases) if aliases else '(none)'}")
        print(f"  accepts **kwargs: {takes_kwargs}")
        print("  accepted arguments:")
        for n in sorted(accepted):
            print(f"    {n}")
        continue

    study = optuna.create_study(direction="maximize")
    n_envs = env_count_for(algo, a.num_envs)
    p = sample_params(study.ask(), algo, n_envs)
    kw = algo_kwargs_for(algo, p, 0, "cpu", 0, cls=cls)
    unknown = sorted(k for k in kw if k not in accepted)
    benign = [k for k in unknown if k in BENIGN_SWALLOWED]
    unknown = [k for k in unknown if k not in BENIGN_SWALLOWED]

    # A policy string is resolved through the class's own policy_aliases, so an
    # invalid one raises at construction, not at import.  Check it here: this is
    # what cost the awr_nn task all 40 of its trials.
    policy_note = ""
    pol = kw.get("policy")
    if not isinstance(pol, str):
        # A policy class bypasses the alias registry entirely, which is how
        # awr_nn must be passed - there is no string alias for AWRPolicy.
        policy_note = f", policy={getattr(pol, '__name__', pol)} (class)"
    elif algo in NN_ALGOS:
        aliases = getattr(cls, "policy_aliases", None) or {}
        if aliases and pol not in aliases:
            bad += 1
            print(f"{algo:10s} FAIL  policy {pol!r} not in policy_aliases")
            print(f"             available: {sorted(aliases)}")
            continue
        policy_note = f", policy={pol!r}"

    # A class whose `_init_setup_model` defaults to False is constructed but
    # never set up; the failure surfaces later as a missing rollout_buffer.
    setup_note = ""
    for k in cls.__mro__:
        init = k.__dict__.get("__init__")
        if init is None:
            continue
        try:
            prm = inspect.signature(init).parameters.get("_init_setup_model")
        except (ValueError, TypeError):
            continue
        if prm is not None:
            if kw.get("_init_setup_model") is not True:
                bad += 1
                print(f"{algo:10s} FAIL  accepts _init_setup_model "
                      f"(default {prm.default}) but it is not being passed")
            else:
                setup_note = ", _init_setup_model=True"
            break

    if not unknown:
        extra = f", {len(benign)} via **kwargs" if benign else ""
        if algo in FORCE_SINGLE_ENV:
            extra += ", num_envs forced to 1"
        print(f"{algo:10s} OK    ({len(kw)} kwargs{policy_note}{setup_note}{extra})")
    else:
        # **kwargs means they are swallowed rather than raising - which is worse,
        # because the setting silently has no effect.
        bad += 1
        how = "SWALLOWED by **kwargs (silently ignored!)" if takes_kwargs \
              else "WILL RAISE TypeError"
        print(f"{algo:10s} FAIL  {how}")
        for u in unknown:
            print(f"             unknown kwarg: {u}")

sys.exit(1 if bad else 0)