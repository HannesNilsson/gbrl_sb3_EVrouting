"""Saving and loading trained ev_truck agents, for every agent family.

Three families, three formats:

  sb3    a2c_nn, ppo_nn, awr_nn        SB3's model.save -> <path>.zip
  terl   terl_ppo, terl_a2c            Hybrid_XGB.save  -> <path> (pickle of
                                       the XGBoost boosters and leaf state)
  gbrl   a2c_gbrl, ppo_gbrl, awr_gbrl  gbrl ActorCritic.save_learner ->
                                       <path>*.gbrl_model + <path>.gbrl_meta,
                                       plus <path>_log_std.pt

The GBRL agents' own save() calls `policy.model.save_model(path)`, which the
installed gbrl package does not have (its ActorCritic exposes save_learner /
load_learner), so those agents are saved through the gbrl API directly.  Their
policy std is a torch parameter outside the tree ensemble and is saved
alongside it.

Every save writes <path>.model.json recording which format was used, so the
loader never has to guess.  Loading always goes into a freshly constructed
agent (built exactly as the run built it), and `verify` checks that the loaded
agent reproduces the trained agent's actions - a save that "succeeds" but does
not round-trip is reported, not trusted.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np


def _kind(model) -> str:
    from stable_baselines3.common.base_class import BaseAlgorithm
    ac = getattr(getattr(model, "policy", None), "model", None)
    if ac is not None and hasattr(ac, "save_learner"):
        return "gbrl"
    if hasattr(model, "load_weights"):
        return "terl"
    if isinstance(model, BaseAlgorithm):
        return "sb3"
    raise TypeError(f"don't know how to save {type(model).__name__}")


def save_model(model, path) -> dict:
    """Save `model` to `path` (no extension); returns the manifest written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = _kind(model)
    # gbrl prints a line per save; at one checkpoint per evaluation stage that
    # would bury the learning curve in the job log.
    with contextlib.redirect_stdout(io.StringIO()):
        if kind == "gbrl":
            import torch
            model.policy.model.save_learner(str(path))
            files = sorted(p.name for p in path.parent.glob(path.name + "*")
                           if p.suffix in (".gbrl_model", ".gbrl_meta"))
            log_std = getattr(model.policy, "log_std", None)
            if log_std is not None:
                torch.save(log_std.detach().cpu(), f"{path}_log_std.pt")
                files.append(f"{path.name}_log_std.pt")
        elif kind == "terl":
            model.save(str(path))
            files = [path.name]
        else:
            model.save(str(path))
            files = [path.name + ".zip"]
    manifest = {"kind": kind, "class": type(model).__name__, "files": files,
                "num_timesteps": int(getattr(model, "num_timesteps", 0))}
    Path(f"{path}.model.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def has_saved_model(path) -> bool:
    return path is not None and Path(f"{path}.model.json").is_file()


def _trim_gbrl_capacity(src: Path, dst: Path):
    """Copy a .gbrl_model file with its reserved capacity cut to what is used.

    GBRL 1.1.6 allocates a loaded ensemble at its maximum size, and computes
    max_leaves * max_depth * MAX_CHAR_SIZE in 32-bit ints.  GPU-trained greedy
    trees of depth 5 reserve 250k * 2^5 leaves, so that overflows (5.1e9) and
    the load writes past the buffer and segfaults.  The trees in the file are
    intact; only the capacity recorded in its header has to change.

    Header: 24-byte serializationHeader, then ensembleMetaData, which starts
    with int32 n_leaves, n_trees, max_trees, max_leaves.
    """
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as fh:
        fh.seek(24)
        n_leaves, n_trees, max_trees, max_leaves = struct.unpack("<4i", fh.read(16))
        if not (0 <= n_leaves <= max_leaves and 0 <= n_trees <= max_trees):
            raise ValueError(f"{src}: unexpected GBRL header "
                             f"{(n_leaves, n_trees, max_trees, max_leaves)}")
        fh.seek(32)
        fh.write(struct.pack("<2i", min(max_trees, n_trees + 1),
                             min(max_leaves, n_leaves + 64)))


def _load_gbrl(ac_cls, path: Path, device):
    with tempfile.TemporaryDirectory(prefix="gbrl_load_") as tmp:
        for name in (path.name, f"{path.name}_policy", f"{path.name}_value"):
            src = path.parent / f"{name}.gbrl_model"
            if src.is_file():
                _trim_gbrl_capacity(src, Path(tmp) / src.name)
        meta = path.parent / f"{path.name}.gbrl_meta"
        if meta.is_file():
            shutil.copyfile(meta, Path(tmp) / meta.name)
        return ac_cls.load_learner(str(Path(tmp) / path.name), device)


def load_into(model, path, device="cpu"):
    """Load the saved weights at `path` into a freshly constructed `model`."""
    path = Path(path)
    manifest = json.loads(Path(f"{path}.model.json").read_text())
    kind = manifest["kind"]
    if kind == "gbrl":
        import torch
        ac_cls = type(model.policy.model)
        with contextlib.redirect_stdout(io.StringIO()):
            model.policy.model = _load_gbrl(ac_cls, path, device)
        std_file = Path(f"{path}_log_std.pt")
        if std_file.is_file() and getattr(model.policy, "log_std", None) is not None:
            saved = torch.load(std_file, map_location="cpu")
            with torch.no_grad():
                model.policy.log_std.copy_(saved.to(model.policy.log_std.device))
    elif kind == "terl":
        model.load_weights(str(path))
    else:
        model.set_parameters(str(path) + ".zip", exact_match=True, device=device)
    return model


def probe_observations(env_kwargs, n=64, seed=12345):
    """A fixed batch of realistic observations for comparing two agents."""
    from env.EVCorridorEnv import make_nn_env
    env = make_nn_env(**dict(env_kwargs, seed=seed))
    obs, _ = env.reset(seed=seed)
    out = []
    rng = np.random.default_rng(seed)
    while len(out) < n:
        out.append(obs)
        obs, _, term, trunc, _ = env.step(rng.uniform(-1, 1, size=2))
        if term or trunc:
            obs, _ = env.reset()
    return np.asarray(out, dtype=np.float32)


def _actions(model, obs):
    out = model.predict(obs, deterministic=True)
    act = out[0] if isinstance(out, tuple) else out
    return np.asarray(act, dtype=np.float64)


def verify(trained, loaded, obs, atol=1e-4):
    """(ok, max_abs_diff) between the two agents' deterministic actions."""
    a, b = _actions(trained, obs), _actions(loaded, obs)
    diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
    return diff <= atol, diff