#!/usr/bin/env python
"""Decision time of all agents as compiled C code, on the same CPU core.

The latency tables time each agent through its own library: the networks through
PyTorch, GBRL through its C++ module, TERL through a numpy tree walk.  On single
observations much of that is library overhead rather than the policy.  Here each
saved policy is reduced to plain arrays and run by scripts/compiled_policies.c,
one observation at a time on one thread, so what is left is the policy itself.

  extract  load each saved model, time model.predict, store arrays + reference
           actions (parallel; the timed part holds a lock so only one runs)
  time     check the C output against those actions, then time it (serial)

  python scripts/compiled_latency.py extract --out compiled_latency --workers 16

ev_truck_discrete is the discrete-charging EV-truck (37 actions, final_runs_discrete):
the C code computes every action's score and takes the first largest, as the
libraries' deterministic predict does.  An action that differs from the library's
counts as a mismatch unless the C code's two best scores are within
TIE of each other (float32 here against float64 in TERL).
  python scripts/compiled_latency.py time    --out compiled_latency
"""
import argparse
import csv
import ctypes as C
import fcntl
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ALGOS = ["ppo_nn", "a2c_nn", "awr_nn", "ppo_gbrl", "a2c_gbrl", "awr_gbrl",
         "terl_ppo", "terl_a2c"]
ENVS = ["ev_truck", "HalfCheetah-v4", "Walker2d-v4", "ev_truck_discrete"]
FMAX = np.finfo(np.float32).max
TIE = 1e-4          # discrete: score gap below which the two best count as tied


# --------------------------------------------------------------- extraction
def mlp_arrays(model):
    """Weights of the observation -> mean action path, in order."""
    import torch
    pol = model.policy
    if hasattr(pol, "mlp_extractor"):
        seq = list(pol.mlp_extractor.policy_net) + [pol.action_net]
    else:                                                       # AWR's actor
        actor = pol.actor
        trunk = [m for m in actor.children() if isinstance(m, torch.nn.Sequential)]
        assert len(trunk) == 1, actor
        seq = list(trunk[0]) + [actor.action_net]
    lin = [m for m in seq if isinstance(m, torch.nn.Linear)]
    acts = {type(m).__name__ for m in seq if not isinstance(m, torch.nn.Linear)}
    assert len(acts) == 1 and acts <= {"ReLU", "Tanh"}, acts
    W = [m.weight.detach().cpu().numpy() for m in lin]
    b = [m.bias.detach().cpu().numpy() for m in lin]
    if pol.squash_output and hasattr(pol.action_space, "low"):
        # SB3 then maps [-1, 1] onto the action range instead of clipping; that
        # is linear, so it can be part of the last layer (Box actions only)
        lo, hi = pol.action_space.low, pol.action_space.high
        W[-1] = W[-1] * ((hi - lo) / 2)[:, None]
        b[-1] = b[-1] * (hi - lo) / 2 + (hi + lo) / 2
    return dict(kind=0, act=int(acts == {"Tanh"}),
                width=np.array([lin[0].in_features] + [m.out_features for m in lin]),
                w=np.concatenate([x.ravel() for x in W]), b=np.concatenate(b))


def pack_binary(trees):
    """[(feat, thr, left, right, leaf)] per tree -> one node array.

    Siblings are adjacent, nodes breadth first, leaves numbered in that order.
    Returns the arrays and, per packed leaf, the caller's leaf label.
    """
    thr, left, feat, leaf, root, label, depth = [], [], [], [], [], [], 0
    for t in trees:
        root.append(len(thr))
        thr.append(0.); left.append(0); feat.append(0); leaf.append(-1)
        queue = [(t, len(thr) - 1, 0)]
        for node, j, d in queue:                    # grows while iterating
            if not isinstance(node, tuple):
                thr[j], left[j], leaf[j] = FMAX, j, len(label)
                label.append(node)
                depth = max(depth, d)
                continue
            f, c, lo, hi = node
            k = len(thr)
            thr += [0., 0.]; left += [0, 0]; feat += [0, 0]; leaf += [-1, -1]
            thr[j], left[j], feat[j] = c, k, f
            queue += [(lo, k, d + 1), (hi, k + 1, d + 1)]
    nodes = np.zeros(len(thr), dtype=[("thr", "<f4"), ("left", "<i4"),
                                      ("feat", "<i4"), ("leaf", "<i4")])
    nodes["thr"], nodes["left"], nodes["feat"], nodes["leaf"] = thr, left, feat, leaf
    return dict(kind=1, nodes=nodes, root=np.array(root, np.int32), depth=depth), label


def terl_arrays(engine):
    assert engine.shared_tree_structure and engine._ensure_flat()
    flat = engine._flat_actor[0]
    assert flat["is_cat"] is None
    ch = flat["child"].reshape(-1, 2)

    def build(j):
        if ch[j, 0] == j:
            return int(j)
        # XGBoost keeps thresholds as float32; the flat copy holds the decimal
        return (int(flat["feat"][j]), float(np.float32(flat["thr"][j])),
                build(ch[j, 0]), build(ch[j, 1]))

    out, label = pack_binary([build(o) for o in flat["offsets"]])
    label = np.array(label)
    t, nid = label // flat["n_nodes"], label % flat["n_nodes"]
    vals = np.stack([np.asarray(engine.actor_leaf_means[d])[t, nid]
                     for d in range(engine.action_dim)], axis=1)
    out.update(values=vals.astype(np.float32),
               bias=np.full(engine.action_dim, float(engine.actor_params["base_score"])))
    return out


def terl_discrete_arrays(engine):
    """One booster with a tree per action per round; scalar leaves."""
    assert engine.discrete and engine._ensure_flat()
    flat = engine._flat_actor[0]
    assert flat["is_cat"] is None, "categorical splits are not supported"
    ch = flat["child"].reshape(-1, 2)

    def build(j):
        if ch[j, 0] == j:
            return int(j)
        return (int(flat["feat"][j]), float(np.float32(flat["thr"][j])),
                build(ch[j, 0]), build(ch[j, 1]))

    n_trees = len(flat["offsets"])
    assert n_trees == engine._n_actor_trees()
    action, rnd = np.full(n_trees, -1), np.full(n_trees, -1)
    for c, cols in enumerate(engine._class_cols):       # booster tree of (c, r)
        action[np.asarray(cols)], rnd[np.asarray(cols)] = c, np.arange(len(cols))
    assert (action >= 0).all()
    out, label = pack_binary([build(o) for o in flat["offsets"]])
    label = np.array(label)
    t, nid = label // flat["n_nodes"], label % flat["n_nodes"]
    nid = np.minimum(nid, engine._n_leaf_slots - 1)      # as TERL's own lookup
    lm = np.asarray(engine.actor_leaf_means)
    out.update(values=lm[action[t], rnd[t], nid].astype(np.float32),
               bias=np.asarray(engine._actor_base, np.float32),
               tout=action.astype(np.int32))
    return out


def gbrl_arrays(model):
    from policy_size import _gbrl_handles
    h = [h for h in _gbrl_handles(model) if int(h.get_metadata().get("policy_dim", 0)) > 0]
    assert len(h) == 1, len(h)
    h = h[0]
    e = {k: (np.asarray(v) if v is not None else None)
         for k, v in h.get_ensemble_data().items()}
    D = int(h.get_metadata()["policy_dim"])
    n_leaves, n_trees = len(e["values"]), len(e["tree_indices"])
    lr = np.full(D, np.nan)
    for o in h.get_optimizers():
        assert o["algo"] == "SGD" and o["scheduler_func"] == "Const", o
        lr[o["start_idx"]:o["stop_idx"]] = o["init_lr"]
    assert np.isfinite(lr).all()
    # one row of conditions per leaf (greedy) or per tree (oblivious); slots
    # beyond a row's own depth are unused
    used = np.arange(e["is_numerics"].shape[1])[None, :] < e["depths"][:, None]
    assert e["is_numerics"][used].all(), "categorical splits are not supported"
    # GBRL tests x > c; on float32 that is x >= the next float after c
    thr = np.nextafter(e["feature_values"].astype(np.float32), np.float32(np.inf))
    # ... except that the float after 0 is denormal, and -ffast-math reads that as
    # 0, which would send observations of exactly 0 down the wrong branch
    tiny = np.finfo(np.float32).tiny
    thr[(thr > 0) & (thr < tiny)] = tiny
    feat, dep, first = e["feature_indices"], e["depths"], e["tree_indices"]
    vals = (-lr * e["values"][:, :D]).astype(np.float32)
    bias = e["bias"][:D].astype(np.float32)
    if len(dep) == n_trees and len(thr) == n_trees:              # oblivious
        L = max(int(dep.max()), 1)
        cthr, cfeat = np.full((n_trees, L), FMAX, np.float32), np.zeros((n_trees, L), np.int32)
        for t in range(n_trees):
            k = int(dep[t])               # GBRL's first condition is the top bit
            cthr[t, :k], cfeat[t, :k] = thr[t, :k][::-1], feat[t, :k][::-1]
        return dict(kind=2, cthr=cthr, cfeat=cfeat, root=first.astype(np.int32),
                    tdepth=dep.astype(np.int32), depth=L, values=vals, bias=bias)
    direc = e["inequality_directions"].astype(bool)

    def build(ids, d):
        """Rebuild the tree from its leaves' root-to-leaf conditions."""
        if len(ids) == 1:
            assert dep[ids[0]] == d
            return int(ids[0])
        f, c = feat[ids[0], d], thr[ids[0], d]
        assert all(feat[i, d] == f and thr[i, d] == c for i in ids)
        return (int(f), float(c), build([i for i in ids if not direc[i, d]], d + 1),
                build([i for i in ids if direc[i, d]], d + 1))

    ends = np.append(first[1:], n_leaves)
    out, label = pack_binary([build(list(range(a, b)), 0) for a, b in zip(first, ends)])
    out.update(values=vals[np.array(label)], bias=bias)
    return out


def extract_one(job):
    env_name, algo, seed, out, n_obs, ev_dir, cont_dir, ev_discrete_dir = job
    warnings.filterwarnings("ignore")
    # before torch, which would otherwise bring in the login node's old libstdc++
    from tune_ev_truck import _load_algos
    _load_algos()
    from collect_ev_cost import pin_threads, rebuild_saved
    dst = Path(out) / "arrays" / f"{env_name}_{algo}_seed{seed}.npz"
    if dst.is_file():
        return f"{env_name} {algo} {seed}: already extracted"
    if env_name in ("ev_truck", "ev_truck_discrete"):
        from ev_models import probe_observations
        src = ev_dir if env_name == "ev_truck" else ev_discrete_dir
        model, env, dev, kind, run = rebuild_saved(Path(src), algo, seed, None)
        obs = probe_observations(dict(run["env_kwargs"]), n=n_obs)
        space = env.action_space
    else:
        from cost_continuous import load, raw_observations
        from tune_continuous import OBS_CLIP
        d = json.loads((Path(cont_dir) / "results" /
                        f"final_{algo}_{env_name}_r1_seed{seed}.json").read_text())
        model, (mean, std), dev, kind = load(d, Path(cont_dir))
        obs = np.clip((raw_observations(env_name, n_obs) - mean) / std,
                      -OBS_CLIP, OBS_CLIP).astype(np.float32)
        space = getattr(model, "action_space", None) or model.env.action_space
    pin_threads(model, kind, 1)
    discrete = hasattr(space, "n")
    a = ((terl_discrete_arrays(model.engine) if discrete else terl_arrays(model.engine))
         if kind == "terl" else gbrl_arrays(model) if kind == "gbrl" else mlp_arrays(model))
    act = lambda o: np.asarray(model.predict(o[None, :], deterministic=True)[0]).reshape(-1)
    act(obs[0])
    if discrete:
        assert int(space.n) <= 64, space
        a["n_scores"] = int(space.n)
        low, high = np.zeros(1), np.array([space.n - 1.0])
    else:
        low, high = space.low, space.high
    # the environment clips whatever the policy itself leaves out of range
    ref = np.clip(np.stack([act(o) for o in obs]), low, high)
    few = obs[:200]
    with open(Path(out) / "timing.lock", "w") as fh:     # one timing at a time
        fcntl.flock(fh, fcntl.LOCK_EX)
        ms = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            for o in few:
                model.predict(o[None, :], deterministic=True)
            ms = min(ms, (time.perf_counter() - t0) / len(few) * 1e3)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, obs=obs, ref=ref, lo=np.float32(low).reshape(-1),
             hi=np.float32(high).reshape(-1), predict_ms=ms, device=dev, **a)
    return f"{env_name} {algo} {seed}: {kind} on {dev}, predict {ms:.3f} ms"


# ------------------------------------------------------------------- timing
class Policy(C.Structure):
    _fields_ = ([(n, C.c_int32) for n in ("kind", "variant", "n_in", "n_out",
                                          "n_layers", "act")]
                + [(n, C.c_void_p) for n in ("width", "w", "b")]
                + [(n, C.c_int32) for n in ("n_trees", "depth")]
                + [(n, C.c_void_p) for n in ("root", "tdepth", "nodes", "cthr", "cfeat",
                                             "values", "bias", "lo", "hi")]
                + [("n_scores", C.c_int32), ("tout", C.c_void_p)])


def build_lib(out):
    src, so = ROOT / "scripts" / "compiled_policies.c", Path(out) / f"policies_{platform.machine()}.so"
    tune = "-mcpu=native" if platform.machine() == "aarch64" else "-march=native"
    cmd = ["gcc", "-O3", tune, "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(so), "-lm"]
    subprocess.run(cmd, check=True)
    ver = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    print(" ".join(cmd[:4]), "|", ver, flush=True)
    lib = C.CDLL(str(so.resolve()))
    lib.time_pass.restype = C.c_double
    return lib


def make_policy(z, variant):
    """(struct, arrays it points into)"""
    keep = {}

    def ptr(name, arr, dtype):
        raw = np.ascontiguousarray(arr, dtype=dtype) if dtype else np.ascontiguousarray(arr)
        # 64-byte aligned copy, so that luck in malloc does not decide a timing
        buf = np.zeros(raw.nbytes + 64, np.uint8)
        off = -buf.ctypes.data % 64
        buf[off:off + raw.nbytes] = np.frombuffer(raw.tobytes(), np.uint8)
        keep[name] = buf
        return buf.ctypes.data + off

    p = Policy(kind=int(z["kind"]), variant=variant, n_in=z["obs"].shape[1],
               n_out=z["ref"].shape[1], n_scores=int(z.get("n_scores", 0)))
    if "tout" in z:
        p.tout = ptr("tout", z["tout"], np.int32)
    for k in ("lo", "hi"):
        setattr(p, k, ptr(k, z[k], np.float32))
    if p.kind == 0:
        width, w, pos = z["width"], z["w"], 0
        if variant == 0:                                   # by input column
            parts = []
            for i, o in zip(width[:-1], width[1:]):
                parts.append(w[pos:pos + i * o].reshape(o, i).T.ravel())
                pos += i * o
            w = np.concatenate(parts)
        p.n_layers, p.act = len(width) - 1, int(z["act"])
        p.width, p.w, p.b = ptr("width", width, np.int32), ptr("w", w, np.float32), ptr("b", z["b"], np.float32)
        return p, keep
    p.n_trees, p.depth = len(z["root"]), int(z["depth"])
    p.root, p.values = ptr("root", z["root"], np.int32), ptr("values", z["values"], np.float32)
    p.bias = ptr("bias", z["bias"], np.float32)
    if p.kind == 1:
        p.nodes = ptr("nodes", z["nodes"], None)
    else:
        p.tdepth, p.cthr, p.cfeat = (ptr("tdepth", z["tdepth"], np.int32),
                                     ptr("cthr", z["cthr"], np.float32),
                                     ptr("cfeat", z["cfeat"], np.int32))
    return p, keep


def time_one(lib, path, target_s, passes):
    f = np.load(path)
    z = {k: f[k] for k in f.files}
    X, ref = np.ascontiguousarray(z["obs"], np.float32), z["ref"]
    fp = lambda a: a.ctypes.data_as(C.c_void_p)
    res, err, bytes_ = [], 0.0, 0
    n_sc = int(z.get("n_scores", 0))
    ties = 0
    for v in (0, 1):
        p, keep = make_policy(z, v)
        out = np.empty(ref.shape, np.float32)
        lib.act_all(C.byref(p), fp(X), len(X), fp(out))
        if n_sc:
            # share of actions that differ from the library's, near ties excepted
            sc = np.empty((len(X), n_sc), np.float32)
            lib.scores_all(C.byref(p), fp(X), len(X), fp(sc))
            top = np.sort(sc, axis=1)
            tied = (top[:, -1] - top[:, -2]) <= TIE * np.maximum(1.0, np.abs(top[:, -1]))
            diff = out[:, 0] != ref[:, 0]
            ties = max(ties, int((diff & tied).sum()))
            err = max(err, float((diff & ~tied).mean()))
        else:
            err = max(err, float(np.abs(out - ref).max()))
        sink = C.c_float(0)
        one = lib.time_pass(C.byref(p), fp(X), len(X), 1, C.byref(sink))
        inner = max(1, int(target_s * 1e9 / passes / (one * len(X))))
        ts = [lib.time_pass(C.byref(p), fp(X), len(X), inner, C.byref(sink)) for _ in range(passes)]
        res.append((min(ts) / 1e3, float(np.median(ts)) / 1e3))
        bytes_ = sum(b.nbytes - 64 for k, b in keep.items() if k not in ("lo", "hi"))
    best = int(np.argmin([r[0] for r in res]))
    inside = (float(len(np.unique(ref))) if n_sc         # discrete: actions seen
              else float(((ref > z["lo"]) & (ref < z["hi"])).mean()))
    ops = (int((z["width"][:-1] * z["width"][1:]).sum()) if int(z["kind"]) == 0
           else len(z["root"]) * int(z["depth"]))
    return dict(us=res[best][0], us_median=res[best][1], variant=best,
                us_v0=res[0][0], us_v1=res[1][0], max_err=err, share_unclipped=inside,
                predict_ms=float(z["predict_ms"]), device=str(z["device"]),
                kind=["mlp", "binary", "oblivious"][int(z["kind"])],
                size=("x".join(map(str, z["width"])) if int(z["kind"]) == 0
                      else f"{len(z['root'])} trees"),
                ops=ops, kib=bytes_ / 1024, tied_mismatches=ties)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "time"])
    ap.add_argument("--out", default="compiled_latency")
    ap.add_argument("--envs", nargs="*", default=ENVS)
    ap.add_argument("--algos", nargs="*", default=ALGOS)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(100, 110)))
    ap.add_argument("--n_obs", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ev_dir", default="final_runs_v9")
    ap.add_argument("--cont_dir", default="final_cont_v1")
    ap.add_argument("--ev_discrete_dir", default="final_runs_discrete")
    ap.add_argument("--target_s", type=float, default=0.1, help="timed seconds per variant")
    ap.add_argument("--passes", type=int, default=7)
    ap.add_argument("--tol", type=float, default=2e-3)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    if a.stage == "extract":
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp
        jobs = [(e, g, s, a.out, a.n_obs, a.ev_dir, a.cont_dir, a.ev_discrete_dir)
                for g in reversed(a.algos) for e in a.envs for s in a.seeds]
        bad = 0
        # no max_tasks_per_child: with it, Python 3.11's pool can hang for good
        # once a worker is replaced
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(extract_one, j): j for j in jobs}
            for f in as_completed(futs):
                try:
                    print(f.result(), flush=True)
                except Exception as exc:
                    bad += 1
                    print(f"FAILED {futs[f][:3]}: {type(exc).__name__}: {exc}", flush=True)
        print(f"extracted {len(jobs) - bad} of {len(jobs)}", flush=True)
        sys.exit(bool(bad))

    from collect_ev_cost import LABEL, machine_is_busy
    print(machine_is_busy()[1], platform.machine(), flush=True)
    lib, rows = build_lib(a.out), []
    for e in a.envs:
        for g in a.algos:
            for s in a.seeds:
                f = Path(a.out) / "arrays" / f"{e}_{g}_seed{s}.npz"
                if f.is_file():
                    rows.append(dict(env=e, algo=g, seed=s, **time_one(lib, f, a.target_s, a.passes)))
    if not rows:
        raise SystemExit("nothing extracted yet")
    with open(Path(a.out) / f"compiled_latency_{platform.machine()}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["env"], r["algo"]].append(r)
    print(f"{'env':18}{'agent':11}{'n':>3}{'library us':>11}{'compiled us':>12}{'min-max':>16}"
          f"{'KiB':>9}{'max err':>9}{'inside':>8}  model")
    print("  (discrete: max err = share of actions unlike the library's, near ties "
          "excepted; inside = distinct actions taken)")
    for (e, g), rs in by.items():
        us = np.array([r["us"] for r in rs])
        print(f"{e:18}{LABEL.get(g, g):11}{len(rs):3}{np.mean([r['predict_ms'] for r in rs]) * 1e3:11.1f}"
              f"{us.mean():12.3f}{f'{us.min():.2f}-{us.max():.2f}':>16}{np.mean([r['kib'] for r in rs]):9.0f}"
              f"{max(r['max_err'] for r in rs):9.1e}{np.mean([r['share_unclipped'] for r in rs]):8.2f}"
              f"  {rs[0]['kind']} {rs[0]['size']}, variants {sorted({r['variant'] for r in rs})}"
              + ("  [library on cuda]" if any(r["device"] == "cuda" for r in rs) else "")
              + (f"  [{sum(r['tied_mismatches'] for r in rs)} near-tie differences]"
                 if any(r["tied_mismatches"] for r in rs) else ""))
    # discrete: any action unlike the library's (near ties excepted) is a failure
    off = [r for r in rows if r["max_err"] > (0.0 if r["env"].endswith("_discrete") else a.tol)]
    print(f"{len(rows) - len(off)} of {len(rows)} policies match model.predict within {a.tol}")
    for r in off:
        print("  MISMATCH", r["env"], r["algo"], r["seed"], r["max_err"])
    sys.exit(bool(off))


if __name__ == "__main__":
    main()
