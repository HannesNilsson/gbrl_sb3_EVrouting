"""Checks for TERL's discrete-action and categorical-feature paths.

    python scripts/test_terl_discrete.py          # unit checks (seconds)
    python scripts/test_terl_discrete.py cartpole # + learning check on CartPole

1. Categorical splits: the numpy tree walk returns XGBoost's own leaf ids,
   including unseen categories, NaN and negative codes, mixed with numeric
   features, for single rows and batches.
2. Rebuild: the logits TERL reconstructs from its leaf tables equal XGBoost's
   raw margins, on the numpy path and the XGBoost path.
3. Gradient: the softmax leaf gradient (onehot - pi, plus the entropy term)
   matches finite differences.
4. Sampling: the log-probability returned with a sampled action is the one the
   refit uses, and sampled frequencies match softmax(logits).
5. Save/load reproduces the policy.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from algos.hybrid_xgb import (XGBoostTreeEngine, compile_flat_trees,  # noqa: E402
                              flat_leaf_ids)

rng = np.random.default_rng(0)
FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILED.append(name)


def cat_data(n=4000, n_cat=6, n_num=2, n_codes=11):
    Xc = rng.integers(0, n_codes, size=(n, n_cat)).astype(np.float32)
    Xn = rng.normal(size=(n, n_num)).astype(np.float32)
    X = np.hstack([Xc, Xn])
    y = (np.isin(Xc[:, 0], [1, 4, 7]).astype(int)
         + (Xc[:, 1] == 2) + (Xn[:, 0] > 0.3)) % 3
    return X, y, list(range(n_cat))


def test_flat_categorical():
    X, y, cats = cat_data()
    ft = ["c" if i in cats else "q" for i in range(X.shape[1])]
    d = xgb.DMatrix(X, label=y, feature_types=ft, enable_categorical=True)
    b = xgb.train(dict(objective="multi:softprob", num_class=3, max_depth=5,
                       tree_method="hist", eta=0.3, verbosity=0), d, 20)
    flat = compile_flat_trees(b, 60)
    check("categorical nodes compiled", flat["is_cat"] is not None
          and flat["is_cat"].any())
    Xt = X[:500].copy()
    Xt[0, 0] = 25          # unseen category
    Xt[1, 1] = np.nan      # missing
    Xt[2, 2] = -1          # invalid (negative) code
    Xt[3, 6] = np.nan      # missing numeric
    dt = xgb.DMatrix(Xt, feature_types=ft, enable_categorical=True)
    ref = b.predict(dt, pred_leaf=True).astype(np.int64)
    got = flat_leaf_ids(flat, Xt)
    check("flat == pred_leaf (batch)", np.array_equal(ref, got),
          f"mismatch rows {np.flatnonzero((ref != got).any(1))[:5]}")
    single = np.vstack([flat_leaf_ids(flat, Xt[i:i + 1]) for i in range(10)])
    check("flat == pred_leaf (single rows)", np.array_equal(ref[:10], single))


def make_engine(n_actions=3, cats=None, **kw):
    return XGBoostTreeEngine(
        n_actions, 4, 25, 0.1, 0.5, np.zeros(n_actions), np.ones(n_actions),
        discrete=True, categorical_features=cats, use_ppo_clip=True, **kw)


def test_rebuild_reconstruction():
    X, y, cats = cat_data()
    eng = make_engine(cats=cats)
    adv = rng.normal(size=len(X))
    eng.train_macro_awr(X, y[:, None].astype(np.float32), adv,
                        rng.normal(size=len(X)))
    ft = ["c" if i in cats else "q" for i in range(X.shape[1])]
    margin = eng.actor_models[0].predict(
        xgb.DMatrix(X[:300], feature_types=ft, enable_categorical=True),
        output_margin=True).reshape(300, 3)
    big, _ = eng._leaf_ids(X[:300], need_critic=False)          # XGBoost path
    small, _ = eng._leaf_ids(X[:40], need_critic=False)         # numpy path
    lz_big = eng._forward(big)[0]
    lz_small = eng._forward(small)[0]
    check("logits == XGBoost margins (xgb path)",
          np.allclose(lz_big, margin, atol=1e-4),
          f"max err {np.abs(lz_big - margin).max():.2e}")
    check("logits == XGBoost margins (numpy path)",
          np.allclose(lz_small, margin[:40], atol=1e-4),
          f"max err {np.abs(lz_small - margin[:40]).max():.2e}")
    acc = (np.argmax(lz_big, 1) == y[:300]).mean()
    check("rebuild classifies the labels", acc > 0.8, f"acc {acc:.2f}")
    return eng, X


def test_gradient():
    # d/dz [ A * log softmax(z)[a] + c * H(softmax z) ] vs. the closed form.
    C, c = 5, 0.3
    z = rng.normal(size=C)
    a, A = 2, 1.7

    def f(z):
        lp = z - np.log(np.exp(z).sum())
        p = np.exp(lp)
        return A * lp[a] + c * -(p * lp).sum()

    num = np.array([(f(z + e) - f(z - e)) / 2e-6
                    for e in np.eye(C) * 1e-6])
    lp = z - np.log(np.exp(z).sum())
    p = np.exp(lp)
    ent = -(p * lp).sum()
    closed = A * (np.eye(C)[a] - p) - c * p * (lp + ent)
    check("softmax + entropy gradient", np.allclose(num, closed, atol=1e-6),
          f"max err {np.abs(num - closed).max():.1e}")


def test_sampling(eng, X):
    np.random.seed(1)
    obs = np.repeat(X[:1], 20000, axis=0)
    a, raw, lp = eng.pick_action(obs)
    ids, _ = eng._leaf_ids(obs[:1], need_critic=False)
    logp = eng._log_softmax(eng._forward(ids)[0])[0]
    check("returned log-prob = log softmax at the action",
          np.allclose(lp, logp[a], atol=1e-10))
    freq = np.bincount(a, minlength=len(logp)) / len(a)
    check("sample frequencies match softmax",
          np.allclose(freq, np.exp(logp), atol=0.015),
          f"{np.round(freq, 3)} vs {np.round(np.exp(logp), 3)}")
    # one refit step moves the logit of advantaged actions up
    ids, _ = eng._leaf_ids(X[:2000], need_critic=False)
    before = eng._forward(ids)[0]
    # Advantages are normalised inside the refit, so they must vary: action 0
    # is good, the others bad.
    acts = rng.integers(0, 3, size=2000)
    adv = np.where(acts == 0, 1.0, -1.0)
    old = eng._log_softmax(before)[np.arange(2000), acts]
    eng.train_micro(X[:2000], acts.astype(np.float32), old, adv, np.zeros(2000))
    after = eng._forward(ids)[0]
    gain = (after[:, 0] - after[:, 1:].mean(1)) - (before[:, 0] - before[:, 1:].mean(1))
    check("refit raises the logit of a positively-advantaged action",
          gain.mean() > 0, f"mean gain {gain.mean():.3f}")


def test_save_load():
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv
    from algos.hybrid_xgb import Hybrid_XGB

    env = DummyVecEnv([lambda: gym.make("CartPole-v1")])
    m = Hybrid_XGB(env, n_steps=64, n_estimators=10, max_depth=3,
                   awr_update_freq=256, awr_buffer_size=1000,
                   awr_min_samples=100, verbose=0, use_ppo_clip=True)
    m.learn(1024)
    obs = m.awr_buffer["obs"][:50]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pkl")
        m.save(p)
        m2 = Hybrid_XGB(env, n_steps=64, n_estimators=10, max_depth=3,
                        verbose=0, use_ppo_clip=True).load_weights(p)
    same = np.array_equal(m.predict(obs)[0], m2.predict(obs)[0])
    check("save/load reproduces greedy actions", same)


def cartpole(steps=100_000):
    import gymnasium as gym
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.evaluation import evaluate_policy
    from algos.hybrid_xgb import Hybrid_XGB

    env = make_vec_env("CartPole-v1", n_envs=4, seed=0)
    m = Hybrid_XGB(env, n_steps=128, n_estimators=100, max_depth=4,
                   awr_update_freq=5000, awr_buffer_size=20000, ppo_lr=0.05,
                   use_ppo_clip=True, verbose=0)
    m.learn(steps)
    ev = make_vec_env("CartPole-v1", n_envs=1, seed=123)
    mean, std = evaluate_policy(m, ev, n_eval_episodes=20, deterministic=True)
    check("CartPole greedy return", mean >= 475, f"{mean:.1f} +- {std:.1f}")


if __name__ == "__main__":
    test_flat_categorical()
    eng, X = test_rebuild_reconstruction()
    test_gradient()
    test_sampling(eng, X)
    test_save_load()
    if "cartpole" in sys.argv:
        cartpole()
    print("ALL PASSED" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)
