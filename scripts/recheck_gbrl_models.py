"""Reload saved GBRL agents and repeat their recorded final evaluation.

For every GBRL result in DIR/results (default: those whose reload check did not
pass), rebuild the agent, load DIR/models/<tag> and evaluate it on the same
episodes as the run did.  A model that loads correctly reproduces
"final_return"; on a match the JSON's model_verified is updated.

DIFF does not by itself mean a bad load: GBRL's GPU predictions vary by ~1e-6
between runs and MuJoCo amplifies that, so a correctly loaded model can differ
by 10-20%.  The action-level check in run_continuous_final.py is the real test.
    python scripts/recheck_gbrl_models.py cont_check_1m [--all]
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def one(res):
    from tune_continuous import build_train_env, evaluate
    from tune_ev_truck import _load_algos, algo_kwargs_for
    from ev_models import load_into
    d = json.loads(res.read_text())
    on = json.loads((Path(d["tune_dir"]) / f"best_{d['algo']}_{d['env']}.json").read_text())["obs_norm"]
    stats = (np.asarray(on["mean"]), np.asarray(on["std"]))
    cls = _load_algos()[d["algo"]]
    env = build_train_env(d["env"], d["num_envs"], d["seed"], stats, float(d["params"].get("gamma", 0.99)))
    m = cls(env=env, **algo_kwargs_for(d["algo"], d["params"], d["seed"], "cuda", 0, cls=cls, total_steps=d["total_steps"]))
    load_into(m, d["model"], "cuda")
    print("RETURN", evaluate(m, d["env"], stats, d["n_final_episodes"], base_seed=d["final_eval_seed"]), flush=True)


if sys.argv[1] == "--one":
    one(Path(sys.argv[2])); sys.exit()
ok = n = 0
for res in sorted(Path(sys.argv[1]).glob("results/final_*gbrl*.json")):
    d = json.loads(res.read_text()); v = d["model_verified"]
    if not d["model"] or (isinstance(v, list) and v[0] and "--all" not in sys.argv):
        continue
    r = subprocess.run([sys.executable, __file__, "--one", str(res)], capture_output=True, text=True)
    got = [float(l.split()[1]) for l in r.stdout.splitlines() if l.startswith("RETURN ")]
    n += 1
    if r.returncode or not got:
        print(f"CRASH rc={r.returncode} {res.stem} {(r.stderr.strip().splitlines() or [''])[-1][:200]}", flush=True); continue
    rel = abs(got[0] - d["final_return"]) / max(1.0, abs(d["final_return"]))
    good = rel < 1e-3; ok += good
    print(f"{'OK  ' if good else 'DIFF'} {res.stem} recorded {d['final_return']:.3f} reloaded {got[0]:.3f}", flush=True)
    if good and not (isinstance(v, list) and v[0]):
        d["model_verified"] = f"reloaded later; final_return reproduced (rel. diff {rel:.1e})"
        res.write_text(json.dumps(d, indent=2, default=str))
print(f"{ok}/{n} reproduced")
