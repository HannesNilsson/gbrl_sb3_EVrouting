#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH -J install_envs
#SBATCH -o logs/install/%x-%j.out

# Installs the simulators for the continuous-control benchmark into terl-arm:
#   mujoco      -> Hopper-v4, HalfCheetah-v4, Walker2d-v4, Ant-v4
#   box2d       -> BipedalWalker-v3
#   sustaingym  -> EV charging (optional; failure is reported, not fatal)
#
# Must run on a GPU (aarch64) node: the login node is x86 and would fetch the
# wrong wheels.
#   mkdir -p logs/install && sbatch scripts/install_continuous_envs.sh
#
# Every package already in the env is pinned to its current version through a
# pip constraints file, so this only ADDS packages: if a new one would need to
# upgrade or downgrade something (numpy, gymnasium, torch, ...), pip refuses
# instead of silently changing the environment the existing results came from.
# Undo with:
#   pip uninstall mujoco imageio pygame box2d-py Box2D swig sustaingym pettingzoo acnportal cvxpy ecos

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit this with:  mkdir -p logs/install && sbatch $0"
    exit 1
fi

BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
source $BASE/activate_arm.sh
which python; python --version; uname -m

CONS=$(mktemp)
pip list --format=freeze > "$CONS"
echo "pinned $(wc -l < "$CONS") existing packages"

STATUS=()

echo "=== mujoco ==="
# gymnasium 0.29's v4 envs were written against mujoco 2.3.x; stay below 3.2.
# imageio is what gymnasium[mujoco] adds on top; the v4 envs import it.
if pip install -c "$CONS" "mujoco>=2.3.3,<3.2" imageio; then STATUS+=("mujoco: OK")
else STATUS+=("mujoco: FAILED"); fi

echo "=== box2d ==="
# No build isolation: an isolated build env cannot see the swig module that
# the swig launcher in bin/ imports, so the build fails with "No module named
# swig".
# pygame: gymnasium 0.29 imports it at module level in the Box2D envs.
pip install -c "$CONS" swig setuptools wheel pygame
if pip install -c "$CONS" --no-build-isolation "box2d-py==2.3.5"; then STATUS+=("box2d: OK (box2d-py)")
elif pip install -c "$CONS" --no-build-isolation Box2D; then STATUS+=("box2d: OK (Box2D)")
else STATUS+=("box2d: FAILED"); fi

echo "=== sustaingym ==="
# sustaingym pins gymnasium==0.28.*, but every existing result uses 0.29.1, so
# install it WITHOUT its declared deps and add the EV-charging ones under the
# constraints.  (`pip check` will report the gymnasium pin; that is expected.)
# mosek is left out: it needs a commercial licence, and sustaingym falls back to
# ECOS when MOSEK raises SolverError, so ecos is installed explicitly (cvxpy>=1.6
# no longer pulls it in).
if pip install --no-deps "sustaingym==0.1.7" && \
   pip install -c "$CONS" "pettingzoo==1.24.*" "acnportal>=0.3.3" "cvxpy>=1.3,<2" ecos pytz; then
    STATUS+=("sustaingym: OK (gymnasium pin overridden)")
else STATUS+=("sustaingym: FAILED"); fi

rm -f "$CONS"

echo "=== smoke test ==="
# stdin closed: sustaingym calls pdb.set_trace() on an infeasible projection,
# which must fail here rather than hang the job.
SMOKE=$(mktemp --suffix=.py)
cat > "$SMOKE" <<'EOF'
import gymnasium as gym, numpy as np
for env_id in ["Hopper-v4", "HalfCheetah-v4", "Walker2d-v4", "Ant-v4",
               "BipedalWalker-v3"]:
    try:
        env = gym.make(env_id)
        obs, _ = env.reset(seed=0)
        for _ in range(100):
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                obs, _ = env.reset()
        print(f"SMOKE OK   {env_id:18s} obs={env.observation_space.shape} "
              f"act={env.action_space.shape} [{env.action_space.low.min()}, "
              f"{env.action_space.high.max()}]")
    except Exception as e:
        print(f"SMOKE FAIL {env_id:18s} {type(e).__name__}: {e}")

try:
    import sustaingym, inspect
    from sustaingym.envs import evcharging
    print("SMOKE OK   sustaingym", getattr(sustaingym, "__version__", "?"))
    print("  evcharging exports:", [n for n in dir(evcharging) if not n.startswith("_")])
    import time
    from sustaingym.envs.evcharging import EVChargingEnv, GMMsTraceGenerator
    from gymnasium.wrappers import FlattenObservation
    gen = GMMsTraceGenerator("caltech", "Summer 2021", seed=0)
    env = FlattenObservation(EVChargingEnv(gen))
    obs, _ = env.reset(seed=0)
    t0 = time.time(); n = 0; ret = 0.0
    for _ in range(50):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        ret += r; n += 1
        if term or trunc: break
    print(f"SMOKE OK   EVCharging (caltech) obs={obs.shape} "
          f"act={env.action_space.shape} {1000*(time.time()-t0)/n:.1f} ms/step "
          f"ret50={ret:.2f}")
except Exception as e:
    print(f"SMOKE FAIL sustaingym {type(e).__name__}: {e}")
EOF
timeout 600 python "$SMOKE" < /dev/null
rm -f "$SMOKE"

echo "=== summary ==="
printf '  %s\n' "${STATUS[@]}"
python -c "import numpy, gymnasium, torch; print('unchanged core:', numpy.__version__, gymnasium.__version__, torch.__version__)"
