#!/bin/bash
#SBATCH -A naiss2025-5-765-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 03:00:00
#SBATCH -J gfootball_build
#SBATCH -o logs/gfootball/%x-%j.out

# Build test for Google Research Football on the aarch64 GPU nodes.
#
#   mkdir -p logs/gfootball && sbatch scripts/sbatch_gfootball_build.sh
#
# gfootball (2.10.2, unmaintained since 2021) compiles a C++ engine against
# SDL2, Boost.Python and OpenGL. The cluster has no modules for those, so
# they come from conda-forge into a SEPARATE env, python_envs/terl-football:
# terl-arm is used by running jobs and must not change under them.
# Python 3.11 and the project's pinned packages match terl-arm; gym 0.26.2 is
# the version the GBRL repo pins for env/football.py.
#
# The job stops at the first failing stage and says which one:
#   1 conda env + native build deps   2 python packages
#   3 gfootball build                 4 engine smoke test + speed

set -u
BASE=/nobackup/proj/disk/naiss2024-5-642/personal/hannesni/gbrl_sb3_EVrouting
cd $BASE || exit 1
ENV=$BASE/python_envs/terl-football

source $BASE/miniforge-aarch64/etc/profile.d/conda.sh
stage() { echo; echo "=== stage $1: $2 ($(date +%T))"; }
fail()  { echo "BUILD TEST FAILED at stage $1"; exit 1; }

stage 1 "conda env with native build dependencies"
if [ ! -x $ENV/bin/python ]; then
    $BASE/miniforge-aarch64/bin/mamba create -y -p $ENV -c conda-forge \
        python=3.11 pip "cmake>=3.20,<4" make pkg-config compilers \
        sdl2 sdl2_image sdl2_ttf sdl2_gfx \
        libboost-devel libboost-python-devel \
        libgl-devel libegl-devel libopengl-devel mesalib \
        || fail 1
fi
conda activate $ENV || fail 1
# gfootball's CMakeLists asks for CMake 3.4, which CMake 4 refuses outright.
if cmake --version | head -1 | grep -q "version 4"; then
    $BASE/miniforge-aarch64/bin/mamba install -y -p $ENV -c conda-forge "cmake>=3.20,<4" || fail 1
fi
# The engine's FindEGL also wants GLVND's libOpenGL (EGL_opengl_LIBRARY).
if [ ! -e $ENV/lib/libOpenGL.so ]; then
    $BASE/miniforge-aarch64/bin/mamba install -y -p $ENV -c conda-forge libopengl-devel || fail 1
fi
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export CMAKE_PREFIX_PATH=$CONDA_PREFIX
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
python -V; cmake --version | head -1; ${CXX:-g++} --version | head -1

stage 2 "python packages"
# gfootball depends on opencv-python, whose current releases need NumPy 2.
# The project pins NumPy 1.24.4, and env/football.py's float(reward) on a
# 1-element array only works on NumPy 1.x, so OpenCV is held at 4.10.
CONSTRAINTS=$ENV/constraints.txt
printf "numpy==1.24.4\nopencv-python==4.10.0.84\nopencv-python-headless==4.10.0.84\n" > $CONSTRAINTS
pip install -q -c $CONSTRAINTS -r requirements_arrhenius_gpu.txt gym==0.26.2 \
    absl-py psutil opencv-python opencv-python-headless pygame wheel setuptools || fail 2

stage 3 "gfootball build (C++ engine)"
pip install -v -c $CONSTRAINTS --no-build-isolation gfootball==2.10.2 > logs/gfootball/pip_gfootball_$SLURM_JOB_ID.log 2>&1
rc=$?
tail -n 40 logs/gfootball/pip_gfootball_$SLURM_JOB_ID.log
[ $rc -eq 0 ] || fail 3

stage 4 "engine smoke test and speed"
python - <<'EOF' || fail 4
import time, numpy as np
print("numpy", np.__version__)
import gfootball_engine  # the compiled engine itself
from env.football import FootballGymSB3
for name in ["academy_empty_goal_close", "academy_3_vs_1_with_keeper",
             "academy_counterattack_hard"]:
    env = FootballGymSB3(env_name=name)
    obs = env.reset(seed=0)
    obs = obs[0] if isinstance(obs, tuple) else obs
    print(name, "obs", np.shape(obs), env.action_space)
    rng = np.random.default_rng(0)
    n, eps, ret, t0 = 3000, 0, 0.0, time.time()
    for _ in range(n):
        out = env.step(int(rng.integers(19)))
        r, done = out[1], (out[2] or out[3]) if len(out) == 5 else out[2]
        ret += float(r)
        if done:
            eps += 1
            env.reset()
    dt = time.time() - t0
    print(f"  {n} random steps in {dt:.1f} s = {n/dt:.0f} steps/s per env, "
          f"{eps} episodes, return sum {ret:.2f}")
from stable_baselines3.common.env_checker import check_env
check_env(FootballGymSB3(env_name="academy_empty_goal_close"), warn=True)
print("check_env OK")
EOF
echo; echo "BUILD TEST PASSED"
