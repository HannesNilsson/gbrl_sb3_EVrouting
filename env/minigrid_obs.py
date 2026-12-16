"""MiniGrid observation encodings for the NN, GBRL and TERL agents.

All three see the same partially observed 7x7 egocentric view, the agent's
direction and the mission; they differ only in how it is encoded, following
the GBRL paper (Fuhrer et al.) for its two agents:

  nn    minigrid's FlatObsWrapper: the 7x7x3 index image flattened, plus the
        mission one-hot encoded per character (what the GBRL paper's NN
        baseline used).
  gbrl  GBRL's categorical encoding: one string category per cell,
        "object,colour,state", then the direction and the mission string
        (the GBRL paper's MiniGridCategoricalObservationWrapper, restored
        here because env/wrappers.py has it commented out).
  terl  the same information as XGBoost categorical codes (non-negative
        integers): one code per cell, object*18 + colour*3 + state, then the
        direction, then the mission as (colour, object, colour, object) codes.
        Every column is declared categorical to XGBoost.

The mission codes: every MiniGrid mission used here names at most two
coloured objects ("get a red ball", "put the red ball near the blue key",
"go to the grey door"); the verb carries no information beyond the env.  The
first two (colour, object) mentions are kept, with code 0 for "none".
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from minigrid.core.constants import (COLOR_NAMES, IDX_TO_COLOR, IDX_TO_OBJECT,
                                     OBJECT_TO_IDX, STATE_TO_IDX)
from minigrid.wrappers import FlatObsWrapper, FullyObsWrapper

IDX_TO_STATE = {v: k for k, v in STATE_TO_IDX.items()}
N_OBJ, N_COLOR, N_STATE = len(OBJECT_TO_IDX), len(COLOR_NAMES), len(STATE_TO_IDX)
_COLOR_CODE = {c: i + 1 for i, c in enumerate(COLOR_NAMES)}
_OBJ_CODE = {o: i + 1 for i, o in enumerate(OBJECT_TO_IDX)}


def mission_codes(mission: str) -> list[int]:
    """(colour1, object1, colour2, object2), 0 = none."""
    pairs, colour = [], 0
    for w in mission.lower().replace(",", " ").split():
        if w in _COLOR_CODE:
            colour = _COLOR_CODE[w]
        elif w in _OBJ_CODE:
            pairs.append((colour, _OBJ_CODE[w]))
            colour = 0
    pairs = (pairs + [(0, 0), (0, 0)])[:2]
    return [pairs[0][0], pairs[0][1], pairs[1][0], pairs[1][1]]


class MiniGridCodeObs(gym.ObservationWrapper):
    """TERL: every feature an integer category code (see module doc)."""

    def __init__(self, env):
        super().__init__(env)
        h, w, _ = env.observation_space["image"].shape
        self.n_cells = h * w
        self.n_features = self.n_cells + 1 + 4
        hi = max(N_OBJ * N_COLOR * N_STATE, len(_OBJ_CODE) + 1)
        self.observation_space = gym.spaces.Box(
            0, hi, shape=(self.n_features,), dtype=np.float32)

    def observation(self, obs):
        img = obs["image"].astype(np.int64)
        cells = (img[..., 0] * (N_COLOR * N_STATE) + img[..., 1] * N_STATE
                 + img[..., 2]).reshape(-1)
        out = np.empty(self.n_features, dtype=np.float32)
        out[:self.n_cells] = cells
        out[self.n_cells] = obs["direction"]
        out[self.n_cells + 1:] = mission_codes(obs["mission"])
        return out


def _gbrl_wrapper_class():
    """The GBRL paper's string-category wrapper (needs the gbrl package)."""
    from gbrl.common.utils import categorical_dtype

    class MiniGridCategoricalObservationWrapper(gym.ObservationWrapper):
        def __init__(self, env):
            super().__init__(env)
            self.image_shape = self.observation_space['image'].shape
            self.flattened_shape = self.image_shape[0] * self.image_shape[1] + 1
            if not isinstance(env, FullyObsWrapper):
                self.flattened_shape += 1
            self.is_mixed = False
            env.is_categorical = True
            self.observation_space = gym.spaces.Box(
                low=0, high=255, shape=(self.flattened_shape,), dtype=np.float32)

        def observation(self, observation):
            arr = np.empty(self.flattened_shape, dtype=categorical_dtype)
            h, w = self.image_shape[0], self.image_shape[1]
            for i in range(h):
                for j in range(w):
                    o, c, s = observation['image'][i, j]
                    if isinstance(self.env, FullyObsWrapper) and \
                            str(IDX_TO_OBJECT[o]) == 'agent':
                        cat = f"{IDX_TO_OBJECT[o]},{IDX_TO_COLOR[c]},{s}"
                    else:
                        cat = f"{IDX_TO_OBJECT[o]},{IDX_TO_COLOR[c]},{IDX_TO_STATE[s]}"
                    arr[i * w + j] = cat.encode('utf-8')
            arr[h * w] = str(observation['direction']).encode('utf-8')
            arr[h * w + 1] = observation['mission'].encode('utf-8')
            return np.ascontiguousarray(arr)

    return MiniGridCategoricalObservationWrapper


def wrapper_for(agent: str):
    if agent.endswith("_nn"):
        return FlatObsWrapper
    if agent.endswith("_gbrl"):
        return _gbrl_wrapper_class()
    if agent.startswith("terl"):
        return MiniGridCodeObs
    raise ValueError(f"no MiniGrid encoding for {agent!r}")


def make_minigrid_vec_env(env_id: str, agent: str, n_envs: int, seed: int | None):
    """Vectorised env with the agent's encoding (GBRL needs its own VecEnv)."""
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv

    from env.minigrid import register_minigrid_tests
    if env_id.startswith("MiniGrid-SpuriousFetch") and env_id not in gym.registry:
        register_minigrid_tests()
    vec_cls = DummyVecEnv
    if agent.endswith("_gbrl"):
        from env.wrappers import CategoricalDummyVecEnv
        vec_cls = CategoricalDummyVecEnv
    return make_vec_env(env_id, n_envs=n_envs, seed=seed,
                        wrapper_class=wrapper_for(agent), vec_env_cls=vec_cls)
