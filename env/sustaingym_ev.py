"""SustainGym EV charging (Yeh et al., NeurIPS 2023 Datasets & Benchmarks) for SB3.

    python scripts/train.py --env_type=sustaingym --env_name=evcharging ...
        --env_kwargs='{"site": "caltech", "period": "Summer 2021"}'

One episode is one day at an ACN charging site in 5-minute steps (288 steps).
The action is a pilot signal in [0, 1] for every station (54 at caltech, 52
at jpl), so this is a high-dimensional continuous-action task; the reward is
charging profit minus carbon cost (MOER) minus constraint violations.

What this wrapper adds on top of sustaingym's EVChargingEnv:
  * Dict observation flattened to one float32 vector (trees and MLPs alike).
  * Reproducible seeding.  EVChargingEnv.reset(seed=None) reseeds its event
    generator from OS entropy, and SB3 passes a seed only on the first reset,
    so without this every episode after the first would be unseeded.  Here a
    seed for each episode is drawn from an RNG seeded once from the run seed.
  * Events come from the GMMs fitted to the real ACN traces (bundled with
    sustaingym; no download, no API token).

Install: scripts/install_continuous_envs.sh.  Without a MOSEK licence the
action projection falls back to ECOS, as sustaingym does by itself.
"""
from __future__ import annotations

import gymnasium
import numpy as np
from gymnasium.wrappers import FlattenObservation


class EVChargingSB3(gymnasium.Wrapper):
    def __init__(self, site: str = "caltech", period: str = "Summer 2021",
                 moer_forecast_steps: int = 36, project_action_in_env: bool = True,
                 **_ignored):
        from sustaingym.envs.evcharging import EVChargingEnv, GMMsTraceGenerator
        gen = GMMsTraceGenerator(site, period)
        env = EVChargingEnv(gen, moer_forecast_steps=moer_forecast_steps,
                            project_action_in_env=project_action_in_env)
        super().__init__(FlattenObservation(env))
        self._episode_rng = None

    def reset(self, *, seed=None, options=None):
        if seed is not None or self._episode_rng is None:
            self._episode_rng = np.random.default_rng(seed)
        ep_seed = int(self._episode_rng.integers(2**31 - 1))
        obs, info = self.env.reset(seed=ep_seed, options=options)
        return obs.astype(np.float32), info

    def step(self, action):
        # Clip to the pilot-signal range here rather than trusting the agent:
        # the action projection hands the action to cvxpy as a parameter
        # declared nonnegative, so one negative sample (an off-policy agent
        # passing its raw Gaussian action, e.g. awr_nn) raises ValueError.
        action = np.clip(np.asarray(action, dtype=np.float64),
                         self.action_space.low, self.action_space.high)
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs.astype(np.float32), float(reward), terminated, truncated, info
