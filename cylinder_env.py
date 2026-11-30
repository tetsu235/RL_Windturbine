"""Gymnasium environment: cylinder with two synthetic jets (Rabault et al. 2019 setup).

RL step  = cfg.solver_steps_per_action solver steps (default 50 x 5e-4 = 0.025 s,
           about 1/13 of a shedding period). The action is held during the step
           (with the exponential smoothing in FlowSolver).
Action   = a in [-1, 1]: top jet velocity +a*U_jet_max, bottom jet -a*U_jet_max.
Obs      = last cfg.n_history pressure-probe snapshots (normalised with the
           baseline mean/std) + the previous action.
Reward   = (C_D0 - <C_D>) - lift_penalty*(|<C_L>| - |C_L|0) - action_penalty*a^2,
           with <.> averaged over the RL step; C_D0 and |C_L|0 are the uncontrolled
           values, so "doing nothing" scores about 0 and drag reduction scores > 0.
           (Subtracting constants does not change the optimal policy; it only makes
           the numbers easier to read.)
Episode  = cfg.actions_per_episode RL steps, starting from a random snapshot of
           the developed uncontrolled flow; the end is a time limit (truncated=True).
"""
from collections import deque

import gymnasium as gym
import numpy as np

from config import Config
from flow_solver import FlowSolver


class CylinderJetEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        if not cfg.restart_file.exists():
            raise FileNotFoundError(f"{cfg.restart_file} not found - run make_baseline.py first")
        self.solver = FlowSolver(cfg)

        data = np.load(cfg.restart_file)
        if not np.allclose(data["fingerprint"], self.solver.mesh_fingerprint()):
            raise ValueError("restart file was made with a different mesh - rerun make_baseline.py")
        self.snapshots = [{"u_n": data["u_n"][i], "u_n1": data["u_n1"][i], "p": data["p"][i],
                           "t": data["t"][i], "a": 0.0} for i in range(len(data["t"]))]
        self.C_D0 = float(data["C_D0"])
        self.C_L_abs0 = float(data["C_L_abs0"])
        self.p_mean, self.p_std = data["probe_mean"], data["probe_std"]

        n_p = len(self.solver.probe_points)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                shape=(n_p * cfg.n_history + 1,), dtype=np.float32)
        self.history = deque(maxlen=cfg.n_history)
        self.prev_action = 0.0
        self.k = 0

    # ------------------------------------------------------------------
    def _probe_obs(self):
        return (self.solver.probes() - self.p_mean) / self.p_std

    def _obs(self):
        return np.concatenate([*self.history, [self.prev_action]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        i = (options or {}).get("snapshot", int(self.np_random.integers(len(self.snapshots))))
        self.solver.set_state(self.snapshots[i])
        self.prev_action = 0.0
        self.k = 0
        p = self._probe_obs()
        self.history.clear()
        for _ in range(self.cfg.n_history):
            self.history.append(p)
        return self._obs(), {"snapshot": i}

    def step(self, action):
        cfg = self.cfg
        a = float(np.clip(np.asarray(action).ravel()[0], -1.0, 1.0))
        self.solver.a_target = a
        cd_sum = cl_sum = 0.0
        try:
            for _ in range(cfg.solver_steps_per_action):
                self.solver.step()
                cd, cl = self.solver.forces()
                cd_sum += cd
                cl_sum += cl
        except FloatingPointError as e:
            # the flow blew up: end the episode with a large penalty
            return self._obs(), -10.0, True, False, {"error": str(e)}
        n = cfg.solver_steps_per_action
        cd_m, cl_m = cd_sum / n, cl_sum / n
        reward = ((self.C_D0 - cd_m) - cfg.lift_penalty * (abs(cl_m) - self.C_L_abs0)
                  - cfg.action_penalty * a**2)

        self.history.append(self._probe_obs())
        self.prev_action = a
        self.k += 1
        truncated = self.k >= cfg.actions_per_episode
        info = {"C_D": float(cd_m), "C_L": float(cl_m), "a": a,
                "a_applied": float(self.solver.a), "t": float(self.solver.t)}
        return self._obs(), float(reward), False, truncated, info
