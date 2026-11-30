"""Check the Gymnasium environment before training.

    python check_env.py            # or --coarse

1. Gymnasium's own API checker.
2. One episode with no control (a = 0): rewards should stay close to 0,
   because the reward is measured relative to the uncontrolled drag.
3. One episode with random actions: should run without blowing up.
"""
import argparse
import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from config import Config, coarse_config
from cylinder_env import CylinderJetEnv


def run_episode(env, policy, label):
    obs, _ = env.reset(seed=0, options={"snapshot": 0})
    tic, rewards, cds = time.perf_counter(), [], []
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        if "error" in info:
            print(f"  {label}: DIVERGED - {info['error']}")
            return
        rewards.append(r); cds.append(info["C_D"])
        done = term or trunc
    print(f"  {label:14s}: return = {sum(rewards):+7.3f}, mean reward = {np.mean(rewards):+.4f}, "
          f"mean C_D = {np.mean(cds):.4f} (C_D0 = {env.C_D0:.4f}), "
          f"{time.perf_counter() - tic:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", action="store_true")
    args = ap.parse_args()
    cfg = coarse_config() if args.coarse else Config()

    env = CylinderJetEnv(cfg)
    print("[1] gymnasium check_env ...")
    check_env(env, skip_render_check=True)
    print("    OK. observation size:", env.observation_space.shape[0])

    print("[2,3] full episodes:")
    run_episode(env, lambda o: np.zeros(1, dtype=np.float32), "no control")
    rng = np.random.default_rng(1)
    run_episode(env, lambda o: rng.uniform(-1, 1, 1).astype(np.float32), "random actions")


if __name__ == "__main__":
    main()
