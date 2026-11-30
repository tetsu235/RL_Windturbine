"""Classical open-loop forcing a(t) = A sin(2 pi f t): the baseline an RL agent must beat.

    python open_loop_test.py --amp 0.5 --freq 3.0      # or add --coarse

Starts from the first restart snapshot, runs one episode length with sinusoidal
jet forcing and prints mean drag versus the uncontrolled value. Try a few
frequencies around the natural shedding frequency (f0 = St * U / D, about 3 Hz here)
to see how strongly the response depends on the forcing.
"""
import argparse

import numpy as np

from config import Config, coarse_config
from cylinder_env import CylinderJetEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--amp", type=float, default=0.5, help="amplitude, fraction of U_jet_max")
    ap.add_argument("--freq", type=float, default=3.0, help="forcing frequency (1/time unit)")
    args = ap.parse_args()
    cfg = coarse_config() if args.coarse else Config()
    env = CylinderJetEnv(cfg)

    env.reset(options={"snapshot": 0})
    t0 = env.solver.t
    cds, cls = [], []
    done = False
    while not done:
        t_mid = env.solver.t - t0 + 0.5 * cfg.dt * cfg.solver_steps_per_action
        a = args.amp * np.sin(2 * np.pi * args.freq * t_mid)
        _, _, term, trunc, info = env.step(np.array([a], dtype=np.float32))
        cds.append(info["C_D"]); cls.append(info["C_L"])
        done = term or trunc
    cd = np.mean(cds[len(cds) // 2:])   # second half, after the transient
    print(f"A = {args.amp}, f = {args.freq}:  mean C_D = {cd:.4f}  "
          f"(uncontrolled {env.C_D0:.4f}, change {100 * (cd / env.C_D0 - 1):+.2f} %), "
          f"C_L rms = {np.std(cls[len(cls) // 2:]):.3f}")


if __name__ == "__main__":
    main()
