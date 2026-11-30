"""Compare a trained agent with the uncontrolled flow over one episode.

    python evaluate.py                       # uses results/ppo/model.zip
    python evaluate.py --coarse --episodes-long 3

Plots C_D, C_L and the jet action versus time (results/evaluation.png) and
prints the mean drag change. --episodes-long runs longer than a training
episode, to check that the control keeps working after the time it was trained for.
"""
import argparse

import numpy as np

from config import Config, coarse_config
from cylinder_env import CylinderJetEnv


def rollout(env, policy, n_actions):
    obs, _ = env.reset(options={"snapshot": 0})
    t0, out = env.solver.t, {"t": [], "C_D": [], "C_L": [], "a": []}
    for _ in range(n_actions):
        obs, _, term, _, info = env.step(policy(obs))
        if term:
            print("diverged:", info.get("error")); break
        out["t"].append(info["t"] - t0)
        for k in ("C_D", "C_L", "a"):
            out[k].append(info[k])
    return {k: np.asarray(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--episodes-long", type=float, default=2.0,
                    help="evaluation length in units of the training episode length")
    args = ap.parse_args()
    from stable_baselines3 import PPO

    cfg = coarse_config() if args.coarse else Config()
    path = args.model or cfg.results_dir / ("ppo_coarse" if args.coarse else "ppo") / "model.zip"
    model = PPO.load(path)
    env = CylinderJetEnv(cfg)
    n = int(args.episodes_long * cfg.actions_per_episode)

    base = rollout(env, lambda o: np.zeros(1, dtype=np.float32), n)
    ctrl = rollout(env, lambda o: model.predict(o, deterministic=True)[0], n)

    h = len(ctrl["C_D"]) // 2   # second half, after the transient
    cd0, cd1 = base["C_D"][h:].mean(), ctrl["C_D"][h:].mean()
    print(f"mean C_D (second half): uncontrolled {cd0:.4f}, controlled {cd1:.4f}, "
          f"change {100 * (cd1 / cd0 - 1):+.2f} %")
    print(f"C_L rms: uncontrolled {base['C_L'][h:].std():.3f}, controlled {ctrl['C_L'][h:].std():.3f}")
    print(f"mean |a|: {np.abs(ctrl['a']).mean():.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        for d, lab in ((base, "uncontrolled"), (ctrl, "PPO")):
            ax[0].plot(d["t"], d["C_D"], label=lab)
            ax[1].plot(d["t"], d["C_L"], label=lab)
        ax[2].plot(ctrl["t"], ctrl["a"], color="C1")
        for a_, yl in zip(ax, ("$C_D$", "$C_L$", "action a")):
            a_.set_ylabel(yl); a_.grid(alpha=0.3)
        ax[0].legend(); ax[2].set_xlabel("time since episode start")
        fig.tight_layout()
        fig.savefig(cfg.results_dir / "evaluation.png", dpi=120)
        print("saved", cfg.results_dir / "evaluation.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
