"""Train a PPO agent with Stable-Baselines3, one CFD environment per CPU core.

    python train_ppo.py --n-envs 4 --episodes 300          # add --coarse for the fast mesh

Each environment runs in its own process (the "one core per environment"
strategy). One PPO update uses one full episode from every environment.
Progress (episode return, losses) is written to results/ppo/progress.csv,
checkpoints to results/ppo/checkpoints/, and the final model to results/ppo/model.zip.
Re-run with --resume to continue from the last saved model.

Choice of gamma: one RL step is 0.025 s, the shedding period about 0.33 s
(~13 steps). A horizon of 2-3 periods (~30 steps) gives gamma ~ 0.97.
"""
import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from config import Config, coarse_config


def make_env(coarse: bool, rank: int):
    def _init():
        from cylinder_env import CylinderJetEnv   # imported inside the worker process
        env = CylinderJetEnv(coarse_config() if coarse else Config())
        env.reset(seed=1000 + rank)
        return env
    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--n-envs", type=int, default=4, help="parallel CFD environments (CPU cores)")
    ap.add_argument("--episodes", type=int, default=300, help="total episodes over all environments")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = coarse_config() if args.coarse else Config()
    out = cfg.results_dir / ("ppo_coarse" if args.coarse else "ppo")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    fns = [make_env(args.coarse, i) for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(fns)
    venv = VecMonitor(venv, str(out / "monitor"))

    n_steps = cfg.actions_per_episode                    # one episode per env per update
    rollout = n_steps * args.n_envs
    batch = max(16, rollout // 4)
    while rollout % batch:                               # batch must divide the rollout
        batch -= 1

    if args.resume and (out / "model.zip").exists():
        model = PPO.load(out / "model.zip", env=venv)
        print("resumed from", out / "model.zip")
    else:
        model = PPO("MlpPolicy", venv,
                    n_steps=n_steps, batch_size=batch, n_epochs=10,
                    learning_rate=3e-4, gamma=0.97, gae_lambda=0.95,
                    clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
                    verbose=1)
    model.set_logger(configure(str(out), ["stdout", "csv"]))

    total_timesteps = args.episodes * cfg.actions_per_episode
    ckpt = CheckpointCallback(save_freq=max(1, 10 * n_steps), save_path=str(out / "checkpoints"),
                              name_prefix="ppo")
    model.learn(total_timesteps=total_timesteps, callback=ckpt,
                reset_num_timesteps=not args.resume)
    model.save(out / "model")
    venv.close()
    print("saved", out / "model.zip")


if __name__ == "__main__":
    main()
