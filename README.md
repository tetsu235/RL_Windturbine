# Cylinder with synthetic jets: DRL flow control starter (dolfinx 0.11)

The Rabault et al. (2019) benchmark case, rebuilt for FEniCSx/dolfinx 0.11:
a cylinder at Re = 100 in the DFG 2D-2 channel, two jets on top and bottom
(zero net mass flux), and a PPO agent that learns to reduce drag.
Build and debug the RL pipeline here first, then move to an airfoil.

## Files

| File | What it does |
|---|---|
| `config.py` | Every parameter: geometry, mesh sizes, time step, jets, RL settings |
| `mesh_gen.py` | Builds the Gmsh mesh with the two jet slots as separately tagged curves |
| `flow_solver.py` | Navier–Stokes solver (scheme from Dokken's DFG tutorial) + jet BC, forces, probes, save/load state |
| `self_test.py` | Quick checks: markers, jet flux (zero net mass flux), short stable run, cost per step |
| `make_baseline.py` | Uncontrolled run to periodic shedding, check vs DFG 2D-2, save restart snapshots |
| `cylinder_env.py` | Gymnasium environment (state, action, reward, episodes) |
| `check_env.py` | Gymnasium API check + one uncontrolled and one random episode |
| `open_loop_test.py` | Classical sinusoidal forcing: the baseline the agent must beat |
| `train_ppo.py` | PPO (Stable-Baselines3), one CFD environment per CPU core |
| `evaluate.py` | Trained agent vs uncontrolled flow, plot of C_D, C_L and action |

## 1. Extra packages (in your WSL terminal)

```bash
conda activate windturbin_rl
conda install -c conda-forge matplotlib
pip install gymnasium stable-baselines3          # skip if already installed
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 2. Run, in this order

```bash
cd ~/projects/flow-rl/windturbin_rl

python mesh_gen.py --coarse        # mesh (add --gui to look at it in Gmsh)
python self_test.py --coarse       # must end with "ALL CHECKS PASSED"
python make_baseline.py --coarse   # uncontrolled run, ~16000 steps
python check_env.py --coarse       # no-control episode should give return ~ 0
python open_loop_test.py --coarse --amp 0.5 --freq 3
python train_ppo.py --coarse --n-envs 4 --episodes 300
python evaluate.py --coarse
```

Start with `--coarse` everywhere: same physics, faster. Once everything works,
repeat without `--coarse` for the default (finer, more accurate) mesh.
The two meshes have separate result files, so they don't overwrite each other.

`--n-envs` should be at most the number of CPU cores you can spare
(check with `nproc`). `self_test.py` prints the time per solver step and an
estimate of hours per 100 episodes, so you can plan the training length.

## 3. What to check at each step

- **make_baseline.py** prints C_D max, C_L max and the Strouhal number next to
  the DFG 2D-2 reference ranges (C_D max 3.22–3.24, C_L max 0.99–1.01,
  St 0.295–0.305). The default mesh should land within a few percent; the coarse
  mesh will be further off but should still shed periodically. If the lift is not
  oscillating, the script warns you; run longer with `--T 12`.
  Open `results/baseline_forces.png`: by the end, C_L should be a clean sine wave.
- **check_env.py**: the no-control return should be close to 0 (the reward is
  measured relative to the uncontrolled flow), and the random episode must not diverge.
- **Training**: watch `ep_rew_mean` in the terminal or in `results/ppo*/progress.csv`.
  It should rise above 0 as the agent learns to reduce drag.
  Rabault et al. reported about 8 % drag reduction for this case.

## 4. Where the RL design decisions live

- RL step, episode length, history: `solver_steps_per_action`, `actions_per_episode`,
  `n_history` in `config.py`
- Reward weights: `lift_penalty`, `action_penalty` in `config.py`
- Discount factor gamma and PPO settings: `train_ppo.py`
- Probe locations (what the agent sees): `default_probe_points()` in `flow_solver.py`
- Jet strength: `U_jet_max` in `config.py`

If you change the mesh or anything that changes the flow (mesh sizes, dt, U_max, nu),
rerun `mesh_gen.py` and `make_baseline.py`; the environment refuses to start
with a restart file that doesn't match the mesh.

## Viewing the flow

`make_baseline.py` writes `results/baseline_u.bp` and `baseline_p.bp`.
Open them in ParaView on Windows (ADIOS2VTXReader) via
`\\wsl$\Ubuntu\home\<your-username>\projects\flow-rl\windturbin_rl\results`.

## References

- Rabault, Kuchta, Jensen, Réglade, Cerardi (2019), *Artificial neural networks
  trained through deep reinforcement learning discover control strategies for
  active flow control*, J. Fluid Mech. 865.
- Schäfer & Turek (1996), *Benchmark computations of laminar flow around a cylinder*.
- J. S. Dokken, *The FEniCSx tutorial*, "Test problem 2: Flow past a cylinder".
