"""Run the uncontrolled flow until vortex shedding is periodic, check it against
the DFG 2D-2 benchmark, and save restart snapshots for the RL environment.

    python make_baseline.py            # default mesh  (~16000 steps, minutes to tens of minutes)
    python make_baseline.py --coarse   # coarse mesh, faster

Outputs in results/:
    baseline_restart.npz   snapshots of the developed flow at different shedding
                           phases + reference values (mean drag, probe statistics)
    baseline_forces.png    C_D and C_L versus time
    baseline_u.bp, _p.bp   final flow field for ParaView (if ADIOS2 is available)
"""
import argparse
import time

import numpy as np

from config import Config, coarse_config
from flow_solver import FlowSolver

# DFG 2D-2 reference ranges (Schäfer & Turek, 1996)
REF = {"C_D max": (3.22, 3.24), "C_L max": (0.99, 1.01), "St": (0.295, 0.305)}


def strouhal(t, cl, D, U):
    """Shedding frequency from upward zero crossings of the lift coefficient."""
    s = np.sign(cl - cl.mean())
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(up) < 3:
        return np.nan
    # linear interpolation of crossing times
    tc = t[up] - (cl[up] - cl.mean()) * (t[up + 1] - t[up]) / (cl[up + 1] - cl[up])
    period = np.mean(np.diff(tc))
    return D / (U * period)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--T", type=float, default=None, help="override spin-up time")
    ap.add_argument("--n-snapshots", type=int, default=10,
                    help="restart snapshots saved over the last ~1.5 shedding periods")
    args = ap.parse_args()
    cfg = coarse_config() if args.coarse else Config()
    T = args.T or cfg.T_spinup

    solver = FlowSolver(cfg)
    print(solver.info())
    n_steps = int(round(T / cfg.dt))
    n_stats = int(round(cfg.T_stats / cfg.dt))
    snap_window = 0.5                                     # seconds, ~1.5 shedding periods
    snap_steps = set(np.linspace(n_steps - int(snap_window / cfg.dt), n_steps,
                                 args.n_snapshots, dtype=int).tolist())
    ramp = 0.5                                            # smooth inflow start, seconds

    t_hist, cd_hist, cl_hist, probe_hist, snaps = [], [], [], [], []
    tic = time.perf_counter()
    for i in range(1, n_steps + 1):
        t_next = i * cfg.dt
        solver.set_inlet_scale(0.5 * (1 - np.cos(np.pi * min(t_next / ramp, 1.0))))
        # short asymmetric jet kick: breaks the symmetry so shedding starts sooner
        solver.a_target = cfg.kick_amplitude if ramp < t_next < ramp + cfg.kick_duration else 0.0
        solver.step()
        cd, cl = solver.forces()
        t_hist.append(solver.t); cd_hist.append(cd); cl_hist.append(cl)
        if i > n_steps - n_stats:
            probe_hist.append(solver.probes())
        if i in snap_steps:
            snaps.append(solver.get_state())
        if i % int(round(0.5 / cfg.dt)) == 0:
            el = time.perf_counter() - tic
            print(f"t = {solver.t:5.2f}  C_D = {cd:6.3f}  C_L = {cl:+6.3f}   "
                  f"[{el:6.0f} s elapsed, {el / i * 1e3:5.1f} ms/step, "
                  f"~{el / i * (n_steps - i) / 60:4.1f} min left]")

    t, cd, cl = map(np.asarray, (t_hist, cd_hist, cl_hist))
    w = slice(-n_stats, None)
    res = {"C_D mean": cd[w].mean(), "C_D max": cd[w].max(), "C_L max": cl[w].max(),
           "St": strouhal(t[w], cl[w], cfg.D, cfg.U_mean)}
    print("\nLast {:.1f} s of the run vs DFG 2D-2 benchmark:".format(cfg.T_stats))
    for k, val in res.items():
        ref = REF.get(k)
        tag = "" if ref is None else f"   reference {ref[0]} - {ref[1]}"
        print(f"  {k:9s} = {val:7.4f}{tag}")
    if np.ptp(cl[w]) < 0.1:
        print("  WARNING: lift is not oscillating - shedding has not developed. "
              "Run longer (--T) or check the mesh.")

    # mean |C_L| averaged over RL-step-long windows, the uncontrolled value of the lift term
    n_a = cfg.solver_steps_per_action
    cl_w = cl[w][: (n_stats // n_a) * n_a].reshape(-1, n_a).mean(axis=1)
    C_L_abs0 = np.abs(cl_w).mean()

    probes = np.asarray(probe_hist)
    cfg.restart_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cfg.restart_file,
             u_n=np.stack([s["u_n"] for s in snaps]),
             u_n1=np.stack([s["u_n1"] for s in snaps]),
             p=np.stack([s["p"] for s in snaps]),
             t=np.array([s["t"] for s in snaps]),
             C_D0=res["C_D mean"],
             C_L_abs0=C_L_abs0,
             probe_mean=probes.mean(axis=0),
             probe_std=probes.std(axis=0) + 1e-8,
             fingerprint=solver.mesh_fingerprint())
    print(f"\nSaved {len(snaps)} restart snapshots to {cfg.restart_file}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        ax[0].plot(t, cd); ax[0].set_ylabel("$C_D$"); ax[0].grid(alpha=0.3)
        ax[1].plot(t, cl); ax[1].set_ylabel("$C_L$"); ax[1].set_xlabel("t"); ax[1].grid(alpha=0.3)
        ax[0].set_ylim(cd[w].min() - 0.3, cd[w].max() + 0.3)
        fig.tight_layout()
        fig.savefig(cfg.results_dir / "baseline_forces.png", dpi=120)
        print(f"Saved {cfg.results_dir / 'baseline_forces.png'}")
    except ImportError:
        print("(matplotlib not installed - skipping plot)")

    try:
        from dolfinx.io import VTXWriter
        for f, name in ((solver.u_, "u"), (solver.p_, "p")):
            with VTXWriter(solver.mesh.comm, cfg.results_dir / f"baseline_{name}.bp", [f],
                           engine="BP4") as vtx:
                vtx.write(solver.t)
        print(f"Saved final flow field to {cfg.results_dir}/baseline_u.bp and baseline_p.bp")
    except Exception as e:  # ADIOS2 missing, etc.
        print(f"(could not write ParaView files: {e})")


if __name__ == "__main__":
    main()
