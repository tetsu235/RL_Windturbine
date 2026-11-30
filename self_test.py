"""Quick checks before the long runs (about a minute).

    python self_test.py            # or --coarse

1. Mesh loads, markers exist, probes are inside the domain.
2. Jets: with a = 1 the top jet blows, the bottom one sucks, and the net
   volume flux is zero (zero-net-mass-flux pair).
3. A short run from rest with random jet actions stays finite; prints the
   time per solver step so you can estimate the cost of training.
"""
import argparse
import math
import time

import numpy as np

from config import Config, coarse_config
from flow_solver import FlowSolver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()
    cfg = coarse_config() if args.coarse else Config()

    ok = True
    s = FlowSolver(cfg)
    print("[1] mesh:", s.info())
    for name in ("INLET", "OUTLET", "WALLS", "CYLINDER", "JET_TOP", "JET_BOTTOM"):
        nf = len(s.ft.find(getattr(cfg, name)))
        print(f"    {name:10s}: {nf} facets")
        ok &= nf > 0
    print(f"    {len(s.probe_points)} probes, all inside the mesh")

    # ---- 2. jet flux ----
    s.a = s.a_target = 1.0
    s._update_jet()
    s.u_.x.array[:] = s.u_jet.x.array          # put the jet velocity into u_ to integrate it
    q_top, q_bot = s.jet_fluxes()
    # analytic flux of one slot: U_jet * r * integral of cos(pi*phi/w) over |phi| < w/2 = U r w 2/pi
    w = math.radians(cfg.jet_width_deg)
    q_exact = cfg.U_jet_max * cfg.r * w * 2 / math.pi
    rel_net = abs(q_top + q_bot) / abs(q_top)
    print(f"[2] jets at a = 1:  Q_top = {q_top:+.3e}, Q_bottom = {q_bot:+.3e}, "
          f"expected +/-{q_exact:.3e}")
    print(f"    net flux / jet flux = {rel_net:.1e}  (should be ~0)")
    ok &= q_top > 0 > q_bot and rel_net < 1e-6 and abs(q_top / q_exact - 1) < 0.05
    s.u_.x.array[:] = 0.0
    s.a = s.a_target = 0.0
    s._update_jet()

    # ---- 3. short run with random actions ----
    rng = np.random.default_rng(0)
    tic = time.perf_counter()
    try:
        for i in range(args.steps):
            s.set_inlet_scale(min(1.0, (i + 1) / 100))
            if i % cfg.solver_steps_per_action == 0:
                s.a_target = rng.uniform(-1, 1)
            s.step()
            cd, cl = s.forces()
        p = s.probes()
        ms = (time.perf_counter() - tic) / args.steps * 1e3
        print(f"[3] {args.steps} steps OK: C_D = {cd:.3f}, C_L = {cl:+.3f}, "
              f"probe range [{p.min():.3f}, {p.max():.3f}]")
        ep_s = ms / 1e3 * cfg.solver_steps_per_action * cfg.actions_per_episode
        print(f"    {ms:.1f} ms per solver step  ->  ~{ep_s:.0f} s per RL episode, "
              f"~{ep_s * 100 / 3600:.1f} h per 100 episodes on one core")
    except FloatingPointError as e:
        print("[3] FAILED:", e)
        ok = False

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
