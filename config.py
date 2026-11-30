"""All case parameters in one place.

Geometry and flow follow the DFG 2D-2 benchmark (Schäfer & Turek 1996), which
is also the setup of Rabault et al. (2019, JFM):
    channel 2.2 x 0.41, cylinder D = 0.1 centred at (0.2, 0.2),
    parabolic inflow with U_max = 1.5 (U_mean = 1.0), nu = 1e-3  ->  Re = 100.

Two jets sit on the cylinder at 90 deg (top) and 270 deg (bottom). They always
blow/suck in opposite directions, so the net mass flux is zero (like a real
synthetic jet pair), and the agent controls a single number a in [-1, 1].
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    # ---------------- geometry ----------------
    L: float = 2.2              # channel length
    H: float = 0.41             # channel height
    cx: float = 0.2             # cylinder centre x
    cy: float = 0.2             # cylinder centre y
    r: float = 0.05             # cylinder radius (D = 0.1)
    jet_angles_deg: tuple = (90.0, 270.0)   # jet centres (top, bottom)
    jet_width_deg: float = 10.0             # angular width of each slot

    # ---------------- mesh sizes ----------------
    # Smaller numbers = finer mesh = more accurate but slower.
    lc_far: float = 0.03        # far field
    lc_cyl: float = 0.008       # on the cylinder surface
    lc_jet: float = 0.004       # on the jet slots (slot is ~0.0087 wide)
    lc_wake: float = 0.012      # box behind the cylinder where vortices shed
    wake_box: tuple = (0.2, 1.0, 0.1, 0.3)  # xmin, xmax, ymin, ymax

    # ---------------- flow ----------------
    U_max: float = 1.5          # centreline inflow velocity
    U_mean: float = 1.0         # mean inflow velocity (reference for C_D, C_L)
    nu: float = 1.0e-3          # kinematic viscosity
    rho: float = 1.0

    # ---------------- time stepping ----------------
    dt: float = 5.0e-4          # solver time step

    # ---------------- jets ----------------
    U_jet_max: float = 1.0      # peak jet velocity when |a| = 1
    action_smoothing: float = 0.1   # per solver step: a += s * (a_target - a)

    # ---------------- RL ----------------
    solver_steps_per_action: int = 50    # 50 * 5e-4 = 0.025 s per RL step
    actions_per_episode: int = 80        # 80 * 0.025 = 2 s (about 6 shedding periods)
    n_history: int = 2                   # probe snapshots stacked in the observation
    lift_penalty: float = 0.2            # weight of the |C_L| term in the reward (see cylinder_env.py)
    action_penalty: float = 0.0          # optional extra cost: - action_penalty * a^2

    # ---------------- baseline / restart ----------------
    T_spinup: float = 8.0       # uncontrolled run length to reach periodic shedding
    T_stats: float = 2.0        # last part of the spin-up used for statistics
    kick_amplitude: float = 0.5 # brief jet "kick" at the start to trigger shedding sooner
    kick_duration: float = 0.1

    # ---------------- files ----------------
    mesh_file: Path = field(default_factory=lambda: ROOT / "mesh" / "cylinder_jets.msh")
    restart_file: Path = field(default_factory=lambda: ROOT / "results" / "baseline_restart.npz")
    results_dir: Path = field(default_factory=lambda: ROOT / "results")

    # Facet markers (physical groups in the mesh)
    FLUID: int = 1
    INLET: int = 2
    OUTLET: int = 3
    WALLS: int = 4
    CYLINDER: int = 5
    JET_TOP: int = 6
    JET_BOTTOM: int = 7

    @property
    def D(self) -> float:
        return 2.0 * self.r

    @property
    def Re(self) -> float:
        return self.U_mean * self.D / self.nu


def coarse_config() -> Config:
    """A faster, less accurate mesh for quick experiments and debugging."""
    return Config(lc_far=0.04, lc_cyl=0.012, lc_jet=0.006, lc_wake=0.02,
                  mesh_file=ROOT / "mesh" / "cylinder_jets_coarse.msh",
                  restart_file=ROOT / "results" / "baseline_restart_coarse.npz")
