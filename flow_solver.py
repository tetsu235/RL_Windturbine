"""2D incompressible Navier-Stokes around a cylinder with two jets (dolfinx 0.11).

The numerical scheme is the one in Jørgen Dokken's FEniCSx tutorial
"Test problem 2: Flow past a cylinder (DFG 2D-3 benchmark)":
Taylor-Hood elements (P2 velocity, P1 pressure), incremental pressure
correction (IPCS), Crank-Nicolson for diffusion and a semi-implicit
Adams-Bashforth treatment of the convection term.

What is added on top of the tutorial:
  * jet boundary condition on the two slots, with an amplitude that can be
    changed between time steps (this is how the RL agent acts on the flow),
  * force coefficients from the full stress tensor (correct also on the jets),
  * pressure probes (what the agent observes),
  * saving / loading the flow state (restart from a developed flow).

Everything runs on MPI.COMM_SELF: one environment = one process = one core.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import ufl
from basix.ufl import element
from dolfinx.fem import (Constant, Function, assemble_scalar, dirichletbc,
                         extract_function_spaces, form, functionspace,
                         locate_dofs_topological)
from dolfinx.fem.petsc import (apply_lifting, assemble_matrix, assemble_vector,
                               create_matrix, create_vector, set_bc)
from dolfinx.geometry import (bb_tree, compute_colliding_cells,
                              compute_collisions_points)
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI
from petsc4py import PETSc

from config import Config


def default_probe_points(cfg: Config) -> np.ndarray:
    """Pressure probe locations, shape (N, 3).

    16 probes on a ring just outside the cylinder surface (like pressure taps),
    plus a 5 x 3 grid in the near wake.  Change freely - the observation size
    follows the number of points.
    """
    ring_r = 1.15 * cfg.r
    ang = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ring = np.column_stack([cfg.cx + ring_r * np.cos(ang),
                            cfg.cy + ring_r * np.sin(ang),
                            np.zeros_like(ang)])
    xs = cfg.cx + cfg.D * np.array([1.0, 1.5, 2.0, 3.0, 4.0])
    ys = cfg.cy + cfg.D * np.array([-0.5, 0.0, 0.5])
    X, Y = np.meshgrid(xs, ys)
    wake = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    return np.vstack([ring, wake])


class FlowSolver:
    def __init__(self, cfg: Config | None = None, probe_points: np.ndarray | None = None,
                 comm: MPI.Comm = MPI.COMM_SELF):
        self.cfg = cfg = cfg or Config()
        if not cfg.mesh_file.exists():
            raise FileNotFoundError(f"{cfg.mesh_file} not found - run mesh_gen.py first")

        # ---------------- mesh ----------------
        mesh_data = gmshio.read_from_msh(str(cfg.mesh_file), comm, 0, gdim=2)
        self.mesh = mesh = mesh_data.mesh
        self.ft = ft = mesh_data.facet_tags
        fdim = mesh.topology.dim - 1

        # ---------------- spaces ----------------
        V = functionspace(mesh, element("Lagrange", mesh.basix_cell(), 2, shape=(2,)))
        Q = functionspace(mesh, element("Lagrange", mesh.basix_cell(), 1))
        self.V, self.Q = V, Q

        # ---------------- boundary conditions ----------------
        # inlet: parabolic profile, scaled by inlet_scale (used for a smooth start)
        self.u_inlet_base = Function(V)
        self.u_inlet_base.interpolate(
            lambda x: np.vstack([4.0 * cfg.U_max * x[1] * (cfg.H - x[1]) / cfg.H**2,
                                 np.zeros(x.shape[1])]))
        self.u_inlet = Function(V)
        self.inlet_scale = 1.0
        self.u_inlet.x.array[:] = self.u_inlet_base.x.array

        zero = np.zeros(2, dtype=PETSc.ScalarType)
        bc_in = dirichletbc(self.u_inlet, locate_dofs_topological(V, fdim, ft.find(cfg.INLET)))
        bc_walls = dirichletbc(zero, locate_dofs_topological(V, fdim, ft.find(cfg.WALLS)), V)
        bc_cyl = dirichletbc(zero, locate_dofs_topological(V, fdim, ft.find(cfg.CYLINDER)), V)

        # jets: u = a * U_jet_max * shape(x); the shape is +profile*n on the top slot
        # and -profile*n on the bottom slot, so the two fluxes always cancel.
        self.jet_shape = Function(V)
        self.jet_shape.interpolate(self._jet_shape_expression)
        self.u_jet = Function(V)
        jet_facets = np.concatenate([ft.find(cfg.JET_TOP), ft.find(cfg.JET_BOTTOM)])
        bc_jet = dirichletbc(self.u_jet, locate_dofs_topological(V, fdim, jet_facets))
        self.bcu = [bc_in, bc_walls, bc_cyl, bc_jet]
        self.bcp = [dirichletbc(PETSc.ScalarType(0.0),
                                locate_dofs_topological(Q, fdim, ft.find(cfg.OUTLET)), Q)]

        # ---------------- unknowns ----------------
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        p, q = ufl.TrialFunction(Q), ufl.TestFunction(Q)
        self.u_ = Function(V, name="u")
        self.u_s = Function(V)
        self.u_n = Function(V)
        self.u_n1 = Function(V)
        self.p_ = Function(Q, name="p")
        self.phi = Function(Q)

        k = Constant(mesh, PETSc.ScalarType(cfg.dt))
        mu = Constant(mesh, PETSc.ScalarType(cfg.nu * cfg.rho))
        rho = Constant(mesh, PETSc.ScalarType(cfg.rho))
        u_n, u_n1, p_, u_s, phi = self.u_n, self.u_n1, self.p_, self.u_s, self.phi
        dot, inner, grad, div, nabla_grad, dx = (ufl.dot, ufl.inner, ufl.grad, ufl.div,
                                                 ufl.nabla_grad, ufl.dx)

        # step 1: tentative velocity
        F1 = rho / k * dot(u - u_n, v) * dx
        F1 += inner(dot(1.5 * u_n - 0.5 * u_n1, 0.5 * nabla_grad(u + u_n)), v) * dx
        F1 += 0.5 * mu * inner(grad(u + u_n), grad(v)) * dx - dot(p_, div(v)) * dx
        self.a1, self.L1 = form(ufl.lhs(F1)), form(ufl.rhs(F1))
        self.A1 = create_matrix(self.a1)
        self.b1 = create_vector(extract_function_spaces(self.L1))
        # step 2: pressure correction
        self.a2 = form(dot(grad(p), grad(q)) * dx)
        self.L2 = form(-rho / k * dot(div(u_s), q) * dx)
        self.A2 = assemble_matrix(self.a2, bcs=self.bcp)
        self.A2.assemble()
        self.b2 = create_vector(extract_function_spaces(self.L2))
        # step 3: velocity correction
        self.a3 = form(rho * dot(u, v) * dx)
        self.L3 = form(rho * dot(u_s, v) * dx - k * dot(nabla_grad(phi), v) * dx)
        self.A3 = assemble_matrix(self.a3)
        self.A3.assemble()
        self.b3 = create_vector(extract_function_spaces(self.L3))

        self.ksp1 = PETSc.KSP().create(comm)
        self.ksp1.setOperators(self.A1)
        self.ksp1.setType(PETSc.KSP.Type.BCGS)
        self.ksp1.getPC().setType(PETSc.PC.Type.JACOBI)
        self.ksp2 = PETSc.KSP().create(comm)
        self.ksp2.setOperators(self.A2)
        self.ksp2.setType(PETSc.KSP.Type.MINRES)
        pc2 = self.ksp2.getPC()
        pc2.setType(PETSc.PC.Type.HYPRE)
        pc2.setHYPREType("boomeramg")
        self.ksp3 = PETSc.KSP().create(comm)
        self.ksp3.setOperators(self.A3)
        self.ksp3.setType(PETSc.KSP.Type.CG)
        self.ksp3.getPC().setType(PETSc.PC.Type.SOR)

        # ---------------- forces on cylinder + jets ----------------
        n = -ufl.FacetNormal(mesh)          # points out of the body, into the fluid
        ds = ufl.Measure("ds", domain=mesh, subdomain_data=ft)
        d_body = ds((cfg.CYLINDER, cfg.JET_TOP, cfg.JET_BOTTOM))
        sigma = -self.p_ * ufl.Identity(2) + mu * (grad(self.u_) + grad(self.u_).T)
        traction = sigma * n
        coef = 2.0 / (cfg.rho * cfg.U_mean**2 * cfg.D)
        self.drag_form = form(coef * traction[0] * d_body)
        self.lift_form = form(coef * traction[1] * d_body)
        # jet volume fluxes (for checking zero net mass flux), positive = blowing
        self.q_top_form = form(dot(self.u_, n) * ds(cfg.JET_TOP))
        self.q_bot_form = form(dot(self.u_, n) * ds(cfg.JET_BOTTOM))

        # ---------------- probes ----------------
        pts = default_probe_points(cfg) if probe_points is None else np.asarray(probe_points)
        tree = bb_tree(mesh, mesh.topology.dim)
        cands = compute_collisions_points(tree, pts)
        coll = compute_colliding_cells(mesh, cands, pts)
        cells = []
        for i in range(len(pts)):
            links = coll.links(i)
            if len(links) == 0:
                raise ValueError(f"probe {i} at {pts[i]} is outside the mesh")
            cells.append(links[0])
        self.probe_points = pts
        self.probe_cells = np.asarray(cells, dtype=np.int32)

        # ---------------- time / actuation ----------------
        self.t = 0.0
        self.a_target = 0.0     # what the agent asked for
        self.a = 0.0            # what is applied (smoothed toward a_target)
        self._update_jet()

    # ------------------------------------------------------------------
    def _jet_shape_expression(self, x):
        cfg = self.cfg
        theta = np.degrees(np.arctan2(x[1] - cfg.cy, x[0] - cfg.cx)) % 360.0
        nx, ny = np.cos(np.radians(theta)), np.sin(np.radians(theta))
        vals = np.zeros((2, x.shape[1]))
        hw = 0.5 * cfg.jet_width_deg
        for centre, sign in zip(cfg.jet_angles_deg, (1.0, -1.0)):
            d = (theta - centre + 180.0) % 360.0 - 180.0          # angle from jet centre
            prof = np.where(np.abs(d) <= hw, np.cos(np.pi * d / cfg.jet_width_deg), 0.0)
            vals[0] += sign * prof * nx
            vals[1] += sign * prof * ny
        return vals

    def _update_jet(self):
        self.u_jet.x.array[:] = (self.a * self.cfg.U_jet_max) * self.jet_shape.x.array

    def set_inlet_scale(self, s: float):
        self.inlet_scale = s
        self.u_inlet.x.array[:] = s * self.u_inlet_base.x.array

    # ------------------------------------------------------------------
    def step(self):
        """Advance the flow by one solver time step dt."""
        self.t += self.cfg.dt
        self.a += self.cfg.action_smoothing * (self.a_target - self.a)
        self._update_jet()

        # step 1
        self.A1.zeroEntries()
        assemble_matrix(self.A1, self.a1, bcs=self.bcu)
        self.A1.assemble()
        with self.b1.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b1, self.L1)
        apply_lifting(self.b1, [self.a1], [self.bcu])
        self.b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b1, self.bcu)
        self.ksp1.solve(self.b1, self.u_s.x.petsc_vec)
        self.u_s.x.scatter_forward()
        # step 2
        with self.b2.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b2, self.L2)
        apply_lifting(self.b2, [self.a2], [self.bcp])
        self.b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b2, self.bcp)
        self.ksp2.solve(self.b2, self.phi.x.petsc_vec)
        self.phi.x.scatter_forward()
        self.p_.x.petsc_vec.axpy(1.0, self.phi.x.petsc_vec)
        self.p_.x.scatter_forward()
        # step 3
        with self.b3.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b3, self.L3)
        self.b3.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        self.ksp3.solve(self.b3, self.u_.x.petsc_vec)
        self.u_.x.scatter_forward()

        # shift time levels
        self.u_n1.x.array[:] = self.u_n.x.array
        self.u_n.x.array[:] = self.u_.x.array

    # ------------------------------------------------------------------
    def forces(self) -> tuple[float, float]:
        """Drag and lift coefficients (C_D, C_L) on cylinder + jets."""
        cd = float(assemble_scalar(self.drag_form))
        cl = float(assemble_scalar(self.lift_form))
        if not (np.isfinite(cd) and np.isfinite(cl)):
            raise FloatingPointError(f"simulation diverged at t = {self.t:.4f}")
        return cd, cl

    def jet_fluxes(self) -> tuple[float, float]:
        """Volume flux through (top, bottom) jet, positive = blowing out."""
        return float(assemble_scalar(self.q_top_form)), float(assemble_scalar(self.q_bot_form))

    def probes(self) -> np.ndarray:
        """Pressure at the probe points, shape (N,)."""
        return self.p_.eval(self.probe_points, self.probe_cells).ravel().copy()

    # ------------------------------------------------------------------
    def get_state(self) -> dict:
        return {"u_n": self.u_n.x.array.copy(), "u_n1": self.u_n1.x.array.copy(),
                "p": self.p_.x.array.copy(), "t": self.t, "a": self.a}

    def set_state(self, s: dict):
        if s["u_n"].shape != self.u_n.x.array.shape or s["p"].shape != self.p_.x.array.shape:
            raise ValueError("restart state does not match this mesh - rerun make_baseline.py")
        self.u_n.x.array[:] = s["u_n"]
        self.u_.x.array[:] = s["u_n"]
        self.u_n1.x.array[:] = s["u_n1"]
        self.p_.x.array[:] = s["p"]
        self.t = float(s["t"])
        self.a = self.a_target = float(s.get("a", 0.0))
        self._update_jet()

    def mesh_fingerprint(self) -> np.ndarray:
        """A few numbers that change if the mesh / dof ordering changes."""
        X = self.V.tabulate_dof_coordinates()
        return np.array([X.shape[0], X[:, 0].sum(), X[:, 1].sum(), (X[:, 0] * X[:, 1]).sum()])

    def info(self) -> str:
        nc = self.mesh.topology.index_map(2).size_local
        nu = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs
        npr = self.Q.dofmap.index_map.size_local
        s = f"{nc} cells, {nu} velocity dofs, {npr} pressure dofs"
        try:
            h = self.mesh.h(2, np.arange(nc, dtype=np.int32)).min()
            cfl = (self.cfg.U_max + self.cfg.U_jet_max) * self.cfg.dt / h
            s += f", h_min = {h:.4f}, CFL estimate (U_max + U_jet) = {cfl:.2f}"
        except Exception:   # h() may not support every geometry type
            pass
        return s
