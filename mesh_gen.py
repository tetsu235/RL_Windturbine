"""Generate the cylinder-with-two-jets mesh with Gmsh and save it as a .msh file.

Run once:
    python mesh_gen.py            # default mesh
    python mesh_gen.py --coarse   # faster, less accurate mesh

The cylinder boundary is built from 6 circular arcs so that each jet slot is
its own curve and gets its own physical tag (JET_TOP, JET_BOTTOM). That tag is
what lets the solver put the jet boundary condition only on the slot.
"""
import argparse
import math

import gmsh

from config import Config, coarse_config


def build_mesh(cfg: Config, show_gui: bool = False) -> None:
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("cylinder_jets")
    occ = gmsh.model.occ

    # ---- channel (rectangle as 4 lines) ----
    p1 = occ.addPoint(0.0, 0.0, 0.0)
    p2 = occ.addPoint(cfg.L, 0.0, 0.0)
    p3 = occ.addPoint(cfg.L, cfg.H, 0.0)
    p4 = occ.addPoint(0.0, cfg.H, 0.0)
    l_bottom = occ.addLine(p1, p2)
    l_outlet = occ.addLine(p2, p3)
    l_top = occ.addLine(p3, p4)
    l_inlet = occ.addLine(p4, p1)
    outer = occ.addCurveLoop([l_bottom, l_outlet, l_top, l_inlet])

    # ---- cylinder (6 arcs, two of them are the jet slots) ----
    top, bot = cfg.jet_angles_deg
    hw = 0.5 * cfg.jet_width_deg
    # angles of arc end points, going counter-clockwise from 0 deg
    angles = [0.0, top - hw, top + hw, 180.0, bot - hw, bot + hw]
    centre = occ.addPoint(cfg.cx, cfg.cy, 0.0)
    pts = [occ.addPoint(cfg.cx + cfg.r * math.cos(math.radians(a)),
                        cfg.cy + cfg.r * math.sin(math.radians(a)), 0.0)
           for a in angles]
    arcs = [occ.addCircleArc(pts[i], centre, pts[(i + 1) % len(pts)])
            for i in range(len(pts))]
    # arcs[1] goes from top-hw to top+hw  -> top jet
    # arcs[4] goes from bot-hw to bot+hw  -> bottom jet
    jet_top, jet_bottom = arcs[1], arcs[4]
    cylinder_wall = [arcs[0], arcs[2], arcs[3], arcs[5]]
    inner = occ.addCurveLoop(arcs)

    fluid = occ.addPlaneSurface([outer, inner])
    occ.synchronize()
    # (the centre point stays in the CAD model but is not in any physical
    #  group, so it is not written to the mesh file)

    # ---- physical groups = markers seen by dolfinx ----
    gmsh.model.addPhysicalGroup(2, [fluid], cfg.FLUID, name="Fluid")
    gmsh.model.addPhysicalGroup(1, [l_inlet], cfg.INLET, name="Inlet")
    gmsh.model.addPhysicalGroup(1, [l_outlet], cfg.OUTLET, name="Outlet")
    gmsh.model.addPhysicalGroup(1, [l_bottom, l_top], cfg.WALLS, name="Walls")
    gmsh.model.addPhysicalGroup(1, cylinder_wall, cfg.CYLINDER, name="Cylinder")
    gmsh.model.addPhysicalGroup(1, [jet_top], cfg.JET_TOP, name="JetTop")
    gmsh.model.addPhysicalGroup(1, [jet_bottom], cfg.JET_BOTTOM, name="JetBottom")

    # ---- mesh size fields ----
    field = gmsh.model.mesh.field
    # refine around the whole cylinder
    d_cyl = field.add("Distance")
    field.setNumbers(d_cyl, "EdgesList", arcs)
    field.setNumber(d_cyl, "Sampling", 200)
    t_cyl = field.add("Threshold")
    field.setNumber(t_cyl, "IField", d_cyl)
    field.setNumber(t_cyl, "LcMin", cfg.lc_cyl)
    field.setNumber(t_cyl, "LcMax", cfg.lc_far)
    field.setNumber(t_cyl, "DistMin", 0.2 * cfg.r)
    field.setNumber(t_cyl, "DistMax", 4.0 * cfg.r)
    # extra refinement on the jet slots
    d_jet = field.add("Distance")
    field.setNumbers(d_jet, "EdgesList", [jet_top, jet_bottom])
    field.setNumber(d_jet, "Sampling", 100)
    t_jet = field.add("Threshold")
    field.setNumber(t_jet, "IField", d_jet)
    field.setNumber(t_jet, "LcMin", cfg.lc_jet)
    field.setNumber(t_jet, "LcMax", cfg.lc_far)
    field.setNumber(t_jet, "DistMin", 0.1 * cfg.r)
    field.setNumber(t_jet, "DistMax", 1.0 * cfg.r)
    # wake box
    xmin, xmax, ymin, ymax = cfg.wake_box
    box = field.add("Box")
    field.setNumber(box, "VIn", cfg.lc_wake)
    field.setNumber(box, "VOut", cfg.lc_far)
    field.setNumber(box, "XMin", xmin)
    field.setNumber(box, "XMax", xmax)
    field.setNumber(box, "YMin", ymin)
    field.setNumber(box, "YMax", ymax)
    field.setNumber(box, "Thickness", 0.1)
    fmin = field.add("Min")
    field.setNumbers(fmin, "FieldsList", [t_cyl, t_jet, box])
    field.setAsBackgroundMesh(fmin)
    # let the background field alone decide the element size
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    # ---- generate: triangles, then curved (2nd order) geometry ----
    gmsh.option.setNumber("Mesh.Algorithm", 6)   # Frontal-Delaunay
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)

    cfg.mesh_file.parent.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(cfg.mesh_file))
    n_tri = len(gmsh.model.mesh.getElementsByType(9)[0])  # type 9 = 6-node triangle
    print(f"Wrote {cfg.mesh_file}  ({n_tri} triangles)")

    if show_gui:
        gmsh.fltk.run()
    gmsh.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coarse", action="store_true", help="use the coarse mesh settings")
    parser.add_argument("--gui", action="store_true", help="open the Gmsh window to inspect the mesh")
    args = parser.parse_args()
    build_mesh(coarse_config() if args.coarse else Config(), show_gui=args.gui)
