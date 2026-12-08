r"""Multi-Frame Triangulated Whitebox Structures for Milestone D Geo-Reset v3 (0.00-10.00s):

Updates over v2:
  - Preserves verified S1_Col0p88s, S2_Girder4p73s, S3_Gantry6p50s (frozen triangulated Yellow Trolley & 6.70s Right Sweep),
    S5_Mid8p28s_CenterArm, S6_OreHopper9p08s.
  - S4_Mid7p38s_SteelExcavator: shrinks oversized orange cube into a sleek low-profile film-proportional conveyor/excavator + slim red tip.
  - S6_Chevron9p08s_LeftSlenderTruss: removes giant gray apex cube -> narrow slender transfer head + short angled discharge chute,
    cleared >= 7.5m from 8.50-9.00s camera and extended to bottom edge v >= 1.00 at 9.25s!
  - S6_Chevron9p08s_RightSlenderTruss: re-triangulated forward & elevated, extended to bottom edge v >= 1.00 at 9.25s!
  - NEW S6_FgRig_9p83s (3 dark charcoal-steel sub-objects, 0.0% coverage at 9.08s & 9.25s, sweeping full-frame at 9.83s):
      * S6_FgRig_9p83s_LeftBoom: massive heavy horizontal lattice truss boom + A-frame trestle
      * S6_FgRig_9p83s_ArchCanopy: upper-center semicircular arched crane hoop/gantry canopy + vertical legs
      * S6_FgRig_9p83s_RightMass: massive multi-tiered dark-steel excavator/crusher superstructure + diagonal face girders

Pure fast Workbench whitebox geometry — ZERO Cycles, ZERO fog, ZERO slag scatter, ZERO 39 towers.
"""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector


def _ortho_frame_from_dir(d: Vector) -> tuple[Vector, Vector, Vector]:
    z = d.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(z.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    x = ref.cross(z).normalized()
    y = z.cross(x).normalized()
    return x, y, z


def _add_beam_bm(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, wx: float, wy: float) -> None:
    vec = p1 - p0
    L = vec.length
    if L < 1e-4:
        return
    x, y, z = _ortho_frame_from_dir(vec)
    rot = Matrix((x, y, z)).transposed().to_4x4()
    mat = Matrix.Translation((p0 + p1) * 0.5) @ rot @ Matrix.Diagonal((wx, wy, L, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def _add_cyl_bm(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, radius: float, segs: int = 8) -> None:
    vec = p1 - p0
    L = vec.length
    if L < 1e-4:
        return
    x, y, z = _ortho_frame_from_dir(vec)
    rot = Matrix((x, y, z)).transposed().to_4x4()
    mat = Matrix.Translation((p0 + p1) * 0.5) @ rot
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=radius, radius2=radius, depth=L, matrix=mat,
    )


def _add_open_lattice_truss_bm(
    bm: bmesh.types.BMesh,
    p0: Vector,
    p1: Vector,
    width: float,
    depth: float,
    chord_w: float,
    bay_len: float,
    with_deck: bool = False,
) -> None:
    vec = p1 - p0
    L = vec.length
    if L < 0.2:
        return
    x, y, z = _ortho_frame_from_dir(vec)
    hx, hy = width * 0.5, depth * 0.5
    corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    for cx, cy in corners:
        off = x * cx + y * cy
        _add_beam_bm(bm, p0 + off, p1 + off, chord_w, chord_w)
    n_bays = max(2, int(round(L / bay_len)))
    strut_w = chord_w * 0.72
    for b in range(n_bays + 1):
        pc = p0.lerp(p1, b / n_bays)
        pts = [pc + x * cx + y * cy for cx, cy in corners]
        for k in range(4):
            _add_beam_bm(bm, pts[k], pts[(k + 1) % 4], strut_w, strut_w)
        if b < n_bays:
            pc2 = p0.lerp(p1, (b + 1) / n_bays)
            pts2 = [pc2 + x * cx + y * cy for cx, cy in corners]
            for k in range(4):
                kn = (k + 1) % 4
                if (b + k) % 2 == 0:
                    _add_beam_bm(bm, pts[k], pts2[kn], strut_w * 0.85, strut_w * 0.85)
                else:
                    _add_beam_bm(bm, pts[kn], pts2[k], strut_w * 0.85, strut_w * 0.85)
    if with_deck:
        deck_off = -y * (hy * 0.35)
        _add_beam_bm(bm, p0 + deck_off, p1 + deck_off, width * 0.84, max(0.12, chord_w * 0.9))


def _finalize_bm_obj(bm: bmesh.types.BMesh, name: str, color: tuple[float, float, float, float], col: bpy.types.Collection) -> bpy.types.Object:
    me = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new(name, me)
    obj.color = color
    col.objects.link(obj)
    return obj


def build_v3_triangulated_structures(
    scene: bpy.types.Scene,
    placements: dict,
    parent_col: bpy.types.Collection,
) -> dict:
    st_col = bpy.data.collections.new("GeoResetV3_TriangulatedStructures")
    parent_col.children.link(st_col)
    st = placements["structures"]
    built: dict[str, bpy.types.Object] = {}

    # 1. 0.88s Roadside Vertical Steel Lattice Column (preserved)
    s1 = st["s1_col_0p88s"]
    bm1 = bmesh.new()
    _add_open_lattice_truss_bm(bm1, Vector(s1["base"]), Vector(s1["top"]), 0.95, 0.95, 0.11, 1.25)
    built["s1_col"] = _finalize_bm_obj(bm1, "S1_Col0p88s_VerticalLattice", (0.58, 0.62, 0.66, 1.0), st_col)

    # 2. 4.73s Left-Foreground Diagonal Sweeping Girder (preserved)
    s2 = st["s2_girder_4p73s"]
    bm2 = bmesh.new()
    pb, pt = Vector(s2["bot"]), Vector(s2["top"])
    _add_beam_bm(bm2, pb, pt, 0.66, 0.42)
    x2, _, _ = _ortho_frame_from_dir(pt - pb)
    _add_beam_bm(bm2, pb + x2 * 0.34, pt + x2 * 0.34, 0.08, 0.50)
    _add_beam_bm(bm2, pb - x2 * 0.34, pt - x2 * 0.34, 0.08, 0.50)
    built["s2_girder"] = _finalize_bm_obj(bm2, "S2_Girder4p73s_DiagonalSweep", (0.82, 0.84, 0.87, 1.0), st_col)

    # 3a. 6.50s Slender Left Cables + Vertical Mast + Frozen Triangulated Yellow Trolley Rail
    s3 = st["s3_gantry_6p50s"]
    bm3 = bmesh.new()
    _add_open_lattice_truss_bm(
        bm3, Vector(s3["slender_mast"]["base"]), Vector(s3["slender_mast"]["top"]),
        0.68, 0.68, 0.075, 1.35,
    )
    for yf in s3["y_forks"]:
        p_t, p_j, p_l, p_r = Vector(yf["top"]), Vector(yf["junc"]), Vector(yf["bot_l"]), Vector(yf["bot_r"])
        _add_cyl_bm(bm3, p_t, p_j, 0.11)
        _add_cyl_bm(bm3, p_j, p_l, 0.085)
        _add_cyl_bm(bm3, p_j, p_r, 0.085)
        bmesh.ops.create_cube(bm3, size=0.40, matrix=Matrix.Translation(p_j))
    cc = s3["center_cable"]
    _add_cyl_bm(bm3, Vector(cc["top"]), Vector(cc["bot"]), 0.095)
    yt = s3["yellow_trolley_triangulated"]
    _add_beam_bm(bm3, Vector(yt["rail_start"]), Vector(yt["rail_end"]), 0.26, 0.22)
    built["s3_cables"] = _finalize_bm_obj(bm3, "S3_Gantry6p50s_SlenderCablesAndRail", (0.50, 0.54, 0.59, 1.0), st_col)

    # 3b. Frozen Triangulated Yellow Crane Trolley Head
    bm_trol = bmesh.new()
    bmesh.ops.create_cube(bm_trol, size=1.0, matrix=Matrix.Diagonal((1.28, 0.62, 1.50, 1.0)))
    for sx in (-0.72, 0.72):
        bmesh.ops.create_cube(
            bm_trol, size=1.0,
            matrix=Matrix.Translation((sx, 0.0, 0.0)) @ Matrix.Diagonal((0.20, 0.42, 1.22, 1.0)),
        )
    bmesh.ops.create_cube(
        bm_trol, size=1.0,
        matrix=Matrix.Translation((0.0, -0.45, 0.0)) @ Matrix.Diagonal((1.45, 0.24, 0.75, 1.0)),
    )
    obj_trol = _finalize_bm_obj(bm_trol, "S3_YellowTrolley_Triangulated", (0.90, 0.72, 0.20, 1.0), st_col)
    r_dir = Vector(yt["rail_dir"]).normalized()
    tx, ty, tz = _ortho_frame_from_dir(r_dir)
    obj_trol.location = tuple(yt["pos"])
    obj_trol.rotation_mode = "QUATERNION"
    obj_trol.rotation_quaternion = Matrix((tx, ty, tz)).transposed().to_quaternion()
    built["s3_yellow_trolley"] = obj_trol

    # 3c. 6.70s Right Sweeping Overhead Diagonal Beam & Stay Cable (preserved)
    rs = s3["right_sweep_6p70s"]
    bm_rs = bmesh.new()
    _add_open_lattice_truss_bm(bm_rs, Vector(rs["beam_start"]), Vector(rs["beam_end"]), 0.75, 0.75, 0.08, 1.8)
    _add_cyl_bm(bm_rs, Vector(rs["cable_top"]), Vector(rs["cable_bot"]), 0.12)
    built["s3_right_sweep"] = _finalize_bm_obj(bm_rs, "S3_RightSweep6p70s_BeamAndCable", (0.58, 0.62, 0.68, 1.0), st_col)

    # 4. 7.38s/7.43s Sleek Low-Profile Mining Conveyor/Excavator (SHRUNK red head, NO giant orange cube!)
    s4 = st["s4_mid_7p38s_excavator"]
    p4_h, p4_b, p4_f = Vector(s4["head"]), Vector(s4["base"]), Vector(s4["foot"])
    bm4 = bmesh.new()
    _add_open_lattice_truss_bm(bm4, p4_b, p4_h, width=1.45, depth=1.15, chord_w=0.12, bay_len=2.1, with_deck=True)
    _add_beam_bm(bm4, p4_f, p4_b + Vector((0, 0, 0.9)), 3.2, 2.6)
    x4, _, _ = _ortho_frame_from_dir(p4_h - p4_b)
    _add_open_lattice_truss_bm(bm4, p4_b + x4 * 1.9, p4_h + x4 * 1.2 - Vector((0, 0, 1.8)), 1.05, 0.95, 0.10, 2.0)
    built["s4_excavator_7p38"] = _finalize_bm_obj(bm4, "S4_Mid7p38s_SteelExcavator", (0.42, 0.46, 0.52, 1.0), st_col)
    # Compact film-proportional red tip cap (0.85 x 0.85 x 0.75m instead of bulky 2.2m cube!)
    bm4_h = bmesh.new()
    bmesh.ops.create_cube(bm4_h, size=1.0, matrix=Matrix.Translation(p4_h) @ Matrix.Diagonal((0.85, 0.85, 0.72, 1.0)))
    built["s4_excavator_head"] = _finalize_bm_obj(bm4_h, "S4_Mid7p38s_RedTopHead", (0.84, 0.24, 0.18, 1.0), st_col)

    # 5. 8.28s Center Foreground Slanted Mechanical Arm & Red-Capped Transfer Head (preserved)
    s5 = st["s5_mid_8p28s_center_arm"]
    p5_h, p5_b = Vector(s5["head"]), Vector(s5["base"])
    bm5 = bmesh.new()
    _add_open_lattice_truss_bm(bm5, p5_b, p5_h, width=0.95, depth=0.85, chord_w=0.095, bay_len=1.8, with_deck=True)
    built["s5_arm_8p28"] = _finalize_bm_obj(bm5, "S5_Mid8p28s_CenterArm", (0.48, 0.52, 0.57, 1.0), st_col)
    bm5_h = bmesh.new()
    bmesh.ops.create_cube(bm5_h, size=1.0, matrix=Matrix.Translation(p5_h) @ Matrix.Diagonal((1.15, 1.15, 1.00, 1.0)))
    built["s5_arm_head"] = _finalize_bm_obj(bm5_h, "S5_Mid8p28s_RedCapHead", (0.88, 0.24, 0.18, 1.0), st_col)

    # 6a. V3 Re-Calibrated Left (/) Slender Chevron Conveyor (NO giant gray box -> slender head + short discharge chute!)
    s6 = st["s6_chevron_9p08s"]
    cL = s6["left_truss"]
    bm_cL = bmesh.new()
    pL_b = Vector(cL["bot"])
    pL_a = Vector(cL["apex"])
    pL_ch = Vector(cL["chute_end"])
    pL_f = Vector(cL["foot"])
    pL_s = Vector(cL["stay_foot"])
    _add_open_lattice_truss_bm(bm_cL, pL_b, pL_a, 1.08, 1.00, 0.10, 2.2, with_deck=True)
    # Slender narrow transfer head aligned to boom (NOT a big chunky cube!) + short angled discharge chute
    _add_beam_bm(bm_cL, pL_a - (pL_a - pL_b).normalized() * 0.5, pL_a + (pL_a - pL_b).normalized() * 0.6, 0.98, 0.82)
    _add_beam_bm(bm_cL, pL_a, pL_ch, 0.72, 0.58)
    _add_open_lattice_truss_bm(bm_cL, pL_f, pL_a, 0.58, 0.58, 0.075, 2.0)
    _add_cyl_bm(bm_cL, pL_a, pL_s, 0.10)
    built["s6_chevron_L"] = _finalize_bm_obj(bm_cL, "S6_Chevron9p08s_LeftSlenderTruss", (0.68, 0.72, 0.76, 1.0), st_col)

    # 6b. V3 Re-Calibrated Right (\) Forward & Full-Length Chevron Conveyor (reaches bottom-right edge at 9.25s!)
    cR = s6["right_truss"]
    bm_cR = bmesh.new()
    pR_t = Vector(cR["top"])
    pR_b = Vector(cR["bot"])
    pR_in = Vector(cR["inner_stay_foot"])
    pR_mf = Vector(cR["mast_foot"])
    _add_open_lattice_truss_bm(bm_cR, pR_b, pR_t, 1.18, 1.10, 0.11, 2.3, with_deck=True)
    _add_open_lattice_truss_bm(bm_cR, pR_mf, pR_t, 0.78, 0.78, 0.09, 2.4)
    _add_cyl_bm(bm_cR, pR_t, pR_in, 0.11)
    _add_beam_bm(bm_cR, pR_t - (pR_t - pR_b).normalized() * 0.6, pR_t + (pR_t - pR_b).normalized() * 0.7, 1.15, 0.95)
    built["s6_chevron_R"] = _finalize_bm_obj(bm_cR, "S6_Chevron9p08s_RightSlenderTruss", (0.68, 0.72, 0.76, 1.0), st_col)

    # 6c. Bottom-right low-profile open-top ore hopper envelope on Bench 2 (preserved)
    hp = s6["low_hopper_envelope"]
    hop_L, hop_W, hop_H, wall_t = float(hp["length_m"]), 5.4, 3.1, 0.45
    bm_hp = bmesh.new()
    bmesh.ops.create_cube(bm_hp, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 0.35)) @ Matrix.Diagonal((hop_W, hop_L, 0.70, 1.0)))
    for sx in (-hop_W * 0.5 + wall_t * 0.5, hop_W * 0.5 - wall_t * 0.5):
        bmesh.ops.create_cube(bm_hp, size=1.0, matrix=Matrix.Translation((sx, 0.0, hop_H * 0.5)) @ Matrix.Diagonal((wall_t, hop_L, hop_H, 1.0)))
    for sy in (-hop_L * 0.5 + wall_t * 0.5, hop_L * 0.5 - wall_t * 0.5):
        bmesh.ops.create_cube(bm_hp, size=1.0, matrix=Matrix.Translation((0.0, sy, hop_H * 0.5)) @ Matrix.Diagonal((hop_W, wall_t, hop_H, 1.0)))
    bmesh.ops.create_cube(bm_hp, size=1.0, matrix=Matrix.Translation((0.0, 0.0, hop_H * 0.48)) @ Matrix.Diagonal((hop_W - 0.9, hop_L - 0.9, hop_H * 0.62, 1.0)))
    obj_hp = _finalize_bm_obj(bm_hp, "S6_OreHopper9p08s_LowEnvelope", (0.64, 0.67, 0.70, 1.0), st_col)
    obj_hp.location = tuple(hp["center"])
    obj_hp.rotation_mode = "QUATERNION"
    obj_hp.rotation_quaternion = Quaternion(hp["quaternion_wxyz"]).normalized()
    built["s6_hopper"] = obj_hp

    # ------------------------------------------------------------------
    # 7. NEW S6_FgRig_9p83s — MASSIVE DARK HEAVY-MINING FOREGROUND RIG (9.50-10.00s)
    #    (Strictly behind 9.25s lens -> 0.0% coverage at 9.08s & 9.25s!)
    # ------------------------------------------------------------------
    rig = st["s6_fgrig_9p83s"]
    rig_q = Quaternion(rig["rig_quaternion_wxyz"]).normalized()
    dark_steel = (0.20, 0.23, 0.27, 1.0)
    dark_truss = (0.24, 0.27, 0.32, 1.0)

    # (7a) Left Massive Horizontal Steel Lattice Truss Boom + A-Frame Trestle
    lb = rig["left_boom"]
    bm_lb = bmesh.new()
    p_tL, p_tR = Vector(lb["top_L"]), Vector(lb["top_R"])
    p_bL, p_bM, p_bR = Vector(lb["bot_L"]), Vector(lb["bot_M"]), Vector(lb["bot_R"])
    p_aL, p_aR = Vector(lb["a_legL"]), Vector(lb["a_legR"])
    p_fL, p_fM = Vector(lb["foot_L"]), Vector(lb["foot_M"])

    # Heavy multi-chord top & bottom boom trusses spanning u=0.00..0.47 at 9.83s
    _add_open_lattice_truss_bm(bm_lb, p_tL, p_tR, width=1.6, depth=1.6, chord_w=0.22, bay_len=2.6, with_deck=True)
    _add_open_lattice_truss_bm(bm_lb, p_bL, p_bM, width=1.8, depth=1.6, chord_w=0.24, bay_len=2.6, with_deck=True)
    _add_open_lattice_truss_bm(bm_lb, p_bM, p_bR, width=1.6, depth=1.4, chord_w=0.20, bay_len=2.6, with_deck=True)
    # Massive triangular A-frame peak legs (peak at u=0.28, v=0.36 -> down-left & down-right!)
    _add_open_lattice_truss_bm(bm_lb, p_aL, p_tR, width=1.35, depth=1.35, chord_w=0.20, bay_len=2.2)
    _add_open_lattice_truss_bm(bm_lb, p_aR, p_tR, width=1.45, depth=1.45, chord_w=0.22, bay_len=2.2)
    # Vertical & diagonal web struts connecting top & bottom booms
    for s in (0.15, 0.45, 0.75):
        pu = p_tL.lerp(p_tR, s)
        pd = p_bL.lerp(p_bM, s)
        _add_beam_bm(bm_lb, pd, pu, 0.45, 0.45)
    _add_beam_bm(bm_lb, p_bL, p_tR, 0.42, 0.42)
    _add_beam_bm(bm_lb, p_tL, p_bM, 0.42, 0.42)
    # Grounded steel trestle legs onto Bench 3
    _add_open_lattice_truss_bm(bm_lb, p_fL, p_bL, width=1.2, depth=1.2, chord_w=0.16, bay_len=2.5)
    _add_open_lattice_truss_bm(bm_lb, p_fM, p_aL, width=1.2, depth=1.2, chord_w=0.16, bay_len=2.5)
    built["s6_fgrig_left_boom"] = _finalize_bm_obj(bm_lb, "S6_FgRig_9p83s_LeftBoom", dark_truss, st_col)

    # (7b) Upper-Center Semicircular Arched Crane Hoop / Gantry Canopy
    ac = rig["arch_canopy"]
    bm_ac = bmesh.new()
    p_ac = Vector(ac["center"])
    p_a_l = Vector(ac["left"])
    p_a_r = Vector(ac["right"])
    p_a_t = Vector(ac["top"])
    p_lLb = Vector(ac["legL_bot"])
    p_lRb = Vector(ac["legR_bot"])
    p_mPb = Vector(ac["mid_post"])

    # Compute exact arch basis in world space (rx along left->right, rz along center->top)
    rx = (p_a_r - p_a_l) * 0.5
    rz = p_a_t - p_ac
    n_seg = 12
    outer_pts = []
    inner_pts = []
    for k in range(n_seg + 1):
        th = math.pi * (1.0 - k / n_seg)  # pi (left) -> 0 (right)
        pt_o = p_ac + rx * math.cos(th) + rz * math.sin(th)
        pt_i = p_ac + rx * (0.82 * math.cos(th)) + rz * (0.82 * math.sin(th))
        outer_pts.append(pt_o)
        inner_pts.append(pt_i)
    for k in range(n_seg):
        _add_beam_bm(bm_ac, outer_pts[k], outer_pts[k + 1], 0.48, 0.52)
        _add_beam_bm(bm_ac, inner_pts[k], inner_pts[k + 1], 0.30, 0.32)
        _add_beam_bm(bm_ac, inner_pts[k], outer_pts[k], 0.24, 0.24)
    _add_beam_bm(bm_ac, inner_pts[-1], outer_pts[-1], 0.24, 0.24)
    # Horizontal tie chord & vertical portal columns down onto right superstructure roof
    _add_beam_bm(bm_ac, p_a_l, p_a_r, 0.42, 0.42)
    _add_beam_bm(bm_ac, p_lLb, p_a_l, 0.42, 0.42)
    _add_beam_bm(bm_ac, p_lRb, p_a_r, 0.42, 0.42)
    _add_beam_bm(bm_ac, p_mPb, p_ac, 0.36, 0.36)
    # Cross-brace between portal columns
    _add_beam_bm(bm_ac, p_lLb.lerp(p_a_l, 0.5), p_lRb.lerp(p_a_r, 0.5), 0.28, 0.28)
    built["s6_fgrig_arch"] = _finalize_bm_obj(bm_ac, "S6_FgRig_9p83s_ArchCanopy", dark_steel, st_col)

    # (7c) Right Massive Multi-Tiered Dark-Steel Heavy Excavator / Crusher Superstructure
    #      Keep front-left edge strictly at u >= 0.49 (clear of 9.48s camera path by >= 3.2m!)
    rsup = rig["right_superstructure"]
    bm_rm = bmesh.new()
    rot_m = rig_q.to_matrix().to_4x4()

    def add_oriented_box(center_xyz, size_x_right, size_y_depth, size_z_up):
        mat = Matrix.Translation(Vector(center_xyz)) @ rot_m @ Matrix.Diagonal((size_x_right, size_y_depth, size_z_up, 1.0))
        bmesh.ops.create_cube(bm_rm, size=1.0, matrix=mat)

    # Tier 1: Massive lower dark hull (cohesively overlapping Tier 2 — ZERO awkward horizontal air-gaps!)
    add_oriented_box(rsup["tier_lower_c"], 25.5, 7.5, 16.5)
    # Tier 2: Wide mid machinery deck & crusher housing (overlaps Tier 1 & Tier 3 cleanly!)
    add_oriented_box(rsup["tier_mid_c"], 23.5, 6.8, 11.2)
    # Tier 3: High right superstructure tower (fills upper-right corner u=0.63..1.05, v=0.00..0.40!)
    add_oriented_box(rsup["tier_upper_c"], 20.0, 6.5, 14.5)
    # Tier 4: Front-left vertical machinery tower beneath the arch canopy (connected cleanly into Tier 1 & 2!)
    add_oriented_box(rsup["tier_cab_c"], 6.6, 5.2, 14.0)

    # Heavy angled industrial face girders & walkways sweeping across the right superstructure
    for b_a, b_b in rsup["beams"]:
        _add_open_lattice_truss_bm(bm_rm, Vector(b_a), Vector(b_b), width=1.4, depth=1.3, chord_w=0.20, bay_len=2.8, with_deck=True)

    built["s6_fgrig_right_mass"] = _finalize_bm_obj(bm_rm, "S6_FgRig_9p83s_RightMass", dark_steel, st_col)

    print(f"[structures-v3] Built {len(built)} multi-frame triangulated whitebox structure objects (incl. 3-part S6_FgRig_9p83s).", flush=True)
    return {"collection": st_col, "objects": list(built.values()), "named": built}
