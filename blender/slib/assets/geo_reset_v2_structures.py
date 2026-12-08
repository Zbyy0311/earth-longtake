r"""Multi-Frame Triangulated Whitebox Core + Mid-Segment Structures for Milestone D Geo-Reset v2 (0.00-10.00s):

1. S1_Col0p88s: 0.88s left roadside vertical open-lattice steel column.
2. S2_Girder4p73s: 4.73s left-foreground diagonal sweeping steel girder.
3. S3_Gantry6p50s:
   - Left slender Y-fork stay cables + vertical ladder mast
   - Multi-frame triangulated close-range Yellow Crane Trolley + slim rail (true 4.8m depth -> 3-4x faster true parallax!)
   - 6.70s right sweeping overhead diagonal beam + stay cable (triangulated across 6.70/6.88/7.15s)
4. S4_Mid7p38s_SteelExcavator: 7.38s lower-center mining excavator/conveyor steel truss whitebox + red top head (triangulated 7.15/7.38/7.60s).
5. S5_Mid8p28s_CenterArm: 8.28s center foreground slanted mechanical arm + red-capped transfer head (triangulated 8.15/8.28/8.55s).
6. S6_Chevron9p08s: Two slender elevated open-web truss chevron conveyors (/ and \) + bottom-right low-profile open-top ore hopper envelope (triangulated 8.80/9.08/9.42s).

Pure fast Workbench whitebox geometry — ZERO Cycles, ZERO thick round pipes, ZERO 39 repeated towers.
"""

from __future__ import annotations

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


def build_v2_triangulated_structures(
    scene: bpy.types.Scene,
    placements: dict,
    parent_col: bpy.types.Collection,
) -> dict:
    st_col = bpy.data.collections.new("GeoResetV2_TriangulatedStructures")
    parent_col.children.link(st_col)
    st = placements["structures"]
    built: dict[str, bpy.types.Object] = {}

    # 1. 0.88s Roadside Vertical Steel Lattice Column
    s1 = st["s1_col_0p88s"]
    bm1 = bmesh.new()
    _add_open_lattice_truss_bm(bm1, Vector(s1["base"]), Vector(s1["top"]), 0.95, 0.95, 0.11, 1.25)
    built["s1_col"] = _finalize_bm_obj(bm1, "S1_Col0p88s_VerticalLattice", (0.58, 0.62, 0.66, 1.0), st_col)

    # 2. 4.73s Left-Foreground Diagonal Sweeping Girder
    s2 = st["s2_girder_4p73s"]
    bm2 = bmesh.new()
    pb, pt = Vector(s2["bot"]), Vector(s2["top"])
    _add_beam_bm(bm2, pb, pt, 0.66, 0.42)
    x2, _, _ = _ortho_frame_from_dir(pt - pb)
    _add_beam_bm(bm2, pb + x2 * 0.34, pt + x2 * 0.34, 0.08, 0.50)
    _add_beam_bm(bm2, pb - x2 * 0.34, pt - x2 * 0.34, 0.08, 0.50)
    built["s2_girder"] = _finalize_bm_obj(bm2, "S2_Girder4p73s_DiagonalSweep", (0.82, 0.84, 0.87, 1.0), st_col)

    # 3a. 6.50s Slender Left Cables + Vertical Ladder Mast + Triangulated Close-Range Overhead Rail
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

    # Close-range triangulated crane rail (slim 0.26m x 0.22m box rail matching true 4.8m camera depth!)
    yt = s3["yellow_trolley_triangulated"]
    _add_beam_bm(bm3, Vector(yt["rail_start"]), Vector(yt["rail_end"]), 0.26, 0.22)
    built["s3_cables"] = _finalize_bm_obj(bm3, "S3_Gantry6p50s_SlenderCablesAndRail", (0.50, 0.54, 0.59, 1.0), st_col)

    # 3b. Triangulated High-Altitude Yellow Crane Trolley Head (STATIC at exact 4-frame triangulated P = [-52.43, -100.48, 81.32]!)
    #     Physical scale matched to d = 4.8m at 6.50s (1.35m wide x 0.65m tall x 1.55m long carriage)
    bm_trol = bmesh.new()
    bmesh.ops.create_cube(bm_trol, size=1.0, matrix=Matrix.Diagonal((1.28, 0.62, 1.50, 1.0)))
    for sx in (-0.72, 0.72):
        bmesh.ops.create_cube(
            bm_trol, size=1.0,
            matrix=Matrix.Translation((sx, 0.0, 0.0)) @ Matrix.Diagonal((0.20, 0.42, 1.22, 1.0)),
        )
    # Compact lower suspension frame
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

    # 3c. 6.70s Right Sweeping Overhead Diagonal Beam & Stay Cable (3-frame triangulated!)
    rs = s3["right_sweep_6p70s"]
    bm_rs = bmesh.new()
    _add_open_lattice_truss_bm(bm_rs, Vector(rs["beam_start"]), Vector(rs["beam_end"]), 0.75, 0.75, 0.08, 1.8)
    _add_cyl_bm(bm_rs, Vector(rs["cable_top"]), Vector(rs["cable_bot"]), 0.12)
    built["s3_right_sweep"] = _finalize_bm_obj(bm_rs, "S3_RightSweep6p70s_BeamAndCable", (0.58, 0.62, 0.68, 1.0), st_col)

    # 4. 7.38s Lower-Center Large Steel Mining Excavator / Conveyor Truss Whitebox (3-frame triangulated!)
    s4 = st["s4_mid_7p38s_excavator"]
    p4_h, p4_b, p4_f = Vector(s4["head"]), Vector(s4["base"]), Vector(s4["foot"])
    bm4 = bmesh.new()
    # Wide angled industrial steel truss boom sloping from triangulated head down to Bench 0->1 slope
    _add_open_lattice_truss_bm(bm4, p4_b, p4_h, width=2.4, depth=1.9, chord_w=0.18, bay_len=2.2, with_deck=True)
    # Heavy excavator undercarriage / base housing sitting on slope
    _add_beam_bm(bm4, p4_f, p4_b + Vector((0, 0, 1.2)), 4.6, 3.8)
    # Parallel heavy boom arm offset slightly right (matches dark twin-truss mass in 7.38s red box)
    x4, _, _ = _ortho_frame_from_dir(p4_h - p4_b)
    _add_open_lattice_truss_bm(bm4, p4_b + x4 * 2.6, p4_h + x4 * 1.8 - Vector((0, 0, 2.0)), 1.6, 1.4, 0.14, 2.0)
    built["s4_excavator_7p38"] = _finalize_bm_obj(bm4, "S4_Mid7p38s_SteelExcavator", (0.44, 0.48, 0.53, 1.0), st_col)
    # Red-topped beacon/transfer head block at exact triangulated head
    bm4_h = bmesh.new()
    bmesh.ops.create_cube(bm4_h, size=1.0, matrix=Matrix.Translation(p4_h) @ Matrix.Diagonal((2.2, 2.2, 1.8, 1.0)))
    built["s4_excavator_head"] = _finalize_bm_obj(bm4_h, "S4_Mid7p38s_RedTopHead", (0.85, 0.24, 0.18, 1.0), st_col)

    # 5. 8.28s Center Foreground Slanted Mechanical Arm & Red-Capped Ore Transfer Head (3-frame triangulated!)
    s5 = st["s5_mid_8p28s_center_arm"]
    p5_h, p5_b = Vector(s5["head"]), Vector(s5["base"])
    bm5 = bmesh.new()
    # Sleek industrial steel arm running from Bench 1 up to triangulated red-capped head
    _add_open_lattice_truss_bm(bm5, p5_b, p5_h, width=1.05, depth=0.95, chord_w=0.10, bay_len=1.8, with_deck=True)
    built["s5_arm_8p28"] = _finalize_bm_obj(bm5, "S5_Mid8p28s_CenterArm", (0.48, 0.52, 0.57, 1.0), st_col)
    bm5_h = bmesh.new()
    bmesh.ops.create_cube(bm5_h, size=1.0, matrix=Matrix.Translation(p5_h) @ Matrix.Diagonal((1.45, 1.45, 1.25, 1.0)))
    built["s5_arm_head"] = _finalize_bm_obj(bm5_h, "S5_Mid8p28s_RedCapHead", (0.88, 0.24, 0.18, 1.0), st_col)

    # 6. 9.08s Slender Elevated Open-Web Truss Chevron Conveyors (/ and \) + Low Ore Hopper Envelope
    s6 = st["s6_chevron_9p08s"]
    cL = s6["left_truss"]
    bm_cL = bmesh.new()
    pL_b, pL_a, pL_f, pL_s = Vector(cL["bot"]), Vector(cL["apex"]), Vector(cL["foot"]), Vector(cL["stay_foot"])
    _add_open_lattice_truss_bm(bm_cL, pL_b, pL_a, 1.18, 1.12, 0.11, 2.1, with_deck=True)
    bmesh.ops.create_cube(bm_cL, size=1.0, matrix=Matrix.Translation(pL_a) @ Matrix.Diagonal((1.7, 1.7, 1.5, 1.0)))
    _add_open_lattice_truss_bm(bm_cL, pL_f, pL_a, 0.65, 0.65, 0.08, 2.0)
    _add_cyl_bm(bm_cL, pL_a, pL_s, 0.12)
    built["s6_chevron_L"] = _finalize_bm_obj(bm_cL, "S6_Chevron9p08s_LeftSlenderTruss", (0.70, 0.74, 0.78, 1.0), st_col)

    cR = s6["right_truss"]
    bm_cR = bmesh.new()
    pR_t, pR_b, pR_in, pR_mf = Vector(cR["top"]), Vector(cR["bot"]), Vector(cR["inner_stay_foot"]), Vector(cR["mast_foot"])
    _add_open_lattice_truss_bm(bm_cR, pR_b, pR_t, 1.25, 1.20, 0.12, 2.2, with_deck=True)
    _add_open_lattice_truss_bm(bm_cR, pR_mf, pR_t, 0.90, 0.90, 0.10, 2.4)
    _add_cyl_bm(bm_cR, pR_t, pR_in, 0.13)
    bmesh.ops.create_cube(bm_cR, size=1.0, matrix=Matrix.Translation(pR_t) @ Matrix.Diagonal((1.9, 1.9, 1.6, 1.0)))
    built["s6_chevron_R"] = _finalize_bm_obj(bm_cR, "S6_Chevron9p08s_RightSlenderTruss", (0.70, 0.74, 0.78, 1.0), st_col)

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

    print(f"[structures-v2] Built {len(built)} multi-frame triangulated whitebox structure objects.", flush=True)
    return {"collection": st_col, "objects": list(built.values()), "named": built}
