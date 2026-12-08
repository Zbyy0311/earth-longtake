r"""ONLY the 4 Approved Minimal Film-Faithful Whitebox Core Structures for Milestone D Geo-Reset (0.00-10.00s):

1. 0.88s: Left roadside vertical steel open-lattice column (immediately right of distant left truck).
2. 4.73s: Left-foreground diagonal sweeping steel girder (exact width & slope; NO extra bottom-right tower).
3. 6.50s: Left slender Y-forked stay cables + slender vertical ladder mast + right wide diagonal crane trolley
          (NO chunky rectangular gray frames crushing the trucks!).
4. 9.08s: Two slender elevated open-web truss chevron conveyors (/ and \) (REPLACING thick round pipes!)
          + bottom-right low-profile open-top ore hopper envelope resting on bench (NO black square pit!).

ZERO 39 repeated background towers, ZERO thick pipes, ZERO Cycles/fog complexity.
"""

from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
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
    mid = (p0 + p1) * 0.5
    rot = Matrix((x, y, z)).transposed().to_4x4()
    mat = Matrix.Translation(mid) @ rot @ Matrix.Diagonal((wx, wy, L, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def _add_cyl_bm(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, radius: float, segs: int = 8) -> None:
    vec = p1 - p0
    L = vec.length
    if L < 1e-4:
        return
    x, y, z = _ortho_frame_from_dir(vec)
    mid = (p0 + p1) * 0.5
    rot = Matrix((x, y, z)).transposed().to_4x4()
    mat = Matrix.Translation(mid) @ rot
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=radius,
        radius2=radius,
        depth=L,
        matrix=mat,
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
    """Build a crisp, slender open-web 4-chord steel truss (Warren bracing + optional thin belt deck)."""
    vec = p1 - p0
    L = vec.length
    if L < 0.2:
        return
    x, y, z = _ortho_frame_from_dir(vec)
    hx, hy = width * 0.5, depth * 0.5
    corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]

    # 4 longitudinal steel angle chords
    for cx, cy in corners:
        off = x * cx + y * cy
        _add_beam_bm(bm, p0 + off, p1 + off, chord_w, chord_w)

    # Transverse frames + diagonal web lacing along bays
    n_bays = max(2, int(round(L / bay_len)))
    strut_w = chord_w * 0.72
    for b in range(n_bays + 1):
        s = b / n_bays
        pc = p0.lerp(p1, s)
        pts = [pc + x * cx + y * cy for cx, cy in corners]
        for k in range(4):
            _add_beam_bm(bm, pts[k], pts[(k + 1) % 4], strut_w, strut_w)
        if b < n_bays:
            pc2 = p0.lerp(p1, (b + 1) / n_bays)
            pts2 = [pc2 + x * cx + y * cy for cx, cy in corners]
            # Alternating Warren diagonals on all 4 truss faces
            for k in range(4):
                kn = (k + 1) % 4
                if (b + k) % 2 == 0:
                    _add_beam_bm(bm, pts[k], pts2[kn], strut_w * 0.85, strut_w * 0.85)
                else:
                    _add_beam_bm(bm, pts[kn], pts2[k], strut_w * 0.85, strut_w * 0.85)

    if with_deck:
        # Thin conveyor belt pan nestled cleanly inside bottom half of slender truss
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


def build_four_minimal_structures(
    scene: bpy.types.Scene,
    placements: dict,
    parent_col: bpy.types.Collection,
    fps: int = 60,
    end_i: int = 606,
) -> dict:
    """Build ONLY the 4 approved film-faithful whitebox core structures."""
    st_col = bpy.data.collections.new("GeoReset_FourCoreStructures")
    parent_col.children.link(st_col)
    st = placements["structures"]
    built_objs: list[bpy.types.Object] = []

    # ------------------------------------------------------------------
    # Structure 1: 0.88s Roadside Vertical Steel Lattice Column
    # ------------------------------------------------------------------
    s1 = st["s1_col_0p88s"]
    bm1 = bmesh.new()
    _add_open_lattice_truss_bm(
        bm1,
        Vector(s1["base"]),
        Vector(s1["top"]),
        width=0.95,
        depth=0.95,
        chord_w=0.11,
        bay_len=1.25,
        with_deck=False,
    )
    obj_s1 = _finalize_bm_obj(bm1, "S1_Col0p88s_VerticalLattice", (0.58, 0.62, 0.66, 1.0), st_col)
    built_objs.append(obj_s1)

    # ------------------------------------------------------------------
    # Structure 2: 4.73s Left-Foreground Diagonal Sweeping Girder
    # ------------------------------------------------------------------
    s2 = st["s2_girder_4p73s"]
    bm2 = bmesh.new()
    p_bot = Vector(s2["bot"])
    p_top = Vector(s2["top"])
    # Clean box-beam girder matching original film 4.73s diagonal beam width & crisp chamfer feel
    _add_beam_bm(bm2, p_bot, p_top, 0.66, 0.42)
    # Subtle flange ribs along the beam
    x2, y2, z2 = _ortho_frame_from_dir(p_top - p_bot)
    _add_beam_bm(bm2, p_bot + x2 * 0.34, p_top + x2 * 0.34, 0.08, 0.50)
    _add_beam_bm(bm2, p_bot - x2 * 0.34, p_top - x2 * 0.34, 0.08, 0.50)
    obj_s2 = _finalize_bm_obj(bm2, "S2_Girder4p73s_DiagonalSweep", (0.82, 0.84, 0.87, 1.0), st_col)
    built_objs.append(obj_s2)

    # ------------------------------------------------------------------
    # Structure 3: 6.50s Slender Stay Cables + Slender Vertical Mast + Right Wide Diagonal Crane Trolley
    # ------------------------------------------------------------------
    s3 = st["s3_gantry_6p50s"]
    bm3_cables = bmesh.new()

    # 3a. Slender vertical ladder mast at u=0.50 (NO chunky box frame!)
    _add_open_lattice_truss_bm(
        bm3_cables,
        Vector(s3["slender_mast"]["base"]),
        Vector(s3["slender_mast"]["top"]),
        width=0.68,
        depth=0.68,
        chord_w=0.075,
        bay_len=1.35,
        with_deck=False,
    )

    # 3b. Left slender Y-forked stay cables (crisp thin suspension cables + compact Y-clevis)
    for yf in s3["y_forks"]:
        pt = Vector(yf["top"])
        pj = Vector(yf["junc"])
        pbl = Vector(yf["bot_l"])
        pbr = Vector(yf["bot_r"])
        _add_cyl_bm(bm3_cables, pt, pj, radius=0.11, segs=8)
        _add_cyl_bm(bm3_cables, pj, pbl, radius=0.085, segs=8)
        _add_cyl_bm(bm3_cables, pj, pbr, radius=0.085, segs=8)
        # Compact steel Y-shackle junction block
        bmesh.ops.create_cube(bm3_cables, size=0.42, matrix=Matrix.Translation(pj))

    # Center slender diagonal cable
    cc = s3["center_cable"]
    _add_cyl_bm(bm3_cables, Vector(cc["top"]), Vector(cc["bot"]), radius=0.095, segs=8)

    # Right overhead crane track rail (slim dark I-beam)
    rc = s3["right_crane_trolley"]
    r_start = Vector(rc["rail_start"])
    r_end = Vector(rc["rail_end"])
    _add_beam_bm(bm3_cables, r_start, r_end, 0.92, 0.68)
    obj_s3_rig = _finalize_bm_obj(bm3_cables, "S3_Gantry6p50s_SlenderCablesAndRail", (0.50, 0.54, 0.59, 1.0), st_col)
    built_objs.append(obj_s3_rig)

    # 3c. Right wide diagonal crane trolley body (animated cleanly along rail across 6.50s)
    bm_trol = bmesh.new()
    # Wide low-profile industrial carriage aligned to rail (+Z local = rail_dir, +X = cross width)
    # Main wide yellow-tinted body block + twin side bogie housings + front bumper bar
    bmesh.ops.create_cube(bm_trol, size=1.0, matrix=Matrix.Diagonal((4.6, 1.75, 6.4, 1.0)))
    for sx in (-2.55, 2.55):
        bmesh.ops.create_cube(
            bm_trol, size=1.0,
            matrix=Matrix.Translation((sx, 0.0, 0.0)) @ Matrix.Diagonal((0.75, 1.25, 5.2, 1.0)),
        )
    # Suspended wide spreader beam slightly below carriage
    bmesh.ops.create_cube(
        bm_trol, size=1.0,
        matrix=Matrix.Translation((0.0, -1.35, 0.4)) @ Matrix.Diagonal((5.4, 0.65, 2.6, 1.0)),
    )
    obj_trol = _finalize_bm_obj(bm_trol, "S3_Gantry6p50s_CraneTrolley", (0.88, 0.72, 0.24, 1.0), st_col)
    r_dir = Vector(rc["rail_dir"]).normalized()
    tx, ty, tz = _ortho_frame_from_dir(r_dir)
    obj_trol.rotation_mode = "QUATERNION"
    obj_trol.rotation_quaternion = Matrix((tx, ty, tz)).transposed().to_quaternion()

    trol_p650 = Vector(rc["trolley_at_6p50s"])
    trol_speed = 9.5  # m/s sliding along overhead rail
    for i_k in (240, 390, 520):
        dt = (i_k - 390) / fps
        obj_trol.location = trol_p650 + r_dir * (dt * trol_speed)
        obj_trol.keyframe_insert(data_path="location", frame=i_k + 1)
    if obj_trol.animation_data and obj_trol.animation_data.action:
        for layer in obj_trol.animation_data.action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    for fc in cb.fcurves:
                        for kp in fc.keyframe_points:
                            kp.interpolation = "LINEAR"
    built_objs.append(obj_trol)

    # ------------------------------------------------------------------
    # Structure 4: 9.08s Slender Elevated Truss Chevron Conveyors (/ and \) + Low Ore Hopper Envelope
    # ------------------------------------------------------------------
    s4 = st["s4_chevron_9p08s"]

    # 4a. Left slender open-web truss conveyor (/) — REPLACING thick round pipe!
    cL = s4["left_truss"]
    bm_cL = bmesh.new()
    pL_bot = Vector(cL["bot"])
    pL_apex = Vector(cL["apex"])
    pL_foot = Vector(cL["foot"])
    pL_stay = Vector(cL["stay_foot"])
    _add_open_lattice_truss_bm(
        bm_cL, pL_bot, pL_apex,
        width=1.18, depth=1.12, chord_w=0.11, bay_len=2.1, with_deck=True,
    )
    # Compact transfer head at apex + slender support leg + diagonal stay strut
    bmesh.ops.create_cube(bm_cL, size=1.0, matrix=Matrix.Translation(pL_apex) @ Matrix.Diagonal((1.7, 1.7, 1.5, 1.0)))
    _add_open_lattice_truss_bm(bm_cL, pL_foot, pL_apex, width=0.65, depth=0.65, chord_w=0.08, bay_len=2.0, with_deck=False)
    _add_cyl_bm(bm_cL, pL_apex, pL_stay, radius=0.12, segs=8)
    obj_cL = _finalize_bm_obj(bm_cL, "S4_Chevron9p08s_LeftSlenderTruss", (0.70, 0.74, 0.78, 1.0), st_col)
    built_objs.append(obj_cL)

    # 4b. Right slender open-web truss conveyor (\) + slender A-frame mast & stays
    cR = s4["right_truss"]
    bm_cR = bmesh.new()
    pR_top = Vector(cR["top"])
    pR_bot = Vector(cR["bot"])
    pR_inner = Vector(cR["inner_stay_foot"])
    pR_mfoot = Vector(cR["mast_foot"])
    _add_open_lattice_truss_bm(
        bm_cR, pR_bot, pR_top,
        width=1.25, depth=1.20, chord_w=0.12, bay_len=2.2, with_deck=True,
    )
    # Slender A-frame mast leg & inner diagonal truss/cable stay
    _add_open_lattice_truss_bm(bm_cR, pR_mfoot, pR_top, width=0.90, depth=0.90, chord_w=0.10, bay_len=2.4, with_deck=False)
    _add_cyl_bm(bm_cR, pR_top, pR_inner, radius=0.13, segs=8)
    # Compact sheave head box at apex
    bmesh.ops.create_cube(bm_cR, size=1.0, matrix=Matrix.Translation(pR_top) @ Matrix.Diagonal((1.9, 1.9, 1.6, 1.0)))
    obj_cR = _finalize_bm_obj(bm_cR, "S4_Chevron9p08s_RightSlenderTruss", (0.70, 0.74, 0.78, 1.0), st_col)
    built_objs.append(obj_cR)

    # 4c. Bottom-right low-profile open-top ore hopper / loading chute machine envelope ON bench
    #     (NO sunken black concrete square pit!)
    hp = s4["low_hopper_envelope"]
    hop_L = float(hp["length_m"])
    hop_W = 5.4
    hop_H = 3.1
    bm_hp = bmesh.new()
    # Local coords: -Y = along hopper length (left->right), +Z = bench up, +X = cross width
    # Low perimeter steel bin walls (open top, resting cleanly ON Z=0 bench plane)
    wall_t = 0.45
    # Base skid deck
    bmesh.ops.create_cube(bm_hp, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 0.35)) @ Matrix.Diagonal((hop_W, hop_L, 0.70, 1.0)))
    # Front & back long low side walls (slightly canted industrial steel hopper)
    for sx in (-hop_W * 0.5 + wall_t * 0.5, hop_W * 0.5 - wall_t * 0.5):
        bmesh.ops.create_cube(
            bm_hp, size=1.0,
            matrix=Matrix.Translation((sx, 0.0, hop_H * 0.5)) @ Matrix.Diagonal((wall_t, hop_L, hop_H, 1.0)),
        )
    # Left & right end walls
    for sy in (-hop_L * 0.5 + wall_t * 0.5, hop_L * 0.5 - wall_t * 0.5):
        bmesh.ops.create_cube(
            bm_hp, size=1.0,
            matrix=Matrix.Translation((0.0, sy, hop_H * 0.5)) @ Matrix.Diagonal((hop_W, wall_t, hop_H, 1.0)),
        )
    # Low ore fill bed inside the open-top hopper (recessed 0.5m below rim)
    bmesh.ops.create_cube(
        bm_hp, size=1.0,
        matrix=Matrix.Translation((0.0, 0.0, hop_H * 0.48)) @ Matrix.Diagonal((hop_W - 0.9, hop_L - 0.9, hop_H * 0.62, 1.0)),
    )
    # External vertical structural stiffener ribs along outer side walls
    n_ribs = 7
    for k in range(n_ribs):
        ry = -hop_L * 0.44 + k * (hop_L * 0.88 / (n_ribs - 1))
        for sx in (-hop_W * 0.5 - 0.14, hop_W * 0.5 + 0.14):
            bmesh.ops.create_cube(
                bm_hp, size=1.0,
                matrix=Matrix.Translation((sx, ry, hop_H * 0.5)) @ Matrix.Diagonal((0.28, 0.24, hop_H, 1.0)),
            )

    obj_hp = _finalize_bm_obj(bm_hp, "S4_OreHopper9p08s_LowEnvelope", (0.64, 0.67, 0.70, 1.0), st_col)
    obj_hp.location = tuple(hp["center"])
    obj_hp.rotation_mode = "QUATERNION"
    obj_hp.rotation_quaternion = Quaternion(hp["quaternion_wxyz"]).normalized()
    built_objs.append(obj_hp)

    print(
        f"[structures] Built ONLY 4 approved minimal whitebox structures ({len(built_objs)} objects): "
        f"0.88s Col, 4.73s Girder, 6.50s Slender Cables+Trolley, 9.08s Slender Truss Chevrons+Low Hopper.",
        flush=True,
    )
    return {"collection": st_col, "objects": built_objs}
