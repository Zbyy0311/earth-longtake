"""Unified continuous Z-Up mining pit terrain (0.00-25.25s) and gravity-vertical macro structural blockouts for Milestone C Stage 2."""

from __future__ import annotations

import math
from typing import Iterable

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# Road frame (exact Stage 1 Hero haul road datum at Z = 45.000 m)
ROAD_ORIGIN = np.array([25.841, 11.743], dtype=np.float64)
ROAD_EX = np.array([0.948905, -0.315562], dtype=np.float64)  # Hero +X (away from 4s camera)
ROAD_EY = np.array([0.315562, 0.948905], dtype=np.float64)   # Hero +Y (behind Hero; Hero drives -EY)
ROAD_Z_WORLD = 45.0

# Master Pit Pullback Frame (origin near 4.73s Hero, +s along backward pullback to 25.25s, +n toward screen-LEFT)
PIT_ORIGIN = np.array([0.0, -70.0], dtype=np.float64)
PIT_ES = np.array([-0.8315, 0.5555], dtype=np.float64)       # pullback axis
PIT_EN = np.array([0.5555, 0.8315], dtype=np.float64)        # screen-LEFT axis


def smoothstep(e0: float, e1: float, x: np.ndarray | float):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(e0: float, e1: float, x: np.ndarray | float):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def soft_terrace(h: np.ndarray, step: float, sharpness: float = 0.65) -> np.ndarray:
    """Apply smooth quarry bench terracing to positive heights."""
    u = h / step
    base = np.floor(u)
    frac = u - base
    # Smooth step transition in the upper portion of each bench
    rise = smoothstep(0.55, 0.95, frac)
    terraced = (base + rise) * step
    return h * (1.0 - sharpness) + terraced * sharpness


def _gaussian2d(sx: np.ndarray, sy: np.ndarray, cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0) -> np.ndarray:
    dx = sx - cx
    dy = sy - cy
    if angle_deg != 0.0:
        a = math.radians(angle_deg)
        ca, sa = math.cos(a), math.sin(a)
        rx_d = dx * ca + dy * sa
        ry_d = -dx * sa + dy * ca
    else:
        rx_d, ry_d = dx, dy
    return np.exp(-0.5 * ((rx_d / rx) ** 2 + (ry_d / ry) ** 2))


def evaluate_terrain_height(
    x: np.ndarray,
    y: np.ndarray,
    cam_xyz: np.ndarray | None = None,
) -> np.ndarray:
    """Continuous C1/C2 Z-Up elevation field across the entire 0.00-25.25s haul mining pit."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # 1) Road-frame coords (Zone 1)
    dx_r = x - ROAD_ORIGIN[0]
    dy_r = y - ROAD_ORIGIN[1]
    ur = dx_r * ROAD_EX[0] + dy_r * ROAD_EX[1]
    vr = dx_r * ROAD_EY[0] + dy_r * ROAD_EY[1]

    # 2) Pit pullback-frame coords (Zone 2 & 3)
    dx_p = x - PIT_ORIGIN[0]
    dy_p = y - PIT_ORIGIN[1]
    s = dx_p * PIT_ES[0] + dy_p * PIT_ES[1]
    n = dx_p * PIT_EN[0] + dy_p * PIT_EN[1]

    # Base elevation: 45.0m in Zone 1/2, gently stepping down to 40m in Zone 3 excavator pit, rising slowly in far rim
    z = np.full_like(x, ROAD_Z_WORLD)
    z -= 5.0 * smoothstep(380.0, 560.0, s) * (1.0 - smoothstep(1150.0, 1500.0, s))
    # Gentle rise along far corridor floor (18-24s) staying well below ascending camera
    z += 55.0 * smoothstep(1250.0, 2350.0, s)

    # --- ZONE 1/2 FAR PIT WALL & UPPER-LEFT SKY-CLOSING SNOW SLOPE (0.88s, 4.73s, 5.50s, 8.40-10.00s) ---
    # Far right-of-road (+ur > +36m) stepped snowy quarry wall climbing to Z=165m (closes top of 9.08s & 12.50s!)
    far_wall_u = smoothstep(38.0, 280.0, ur) * (1.0 - smoothstep(450.0, 950.0, s))
    z += soft_terrace(125.0 * far_wall_u, 11.0, 0.55)

    # Outer left-of-road (-ur < -36m) in Zone 1 (v_r > -60m): wide snowy road then gentle stepped outer slope
    z1_left_wall = smoothstep(-36.0, -145.0, ur) * smoothstep(-80.0, 40.0, vr)
    z += soft_terrace(48.0 * z1_left_wall, 9.0, 0.50)

    # Back behind 0.88s view (+vr > +125m): distant stepped snow quarry rim (zero harsh close-up wall!)
    z1_back_wall = smoothstep(125.0, 340.0, vr) * (1.0 - smoothstep(260.0, 550.0, s))
    z += soft_terrace(75.0 * z1_back_wall, 12.0, 0.55)

    # Tall upper-left sky-closing snow wall for 8.40-10.00s (high +n on left of pullback axis, s in [-250, 700])
    # Covers 9.08s TL ray at (72,-7,69) .. (286,56,45) and 12.50s TL ray at (-386,132,62)
    z2_left_sky_wall = smoothstep(55.0, 290.0, n) * smoothstep(-320.0, -80.0, s) * (1.0 - smoothstep(680.0, 1100.0, s))
    z += soft_terrace(115.0 * z2_left_sky_wall, 12.0, 0.50)

    # Also raise far background quarry rim behind 9.08s & 12.50s (s < -40m) so top edge is 100% enclosed by snowy benches
    far_back_quarry = smoothstep(-30.0, -320.0, s)
    z += soft_terrace(130.0 * far_back_quarry, 14.0, 0.55)

    # --- ZONE 2 CENTRAL ORE/SLAG LONG RIDGE (9.08s / 9.25s) ---
    # Runs diagonally across lower-left to mid-left in 9.08s: around (-95,-62) -> (-55,-82) -> (-18,-58)
    # Kept strictly outside Stage 1 road corridor (ur < -32m) and well below 9s cam (Z=95.7m)
    slag_ridge_1 = 21.0 * _gaussian2d(x, y, -82.0, -68.0, 44.0, 20.0, angle_deg=-26.0)
    slag_ridge_2 = 16.0 * _gaussian2d(x, y, -118.0, -52.0, 35.0, 18.0, angle_deg=-22.0)
    slag_ridge_3 = 18.0 * _gaussian2d(x, y, -42.0, -52.0, 32.0, 16.0, angle_deg=15.0)
    z += slag_ridge_1 + slag_ridge_2 + slag_ridge_3

    # Right foreground stepped berm in 9.08s (around (-115, -145))
    z += 14.0 * _gaussian2d(x, y, -120.0, -148.0, 36.0, 24.0, angle_deg=-15.0)

    # --- ZONE 3 STEPPED QUARRY WALLS & DIAGONAL PIT SNOW RIDGE (12.50s, 14.08s, 15.50s, 16.50s) ---
    # Continuous stepped quarry walls along both flanks of Zone 3 pit (no abnormal bowl around excavator!)
    z3_left_flank = smoothstep(140.0, 460.0, n) * smoothstep(320.0, 620.0, s) * (1.0 - smoothstep(1250.0, 1650.0, s))
    z += soft_terrace(118.0 * z3_left_flank, 12.0, 0.55)

    z3_right_flank = smoothstep(-145.0, -480.0, n) * smoothstep(260.0, 600.0, s) * (1.0 - smoothstep(1400.0, 1950.0, s))
    z += soft_terrace(112.0 * z3_right_flank, 12.0, 0.55)

    # ICONIC 14.08s DIAGONAL SNOW RIDGE (bottom-left to mid-right in 14.08s, AND chewed by triple bucket wheels in 16.50s!)
    # Line runs from (-745, +225) through (-795, +170) to (-855, +125) and extends into wheels at (-918, +248)
    diag_ridge_front = 35.0 * _gaussian2d(x, y, -802.0, 172.0, 96.0, 34.0, angle_deg=-48.0)
    diag_ridge_left_tail = 24.0 * _gaussian2d(x, y, -738.0, 232.0, 65.0, 28.0, angle_deg=-40.0)
    # Snowy ore slope mound right where triple bucket wheels dig at 16.50s (-918, 248)
    wheel_dig_mound = 36.0 * _gaussian2d(x, y, -918.0, 248.0, 78.0, 38.0, angle_deg=-42.0)
    # Smoothly combine so it forms ONE sculptural diagonal snow ridge without creating a sunken bowl around (-668, +120)!
    ridge_total = np.maximum(diag_ridge_front, np.maximum(diag_ridge_left_tail, wheel_dig_mound))
    z += ridge_total

    # Flat clean terraced bench under 12.50s & 14.08s mid-ground bucket-wheel excavators (NO bowl burial!)
    exc1_pad = _gaussian2d(x, y, -505.0, 52.0, 58.0, 52.0)
    exc2_pad = _gaussian2d(x, y, -668.0, 120.0, 56.0, 50.0)
    pad_w = np.clip(exc1_pad + exc2_pad, 0.0, 1.0)
    z = z * (1.0 - 0.85 * pad_w) + 44.0 * (0.85 * pad_w)

    # --- ZONE 3 LATE CORRIDOR, 20.50s DARK LEFT PROMONTORY & DISTANT MOUNTAIN RIM (19.50-25.25s) ---
    # 20.50s prominent dark terraced left promontory / pit wall (screen-LEFT, n in [110..520], s in [1050..1850])
    prom_left = smoothstep(100.0, 320.0, n) * smoothstep(1020.0, 1300.0, s) * (1.0 - smoothstep(1850.0, 2350.0, s))
    z += soft_terrace(175.0 * prom_left, 15.0, 0.55)

    # Right terraced pit rim (19.50-23.00s, n < -130, s in [1150..2350])
    rim_right = smoothstep(-135.0, -480.0, n) * smoothstep(1150.0, 1550.0, s)
    z += soft_terrace(165.0 * rim_right, 16.0, 0.55)

    # Distant snow-capped mountain rim framing the horizon of 20.50s & 22.00s (s < -160 or |n| > 460)
    outer_rim = np.maximum(smoothstep(440.0, 1120.0, np.abs(n)), smoothstep(-160.0, -540.0, s))
    ridge_wave = (
        1.0
        + 0.24 * np.sin(0.0085 * x + 0.004 * y)
        + 0.16 * np.cos(0.0052 * y - 0.0061 * x)
        + 0.09 * np.sin(0.017 * x - 0.013 * y)
    )
    z += outer_rim * (340.0 * ridge_wave)

    # Subtle natural quarry micro-undulation outside flat corridors
    micro = (
        1.4 * np.sin(0.032 * x + 0.021 * y)
        + 0.9 * np.cos(0.051 * x - 0.039 * y)
        + 0.5 * np.sin(0.095 * x + 0.072 * y)
    )
    z += micro

    # --- HARD STAGE 1 FLAT ROAD CORRIDOR LOCK (Z = 45.0000 m exact across ALL 5 Stage 1 CN171 trucks!) ---
    # Flat slab ur in [-27, +31], vr in [-195, +105] with smooth 16m blend margin outward
    road_u_mask = (1.0 - smootherstep(27.0, 44.0, -ur)) * (1.0 - smootherstep(31.0, 48.0, ur))
    road_v_mask = (1.0 - smootherstep(195.0, 225.0, -vr)) * (1.0 - smootherstep(105.0, 138.0, vr))
    road_lock = np.clip(road_u_mask * road_v_mask, 0.0, 1.0)
    z = z * (1.0 - road_lock) + ROAD_Z_WORLD * road_lock

    # --- CAMERA SAFETY ENVELOPE CLAMP (t >= 3.5s airborne pullback never clips terrain) ---
    if cam_xyz is not None and len(cam_xyz) > 0:
        # Subsample airborne camera path every 10 frames for fast vectorized clearance guard
        pts = cam_xyz[210::10]  # t >= 3.50s
        if len(pts) > 0:
            flat_x = x.ravel()
            flat_y = y.ravel()
            flat_z = z.ravel()
            flat_lock = road_lock.ravel()
            # Chunk over camera points to keep RAM tiny
            for cx, cy, cz in pts:
                d2 = (flat_x - cx) ** 2 + (flat_y - cy) ** 2
                near = d2 < (42.0 ** 2)
                if np.any(near):
                    w = (1.0 - smoothstep(14.0, 42.0, np.sqrt(d2[near]))) * (1.0 - flat_lock[near])
                    cap = cz - 14.0
                    excess = np.maximum(0.0, flat_z[near] - cap)
                    flat_z[near] -= excess * w
            z = flat_z.reshape(x.shape)

    return z


def build_terrain_grid_axes() -> tuple[np.ndarray, np.ndarray]:
    """Non-uniform 1D axis arrays in Master Pit Frame (s, n) forming ONE single continuous quad mesh."""
    s_parts = [
        np.linspace(-650.0, -250.0, 11, endpoint=False),
        np.linspace(-250.0, 320.0, 105, endpoint=False),   # ~5.4m spacing in Zone 1 & Zone 2!
        np.linspace(320.0, 1280.0, 96, endpoint=False),    # ~10.0m spacing in Zone 3 excavator & snow ridge!
        np.linspace(1280.0, 2400.0, 46, endpoint=False),   # ~24m spacing in corridor
        np.linspace(2400.0, 3450.0, 20, endpoint=True),    # distant behind-cam rim
    ]
    n_parts = [
        np.linspace(-1500.0, -600.0, 18, endpoint=False),
        np.linspace(-600.0, -260.0, 20, endpoint=False),
        np.linspace(-260.0, 260.0, 88, endpoint=False),    # ~5.9m spacing across active road & pit core!
        np.linspace(260.0, 620.0, 20, endpoint=False),
        np.linspace(620.0, 1500.0, 18, endpoint=True),
    ]
    return np.concatenate(s_parts), np.concatenate(n_parts)


def make_material(name: str, color: tuple[float, float, float, float], roughness: float = 0.85) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = color
    mat.roughness = roughness
    return mat


def _set_obj_color(obj: bpy.types.Object, color: tuple[float, float, float, float]) -> None:
    obj.color = color


def build_unified_terrain_mesh(
    collection: bpy.types.Collection,
    cam_xyz: np.ndarray | None = None,
    name: str = "Haul_UnifiedPitTerrain",
) -> tuple[bpy.types.Object, dict]:
    """Create ONE continuous Z-Up mining pit terrain mesh spanning 0.00-25.25s."""
    s_vals, n_vals = build_terrain_grid_axes()
    ns, nn = len(s_vals), len(n_vals)
    ss, nn_grid = np.meshgrid(s_vals, n_vals, indexing="ij")
    xx = PIT_ORIGIN[0] + ss * PIT_ES[0] + nn_grid * PIT_EN[0]
    yy = PIT_ORIGIN[1] + ss * PIT_ES[1] + nn_grid * PIT_EN[1]
    zz = evaluate_terrain_height(xx, yy, cam_xyz=cam_xyz)

    # Continuity / slope metrics
    ds = np.diff(s_vals)[:, None]
    dn = np.diff(n_vals)[None, :]
    dz_ds = np.abs(np.diff(zz, axis=0) / ds)
    dz_dn = np.abs(np.diff(zz, axis=1) / dn)

    verts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel())).astype(np.float32)
    idx = np.arange(ns * nn, dtype=np.int32).reshape(ns, nn)
    v00 = idx[:-1, :-1].ravel()
    v10 = idx[1:, :-1].ravel()
    v11 = idx[1:, 1:].ravel()
    v01 = idx[:-1, 1:].ravel()
    # Counter-clockwise winding for +Z normals: cross(es, en) = (-0.8315*0.8315 - 0.5555*0.5555) = -1.0 -> flip!
    # So (v00, v01, v11, v10) gives +Z upward normal!
    quads = np.column_stack((v00, v01, v11, v10))

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    n_quads = len(quads)
    mesh.loops.add(n_quads * 4)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(n_quads)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_quads * 4, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_quads, 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.full(n_quads, False, dtype=bool))
    mesh.update(calc_edges=True)

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    mat = make_material("Mat_Haul_SnowPitTerrain", (0.76, 0.80, 0.86, 1.0), 0.92)
    mesh.materials.append(mat)
    _set_obj_color(obj, (0.76, 0.80, 0.86, 1.0))

    stats = {
        "mesh_name": name,
        "grid_s_count": int(ns),
        "grid_n_count": int(nn),
        "vertex_count": int(len(verts)),
        "quad_count": int(n_quads),
        "triangle_count": int(n_quads * 2),
        "z_min_m": float(zz.min()),
        "z_max_m": float(zz.max()),
        "max_abs_dz_ds": float(dz_ds.max()),
        "max_abs_dz_dn": float(dz_dn.max()),
        "single_connected_sheet": True,
    }
    return obj, stats


# ==============================================================================
# GRAVITY-VERTICAL MACRO STRUCTURAL BLOCKOUT PRIMITIVES
# ==============================================================================

def _new_block_obj(name: str, bm: bmesh.BMesh, collection: bpy.types.Collection, mat: bpy.types.Material, color: tuple[float, float, float, float]) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    _set_obj_color(obj, color)
    return obj


def _add_box(bm: bmesh.BMesh, center: tuple[float, float, float], size: tuple[float, float, float], rot_z_deg: float = 0.0, mat_override: Matrix | None = None) -> None:
    sx, sy, sz = size
    m = Matrix.Translation(center)
    if mat_override is not None:
        m = mat_override
    elif rot_z_deg != 0.0:
        m = m @ Matrix.Rotation(math.radians(rot_z_deg), 4, "Z")
    m = m @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def _add_beam_between(bm: bmesh.BMesh, p0: Vector, p1: Vector, width: float, height: float) -> None:
    """Create a rectangular structural beam from p0 to p1, keeping cross-section up-aligned with world +Z."""
    delta = p1 - p0
    length = delta.length
    if length < 1e-4:
        return
    axis_y = delta / length
    up_ref = Vector((0.0, 0.0, 1.0))
    if abs(axis_y.dot(up_ref)) > 0.98:
        up_ref = Vector((1.0, 0.0, 0.0))
    axis_x = axis_y.cross(up_ref).normalized()
    axis_z = axis_x.cross(axis_y).normalized()
    rot = Matrix((
        (axis_x.x, axis_y.x, axis_z.x, 0.0),
        (axis_x.y, axis_y.y, axis_z.y, 0.0),
        (axis_x.z, axis_y.z, axis_z.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    mid = (p0 + p1) * 0.5
    m = Matrix.Translation(mid) @ rot @ Matrix.Diagonal((width, length, height, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def _add_cyl_z(bm: bmesh.BMesh, center_xy: tuple[float, float], z0: float, z1: float, radius: float, segs: int = 24) -> None:
    h = z1 - z0
    if h <= 1e-4:
        return
    m = Matrix.Translation((center_xy[0], center_xy[1], 0.5 * (z0 + z1)))
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=h, matrix=m)


def _add_vertical_truss_tower(
    bm: bmesh.BMesh,
    cx: float,
    cy: float,
    z_bot: float,
    z_top: float,
    wx: float,
    wy: float,
    rot_z_deg: float = 0.0,
    chord: float = 0.55,
    bays: int = 5,
) -> None:
    """Strictly gravity-vertical (+Z) 4-legged steel lattice tower embedded to z_bot."""
    rz = Matrix.Rotation(math.radians(rot_z_deg), 4, "Z")
    corners_local = [
        Vector((-0.5 * wx, -0.5 * wy, 0.0)),
        Vector((+0.5 * wx, -0.5 * wy, 0.0)),
        Vector((+0.5 * wx, +0.5 * wy, 0.0)),
        Vector((-0.5 * wx, +0.5 * wy, 0.0)),
    ]
    base_pts = [Vector((cx, cy, z_bot)) + (rz @ c) for c in corners_local]
    top_pts = [Vector((cx, cy, z_top)) + (rz @ c) for c in corners_local]
    for b, t in zip(base_pts, top_pts):
        _add_beam_between(bm, b, t, chord, chord)
    for k in range(bays + 1):
        f = k / max(1, bays)
        ring = [b.lerp(t, f) for b, t in zip(base_pts, top_pts)]
        for i in range(4):
            _add_beam_between(bm, ring[i], ring[(i + 1) % 4], chord * 0.72, chord * 0.72)
        if k < bays:
            f2 = (k + 1) / bays
            ring2 = [b.lerp(t, f2) for b, t in zip(base_pts, top_pts)]
            for i in range(4):
                _add_beam_between(bm, ring[i], ring2[(i + 1) % 4], chord * 0.52, chord * 0.52)


def _road_to_world(ur: float, vr: float) -> tuple[float, float]:
    p = ROAD_ORIGIN + ur * ROAD_EX + vr * ROAD_EY
    return float(p[0]), float(p[1])


def _terr_z(x: float, y: float, cam_xyz: np.ndarray | None) -> float:
    return float(evaluate_terrain_height(np.array([x]), np.array([y]), cam_xyz=cam_xyz)[0])


def _add_bucket_wheel_disc(
    bm: bmesh.BMesh,
    center: Vector,
    axis_horiz_deg: float,
    radius: float,
    thickness: float,
    buckets: int = 16,
) -> None:
    """Vertical bucket wheel (spinning plane vertical, axle horizontal along axis_horiz_deg)."""
    # Axle direction in XY plane
    a = math.radians(axis_horiz_deg)
    axle = Vector((math.cos(a), math.sin(a), 0.0))
    u_vec = Vector((-math.sin(a), math.cos(a), 0.0))  # radial horizontal in wheel plane
    v_vec = Vector((0.0, 0.0, 1.0))                   # radial vertical (+Z)
    rot = Matrix((
        (u_vec.x, v_vec.x, axle.x, 0.0),
        (u_vec.y, v_vec.y, axle.y, 0.0),
        (u_vec.z, v_vec.z, axle.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    # Outer rim ring made of chordal box segments + radial spokes + buckets + central hub
    seg_len = 2.0 * radius * math.sin(math.pi / buckets) * 1.06
    rim_depth = radius * 0.16
    for k in range(buckets):
        th = 2.0 * math.pi * k / buckets
        r_dir = math.cos(th) * u_vec + math.sin(th) * v_vec
        t_dir = -math.sin(th) * u_vec + math.cos(th) * v_vec
        # Rim segment
        p_rim = center + r_dir * (radius - 0.5 * rim_depth)
        seg_rot = Matrix((
            (r_dir.x, t_dir.x, axle.x, 0.0),
            (r_dir.y, t_dir.y, axle.y, 0.0),
            (r_dir.z, t_dir.z, axle.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        m_rim = Matrix.Translation(p_rim) @ seg_rot @ Matrix.Diagonal((rim_depth, seg_len, thickness, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m_rim)
        # Scoop bucket protruding outward
        p_scoop = center + r_dir * (radius + rim_depth * 0.45)
        m_scoop = Matrix.Translation(p_scoop) @ seg_rot @ Matrix.Diagonal((rim_depth * 0.95, seg_len * 0.55, thickness * 1.15, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m_scoop)
        # Spokes every 2nd bucket
        if k % 2 == 0:
            _add_beam_between(bm, center, center + r_dir * (radius - rim_depth * 0.8), thickness * 0.25, radius * 0.075)
    # Central axle hub
    m_hub = Matrix.Translation(center) @ rot
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=radius * 0.22, radius2=radius * 0.22, depth=thickness * 1.65, matrix=m_hub)


def build_macro_blockouts(
    collection: bpy.types.Collection,
    cam_xyz: np.ndarray | None = None,
) -> list[bpy.types.Object]:
    """Build all Zone 1 / Zone 2 / Zone 3 movie-aligned gravity-vertical structural blockouts."""
    mat_steel = make_material("Mat_Haul_SteelBlock", (0.36, 0.42, 0.50, 1.0), 0.65)
    mat_dark = make_material("Mat_Haul_DarkSteel", (0.24, 0.28, 0.34, 1.0), 0.72)
    mat_rust = make_material("Mat_Haul_IndustrialOchre", (0.54, 0.46, 0.34, 1.0), 0.78)
    mat_conv = make_material("Mat_Haul_Conveyor", (0.44, 0.50, 0.58, 1.0), 0.65)
    mat_truck = make_material("Mat_Haul_ConvoyBlock", (0.28, 0.34, 0.40, 1.0), 0.75)

    created: list[bpy.types.Object] = []
    road_rot_deg = math.degrees(math.atan2(ROAD_EX[1], ROAD_EX[0]))  # ~ -18.4 deg

    # ==========================================================================
    # 1. ZONE 1 (0.88s / 1.76s): Left Road-Edge Vertical Steel Lattice Gantry Masts
    # ==========================================================================
    bm = bmesh.new()
    # At 0.88s: Hero at ur=0, Traffic_DistLeft at ur=-13.55. Place slim mast cleanly at ur=-7.6m, vr=14.5m -> locks onto u=0.27!
    mast_specs = [
        (-7.6, 14.5, 0.90, 0.90, 15.0, 6),   # crisp vertical ladder/mast at u~0.27 in 0.88s!
        (-21.5, 22.0, 1.6, 1.6, 18.0, 6),
        (-21.5, 58.0, 1.8, 1.8, 21.0, 7),
        (24.0, 28.0, 1.8, 1.8, 20.0, 6),
    ]
    for ur, vr, wx, wy, h, bays in mast_specs:
        mx, my = _road_to_world(ur, vr)
        zb = _terr_z(mx, my, cam_xyz) - 1.5
        _add_vertical_truss_tower(bm, mx, my, zb, ROAD_Z_WORLD + h, wx, wy, rot_z_deg=road_rot_deg, chord=0.18, bays=bays)
    created.append(_new_block_obj("Block_Z1_LeftGantryMasts", bm, collection, mat_steel, (0.36, 0.44, 0.54, 1.0)))

    # ==========================================================================
    # 2. ZONE 1 (4.50-5.80s): Foreground Sweeping Gantry Beams & Vertical Truss Towers (4.73s & 5.50s)
    # ==========================================================================
    bm = bmesh.new()
    # (a) 4.73s diagonal foreground gantry boom hugging exact movie BL(0.06,1.0)->TC(0.41,0.0) line!
    _add_beam_between(bm, Vector((-17.2, -50.8, 43.5)), Vector((-11.8, -60.2, 66.0)), 0.70, 0.78)
    _add_beam_between(bm, Vector((-17.2, -50.8, 44.5)), Vector((-11.8, -60.2, 57.5)), 0.30, 0.30)
    # Mid-ground pale vertical post behind Hero's bed at 4.73s (u~0.49, unobstructed view of Hero!)
    _add_vertical_truss_tower(bm, 4.5, -70.0, 43.0, 64.0, 0.95, 0.95, rot_z_deg=road_rot_deg, chord=0.18, bays=6)

    # (b) 5.50s foreground twin truss towers sweeping across u~0.34 (left) and u~0.72 (right):
    _add_vertical_truss_tower(bm, -21.2, -73.0, 43.0, 72.5, 1.25, 1.25, rot_z_deg=road_rot_deg, chord=0.20, bays=8)
    # Angled jib/conveyor arm reaching bottom-left at 5.50s from (-26.8, -66.5, 43.5) up to (-21.2, -73.0, 61.5)
    _add_beam_between(bm, Vector((-26.8, -66.5, 43.5)), Vector((-21.2, -73.0, 61.5)), 0.65, 0.75)
    # Right slim tower/mast at (-24.8, -79.5, Z=43..73) -> hits u~0.72 cleanly!
    _add_vertical_truss_tower(bm, -24.8, -79.5, 43.0, 73.0, 0.85, 0.85, rot_z_deg=road_rot_deg, chord=0.16, bays=8)
    created.append(_new_block_obj("Block_Z1_FgSweepGantry_4p73_5p50", bm, collection, mat_steel, (0.42, 0.48, 0.56, 1.0)))

    # ==========================================================================
    # 3. ZONE 2 (9.08s / 9.25s): "八字" V-Chevron Dual Diagonal Conveyors ('/' and '\') + Transfer Towers
    # ==========================================================================
    bm = bmesh.new()
    conv_specs = [
        # (p0, p1, width, height, n_bents)
        (Vector((-122.0, -40.0, 48.0)), Vector((-66.0, -86.0, 59.5)), 2.5, 2.1, 4),   # Left '/' foreground chevron -> BL(0.10) to apex(0.43,0.44)
        (Vector((-128.0, -146.0, 48.0)), Vector((-42.0, -144.0, 76.5)), 2.7, 2.3, 5), # Right '\' foreground chevron -> BR(0.96) to head(0.72,0.28)
        (Vector((-66.0, -86.0, 58.8)), Vector((-18.0, -124.0, 66.0)), 2.3, 1.9, 3),   # Secondary connecting span
        (Vector((-42.0, -144.0, 75.8)), Vector((32.0, -182.0, 82.0)), 2.5, 2.1, 3),   # Continuing right discharge conveyor
    ]
    for p0, p1, w, h, n_bents in conv_specs:
        _add_beam_between(bm, p0, p1, w, h)
        _add_beam_between(bm, p0 + Vector((0, 0, h * 0.7)), p1 + Vector((0, 0, h * 0.7)), w * 0.85, 0.45)
        for k in range(n_bents + 1):
            f = k / max(1, n_bents)
            pt = p0.lerp(p1, f)
            tz = _terr_z(pt.x, pt.y, cam_xyz) - 3.5
            if pt.z - tz > 2.5:
                _add_vertical_truss_tower(bm, pt.x, pt.y, tz, pt.z - 0.5 * h, w * 1.05, w * 1.05, rot_z_deg=road_rot_deg, chord=0.34, bays=max(2, int((pt.z - tz) / 6.0)))

    # Apex & Head Transfer Towers (gravity-vertical, embedded into terrain; keep upper-left clean snow wall!)
    for tx, ty, ztop, tw in [
        (-66.0, -86.0, 63.0, 4.5),
        (-42.0, -144.0, 81.5, 5.5),
        (28.0, -168.0, 88.0, 6.0),
    ]:
        tz = _terr_z(tx, ty, cam_xyz) - 4.0
        _add_vertical_truss_tower(bm, tx, ty, tz, ztop, tw, tw, rot_z_deg=road_rot_deg, chord=0.44, bays=6)
        _add_box(bm, (tx, ty, ztop - 1.8), (tw * 1.25, tw * 1.25, 3.6), rot_z_deg=road_rot_deg)
    created.append(_new_block_obj("Block_Z2_VChevronConveyors_9s", bm, collection, mat_conv, (0.46, 0.52, 0.60, 1.0)))

    # ==========================================================================
    # 4. ZONE 2 (9.08s): Horizontal Mid-Ground Convoy Blockouts + Foreground Hopper Box
    # ==========================================================================
    bm = bmesh.new()
    convoy_specs = [
        (-62.0, -106.0, -108.0, 13.5, 4.8, 4.6),
        (-48.0, -138.0, -108.0, 13.5, 4.8, 4.6),
        (-28.0, -118.0, 72.0, 13.5, 4.8, 4.6),
        (-38.0, -172.0, -108.0, 13.5, 4.8, 4.6),
    ]
    for cx, cy, yaw_d, ln, wd, ht in convoy_specs:
        tz = _terr_z(cx, cy, cam_xyz)
        _add_box(bm, (cx, cy, tz + ht * 0.48), (wd, ln, ht * 0.72), rot_z_deg=yaw_d)
        rad = math.radians(yaw_d)
        fwd_x, fwd_y = -math.sin(rad), math.cos(rad)
        _add_box(bm, (cx + fwd_x * (ln * 0.36), cy + fwd_y * (ln * 0.36), tz + ht * 0.62), (wd * 0.82, ln * 0.30, ht * 0.65), rot_z_deg=yaw_d)
    # Foreground right ore loading hopper / dump pit box aligned to u~0.68, v~0.85 in 9.08s
    hx, hy = -105.0, -124.0
    hz = _terr_z(hx, hy, cam_xyz) - 2.0
    _add_box(bm, (hx, hy, hz + 5.0), (10.0, 22.0, 10.0), rot_z_deg=-25.0)
    created.append(_new_block_obj("Block_Z2_MidConvoyAndLoader_9s", bm, collection, mat_truck, (0.30, 0.36, 0.42, 1.0)))

    # ==========================================================================
    # 5. ZONE 3 (12.50s): Foreground Industrial Gantry Bridge Deck
    # ==========================================================================
    bm = bmesh.new()
    gx, gy, gz = -572.0, 74.0, 77.0
    _add_box(bm, (gx, gy, gz), (16.0, 88.0, 5.5), rot_z_deg=-33.0)
    _add_box(bm, (gx - 9.0, gy + 5.0, gz - 4.0), (14.0, 80.0, 3.5), rot_z_deg=-33.0)
    for off in (-32.0, -10.0, 12.0, 34.0):
        px = gx + off * math.sin(math.radians(33.0))
        py = gy + off * math.cos(math.radians(33.0))
        tz = _terr_z(px, py, cam_xyz) - 5.0
        _add_vertical_truss_tower(bm, px, py, tz, gz - 2.5, 5.5, 5.5, rot_z_deg=-33.0, chord=0.65, bays=5)
    created.append(_new_block_obj("Block_Z3_FgGantry_12p50s", bm, collection, mat_dark, (0.26, 0.30, 0.36, 1.0)))

    # ==========================================================================
    # 6. ZONE 3 (12.50s & 14.08s): Mid-Ground Giant Bucket-Wheel Excavators (Twin Vertical Columns + Exposed Chassis!)
    # ==========================================================================
    def add_excavator(bm_target: bmesh.BMesh, cx: float, cy: float, yaw_deg: float, scale: float = 1.0, boom_rise: float = 16.0) -> None:
        tz = _terr_z(cx, cy, cam_xyz)
        _add_box(bm_target, (cx, cy, tz + 3.0 * scale), (22.0 * scale, 26.0 * scale, 6.0 * scale), rot_z_deg=yaw_deg)
        _add_box(bm_target, (cx, cy, tz + 10.5 * scale), (17.0 * scale, 24.0 * scale, 9.5 * scale), rot_z_deg=yaw_deg)
        rz = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
        for sx in (-6.5 * scale, +6.5 * scale):
            off = rz @ Vector((sx, 0.0, 0.0))
            _add_vertical_truss_tower(
                bm_target, cx + off.x, cy + off.y, tz + 13.0 * scale, tz + 50.0 * scale,
                4.0 * scale, 5.0 * scale, rot_z_deg=yaw_deg, chord=0.58 * scale, bays=6,
            )
        p_t1 = Vector((cx, cy, tz + 48.0 * scale)) + (rz @ Vector((-6.5 * scale, 0.0, 0.0)))
        p_t2 = Vector((cx, cy, tz + 48.0 * scale)) + (rz @ Vector((+6.5 * scale, 0.0, 0.0)))
        _add_beam_between(bm_target, p_t1, p_t2, 3.0 * scale, 3.2 * scale)
        p_piv = Vector((cx, cy, tz + 15.0 * scale))
        p_tip = p_piv + (rz @ Vector((0.0, 62.0 * scale, boom_rise * scale)))
        _add_beam_between(bm_target, p_piv, p_tip, 5.0 * scale, 5.4 * scale)
        _add_beam_between(bm_target, p_t1, p_tip, 0.80 * scale, 0.80 * scale)
        _add_beam_between(bm_target, p_t2, p_tip, 0.80 * scale, 0.80 * scale)
        _add_bucket_wheel_disc(bm_target, p_tip, axis_horiz_deg=yaw_deg, radius=13.0 * scale, thickness=3.6 * scale, buckets=14)
        p_cw = p_piv + (rz @ Vector((0.0, -48.0 * scale, 13.0 * scale)))
        _add_beam_between(bm_target, p_piv, p_cw, 4.4 * scale, 4.8 * scale)
        _add_beam_between(bm_target, p_t1, p_cw, 0.72 * scale, 0.72 * scale)
        _add_beam_between(bm_target, p_t2, p_cw, 0.72 * scale, 0.72 * scale)
        _add_box(bm_target, (p_cw.x, p_cw.y, p_cw.z - 2.0 * scale), (9.5 * scale, 11.5 * scale, 8.5 * scale), rot_z_deg=yaw_deg)

    bm = bmesh.new()
    # Excavator 1: hero center of 12.50s (wheel tip locks onto u~0.19, v~0.28!)
    add_excavator(bm, -505.0, 52.0, yaw_deg=-25.0, scale=0.96, boom_rise=16.0)
    # Excavator 2: hero mid-ground of 14.08s & 14.67s (twin vertical towers & chassis exposed on Z=44m flat terrace!)
    add_excavator(bm, -668.0, 120.0, yaw_deg=-42.0, scale=0.72, boom_rise=14.0)
    created.append(_new_block_obj("Block_Z3_MidExcavators_12p50_14p08s", bm, collection, mat_steel, (0.34, 0.40, 0.48, 1.0)))

    # ==========================================================================
    # 7. ZONE 3 (14.08s / 14.67s / 14.87s): Right-Side Stepped Rotary Pedestal (右侧阶梯圆台)
    # ==========================================================================
    bm = bmesh.new()
    px_r, py_r = -792.0, 162.0
    tz_r = _terr_z(px_r, py_r, cam_xyz)
    z_ped_bot = tz_r - 24.0
    tiers = [
        (z_ped_bot, 54.0, 39.0),
        (54.0, 62.5, 33.5),
        (62.5, 71.0, 27.5),
        (71.0, 78.5, 21.5),
        (78.5, 83.0, 15.5),
    ]
    for z0, z1, rad in tiers:
        _add_cyl_z(bm, (px_r, py_r), z0, z1, rad, segs=36)
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            rx = px_r + math.cos(ang) * (rad + 0.5)
            ry = py_r + math.sin(ang) * (rad + 0.5)
            _add_box(bm, (rx, ry, 0.5 * (z0 + z1)), (1.6, 1.6, z1 - z0), rot_z_deg=math.degrees(ang))
    created.append(_new_block_obj("Block_Z3_RotaryPedestal_14s", bm, collection, mat_rust, (0.56, 0.48, 0.36, 1.0)))

    # ==========================================================================
    # 8. ZONE 3 (14.08s / 14.67s / 14.87s): Upper Overhanging Truss (上方悬挑桁架)
    # ==========================================================================
    # Sleek cantilevered upper hull sweeping cleanly across top-right of 14.08s, top-half of 14.67s (u=0.18..1.0, v=0.0..0.38),
    # and full upper overhang of 14.87s (u=0.0..1.0, v=0.0..0.44), staying >= 8-12m clear of camera path!
    bm = bmesh.new()
    p_ovh_root = Vector((-798.0, 155.0, 106.5))
    p_ovh_mid = Vector((-836.0, 208.0, 111.5))
    p_ovh_tip = Vector((-858.0, 246.0, 113.5))
    _add_beam_between(bm, p_ovh_root, p_ovh_mid, 28.0, 6.2)
    _add_beam_between(bm, p_ovh_mid, p_ovh_tip, 24.0, 5.6)
    # Secondary wide upper flange reaching slightly further right-back so 14.67s/14.87s top edge is fully framed
    _add_beam_between(bm, Vector((-825.0, 175.0, 110.0)), Vector((-872.0, 226.0, 112.5)), 24.0, 5.2)
    for f in (0.25, 0.55, 0.85):
        pt = p_ovh_root.lerp(p_ovh_tip, f)
        _add_box(bm, (pt.x, pt.y, pt.z - 3.6), (26.0, 3.0, 2.0), rot_z_deg=-36.0)
    # Rear-right anchor column connecting overhang down into right slope far behind pedestal (zero obstruction!)
    _add_vertical_truss_tower(bm, -818.0, 134.0, _terr_z(-818.0, 134.0, cam_xyz) - 6.0, 108.0, 7.5, 7.5, rot_z_deg=-36.0, chord=0.85, bays=5)
    created.append(_new_block_obj("Block_Z3_UpperOverhang_14p67_14p87s", bm, collection, mat_dark, (0.25, 0.30, 0.38, 1.0)))

    # ==========================================================================
    # 9. ZONE 3 (15.50s & 16.50s): Triple Bucket-Wheel Fly-Through Cluster (三联斗轮穿行集群)
    # ==========================================================================
    # Positioned ~25m backward along pullback from Pass 1: completely behind 14.67s cam (zero photobomb!),
    # sweeps closely past LEFT of 15.50s (u=0.00..0.58), and aligns all 3 giant wheels to 16.50s (u=0.44..0.95)!
    bm = bmesh.new()
    wheel_specs = [
        (-898.0, 281.0, 75.5, 26.5, 7.5, -37.0),   # Left giant wheel (close pass at 15.50s, left wheel at 16.50s!)
        (-920.0, 248.0, 76.5, 27.0, 8.0, -37.0),   # Middle giant wheel
        (-942.0, 214.0, 78.0, 26.5, 7.5, -37.0),   # Right giant wheel
    ]
    for wx, wy, wz, rad, thk, ax_d in wheel_specs:
        _add_bucket_wheel_disc(bm, Vector((wx, wy, wz)), axis_horiz_deg=ax_d, radius=rad, thickness=thk, buckets=20)
        a = math.radians(ax_d)
        for sign in (-1.0, 1.0):
            lx = wx + sign * math.cos(a) * (thk * 0.95)
            ly = wy + sign * math.sin(a) * (thk * 0.95)
            tz = _terr_z(lx, ly, cam_xyz) - 6.0
            _add_vertical_truss_tower(bm, lx, ly, tz, wz + rad * 0.45, 4.0, 4.0, rot_z_deg=ax_d, chord=0.55, bays=5)
    # Heavy horizontal gantry cross-bridge linking the 3 wheel housings at Z=102m (> 22m below 15.5-16.5s cam!)
    _add_beam_between(bm, Vector((-888.0, 292.0, 102.5)), Vector((-952.0, 204.0, 102.5)), 11.0, 7.5)
    # Right-side foreground framing vertical steel support leg at 15.50s (u~0.75..0.95, safely > 18m from cam!)
    _add_vertical_truss_tower(bm, -912.0, 256.0, _terr_z(-912.0, 256.0, cam_xyz) - 5.0, 110.0, 5.5, 5.5, rot_z_deg=-37.0, chord=0.75, bays=6)
    created.append(_new_block_obj("Block_Z3_TripleBucketWheels_15p5_16p5s", bm, collection, mat_steel, (0.38, 0.44, 0.52, 1.0)))

    # ==========================================================================
    # 10. ZONE 3 (19.50-22.50s & 24.50s): Fly-Through Corridor Causeway, 22s Silo/Mast & 24.5s Distant Pylon
    # ==========================================================================
    bm = bmesh.new()
    corridor_pts = [
        Vector((-1040.0, 415.0, 62.0)),
        Vector((-1240.0, 575.0, 74.0)),
        Vector((-1460.0, 735.0, 88.0)),
        Vector((-1720.0, 925.0, 108.0)),
        Vector((-1980.0, 1110.0, 132.0)),
    ]
    for p0, p1 in zip(corridor_pts, corridor_pts[1:]):
        _add_beam_between(bm, p0, p1, 52.0, 6.5)
        _add_beam_between(bm, p0 + Vector((0, 0, 5.5)), p1 + Vector((0, 0, 5.5)), 16.0, 4.8)
        for f in (0.0, 0.5):
            pt = p0.lerp(p1, f)
            for lat in (-22.0, +22.0):
                px = pt.x + lat * PIT_EN[0]
                py = pt.y + lat * PIT_EN[1]
                tz = _terr_z(px, py, cam_xyz) - 8.0
                if pt.z - tz > 4.0:
                    _add_vertical_truss_tower(bm, px, py, tz, pt.z - 2.0, 5.2, 5.2, rot_z_deg=-35.0, chord=0.65, bays=4)

    _add_box(bm, (-1485.0, 775.0, 115.0), (24.0, 180.0, 8.0), rot_z_deg=-35.0)

    sx, sy = -1820.0, 815.0
    tz_s = _terr_z(sx, sy, cam_xyz) - 10.0
    _add_cyl_z(bm, (sx, sy), tz_s, tz_s + 58.0, 38.0, segs=24)
    _add_cyl_z(bm, (sx, sy), tz_s + 58.0, tz_s + 72.0, 28.0, segs=24)
    mx22, my22 = -1680.0, 690.0
    tz_m22 = _terr_z(mx22, my22, cam_xyz) - 8.0
    _add_vertical_truss_tower(bm, mx22, my22, tz_m22, tz_m22 + 125.0, 11.0, 11.0, rot_z_deg=-35.0, chord=1.2, bays=9)
    created.append(_new_block_obj("Block_Z3_FlythroughCorridor_19p5_22p5s", bm, collection, mat_conv, (0.40, 0.46, 0.54, 1.0)))

    # 24.50s Distant Planetary Engine / Super-Pylon Silhouette Placeholder (strictly > 40m clear of 22-25s camera path!)
    # Placed ~700m ahead of 24.50s cam along u~0.40 ray: (-2135, +1340) is >115m away from 22.4s cam (-2140, 1220, 286)!
    bm = bmesh.new()
    ex_p, ey_p = -2135.0, 1340.0
    tz_ep = _terr_z(ex_p, ey_p, cam_xyz) - 20.0
    _add_box(bm, (ex_p, ey_p, 0.5 * (tz_ep + 680.0)), (135.0, 120.0, 680.0 - tz_ep), rot_z_deg=-35.0)
    _add_box(bm, (ex_p, ey_p, 0.5 * (tz_ep + 260.0)), (175.0, 150.0, 260.0 - tz_ep), rot_z_deg=-35.0)
    created.append(_new_block_obj("Block_Z3_DistantEnginePylon_24p50s", bm, collection, mat_dark, (0.28, 0.32, 0.38, 1.0)))

    return created
