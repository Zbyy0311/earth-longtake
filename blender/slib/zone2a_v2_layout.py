"""Zone 2A v2 (0.00-11.50s) ascending open-pit quarry terrain and STRICT 4-entity industrial whitelist.

Designed specifically for the C2-continuous climbing camera (calibrated_camera_zone2a_v2.json):
- Stage 1 main haul road (0.00-6.00s): strictly locked to Z = 45.000 m (0.000 m wheel error across all 5 Stage 1 trucks).
- Ascending open-pit quarry terraces behind each camera station:
    * Stage 1 Haul Road: Z = 45.000 m
    * Entity #2 Work Bench (8.00-9.80s): Z = 70.000 m + elongated dark slag dike rising to Z ~ 84 m
    * Entity #3 Crawler Bench (9.50-10.60s): Z = 98.000 m
    * Entity #4 Pit Floor Terrace (10.60-11.50s): Z = 132.000 m + foreground diagonal dark slag band rising to Z ~ 139 m
    * Upper-left & far continuous snow-draped terraced quarry walls (100% sky-closing, zero harsh artifacts)
- STRICT 4-ENTITY WHITELIST (ZERO stray isolated rods, ZERO legacy >11.50s clutter):
    1. Entity1_OverheadCableGantry_4p7_7p5s   (Overhead gantry bridge + flanking towers + two inverted-Y cable slings + right heavy crane carriage)
    2. Entity2_ChevronConveyorSystem_8p0_9p8s (ONLY the two wide hooded '/' & '\' chevron conveyors + grounded A-frame bents & slim heads)
    3. Entity3_HeavyCrawlerRig_9p5_10p6s      (Volumetric heavy crawler superstructure + broad snow-topped inclined main boom + left truss arm)
    4. Entity4_PitHeavyDrumMachine_10p6_11p5s (Left vertical hoist tower + sculpted twin-drum rotary crusher body + clean horizontal left boom)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from .haul_terrain_layout import (
    PIT_EN,
    PIT_ES,
    PIT_ORIGIN,
    ROAD_EX,
    ROAD_EY,
    ROAD_ORIGIN,
    ROAD_Z_WORLD,
    _add_beam_between,
    _add_box,
    _add_cyl_z,
    _add_vertical_truss_tower,
    _new_block_obj,
    _road_to_world,
    make_material,
    smootherstep,
    smoothstep,
)

UP = Vector((0.0, 0.0, 1.0))

# Ascending open-pit terrace datums (each strictly behind the preceding camera station!)
BENCH2_Z = 70.0     # 8.00-9.80s multi-lane work bench behind elongated slag dike
BENCH3_Z = 98.0     # 9.50-10.60s heavy crawler transfer rig bench
PIT4_Z = 132.0      # 10.60-11.50s open snowy pit floor terrace


@dataclass(frozen=True)
class Zone2ATruckSpec:
    name: str
    x: float
    y: float
    z: float
    yaw_deg: float
    speed_mps: float = 0.0
    ref_frame_i: int = 545


# All Zone 2A trucks use 100% true Blender GPU mesh-datablock instancing of HeroHaulTruck_CN171_v3!
ZONE2A_V2_TRUCKS = (
    # 9.08s mid-left work bench truck on Z=70.0m bench (strictly outside Stage 1 road & airborne camera trim!)
    Zone2ATruckSpec("Zone2A_Truck_BenchL1_9s", -74.0, -124.0, BENCH2_Z, -18.0, 6.5, 545),
    # 9.08s center-right work bench truck prominently between '/' & '\' conveyors
    Zone2ATruckSpec("Zone2A_Truck_BenchR1_9s", -73.0, -145.0, BENCH2_Z, 162.0, 7.0, 545),
    # 9.08s further-right bench truck
    Zone2ATruckSpec("Zone2A_Truck_BenchR2_9s", -88.0, -158.0, BENCH2_Z, -18.0, 6.0, 545),
    # 9.08s lower foreground haul-lane truck right beside the slag dike
    Zone2ATruckSpec("Zone2A_Truck_FgLane_9s", -94.0, -120.0, BENCH2_Z, -20.0, 3.5, 545),
    # 11.00s bottom-right open snowy pit floor truck on Z=132.0m terrace (u=0.85, v=0.90)
    Zone2ATruckSpec("Zone2A_Truck_PitFloor_11s", -320.4, -103.0, PIT4_Z, -26.0, 6.0, 660),
)

# Continuous elongated dark slag dike (8.00-9.60s) along ur ~ -80..-96m rising +13..15m above BENCH2_Z (Z ~ 83-85m)
SLAG_DIKE_SPINE = (
    (-79.0, -24.0, 14.0, 15.5),
    (-83.5, -48.0, 15.0, 16.5),
    (-86.5, -76.0, 15.2, 16.5),
    (-96.0, -106.0, 13.5, 16.0),
    (-108.0, -132.0, 11.5, 16.0),
    (-124.0, -158.0, 9.5, 16.5),
)

# 11.00s foreground diagonal dark slag slope band (bottom-left u=0.00..0.46, v=0.64..1.00) on PIT4_Z
PIT4_SLAG_BAND_SPINE = (
    (-235.0, 66.0, 8.2, 24.0),
    (-250.0, 34.0, 7.8, 22.0),
    (-265.0, -18.0, 6.8, 20.0),
    (-278.0, -48.0, 4.8, 17.0),
)


def _polyline_distance_and_params(x: np.ndarray, y: np.ndarray, knots):
    best_d2 = np.full(x.shape, np.inf, dtype=np.float64)
    best_h = np.zeros(x.shape, dtype=np.float64)
    best_w = np.ones(x.shape, dtype=np.float64)
    best_along = np.zeros(x.shape, dtype=np.float64)
    cum = 0.0
    for a, b in zip(knots, knots[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg_l2 = dx * dx + dy * dy
        seg_l = math.sqrt(seg_l2)
        t = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / seg_l2, 0.0, 1.0)
        px = a[0] + t * dx
        py = a[1] + t * dy
        d2 = (x - px) ** 2 + (y - py) ** 2
        closer = d2 < best_d2
        best_d2[closer] = d2[closer]
        best_h[closer] = (a[2] + t * (b[2] - a[2]))[closer]
        best_w[closer] = (a[3] + t * (b[3] - a[3]))[closer]
        best_along[closer] = (cum + t * seg_l)[closer]
        cum += seg_l
    return np.sqrt(best_d2), best_h, best_w, best_along


def _soft_quarry_benches(relief: np.ndarray, step: float = 13.0, strength: float = 0.28) -> np.ndarray:
    """Gentle snow-draped quarry slope striations (NO zebra staircase or Maya-pyramid steps!)."""
    pos = np.maximum(relief, 0.0)
    u = pos / step
    base = np.floor(u)
    frac = u - base
    terraced = (base + smoothstep(0.32, 0.96, frac)) * step
    return pos * (1.0 - strength) + terraced * strength


def _smooth_max(arrays, k: float = 28.0) -> np.ndarray:
    """C-infinity smooth maximum (log-sum-exp) so orthogonal quarry rims curve into a natural amphitheater
    with ZERO sharp 90-degree staircase corners."""
    stacked = np.stack(arrays, axis=0)
    m = np.max(stacked, axis=0)
    return m + k * np.log(np.sum(np.exp((stacked - m) / k), axis=0)) - k * math.log(len(arrays))


def _natural_ridge_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    u1 = 0.0088 * x + 0.0118 * y
    u2 = -0.0148 * x + 0.0094 * y
    u3 = 0.031 * x + 0.024 * y
    w = 0.45 * np.sin(u1 * 0.7 - u2 * 0.6)
    r1 = 1.0 - np.abs(np.sin(u1 + w))
    r2 = 1.0 - np.abs(np.sin(u2 + 0.65 * r1))
    r3 = 0.5 + 0.5 * np.sin(u3 + 0.5 * r2)
    return 0.54 * (r1 ** 1.4) + 0.30 * (r2 ** 1.3) + 0.16 * r3


def _granular_slag_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    f1 = 1.0 - np.abs(np.sin(0.088 * x + 0.064 * y + 0.6 * np.sin(0.036 * x - 0.048 * y)))
    f2 = 1.0 - np.abs(np.sin(-0.138 * x + 0.118 * y + 0.5 * f1))
    f3 = 0.5 + 0.5 * np.sin(0.24 * x - 0.19 * y) * np.cos(0.18 * x + 0.22 * y)
    return 0.48 * (f1 ** 1.6) + 0.32 * (f2 ** 1.4) + 0.20 * f3


def _flat_pad(z, x, y, cx, cy, hw, hl, datum, feather, yaw_deg=0.0):
    a = math.radians(yaw_deg)
    ca, sa = math.cos(a), math.sin(a)
    dx, dy = x - cx, y - cy
    u = ca * dx + sa * dy
    v = -sa * dx + ca * dy
    over = np.maximum(np.abs(u) - hw, np.abs(v) - hl)
    return z + (datum - z) * (1.0 - smoothstep(0.0, feather, over))


def evaluate_zone2a_v2_terrain(x: np.ndarray, y: np.ndarray):
    """Evaluate continuous ascending open-pit quarry elevation Z (m) and slag mask [0,1]."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

    dx_r = x - ROAD_ORIGIN[0]
    dy_r = y - ROAD_ORIGIN[1]
    ur = dx_r * ROAD_EX[0] + dy_r * ROAD_EX[1]
    vr = dx_r * ROAD_EY[0] + dy_r * ROAD_EY[1]

    dx_p = x - PIT_ORIGIN[0]
    dy_p = y - PIT_ORIGIN[1]
    s = dx_p * PIT_ES[0] + dy_p * PIT_ES[1]
    n = dx_p * PIT_EN[0] + dy_p * PIT_EN[1]

    geo = _natural_ridge_noise(x, y)
    slag_tex = _granular_slag_noise(x, y)

    # 1. Ascending open-pit base terrace datum matching the C2 climbing camera:
    #    - Stage 1 road (ur >= -34): Z = 45.0m
    #    - Bench 2 (ur < -48, s < 105): Z = 70.0m (8.00-9.80s work bench!)
    #    - Bench 3 (s in [105, 175]): smooth climb to Z = 98.0m (9.50-10.60s crawler bench!)
    #    - Pit 4 Terrace (s >= 175): smooth climb to Z = 132.0m (10.60-11.50s open snow pit floor!)
    step_to_b2 = smoothstep(-32.0, -50.0, ur) * (1.0 - smoothstep(25.0, 95.0, vr))
    step_to_b3 = smoothstep(95.0, 128.0, s)
    step_to_p4 = smoothstep(162.0, 198.0, s)
    z = ROAD_Z_WORLD + (BENCH2_Z - ROAD_Z_WORLD) * step_to_b2
    z = z + (BENCH3_Z - z) * step_to_b3
    z = z + (PIT4_Z - z) * step_to_p4

    # Subtle natural snow relief across Pit 4 open floor (never a sterile flat sheet!)
    pit4_relief = step_to_p4 * (1.0 - smoothstep(130.0, 260.0, np.abs(n + 120.0))) * (2.0 * (geo - 0.5))
    z += pit4_relief

    # 2. Continuous curved amphitheater snow-draped quarry slopes (100% sky-closing, ZERO 90-deg corner / zebra stairs!)
    wall_behind_road = 165.0 * smoothstep(38.0, 340.0, ur) * (1.0 - smoothstep(380.0, 700.0, s))
    wall_stage1_back = 125.0 * smoothstep(120.0, 380.0, vr) * (1.0 - smoothstep(260.0, 560.0, s))
    wall_stage1_left = 48.0 * smoothstep(-40.0, -180.0, ur) * smoothstep(-35.0, 80.0, vr)
    # Broad gently-rising upper-left snow slope (n > 20m over a wide 420m ramp -> smooth natural slope!)
    wall_upper_left = (175.0 * smoothstep(20.0, 420.0, n) + 120.0 * smoothstep(260.0, 620.0, n)) * smoothstep(-320.0, -40.0, s)
    # Far background quarry rim (s < -20m over a wide 440m ramp)
    wall_far_back = 235.0 * smoothstep(-20.0, -460.0, s)
    # Right-side gentle snow rim enclosing screen-right horizon of 10.20-11.50s
    wall_pit_right = 145.0 * smoothstep(-225.0, -560.0, n) * smoothstep(150.0, 420.0, s)
    outer_rim = np.maximum(smoothstep(420.0, 1020.0, np.abs(n)), smoothstep(-260.0, -680.0, s)) * (195.0 + 105.0 * geo)

    rim_raw = np.maximum(0.0, _smooth_max((
        wall_behind_road,
        wall_stage1_back,
        wall_stage1_left,
        wall_upper_left,
        wall_far_back,
        wall_pit_right,
    ), k=32.0)) * (0.90 + 0.18 * geo)
    z += _soft_quarry_benches(rim_raw, step=14.0, strength=0.26) + outer_rim

    # 3. Foreground elongated dark slag dike (8.00-9.60s) on Bench 2
    d_dike, h_dike, w_dike, along_dike = _polyline_distance_and_params(x, y, SLAG_DIKE_SPINE)
    dike_core = np.clip(1.0 - np.maximum(0.0, d_dike - 0.18 * w_dike) / (1.35 * w_dike), 0.0, 1.0)
    dike_profile = (smoothstep(0.0, 1.0, dike_core)) ** 0.92
    end_taper = smoothstep(-22.0, 16.0, along_dike)
    dike_elev = h_dike * dike_profile * end_taper * (0.84 + 0.26 * slag_tex) + 1.65 * dike_profile * (slag_tex - 0.5)
    z += dike_elev
    slag_mask = np.clip(dike_profile * 1.45, 0.0, 1.0)

    # 4. 11.00s foreground diagonal dark slag slope band (bottom-left of 11.00s on Pit 4 terrace)
    d_band, h_band, w_band, _ = _polyline_distance_and_params(x, y, PIT4_SLAG_BAND_SPINE)
    band_core = np.clip(1.0 - np.maximum(0.0, d_band - 0.18 * w_band) / (1.42 * w_band), 0.0, 1.0)
    band_profile = smoothstep(0.0, 1.0, band_core)
    band_elev = h_band * band_profile * (0.82 + 0.30 * slag_tex) + 1.35 * band_profile * (slag_tex - 0.5)
    z += band_elev
    slag_mask = np.maximum(slag_mask, np.clip(band_profile * 1.45, 0.0, 1.0))

    # 5. Keep Bench 2 work lanes strictly level at BENCH2_Z = 70.0m behind slag dike,
    #    Bench 3 pad level at BENCH3_Z = 98.0m under Entity #3, and Pit 4 pad level at PIT4_Z = 132.0m under Entity #4!
    for spec in ZONE2A_V2_TRUCKS:
        z = _flat_pad(z, x, y, spec.x, spec.y, 11.5, 27.0, spec.z, 9.5, spec.yaw_deg)
        a = math.radians(spec.yaw_deg)
        dx, dy = x - spec.x, y - spec.y
        u_l = math.cos(a) * dx + math.sin(a) * dy
        v_l = -math.sin(a) * dx + math.cos(a) * dy
        over = np.maximum(np.abs(u_l) - 10.0, np.abs(v_l) - 22.0)
        slag_mask *= smoothstep(0.0, 7.5, over)

    # Flat foundation pads under Entity #3 (10.20s crawler rig) and Entity #4 (11.00s heavy drum machine)
    z = _flat_pad(z, x, y, -173.4, -95.2, 26.0, 30.0, BENCH3_Z, 14.0, -24.0)
    z = _flat_pad(z, x, y, -264.0, -92.0, 34.0, 44.0, PIT4_Z, 18.0, -24.0)

    # 6. HARD STAGE 1 FLAT HAUL ROAD CORRIDOR LOCK (exact Z = 45.0000m across ALL 5 Stage 1 CN171 trucks!)
    road_u = (1.0 - smootherstep(27.0, 40.0, -ur)) * (1.0 - smootherstep(31.0, 46.0, ur))
    road_v = (1.0 - smootherstep(195.0, 222.0, -vr)) * (1.0 - smootherstep(105.0, 136.0, vr))
    road_lock = np.clip(road_u * road_v, 0.0, 1.0)
    z = z + (ROAD_Z_WORLD - z) * road_lock
    slag_mask *= (1.0 - road_lock)

    return z, slag_mask


def build_zone2a_v2_grid_axes() -> tuple[np.ndarray, np.ndarray]:
    def axis(segs):
        parts = [np.linspace(a, b, math.ceil((b - a) / step), endpoint=False) for a, b, step in segs]
        return np.concatenate((*parts, [segs[-1][1]]))

    s = axis((
        (-620.0, -240.0, 11.0),
        (-240.0, 460.0, 1.80),
        (460.0, 860.0, 5.0),
        (860.0, 1350.0, 13.0),
    ))
    n = axis((
        (-1050.0, -480.0, 11.0),
        (-480.0, -290.0, 4.2),
        (-290.0, 210.0, 1.80),
        (210.0, 480.0, 4.2),
        (480.0, 1050.0, 11.0),
    ))
    return s, n


def _trim_airborne_terrain(x, y, z, s, n, cam_xyz):
    if cam_xyz is None:
        return
    for cx, cy, cz in cam_xyz[210:700:10]:
        dx, dy = cx - PIT_ORIGIN[0], cy - PIT_ORIGIN[1]
        cs = dx * PIT_ES[0] + dy * PIT_ES[1]
        cn = dx * PIT_EN[0] + dy * PIT_EN[1]
        a, b = s.searchsorted((cs - 38.0, cs + 38.0))
        c, d = n.searchsorted((cn - 38.0, cn + 38.0))
        reg = np.s_[a:b, c:d]
        dist = np.hypot(x[reg] - cx, y[reg] - cy)
        cap = max(ROAD_Z_WORLD, cz - 14.0)
        excess = np.maximum(0.0, z[reg] - cap)
        z[reg] -= excess * (1.0 - smoothstep(14.0, 36.0, dist))


def set_display_colors(mesh: bpy.types.Mesh, gray):
    color = mesh.color_attributes.new(name="WorkbenchGrayscale", type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((len(mesh.vertices), 4), dtype=np.float32)
    rgba[:, :3] = np.broadcast_to(np.asarray(gray).reshape(-1, 1), rgba[:, :3].shape)
    color.data.foreach_set("color", rgba.ravel())
    mesh.color_attributes.active_color = color


def _terrain_vertex_tones(x, y, z, slag_mask, s, n):
    dz_ds, dz_dn = np.gradient(z, s, n)
    steep = np.hypot(dz_ds, dz_dn)
    geo = _natural_ridge_noise(x, y)
    slag_tex = _granular_slag_noise(x, y)

    riser_dark = smoothstep(0.28, 1.35, steep)
    tone = (0.84 - 0.17 * riser_dark) * (0.94 + 0.09 * geo)
    slag_tone = 0.14 + 0.14 * slag_tex
    tone = tone * (1.0 - 0.85 * slag_mask) + slag_tone * (0.85 * slag_mask)

    u = (x - ROAD_ORIGIN[0]) * ROAD_EX[0] + (y - ROAD_ORIGIN[1]) * ROAD_EX[1]
    v = (x - ROAD_ORIGIN[0]) * ROAD_EY[0] + (y - ROAD_ORIGIN[1]) * ROAD_EY[1]
    ruts = np.full(z.shape, np.inf)
    for lane in (-15.5, 0.0, 17.0):
        for side in (-3.8, 3.8):
            r = np.abs(u - lane - side - 0.35 * np.sin(v * 0.025))
            np.minimum(ruts, r, out=ruts)
    rut_mask = (1.0 - smoothstep(0.15, 2.2, ruts)) * smoothstep(-180.0, -145.0, v) * (1.0 - smoothstep(85.0, 120.0, v))
    tone -= 0.09 * rut_mask * (1.0 - slag_mask)
    return np.clip(tone, 0.10, 0.92)


def build_zone2a_v2_terrain_mesh(collection: bpy.types.Collection, cam_xyz=None):
    s, n = build_zone2a_v2_grid_axes()
    ns, nn = len(s), len(n)
    ss, nn_grid = np.meshgrid(s, n, indexing="ij")
    x = PIT_ORIGIN[0] + ss * PIT_ES[0] + nn_grid * PIT_EN[0]
    y = PIT_ORIGIN[1] + ss * PIT_ES[1] + nn_grid * PIT_EN[1]
    z, slag_mask = evaluate_zone2a_v2_terrain(x, y)
    _trim_airborne_terrain(x, y, z, s, n, cam_xyz)

    verts = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float32)
    idx = np.arange(ns * nn, dtype=np.int32).reshape(ns, nn)
    quads = np.column_stack((
        idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(),
        idx[1:, 1:].ravel(), idx[1:, :-1].ravel(),
    ))
    name = "Haul_Zone2A_v2_UnifiedTerrain"
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(4 * len(quads))
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(quads) * 4, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(quads), 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=bool))
    mesh.materials.append(make_material("Mat_Zone2A_v2_SnowTerrain", (0.78, 0.78, 0.78, 1.0)))
    set_display_colors(mesh, _terrain_vertex_tones(x, y, z, slag_mask, s, n).ravel())
    mesh.update(calc_edges=True)
    changed = mesh.validate(verbose=False)
    written = np.empty(quads.size, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", written)
    connected = bool(
        not changed
        and np.array_equal(written, quads.ravel())
        and len(mesh.edges) == ns * (nn - 1) + nn * (ns - 1)
    )
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.color = (0.74, 0.74, 0.74, 1.0)
    return obj, {
        "mesh_name": name,
        "grid_s_count": ns,
        "grid_n_count": nn,
        "vertex_count": len(verts),
        "quad_count": len(quads),
        "triangle_count": 2 * len(quads),
        "z_min_m": float(z.min()),
        "z_max_m": float(z.max()),
        "active_zone2a_max_ds_m": float(np.diff(s)[(s[:-1] >= -240) & (s[1:] <= 460)].max()),
        "active_zone2a_max_dn_m": float(np.diff(n)[(n[:-1] >= -290) & (n[1:] <= 210)].max()),
        "single_connected_sheet": connected,
    }


# ---------------------------------------------------------------------------
# Reusable Industrial Primitives
# ---------------------------------------------------------------------------

def _finish(collection, name, bm, gray):
    color = (gray, gray, gray, 1.0)
    obj = _new_block_obj(name, bm, collection, make_material(f"Mat_{name}", color), color)
    set_display_colors(obj.data, gray)
    return obj


def _horizontal_frame(p0: Vector, p1: Vector):
    fwd = Vector((p1.x - p0.x, p1.y - p0.y, 0.0))
    if fwd.length < 1e-6:
        fwd = Vector((1.0, 0.0, 0.0))
    else:
        fwd.normalize()
    left = fwd.cross(UP)
    yaw = math.degrees(math.atan2(left.y, left.x))
    return fwd, left, yaw


def _footing(height_at_xy, center, w, l, yaw=0.0, embed=2.5):
    rz = Matrix.Rotation(math.radians(yaw), 3, "Z")
    pts = [Vector((center[0], center[1], 0.0)) + rz @ Vector((i * w * 0.5, j * l * 0.5, 0.0))
           for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1), (0, 0))]
    return min(height_at_xy(p.x, p.y) for p in pts) - embed


def _tower(bm, height_at_xy, center, top_z, w, l, yaw, chord=0.45, bay_h=5.5):
    base_z = _footing(height_at_xy, center, w + chord, l + chord, yaw)
    if top_z - base_z >= 1.2:
        _add_vertical_truss_tower(
            bm, center[0], center[1], base_z, top_z, w, l, yaw, chord,
            max(1, math.ceil((top_z - base_z) / bay_h)),
        )


def _cylinder_between(bm, p0: Vector, p1: Vector, radius: float, segments: int = 16):
    d = p1 - p0
    if d.length < 1e-5:
        return
    mat = Matrix.Translation((p0 + p1) * 0.5) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments,
                          radius1=radius, radius2=radius, depth=d.length, matrix=mat)


def _aframe_bent(bm, height_at_xy, center_xyz, width, yaw_deg, leg_thick=0.52):
    cx, cy, top_z = center_xyz
    base_z = _footing(height_at_xy, (cx, cy), width * 1.4, 2.2, yaw_deg)
    if top_z - base_z < 1.2:
        return
    a = math.radians(yaw_deg)
    side = Vector((math.cos(a), math.sin(a), 0.0))
    p_tl = Vector((cx, cy, top_z)) - side * (width * 0.52)
    p_tr = Vector((cx, cy, top_z)) + side * (width * 0.52)
    p_bl = Vector((cx, cy, base_z)) - side * (width * 0.72)
    p_br = Vector((cx, cy, base_z)) + side * (width * 0.72)
    _add_beam_between(bm, p_bl, p_tl, leg_thick, leg_thick)
    _add_beam_between(bm, p_br, p_tr, leg_thick, leg_thick)
    _add_beam_between(bm, p_tl, p_tr, leg_thick * 1.15, leg_thick * 1.25)
    levels = max(1, int(round((top_z - base_z) / 7.0)))
    for k in range(levels):
        f0, f1 = k / levels, (k + 1) / levels
        l0, r0 = p_bl.lerp(p_tl, f0), p_br.lerp(p_tr, f0)
        l1, r1 = p_bl.lerp(p_tl, f1), p_br.lerp(p_tr, f1)
        if k > 0:
            _add_beam_between(bm, l0, r0, leg_thick * 0.65, leg_thick * 0.65)
        _add_beam_between(bm, l0, r1, leg_thick * 0.50, leg_thick * 0.50)
        _add_beam_between(bm, r0, l1, leg_thick * 0.50, leg_thick * 0.50)


def _swept_profile(bm, p0: Vector, p1: Vector, profile_uv: tuple[tuple[float, float], ...]):
    _, side, _ = _horizontal_frame(p0, p1)
    ring0 = [bm.verts.new(p0 + side * u + UP * z) for u, z in profile_uv]
    ring1 = [bm.verts.new(p1 + side * u + UP * z) for u, z in profile_uv]
    n = len(profile_uv)
    for k in range(n):
        j = (k + 1) % n
        bm.faces.new((ring0[k], ring0[j], ring1[j], ring1[k]))
    bm.faces.new(tuple(reversed(ring0)))
    bm.faces.new(ring1)


def _hooded_conveyor_gallery(bm, height_at_xy, p0_xyz, p1_xyz, *, width=5.6, height=4.2,
                             rib_spacing=4.2, supports=(0.18, 0.50, 0.82), add_walkways=True):
    p0, p1 = Vector(p0_xyz), Vector(p1_xyz)
    length = (p1 - p0).length
    _, side, yaw = _horizontal_frame(p0, p1)
    hw, hh = width * 0.5, height * 0.5
    hull_profile = (
        (-hw * 0.86, -hh * 0.62), ( hw * 0.86, -hh * 0.62),
        ( hw * 0.92, -hh * 0.08), ( hw * 0.88,  hh * 0.48),
        ( hw * 0.55,  hh * 0.96), (-hw * 0.55,  hh * 0.96),
        (-hw * 0.88,  hh * 0.48), (-hw * 0.92, -hh * 0.08),
    )
    _swept_profile(bm, p0, p1, hull_profile)
    for sign in (-1.0, 1.0):
        g_off = sign * side * (hw * 0.74) - UP * (hh * 0.84)
        _add_beam_between(bm, p0 + g_off, p1 + g_off, width * 0.13, height * 0.30)
    num_ribs = max(2, int(round(length / rib_spacing)))
    for k in range(num_ribs + 1):
        c = p0.lerp(p1, k / num_ribs)
        rib_profile = (
            (-hw * 0.94, -hh * 0.68), ( hw * 0.94, -hh * 0.68),
            ( hw * 0.99,  hh * 0.50), ( hw * 0.60,  hh * 1.04),
            (-hw * 0.60,  hh * 1.04), (-hw * 0.99,  hh * 0.50),
        )
        _swept_profile(bm, c, c + (p1 - p0).normalized() * 0.44, rib_profile)
    if add_walkways:
        for sign in (-1.0, 1.0):
            deck_off = sign * side * (hw * 1.10) - UP * (hh * 0.54)
            _add_beam_between(bm, p0 + deck_off, p1 + deck_off, width * 0.22, 0.26)
            rail_off = sign * side * (hw * 1.22) - UP * (hh * 0.54 - 1.20)
            _add_beam_between(bm, p0 + rail_off, p1 + rail_off, 0.15, 0.15)
            for k in range(0, num_ribs + 1, 2):
                c = p0.lerp(p1, k / num_ribs)
                _add_beam_between(bm, c + deck_off, c + rail_off, 0.13, 0.13)
    for frac in supports:
        pt = p0.lerp(p1, frac)
        _aframe_bent(bm, height_at_xy, (pt.x, pt.y, pt.z - hh * 0.72), width * 1.05, yaw, leg_thick=0.52)


def _open_box_truss(bm, p0_xyz, p1_xyz, width=3.6, height=3.2, bay_len=6.5, top_deck=True):
    p0, p1 = Vector(p0_xyz), Vector(p1_xyz)
    _, side, _ = _horizontal_frame(p0, p1)
    lat = side * (width * 0.46)
    vert = UP * (height * 0.46)
    offs = (lat + vert, -lat + vert, -lat - vert, lat - vert)
    chord = min(width, height) * 0.13
    for o in offs:
        _add_beam_between(bm, p0 + o, p1 + o, chord, chord)
    bays = max(1, math.ceil((p1 - p0).length / bay_len))
    for k in range(bays + 1):
        a = p0.lerp(p1, k / bays)
        for j in range(4):
            _add_beam_between(bm, a + offs[j], a + offs[(j + 1) % 4], chord * 0.72, chord * 0.72)
        if k < bays:
            b = p0.lerp(p1, (k + 1) / bays)
            for t_i, b_i in ((0, 3), (1, 2), (2, 3), (0, 1)):
                ia, ib = (t_i, b_i) if k % 2 == 0 else (b_i, t_i)
                _add_beam_between(bm, a + offs[ia], b + offs[ib], chord * 0.65, chord * 0.65)
    if top_deck:
        _add_beam_between(bm, p0 + vert * 1.02, p1 + vert * 1.02, width * 1.04, chord * 0.85)


# ---------------------------------------------------------------------------
# THE 4 WHITELISTED ZONE 2A v2 INDUSTRIAL ENTITIES (ZERO STRAY RODS!)
# ---------------------------------------------------------------------------

def _build_entity1_overhead_cable_gantry(collection, height_at_xy):
    """ENTITY #1 (4.70-7.50s): High-altitude overhead cableway gantry system spanning the haul road,
    with flanking vertical lattice anchor towers, spanning overhead main beam, TWO prominent inverted-Y
    forked suspension slings (matching user red Y-fork sketch at 6.50s — ZERO ground telephone poles!),
    and the wide heavy right-side overhead crane carriage sweeping past at 6.50s."""
    bm = bmesh.new()
    road_yaw = math.degrees(math.atan2(ROAD_EX[1], ROAD_EX[0]))

    # 1. Flanking grounded vertical lattice anchor towers on BOTH sides of the haul road
    tower_l_mid = _road_to_world(-36.0, -108.0)  # left/near flank tower
    tower_r_mid = _road_to_world( 36.0, -108.0)  # right/far flank tower
    beam_z = 84.0
    for tx, ty in (tower_l_mid, tower_r_mid):
        _tower(bm, height_at_xy, (tx, ty), beam_z + 2.0, 2.2, 2.2, road_yaw, chord=0.24, bay_h=4.5)

    # 2. Single clean high-altitude overhead gantry truss span connecting flanking towers (no bulky goal-post cage!)
    _open_box_truss(bm, (*tower_l_mid, beam_z), (*tower_r_mid, beam_z), width=2.4, height=2.2, bay_len=6.0, top_deck=True)
    # Taut overhead longitudinal suspension catenary cables anchoring the Y-slings back into the spanning gantry
    for u_rail in (-22.0, -12.0):
        a = _road_to_world(u_rail, -76.0)
        b = _road_to_world(u_rail, -108.0)
        _cylinder_between(bm, Vector((a[0], a[1], beam_z - 0.8)), Vector((b[0], b[1], beam_z - 0.8)), radius=0.26, segments=10)

    # 3. TWO PROMINENT INVERTED-Y FORKED SUSPENSION CABLE SLINGS (6.50s red Y-fork annotation!)
    y_slings = (
        (
            Vector((-20.8, -75.0, beam_z - 0.8)),
            Vector((-30.4, -66.6, 63.3)),
            Vector((-37.2, -59.5, 55.5)),
            Vector((-35.8, -68.2, 52.5)),
        ),
        (
            Vector((-16.5, -87.5, beam_z - 0.8)),
            Vector((-26.4, -75.0, 58.7)),
            Vector((-33.0, -64.5, 52.0)),
            Vector((-32.6, -75.8, 49.0)),
        ),
    )
    for p_top, p_yoke, p_leg_l, p_leg_r in y_slings:
        # Main inclined suspension cable + twin guide cables
        _cylinder_between(bm, p_top, p_yoke, radius=0.26, segments=10)
        # Heavy cylindrical/blocky steel spreader yoke at Y-junction
        _add_box(bm, tuple(p_yoke), (1.35, 1.35, 1.15), road_yaw)
        # Two diverging lower sling legs forming the unmistakable inverted-Y silhouette!
        _cylinder_between(bm, p_yoke, p_leg_l, radius=0.22, segments=10)
        _cylinder_between(bm, p_yoke, p_leg_r, radius=0.22, segments=10)
        # Grounded anchorage piers receiving the lower sling tension endpoints (planted cleanly into roadside shoulder!)
        for anchor_pt in (p_leg_l, p_leg_r):
            gz = height_at_xy(anchor_pt.x, anchor_pt.y) - 1.5
            _add_box(bm, (anchor_pt.x, anchor_pt.y, (anchor_pt.z + gz) * 0.5), (1.1, 1.1, max(1.5, anchor_pt.z - gz)), road_yaw)

    # Longitudinal roadside tension rail tying the Y-sling lower anchors together physically
    _add_beam_between(bm, Vector((-37.2, -59.5, 54.0)), Vector((-32.6, -75.8, 48.5)), 0.45, 0.55)

    # 4. Slender vertical guide mast & cable stay at center of 6.50s (connected directly to overhead gantry beam!)
    center_mast_xy = (-21.0, -88.0)
    _tower(bm, height_at_xy, center_mast_xy, beam_z, 1.45, 1.45, road_yaw, chord=0.18, bay_h=3.6)
    _cylinder_between(bm, Vector((-25.0, -104.0, beam_z - 0.5)), Vector((-39.5, -85.5, 45.0)), radius=0.26, segments=10)

    # 5. WIDE HEAVY RIGHT-SIDE OVERHEAD CRANE CARRIAGE / HOISTING HEAD sweeping past at 6.50s (u=0.68..0.96, v=0.22..0.90)
    #    Connected directly to the overhead gantry system (min_cam >= 14m!)
    g_top = Vector((-43.5, -90.0, 86.5))
    g_bot = Vector((-59.5, -97.5, 67.0))
    _open_box_truss(bm, g_top, g_bot, width=2.8, height=2.4, bay_len=4.0, top_deck=True)
    # Heavy bridge beam linking the crane girder into the overhead gantry tower
    _open_box_truss(bm, g_top, Vector((*tower_l_mid, beam_z - 0.5)), width=2.4, height=2.2, bay_len=4.5, top_deck=True)
    # Wide multi-deck industrial yellow-lit overhead trolley / hoist carriage massing
    cab_c = Vector((-51.5, -94.8, 74.2))
    _add_box(bm, tuple(cab_c), (7.6, 5.2, 4.8), -18.0)
    _add_box(bm, tuple(cab_c + UP * 3.1), (8.4, 5.8, 1.5), -18.0)
    _add_box(bm, tuple(cab_c - UP * 3.1), (6.2, 4.4, 2.2), -18.0)
    # Side bumper / light housing pods on carriage face
    for sign in (-1.0, 1.0):
        _add_box(bm, (cab_c.x + sign * 0.9, cab_c.y + sign * 2.9, cab_c.z + 0.3), (2.4, 1.2, 2.0), -18.0)
    _aframe_bent(bm, height_at_xy, (cab_c.x, cab_c.y, cab_c.z - 4.2), 4.6, -18.0, leg_thick=0.42)

    return _finish(collection, "Entity1_OverheadCableGantry_4p7_7p5s", bm, 0.36)


def _build_entity2_chevron_conveyors(collection, height_at_xy):
    """ENTITY #2 (8.00-9.80s): STRICTLY ONLY the twin wide hooded '八字' inclined conveyor galleries
    ('/' Left & '\\' Right) with grounded A-frame bents, slim head-pulley towers, and receiving hoppers.
    ZERO extra background horizontal bars, ZERO stray masts, ZERO feeder spurs!"""
    bm = bmesh.new()

    # 1. LEFT '/' WIDE HOODED INCLINED CONVEYOR GALLERY (extended cleanly past bottom-left edge at 9.08s & 9.25s!)
    left_bot = Vector((-104.0, -34.0, 60.5))
    left_apex = Vector((-84.5, -94.5, 93.0))
    _hooded_conveyor_gallery(
        bm, height_at_xy, left_bot, left_apex,
        width=5.8, height=4.3, rib_spacing=4.2, supports=(0.18, 0.50, 0.80), add_walkways=True,
    )
    # Slim industrial A-frame head-pulley tower + receiving hopper at Left '/' apex
    _aframe_bent(bm, height_at_xy, (left_apex.x, left_apex.y, left_apex.z + 1.6), 5.6, -24.0, leg_thick=0.55)
    _add_box(bm, (left_apex.x, left_apex.y, left_apex.z + 1.4), (5.2, 4.4, 2.6), -24.0)
    _add_beam_between(bm, left_apex + Vector((-1.5, 1.5, 2.4)), left_apex + Vector((0.0, 0.0, 6.0)), 0.45, 0.45)
    _add_beam_between(bm, left_apex + Vector((1.5, -1.5, 2.4)), left_apex + Vector((0.0, 0.0, 6.0)), 0.45, 0.45)
    # Signature short downward-right discharge chute to receiving hopper
    chute_end = Vector((-71.5, -104.5, 81.5))
    _hooded_conveyor_gallery(
        bm, height_at_xy, left_apex - UP * 0.4, chute_end,
        width=3.2, height=2.6, rib_spacing=3.6, supports=(0.88,), add_walkways=False,
    )
    # Grounded receiving hopper funnel at chute discharge
    _add_box(bm, (chute_end.x, chute_end.y, chute_end.z - 2.4), (4.6, 4.6, 3.2), -24.0)

    # 2. RIGHT '\' WIDE HOODED INCLINED CONVEYOR GALLERY (triangulated under C2 climb camera!)
    #    9.08s: apex (u=0.715, v=0.165) -> bottom-right (u=0.98, v=0.88), contracts cleanly through 9.25s & 9.50s!
    right_top = Vector((-103.4, -125.6, 108.0))
    right_bot = Vector((-129.0, -156.5, 71.0))
    _hooded_conveyor_gallery(
        bm, height_at_xy, right_top, right_bot,
        width=6.0, height=4.5, rib_spacing=4.4, supports=(0.14, 0.46, 0.78), add_walkways=True,
    )
    # Slim industrial A-frame head-pulley tower + top crane peak at Right '\' apex
    _aframe_bent(bm, height_at_xy, (right_top.x, right_top.y, right_top.z + 2.0), 6.2, -38.0, leg_thick=0.58)
    _add_box(bm, (right_top.x, right_top.y, right_top.z + 1.8), (5.8, 5.0, 3.0), -38.0)
    apex_peak = right_top + Vector((0.0, 0.0, 10.2))
    _add_beam_between(bm, right_top + Vector((-2.6, 2.0, 2.4)), apex_peak, 0.55, 0.55)
    _add_beam_between(bm, right_top + Vector((2.6, -2.0, 2.4)), apex_peak, 0.55, 0.55)

    return _finish(collection, "Entity2_ChevronConveyorSystem_8p0_9p8s", bm, 0.30)


def _build_entity3_heavy_crawler_rig(collection, height_at_xy):
    """ENTITY #3 (9.50-10.60s): Heavy foreground crawler transfer/mining machine filling 9.60s & 10.20s
    with authentic thick industrial mass: heavy tracked crawler chassis + multi-deck armored machinery house
    + broad thick snow-topped inclined main boom (u=0.55,v=0.10 -> u=1.00,v=0.86) + left horizontal truss arm.
    Leaves 10.20s bottom-left 100% open & clean!"""
    bm = bmesh.new()
    cx, cy, base_z = -173.4, -95.2, BENCH3_Z
    yaw = -24.0
    rz = Matrix.Rotation(math.radians(yaw), 3, "Z")

    def wpt(lx, ly, lz):
        p = Vector((cx, cy, base_z)) + rz @ Vector((lx, ly, lz))
        return (p.x, p.y, p.z)

    # 1. Oversized twin heavy crawler track units seated flush on BENCH3_Z = 98.0m
    for sx in (-10.5, 10.5):
        _add_box(bm, wpt(sx, 0.0, 3.2), (7.6, 26.0, 6.4), yaw)
        _add_box(bm, wpt(sx, 0.0, 7.2), (8.4, 24.0, 2.0), yaw)
    # Heavy lower carbody & slewing ring pedestal
    _add_box(bm, wpt(0.0, 0.0, 8.8), (24.0, 22.0, 4.6), yaw)
    _add_cyl_z(bm, (cx, cy), base_z + 10.5, base_z + 15.0, 9.2, 24)

    # 2. MASSIVE DARK ARMORED MULTI-DECK MACHINERY HOUSE (gives 9.60s & 10.20s its looming heavy mass!)
    _add_box(bm, wpt(0.0, 0.0, 21.5), (27.0, 29.0, 14.0), yaw)
    # Stepped upper control deck, side engine cowlings, rear counterweight hull & roof machinery pods
    _add_box(bm, wpt(0.0, -3.5, 31.5), (21.5, 21.0, 8.5), yaw)
    _add_box(bm, wpt(-12.5, 2.0, 20.0), (5.5, 18.0, 10.0), yaw)
    _add_box(bm, wpt(12.5, -2.0, 20.0), (5.5, 20.0, 11.0), yaw)
    _add_box(bm, wpt(0.0, -14.0, 22.5), (22.0, 8.5, 12.0), yaw)
    _add_cyl_z(bm, wpt(6.0, -6.0, 0.0)[:2], base_z + 34.0, base_z + 43.0, 2.4, 16)
    _add_cyl_z(bm, wpt(-6.0, -6.0, 0.0)[:2], base_z + 34.0, base_z + 41.5, 2.0, 16)

    # Sturdy A-frame gantry mast mounted directly on the crawler roof (supports main boom pivot)
    m_top = Vector(wpt(2.0, -2.0, 46.5))
    for lx, ly in ((-8.0, -8.0), (8.0, -8.0), (-8.0, 6.0), (8.0, 6.0)):
        _add_beam_between(bm, Vector(wpt(lx, ly, 34.0)), m_top, 1.35, 1.35)
    _add_box(bm, tuple(m_top), (10.5, 7.0, 3.8), yaw)

    # 3. BROAD THICK SNOW-TOPPED INCLINED MAIN BOOM sweeping steeply to bottom-right of 10.20s!
    boom_top = Vector((-166.0, -98.0, 143.5))
    boom_bot = Vector((-238.0, -112.0, 108.5))
    _open_box_truss(bm, boom_top, boom_bot, width=6.2, height=5.0, bay_len=6.0, top_deck=True)
    # Thick armored solid upper snow-capped box girder giving the bold broad bright diagonal bar in 10.20s!
    _add_beam_between(bm, boom_top + UP * 3.2, boom_bot + UP * 3.2, 7.2, 2.6)
    _add_beam_between(bm, boom_top + UP * 1.4, boom_bot + UP * 1.4, 6.4, 1.6)
    # Link boom pivot structurally into crawler roof A-frame
    _add_beam_between(bm, m_top, boom_top, 2.2, 2.2)

    # 4. LEFT HORIZONTAL TRUSS DISCHARGE ARM extending left across (u=0.00..0.46, v=0.38..0.54) in 10.20s!
    arm_root = Vector(wpt(-10.0, 8.0, 21.0))
    arm_tip = Vector((-141.2, -4.3, 120.0))
    _open_box_truss(bm, arm_root, arm_tip, width=5.2, height=4.4, bay_len=7.0, top_deck=True)
    _aframe_bent(bm, height_at_xy, tuple(arm_root.lerp(arm_tip, 0.55) - UP * 2.2), 5.6, yaw, leg_thick=0.52)

    return _finish(collection, "Entity3_HeavyCrawlerRig_9p5_10p6s", bm, 0.28)


def _build_entity4_pit_heavy_drum_machine(collection, height_at_xy):
    """ENTITY #4 (10.60-11.50s): Pit-floor upper-right heavy twin-drum / rotary crusher mining machine
    on the Z=132.0m open snowy pit floor terrace.
    Replaces flat gray shoeboxes with sculpted twin giant rotary drums, chamfered armored shrouds,
    left vertical hoist lattice column, and clean horizontal left truss arm (ZERO long backward cables!)."""
    bm = bmesh.new()
    floor_z = PIT4_Z
    yaw = -24.0
    rz = Matrix.Rotation(math.radians(yaw), 3, "Z")

    # 1. Left tall vertical lattice hoist / derrick column at (-257.4, -72.6), Z=132 -> 228m (exits top of 11.00s)
    mast_x, mast_y = -257.4, -72.6
    _tower(bm, height_at_xy, (mast_x, mast_y), floor_z + 96.0, 11.2, 11.2, yaw, chord=0.95, bay_h=7.2)
    _add_box(bm, (mast_x, mast_y, floor_z + 6.5), (16.0, 16.0, 13.0), yaw)
    _add_box(bm, (mast_x, mast_y, floor_z + 36.0), (14.0, 14.0, 7.2), yaw)
    _add_box(bm, (mast_x, mast_y, floor_z + 72.0), (13.2, 13.2, 6.0), yaw)

    # 2. Heavy crawler undercarriage + stepped armored main chassis deck uniting hoist tower & twin drums
    for ox, oy in ((-263.0, -94.0), (-275.0, -116.0)):
        _add_box(bm, (ox, oy, floor_z + 3.4), (11.2, 28.0, 6.8), yaw)
        _add_box(bm, (ox, oy, floor_z + 7.8), (12.6, 26.0, 2.4), yaw)
    _add_box(bm, (-267.0, -100.0, floor_z + 13.0), (26.0, 48.0, 10.0), yaw)

    # 3. SCULPTED TWIN-DRUM / DUAL-ROLLER HEAVY CRUSHER BODY (replaces flat shoeboxes! Capped at Z~186m => v~0.21!)
    #    Two giant ribbed rotary drums / armored cylindrical housings mounted side-by-side inside heavy steel yokes!
    drum_axle = (rz @ Vector((1.0, 0.0, 0.0))).normalized()
    for dcx, dcy, drum_r, drum_len, drum_z in (
        (-263.5, -93.0, 11.5, 16.0, floor_z + 32.0),
        (-273.5, -112.0, 10.8, 15.0, floor_z + 30.5),
    ):
        c = Vector((dcx, dcy, drum_z))
        # Main heavy cylindrical crusher drum / wheel housing
        _cylinder_between(bm, c - drum_axle * (drum_len * 0.5), c + drum_axle * (drum_len * 0.5), drum_r, segments=28)
        # Heavy circumferential stiffening ribs / cutting-tooth rings around the drum
        for rib_off in (-0.42, -0.21, 0.0, 0.21, 0.42):
            p_rib = c + drum_axle * (rib_off * drum_len)
            _cylinder_between(bm, p_rib - drum_axle * 0.55, p_rib + drum_axle * 0.55, drum_r + 1.45, segments=28)
        # Central protruding steel drive axle hub
        _cylinder_between(bm, c - drum_axle * (drum_len * 0.68), c + drum_axle * (drum_len * 0.68), drum_r * 0.36, segments=18)
        # Heavy chamfered vertical armored side-frame yokes cradling the drum down to chassis deck
        for sign in (-1.0, 1.0):
            yoke_c = c + drum_axle * (sign * drum_len * 0.54)
            _add_box(bm, (yoke_c.x, yoke_c.y, floor_z + 27.0), (2.8, drum_r * 1.75, 22.0), yaw)
        # Upper stepped mechanical shroud / drive turret crown on top of drum (organic industrial profile!)
        _add_box(bm, (dcx, dcy, drum_z + drum_r + 3.2), (drum_len * 0.78, 11.5, 6.4), yaw)
        _add_cyl_z(bm, (dcx + 2.2, dcy - 1.8), drum_z + drum_r + 5.5, drum_z + drum_r + 14.5, 2.3, 16)
        _add_cyl_z(bm, (dcx - 2.6, dcy + 2.0), drum_z + drum_r + 5.5, drum_z + drum_r + 12.0, 1.8, 16)

    # Heavy horizontal steel bridge tying hoist tower to twin-drum crusher body
    _open_box_truss(bm, (mast_x, mast_y, floor_z + 44.0), (-273.5, -112.0, floor_z + 42.0),
                    width=8.0, height=5.8, bay_len=7.0, top_deck=True)

    # 4. CLEAN HORIZONTAL LEFT TRUSS CONVEYOR BOOM (Z=147 -> 144m, >=11m below 10.07s camera!)
    #    Supported ONLY by grounded vertical A-frame bent & compact underside knee-brace —
    #    ZERO long high-altitude backward stay cables that could leak into 10.20s!
    arm_root = Vector((mast_x, mast_y, floor_z + 15.5))
    arm_tip = Vector((-212.0, 35.0, floor_z + 12.5))
    _open_box_truss(bm, arm_root, arm_tip, width=6.0, height=4.4, bay_len=8.0, top_deck=True)
    _add_beam_between(bm, Vector((mast_x, mast_y, floor_z + 7.5)), arm_root.lerp(arm_tip, 0.22) - UP * 2.0, 1.1, 1.1)
    for frac in (0.48, 0.85):
        pt = arm_root.lerp(arm_tip, frac)
        _aframe_bent(bm, height_at_xy, (pt.x, pt.y, pt.z - 2.3), 6.2, yaw, leg_thick=0.55)

    return _finish(collection, "Entity4_PitHeavyDrumMachine_10p6_11p5s", bm, 0.30)


def build_zone2a_v2_whitelisted_entities(collection: bpy.types.Collection, height_at_xy) -> list[bpy.types.Object]:
    """Build STRICTLY the 4 whitelisted Zone 2A v2 industrial entities (zero extra clutter!)."""
    e1 = _build_entity1_overhead_cable_gantry(collection, height_at_xy)
    e2 = _build_entity2_chevron_conveyors(collection, height_at_xy)
    e3 = _build_entity3_heavy_crawler_rig(collection, height_at_xy)
    e4 = _build_entity4_pit_heavy_drum_machine(collection, height_at_xy)
    return [e1, e2, e3, e4]
