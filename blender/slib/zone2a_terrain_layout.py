"""Zone 2A (0.00-11.50s) continuous terrain and film-matched industrial structures in Blender Z-Up metres.

Iteration 2 polish:
- Crisp snow-draped mining bench terraces & rocky escarpments on upper-left/far walls (100% sky-closing)
- Granular rocky dark slag dike (7.50-9.50s) & foreground diagonal slag band (11.00s) with distinct tonal contrast
- Slim industrial A-frame transfer heads on Left '/' and Right '\\' wide hooded chevron conveyors (no bulky box sheds)
- Refined 6.50s slender inclined stays & properly proportioned right heavy gantry
- Refined 10.20s steep diagonal snow-capped boom & 11.00s heavy machine (twin body capped at v~0.22, derrick mast rising past top)
- All >11.50s legacy v2 clutter completely omitted; all 12 trucks GPU-instanced from HeroHaulTruck_CN171_v3.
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
PIT_FLOOR_Z = 41.0


@dataclass(frozen=True)
class Zone2ATruckSpec:
    name: str
    x: float
    y: float
    z: float
    yaw_deg: float
    speed_mps: float = 0.0
    ref_frame_i: int = 545


# Mid-ground horizontal work-bench trucks (8.50s / 9.08s / 9.25s) + 11.00s bottom-right pit-floor truck.
# ALL use true Blender GPU mesh-datablock instancing of HeroHaulTruck_CN171_v3 (0 extra unique meshes).
ZONE2A_TRUCKS = (
    # 9.08s mid-left truck clearly visible on flat Z=45 bench just right/behind left '/' conveyor
    Zone2ATruckSpec("Zone2A_Truck_BenchL1_9s", -64.0, -96.5, ROAD_Z_WORLD, -18.0, 7.5, 545),
    # 9.08s center-right truck prominently on flat snowy bench between '/' and '\' conveyors
    Zone2ATruckSpec("Zone2A_Truck_BenchR1_9s", -76.5, -135.5, ROAD_Z_WORLD, 162.0, 7.0, 545),
    # 9.08s further-right bench truck
    Zone2ATruckSpec("Zone2A_Truck_BenchR2_9s", -88.0, -152.0, ROAD_Z_WORLD, -18.0, 6.0, 545),
    # 8.50s right-side flat bench truck
    Zone2ATruckSpec("Zone2A_Truck_Bench8p5_R1", -68.0, -147.0, ROAD_Z_WORLD, -18.0, 8.5, 510),
    # 8.50s foreground-right flat bench truck
    Zone2ATruckSpec("Zone2A_Truck_Bench8p5_R2", -84.5, -154.0, ROAD_Z_WORLD, 162.0, 7.5, 510),
    # 9.08s foreground-center/right haul truck on lower work lane in front of bench
    Zone2ATruckSpec("Zone2A_Truck_FgLane_9s", -104.0, -124.0, ROAD_Z_WORLD, -20.0, 3.5, 545),
    # 11.00s bottom-right open snow pit floor haul truck (u=0.85, v=0.90)
    Zone2ATruckSpec("Zone2A_Truck_PitFloor_11s", -326.2, -92.2, PIT_FLOOR_Z, -26.0, 6.0, 660),
)

# Continuous elongated diagonal dark slag dike (7.50s - 9.50s foreground ridge, NOT isolated round bumps!)
# Slightly lower taper on far-right end so the flat snowy multi-lane bench reads wide & open behind it.
SLAG_DIKE_SPINE = (
    (-80.0, -22.0, 14.5, 16.5),
    (-88.0, -48.0, 15.8, 17.5),
    (-93.0, -72.0, 16.2, 17.5),
    (-98.0, -94.0, 14.5, 16.5),
    (-114.0, -118.0, 11.8, 16.0),
    (-130.0, -142.0, 10.2, 16.0),
    (-150.0, -168.0, 8.8, 16.5),
)

# 11.00s foreground diagonal dark slag apron band (bottom-left u=0.00..0.48, v=0.62..1.00)
PIT_SLAG_BAND_SPINE = (
    (-244.0, 56.0, 8.2, 24.0),
    (-266.0, 24.0, 7.8, 22.0),
    (-278.0, -16.0, 6.8, 20.0),
    (-290.0, -46.0, 4.8, 17.0),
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


def _soft_quarry_benches(relief: np.ndarray, step: float = 10.5, strength: float = 0.68) -> np.ndarray:
    """Natural snow-draped open-pit mining benches: broad snowy treads + crisp sloping risers."""
    pos = np.maximum(relief, 0.0)
    u = pos / step
    base = np.floor(u)
    frac = u - base
    terraced = (base + smoothstep(0.60, 0.96, frac)) * step
    return pos * (1.0 - strength) + terraced * strength


def _natural_ridge_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    u1 = 0.009 * x + 0.012 * y
    u2 = -0.015 * x + 0.0095 * y
    u3 = 0.032 * x + 0.025 * y
    w = 0.45 * np.sin(u1 * 0.7 - u2 * 0.6)
    r1 = 1.0 - np.abs(np.sin(u1 + w))
    r2 = 1.0 - np.abs(np.sin(u2 + 0.65 * r1))
    r3 = 0.5 + 0.5 * np.sin(u3 + 0.5 * r2)
    return 0.54 * (r1 ** 1.4) + 0.30 * (r2 ** 1.3) + 0.16 * r3


def _granular_slag_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """High-frequency rocky/granular slag-pile micro-displacement & furrow ridges."""
    f1 = 1.0 - np.abs(np.sin(0.085 * x + 0.062 * y + 0.6 * np.sin(0.035 * x - 0.048 * y)))
    f2 = 1.0 - np.abs(np.sin(-0.135 * x + 0.115 * y + 0.5 * f1))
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


def evaluate_zone2a_terrain(x: np.ndarray, y: np.ndarray):
    """Evaluate continuous Zone 2A terrain elevation Z (m) and slag-mask weight [0,1]."""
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

    # 1. Base elevation: 45.0m Stage 1 + 8.5-9.5s work bench -> smooth descent to 41.0m pit floor for 10.0-11.5s
    pit_descent = smoothstep(145.0, 265.0, s)
    z = ROAD_Z_WORLD - (ROAD_Z_WORLD - PIT_FLOOR_Z) * pit_descent

    # Gentle organic snow undulations across 10.0-11.5s open pit floor (never a sterile flat glass board!)
    pit_floor_relief = pit_descent * (1.0 - smoothstep(115.0, 240.0, np.abs(n + 35.0))) * (1.8 * (geo - 0.5))
    z += pit_floor_relief

    # 2. Continuous terraced snowy pit walls (100% sky-closing across 0.00-11.50s, natural mining bench striations!)
    wall_behind_road = 126.0 * smoothstep(36.0, 265.0, ur) * (1.0 - smoothstep(420.0, 720.0, s))
    wall_stage1_back = 86.0 * smoothstep(118.0, 315.0, vr) * (1.0 - smoothstep(260.0, 560.0, s))
    wall_stage1_left = 46.0 * smoothstep(-38.0, -155.0, ur) * smoothstep(-50.0, 60.0, vr)
    # Upper-left & far snow wall rising smoothly behind 6.50-11.50s
    wall_upper_left = (135.0 * smoothstep(35.0, 295.0, n) + 70.0 * smoothstep(210.0, 500.0, n)) * smoothstep(-280.0, -40.0, s)
    wall_far_back = 142.0 * smoothstep(-20.0, -330.0, s)
    # 10.50-11.50s surrounding gentle snow ridges on right/far rim of pit
    wall_pit_right_rim = 112.0 * smoothstep(-140.0, -410.0, n) * smoothstep(180.0, 420.0, s)
    outer_snow_rim = np.maximum(smoothstep(380.0, 950.0, np.abs(n)), smoothstep(-220.0, -600.0, s)) * (180.0 + 105.0 * geo)

    rim_raw = np.maximum.reduce((
        wall_behind_road,
        wall_stage1_back,
        wall_stage1_left,
        wall_upper_left,
        wall_far_back,
        wall_pit_right_rim,
    )) * (0.88 + 0.24 * geo)
    z += _soft_quarry_benches(rim_raw, step=10.5, strength=0.68) + outer_snow_rim

    # 3. Foreground elongated diagonal dark slag dike (7.50-9.50s) with crisp rocky crest & granular relief!
    d_dike, h_dike, w_dike, along_dike = _polyline_distance_and_params(x, y, SLAG_DIKE_SPINE)
    # Crisp angular trapezoidal slag-berm cross-section (sharp talus slope + rugged crest, NOT a smooth pillow!)
    dike_core = np.clip(1.0 - np.maximum(0.0, d_dike - 0.18 * w_dike) / (1.35 * w_dike), 0.0, 1.0)
    dike_profile = (smoothstep(0.0, 1.0, dike_core)) ** 0.92
    end_taper = smoothstep(-24.0, 16.0, along_dike)
    dike_elev = h_dike * dike_profile * end_taper * (0.84 + 0.26 * slag_tex) + 1.65 * dike_profile * (slag_tex - 0.5)
    z += dike_elev
    slag_mask = np.clip(dike_profile * 1.45, 0.0, 1.0)

    # 4. 11.00s foreground diagonal dark slag slope band (bottom-left to mid-left of 11.00s)
    d_band, h_band, w_band, _ = _polyline_distance_and_params(x, y, PIT_SLAG_BAND_SPINE)
    band_core = np.clip(1.0 - np.maximum(0.0, d_band - 0.18 * w_band) / (1.42 * w_band), 0.0, 1.0)
    band_profile = smoothstep(0.0, 1.0, band_core)
    band_elev = h_band * band_profile * (0.82 + 0.30 * slag_tex) + 1.35 * band_profile * (slag_tex - 0.5)
    z += band_elev
    slag_mask = np.maximum(slag_mask, np.clip(band_profile * 1.45, 0.0, 1.0))

    # 5. Open flat horizontal multi-lane work bench (Z = 45.0m) behind the slag dike!
    bench_u = (1.0 - smootherstep(74.0, 86.0, -ur)) * (1.0 - smootherstep(-24.0, -14.0, ur))
    bench_v = (1.0 - smootherstep(208.0, 230.0, -vr)) * (1.0 - smootherstep(-80.0, -55.0, vr))
    bench_mask = np.clip(bench_u * bench_v, 0.0, 1.0) * (1.0 - smoothstep(0.20, 0.58, slag_mask))
    z = z + (ROAD_Z_WORLD - z) * bench_mask

    # Level pads under every Zone 2A GPU-instanced truck
    for spec in ZONE2A_TRUCKS:
        z = _flat_pad(z, x, y, spec.x, spec.y, 11.0, 26.0, spec.z, 9.0, spec.yaw_deg)
        a = math.radians(spec.yaw_deg)
        dx, dy = x - spec.x, y - spec.y
        u_l = math.cos(a) * dx + math.sin(a) * dy
        v_l = -math.sin(a) * dx + math.cos(a) * dy
        over = np.maximum(np.abs(u_l) - 9.5, np.abs(v_l) - 21.0)
        slag_mask *= smoothstep(0.0, 7.5, over)

    # Flat pad under 11.00s heavy industrial machine at Z = PIT_FLOOR_Z
    z = _flat_pad(z, x, y, -258.0, -96.0, 34.0, 42.0, PIT_FLOOR_Z, 16.0, -24.0)

    # 6. HARD STAGE 1 FLAT HAUL ROAD CORRIDOR LOCK (exact Z = 45.0000m across ALL 5 Stage 1 trucks!)
    road_u = (1.0 - smootherstep(27.0, 44.0, -ur)) * (1.0 - smootherstep(31.0, 48.0, ur))
    road_v = (1.0 - smootherstep(195.0, 225.0, -vr)) * (1.0 - smootherstep(105.0, 138.0, vr))
    road_lock = np.clip(road_u * road_v, 0.0, 1.0)
    z = z + (ROAD_Z_WORLD - z) * road_lock
    slag_mask *= (1.0 - road_lock)

    return z, slag_mask


def build_zone2a_grid_axes() -> tuple[np.ndarray, np.ndarray]:
    """High-resolution single connected quad grid covering 0.00-11.50s (<=1.75m in active Zone 2A corridor)."""
    def axis(segs):
        parts = [np.linspace(a, b, math.ceil((b - a) / step), endpoint=False) for a, b, step in segs]
        return np.concatenate((*parts, [segs[-1][1]]))

    s = axis((
        (-620.0, -240.0, 11.0),
        (-240.0, 480.0, 1.75),
        (480.0, 860.0, 4.8),
        (860.0, 1350.0, 13.0),
    ))
    n = axis((
        (-1050.0, -450.0, 11.0),
        (-450.0, -260.0, 4.2),
        (-260.0, 220.0, 1.75),
        (220.0, 480.0, 4.2),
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
    """High-clarity tonal differentiation:
    - Bright snowy benches & pit floors (0.80-0.88)
    - Crisp dark rocky bench risers on upper-left/far quarry walls (0.38-0.55)
    - Deep dark granular rocky ore/slag dike & foreground slag band (0.14-0.25)
    - Subtle haul road wheel ruts
    """
    dz_ds, dz_dn = np.gradient(z, s, n)
    steep = np.hypot(dz_ds, dz_dn)
    geo = _natural_ridge_noise(x, y)
    slag_tex = _granular_slag_noise(x, y)

    # Crisp dark exposed rock faces on steep bench risers vs snow-bright flat treads
    riser_dark = smoothstep(0.18, 0.95, steep)
    tone = (0.85 - 0.36 * riser_dark) * (0.93 + 0.11 * geo)

    # Deep rocky ore/slag contrast on slag dike & 11.00s slag band
    slag_tone = 0.13 + 0.14 * slag_tex
    tone = tone * (1.0 - 0.85 * slag_mask) + slag_tone * (0.85 * slag_mask)

    # Subtle haul-road tire ruts on Stage 1 road & 8.5-9.5s work bench
    u = (x - ROAD_ORIGIN[0]) * ROAD_EX[0] + (y - ROAD_ORIGIN[1]) * ROAD_EX[1]
    v = (x - ROAD_ORIGIN[0]) * ROAD_EY[0] + (y - ROAD_ORIGIN[1]) * ROAD_EY[1]
    ruts = np.full(z.shape, np.inf)
    for lane in (-62.0, -48.0, -15.5, 0.0, 17.0):
        for side in (-3.8, 3.8):
            r = np.abs(u - lane - side - 0.35 * np.sin(v * 0.025))
            np.minimum(ruts, r, out=ruts)
    rut_mask = (1.0 - smoothstep(0.15, 2.2, ruts)) * smoothstep(-200.0, -165.0, v) * (1.0 - smoothstep(85.0, 120.0, v))
    tone -= 0.09 * rut_mask * (1.0 - slag_mask)
    return np.clip(tone, 0.10, 0.92)


def build_zone2a_terrain_mesh(collection: bpy.types.Collection, cam_xyz=None):
    s, n = build_zone2a_grid_axes()
    ns, nn = len(s), len(n)
    ss, nn_grid = np.meshgrid(s, n, indexing="ij")
    x = PIT_ORIGIN[0] + ss * PIT_ES[0] + nn_grid * PIT_EN[0]
    y = PIT_ORIGIN[1] + ss * PIT_ES[1] + nn_grid * PIT_EN[1]
    z, slag_mask = evaluate_zone2a_terrain(x, y)
    _trim_airborne_terrain(x, y, z, s, n, cam_xyz)

    verts = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float32)
    idx = np.arange(ns * nn, dtype=np.int32).reshape(ns, nn)
    quads = np.column_stack((
        idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(),
        idx[1:, 1:].ravel(), idx[1:, :-1].ravel(),
    ))
    name = "Haul_Zone2A_UnifiedTerrain"
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(4 * len(quads))
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(quads) * 4, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(quads), 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=bool))
    mesh.materials.append(make_material("Mat_Zone2A_SnowTerrain", (0.78, 0.78, 0.78, 1.0)))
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
        "active_zone2a_max_ds_m": float(np.diff(s)[(s[:-1] >= -240) & (s[1:] <= 480)].max()),
        "active_zone2a_max_dn_m": float(np.diff(n)[(n[:-1] >= -260) & (n[1:] <= 220)].max()),
        "single_connected_sheet": connected,
    }


# ---------------------------------------------------------------------------
# Film-matched Zone 2A Structural Building Blocks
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


def _footing(height_at_xy, center, w, l, yaw=0.0, embed=2.0):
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


def _aframe_bent(bm, height_at_xy, center_xyz, width, yaw_deg, leg_thick=0.52):
    """Slim industrial paired steel H/A-frame trestle bent (replaces chunky box cages!)."""
    cx, cy, top_z = center_xyz
    base_z = _footing(height_at_xy, (cx, cy), width * 1.4, 2.2, yaw_deg)
    if top_z - base_z < 1.2:
        return
    a = math.radians(yaw_deg)
    side = Vector((math.cos(a), math.sin(a), 0.0))
    hw_top = width * 0.52
    hw_bot = width * 0.72
    p_tl = Vector((cx, cy, top_z)) - side * hw_top
    p_tr = Vector((cx, cy, top_z)) + side * hw_top
    p_bl = Vector((cx, cy, base_z)) - side * hw_bot
    p_br = Vector((cx, cy, base_z)) + side * hw_bot
    _add_beam_between(bm, p_bl, p_tl, leg_thick, leg_thick)
    _add_beam_between(bm, p_br, p_tr, leg_thick, leg_thick)
    _add_beam_between(bm, p_tl, p_tr, leg_thick * 1.15, leg_thick * 1.25)
    # Cross-bracing levels every ~7m
    levels = max(1, int(round((top_z - base_z) / 7.0)))
    for k in range(levels):
        f0 = k / levels
        f1 = (k + 1) / levels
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


def _hooded_conveyor_gallery(
    bm, height_at_xy, p0_xyz, p1_xyz, *,
    width=5.4, height=4.2, rib_spacing=4.2, supports=(0.18, 0.50, 0.82),
    add_walkways=True,
):
    """Wide enclosed/hooded industrial conveyor gallery with ribbed wind-hood canopy,
    box-girder under-chassis, bilateral walkways, and slim paired steel A-frame trestle bents."""
    p0, p1 = Vector(p0_xyz), Vector(p1_xyz)
    length = (p1 - p0).length
    _, side, yaw = _horizontal_frame(p0, p1)
    hw = width * 0.5
    hh = height * 0.5

    # 1. Enclosed chamfered wind-hood canopy & gallery trough
    hull_profile = (
        (-hw * 0.86, -hh * 0.62),
        ( hw * 0.86, -hh * 0.62),
        ( hw * 0.92, -hh * 0.08),
        ( hw * 0.88,  hh * 0.48),
        ( hw * 0.55,  hh * 0.96),
        (-hw * 0.55,  hh * 0.96),
        (-hw * 0.88,  hh * 0.48),
        (-hw * 0.92, -hh * 0.08),
    )
    _swept_profile(bm, p0, p1, hull_profile)

    # 2. Deep twin steel under-chassis girders
    for sign in (-1.0, 1.0):
        g_off = sign * side * (hw * 0.74) - UP * (hh * 0.84)
        _add_beam_between(bm, p0 + g_off, p1 + g_off, width * 0.13, height * 0.30)

    # 3. External stiffening canopy ribs
    num_ribs = max(2, int(round(length / rib_spacing)))
    for k in range(num_ribs + 1):
        c = p0.lerp(p1, k / num_ribs)
        rib_profile = (
            (-hw * 0.94, -hh * 0.68),
            ( hw * 0.94, -hh * 0.68),
            ( hw * 0.99,  hh * 0.50),
            ( hw * 0.60,  hh * 1.04),
            (-hw * 0.60,  hh * 1.04),
            (-hw * 0.99,  hh * 0.50),
        )
        _swept_profile(bm, c, c + (p1 - p0).normalized() * 0.44, rib_profile)

    # 4. Bilateral maintenance walkways & safety rails
    if add_walkways:
        for sign in (-1.0, 1.0):
            deck_off = sign * side * (hw * 1.10) - UP * (hh * 0.54)
            _add_beam_between(bm, p0 + deck_off, p1 + deck_off, width * 0.22, 0.26)
            rail_off = sign * side * (hw * 1.22) - UP * (hh * 0.54 - 1.20)
            _add_beam_between(bm, p0 + rail_off, p1 + rail_off, 0.15, 0.15)
            for k in range(0, num_ribs + 1, 2):
                c = p0.lerp(p1, k / num_ribs)
                _add_beam_between(bm, c + deck_off, c + rail_off, 0.13, 0.13)

    # 5. Slim paired A-frame steel trestle bents (clean industrial look, zero bulky cages!)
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
# Zone 2A Core Structure Groups
# ---------------------------------------------------------------------------

def _build_stage1_and_early_sweep_gantry(collection, height_at_xy):
    """5.50-7.50s foreground slender inclined stays, lattice masts, right heavy gantry, and 7.50s ramp."""
    road_yaw = math.degrees(math.atan2(ROAD_EX[1], ROAD_EX[0]))

    masts = bmesh.new()
    for u, v, w, h in (
        (-7.6, 14.5, 0.90, 15.0),
        (-21.5, 22.0, 1.60, 18.0),
        (-21.5, 58.0, 1.80, 21.0),
        (24.0, 28.0, 1.80, 20.0),
    ):
        _tower(masts, height_at_xy, _road_to_world(u, v), ROAD_Z_WORLD + h, w, w, road_yaw, chord=0.18, bay_h=3.0)

    sweep = bmesh.new()
    # Slender industrial inclined stay-beams matching 6.00s & 6.50s diagonal lines (strictly >=8m clear of camera!)
    for p0, p1, bw, bh in (
        # Left stay #1 (u=0.00,v=0.96 -> u=0.22,v=0.00 at 6.50s)
        ((-39.0, -54.0, 44.0), (-26.5, -62.0, 88.0), 0.58, 0.66),
        ((-39.0, -54.0, 44.0), (-32.5, -58.5, 74.0), 0.34, 0.34),
        # Mid-left stay #2 (u=0.18,v=1.00 -> u=0.38,v=0.00 at 6.50s)
        ((-26.0, -64.0, 44.0), (-16.5, -78.0, 90.0), 0.62, 0.70),
        # Center stay #3 (u=0.44,v=1.00 -> u=0.61,v=0.00 at 6.50s)
        ((-39.5, -85.5, 44.0), (-30.0, -101.0, 92.0), 0.65, 0.74),
    ):
        _add_beam_between(sweep, Vector(p0), Vector(p1), bw, bh)

    # Tall lattice masts framing 6.00s - 7.50s
    for x, y, w, top_z in (
        (-28.0, -58.0, 1.35, 86.0),
        (-21.0, -88.0, 1.45, 92.0),
        (-60.0, -62.0, 1.55, 96.0),
    ):
        _tower(sweep, height_at_xy, (x, y), top_z, w, w, road_yaw, chord=0.20, bay_h=3.6)

    # 6.50s RIGHT-SIDE FOREGROUND HEAVY GANTRY / CRANE STRUCTURE (proportioned to film u=0.70..0.94, v=0.26..0.88!)
    g_top = Vector((-44.0, -88.5, 84.5))
    g_bot = Vector((-59.0, -96.5, 67.0))
    _open_box_truss(sweep, g_top, g_bot, width=2.2, height=2.0, bay_len=4.0, top_deck=True)
    # Compact armored crane/gantry cab house sweeping past right foreground at 6.50s
    _add_box(sweep, (-51.5, -94.0, 74.5), (4.6, 3.8, 4.2), -18.0)
    _add_box(sweep, (-52.0, -94.2, 77.2), (5.2, 4.2, 1.1), -18.0)
    _aframe_bent(sweep, height_at_xy, (-52.0, -94.0, 72.2), 3.8, -18.0, leg_thick=0.38)

    # 7.50s foreground inclined hooded ramp (u=0.50,v=0.52 -> u=0.69,v=1.00) + upper-right diagonal truss boom
    _hooded_conveyor_gallery(
        sweep, height_at_xy,
        (-87.0, -96.5, 66.5), (-58.0, -94.0, 65.0),
        width=4.0, height=3.1, rib_spacing=4.0, supports=(0.18, 0.55, 0.88), add_walkways=True,
    )
    _open_box_truss(sweep, (-81.5, -96.8, 86.2), (-93.5, -98.5, 81.5), width=2.2, height=1.9, bay_len=3.6, top_deck=True)

    return (
        _finish(collection, "Zone2A_RoadLatticeMasts_0_6s", masts, 0.37),
        _finish(collection, "Zone2A_FgSweepGantryAndStays_5p5_7p5s", sweep, 0.35),
    )


def _build_chevron_conveyors(collection, height_at_xy):
    """8.50-9.50s iconic '八字' (Chevron) wide hooded/covered inclined conveyor galleries (/ left & \\ right)
    with crisp slim industrial A-frame pulley heads (NO bulky boxy sheds!) + rear horizontal transfer boom."""
    bm = bmesh.new()

    # 1. LEFT '/' WIDE HOODED INCLINED CONVEYOR GALLERY (9.08s: u=0.17,v=1.00 -> u=0.415,v=0.370)
    left_bot = Vector((-116.5, -44.5, 48.0))
    left_apex = Vector((-101.9, -89.2, 74.0))
    _hooded_conveyor_gallery(
        bm, height_at_xy, left_bot, left_apex,
        width=5.4, height=4.1, rib_spacing=4.0, supports=(0.18, 0.48, 0.78), add_walkways=True,
    )
    # Slim crisp industrial A-frame head-pulley tower at Left '/' apex (replaces chunky box shed!)
    _aframe_bent(bm, height_at_xy, (left_apex.x, left_apex.y, left_apex.z + 1.8), 5.6, -24.0, leg_thick=0.55)
    # Compact sloped steel head-pulley hood & tension sheave frame
    _add_box(bm, (left_apex.x, left_apex.y, left_apex.z + 1.4), (5.2, 4.4, 2.6), -24.0)
    _add_beam_between(bm, left_apex + Vector((-1.5, 1.5, 2.5)), left_apex + Vector((0.0, 0.0, 6.2)), 0.45, 0.45)
    _add_beam_between(bm, left_apex + Vector((1.5, -1.5, 2.5)), left_apex + Vector((0.0, 0.0, 6.2)), 0.45, 0.45)
    # Signature short downward-right discharge chute from apex to (u=0.46, v=0.49)
    chute_end = Vector((-96.2, -104.5, 62.5))
    _hooded_conveyor_gallery(
        bm, height_at_xy, left_apex - UP * 0.4, chute_end,
        width=3.2, height=2.6, rib_spacing=3.4, supports=(0.88,), add_walkways=False,
    )

    # 2. RIGHT '\' WIDE HOODED INCLINED CONVEYOR GALLERY (9.08s: u=0.715,v=0.165 -> u=0.98,v=0.86)
    right_top = Vector((-107.0, -123.5, 82.0))
    right_bot = Vector((-136.5, -151.5, 46.5))
    _hooded_conveyor_gallery(
        bm, height_at_xy, right_top, right_bot,
        width=5.8, height=4.4, rib_spacing=4.2, supports=(0.14, 0.46, 0.78), add_walkways=True,
    )
    # Slim industrial A-frame apex head & overhead crane jib at Right '\' peak (matches film u=0.715, v=0.165!)
    _aframe_bent(bm, height_at_xy, (right_top.x, right_top.y, right_top.z + 2.2), 6.2, -38.0, leg_thick=0.58)
    _add_box(bm, (right_top.x, right_top.y, right_top.z + 1.8), (5.8, 5.0, 3.0), -38.0)
    # Slender A-frame crane peak + stay struts above Right '\' head
    apex_peak = right_top + Vector((0.0, 0.0, 10.5))
    _add_beam_between(bm, right_top + Vector((-2.6, 2.0, 2.6)), apex_peak, 0.55, 0.55)
    _add_beam_between(bm, right_top + Vector((2.6, -2.0, 2.6)), apex_peak, 0.55, 0.55)
    _add_beam_between(bm, apex_peak, right_top + Vector((-11.0, 13.0, 18.5)), 0.75, 0.75)
    _add_beam_between(bm, apex_peak, right_top + Vector((14.0, -11.0, 16.5)), 0.65, 0.65)

    # 3. Rear feeder gallery linking behind the right bench
    _hooded_conveyor_gallery(
        bm, height_at_xy, (-74.0, -158.0, 68.0), right_top + Vector((3.0, -3.0, -2.2)),
        width=4.2, height=3.4, rib_spacing=4.8, supports=(0.30, 0.70), add_walkways=False,
    )

    # 4. Rear Left-to-Center Horizontal Boom/Conveyor (prominent in 8.50s u=0.00->0.49 & receding in 9.08s)
    hb_start = Vector((-66.2, -37.8, 68.0))
    hb_tip = Vector((-91.8, -96.7, 62.0))
    _open_box_truss(bm, hb_start, hb_tip, width=3.4, height=2.7, bay_len=5.5, top_deck=True)
    _aframe_bent(bm, height_at_xy, (hb_start.x, hb_start.y, hb_start.z - 1.2), 4.6, -22.0, leg_thick=0.45)
    _aframe_bent(bm, height_at_xy, (hb_tip.x, hb_tip.y, hb_tip.z - 1.2), 3.2, -22.0, leg_thick=0.38)

    return _finish(collection, "Zone2A_ChevronHoodedConveyors_8p5_9p5s", bm, 0.30)


def _build_pit_heavy_machine_and_10p2_boom(collection, height_at_xy):
    """10.20s steep diagonal snow-capped sweeping boom + 11.00s upper-right heavy industrial machine."""
    # A. 10.20s foreground sweeping diagonal snow-topped boom & horizontal left truss arm
    # Placed strictly south (-Y) of the 9.72s camera path (-215, -62, 99.6) for >=10m BVH clearance!
    bm_10 = bmesh.new()
    b_top = Vector((-210.0, -76.0, 94.5))
    b_bot = Vector((-244.0, -90.0, 73.5))
    _open_box_truss(bm_10, b_top, b_bot, width=4.6, height=3.8, bay_len=5.0, top_deck=True)
    # Bright snow-topped upper flange beam matching the bold white diagonal stripe in 10.20s
    _add_beam_between(bm_10, b_top + UP * 2.4, b_bot + UP * 2.4, 5.6, 1.8)
    # Open industrial crusher/transfer steel frame at boom pivot
    _tower(bm_10, height_at_xy, (-209.0, -77.0), 92.0, 9.5, 10.5, -24.0, chord=0.78, bay_h=5.8)
    _add_box(bm_10, (-209.0, -77.0, 66.0), (12.5, 13.0, 9.5), -24.0)
    _add_box(bm_10, (-209.0, -77.0, 79.0), (9.5, 10.5, 6.0), -24.0)
    # Left horizontal truss boom seen at (u=0.00..0.48, v=0.40..0.54) in 10.20s
    _open_box_truss(bm_10, (-206.0, -68.0, 70.0), (-190.0, 18.0, 66.0), width=4.4, height=3.6, bay_len=6.5, top_deck=True)
    _aframe_bent(bm_10, height_at_xy, (-198.0, -24.0, 67.0), 5.2, -24.0, leg_thick=0.48)
    obj_10 = _finish(collection, "Zone2A_TransferBoomRig_10p20s", bm_10, 0.34)

    # B. 11.00s UPPER-RIGHT HEAVY INDUSTRIAL MINING MACHINE (u=0.51..0.76, v=0.00..0.62)
    # Film-faithful silhouette:
    # - Left tall vertical lattice derrick mast rising off the TOP of the frame (Z=41 -> 136m)
    # - Right armored twin-column superstructure CAPPED at Z~85-89m (v~0.20-0.24, NOT giant slabs off-screen!)
    # - Lower horizontal/sloped left truss arm at Z=60-64m (v~0.38..0.52)
    bm_11 = bmesh.new()
    yaw = -24.0
    floor_z = PIT_FLOOR_Z

    # 1. Left tall vertical lattice derrick / hoist mast at (-250.0, -76.0) rising off top of frame (Z=136m)
    mast_x, mast_y = -250.0, -76.0
    _tower(bm_11, height_at_xy, (mast_x, mast_y), 136.0, 10.8, 10.8, yaw, chord=0.92, bay_h=7.0)
    _add_box(bm_11, (mast_x, mast_y, floor_z + 6.0), (15.5, 15.5, 12.0), yaw)
    _add_box(bm_11, (mast_x, mast_y, 76.0), (13.5, 13.5, 6.8), yaw)
    _add_box(bm_11, (mast_x, mast_y, 112.0), (12.8, 12.8, 5.5), yaw)

    # 2. Right heavy armored twin-column machine superstructure (properly capped at Z~86-89m => v~0.20-0.24!)
    for off_x, off_y in ((-256.0, -94.0), (-268.0, -114.0)):
        _add_box(bm_11, (off_x, off_y, floor_z + 3.2), (10.5, 27.0, 6.4), yaw)
        _add_box(bm_11, (off_x, off_y, floor_z + 7.4), (12.0, 25.0, 2.2), yaw)
    # Main armored chassis deck uniting mast & twin columns
    _add_box(bm_11, (-260.0, -98.0, floor_z + 12.2), (24.5, 46.0, 9.2), yaw)
    # Stepped twin industrial housings capped at Z~85-88m (visible mechanical crowns, radiator drums, gantry struts!)
    col1 = (-257.0, -92.0)
    col2 = (-266.0, -111.0)
    for cx, cy, body_h in ((col1[0], col1[1], 32.0), (col2[0], col2[1], 29.0)):
        base_b = floor_z + 16.5
        _add_box(bm_11, (cx, cy, base_b + body_h * 0.5), (15.5, 14.5, body_h), yaw)
        # Tapered upper machinery deck & angled armor shoulder
        top_b = base_b + body_h
        _add_box(bm_11, (cx, cy, top_b + 3.2), (12.2, 11.8, 6.4), yaw)
        # Mechanical drum / exhaust stack / crane jib on top crown
        _add_cyl_z(bm_11, (cx + 2.2, cy - 1.8), top_b, top_b + 10.5, 2.4, 16)
        _add_cyl_z(bm_11, (cx - 2.6, cy + 2.0), top_b, top_b + 8.5, 1.8, 16)
    # Upper truss bridge connecting derrick mast to twin housings
    _open_box_truss(bm_11, (mast_x, mast_y, 78.0), (col2[0], col2[1], 76.0), width=7.5, height=5.5, bay_len=7.0, top_deck=True)
    # Diagonal stay cables from mast top down to twin body crown
    _add_beam_between(bm_11, Vector((mast_x, mast_y, 126.0)), Vector((col1[0], col1[1], 92.0)), 0.72, 0.72)
    _add_beam_between(bm_11, Vector((mast_x, mast_y, 122.0)), Vector((col2[0], col2[1], 88.0)), 0.72, 0.72)

    # 3. Lower left-extending horizontal truss conveyor boom (matches film v=0.38..0.52 at Z=62 -> 56m!)
    arm_root = Vector((mast_x, mast_y, 63.0))
    arm_tip = Vector((-236.0, 26.0, 56.5))
    _open_box_truss(bm_11, arm_root, arm_tip, width=5.6, height=4.4, bay_len=7.5, top_deck=True)
    _add_beam_between(bm_11, Vector((mast_x, mast_y, 114.0)), arm_root.lerp(arm_tip, 0.60) + UP * 2.2, 0.58, 0.58)
    _add_beam_between(bm_11, Vector((mast_x, mast_y, 108.0)), arm_tip + UP * 2.2, 0.50, 0.50)
    _aframe_bent(bm_11, height_at_xy, (-243.0, -24.0, 57.5), 5.8, yaw, leg_thick=0.52)

    obj_11 = _finish(collection, "Zone2A_HeavyPitMachine_11p00s", bm_11, 0.30)
    return obj_10, obj_11


def build_zone2a_structures(collection: bpy.types.Collection, height_at_xy) -> list[bpy.types.Object]:
    """Build ONLY the film-matched Zone 2A (0.00-11.50s) structural groups (zero >11.50s legacy clutter)."""
    road_masts, sweep_gantry = _build_stage1_and_early_sweep_gantry(collection, height_at_xy)
    chevrons = _build_chevron_conveyors(collection, height_at_xy)
    boom_10, machine_11 = _build_pit_heavy_machine_and_10p2_boom(collection, height_at_xy)
    return [road_masts, sweep_gantry, chevrons, boom_10, machine_11]
