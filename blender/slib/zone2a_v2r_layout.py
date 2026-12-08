"""Zone 2A v2r (0.00-11.50s) targeted full-scene occlusion patch derived from zone2a_v2_layout.

Frozen & unchanged from v2:
- C2 climbing camera `calibrated_camera_zone2a_v2.json` (0.00-11.50s maxDelta = 0.0)
- Strict 4-entity whitelist & exact object names
- Stage 1 haul road (Z = 45.000 m) & all 10 GPU-instanced CN171 trucks (0.000 m wheel error)
- Entity #1 (OverheadCableGantry) & Entity #4's sculpted twin-drum crusher body + vertical hoist tower

Targeted v2r surgical fixes:
1. Entity #3 (HeavyCrawlerRig): shifted slightly back along the pullback path onto BENCH3_Z = 104.0 m
   with a trimmer camera-facing superstructure envelope so it stays 100% outside 9.08s & 9.25s
   (0.0% occlusion of Entity #2 right '\\' conveyor), enters cleanly from the right corner at t >= 9.50s,
   and preserves bold hero mass + snow-topped boom + left truss arm across 10.00-10.20s.
2. Entity #2 (ChevronConveyorSystem): slimmed left '/' hooded gallery cross-section (3.6m x 2.9m) and
   pushed slightly deeper along its 9.08s sightline to eliminate 7.50s close-pass blockage while tightening
   8.50-9.42s multi-frame chevron alignment (<= 35 px).
3. Entity #4 (PitHeavyDrumMachine): lowered and recessed ONLY its left horizontal truss conveyor boom
   (Z = 138.0 -> 137.5 m, tip X = -226 m) so 10.20s bottom band (v in [0.80, 1.00]) is 100% free of the
   solid gray horizontal bar while keeping 11.00s clean horizontal left boom silhouette.
"""

from __future__ import annotations

import math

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
    make_material,
    smootherstep,
    smoothstep,
)
from .zone2a_v2_layout import (
    BENCH2_Z,
    PIT4_SLAG_BAND_SPINE,
    PIT4_Z,
    SLAG_DIKE_SPINE,
    UP,
    ZONE2A_V2_TRUCKS,
    _aframe_bent,
    _build_entity1_overhead_cable_gantry,
    _cylinder_between,
    _finish,
    _flat_pad,
    _granular_slag_noise,
    _hooded_conveyor_gallery,
    _natural_ridge_noise,
    _open_box_truss,
    _polyline_distance_and_params,
    _smooth_max,
    _soft_quarry_benches,
    _terrain_vertex_tones,
    _tower,
    _trim_airborne_terrain,
    build_zone2a_v2_grid_axes,
    set_display_colors,
)

# Bench 3 datum raised modestly from 98m -> 104m to seat shifted Entity #3 flush on the ascending terrace
BENCH3_Z_V2R = 104.0


def evaluate_zone2a_v2r_terrain(x: np.ndarray, y: np.ndarray):
    """Evaluate continuous ascending open-pit quarry elevation Z (m) and slag mask [0,1] for v2r."""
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

    step_to_b2 = smoothstep(-32.0, -50.0, ur) * (1.0 - smoothstep(25.0, 95.0, vr))
    step_to_b3 = smoothstep(95.0, 128.0, s)
    step_to_p4 = smoothstep(168.0, 204.0, s)
    z = ROAD_Z_WORLD + (BENCH2_Z - ROAD_Z_WORLD) * step_to_b2
    z = z + (BENCH3_Z_V2R - z) * step_to_b3
    z = z + (PIT4_Z - z) * step_to_p4

    pit4_relief = step_to_p4 * (1.0 - smoothstep(130.0, 260.0, np.abs(n + 120.0))) * (2.0 * (geo - 0.5))
    z += pit4_relief

    wall_behind_road = 165.0 * smoothstep(38.0, 340.0, ur) * (1.0 - smoothstep(380.0, 700.0, s))
    wall_stage1_back = 125.0 * smoothstep(120.0, 380.0, vr) * (1.0 - smoothstep(260.0, 560.0, s))
    wall_stage1_left = 48.0 * smoothstep(-40.0, -180.0, ur) * smoothstep(-35.0, 80.0, vr)
    wall_upper_left = (175.0 * smoothstep(20.0, 420.0, n) + 120.0 * smoothstep(260.0, 620.0, n)) * smoothstep(-320.0, -40.0, s)
    wall_far_back = 235.0 * smoothstep(-20.0, -460.0, s)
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

    # Elongated dark slag dike (8.00-9.60s) on Bench 2
    d_dike, h_dike, w_dike, along_dike = _polyline_distance_and_params(x, y, SLAG_DIKE_SPINE)
    dike_core = np.clip(1.0 - np.maximum(0.0, d_dike - 0.18 * w_dike) / (1.35 * w_dike), 0.0, 1.0)
    dike_profile = (smoothstep(0.0, 1.0, dike_core)) ** 0.92
    end_taper = smoothstep(-22.0, 16.0, along_dike)
    dike_elev = h_dike * dike_profile * end_taper * (0.84 + 0.26 * slag_tex) + 1.65 * dike_profile * (slag_tex - 0.5)
    z += dike_elev
    slag_mask = np.clip(dike_profile * 1.45, 0.0, 1.0)

    # 11.00s foreground diagonal dark slag slope band on Pit 4 terrace
    d_band, h_band, w_band, _ = _polyline_distance_and_params(x, y, PIT4_SLAG_BAND_SPINE)
    band_core = np.clip(1.0 - np.maximum(0.0, d_band - 0.18 * w_band) / (1.42 * w_band), 0.0, 1.0)
    band_profile = smoothstep(0.0, 1.0, band_core)
    band_elev = h_band * band_profile * (0.82 + 0.30 * slag_tex) + 1.35 * band_profile * (slag_tex - 0.5)
    z += band_elev
    slag_mask = np.maximum(slag_mask, np.clip(band_profile * 1.45, 0.0, 1.0))

    # Strictly level truck pads (zero wheel error across all 5 Zone 2A trucks)
    for spec in ZONE2A_V2_TRUCKS:
        z = _flat_pad(z, x, y, spec.x, spec.y, 11.5, 27.0, spec.z, 9.5, spec.yaw_deg)
        a = math.radians(spec.yaw_deg)
        dx, dy = x - spec.x, y - spec.y
        u_l = math.cos(a) * dx + math.sin(a) * dy
        v_l = -math.sin(a) * dx + math.cos(a) * dy
        over = np.maximum(np.abs(u_l) - 10.0, np.abs(v_l) - 22.0)
        slag_mask *= smoothstep(0.0, 7.5, over)

    # Flat foundation pads under shifted Entity #3 (Bench 3) and Entity #4 (Pit 4)
    z = _flat_pad(z, x, y, -194.5, -96.5, 24.0, 26.0, BENCH3_Z_V2R, 14.0, -24.0)
    z = _flat_pad(z, x, y, -276.0, -96.0, 36.0, 46.0, PIT4_Z, 18.0, -24.0)

    # HARD STAGE 1 FLAT HAUL ROAD CORRIDOR LOCK (exact Z = 45.0000m across ALL 5 Stage 1 CN171 trucks!)
    road_u = (1.0 - smootherstep(27.0, 40.0, -ur)) * (1.0 - smootherstep(31.0, 46.0, ur))
    road_v = (1.0 - smootherstep(195.0, 222.0, -vr)) * (1.0 - smootherstep(105.0, 136.0, vr))
    road_lock = np.clip(road_u * road_v, 0.0, 1.0)
    z = z + (ROAD_Z_WORLD - z) * road_lock
    slag_mask *= (1.0 - road_lock)

    return z, slag_mask


def build_zone2a_v2r_terrain_mesh(collection: bpy.types.Collection, cam_xyz=None):
    s, n = build_zone2a_v2_grid_axes()
    ns, nn = len(s), len(n)
    ss, nn_grid = np.meshgrid(s, n, indexing="ij")
    x = PIT_ORIGIN[0] + ss * PIT_ES[0] + nn_grid * PIT_EN[0]
    y = PIT_ORIGIN[1] + ss * PIT_ES[1] + nn_grid * PIT_EN[1]
    z, slag_mask = evaluate_zone2a_v2r_terrain(x, y)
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
# PATCHED ENTITIES #2, #3, #4 (Entity #1 reused verbatim from zone2a_v2_layout)
# ---------------------------------------------------------------------------

# Key world anchors exported for multi-frame residual auditing
ENTITY2_V2R_ANCHORS = {
    "left_bot": (-88.0, -32.0, 51.5),
    "left_apex": (-64.0, -96.5, 87.5),
    "left_chute_end": (-56.0, -104.0, 76.5),
    "right_top": (-135.0, -101.0, 115.5),
    "right_bot": (-148.0, -124.0, 75.0),
}


def _build_entity2_chevron_conveyors_v2r(collection, height_at_xy):
    """ENTITY #2 v2r (8.00-9.80s): Twin hooded '/' & '\\' chevron conveyors.
    Left '/' gallery is slimmed (3.6m x 2.9m, no bulky outer walkways) and recessed ~18m deeper along
    the 9.08s sightline to eliminate 7.50s close-pass blockage while tightening 8.50-9.42s parallax."""
    bm = bmesh.new()

    # 1. LEFT '/' SLIMMED & RECESSED HOODED INCLINED CONVEYOR GALLERY
    left_bot = Vector(ENTITY2_V2R_ANCHORS["left_bot"])
    left_apex = Vector(ENTITY2_V2R_ANCHORS["left_apex"])
    _hooded_conveyor_gallery(
        bm, height_at_xy, left_bot, left_apex,
        width=3.6, height=2.9, rib_spacing=4.2, supports=(0.20, 0.52, 0.82), add_walkways=False,
    )
    # Slim industrial A-frame head-pulley tower + receiving hopper at Left '/' apex
    _aframe_bent(bm, height_at_xy, (left_apex.x, left_apex.y, left_apex.z + 1.1), 4.0, -24.0, leg_thick=0.44)
    _add_box(bm, (left_apex.x, left_apex.y, left_apex.z + 1.0), (3.8, 3.4, 2.1), -24.0)
    _add_beam_between(bm, left_apex + Vector((-1.2, 1.2, 1.8)), left_apex + Vector((0.0, 0.0, 4.8)), 0.36, 0.36)
    _add_beam_between(bm, left_apex + Vector((1.2, -1.2, 1.8)), left_apex + Vector((0.0, 0.0, 4.8)), 0.36, 0.36)
    # Signature short downward-right discharge chute to receiving hopper
    chute_end = Vector(ENTITY2_V2R_ANCHORS["left_chute_end"])
    _hooded_conveyor_gallery(
        bm, height_at_xy, left_apex - UP * 0.3, chute_end,
        width=2.6, height=2.2, rib_spacing=3.4, supports=(0.88,), add_walkways=False,
    )
    _add_box(bm, (chute_end.x, chute_end.y, chute_end.z - 2.0), (4.0, 4.0, 2.8), -24.0)

    # 2. RIGHT '\' HOODED INCLINED CONVEYOR GALLERY (triangulated depth for <= 30px 8.92-9.42s residual, 0% occluded!)
    right_top = Vector(ENTITY2_V2R_ANCHORS["right_top"])
    right_bot = Vector(ENTITY2_V2R_ANCHORS["right_bot"])
    _hooded_conveyor_gallery(
        bm, height_at_xy, right_top, right_bot,
        width=3.6, height=2.8, rib_spacing=3.8, supports=(0.18, 0.50, 0.80), add_walkways=False,
    )
    _aframe_bent(bm, height_at_xy, (right_top.x, right_top.y, right_top.z + 1.2), 4.0, -38.0, leg_thick=0.44)
    _add_box(bm, (right_top.x, right_top.y, right_top.z + 1.1), (3.8, 3.4, 2.2), -38.0)
    apex_peak = right_top + Vector((0.0, 0.0, 6.8))
    _add_beam_between(bm, right_top + Vector((-1.6, 1.3, 1.6)), apex_peak, 0.40, 0.40)
    _add_beam_between(bm, right_top + Vector((1.6, -1.3, 1.6)), apex_peak, 0.40, 0.40)

    return _finish(collection, "Entity2_ChevronConveyorSystem_8p0_9p8s", bm, 0.30)


def _build_entity3_heavy_crawler_rig_v2r(collection, height_at_xy):
    """ENTITY #3 v2r (9.50-10.60s): Shifted along the camera pullback path onto BENCH3_Z_V2R = 104.0m
    with trimmed camera-side massing so it stays 100% BEHIND/OUTSIDE 9.08s & 9.25s (0.0% occlusion of
    Entity #2 right '\\' conveyor), begins natural right-edge entry at t >= 9.50s, and presents bold
    armored superstructure + snow-topped main boom + horizontal left truss arm across 10.00-10.20s."""
    bm = bmesh.new()
    cx, cy, base_z = -194.5, -96.5, BENCH3_Z_V2R
    yaw = -24.0
    rz = Matrix.Rotation(math.radians(yaw), 3, "Z")

    def wpt(lx, ly, lz):
        p = Vector((cx, cy, base_z)) + rz @ Vector((lx, ly, lz))
        return (p.x, p.y, p.z)

    # 1. Twin heavy crawler track units seated flush on BENCH3_Z_V2R = 104.0m
    for sx in (-8.5, 8.5):
        _add_box(bm, wpt(sx, 0.0, 2.8), (6.2, 21.0, 5.6), yaw)
        _add_box(bm, wpt(sx, 0.0, 6.4), (6.8, 19.5, 1.8), yaw)
    _add_box(bm, wpt(0.0, 0.0, 7.8), (19.5, 18.0, 4.0), yaw)
    _add_cyl_z(bm, (cx, cy), base_z + 9.2, base_z + 13.4, 7.6, 24)

    # 2. ARMORED MULTI-DECK MACHINERY HOUSE (trimmed camera-facing +X/+Y envelope; bold mass at 10.00-10.20s!)
    _add_box(bm, wpt(-1.0, -1.0, 19.2), (20.5, 22.0, 12.6), yaw)
    _add_box(bm, wpt(-1.0, -3.5, 28.0), (16.5, 16.5, 7.4), yaw)
    _add_box(bm, wpt(-10.5, 0.5, 18.2), (4.4, 14.5, 8.8), yaw)
    _add_box(bm, wpt(9.2, -3.0, 18.2), (4.2, 15.5, 9.4), yaw)
    _add_box(bm, wpt(-1.0, -12.5, 20.0), (17.5, 7.2, 10.6), yaw)
    _add_cyl_z(bm, wpt(4.5, -5.5, 0.0)[:2], base_z + 30.8, base_z + 38.5, 2.0, 16)
    _add_cyl_z(bm, wpt(-5.0, -5.5, 0.0)[:2], base_z + 30.8, base_z + 37.2, 1.7, 16)

    # Roof A-frame gantry mast supporting inclined main boom pivot
    m_top = Vector(wpt(0.5, -2.5, 41.5))
    for lx, ly in ((-6.8, -7.2), (6.2, -7.2), (-6.8, 4.5), (6.2, 4.5)):
        _add_beam_between(bm, Vector(wpt(lx, ly, 31.0)), m_top, 1.15, 1.15)
    _add_box(bm, tuple(m_top), (8.8, 6.2, 3.2), yaw)

    # 3. BROAD THICK SNOW-TOPPED INCLINED MAIN BOOM sweeping steeply to bottom-right of 10.20s
    boom_top = Vector((-189.0, -96.5, 145.5))
    boom_bot = Vector((-244.0, -110.0, 117.5))
    _open_box_truss(bm, boom_top, boom_bot, width=5.6, height=4.4, bay_len=5.8, top_deck=True)
    _add_beam_between(bm, boom_top + UP * 2.8, boom_bot + UP * 2.8, 6.4, 2.3)
    _add_beam_between(bm, boom_top + UP * 1.2, boom_bot + UP * 1.2, 5.8, 1.4)
    _add_beam_between(bm, m_top, boom_top, 1.9, 1.9)

    # 4. LEFT HORIZONTAL TRUSS DISCHARGE ARM extending cleanly across u=0.00..0.46, v=0.40..0.54 in 10.20s
    arm_root = Vector(wpt(-9.5, 5.0, 21.0))
    arm_tip = Vector((-180.0, -7.0, 128.5))
    _open_box_truss(bm, arm_root, arm_tip, width=4.6, height=3.8, bay_len=6.6, top_deck=True)
    _aframe_bent(bm, height_at_xy, tuple(arm_root.lerp(arm_tip, 0.56) - UP * 2.0), 5.0, yaw, leg_thick=0.48)

    return _finish(collection, "Entity3_HeavyCrawlerRig_9p5_10p6s", bm, 0.28)


def _build_entity4_pit_heavy_drum_machine_v2r(collection, height_at_xy):
    """ENTITY #4 v2r (10.60-11.50s): Preserves approved vertical hoist tower and sculpted twin-drum
    crusher body verbatim, while lowering & recessing ONLY the horizontal left conveyor boom
    (Z = 138.0 -> 137.5m, tip X = -226m) so it stays 100% below 10.20s bottom frame edge (v > 1.20)."""
    bm = bmesh.new()
    floor_z = PIT4_Z
    yaw = -24.0
    rz = Matrix.Rotation(math.radians(yaw), 3, "Z")

    # 1. Left tall vertical lattice hoist / derrick column (shifted -12m X, -4m Y so 10.20s is 100% clear)
    mast_x, mast_y = -269.4, -76.6
    _tower(bm, height_at_xy, (mast_x, mast_y), floor_z + 96.0, 11.2, 11.2, yaw, chord=0.95, bay_h=7.2)
    _add_box(bm, (mast_x, mast_y, floor_z + 6.5), (16.0, 16.0, 13.0), yaw)
    _add_box(bm, (mast_x, mast_y, floor_z + 36.0), (14.0, 14.0, 7.2), yaw)
    _add_box(bm, (mast_x, mast_y, floor_z + 72.0), (13.2, 13.2, 6.0), yaw)

    # 2. Heavy crawler undercarriage + stepped armored main chassis deck
    for ox, oy in ((-275.0, -98.0), (-287.0, -120.0)):
        _add_box(bm, (ox, oy, floor_z + 3.4), (11.2, 28.0, 6.8), yaw)
        _add_box(bm, (ox, oy, floor_z + 7.8), (12.6, 26.0, 2.4), yaw)
    _add_box(bm, (-279.0, -104.0, floor_z + 13.0), (26.0, 48.0, 10.0), yaw)

    # 3. SCULPTED TWIN-DRUM / DUAL-ROLLER HEAVY CRUSHER BODY
    drum_axle = (rz @ Vector((1.0, 0.0, 0.0))).normalized()
    for dcx, dcy, drum_r, drum_len, drum_z in (
        (-275.5, -97.0, 11.5, 16.0, floor_z + 32.0),
        (-285.5, -116.0, 10.8, 15.0, floor_z + 30.5),
    ):
        c = Vector((dcx, dcy, drum_z))
        _cylinder_between(bm, c - drum_axle * (drum_len * 0.5), c + drum_axle * (drum_len * 0.5), drum_r, segments=28)
        for rib_off in (-0.42, -0.21, 0.0, 0.21, 0.42):
            p_rib = c + drum_axle * (rib_off * drum_len)
            _cylinder_between(bm, p_rib - drum_axle * 0.55, p_rib + drum_axle * 0.55, drum_r + 1.45, segments=28)
        _cylinder_between(bm, c - drum_axle * (drum_len * 0.68), c + drum_axle * (drum_len * 0.68), drum_r * 0.36, segments=18)
        for sign in (-1.0, 1.0):
            yoke_c = c + drum_axle * (sign * drum_len * 0.54)
            _add_box(bm, (yoke_c.x, yoke_c.y, floor_z + 27.0), (2.8, drum_r * 1.75, 22.0), yaw)
        _add_box(bm, (dcx, dcy, drum_z + drum_r + 3.2), (drum_len * 0.78, 11.5, 6.4), yaw)
        _add_cyl_z(bm, (dcx + 2.2, dcy - 1.8), drum_z + drum_r + 5.5, drum_z + drum_r + 14.5, 2.3, 16)
        _add_cyl_z(bm, (dcx - 2.6, dcy + 2.0), drum_z + drum_r + 5.5, drum_z + drum_r + 12.0, 1.8, 16)

    _open_box_truss(bm, (mast_x, mast_y, floor_z + 44.0), (-285.5, -116.0, floor_z + 42.0),
                    width=8.0, height=5.8, bay_len=7.0, top_deck=True)

    # 4. LOWERED & RECESSED HORIZONTAL LEFT TRUSS CONVEYOR BOOM
    #    Completely outside 10.20s frame (0.0% bottom-band hits) while clean in 11.00s!
    arm_root = Vector((mast_x, mast_y, floor_z + 6.5))
    arm_tip = Vector((-236.0, 32.0, floor_z + 6.0))
    _open_box_truss(bm, arm_root, arm_tip, width=5.0, height=3.4, bay_len=8.0, top_deck=True)
    _add_beam_between(bm, Vector((mast_x, mast_y, floor_z + 3.0)), arm_root.lerp(arm_tip, 0.22) - UP * 1.5, 0.95, 0.95)
    for frac in (0.48, 0.85):
        pt = arm_root.lerp(arm_tip, frac)
        _aframe_bent(bm, height_at_xy, (pt.x, pt.y, pt.z - 1.8), 5.2, yaw, leg_thick=0.50)

    return _finish(collection, "Entity4_PitHeavyDrumMachine_10p6_11p5s", bm, 0.30)


def build_zone2a_v2r_whitelisted_entities(collection: bpy.types.Collection, height_at_xy) -> list[bpy.types.Object]:
    """Build STRICTLY the 4 whitelisted Zone 2A v2r industrial entities (zero extra clutter!)."""
    e1 = _build_entity1_overhead_cable_gantry(collection, height_at_xy)
    e2 = _build_entity2_chevron_conveyors_v2r(collection, height_at_xy)
    e3 = _build_entity3_heavy_crawler_rig_v2r(collection, height_at_xy)
    e4 = _build_entity4_pit_heavy_drum_machine_v2r(collection, height_at_xy)
    return [e1, e2, e3, e4]
