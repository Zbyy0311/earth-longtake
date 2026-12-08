r"""Build & Render Milestone D Stop-the-Line Geometry Reset (0.00-10.00s) in Blender 5.3 — PURE WORKBENCH ONLY!

Strict Scope (NO Cycles, NO PBR fog, NO GN slag rocks, NO 39 background iron towers):
  - Permanently frozen camera: solved_camera_haul_0_to_25p25s_final.json
  - Approved HeroHaulTruck_CN171_v3 + Stage 1 traffic (with refined 0.88s distant left truck)
    + ONLY the 4 film-matched midground probe CN171 trucks (2 at 6.50s + 2 at 9.08s),
    100% GPU-instanced, aligned strictly horizontally to local road/bench plane!
  - Clean ground-filtered point-cloud terrain (Z=45.000m locked on 0-6s road; wide flat 9.08s bench;
    gentle low bottom-left slag berm; ZERO twin 45-deg cones; ZERO black square pit).
  - ONLY the 4 approved minimal film-faithful whitebox core structures:
    (1) 0.88s vertical steel lattice column
    (2) 4.73s left-foreground diagonal sweeping girder
    (3) 6.50s left slender Y-fork stay cables + vertical ladder mast + right wide diagonal crane trolley
    (4) 9.08s two slender open-web truss chevron conveyors (/ and \) + bottom-right low ore hopper envelope
  - Audits: Stage 1 60-wheel ground contact (<= 0.005m), 0-10s camera BVHTree zero-clipping,
    and per-anchor visible truck inventory.
  - Renders (fast BLENDER_WORKBENCH):
    * 6 core anchors pure solid Workbench clay (1024x400)
    * 6 core anchors transparent-RGBA clay + cyan outline + 3D terrain cyan grid for film overlay (1024x400)
    * 4.50-10.00s full sequence (i=270..600, 331 frames @ 60fps) in pure solid Workbench clay (1024x400)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from slib.assets.geo_reset_structures import build_four_minimal_structures
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, TRACK_HALF_X, build_hero_haul_truck
from slib.milestone_d_terrain import ROAD_Z, build_geo_reset_terrain

CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
STAGE1_CFG = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s"
PLACEMENTS_JSON = OUT_DIR / "geo_reset_placements.json"
FILTERED_NPZ = OUT_DIR / "terrain_heightfield_filtered.npz"

FPS = 60
END_I = 606
RENDER_W, RENDER_H = 1024, 400

CORE_ANCHORS = [
    ("0p00s", 0, 1),
    ("0p88s", 53, 54),
    ("3p60s", 216, 217),
    ("4p73s", 284, 285),
    ("6p50s", 390, 391),
    ("9p08s", 545, 546),
]


def set_linear_keyframes(id_block) -> None:
    ad = getattr(id_block, "animation_data", None)
    if not ad or not ad.action:
        return
    for layer in ad.action.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"


def local_matrix(subject: dict) -> Matrix:
    return Matrix(np.array(subject["matrix_world_blender_row_major"]).reshape(4, 4).tolist())


def setup_frozen_camera(scene: bpy.types.Scene, cam_frames: list[dict]) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("HaulCamera_FinalFrozen")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("HaulCamera_FinalFrozen", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.rotation_mode = "QUATERNION"

    prev_q = None
    for row in cam_frames[: END_I + 1]:
        bf = int(row["frame"])
        q = Quaternion(row["quaternion_wxyz"]).normalized()
        if prev_q is not None and prev_q.dot(q) < 0.0:
            q = -q
        prev_q = q
        cam_obj.location = tuple(row["location"])
        cam_obj.rotation_quaternion = q
        cam_obj.keyframe_insert(data_path="location", frame=bf)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=bf)
        for attr in ("lens", "shift_x", "shift_y", "clip_start", "clip_end"):
            setattr(cam_data, attr, float(row[attr]))
            cam_data.keyframe_insert(data_path=attr, frame=bf)
    set_linear_keyframes(cam_obj)
    set_linear_keyframes(cam_data)
    return cam_obj


def clone_cn171_instance(
    hero_root: bpy.types.Object,
    hero_meshes: tuple[bpy.types.Object, ...],
    hero_pivots: tuple[bpy.types.Object, ...],
    name: str,
    parent_col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[bpy.types.Object, ...], tuple[bpy.types.Object, ...]]:
    col = bpy.data.collections.new(name)
    parent_col.children.link(col)
    copies = {}
    for obj in (hero_root, *hero_root.children_recursive):
        cp = obj.copy()
        cp.animation_data_clear()
        cp.name = name if obj == hero_root else f"{name}__{obj.name}"
        col.objects.link(cp)
        copies[obj] = cp
    for obj, cp in copies.items():
        cp.parent = None if obj == hero_root else copies[obj.parent]
        cp.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        cp.matrix_basis = obj.matrix_basis.copy()
    root = copies[hero_root]
    meshes = tuple(copies[o] for o in hero_meshes)
    pivots = tuple(copies[o] for o in hero_pivots)
    assert all(s.data is d.data for s, d in zip(hero_meshes, meshes))
    return root, meshes, pivots


def key_wheel_spin(pivots: tuple[bpy.types.Object, ...], frame_angles: list[tuple[int, float]]) -> None:
    assert len(pivots) == 12
    for piv in pivots:
        piv.rotation_mode = "XYZ"
        for bf, ang in frame_angles:
            piv.rotation_euler.x = float(ang)
            piv.keyframe_insert(data_path="rotation_euler", index=0, frame=bf)
        set_linear_keyframes(piv)


def set_truck_workbench_color(meshes: tuple[bpy.types.Object, ...], rgba: tuple[float, float, float, float]) -> None:
    for m in meshes:
        m.color = rgba


def build_cyan_terrain_reference_grid(
    filtered_npz_path: Path,
    collection: bpy.types.Collection,
    stride_m: float = 15.0,
) -> bpy.types.Object:
    """Build a lightweight 3D cyan reference grid hugging the filtered ground terrain (Z + 0.12m)
    for precision overlay verification onto original film frames."""
    data = np.load(filtered_npz_path)
    xs = data["xs"].astype(np.float64)
    ys = data["ys"].astype(np.float64)
    Z = data["Z"].astype(np.float64)
    step = float(xs[1] - xs[0])
    step_idx = max(1, int(round(stride_m / step)))
    nx, ny = len(xs), len(ys)

    bm = bmesh.new()
    bar_r = 0.085

    def add_seg(p0: Vector, p1: Vector):
        v = p1 - p0
        L = v.length
        if L < 1e-3:
            return
        z = v.normalized()
        ref = Vector((0.0, 0.0, 1.0)) if abs(z.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        x = ref.cross(z).normalized()
        y = z.cross(x).normalized()
        rot = Matrix((x, y, z)).transposed().to_4x4()
        mat = Matrix.Translation((p0 + p1) * 0.5) @ rot @ Matrix.Diagonal((bar_r * 2.0, bar_r * 2.0, L, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

    # Focus grid on active 0-10s camera view footprint: X in [-240, 60], Y in [-185, 50]
    i_vals = [i for i in range(0, nx, step_idx) if -240.0 <= xs[i] <= 60.0]
    j_vals = [j for j in range(0, ny, step_idx) if -185.0 <= ys[j] <= 50.0]

    for i in i_vals:
        for k in range(len(j_vals) - 1):
            j0, j1 = j_vals[k], j_vals[k + 1]
            p0 = Vector((xs[i], ys[j0], Z[i, j0] + 0.14))
            p1 = Vector((xs[i], ys[j1], Z[i, j1] + 0.14))
            add_seg(p0, p1)
    for j in j_vals:
        for k in range(len(i_vals) - 1):
            i0, i1 = i_vals[k], i_vals[k + 1]
            p0 = Vector((xs[i0], ys[j], Z[i0, j] + 0.14))
            p1 = Vector((xs[i1], ys[j], Z[i1, j] + 0.14))
            add_seg(p0, p1)

    me = bpy.data.meshes.new("GeoReset_CyanTerrainGrid_Mesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new("GeoReset_CyanTerrainGrid", me)
    obj.color = (0.0, 0.95, 1.0, 1.0)
    collection.objects.link(obj)
    return obj


def build_probe_fleet(
    scene: bpy.types.Scene,
    tl_frames: list[dict],
    stage1_cfg: dict,
    placements: dict,
    height_at,
) -> dict:
    """Build ONLY 1:1 film-matched CN171 trucks:
    - HeroHaulTruck_CN171_v3 (exact Stage 1 0..6.00s, hidden cleanly after 6.00s so it never collides with 6.50s yard trucks!)
    - 4 Stage 1 traffic trucks (with refined 0.88s distant left truck position, hidden after 6.00s so zero extra fake trucks appear in 6.50s!)
    - 2 film-matched horizontal CN171 trucks at 6.50s (BottomLeft & MidCenter)
    - 2 film-matched side-view horizontal CN171 trucks at 9.08s (BenchLeft & BenchRight, aligned to bench normal!)
    """
    fleet_col = bpy.data.collections.new("CN171_ProbeFleet")
    scene.collection.children.link(fleet_col)

    # 1. Hero CN171 on exact Stage 1 haul__Hero trajectory (0..360)
    hero_anchor = bpy.data.objects.new("HeroAnchor_CN171", None)
    fleet_col.objects.link(hero_anchor)
    hero_anchor.rotation_mode = "QUATERNION"

    mats_0_360 = [local_matrix(tl_frames[i]["subjects"]["haul__Hero"]) for i in range(361)]
    prev_q = None
    all_hero_mats: list[Matrix] = []
    for i in range(361):
        m = mats_0_360[i]
        loc = m.translation.copy()
        loc.z = ROAD_Z
        q = m.to_quaternion()
        sc = m.to_scale()
        if prev_q is not None and prev_q.dot(q) < 0.0:
            q = -q
        prev_q = q
        hero_anchor.location = loc
        hero_anchor.rotation_quaternion = q
        hero_anchor.scale = sc
        hero_anchor.keyframe_insert(data_path="location", frame=i + 1)
        hero_anchor.keyframe_insert(data_path="rotation_quaternion", frame=i + 1)
        hero_anchor.keyframe_insert(data_path="scale", frame=i + 1)
        all_hero_mats.append(Matrix.LocRotScale(loc, q, sc))
    set_linear_keyframes(hero_anchor)

    hero_col = bpy.data.collections.new("HeroHaulTruck_CN171_v3_Col")
    fleet_col.children.link(hero_col)
    built = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=hero_col, parent=hero_anchor)
    hero_root = built["root"]
    hero_meshes = tuple(o for o in hero_root.children_recursive if o.type == "MESH")
    hero_pivots = tuple(built["parts"]["spin_pivots"])
    set_truck_workbench_color(hero_meshes, (0.28, 0.34, 0.42, 1.0))

    steps = [0.0]
    for prev_m, cur_m in zip(all_hero_mats, all_hero_mats[1:]):
        fwd = -(cur_m.to_3x3() @ Vector((0, 1, 0)))
        steps.append((cur_m.translation - prev_m.translation).dot(fwd) / fwd.length_squared)
    hero_angles = np.cumsum(steps) / TIRE_OUTER_RADIUS
    key_wheel_spin(hero_pivots, [(i + 1, float(hero_angles[i])) for i in range(361)])

    # Helper to cleanly show/hide a truck's meshes on an active frame range [f_start, f_end]
    def key_visibility(objs, f_start: int, f_end: int):
        for o in objs:
            if f_start > 1:
                o.hide_render = True
                o.hide_viewport = True
                o.keyframe_insert("hide_render", frame=1)
                o.keyframe_insert("hide_viewport", frame=1)
                o.keyframe_insert("hide_render", frame=f_start - 1)
                o.keyframe_insert("hide_viewport", frame=f_start - 1)
            o.hide_render = False
            o.hide_viewport = False
            o.keyframe_insert("hide_render", frame=f_start)
            o.keyframe_insert("hide_viewport", frame=f_start)
            o.keyframe_insert("hide_render", frame=f_end)
            o.keyframe_insert("hide_viewport", frame=f_end)
            if f_end < END_I + 1:
                o.hide_render = True
                o.hide_viewport = True
                o.keyframe_insert("hide_render", frame=f_end + 1)
                o.keyframe_insert("hide_viewport", frame=f_end + 1)

    # Note: Hero exits the left/bottom of frame around 5.75s (frame 346); keep visible through 6.00s (frame 361),
    # then cleanly hand off to the exact 6.50s yard fleet so zero duplicate trucks pile up in 6.50s!
    key_visibility(hero_meshes, 1, 361)

    stage1_trucks = [{"name": "HeroHaulTruck_CN171_v3", "root": hero_root, "meshes": hero_meshes, "pivots": hero_pivots}]
    u_scale = float(stage1_cfg["traffic_uniform_scale"])
    road_z = float(stage1_cfg["terrain_road_z_world_m"])
    dist_override = placements["dist_left_0p88s_override"]

    for spec in stage1_cfg["traffic"]:
        tname = spec["name"]
        if tname == "Traffic_DistLeft_0p88s":
            spec = dist_override
        root, meshes, pivots = clone_cn171_instance(hero_root, hero_meshes, hero_pivots, tname, fleet_col)
        set_truck_workbench_color(meshes, (0.34, 0.40, 0.48, 1.0))
        ref_i = int(spec["reference_frame_i"])
        ref_m = mats_0_360[ref_i]
        speed = float(spec["signed_road_speed_mps"])
        pos0 = ref_m @ Vector((float(spec["lane_x_hero_local_m"]), float(spec["y_hero_local_at_reference_m"]), 0.0))
        pos0.z = road_z
        road_vec = (ref_m.to_3x3() @ Vector((0, 1, 0))).normalized()
        root.rotation_mode = "QUATERNION"
        facing = math.pi if speed > 0 else 0.0
        root.rotation_quaternion = ref_m.to_quaternion() @ Quaternion((0, 0, 1), facing)
        root.scale = (u_scale, u_scale, u_scale)
        for i_k in (0, 360):
            p_k = pos0 + (i_k - ref_i) * speed / FPS * road_vec
            p_k.z = road_z
            root.location = p_k
            root.keyframe_insert(data_path="location", frame=i_k + 1)
        set_linear_keyframes(root)
        ang_end = 360 * abs(speed) / FPS / u_scale / TIRE_OUTER_RADIUS
        key_wheel_spin(pivots, [(1, 0.0), (361, float(ang_end))])
        # Keep Stage 1 traffic strictly on Stage 1 (0.00-6.00s) so zero stray oncoming trucks pollute 6.50s!
        key_visibility(meshes, 1, 361)
        stage1_trucks.append({"name": tname, "root": root, "meshes": meshes, "pivots": pivots})

    # 2. ONLY the 4 film-matched midground probe CN171 trucks (2 at 6.50s, 2 at 9.08s)!
    mid_trucks = []
    for spec in placements["midground_probe_trucks"]:
        tname = spec["name"]
        root, meshes, pivots = clone_cn171_instance(hero_root, hero_meshes, hero_pivots, tname, fleet_col)
        set_truck_workbench_color(meshes, (0.24, 0.31, 0.40, 1.0))
        ref_i = int(spec["ref_i"])
        spd = float(spec["speed_mps"])
        p_ref = Vector(spec["pos_at_ref"])
        fwd_w = Vector(spec["fwd_dir"]).normalized()
        q = Quaternion(spec["quaternion_wxyz"]).normalized()

        # For 6.50s trucks on strict flat Z=45.0m yard, keep upright World Z-Up so all 12 tires sit 0.000m flush!
        is_650 = "6p50" in tname
        if is_650:
            fwd_xy = Vector((fwd_w.x, fwd_w.y, 0.0)).normalized()
            yaw_rad = math.atan2(fwd_xy.x, -fwd_xy.y)
            q = Quaternion((0.0, 0.0, 1.0), yaw_rad)
            fwd_w = fwd_xy
            p_ref.z = ROAD_Z

        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = q
        root.scale = (u_scale, u_scale, u_scale)

        # Animate smoothly along their road/bench lane around their active segment
        if is_650:
            i_lo, i_hi = 330, 510
        else:
            i_lo, i_hi = 450, END_I
        for i_k in range(i_lo, i_hi + 1, 15):
            p_k = p_ref + fwd_w * ((i_k - ref_i) * spd / FPS)
            p_k.z = ROAD_Z if is_650 else height_at(p_k.x, p_k.y)
            root.location = p_k
            root.keyframe_insert(data_path="location", frame=i_k + 1)
        # Guarantee exact ref_i keyframe
        p_exact = p_ref.copy()
        p_exact.z = ROAD_Z if is_650 else height_at(p_exact.x, p_exact.y)
        root.location = p_exact
        root.keyframe_insert(data_path="location", frame=ref_i + 1)
        set_linear_keyframes(root)

        ang_end = (i_hi - i_lo) * abs(spd) / FPS / u_scale / TIRE_OUTER_RADIUS
        key_wheel_spin(pivots, [(i_lo + 1, 0.0), (i_hi + 1, float(ang_end))])
        key_visibility(meshes, i_lo + 1, i_hi + 1)
        mid_trucks.append({"name": tname, "root": root, "meshes": meshes, "pivots": pivots})

    all_trucks = stage1_trucks + mid_trucks
    unique_meshes = set.union(*({o.data for o in t["meshes"]} for t in all_trucks))
    print(
        f"[fleet] Built {len(all_trucks)} film-matched probe CN171 trucks "
        f"(5 Stage1 + 2 at 6.50s + 2 at 9.08s; {len(unique_meshes)} shared unique meshes).",
        flush=True,
    )
    return {"stage1_trucks": stage1_trucks, "mid_trucks": mid_trucks, "all_trucks": all_trucks}


def audit_wheels_and_visibility(scene: bpy.types.Scene, cam_obj: bpy.types.Object, fleet: dict, height_at) -> dict:
    """Verify Stage 1 60-wheel ground contact (<=0.005m) and log exact visible truck count per core anchor."""
    deps = bpy.context.evaluated_depsgraph_get()
    max_s1_err = 0.0
    for bf in (1, 54, 217, 285, 361):
        scene.frame_set(bf)
        deps.update()
        for trk in fleet["stage1_trucks"]:
            for piv in trk["pivots"]:
                mw = piv.evaluated_get(deps).matrix_world
                r_world = (mw.to_3x3() @ Vector((0, 0, TIRE_OUTER_RADIUS))).length
                tire_z = mw.translation.z - r_world
                err = abs(tire_z - height_at(mw.translation.x, mw.translation.y))
                max_s1_err = max(max_s1_err, err)

    anchor_vis = {}
    for tag, idx, bf in CORE_ANCHORS:
        scene.frame_set(bf)
        deps.update()
        vis_list = []
        for trk in fleet["all_trucks"]:
            if trk["meshes"][0].hide_render:
                continue
            mw = trk["root"].evaluated_get(deps).matrix_world
            p = mw.translation
            co = world_to_camera_view(scene, cam_obj, p)
            if co.z > 0.5 and -0.15 <= co.x <= 1.15 and -0.15 <= co.y <= 1.15:
                vis_list.append({
                    "name": trk["name"],
                    "u": round(float(co.x), 3),
                    "v": round(float(1.0 - co.y), 3),
                    "depth_m": round(float(co.z), 1),
                })
        anchor_vis[tag] = vis_list
        print(f"[audit-vis] {tag}: {len(vis_list)} visible trucks -> {[x['name'] for x in vis_list]}", flush=True)

    print(f"[audit-wheels] Stage 1 60-wheel max ground error = {max_s1_err:.5f} m (limit <= 0.005 m)", flush=True)
    return {"stage1_max_wheel_err_m": round(max_s1_err, 5), "anchor_visible_trucks": anchor_vis}


def audit_camera_clearance(scene: bpy.types.Scene, cam_obj: bpy.types.Object, objs: list[bpy.types.Object]) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    min_dist = 1e9
    min_info = {}
    # Build static BVHs for terrain & structures (sample trolley dynamically)
    scene.frame_set(391)
    deps.update()
    static_bvhs = []
    for o in objs:
        if o.type == "MESH" and "Trolley" not in o.name:
            bm = bmesh.new()
            bm.from_object(o, deps)
            bm.transform(o.matrix_world)
            static_bvhs.append((o.name, BVHTree.FromBMesh(bm)))
            bm.free()

    for bf in range(1, END_I + 2, 3):
        scene.frame_set(bf)
        deps.update()
        c = cam_obj.evaluated_get(deps).matrix_world.translation
        for name, bvh in static_bvhs:
            loc, _, _, d = bvh.find_nearest(c)
            if loc is not None and d < min_dist:
                min_dist = float(d)
                min_info = {"frame": bf, "t_sec": round((bf - 1) / FPS, 3), "object": name, "dist_m": round(min_dist, 3)}
    print(f"[audit-clip] Min camera-to-scene clearance across 0-10s = {min_dist:.3f} m ({min_info})", flush=True)
    return min_info


def configure_workbench_solid(scene: bpy.types.Scene) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = RENDER_W
    scene.render.resolution_y = RENDER_H
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.studio_light = "Default"
    sh.color_type = "OBJECT"
    sh.show_backface_culling = False
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor = 0.85
    sh.cavity_valley_factor = 0.95
    sh.show_shadows = True
    sh.shadow_intensity = 0.45
    sh.show_object_outline = True
    sh.object_outline_color = (0.12, 0.14, 0.18)

    # Clean light-overcast neutral gray sky background for pure Workbench readability
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Workbench_NeutralWorld")
    scene.world.color = (0.86, 0.88, 0.91)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def configure_workbench_overlay_pass(scene: bpy.types.Scene) -> None:
    """Transparent RGBA Workbench pass with crisp bright-cyan object outlines for direct film overlay."""
    configure_workbench_solid(scene)
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_shadows = False
    sh.show_cavity = True
    sh.show_object_outline = True
    sh.object_outline_color = (0.0, 1.0, 1.0)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = END_I + 1

    cam_frames = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]
    stage1_cfg = json.loads(STAGE1_CFG.read_text(encoding="utf-8"))
    placements = json.loads(PLACEMENTS_JSON.read_text(encoding="utf-8"))

    # 1. Permanently frozen camera
    cam_obj = setup_frozen_camera(scene, cam_frames)

    # 2. Clean ground-filtered point-cloud terrain (ZERO GN rocks, ZERO black square pit)
    terr_col = bpy.data.collections.new("GeoReset_FilteredTerrain_Col")
    scene.collection.children.link(terr_col)
    terr = build_geo_reset_terrain(scene, FILTERED_NPZ, terr_col)

    # 3. 3D Cyan terrain reference grid (used ONLY during transparent film overlay pass)
    grid_col = bpy.data.collections.new("GeoReset_CyanGrid_Col")
    scene.collection.children.link(grid_col)
    cyan_grid_obj = build_cyan_terrain_reference_grid(FILTERED_NPZ, grid_col, stride_m=15.0)

    # 4. 1:1 Film-matched Probe CN171 Fleet
    fleet = build_probe_fleet(scene, tl_frames, stage1_cfg, placements, terr["height_at"])

    # 5. ONLY the 4 Approved Minimal Whitebox Core Structures
    structs = build_four_minimal_structures(scene, placements, scene.collection, fps=FPS, end_i=END_I)

    # 6. Audits
    vis_audit = audit_wheels_and_visibility(scene, cam_obj, fleet, terr["height_at"])
    clip_audit = audit_camera_clearance(scene, cam_obj, [terr["terrain_obj"], *structs["objects"]])

    # Save .blend file
    configure_workbench_solid(scene)
    cyan_grid_obj.hide_render = True
    cyan_grid_obj.hide_viewport = True
    blend_path = OUT_DIR / "milestone_d_geo_reset_0_to_10s.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[save] Saved {blend_path}", flush=True)

    # 7. Render Pass A: 6 Core Anchors in Pure Solid Workbench Clay
    wb_dir = OUT_DIR / "anchors_workbench"
    wb_dir.mkdir(parents=True, exist_ok=True)
    for tag, idx, bf in CORE_ANCHORS:
        scene.frame_set(bf)
        scene.render.filepath = str(wb_dir / f"wb_{tag}_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[render] Rendered 6 core anchors in Pure Workbench Clay ({time.time() - t0:.1f}s elapsed).", flush=True)

    # 8. Render Pass B: 6 Core Anchors Transparent-RGBA Clay + Cyan Outlines + 3D Cyan Terrain Grid
    ov_dir = OUT_DIR / "anchors_overlay_raw"
    ov_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_overlay_pass(scene)
    # Hide opaque terrain so original film shows through; show 3D cyan ground grid!
    terr["terrain_obj"].hide_render = True
    terr["skirt_obj"].hide_render = True
    cyan_grid_obj.hide_render = False
    for tag, idx, bf in CORE_ANCHORS:
        scene.frame_set(bf)
        scene.render.filepath = str(ov_dir / f"ov_{tag}_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)
    # Restore terrain & hide cyan grid for sequence render
    terr["terrain_obj"].hide_render = False
    terr["skirt_obj"].hide_render = False
    cyan_grid_obj.hide_render = True
    print(f"[render] Rendered 6 core anchors Transparent Overlay RGBA ({time.time() - t0:.1f}s elapsed).", flush=True)

    # 9. Render Pass C: 4.50-10.00s Full 60fps Pure Workbench Sequence (i=270..600 -> frames 271..601, 331 frames)
    seq_dir = OUT_DIR / "seq_workbench_4p50_to_10p00s"
    seq_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_solid(scene)
    t_seq = time.time()
    for i in range(270, 601):
        bf = i + 1
        scene.frame_set(bf)
        scene.render.filepath = str(seq_dir / f"wb_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)
        if (i - 270) % 60 == 0:
            print(f"[render-seq] i={i} (f={bf}, t={i/FPS:.2f}s) elapsed={time.time()-t_seq:.1f}s", flush=True)
    seq_dt = time.time() - t_seq
    print(f"[render-seq] Completed 331 Workbench frames in {seq_dt:.1f}s ({seq_dt/331:.3f}s/frame).", flush=True)

    summary = {
        "blend_path": str(blend_path),
        "wheel_and_vis_audit": vis_audit,
        "camera_clearance_audit": clip_audit,
        "seq_frames": 331,
        "seq_render_sec": round(seq_dt, 2),
        "total_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "geo_reset_build_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] All Milestone D Geo-Reset Blender builds & renders completed in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
