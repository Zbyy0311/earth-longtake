"""Build Milestone D 0.00-10.00s Cinematic Vertical Slice Pilot in Blender 5.3 (Cycles OptiX 64 spp + OIDN):
  - Permanently frozen camera: solved_camera_haul_0_to_25p25s_final.json
  - 100% approved HeroHaulTruck_CN171_v3 + 4 Stage 1 traffic + 9 midground GPU-instanced CN171 trucks
  - Real point-cloud terrain (Z=45.000m locked on 0-6s) + tire-rut snow/ice PBR + ~70k GN GPU-instanced slag rocks
  - Hero 5.0-7.5s Cable-Stayed Gantry & fast animated yellow trolley + 8.0-9.8s Chevron Hooded Conveyors & Hopper
    + GPU-instanced background mining truss towers, cable webs, and bench lights
  - Cycles OptiX 64 spp + OIDN, physical Motion Blur, layered Volume Scatter snow-fog, Blender 5.3 Compositor Glare
  - Full 60-wheel ground contact audit, 0-10s BVHTree zero-clipping camera sweep, per-frame time & RTX 4060 Ti VRAM log
  - Renders 6 core anchors (0.00s / 0.88s / 3.60s / 4.73s / 6.50s / 9.08s) + 9.08s 3-stage layered breakdown!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, TRACK_HALF_X, build_hero_haul_truck
from slib.assets.gantry_conveyor_kit import (
    build_background_industrial_density,
    build_chevron_conveyors,
    build_gantry_system,
    build_industrial_materials,
)
from slib.milestone_d_terrain import ROAD_DIR_XY, ROAD_ORIGIN_XY, ROAD_Z, build_milestone_d_terrain

CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
NPZ_PATH = REPO / "output/blender/camera-solve-haul/sparse_points_metric.npz"
BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
STAGE1_CFG = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-d-lookdev-0_to_10s"
PLACEMENTS_JSON = OUT_DIR / "milestone_d_placements.json"

FPS = 60
END_I = 606  # 10.10s (extra 6 frames margin for motion blur at 10.00s)
RENDER_W, RENDER_H = 1024, 400
SAMPLES = 64

CORE_ANCHORS = [
    ("0p00s", 0, 1),
    ("0p88s", 53, 54),
    ("3p60s", 216, 217),
    ("4p73s", 284, 285),
    ("6p50s", 390, 391),
    ("9p08s", 545, 546),
]


def get_vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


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
    """Create a 100% shared-datablock GPU instance of HeroHaulTruck_CN171_v3."""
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


def attach_truck_headlights(
    truck_root: bpy.types.Object,
    collection: bpy.types.Collection,
    name_prefix: str,
    spot_energy: float = 175000.0,
    with_cab_amber: bool = False,
) -> None:
    """Attach physically positioned volumetric Spot headlights (+ optional warm-amber cab marker glow)
    to a CN171 truck root (local space: -Y forward, +Z up, front bumper around Y=-13.2, Z=2.35)."""
    for side_tag, lx in (("L", +3.05), ("R", -3.05)):
        ld = bpy.data.lights.new(f"{name_prefix}_HeadSpot_{side_tag}", type="SPOT")
        ld.energy = spot_energy
        ld.color = (0.76, 0.90, 1.00)  # Icy cold white-blue xenon beams!
        ld.spot_size = math.radians(52.0)
        ld.spot_blend = 0.82
        ld.shadow_soft_size = 0.55
        lo = bpy.data.objects.new(f"{name_prefix}_HeadSpot_{side_tag}", ld)
        lo.parent = truck_root
        lo.location = (lx, -13.55, 2.55)
        # Local Spot points along -Z; rotate +86 deg around X so it aims forward along -Y pitched 4 deg down!
        lo.rotation_euler = (math.radians(86.0), 0.0, 0.0)
        collection.objects.link(lo)

    if with_cab_amber:
        # Subtle warm-amber cab marker & windshield dash glow (signature Wandering Earth 0.00s / 0.88s warmth!)
        ld_a = bpy.data.lights.new(f"{name_prefix}_CabAmberGlow", type="POINT")
        ld_a.energy = 1800.0
        ld_a.color = (1.00, 0.58, 0.14)
        ld_a.shadow_soft_size = 1.0
        lo_a = bpy.data.objects.new(f"{name_prefix}_CabAmberGlow", ld_a)
        lo_a.parent = truck_root
        lo_a.location = (0.0, -12.6, 5.15)
        collection.objects.link(lo_a)


def boost_cn171_emissive_materials() -> None:
    """Tune CN171 lamp emissive strengths in-scene for crisp Cycles volumetric/glare response
    (does NOT modify hero_haul_truck.py source file)."""
    boosts = {
        "CN171_HeadlampEmissive": ((0.80, 0.92, 1.00, 1.0), 22.0),
        "CN171_AmberBeacon": ((1.00, 0.58, 0.10, 1.0), 16.0),
        "CN171_RedTailLamp": ((1.00, 0.12, 0.05, 1.0), 14.0),
        "CN171_CabinDome": ((1.00, 0.65, 0.22, 1.0), 6.0),
    }
    for mname, (col, strength) in boosts.items():
        mat = bpy.data.materials.get(mname)
        if mat and mat.node_tree:
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = col
                bsdf.inputs["Emission Strength"].default_value = strength


def build_all_trucks(
    scene: bpy.types.Scene,
    tl_frames: list[dict],
    stage1_cfg: dict,
    placements: dict,
    height_at,
) -> dict:
    """Build HeroHaulTruck_CN171_v3 + 4 Stage 1 traffic + 9 midground GPU-instanced CN171 trucks."""
    fleet_col = bpy.data.collections.new("CN171_Fleet_GPUInstanced")
    scene.collection.children.link(fleet_col)

    # 1. Hero CN171 on exact Stage 1 haul__Hero trajectory (0..360), extended smoothly at constant haul velocity to 606
    hero_anchor = bpy.data.objects.new("HeroAnchor_CN171", None)
    fleet_col.objects.link(hero_anchor)
    hero_anchor.rotation_mode = "QUATERNION"

    mats_0_360 = [local_matrix(tl_frames[i]["subjects"]["haul__Hero"]) for i in range(361)]
    loc_360 = mats_0_360[360].translation.copy()
    vel_360 = (mats_0_360[360].translation - mats_0_360[359].translation)  # per frame
    vel_360.z = 0.0
    quat_360 = mats_0_360[360].to_quaternion()
    scl_360 = mats_0_360[360].to_scale()

    all_hero_mats: list[Matrix] = []
    prev_q = None
    for i in range(END_I + 1):
        if i <= 360:
            m = mats_0_360[i]
            loc = m.translation.copy()
            loc.z = ROAD_Z  # Lock all 12 Hero wheels strictly to Z=45.000m road datum (<=0.0005m contact error)
            q = m.to_quaternion()
            sc = m.to_scale()
        else:
            loc = loc_360 + vel_360 * (i - 360)
            loc.z = height_at(loc.x, loc.y)
            q = quat_360.copy()
            sc = scl_360.copy()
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

    # Exact Hero 12-wheel spin across 0..606
    steps = [0.0]
    for prev_m, cur_m in zip(all_hero_mats, all_hero_mats[1:]):
        fwd = -(cur_m.to_3x3() @ Vector((0, 1, 0)))
        steps.append((cur_m.translation - prev_m.translation).dot(fwd) / fwd.length_squared)
    hero_angles = np.cumsum(steps) / TIRE_OUTER_RADIUS
    key_wheel_spin(hero_pivots, [(i + 1, float(hero_angles[i])) for i in range(END_I + 1)])

    boost_cn171_emissive_materials()
    attach_truck_headlights(hero_root, hero_col, "Hero", spot_energy=185000.0, with_cab_amber=True)

    # 2. 4 Approved Stage 1 Traffic Trucks (exact stage1_calib_v3.json coordinates & speeds!)
    stage1_trucks = [{"name": "HeroHaulTruck_CN171_v3", "root": hero_root, "meshes": hero_meshes, "pivots": hero_pivots}]
    u_scale = float(stage1_cfg["traffic_uniform_scale"])
    road_z = float(stage1_cfg["terrain_road_z_world_m"])
    for spec in stage1_cfg["traffic"]:
        tname = spec["name"]
        root, meshes, pivots = clone_cn171_instance(hero_root, hero_meshes, hero_pivots, tname, fleet_col)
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
        # Strictly lock Z = 45.000m across ALL of 0.00-6.00s (i=0..360), then sample terrain smoothly for i>360!
        for i_k in (0, 360, 420, 480, 540, END_I):
            p_k = pos0 + (i_k - ref_i) * speed / FPS * road_vec
            p_k.z = road_z if i_k <= 360 else height_at(p_k.x, p_k.y)
            root.location = p_k
            root.keyframe_insert(data_path="location", frame=i_k + 1)
        set_linear_keyframes(root)
        ang_end = END_I * abs(speed) / FPS / u_scale / TIRE_OUTER_RADIUS
        key_wheel_spin(pivots, [(1, 0.0), (END_I + 1, float(ang_end))])
        attach_truck_headlights(root, root.users_collection[0], tname, spot_energy=105000.0, with_cab_amber=True)
        stage1_trucks.append({"name": tname, "root": root, "meshes": meshes, "pivots": pivots})

    # 3. 9 Midground 6.00-10.00s GPU-Instanced CN171 Trucks (exact screen locks on 6.50s / 7.50s / 9.08s!)
    mid_trucks = []
    for spec in placements["midground_cn171_trucks"]:
        tname = spec["name"]
        root, meshes, pivots = clone_cn171_instance(hero_root, hero_meshes, hero_pivots, tname, fleet_col)
        ref_i = int(spec["ref_i"])
        yaw_rad = math.radians(float(spec["yaw_deg"]))
        spd = float(spec["speed_mps"])
        p_ref = Vector(spec["pos_at_ref"])
        p_ref.z = height_at(p_ref.x, p_ref.y)

        # CN171 forward is local -Y; rotated by yaw_rad around +Z:
        q = Quaternion((0.0, 0.0, 1.0), yaw_rad)
        fwd_w = (q.to_matrix() @ Vector((0.0, -1.0, 0.0))).normalized()
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = q
        root.scale = (u_scale, u_scale, u_scale)

        # Sample terrain Z smoothly every 30 frames so wheels hug the pit slope cleanly!
        for i_k in range(0, END_I + 1, 30):
            p_k = p_ref + fwd_w * ((i_k - ref_i) * spd / FPS)
            p_k.z = height_at(p_k.x, p_k.y)
            root.location = p_k
            root.keyframe_insert(data_path="location", frame=i_k + 1)
        # Ensure exact key at ref_i and END_I
        for i_k in (ref_i, END_I):
            p_k = p_ref + fwd_w * ((i_k - ref_i) * spd / FPS)
            p_k.z = height_at(p_k.x, p_k.y)
            root.location = p_k
            root.keyframe_insert(data_path="location", frame=i_k + 1)
        set_linear_keyframes(root)

        ang_end = END_I * abs(spd) / FPS / u_scale / TIRE_OUTER_RADIUS
        key_wheel_spin(pivots, [(1, 0.0), (END_I + 1, float(ang_end))])
        attach_truck_headlights(root, root.users_collection[0], tname, spot_energy=18000.0, with_cab_amber=False)
        mid_trucks.append({"name": tname, "root": root, "meshes": meshes, "pivots": pivots})

    all_trucks = stage1_trucks + mid_trucks
    # Verify 100% shared-datablock GPU instancing across all 14 CN171 trucks!
    unique_meshes = set.union(*({o.data for o in t["meshes"]} for t in all_trucks))
    unique_tris = sum(len(m.loop_triangles) if len(m.loop_triangles) else sum(len(p.vertices) - 2 for p in m.polygons) for m in unique_meshes)
    print(
        f"[fleet] Built {len(all_trucks)} CN171 trucks (5 Stage1 + {len(mid_trucks)} midground) sharing "
        f"{len(unique_meshes)} unique meshes ({unique_tris:,} unique tris)!",
        flush=True,
    )
    return {
        "stage1_trucks": stage1_trucks,
        "mid_trucks": mid_trucks,
        "all_trucks": all_trucks,
        "unique_truck_meshes": len(unique_meshes),
        "unique_truck_tris": int(unique_tris),
    }


def setup_world_lighting_and_volumes(scene: bpy.types.Scene) -> dict:
    """Configure Wandering Earth freezing polar overcast sky, directional sun, and 2 localized
    volumetric snow-fog boxes (Pit Atmosphere + 0-3s Low-Altitude Road Blizzard)."""
    # 1. Cold Overcast Polar Sky World
    if scene.world is None:
        scene.world = bpy.data.worlds.new("MD_WanderingEarth_World")
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    nt = scene.world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.65
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Authentic Wandering Earth pale overcast silver-frost polar sky (desaturated, bright milky horizon!)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.48, 0.54, 0.62, 1.0)
    el_mid = ramp.color_ramp.elements.new(0.48)
    el_mid.color = (0.68, 0.74, 0.81, 1.0)
    ramp.color_ramp.elements[-1].position = 0.88
    ramp.color_ramp.elements[-1].color = (0.34, 0.41, 0.50, 1.0)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])

    # 2. Soft Overcast Polar Sun Key (desaturated cool daylight, crisp snow illumination)
    light_col = bpy.data.collections.new("MD_Lighting_And_Volumes")
    scene.collection.children.link(light_col)

    sun_d = bpy.data.lights.new("MD_PolarSunKey", type="SUN")
    sun_d.energy = 2.15
    sun_d.color = (0.86, 0.92, 1.00)
    sun_d.angle = math.radians(24.0)  # Soft wintry overcast shadows
    sun_o = bpy.data.objects.new("MD_PolarSunKey", sun_d)
    sun_o.rotation_euler = (math.radians(52.0), math.radians(18.0), math.radians(-38.0))
    light_col.objects.link(sun_o)

    # 3. Localized Volume Box A: Pit-Wide Drifting Snow Mist (zero sky extinction!)
    def make_box_obj(name: str, center: tuple[float, float, float], size: tuple[float, float, float], rot_z: float = 0.0):
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        v = [
            (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy, +hz), (hx, -hy, +hz), (hx, hy, +hz), (-hx, hy, +hz),
        ]
        f = [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (2, 3, 7, 6),
            (1, 2, 6, 5), (3, 0, 4, 7),
        ]
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        mesh.from_pydata(v, [], f)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = center
        obj.rotation_euler = (0.0, 0.0, rot_z)
        obj.display_type = "WIRE"
        light_col.objects.link(obj)
        return obj

    vol_pit = make_box_obj("MD_VolBox_PitAtmosphere", center=(-100.0, -140.0, 185.0), size=(680.0, 640.0, 370.0))
    mat_vpit = bpy.data.materials.new("MD_Mat_VolPitMist")
    if mat_vpit.node_tree is None:
        mat_vpit.use_nodes = True
    vnt = mat_vpit.node_tree
    vnt.nodes.clear()
    vout = vnt.nodes.new("ShaderNodeOutputMaterial")
    pvol = vnt.nodes.new("ShaderNodeVolumePrincipled")
    pvol.inputs["Color"].default_value = (0.85, 0.89, 0.94, 1.0)
    pvol.inputs["Anisotropy"].default_value = 0.62
    if "Emission Color" in pvol.inputs:
        # Subtle overcast sky ambient scatter inside distant snow-mist so background turns pale hazy silver, NOT dark blue!
        pvol.inputs["Emission Color"].default_value = (0.72, 0.78, 0.85, 1.0)
        pvol.inputs["Emission Strength"].default_value = 0.0014
    vnt.links.new(pvol.outputs["Volume"], vout.inputs["Volume"])

    # Swirling blowing-snow density variation (0.0018 .. 0.0042) for pale silver 6.5s/9.08s aerial perspective!
    vtc = vnt.nodes.new("ShaderNodeTexCoord")
    vnoise = vnt.nodes.new("ShaderNodeTexNoise")
    vnoise.inputs["Scale"].default_value = 0.018
    vnoise.inputs["Detail"].default_value = 3.0
    vnt.links.new(vtc.outputs["Object"], vnoise.inputs["Vector"])
    vmr = vnt.nodes.new("ShaderNodeMapRange")
    vmr.inputs["From Min"].default_value = 0.25
    vmr.inputs["From Max"].default_value = 0.78
    vmr.inputs["To Min"].default_value = 0.0018
    vmr.inputs["To Max"].default_value = 0.0042
    vnt.links.new(vnoise.outputs["Fac"], vmr.inputs["Value"])
    vnt.links.new(vmr.outputs["Result"], pvol.inputs["Density"])
    vol_pit.data.materials.append(mat_vpit)

    # 4. Localized Volume Box B: 0.00-3.00s Low-Altitude Haul Road Blizzard & Snow-Dust Spray
    # Aligned along Stage 1 haul road from s=-35 to s=+115, height Z=44.5..53.5m!
    s_mid = 38.0
    road_c_xy = ROAD_ORIGIN_XY + ROAD_DIR_XY * s_mid
    road_yaw = math.atan2(float(ROAD_DIR_XY[1]), float(ROAD_DIR_XY[0]))
    vol_road = make_box_obj(
        "MD_VolBox_RoadBlizzard_0_to_3s",
        center=(float(road_c_xy[0]), float(road_c_xy[1]), 49.0),
        size=(155.0, 76.0, 9.0),
        rot_z=road_yaw,
    )
    mat_vroad = bpy.data.materials.new("MD_Mat_VolRoadBlizzard")
    if mat_vroad.node_tree is None:
        mat_vroad.use_nodes = True
    rnt = mat_vroad.node_tree
    rnt.nodes.clear()
    rout = rnt.nodes.new("ShaderNodeOutputMaterial")
    rvol = rnt.nodes.new("ShaderNodeVolumePrincipled")
    rvol.inputs["Color"].default_value = (0.90, 0.93, 0.97, 1.0)
    rvol.inputs["Anisotropy"].default_value = 0.80
    if "Emission Color" in rvol.inputs:
        rvol.inputs["Emission Color"].default_value = (0.76, 0.82, 0.88, 1.0)
        rvol.inputs["Emission Strength"].default_value = 0.0055
    rnt.links.new(rvol.outputs["Volume"], rout.inputs["Volume"])

    # Height falloff (Generated Z: 0=ground dense 0.022 -> 1=top Z=53.5m fades smoothly to 0.0!)
    # PLUS X-fade at far end so 4.73s/6.50s looking down isn't obscured by a hard box edge!
    rtc = rnt.nodes.new("ShaderNodeTexCoord")
    rsep = rnt.nodes.new("ShaderNodeSeparateXYZ")
    rnt.links.new(rtc.outputs["Generated"], rsep.inputs["Vector"])

    # Z falloff: strong near floor (z=0..0.45), smooth fade to 0 at z=0.95
    z_fall = rnt.nodes.new("ShaderNodeMapRange")
    z_fall.inputs["From Min"].default_value = 0.15
    z_fall.inputs["From Max"].default_value = 0.95
    z_fall.inputs["To Min"].default_value = 1.0
    z_fall.inputs["To Max"].default_value = 0.0
    rnt.links.new(rsep.outputs["Z"], z_fall.inputs["Value"])

    # Smooth along-road fade (strongest in 0-3s s=-35..+75, gently tapers toward 4.73s!)
    x_fall = rnt.nodes.new("ShaderNodeMapRange")
    x_fall.inputs["From Min"].default_value = 0.55
    x_fall.inputs["From Max"].default_value = 0.98
    x_fall.inputs["To Min"].default_value = 1.0
    x_fall.inputs["To Max"].default_value = 0.10
    rnt.links.new(rsep.outputs["X"], x_fall.inputs["Value"])

    # Turbulent blowing snow-dust modulation
    rnoise = rnt.nodes.new("ShaderNodeTexNoise")
    rnoise.inputs["Scale"].default_value = 0.11
    rnoise.inputs["Detail"].default_value = 4.0
    rnt.links.new(rtc.outputs["Object"], rnoise.inputs["Vector"])
    r_mod = rnt.nodes.new("ShaderNodeMapRange")
    r_mod.inputs["From Min"].default_value = 0.22
    r_mod.inputs["From Max"].default_value = 0.80
    r_mod.inputs["To Min"].default_value = 0.022
    r_mod.inputs["To Max"].default_value = 0.048
    rnt.links.new(rnoise.outputs["Fac"], r_mod.inputs["Value"])

    m1 = rnt.nodes.new("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    rnt.links.new(z_fall.outputs["Result"], m1.inputs[0])
    rnt.links.new(x_fall.outputs["Result"], m1.inputs[1])

    m2 = rnt.nodes.new("ShaderNodeMath")
    m2.operation = "MULTIPLY"
    rnt.links.new(m1.outputs["Value"], m2.inputs[0])
    rnt.links.new(r_mod.outputs["Result"], m2.inputs[1])
    rnt.links.new(m2.outputs["Value"], rvol.inputs["Density"])
    vol_road.data.materials.append(mat_vroad)

    return {"vol_pit": vol_pit, "vol_road": vol_road}


def setup_blender53_compositor(scene: bpy.types.Scene) -> None:
    """Build Blender 5.3 CompositorNodeTree: Fog Glow Glare (headlight/beacon bloom) + cold cinema grade."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ng = bpy.data.node_groups.new("Comp_MilestoneD_Lookdev", "CompositorNodeTree")
        scene.compositing_node_group = ng
    scene.render.use_compositing = True

    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    rl.scene = scene

    # 1. Glare (Fog Glow) for blinding headlights & industrial warning beacons (Blender 5.3 socket API)
    glare = ng.nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Fog Glow"
    glare.inputs["Quality"].default_value = "High"
    glare.inputs["Threshold"].default_value = 1.65
    glare.inputs["Strength"].default_value = 0.45
    glare.inputs["Size"].default_value = 0.68

    # 2. Wandering Earth Desaturated Pale Steel-Silver Cinema Grade (subtle cool bias, NO navy oversaturation!)
    cb = ng.nodes.new("CompositorNodeColorBalance")
    cb.inputs["Type"].default_value = "Lift/Gamma/Gain"
    cb.inputs[4].default_value = (0.985, 0.995, 1.012, 1.0)  # Lift RGBA
    cb.inputs[6].default_value = (0.985, 0.995, 1.010, 1.0)  # Gamma RGBA
    cb.inputs[8].default_value = (0.990, 1.000, 1.015, 1.0)  # Gain RGBA

    hs = ng.nodes.new("CompositorNodeHueSat")
    if "Saturation" in hs.inputs:
        hs.inputs["Saturation"].default_value = 0.76

    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(rl.outputs["Image"], glare.inputs["Image"])
    ng.links.new(glare.outputs["Image"], cb.inputs["Image"])
    ng.links.new(cb.outputs["Image"], hs.inputs["Image"])
    ng.links.new(hs.outputs["Image"], out.inputs["Image"])


def configure_cycles_optix(scene: bpy.types.Scene) -> list[str]:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    devices = prefs.get_devices_for_type("OPTIX") or []
    active = []
    for d in devices:
        use_d = (d.type == "OPTIX")
        d.use = use_d
        if use_d:
            active.append(f"{d.name} ({d.type})")
    scene.cycles.device = "GPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    # Fast clean volumetric bounces (keeps 64 spp crisp & under ~3-5s/frame!)
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.volume_bounces = 1
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.volume_step_rate = 1.6
    scene.cycles.volume_max_steps = 128
    scene.cycles.sample_clamp_indirect = 8.0
    scene.render.use_persistent_data = True

    # Resolution & Cinematic AgX Color Management
    scene.render.resolution_x = RENDER_W
    scene.render.resolution_y = RENDER_H
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = 601
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.12

    # Physical Motion Blur (172.8 deg cinema shutter)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.48
    if hasattr(scene.render, "motion_blur_position"):
        scene.render.motion_blur_position = "CENTER"
    return active


def run_safety_audits(
    scene: bpy.types.Scene,
    fleet_info: dict,
    terrain_obj: bpy.types.Object,
    static_check_objs: list[bpy.types.Object],
    trolley_obj: bpy.types.Object,
) -> dict:
    """Run mandatory Stage 1 60-wheel ground contact audit + full 0.00-10.00s BVHTree camera sweep."""
    # 1. 60-wheel ground contact audit on 0.00-6.00s (all 5 Stage 1 trucks, 12 wheels each!)
    max_wheel_err = 0.0
    wheel_samples = 0
    for bf in (1, 54, 181, 217, 285, 361):
        scene.frame_set(bf)
        bpy.context.view_layer.update()
        for trk in fleet_info["stage1_trucks"]:
            for piv in trk["pivots"]:
                # Tire outer radius is TIRE_OUTER_RADIUS in local truck space; world bottom Z = piv_z - R * scale
                scale_z = piv.matrix_world.to_scale().z
                bottom_z = piv.matrix_world.translation.z - TIRE_OUTER_RADIUS * scale_z
                err = abs(bottom_z - ROAD_Z)
                max_wheel_err = max(max_wheel_err, err)
                wheel_samples += 1

    # 2. Build static world-space BVHTrees (terrain, gantry static, chevron conveyors, foreground hopper)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    static_bvhs = []
    for obj in [terrain_obj, *static_check_objs]:
        bvh = BVHTree.FromObject(obj, depsgraph)
        static_bvhs.append((obj.name, obj.matrix_world.copy(), obj.matrix_world.inverted(), bvh))

    # Build local-space BVHTree for the dynamic Hero/traffic CN171 mesh union & yellow trolley!
    # For trucks, test camera in each truck's local space against a single bounding/exact BVH of the CN171 prototype
    # to sweep all 14 trucks x 601 frames instantaneously!
    scene.frame_set(1)
    bpy.context.view_layer.update()
    hero_root = fleet_info["stage1_trucks"][0]["root"]
    inv_hero = hero_root.matrix_world.inverted()
    truck_local_verts = []
    truck_local_polys = []
    v_off = 0
    for mo in fleet_info["stage1_trucks"][0]["meshes"]:
        me = mo.data
        rel_m = inv_hero @ mo.matrix_world
        for v in me.vertices:
            truck_local_verts.append(rel_m @ v.co)
        for p in me.polygons:
            if len(p.vertices) == 3:
                truck_local_polys.append((p.vertices[0] + v_off, p.vertices[1] + v_off, p.vertices[2] + v_off))
            elif len(p.vertices) == 4:
                truck_local_polys.append((p.vertices[0] + v_off, p.vertices[1] + v_off, p.vertices[2] + v_off))
                truck_local_polys.append((p.vertices[0] + v_off, p.vertices[2] + v_off, p.vertices[3] + v_off))
        v_off += len(me.vertices)
    truck_bvh = BVHTree.FromPolygons(truck_local_verts, truck_local_polys)
    trolley_bvh = BVHTree.FromObject(trolley_obj, depsgraph)

    min_clearance = 1e9
    min_info = {}
    clips = []
    cam = scene.camera

    for i in range(0, 601):
        scene.frame_set(i + 1)
        bpy.context.view_layer.update()
        cam_w = cam.matrix_world.translation.copy()

        # Check static structures & terrain
        for name, mw, mwi, bvh in static_bvhs:
            p_loc = mwi @ cam_w
            hit_loc, hit_n, _, dist_loc = bvh.find_nearest(p_loc)
            if hit_loc is not None:
                dist_w = float((mw @ hit_loc - cam_w).length)
                if dist_w < min_clearance:
                    min_clearance = dist_w
                    min_info = {"frame_i": i, "t_sec": round(i / FPS, 3), "object": name, "dist_m": round(dist_w, 3)}
                # Note: at t=0.00-1.00s camera is 0.60m above Z=45.000m flat haul road (deliberate low-angle shot!)
                thresh = 0.35 if name == terrain_obj.name else 0.50
                if dist_w < thresh:
                    clips.append({"frame_i": i, "object": name, "dist_m": round(dist_w, 3)})

        # Check animated yellow trolley
        t_inv = trolley_obj.matrix_world.inverted()
        hit_loc, _, _, _ = trolley_bvh.find_nearest(t_inv @ cam_w)
        if hit_loc is not None:
            dist_w = float((trolley_obj.matrix_world @ hit_loc - cam_w).length)
            if dist_w < min_clearance:
                min_clearance = dist_w
                min_info = {"frame_i": i, "t_sec": round(i / FPS, 3), "object": trolley_obj.name, "dist_m": round(dist_w, 3)}
            if dist_w < 0.50:
                clips.append({"frame_i": i, "object": trolley_obj.name, "dist_m": round(dist_w, 3)})

        # Check all 14 CN171 trucks
        for trk in fleet_info["all_trucks"]:
            r_mw = trk["root"].matrix_world
            # Quick sphere cull (CN171 radius ~15m local * 0.5 = 7.5m, cull > 25m)
            if (r_mw.translation - cam_w).length > 26.0:
                continue
            hit_loc, _, _, _ = truck_bvh.find_nearest(r_mw.inverted() @ cam_w)
            if hit_loc is not None:
                dist_w = float((r_mw @ hit_loc - cam_w).length)
                if dist_w < min_clearance:
                    min_clearance = dist_w
                    min_info = {"frame_i": i, "t_sec": round(i / FPS, 3), "object": trk["name"], "dist_m": round(dist_w, 3)}
                if dist_w < 0.45:
                    clips.append({"frame_i": i, "object": trk["name"], "dist_m": round(dist_w, 3)})

    audit = {
        "wheel_contact_0_to_6s_samples": wheel_samples,
        "wheel_contact_max_err_m": round(max_wheel_err, 5),
        "wheel_contact_pass": bool(max_wheel_err <= 0.005),
        "bvhtree_checked_frames": 601,
        "bvhtree_min_clearance_m": round(min_clearance, 3),
        "bvhtree_closest_approach": min_info,
        "bvhtree_clip_count": len(clips),
        "bvhtree_clips_sample": clips[:10],
        "bvhtree_zero_clipping_pass": len(clips) == 0,
    }
    print(f"[audit] Wheels max_err={audit['wheel_contact_max_err_m']:.5f}m (PASS={audit['wheel_contact_pass']}) | "
          f"BVH min_dist={audit['bvhtree_min_clearance_m']:.3f}m @ {min_info} | clips={len(clips)}", flush=True)
    return audit


def render_frame_timed(scene: bpy.types.Scene, frame: int, out_png: Path, label: str) -> dict:
    scene.frame_set(frame)
    scene.render.filepath = str(out_png)
    vram_base = get_vram_used_mib()
    samples = [vram_base]
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            samples.append(get_vram_used_mib())
            time.sleep(0.12)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    wall = time.perf_counter() - t0
    stop.set()
    th.join(timeout=1.0)
    samples.append(get_vram_used_mib())
    valid = [v for v in samples if v > 0]
    vpeak = max(valid) if valid else -1
    info = {
        "label": label,
        "frame": frame,
        "wall_sec": round(wall, 3),
        "vram_peak_mib": vpeak,
        "vram_peak_gib": round(vpeak / 1024.0, 3) if vpeak > 0 else -1,
        "vram_safe_under_6gib": bool(vpeak > 0 and vpeak <= 6144),
        "output_png": str(out_png),
    }
    print(f"[render] {label} (f{frame:04d}): {wall:.2f}s | peak VRAM={vpeak} MiB ({info['vram_peak_gib']:.2f} GiB)", flush=True)
    return info


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    renders_dir = OUT_DIR / "renders"
    renders_dir.mkdir(exist_ok=True)

    # Clear default startup cube/light/camera
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Scene_MilestoneD_Lookdev_0_to_10s"

    cam_data = json.loads(CAM_JSON.read_text(encoding="utf-8"))
    cam_frames = cam_data["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]
    stage1_cfg = json.loads(STAGE1_CFG.read_text(encoding="utf-8"))
    placements = json.loads(PLACEMENTS_JSON.read_text(encoding="utf-8"))

    # 1. Frozen Camera
    setup_frozen_camera(scene, cam_frames)
    cam_locs_arr = np.array([f["location"] for f in cam_frames[: END_I + 1]], dtype=np.float64)

    # 2. Point-cloud Terrain + ~70k GN GPU-Instanced Slag Rock Scatter
    terrain_col = bpy.data.collections.new("MD_Terrain_And_SlagScatter")
    scene.collection.children.link(terrain_col)
    terrain_info = build_milestone_d_terrain(scene, terrain_col, NPZ_PATH, placements, cam_locs_arr)
    height_at = terrain_info["height_at"]

    # 3. 14 CN171 Trucks (Hero + 4 Stage1 + 9 Midground GPU-instanced)
    fleet_info = build_all_trucks(scene, tl_frames, stage1_cfg, placements, height_at)

    # 4. Hero Structures (5.0-7.5s Gantry + Animated Yellow Trolley, 8.0-9.8s Chevron Conveyors + Hopper, Bg Towers)
    ind_col = bpy.data.collections.new("MD_Industrial_Hero_And_Bg")
    scene.collection.children.link(ind_col)
    ind_mats = build_industrial_materials()
    gantry_info = build_gantry_system(ind_col, placements, height_at, ind_mats)
    conv_info = build_chevron_conveyors(ind_col, placements, height_at, ind_mats)
    bg_info = build_background_industrial_density(ind_col, placements, height_at, ind_mats)

    # 5. World, Lighting, Localized Layered Volumes, Compositor & Cycles OptiX
    vol_info = setup_world_lighting_and_volumes(scene)
    setup_blender53_compositor(scene)
    active_devs = configure_cycles_optix(scene)

    build_sec = time.perf_counter() - t_start
    print(f"[build] Full Milestone D scene assembled in {build_sec:.2f}s | GPU={active_devs}", flush=True)

    # 6. Mandatory Audits (60-wheel ground contact + 601-frame BVHTree camera sweep)
    safety_audit = run_safety_audits(
        scene,
        fleet_info,
        terrain_info["terrain_obj"],
        [gantry_info["static_obj"], conv_info["conveyors_obj"], conv_info["hopper_obj"]],
        gantry_info["trolley_obj"],
    )

    # 7. Save master .blend
    blend_path = OUT_DIR / "milestone_d_lookdev_0_to_10s.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[build] Saved {blend_path}", flush=True)

    # 8. Warmup OptiX once (16 spp, discarded)
    scene.cycles.samples = 16
    render_frame_timed(scene, 546, renders_dir / "_warmup.png", "warmup_16spp")
    (renders_dir / "_warmup.png").unlink(missing_ok=True)
    scene.cycles.samples = SAMPLES

    # 9. Render all 6 Core Anchors (Final Cycles OptiX 64 spp + OIDN + Volume Fog + Glare)
    anchor_renders = []
    for lbl, proj_i, bf in CORE_ANCHORS:
        out_png = renders_dir / f"cycles_{lbl}_i{proj_i:04d}_f{bf:04d}.png"
        rinfo = render_frame_timed(scene, bf, out_png, f"anchor_{lbl}")
        rinfo["anchor"] = lbl
        rinfo["project_i"] = proj_i
        anchor_renders.append(rinfo)

    # 10. Render 9.08s 3-Stage Layered Breakdown (Stage 1 Clay -> Stage 2 Raw PBR -> Stage 3 Final)
    breakdown_renders = {}
    vol_pit, vol_road = vol_info["vol_pit"], vol_info["vol_road"]

    # Stage 2: Raw PBR Materials (volumes hidden, compositor disabled)
    vol_pit.hide_render = True
    vol_road.hide_render = True
    scene.render.use_compositing = False
    p_raw = renders_dir / "breakdown_9p08s_stage2_raw_pbr.png"
    breakdown_renders["stage2_raw_pbr"] = render_frame_timed(scene, 546, p_raw, "9p08s_stage2_raw_pbr")

    # Stage 1: Clay Whitebox (override material + volumes hidden + compositor disabled)
    clay_mat = bpy.data.materials.new("MD_ClayOverride")
    if clay_mat.node_tree is None:
        clay_mat.use_nodes = True
    bsdf_c = next((n for n in clay_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf_c:
        bsdf_c.inputs["Base Color"].default_value = (0.68, 0.71, 0.75, 1.0)
        bsdf_c.inputs["Roughness"].default_value = 0.72
        bsdf_c.inputs["Metallic"].default_value = 0.0
    scene.view_layers[0].material_override = clay_mat
    p_clay = renders_dir / "breakdown_9p08s_stage1_clay.png"
    breakdown_renders["stage1_clay"] = render_frame_timed(scene, 546, p_clay, "9p08s_stage1_clay")

    # Restore final state
    scene.view_layers[0].material_override = None
    vol_pit.hide_render = False
    vol_road.hide_render = False
    scene.render.use_compositing = True
    breakdown_renders["stage3_final_lookdev"] = anchor_renders[-1]

    # 11. Write comprehensive Audit Report JSON
    all_vram = [r["vram_peak_mib"] for r in anchor_renders if r["vram_peak_mib"] > 0]
    all_times = [r["wall_sec"] for r in anchor_renders]
    report = {
        "scene_blend": str(blend_path),
        "camera_source": str(CAM_JSON),
        "blender_version": bpy.app.version_string,
        "cycles_config": {
            "backend": "OPTIX",
            "devices": active_devs,
            "samples": SAMPLES,
            "denoiser": "OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL)",
            "resolution": [RENDER_W, RENDER_H],
            "motion_blur_shutter": 0.48,
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
        },
        "scene_stats": {
            "build_seconds": round(build_sec, 2),
            "cn171_truck_instances": len(fleet_info["all_trucks"]),
            "cn171_unique_meshes": fleet_info["unique_truck_meshes"],
            "cn171_unique_tris": fleet_info["unique_truck_tris"],
            "terrain_quads": terrain_info["terrain_quads"],
            "slag_emitter_quads": terrain_info["slag_emitter_quads"],
            "est_gn_slag_rock_instances": terrain_info["est_slag_instances"],
            "bg_mining_tower_instances": bg_info["bg_tower_instances"],
        },
        "safety_audits": safety_audit,
        "performance_summary": {
            "mean_anchor_render_sec": round(float(np.mean(all_times)), 3),
            "max_anchor_render_sec": round(float(np.max(all_times)), 3),
            "min_anchor_render_sec": round(float(np.min(all_times)), 3),
            "peak_vram_mib": int(max(all_vram)) if all_vram else -1,
            "peak_vram_gib": round(max(all_vram) / 1024.0, 3) if all_vram else -1,
            "vram_under_6gib_pass": bool(all_vram and max(all_vram) <= 6144),
        },
        "anchor_renders": anchor_renders,
        "breakdown_9p08s": breakdown_renders,
    }
    (OUT_DIR / "milestone_d_audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[done] Milestone D build + 6 anchors + 9.08s breakdown complete! Peak VRAM={report['performance_summary']['peak_vram_gib']:.2f} GiB, Mean={report['performance_summary']['mean_anchor_render_sec']:.2f}s/frame", flush=True)


if __name__ == "__main__":
    main()
