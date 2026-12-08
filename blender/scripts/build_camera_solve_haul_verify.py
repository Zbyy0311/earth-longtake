"""Build and render the Blender 5.3 Camera-Solve Wireframe Reference Verification Scene
for Haul 4.50-25.25s (`output/blender/camera-solve-haul/`).

Strictly contains ONLY pure geometric verification layers (ZERO gray boxes):
  1. 5 Tiered Ground Reference Grids fitted directly to high-stability sparse 3D points
     (including Z=45.000m Main Haul Road Grid and Elevated Corridor Deck Grid).
  2. 7 Core 3D Landmark Crosshair Rigs (Empty + 3D wireframe crosshair & target rings).
  3. 1,655 evenly-distributed ultra-stable 3D sparse track markers.
  4. Approved HeroHaulTruck_CN171_v3 (strictly visible on 0.00-6.00s only for metric
     scale & tire-on-Z=45m verification).

Modes:
  --mode anchors  Build & save .blend, render 12 anchor RGBA overlays (920x360),
                  composite onto original film frames, and emit 12-anchor montage sheet.
  --mode full     Also render 1,245-frame 1024x400 RGBA Workbench overlay sequence
                  for 4.50-25.25s (i=270..1514, Blender frames 271..1515).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, build_hero_haul_truck

OUT_DIR = REPO / "output/blender/camera-solve-haul"
CAM_JSON = OUT_DIR / "solved_camera_haul_0_to_25p25s.json"
LM_GRID_JSON = OUT_DIR / "landmarks_and_grids.json"
PTS_SUBSET_NPZ = OUT_DIR / "sparse_points_display_subset.npz"
BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
FRAMES_24_DIR = OUT_DIR / "frames_24fps"

FPS = 60
SRC_FPS = 24
ANCHOR_W, ANCHOR_H = 920, 360
SEQ_W, SEQ_H = 1024, 400
SEQ_START_I = 270   # 4.500s -> Blender frame 271
SEQ_COUNT = 1245    # [270, 1515) -> 4.50..25.25s -> Blender frames 271..1515

ANCHORS_12 = (
    ("4p73s", 284, "Main Haul Road + Hero CN171 Scale (Z=45m)"),
    ("6p50s", 390, "End of C2 Seam Blend -> Pure SfM Lock"),
    ("9p08s", 545, "9s Chevron Conveyor Apex & Pit Wall"),
    ("11p00s", 660, "11s Deep Mine Pit Floor & Terraces"),
    ("12p50s", 750, "12.5s Midground Bucket-Wheel Excavator"),
    ("14p08s", 845, "14.1s Excavator + Stepped Rotunda Entry"),
    ("14p87s", 892, "14.9s Stepped Circular Rotunda & Cantilever"),
    ("15p50s", 930, "15.5s Close Pass Past Triple Bucket Wheel"),
    ("16p50s", 990, "16.5s Triple Bucket Wheel Orbit"),
    ("19p50s", 1170, "19.5s Elevated Corridor Entry"),
    ("20p50s", 1230, "20.5s Elevated Corridor Centerline Axis"),
    ("24p50s", 1470, "24.5s Thick Cloud Fog Tail (Extrapolated)"),
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("anchors", "full"), default="anchors")
    return p.parse_args(argv)


def clear_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Scene_Haul_CameraSolve_Verify"
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = 1516
    return scene


def set_linear_fcurves(id_block) -> None:
    ad = getattr(id_block, "animation_data", None)
    if not ad or not ad.action:
        return
    action = ad.action
    # Blender 5.x layered action support + legacy fcurves fallback
    fcurves = []
    if hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    fcurves.extend(bag.fcurves)
    elif hasattr(action, "fcurves"):
        fcurves.extend(action.fcurves)
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def add_prism_segment(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, radius: float) -> None:
    """Add a lightweight 4-sided 3D prism tube between p0 and p1 for crisp Workbench wireframe rendering."""
    d = p1 - p0
    length = d.length
    if length < 1e-5:
        return
    z = d / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(z.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    x = z.cross(ref).normalized() * radius
    y = z.cross(x).normalized() * radius
    v0 = [bm.verts.new(p0 + x), bm.verts.new(p0 + y), bm.verts.new(p0 - x), bm.verts.new(p0 - y)]
    v1 = [bm.verts.new(p1 + x), bm.verts.new(p1 + y), bm.verts.new(p1 - x), bm.verts.new(p1 - y)]
    for k in range(4):
        kn = (k + 1) % 4
        bm.faces.new((v0[k], v0[kn], v1[kn], v1[k]))


def add_octahedron(bm: bmesh.types.BMesh, center: Vector, radius: float) -> None:
    v_px = bm.verts.new(center + Vector((radius, 0.0, 0.0)))
    v_nx = bm.verts.new(center + Vector((-radius, 0.0, 0.0)))
    v_py = bm.verts.new(center + Vector((0.0, radius, 0.0)))
    v_ny = bm.verts.new(center + Vector((0.0, -radius, 0.0)))
    v_pz = bm.verts.new(center + Vector((0.0, 0.0, radius)))
    v_nz = bm.verts.new(center + Vector((0.0, 0.0, -radius)))
    for a, b in ((v_px, v_py), (v_py, v_nx), (v_nx, v_ny), (v_ny, v_px)):
        bm.faces.new((a, b, v_pz))
        bm.faces.new((b, a, v_nz))


def make_flat_material(name: str, rgba: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = rgba
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = rgba
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def build_reference_grids(scene: bpy.types.Scene, grids_spec: list[dict], cams: list[dict]) -> bpy.types.Collection:
    col = bpy.data.collections.new("Reference_Ground_Grids")
    scene.collection.children.link(col)

    for g in grids_spec:
        bm = bmesh.new()
        origin = Vector(g["origin"])
        u_ax = Vector(g["u_axis"]).normalized()
        v_ax = Vector(g["v_axis"]).normalized()
        u0, u1 = g["u_range_m"]
        v0, v1 = g["v_range_m"]
        step = float(g["cell_size_m"])

        # Estimate representative viewing distance at mid-time of grid for ideal 1.5-2px line width
        t_mid = 0.5 * (g["time_window_sec"][0] + g["time_window_sec"][1])
        i_mid = min(len(cams) - 1, max(0, int(round(t_mid * FPS))))
        dist = max(18.0, (origin - Vector(cams[i_mid]["location"])).length)
        r_minor = max(0.032, min(0.32, dist * 0.00105))
        r_major = r_minor * 1.55

        # Lines along V (varying u)
        nu = int(round((u1 - u0) / step))
        nv = int(round((v1 - v0) / step))
        for ku in range(nu + 1):
            u = u0 + ku * step
            rad = r_major if (ku % 5 == 0 or ku in (0, nu)) else r_minor
            p0 = origin + u_ax * u + v_ax * v0
            p1 = origin + u_ax * u + v_ax * v1
            add_prism_segment(bm, p0, p1, rad)
        for kv in range(nv + 1):
            v = v0 + kv * step
            rad = r_major if (kv % 5 == 0 or kv in (0, nv)) else r_minor
            p0 = origin + u_ax * u0 + v_ax * v
            p1 = origin + u_ax * u1 + v_ax * v
            add_prism_segment(bm, p0, p1, rad)

        mesh = bpy.data.meshes.new(g["name"])
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(g["name"], mesh)
        col.objects.link(obj)
        rgba = tuple(float(c) for c in g["color_rgba"])
        obj.color = rgba
        obj.data.materials.append(make_flat_material(f"Mat_{g['name']}", rgba))

    return col


def build_landmark_crosshairs(scene: bpy.types.Scene, landmarks_spec: list[dict], cams: list[dict]) -> bpy.types.Collection:
    col = bpy.data.collections.new("Landmark_3D_Crosshairs")
    scene.collection.children.link(col)

    for lm in landmarks_spec:
        pos = Vector(lm["position"])
        n = Vector(lm["normal"]).normalized()
        rad = float(lm["radius_m"])
        rgba = tuple(float(c) for c in lm["color_rgba"])

        # 1. Official Blender Empty at exact landmark 3D position
        emp = bpy.data.objects.new(f"Empty_{lm['name']}", None)
        emp.empty_display_type = "PLAIN_AXES"
        emp.empty_display_size = rad * 0.6
        emp.location = pos
        col.objects.link(emp)

        # 2. High-visibility 3D Wireframe Crosshair + Target Ring + Vertical Plumb Ruler
        ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        tx = n.cross(ref).normalized()
        ty = n.cross(tx).normalized()

        dist = max(16.0, float(lm.get("verified_depth_m", 60.0)))
        bar_r = max(0.055, min(0.50, dist * 0.0024))

        bm = bmesh.new()
        # 3D orthogonal crosshair arms in local frame
        add_prism_segment(bm, -tx * rad, tx * rad, bar_r)
        add_prism_segment(bm, -ty * rad, ty * rad, bar_r)
        add_prism_segment(bm, Vector((0, 0, 0)), n * (rad * 1.25), bar_r * 1.15)
        add_prism_segment(bm, -n * (rad * 0.35), Vector((0, 0, 0)), bar_r * 0.8)

        # Target ring around crosshair (16 segments)
        ring_r = rad * 0.55
        n_seg = 16
        for k in range(n_seg):
            a0 = 2.0 * math.pi * k / n_seg
            a1 = 2.0 * math.pi * (k + 1) / n_seg
            p0 = tx * (ring_r * math.cos(a0)) + ty * (ring_r * math.sin(a0))
            p1 = tx * (ring_r * math.cos(a1)) + ty * (ring_r * math.sin(a1))
            add_prism_segment(bm, p0, p1, bar_r * 0.85)

        # Special centerline axis ruler for Elevated Corridor Landmark #7
        if "axis_dir" in lm:
            ax = Vector(lm["axis_dir"]).normalized()
            ax_side = n.cross(ax).normalized()
            half_l = float(lm.get("axis_half_length_m", 95.0))
            add_prism_segment(bm, -ax * half_l, ax * half_l, bar_r * 1.35)
            # Crossbar station ticks every 15m along corridor axis
            for s in np.arange(-half_l, half_l + 1.0, 15.0):
                c_pt = ax * float(s)
                add_prism_segment(bm, c_pt - ax_side * 6.0, c_pt + ax_side * 6.0, bar_r * 0.9)

        mesh = bpy.data.meshes.new(f"Crosshair_{lm['name']}")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"Crosshair_{lm['name']}", mesh)
        obj.parent = emp
        col.objects.link(obj)
        obj.color = rgba
        obj.data.materials.append(make_flat_material(f"Mat_{lm['name']}", rgba))

    return col


def build_sparse_point_markers(scene: bpy.types.Scene, cams: list[dict]) -> bpy.types.Object:
    col = bpy.data.collections.new("Sparse_3D_TrackPoints")
    scene.collection.children.link(col)

    npz = np.load(PTS_SUBSET_NPZ)
    xyz = npz["xyz"].astype(np.float64)
    src_min = npz["src_min"]
    src_max = npz["src_max"]

    bm = bmesh.new()
    for k in range(len(xyz)):
        pt = Vector(xyz[k])
        # Compute viewing distance at midpoint of this point's visibility track -> crisp ~2.5px 3D diamond!
        s_mid = 0.5 * (float(src_min[k]) + float(src_max[k]))
        i_mid = min(len(cams) - 1, max(0, int(round((s_mid / SRC_FPS) * FPS))))
        dist = max(12.0, (pt - Vector(cams[i_mid]["location"])).length)
        r = max(0.075, min(1.45, dist * 0.0038))
        add_octahedron(bm, pt, r)

    mesh = bpy.data.meshes.new("SparseTrackPoints_3D_Markers")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("SparseTrackPoints_3D_Markers", mesh)
    col.objects.link(obj)
    rgba = (1.0, 0.25, 0.15, 1.0)  # Bright red-orange high-contrast track points!
    obj.color = rgba
    obj.data.materials.append(make_flat_material("Mat_SparseTrackPoints", rgba))
    return obj


def build_stage1_hero_truck(scene: bpy.types.Scene, tl_frames: list[dict]) -> bpy.types.Object:
    """Mount approved HeroHaulTruck_CN171_v3 strictly on frames 1..360 (0.00-6.00s) for scale verification."""
    col = bpy.data.collections.new("HeroHaulTruck_CN171_v3_Verify")
    scene.collection.children.link(col)

    anchor = bpy.data.objects.new("Anchor_HeroHaulTruck_Stage1", None)
    anchor.rotation_mode = "QUATERNION"
    col.objects.link(anchor)

    built = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=col, parent=anchor)
    root = built["root"]
    pivots = tuple(built["parts"]["spin_pivots"])

    # Keyframe anchor world transform on frames 1..360 (i=0..359)
    n_s1 = 360
    matrices = []
    prev_q = None
    for i in range(n_s1):
        m = Matrix(np.asarray(tl_frames[i]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4).tolist())
        matrices.append(m)
        loc, rot, sca = m.decompose()
        if prev_q is not None and prev_q.dot(rot) < 0.0:
            rot = -rot
        prev_q = rot
        f = i + 1
        anchor.location = loc
        anchor.rotation_quaternion = rot
        anchor.scale = sca
        anchor.keyframe_insert("location", frame=f)
        anchor.keyframe_insert("rotation_quaternion", frame=f)
        anchor.keyframe_insert("scale", frame=f)
    set_linear_fcurves(anchor)

    # Exact 12-wheel spin on frames 1..360
    steps = [0.0]
    for prev_m, cur_m in zip(matrices, matrices[1:]):
        fwd = -(cur_m.to_3x3() @ Vector((0.0, 1.0, 0.0)))
        steps.append(float((cur_m.translation - prev_m.translation).dot(fwd) / fwd.length_squared))
    angles = np.cumsum(steps) / TIRE_OUTER_RADIUS
    for piv in pivots:
        piv.rotation_mode = "XYZ"
        for i, ang in enumerate(angles):
            piv.rotation_euler.x = float(ang)
            piv.keyframe_insert("rotation_euler", index=0, frame=i + 1)
        set_linear_fcurves(piv)

    # Style Hero meshes crisp bright white-blue for overlay visibility & hide strictly after frame 360!
    for obj in (root, *root.children_recursive):
        if obj.type == "MESH":
            obj.color = (0.88, 0.96, 1.0, 0.72)
        obj.hide_render = False
        obj.hide_viewport = False
        obj.keyframe_insert("hide_render", frame=1)
        obj.keyframe_insert("hide_viewport", frame=1)
        obj.keyframe_insert("hide_render", frame=360)
        obj.keyframe_insert("hide_viewport", frame=360)
        obj.hide_render = True
        obj.hide_viewport = True
        obj.keyframe_insert("hide_render", frame=361)
        obj.keyframe_insert("hide_viewport", frame=361)
    return root


def build_solved_camera(scene: bpy.types.Scene, cams: list[dict]) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Cam_Haul_Solved")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("Cam_Haul_Solved", cam_data)
    cam_obj.rotation_mode = "QUATERNION"
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    prev_q = None
    for row in cams:
        f = int(row["frame"])
        q = Quaternion(row["quaternion_wxyz"]).normalized()
        if prev_q is not None and prev_q.dot(q) < 0.0:
            q = -q
        prev_q = q
        cam_obj.location = Vector(row["location"])
        cam_obj.rotation_quaternion = q
        cam_obj.keyframe_insert("location", frame=f)
        cam_obj.keyframe_insert("rotation_quaternion", frame=f)

        cam_data.lens = float(row["lens"])
        cam_data.shift_x = float(row["shift_x"])
        cam_data.shift_y = float(row["shift_y"])
        cam_data.clip_start = float(row["clip_start"])
        cam_data.clip_end = float(row["clip_end"])
        cam_data.keyframe_insert("lens", frame=f)
        cam_data.keyframe_insert("shift_x", frame=f)
        cam_data.keyframe_insert("shift_y", frame=f)
        cam_data.keyframe_insert("clip_start", frame=f)
        cam_data.keyframe_insert("clip_end", frame=f)

    set_linear_fcurves(cam_obj)
    set_linear_fcurves(cam_data)
    return cam_obj


def configure_workbench_overlay(scene: bpy.types.Scene, w: int, h: int) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "FLAT"
    scene.display.shading.color_type = "OBJECT"
    scene.display.shading.show_backface_culling = False
    scene.display.shading.show_xray = False
    scene.display.shading.show_shadows = False
    scene.display.shading.show_cavity = False
    scene.render.film_transparent = True
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    cam_payload = json.loads(CAM_JSON.read_text(encoding="utf-8"))
    cams = cam_payload["frames"]
    lm_grid = json.loads(LM_GRID_JSON.read_text(encoding="utf-8"))
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]

    scene = clear_scene()
    build_solved_camera(scene, cams)
    build_reference_grids(scene, lm_grid["grids"], cams)
    build_landmark_crosshairs(scene, lm_grid["landmarks"], cams)
    build_sparse_point_markers(scene, cams)
    build_stage1_hero_truck(scene, tl_frames)

    blend_path = OUT_DIR / "camera_solve_haul_verify.blend"
    bpy.context.preferences.filepaths.save_version = 0
    scene.frame_set(285)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[blender] Built & saved {blend_path} in {time.perf_counter()-t0:.2f}s", flush=True)

    # Render 12 anchor RGBA overlays at 920x360
    anchor_raw_dir = OUT_DIR / "anchor_overlays_raw"
    anchor_raw_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_overlay(scene, ANCHOR_W, ANCHOR_H)
    t_a = time.perf_counter()
    for stamp, proj_i, _ in ANCHORS_12:
        scene.frame_set(proj_i + 1)
        scene.render.filepath = str(anchor_raw_dir / f"overlay_{stamp}_f{proj_i + 1:05d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[blender] Rendered 12 anchor RGBA overlays (920x360) in {time.perf_counter()-t_a:.2f}s", flush=True)

    if args.mode == "full":
        seq_dir = OUT_DIR / "overlay_seq_4p50_to_25p25s_1k60"
        seq_dir.mkdir(parents=True, exist_ok=True)
        configure_workbench_overlay(scene, SEQ_W, SEQ_H)
        scene.frame_start = SEQ_START_I + 1
        scene.frame_end = SEQ_START_I + SEQ_COUNT
        scene.render.filepath = str(seq_dir / "f#####")
        t_s = time.perf_counter()
        bpy.ops.render.render(animation=True)
        rendered = sorted(seq_dir.glob("f*.png"))
        assert len(rendered) == SEQ_COUNT, f"Expected {SEQ_COUNT} frames, got {len(rendered)}"
        print(f"[blender] Rendered {len(rendered)} 1K60 RGBA overlay frames in {time.perf_counter()-t_s:.2f}s", flush=True)


if __name__ == "__main__":
    main()
