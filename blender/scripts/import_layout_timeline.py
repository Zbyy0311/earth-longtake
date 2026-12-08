"""
Phase 2 Cross-Engine Bridge Importer & Verification CLI for Blender 5.3+.

Imports output/bridge/<version>/layout_timeline.json + scene_*.glb into Blender:
  - Preserves exact full-film Blender frame numbers (frame = i + 1)
  - Single glTF Y-Up -> Z-Up conversion on GLB meshes; explicit C = Rx(+90 deg) on JSON
  - Camera: sensor_fit = 'HORIZONTAL', sensor_width = 36mm, lens / shift_x / shift_y
  - Projection overrides (frameOffset / fitFrame): camera isotropic lens+shift +
    Blender 5.3 CompositorNodeScale (r_x >= 1, r_y >= 1, zero border clipping)
  - Quaternion sign continuity & LINEAR keyframe interpolation via Blender 5.3 layered actions
  - Dual-scene overlap support (e.g. haul -> engine 24.85-26.25s) with Compositor dissolve & mist veil
  - Independent Blender-side 3D->2D landmark reprojection verification

Example CLI:
  blender --background --factory-startup --python blender/scripts/import_layout_timeline.py -- \
    --bridge output/bridge/v2-full-cam-r7 --scenes haul --frame-start 870 --frame-end 1050 \
    --save-blend output/blender/bridge-pilot-r7/pilot1_haul.blend \
    --verify-landmarks output/blender/bridge-pilot-r7/pilot1_reproj.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Import earth-longtake bridge timeline into Blender 5.3+.")
    parser.add_argument("--bridge", required=True, help="Path to output/bridge/<version> directory")
    parser.add_argument("--scenes", default="haul", help="Comma-separated scene names (e.g. 'haul' or 'haul,engine')")
    parser.add_argument("--frame-start", type=int, required=True, help="0-based project start frame inclusive (e.g. 870)")
    parser.add_argument("--frame-end", type=int, required=True, help="0-based project end frame exclusive (e.g. 1050)")
    parser.add_argument(
        "--projection-mode",
        choices=["compositor", "camera_only"],
        default="compositor",
        help="How to handle fitFrame/frameOffset projection overrides",
    )
    parser.add_argument("--no-mist", action="store_true", help="Disable mode-1 fog mist veil in dual-scene compositor")
    parser.add_argument(
        "--workbench-style",
        choices=["whitebox", "vertex", "silhouette", "subject_mask", "wire"],
        default="whitebox",
        help="Workbench shading style for pilot verification",
    )
    parser.add_argument("--save-blend", help="Optional .blend output path")
    parser.add_argument("--verify-landmarks", help="Optional JSON output path for Blender reprojection check")
    parser.add_argument("--render-dir", help="Optional output directory for rendered PNG frames")
    parser.add_argument(
        "--render-frames",
        help="Optional comma-separated Blender frame numbers (1-based) to render; omits => full range",
    )
    return parser.parse_args(extra)


def set_all_keyframes_linear(id_block) -> None:
    """Set every keyframe point on a Blender 5.3+ layered/slotted Action to LINEAR."""
    ad = getattr(id_block, "animation_data", None)
    if not ad or not ad.action:
        return
    act = ad.action
    slot = getattr(ad, "action_slot", None)
    # Blender 5.x layered action path
    if hasattr(act, "layers") and len(act.layers) > 0:
        for layer in act.layers:
            for strip in layer.strips:
                if slot is not None and hasattr(strip, "channelbag"):
                    cb = strip.channelbag(slot)
                    if cb:
                        for fc in cb.fcurves:
                            for kp in fc.keyframe_points:
                                kp.interpolation = "LINEAR"
                elif hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        for fc in cb.fcurves:
                            for kp in fc.keyframe_points:
                                kp.interpolation = "LINEAR"
    elif hasattr(act, "fcurves"):
        for fc in act.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def clear_scene_objects(scene: bpy.types.Scene) -> None:
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def configure_workbench_scene(
    scene: bpy.types.Scene,
    width: int,
    height: int,
    fps: int,
    b_start: int,
    b_end: int,
    style: str = "whitebox",
) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = b_start
    scene.frame_end = b_end

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if style == "silhouette" else "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = style == "silhouette"
    scene.render.use_compositing = True
    scene.render.use_sequencer = False

    # Standard sRGB view transform for linear/sRGB bridge consistency
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Background color
    if scene.world is None:
        scene.world = bpy.data.worlds.new(f"World_{scene.name}")
    scene.world.use_nodes = False
    scene.world.color = (0.025, 0.035, 0.05)

    shading = scene.display.shading
    shading.show_backface_culling = False
    shading.show_xray = False
    shading.show_shadows = False
    shading.show_object_outline = False
    shading.show_specular_highlight = False

    if style == "silhouette":
        shading.light = "FLAT"
        shading.color_type = "SINGLE"
        shading.single_color = (1.0, 1.0, 1.0)
        shading.show_cavity = False
    elif style == "subject_mask":
        shading.light = "FLAT"
        shading.color_type = "OBJECT"
        shading.show_cavity = False
        scene.world.color = (0.0, 0.0, 0.0)
    elif style == "vertex":
        shading.light = "STUDIO"
        shading.color_type = "VERTEX"
        shading.show_cavity = True
        shading.cavity_type = "BOTH"
        shading.cavity_ridge_factor = 0.8
        shading.cavity_valley_factor = 0.8
    elif style == "wire":
        shading.light = "FLAT"
        shading.color_type = "SINGLE"
        shading.single_color = (0.12, 0.16, 0.22)
        shading.show_cavity = True
        shading.cavity_type = "SCREEN"
        shading.cavity_ridge_factor = 2.0
        shading.cavity_valley_factor = 2.0
    else:  # whitebox
        shading.light = "STUDIO"
        shading.color_type = "SINGLE"
        shading.single_color = (0.78, 0.80, 0.84)
        shading.show_cavity = True
        shading.cavity_type = "BOTH"
        shading.cavity_ridge_factor = 1.0
        shading.cavity_valley_factor = 1.0

    scene.display.render_aa = "8"


def import_single_scene(
    scene: bpy.types.Scene,
    scene_name: str,
    bridge_dir: Path,
    timeline: dict,
    frame_start: int,
    frame_end: int,
    projection_mode: str,
    workbench_style: str,
) -> dict:
    """Populate a Blender scene with static+dynamic GLB geometry, ANCHORs, and camera keyframes."""
    contract = timeline["contract"]
    W = int(contract["raster_width"])
    H = int(contract["raster_height"])
    fps = int(contract["fps"])
    b_start = frame_start + 1
    b_end = frame_end

    bpy.context.window.scene = scene
    clear_scene_objects(scene)
    configure_workbench_scene(scene, W, H, fps, b_start, b_end, workbench_style)

    # Import GLB (Blender glTF importer performs Y-Up -> Z-Up conversion ONCE)
    glb_path = bridge_dir / f"scene_{scene_name}.glb"
    if not glb_path.exists():
        raise FileNotFoundError(f"Missing scene GLB: {glb_path}")

    existing_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported_objs = [o for o in bpy.data.objects if o not in existing_objs]

    # Map imported objects by glTF node name (strip any Blender .001 suffix match fallback)
    by_name = {}
    subject_prefixes = (
        "STATIC__haul__stage2MegaExcavator",
        "STATIC__haul__megaPedestal",
        "STATIC__haul__stage2ForegroundBoom",
        "STATIC__haul__Quarry crossing",
        "DYN__haul__megaWheel",
    )
    for obj in imported_objs:
        by_name[obj.name] = obj
        if obj.data and hasattr(obj.data, "name"):
            by_name.setdefault(obj.data.name, obj)
        if workbench_style == "subject_mask":
            is_subj = any(obj.name.startswith(pref) for pref in subject_prefixes)
            obj.color = (1.0, 1.0, 1.0, 1.0) if is_subj else (0.0, 0.0, 0.0, 1.0)

    # Create ANCHOR empties for dynamic subjects belonging to this scene
    anchors = {}
    scene_subjects_meta = [s for s in timeline["subjects_meta"] if s["scene"] == scene_name]
    for smeta in scene_subjects_meta:
        sid = smeta["id"]
        glb_node = smeta["glb_node"]
        mesh_obj = by_name.get(glb_node)
        if mesh_obj is None:
            # Fallback prefix match
            for k, v in by_name.items():
                if k.startswith(glb_node):
                    mesh_obj = v
                    break

        anchor = bpy.data.objects.new(f"ANCHOR__{sid}", None)
        anchor.empty_display_type = "ARROWS"
        anchor.empty_display_size = 2.5
        anchor.rotation_mode = "QUATERNION"
        scene.collection.objects.link(anchor)

        if mesh_obj is not None:
            mesh_obj.parent = anchor
            mesh_obj.matrix_parent_inverse = Matrix.Identity(4)
            mesh_obj.location = (0.0, 0.0, 0.0)
            mesh_obj.rotation_euler = (0.0, 0.0, 0.0)
            mesh_obj.scale = (1.0, 1.0, 1.0)
        anchors[sid] = (anchor, mesh_obj)

    # Create Camera
    cam_data = bpy.data.cameras.new(f"CamData_{scene_name}")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = float(contract["sensor_width_mm"])
    cam_obj = bpy.data.objects.new(f"Cam_{scene_name}", cam_data)
    cam_obj.rotation_mode = "QUATERNION"
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Keyframe camera & dynamic ANCHORs over [frame_start, frame_end)
    frames = timeline["frames"]
    has_aniso_scale = False
    comp_scales = []  # list of (blender_frame, r_x, r_y)

    for i in range(frame_start, frame_end):
        f = frames[i]
        bf = int(f["frame"])
        cam_entry = f["cameras"].get(scene_name)
        if cam_entry is None:
            raise ValueError(f"Scene '{scene_name}' has no camera data at project frame i={i} (Blender frame {bf})")

        cam_obj.location = Vector(cam_entry["location"])
        cam_obj.rotation_quaternion = Quaternion(cam_entry["quaternion_wxyz"])
        cam_obj.keyframe_insert(data_path="location", frame=bf)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=bf)

        po = cam_entry["projection_override"]
        if projection_mode == "camera_only":
            cam_data.lens = float(po["camera_only_lens"])
            cam_data.shift_x = float(po["camera_only_shift_x"])
            cam_data.shift_y = float(po["camera_only_shift_y"])
            rx, ry = 1.0, 1.0
        else:
            cam_data.lens = float(cam_entry["lens"])
            cam_data.shift_x = float(cam_entry["shift_x"])
            cam_data.shift_y = float(cam_entry["shift_y"])
            rx = float(po["compositor_scale_x"])
            ry = float(po["compositor_scale_y"])
            if abs(rx - 1.0) > 1e-6 or abs(ry - 1.0) > 1e-6:
                has_aniso_scale = True
        comp_scales.append((bf, rx, ry))

        cam_data.clip_start = float(cam_entry["clip_start"])
        cam_data.clip_end = float(cam_entry["clip_end"])
        cam_data.keyframe_insert(data_path="lens", frame=bf)
        cam_data.keyframe_insert(data_path="shift_x", frame=bf)
        cam_data.keyframe_insert(data_path="shift_y", frame=bf)
        cam_data.keyframe_insert(data_path="clip_start", frame=bf)
        cam_data.keyframe_insert(data_path="clip_end", frame=bf)

        # Dynamic subjects
        for sid, (anchor, mesh_obj) in anchors.items():
            sentry = f["subjects"].get(sid)
            if sentry is None:
                continue
            anchor.location = Vector(sentry["location"])
            anchor.rotation_quaternion = Quaternion(sentry["quaternion_wxyz"])
            anchor.scale = Vector(sentry["scale"])
            anchor.keyframe_insert(data_path="location", frame=bf)
            anchor.keyframe_insert(data_path="rotation_quaternion", frame=bf)
            anchor.keyframe_insert(data_path="scale", frame=bf)

            hidden = not bool(sentry["visible"])
            anchor.hide_viewport = hidden
            anchor.hide_render = hidden
            anchor.keyframe_insert(data_path="hide_viewport", frame=bf)
            anchor.keyframe_insert(data_path="hide_render", frame=bf)
            if mesh_obj is not None:
                mesh_obj.hide_viewport = hidden
                mesh_obj.hide_render = hidden
                mesh_obj.keyframe_insert(data_path="hide_viewport", frame=bf)
                mesh_obj.keyframe_insert(data_path="hide_render", frame=bf)

    # Force strictly LINEAR interpolation on every F-Curve
    set_all_keyframes_linear(cam_obj)
    set_all_keyframes_linear(cam_data)
    for anchor, mesh_obj in anchors.values():
        set_all_keyframes_linear(anchor)
        if mesh_obj is not None:
            set_all_keyframes_linear(mesh_obj)

    return {
        "scene": scene,
        "camera": cam_obj,
        "anchors": anchors,
        "has_aniso_scale": has_aniso_scale,
        "comp_scales": comp_scales,
        "imported_count": len(imported_objs),
    }


def setup_single_scene_compositor(info: dict) -> None:
    """Attach a Blender 5.3 CompositorNodeScale if anisotropic fitFrame scaling is active."""
    scene = info["scene"]
    if not info["has_aniso_scale"]:
        scene.render.use_compositing = False
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ng = bpy.data.node_groups.new(f"Comp_{scene.name}", "CompositorNodeTree")
        scene.compositing_node_group = ng

    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    rl.scene = scene
    sc_node = ng.nodes.new("CompositorNodeScale")
    sc_node.inputs["Type"].default_value = "Relative"
    out = ng.nodes.new("NodeGroupOutput")

    ng.links.new(rl.outputs["Image"], sc_node.inputs["Image"])
    ng.links.new(sc_node.outputs["Image"], out.inputs["Image"])

    for bf, rx, ry in info["comp_scales"]:
        sc_node.inputs["X"].default_value = rx
        sc_node.inputs["Y"].default_value = ry
        sc_node.inputs["X"].keyframe_insert(data_path="default_value", frame=bf)
        sc_node.inputs["Y"].keyframe_insert(data_path="default_value", frame=bf)
    set_all_keyframes_linear(ng)


def setup_dual_scene_compositor(
    comp_scene: bpy.types.Scene,
    info_a: dict,
    info_b: dict,
    timeline: dict,
    frame_start: int,
    frame_end: int,
    enable_mist: bool = True,
) -> None:
    """
    Build Blender 5.3 dual-scene Compositor for overlap handoff (e.g. haul -> engine 24.85-26.25s):
      RL_A -> Scale_A(r_x, r_y) ---\
                                     --> Mix_AB(dissolve_b) --> Mix_Mist(mist_opacity, grey-white) --> Output
      RL_B -> Scale_B(r_x, r_y) ---/
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ng = bpy.data.node_groups.new(f"Comp_Dual_{info_a['scene'].name}_{info_b['scene'].name}", "CompositorNodeTree")
        comp_scene.compositing_node_group = ng

    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    rl_a = ng.nodes.new("CompositorNodeRLayers")
    rl_a.scene = info_a["scene"]
    rl_a.location = (-600, 220)

    rl_b = ng.nodes.new("CompositorNodeRLayers")
    rl_b.scene = info_b["scene"]
    rl_b.location = (-600, -180)

    scale_a = ng.nodes.new("CompositorNodeScale")
    scale_a.inputs["Type"].default_value = "Relative"
    scale_a.location = (-320, 220)

    scale_b = ng.nodes.new("CompositorNodeScale")
    scale_b.inputs["Type"].default_value = "Relative"
    scale_b.location = (-320, -180)

    mix_ab = ng.nodes.new("ShaderNodeMix")
    mix_ab.data_type = "RGBA"
    mix_ab.clamp_factor = True
    mix_ab.location = (-40, 40)

    mix_mist = ng.nodes.new("ShaderNodeMix")
    mix_mist.data_type = "RGBA"
    mix_mist.clamp_factor = True
    mix_mist.location = (220, 40)
    # Match Three.js film.js mode-1 mean mist color in linear-ish workbench space
    # Three.js mist low=(0.255,0.270,0.293), high=(0.420,0.436,0.460) -> sRGB after tonemap ~ (0.58, 0.60, 0.63)
    mix_mist.inputs[7].default_value = (0.338, 0.353, 0.377, 1.0)

    out = ng.nodes.new("NodeGroupOutput")
    out.location = (480, 40)

    ng.links.new(rl_a.outputs["Image"], scale_a.inputs["Image"])
    ng.links.new(rl_b.outputs["Image"], scale_b.inputs["Image"])
    ng.links.new(scale_a.outputs["Image"], mix_ab.inputs[6])
    ng.links.new(scale_b.outputs["Image"], mix_ab.inputs[7])
    ng.links.new(mix_ab.outputs[2], mix_mist.inputs[6])
    ng.links.new(mix_mist.outputs[2], out.inputs["Image"])

    scale_a_map = {bf: (rx, ry) for bf, rx, ry in info_a["comp_scales"]}
    scale_b_map = {bf: (rx, ry) for bf, rx, ry in info_b["comp_scales"]}
    frames = timeline["frames"]

    for i in range(frame_start, frame_end):
        f = frames[i]
        bf = int(f["frame"])
        rx_a, ry_a = scale_a_map[bf]
        rx_b, ry_b = scale_b_map[bf]
        scale_a.inputs["X"].default_value = rx_a
        scale_a.inputs["Y"].default_value = ry_a
        scale_a.inputs["X"].keyframe_insert(data_path="default_value", frame=bf)
        scale_a.inputs["Y"].keyframe_insert(data_path="default_value", frame=bf)

        scale_b.inputs["X"].default_value = rx_b
        scale_b.inputs["Y"].default_value = ry_b
        scale_b.inputs["X"].keyframe_insert(data_path="default_value", frame=bf)
        scale_b.inputs["Y"].keyframe_insert(data_path="default_value", frame=bf)

        comp = f["composite"]
        if comp["transitioning"] and comp.get("mode1_cloud_handoff"):
            m1 = comp["mode1_cloud_handoff"]
            dissolve_b = float(m1["dissolve_b"])
            mist_op = float(m1["mist_opacity"]) if enable_mist else 0.0
        else:
            dissolve_b = float(comp["weight_b"]) if comp["scene_b"] == info_b["scene"].name.replace("Scene_", "") else 0.0
            mist_op = 0.0

        mix_ab.inputs[0].default_value = dissolve_b
        mix_ab.inputs[0].keyframe_insert(data_path="default_value", frame=bf)

        mix_mist.inputs[0].default_value = mist_op
        mix_mist.inputs[0].keyframe_insert(data_path="default_value", frame=bf)

    set_all_keyframes_linear(ng)
    # Disable nested scene compositing so comp_scene owns scaling+mixing cleanly
    info_a["scene"].render.use_compositing = False
    info_b["scene"].render.use_compositing = False
    comp_scene.render.use_compositing = True


def verify_landmarks_in_blender(
    scene_infos: dict[str, dict],
    bridge_dir: Path,
    frame_start: int,
    frame_end: int,
    projection_mode: str,
    out_path: Path,
) -> dict:
    """Evaluate Blender's actual scene & F-Curves per frame and compare 3D->2D reprojection vs Three.js."""
    lm_file = bridge_dir / "verification_landmarks.json"
    lm_data = json.loads(lm_file.read_text(encoding="utf-8"))
    W, H = lm_data["raster"]

    per_scene_stats = {}
    records = []

    for scene_name, info in scene_infos.items():
        scene = info["scene"]
        cam_obj = info["camera"]
        scale_map = {bf: (rx, ry) for bf, rx, ry in info["comp_scales"]}
        bpy.context.window.scene = scene

        errs = []
        depth_errs = []
        worst = None

        for i in range(frame_start, frame_end):
            bf = i + 1
            lm_frame = lm_data["frames"].get(str(bf))
            if not lm_frame:
                continue
            pts = lm_frame["scenes"].get(scene_name)
            if not pts:
                continue

            scene.frame_set(bf)
            bpy.context.view_layer.update()
            rx, ry = scale_map[bf]

            for lm_id, pt in pts.items():
                if not pt["in_frame"] or pt["depth_cam"] <= cam_obj.data.clip_start:
                    continue
                co_ndc = world_to_camera_view(scene, cam_obj, Vector(pt["world_blender"]))
                # co_ndc.x, co_ndc.y in [0,1] (bottom-left origin), co_ndc.z = depth along -Z
                u_final = 0.5 + (co_ndc.x - 0.5) * rx
                v_final = 0.5 + (co_ndc.y - 0.5) * ry
                px_b = u_final * W
                py_b = (1.0 - v_final) * H
                err = math.hypot(px_b - pt["px_1024x400"][0], py_b - pt["px_1024x400"][1])
                d_err = abs(co_ndc.z - pt["depth_cam"])
                errs.append(err)
                depth_errs.append(d_err)
                if worst is None or err > worst["err_px"]:
                    worst = {
                        "frame": bf,
                        "t": lm_frame["t"],
                        "landmark": lm_id,
                        "three_px": pt["px_1024x400"],
                        "blender_px": [round(px_b, 5), round(py_b, 5)],
                        "err_px": round(err, 6),
                        "depth_err_m": round(d_err, 6),
                    }
                records.append(
                    {
                        "scene": scene_name,
                        "frame": bf,
                        "t": lm_frame["t"],
                        "landmark": lm_id,
                        "err_px": round(err, 6),
                        "depth_err_m": round(d_err, 6),
                    }
                )

        if errs:
            errs_sorted = sorted(errs)
            p95 = errs_sorted[min(len(errs_sorted) - 1, int(0.95 * len(errs_sorted)))]
            per_scene_stats[scene_name] = {
                "checked_points": len(errs),
                "mean_err_px": round(sum(errs) / len(errs), 6),
                "p95_err_px": round(p95, 6),
                "max_err_px": round(max(errs), 6),
                "max_depth_err_m": round(max(depth_errs), 6),
                "worst": worst,
            }
        else:
            per_scene_stats[scene_name] = {"checked_points": 0}

    report = {
        "projection_mode": projection_mode,
        "frame_range_exclusive": [frame_start, frame_end],
        "blender_frame_range_inclusive": [frame_start + 1, frame_end],
        "raster": [W, H],
        "scenes": per_scene_stats,
        "sample_count": len(records),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def render_frames(
    render_scene: bpy.types.Scene,
    render_dir: Path,
    frame_list: list[int],
) -> None:
    render_dir.mkdir(parents=True, exist_ok=True)
    bpy.context.window.scene = render_scene
    for idx, bf in enumerate(frame_list, start=1):
        render_scene.frame_set(bf)
        render_scene.render.filepath = str(render_dir / f"f{bf:05d}.png")
        bpy.ops.render.render(write_still=True)
        if idx % 30 == 0 or idx == len(frame_list):
            print(f"[blender] Rendered {idx}/{len(frame_list)} frames (last=f{bf:05d})", flush=True)


def main() -> None:
    args = parse_cli_args()
    bridge_dir = Path(args.bridge).resolve()
    timeline = json.loads((bridge_dir / "layout_timeline.json").read_text(encoding="utf-8"))
    scene_names = [s.strip() for s in args.scenes.split(",") if s.strip()]
    if not scene_names or len(scene_names) > 2:
        raise ValueError("Pass 1 or 2 comma-separated scene names in --scenes.")

    contract = timeline["contract"]
    W = int(contract["raster_width"])
    H = int(contract["raster_height"])
    fps = int(contract["fps"])
    b_start = args.frame_start + 1
    b_end = args.frame_end

    # Import each requested scene into its own named Blender Scene
    scene_infos = {}
    base_scene = bpy.context.scene
    for idx, sname in enumerate(scene_names):
        if idx == 0:
            sc = base_scene
            sc.name = f"Scene_{sname}"
        else:
            sc = bpy.data.scenes.new(f"Scene_{sname}")
        scene_infos[sname] = import_single_scene(
            sc,
            sname,
            bridge_dir,
            timeline,
            args.frame_start,
            args.frame_end,
            args.projection_mode,
            args.workbench_style,
        )

    if len(scene_names) == 1:
        render_scene = scene_infos[scene_names[0]]["scene"]
        setup_single_scene_compositor(scene_infos[scene_names[0]])
    else:
        comp_scene = bpy.data.scenes.new("Scene_Composite")
        bpy.context.window.scene = comp_scene
        configure_workbench_scene(comp_scene, W, H, fps, b_start, b_end, args.workbench_style)
        # Need a dummy camera in comp_scene so Blender allows rendering composited scene
        cam_data = bpy.data.cameras.new("CamData_Composite")
        cam_obj = bpy.data.objects.new("Cam_Composite", cam_data)
        comp_scene.collection.objects.link(cam_obj)
        comp_scene.camera = cam_obj
        setup_dual_scene_compositor(
            comp_scene,
            scene_infos[scene_names[0]],
            scene_infos[scene_names[1]],
            timeline,
            args.frame_start,
            args.frame_end,
            enable_mist=not args.no_mist,
        )
        render_scene = comp_scene

    if args.verify_landmarks:
        report = verify_landmarks_in_blender(
            scene_infos,
            bridge_dir,
            args.frame_start,
            args.frame_end,
            args.projection_mode,
            Path(args.verify_landmarks).resolve(),
        )
        print("[blender] Landmark verification:", json.dumps(report, ensure_ascii=False))

    if args.save_blend:
        blend_path = Path(args.save_blend).resolve()
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.context.window.scene = render_scene
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        print(f"[blender] Saved {blend_path}")

    if args.render_dir:
        if args.render_frames:
            frame_list = [int(x.strip()) for x in args.render_frames.split(",") if x.strip()]
        else:
            frame_list = list(range(b_start, b_end + 1))
        render_frames(render_scene, Path(args.render_dir).resolve(), frame_list)


if __name__ == "__main__":
    main()
