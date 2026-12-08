"""
GPU Cycles benchmark on a representative Pilot 1 frame (default: Blender frame 931, t=15.50s)
to measure local RTX 4060 Ti OptiX / CUDA / CPU render time, VRAM usage, and denoiser baselines.

Usage:
  blender --background --factory-startup --python blender/scripts/benchmark_cycles.py -- \
    --blend output/blender/bridge-pilot-r7/pilot1_haul.blend \
    --frame 931 \
    --out-dir output/blender/bridge-pilot-r7/cycles_bench
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", required=True)
    p.add_argument("--frame", type=int, default=931)
    p.add_argument("--out-dir", required=True)
    return p.parse_args(extra)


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


def setup_whitebox_cycles_lighting(scene: bpy.types.Scene) -> None:
    """Add realistic overcast winter lighting + Cycles Principled whitebox material for accurate path-tracing benchmark."""
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"

    if scene.world is None:
        scene.world = bpy.data.worlds.new("CyclesBenchWorld")
    # Blender 5.x world uses node tree by default or shader nodes
    if not scene.world.node_tree:
        scene.world.use_nodes = True
    nt = scene.world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.34, 0.42, 0.52, 1.0)
    bg.inputs["Strength"].default_value = 1.15
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Add Sun light matching Three.js haul key direction
    sun_data = bpy.data.lights.new("BenchSun", type="SUN")
    sun_data.energy = 3.2
    sun_data.angle = 0.045
    sun_obj = bpy.data.objects.new("BenchSun", sun_data)
    sun_obj.rotation_euler = (0.85, 0.25, -0.75)
    scene.collection.objects.link(sun_obj)

    # Ensure Principled material reads vertex colors COLOR_0 so scene looks crisp in Cycles
    mat = bpy.data.materials.get("WhiteboxMat")
    if mat and mat.node_tree:
        mnt = mat.node_tree
        bsdf = next((n for n in mnt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            vcol = mnt.nodes.new("ShaderNodeVertexColor")
            vcol.layer_name = "COLOR_0"
            mnt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.62
            bsdf.inputs["Metallic"].default_value = 0.35


def configure_cycles_backend(scene: bpy.types.Scene, backend: str) -> list[str]:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if backend == "CPU":
        scene.cycles.device = "CPU"
        prefs.compute_device_type = "NONE"
        return ["CPU"]

    prefs.compute_device_type = backend
    devices = prefs.get_devices_for_type(backend) or []
    active = []
    for d in devices:
        use_dev = d.type == backend
        d.use = use_dev
        if use_dev:
            active.append(f"{d.name} ({d.type})")
    scene.cycles.device = "GPU"
    return active


def run_case(
    scene: bpy.types.Scene,
    frame: int,
    out_dir: Path,
    label: str,
    backend: str,
    samples: int,
    denoiser: str | None,
    use_adaptive: bool = True,
) -> dict:
    active_devs = configure_cycles_backend(scene, backend)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = use_adaptive
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.volume_bounces = 2
    scene.cycles.transparent_max_bounces = 8

    if denoiser:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = denoiser
        if denoiser == "OPENIMAGEDENOISE":
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    else:
        scene.cycles.use_denoising = False

    scene.frame_set(frame)
    out_img = out_dir / f"cycles_{label}_f{frame:05d}.png"
    scene.render.filepath = str(out_img)

    # Poll VRAM during render
    vram_baseline = get_vram_used_mib()
    vram_samples = [vram_baseline]
    stop_flag = threading.Event()

    def poller():
        while not stop_flag.is_set():
            vram_samples.append(get_vram_used_mib())
            time.sleep(0.15)

    t_poll = threading.Thread(target=poller, daemon=True)
    t_poll.start()
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    wall_sec = time.perf_counter() - t0
    stop_flag.set()
    t_poll.join(timeout=1.0)
    vram_after = get_vram_used_mib()
    vram_samples.append(vram_after)
    valid_vram = [v for v in vram_samples if v > 0]
    vram_peak = max(valid_vram) if valid_vram else -1
    vram_delta = (vram_peak - vram_baseline) if (vram_peak > 0 and vram_baseline > 0) else -1

    res = {
        "label": label,
        "backend": backend,
        "active_devices": active_devs,
        "samples": samples,
        "adaptive_sampling": use_adaptive,
        "denoiser": denoiser or "NONE",
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "frame": frame,
        "wall_sec": round(wall_sec, 3),
        "vram_baseline_mib": vram_baseline,
        "vram_peak_mib": vram_peak,
        "vram_delta_mib": vram_delta,
        "output_png": str(out_img),
    }
    print(f"[cycles-bench] {label}: {wall_sec:.3f}s | VRAM peak={vram_peak} MiB (delta=+{vram_delta} MiB)", flush=True)
    return res


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))
    scene = bpy.context.scene
    setup_whitebox_cycles_lighting(scene)

    # Warmup OptiX kernel once (16 spp) so timed runs reflect steady-state per-frame cost
    warmup = run_case(scene, args.frame, out_dir, "warmup_optix_16spp", "OPTIX", 16, "OPTIX")

    cases = [
        ("optix_32spp_optix", "OPTIX", 32, "OPTIX"),
        ("optix_64spp_optix", "OPTIX", 64, "OPTIX"),
        ("optix_64spp_oidn", "OPTIX", 64, "OPENIMAGEDENOISE"),
        ("optix_128spp_oidn", "OPTIX", 128, "OPENIMAGEDENOISE"),
        ("cuda_64spp_oidn", "CUDA", 64, "OPENIMAGEDENOISE"),
        ("cpu_32spp_oidn", "CPU", 32, "OPENIMAGEDENOISE"),
    ]
    results = []
    for label, backend, spp, denoiser in cases:
        results.append(run_case(scene, args.frame, out_dir, label, backend, spp, denoiser))

    # Also test 1920x750 (~2K anamorphic) at 64 spp OptiX+OIDN to estimate Phase 4 final render cost
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 750
    hi_res = run_case(scene, args.frame, out_dir, "optix_64spp_oidn_1920x750", "OPTIX", 64, "OPENIMAGEDENOISE")
    results.append(hi_res)

    payload = {
        "blend": str(Path(args.blend).resolve()),
        "representative_frame": args.frame,
        "representative_time_sec": round((args.frame - 1) / 60.0, 4),
        "scene_triangles_approx": sum(len(o.data.polygons) for o in scene.objects if o.type == "MESH" and o.data),
        "warmup": warmup,
        "benchmarks": results,
    }
    report_path = out_dir / "cycles_benchmark.json"
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[cycles-bench] Saved report to {report_path}")


if __name__ == "__main__":
    main()
