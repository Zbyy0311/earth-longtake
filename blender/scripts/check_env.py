"""Environment & Cycles GPU availability probe for Blender 5.3+."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import bpy


def query_nvidia_smi() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free,memory.used,compute_cap,pcie.link.gen.current",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append(
                    {
                        "name": parts[0],
                        "driver_version": parts[1],
                        "vram_total_mib": int(parts[2]),
                        "vram_free_mib": int(parts[3]),
                        "vram_used_mib": int(parts[4]),
                        "compute_cap": parts[5],
                    }
                )
        return {"available": True, "gpus": gpus}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def collect_env() -> dict:
    cycles_prefs = bpy.context.preferences.addons["cycles"].preferences
    backends = {}
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "CPU"):
        try:
            devices = cycles_prefs.get_devices_for_type(backend) or []
            backends[backend] = [
                {
                    "name": d.name,
                    "type": d.type,
                    "use": bool(d.use),
                }
                for d in devices
            ]
        except Exception as exc:
            backends[backend] = {"error": str(exc)}

    import numpy as np

    return {
        "blender_binary": bpy.app.binary_path,
        "blender_version": list(bpy.app.version),
        "blender_version_string": bpy.app.version_string,
        "blender_build_hash": bpy.app.build_hash.decode("utf-8", errors="ignore"),
        "blender_build_date": bpy.app.build_date.decode("utf-8", errors="ignore"),
        "blender_python_version": sys.version,
        "blender_python_executable": sys.executable,
        "blender_numpy_version": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cycles_backends": backends,
        "nvidia_smi": query_nvidia_smi(),
        "gltf_importer_available": hasattr(bpy.ops.import_scene, "gltf"),
        "compositor_api": "compositing_node_group"
        if hasattr(bpy.context.scene, "compositing_node_group")
        else "legacy_node_tree",
    }


def main() -> None:
    argv = sys.argv
    out_path = None
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        for i, arg in enumerate(extra):
            if arg == "--out" and i + 1 < len(extra):
                out_path = Path(extra[i + 1])

    info = collect_env()
    payload = json.dumps(info, indent=2, ensure_ascii=False)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
