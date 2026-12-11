# V27 / P02 · 54-second preview

This branch holds the source changes and rendered stills for the P02 review. It is not a final or frame-exact recreation.

- **What changed:** the 14 s camera seam is continuous; the main engine bowl stays out of the earlier view and emerges through fog around 26.1 s; the saved camera path passed a visible-solid intersection check across all 3,240 native 60 fps segments. Volumes were excluded from that test.
- **Deferred:** opening composition, elevations of the near quarry slope, and final lighting and cloud fidelity.
- **Preview:** 54.000 s, 24 fps, 1,296 frames, 640 × 250. The stills under [previews](previews/) come from that MP4; [the index](preview-index.json) lists the exact frame times. The original reference stills remain in the [P01 folder](../v27/reference-frames/).
- **Files:** the [P02 prerelease](https://github.com/Zbyy0311/earth-longtake/releases/tag/v27-p02-preview) holds the MP4, Blender ZIP and SHA-256 checksums. Extract the ZIP and open the .blend in Blender 5.3, keeping both .vdb sidecars beside it. Textures are packed; original footage is not embedded.
- **Source:** [source](source/) includes the camera/terrain modifications, engine and station placement, render script and measured inputs; [qa](qa/) includes the intersection and camera-seam checks. The historical patch scripts operate on named intermediate scene states, not an empty file. The released .blend is the reproducible starting point for rendering. The engine import experiment accepts the separate Neon donor .blend through EARTH_LONGTAKE_NEON_BLEND.

Render the extracted scene with Blender in background mode:
 
    blender -b Earth-Longtake-V27-P02.blend --factory-startup --disable-autoexec --python-exit-code 3 --python source/P02p_render_full.py

The script writes JPEGs next to the source script. For a clean run use an empty output folder and a writable checkout:
 
    ffmpeg -framerate 24 -i source/P02P_54s_frames/f%04d.jpg -frames:v 1296 -vf setsar=1 -c:v libx264 -crf 22 -pix_fmt yuv420p -movflags +faststart Earth-Longtake-54s-P02.mp4
