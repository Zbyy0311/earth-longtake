# V27 / P01

Work in progress: this is a reproducible review snapshot, not an approved 1:1 recreation.

- `source/`: Blender scene/model construction, camera measurements and render tools. Scripts under `worker_*` are component-specific; later experiments are archived for continued work and are not all applied to the P01 .blend.
- `previews/`: 512 px clean renders only, grouped by 06:15 / 06:30 / 07:00 / P01. All available matching samples are listed in `preview-index.json`; some historical runs only rendered selected frames.
- `reference-frames/`: selected low-resolution original-film reference stills, separate from our renders. Keep this directory private. It does not contain a full source video.
- The private GitHub prerelease `v27-p01-preview` has the scene bundle. Extract the .blend and both .vdb files next to one another, then open the .blend in Blender 5.3. Nothing in this Git tree embeds a .blend, VDB, source video, or full rendered sequence.

P01 tests a camera patch around scene frames 841–1081; the scene timeline is 60 fps. The comparison export plays at 30 fps. This patch is not an acceptance claim. Remaining work includes the camera/terrain continuity around 17.8 s and final cloud/lighting alignment before the engine reveal.

Historical Blender builders preserve their original dependencies and some absolute survey paths: they expect the local earth-longtake survey output, prior asset .blends, and the V27 component workspace; a fresh clone by itself is not a from-scratch asset build. Use the released blend for immediate playback; `source/V27_P01_camera_f841_1081.json` is the reusable camera data.
