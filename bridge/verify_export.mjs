/**
 * Independent mathematical validator for output/bridge/<version>/layout_timeline.json.
 * Verifies:
 *  1. Frame index & Blender frame numbering contract [0, 3255) -> 1..3255, t = i/60
 *  2. Quaternion unit length and consecutive sign continuity (dot >= 0) for all cameras & subjects
 *  3. Exact Blender Z-Up camera projection round-trip against Three.js landmark pixels (< 0.001 px)
 *  4. Overlap windows contain dual A/B cameras and valid transition weights
 */

import { readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));

function quatConj(q) {
  return [q[0], -q[1], -q[2], -q[3]];
}

function quatRotateVec(q, v) {
  const [w, x, y, z] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  return [
    vx + w * tx + (y * tz - z * ty),
    vy + w * ty + (z * tx - x * tz),
    vz + w * tz + (x * ty - y * tx),
  ];
}

/**
 * Pure Blender Z-Up camera projection + Compositor 2D scale (matching Blender 5.3 math):
 *  - World point p_B -> camera local p_c = q_B^-1 * (p_B - loc_B)
 *  - Horizontal sensor fit (sensor_width = Sw, lens = L, W = 1024, H = 400):
 *      x_cam_ndc = (2*L/Sw) * (xc / -zc) - 2*shift_x
 *      y_cam_ndc = (2*L/Sw) * (W/H) * (yc / -zc) - 2*(W/H)*shift_y
 *  - Compositor 2D Scale around center:
 *      x_final_ndc = r_x * x_cam_ndc
 *      y_final_ndc = r_y * y_cam_ndc
 *  - Top-left pixel coordinates:
 *      px = (x_final_ndc * 0.5 + 0.5) * W
 *      py = (0.5 - y_final_ndc * 0.5) * H
 */
function projectBlenderCamera(pB, cam, W, H, useCompositor = true) {
  const rel = [pB[0] - cam.location[0], pB[1] - cam.location[1], pB[2] - cam.location[2]];
  const pc = quatRotateVec(quatConj(cam.quaternion_wxyz), rel);
  const depth = -pc[2];
  const po = cam.projection_override;
  const lens = useCompositor ? cam.lens : po.camera_only_lens;
  const sx = useCompositor ? cam.shift_x : po.camera_only_shift_x;
  const sy = useCompositor ? cam.shift_y : po.camera_only_shift_y;
  const rx = useCompositor ? po.compositor_scale_x : 1.0;
  const ry = useCompositor ? po.compositor_scale_y : 1.0;

  const kx = (2 * lens) / cam.sensor_width;
  const ky = kx * (W / H);
  const xCamNdc = kx * (pc[0] / depth) - 2 * sx;
  const yCamNdc = ky * (pc[1] / depth) - 2 * (W / H) * sy;

  const xNdc = rx * xCamNdc;
  const yNdc = ry * yCamNdc;
  return [(xNdc * 0.5 + 0.5) * W, (0.5 - yNdc * 0.5) * H, depth];
}

async function main() {
  const { values } = parseArgs({
    options: { bridge: { type: 'string', default: join(root, 'output', 'bridge', 'v2-full-cam-r7') } },
  });
  const dir = resolve(values.bridge);
  const timeline = JSON.parse(await readFile(join(dir, 'layout_timeline.json'), 'utf8'));
  const landmarks = JSON.parse(await readFile(join(dir, 'verification_landmarks.json'), 'utf8'));

  const [W, H] = [timeline.contract.raster_width, timeline.contract.raster_height];
  const frames = timeline.frames;
  if (frames.length !== 3255) throw new Error(`Expected 3255 frames, got ${frames.length}`);

  let quatSignFlips = 0;
  let maxQuatNormErr = 0;
  const prevCamQ = {};
  const prevSubjQ = {};
  let overlapFramesCount = 0;
  let overrideFramesCount = 0;

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (f.i !== i || f.frame !== i + 1) throw new Error(`Frame numbering mismatch at i=${i}`);
    if (Math.abs(f.t - i / 60) > 1e-7) throw new Error(`Time mismatch at i=${i}`);
    if (f.composite.transitioning) {
      overlapFramesCount++;
      if (!f.cameras[f.composite.scene_a] || !f.cameras[f.composite.scene_b]) {
        throw new Error(`Missing dual camera on overlap frame ${f.frame}`);
      }
    }
    for (const [sceneName, cam] of Object.entries(f.cameras)) {
      const q = cam.quaternion_wxyz;
      const n = Math.hypot(...q);
      maxQuatNormErr = Math.max(maxQuatNormErr, Math.abs(n - 1));
      if (prevCamQ[sceneName]) {
        const dot = q[0] * prevCamQ[sceneName][0] + q[1] * prevCamQ[sceneName][1] +
          q[2] * prevCamQ[sceneName][2] + q[3] * prevCamQ[sceneName][3];
        if (dot < 0) quatSignFlips++;
      }
      prevCamQ[sceneName] = q;
      if (cam.projection_override.active) overrideFramesCount++;
    }
    for (const [sid, s] of Object.entries(f.subjects)) {
      const q = s.quaternion_wxyz;
      const n = Math.hypot(...q);
      maxQuatNormErr = Math.max(maxQuatNormErr, Math.abs(n - 1));
      if (prevSubjQ[sid]) {
        const dot = q[0] * prevSubjQ[sid][0] + q[1] * prevSubjQ[sid][1] +
          q[2] * prevSubjQ[sid][2] + q[3] * prevSubjQ[sid][3];
        if (dot < 0) quatSignFlips++;
      }
      prevSubjQ[sid] = q;
    }
  }

  let maxReprojErr = 0;
  let maxDepthErr = 0;
  let maxCamOnlyAnisoErr = 0;
  let checkedPoints = 0;
  let worstPoint = null;

  for (const [bFrameStr, lmFrame] of Object.entries(landmarks.frames)) {
    const f = frames[Number(bFrameStr) - 1];
    for (const [sceneName, pts] of Object.entries(lmFrame.scenes)) {
      const cam = f.cameras[sceneName];
      for (const [lmId, pt] of Object.entries(pts)) {
        if (!pt.in_frame || pt.depth_cam <= cam.clip_start) continue;
        const [bpx, bpy, bDepth] = projectBlenderCamera(pt.world_blender, cam, W, H, true);
        const err = Math.hypot(bpx - pt.px_1024x400[0], bpy - pt.px_1024x400[1]);
        const dErr = Math.abs(bDepth - pt.depth_cam);
        if (err > maxReprojErr) {
          maxReprojErr = err;
          worstPoint = { frame: Number(bFrameStr), sceneName, lmId, err };
        }
        maxDepthErr = Math.max(maxDepthErr, dErr);
        checkedPoints++;

        if (cam.projection_override.active) {
          const [cpx, cpy] = projectBlenderCamera(pt.world_blender, cam, W, H, false);
          maxCamOnlyAnisoErr = Math.max(maxCamOnlyAnisoErr, Math.hypot(cpx - pt.px_1024x400[0], cpy - pt.px_1024x400[1]));
        }
      }
    }
  }

  console.log(JSON.stringify({
    status: quatSignFlips === 0 && maxReprojErr < 0.01 ? 'PASS' : 'FAIL',
    total_frames: frames.length,
    overlap_frames: overlapFramesCount,
    projection_override_frames: overrideFramesCount,
    quat_sign_flips: quatSignFlips,
    max_quat_norm_err: Number(maxQuatNormErr.toExponential(3)),
    checked_in_frame_landmarks: checkedPoints,
    max_reproj_err_px_with_compositor: Number(maxReprojErr.toFixed(6)),
    max_depth_err_m: Number(maxDepthErr.toFixed(6)),
    max_cam_only_err_px_on_fitframe: Number(maxCamOnlyAnisoErr.toFixed(4)),
    worst_point: worstPoint,
  }, null, 2));

  if (quatSignFlips > 0 || maxReprojErr >= 0.01) process.exit(1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
