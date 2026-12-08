# 《流浪地球》Milestone C · Stage 1 Layout v2

`[0.00, 6.00)s` 已通过 Blender 六项数值门控及 MP4 全片解码。`all_gates_pass=true`，`mp4_verify_pass=true`。Blender 5.3.0 实际渲染 f00001–f00360，共 360 帧，序列用时 55.61 s。

**0.88s 远车有一项坐标偏差待签收。** f54 左侧远车落在 `u=[0.127717, 0.238587]`，中心 `u=0.183744`。低机位从 Hero 前方沿 `+Y` 看向车辆，按原片的远车尺寸布置后，远车位于 Hero `-X` 侧和局部 `+Y 86.0 m`。Brief 所写 `-Y` 远前方的坐标条件未满足。审计中的 `distant_left_position_is_ahead_in_minus_y=false` 保留了这一差异。

## 构图与相机

测量遍历全部可投影 Hero 顶点。`u` 从左到右、`v` 从上到下。RGBA 交叉校验使用 920×360 Hero 独立实渲染遮罩。超出画幅的几何边界在遮罩比对时裁到画幅边界。

| 原片锚点 | Blender | u_left | u_right | v_bottom | v_top | Δv 近前轮减后轮 | v_center | 最大 RGBA 边界差 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00s | f1 | 0.292951 | 0.993993 | 0.787400 | -0.251187 | — | — | 1.015 |
| 0.88s | f54 | 0.359826 | 1.028773 | 0.793106 | -0.197297 | +0.149562 | — | 0.500 |
| 1.76s | f107 | 0.243541 | 1.135883 | 0.899280 | -0.260030 | +0.222532 | — | 0.500 |
| 2.73s | f165 | 0.108634 | 1.065428 | 0.874115 | -0.039140 | — | — | 0.557 |
| 3.60s | f217 | 0.010860 | 0.759344 | 0.759346 | 0.123122 | — | — | 0.865 |
| 4.73s | f285 | 0.298027 | 0.611598 | 0.589200 | 0.236447 | — | 0.412823 | 0.612 |

早段使用 Hero 局部机位偏移、偏航、俯仰、焦距和水平光轴偏移。立方校准量经五次包络在 f217 前 C² 归零。`[216,360)` 的相机数据与已验收 v1 后段逐值差为 `0.0`。过渡在 `5.90s / i=354` 完成，冻结 `[360,3255)` 的 2,895 帧、3,064 条镜头记录中，位置、四元数、焦距、偏移最大绝对差均为 `0.0`。

前 3.60s 偏航速度反号 0 次。峰值加速度 47.510542 m/s²，峰值偏航速度 39.631734°/s，峰值俯仰速度 22.625528°/s，最大绝对滚转 0.000013699°。6.00s 接缝的值、一阶差分和二阶差分相对冻结主轨的最大差均为 `0.0`。

## 交通和遮挡

关闭 21 辆 Three.js 旧代理车的视口、渲染和可见性动画。v1 的灰色遮挡来自 `DYN__haul__HaulTraffic-4`。v2 在 2.75–3.25s 的 2,387 条近距离射线未发现非地面静态遮挡物。

| 单元 | 布置基准 | x_h 局部 m | y_h 局部 m | 沿 +Y 的世界速度 m/s |
|---|---:|---:|---:|---:|
| `Traffic_DistLeft_0p88s` | f54 | -27.000 | +86.000 | -12.000 |
| `Traffic_FgPass_3p00s` | f181 | -15.500 | -6.000 | +26.000 |
| `Traffic_Oncoming1_3p87s` | f233 | +17.000 | -0.000 | +21.000 |
| `Traffic_Oncoming2_4p98s` | f300 | +16.000 | +14.000 | +17.000 |

- f1–f70 的视锥保守检查在画面右半无次车候选。f54 的远车和 Hero 剪影分离。
- 前景车在 f178、f184、f187 的实渲染遮幅为 88.90%、97.97%、100.00%，到 f217 已出画。f178 同原片对照可见真实驾驶室近掠，f187 是货斗侧板铺满画面。
- f233 只有 1 辆对向车可见，驾驶室与货斗交界 `u=[0.38,0.65]` 内有 14,249 个可见像素，占该车可见像素 95.68%。Hero 挡住该车 16,107 个像素。
- f300 只有 1 辆对向车可见。2 号车的驾驶室有 1,780 个像素露出在 Hero 货斗左侧，Hero 实际遮住 2 号车货斗 135 个像素。

## 共享网格、接地与净距

5 辆车共用 44 个 Mesh datablock 和 567,094 个唯一三角面，新增唯一网格与唯一三角面均为 `0`。每辆车的 12 个轮子各有 361 个 LINEAR 转角关键帧，包含片尾子帧扫掠所需的边界键。行进方向累计弧长通过 `Δθ=Δs_local/1.33 m` 绑定。Hero 最大单步转角误差 0.000014457 rad，5 辆车合计的峰值为 0.000029621 rad，最大接地摆线前向误差 0.000017800 m。

4 辆交通车统一缩放 `0.501676`，车根高度 `Z=45.00 m`。17,328 条轮底接地射线全部命中，最大误差 0.001953 m。全车队道路平面上的保守包络最小分离距离为 0.499841 m，其中 Hero 对任一交通车最小 2.757390 m。

BVHTree 覆盖 360 帧和每帧 4 份子采样，共 1,441 个相机与车辆评估姿态。检查车身净距及 60 个旋转轮子的实际变换，用移动部件各自的局部坐标扫掠相机和近裁切点。相机与 Hero 最小 3.346397 m，与交通车最小 0.492087 m，近裁切面采样点最小 0.404610 m。子帧射线命中 0，近裁切检查命中 0。

另行打开交付 .blend，复核 360 帧相机与 JSON 的 Blender 存储精度比较为 `0.0`，5 辆车的 Mesh 指针仍共享，60 个轮转曲线及 21 辆隐藏的旧车均存在。冻结目录和签收资产在本轮操作前后有 495 项文件 SHA-256 一致。

## MP4

顶部按 `crop=920:360:0:0` 取原片并缩放至 1024×400，底部为同帧 1024×400 Workbench。原片帧按 `round(i × 24 / 60)` 取样。FFprobe 实测 H.264 / yuv420p，1024×800，SAR 1:1，60/1 fps，360 帧，精确 6.000000 s。FFmpeg `-xerror` 完整解码 360 帧，错误为 0。10 个关键帧的原片半屏配对检查通过，最低 PSNR 39.417 dB。

## 交付文件

- [MP4 上下对照](stage1_0_to_6s_workbench_compare_v2_1k60.mp4) · 3,827,139 bytes
  - SHA-256 `5a4fc0ec4884e99120c3fe539925b1a84c4efb4a5e7de077982b2c6cbef22cbd`
- [六锚点叠图](anchors_6frame_workbench_overlay_v2.png) · 2,081,910 bytes · 1894×1370
  - SHA-256 `02c32cdcc52aa67688d199aa22c290abcac745891f2d12efdc5536fe32c28ff9`
- [f233 / f300 交通对照](traffic_3p87s_4p98s_compare.png) · 1,243,316 bytes · 1894×918
  - SHA-256 `7d0186bca284740319c0853b76af8eb9cae1efe473c530f19939abc0e979f3cc`
- [MP4 解码抽帧](mp4_decode_verify_sheet_v2.png) · 1,602,570 bytes · 2632×836
  - SHA-256 `d6790372e8020a7f2582d8917a7ae938dc2d3fd2968572bfb1988dd220c402b4`
- [Blender 场景](stage1_layout_v2_0_to_6s.blend) · 70,363,614 bytes
  - SHA-256 `7c65a98d51fea3f6440f4631a22216fca813eca567c0202b5248ca40eb6e2c67`
- [相机数据](calibrated_camera_v2_0_to_6s.json) · 178,428 bytes
  - SHA-256 `1862bfc62aa2c9d91c806fee9f129b42ecc609a1355e94941ebe3fe8cb5f8c2b`
- [场景审计](stage1_v2_audit_metrics.json) · 225,407 bytes
  - SHA-256 `be0ae3c38a666420be074394406de92029ff4802d24299bfce2e668188e94c52`
- [视频验证](mp4_verify_metrics_v2.json) · 4,572 bytes
  - SHA-256 `fc434d43b3d6b78e6fae725705d6e63d389c82612edf6b606d421a1fc3c52f72`

构建记录见 [stage1_build_v2.log](stage1_build_v2.log)。逐帧渲染位于 `wb_seq_1k60/f00001.png` 至 `f00360.png`。`overlay_raw/` 包含六组透明黏土和实测可见锐边线框，`audit_masks/` 包含 6 张 Hero 遮罩、17 张全景车辆 ID 和 2 张单车遮罩。

本轮新增代码为 `blender/scripts/build_stage1_layout_v2.py`、`blender/scripts/stage1_calib_v2_r2.json`、`blender/scripts/compose_stage1_overlay_v2.py`、`blender/scripts/encode_stage1_compare_mp4_v2.py`。交付产物均位于 `output/blender/milestone-c-stage1-layout-v2/`。

## 已执行的验收命令

从 `E:/workspace/blender/earth-longtake` 执行，三个命令均返回 0。

```powershell
& 'E:/software/blender/blender.exe' -b --factory-startup --python-exit-code 2 --python 'blender/scripts/build_stage1_layout_v2.py' -- --mode full *> 'output/blender/milestone-c-stage1-layout-v2/stage1_build_v2.log'
& 'E:/software/blender/5.3/python/bin/python.exe' -B 'blender/scripts/compose_stage1_overlay_v2.py' --ffmpeg 'E:/software/iphonemirror/tools/ffmpeg/ffmpeg.exe'
& 'E:/software/blender/5.3/python/bin/python.exe' -B 'blender/scripts/encode_stage1_compare_mp4_v2.py' --ffmpeg 'E:/software/iphonemirror/tools/ffmpeg/ffmpeg.exe' --ffprobe 'E:/workspace/video/episodes/2026-11-27-nvidia-storm-short2/03_制作过程/remotion/short2-v1/node_modules/@remotion/compositor-win32-x64-msvc/ffprobe.exe'
```
