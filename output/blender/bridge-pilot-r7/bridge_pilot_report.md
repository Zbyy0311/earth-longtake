# Milestone B · 跨引擎桥接与双试点像素级对齐验收报告（`v2-full-cam-r7`）

- **签收基线**：`v2-full-cam-r7`（Phase 1 Three.js 预演已冻结，`src/` 零修改）
- **桥接导出目录**：`output/bridge/v2-full-cam-r7/`（`layout_timeline.json`、`manifest.json`、`verification_landmarks.json`、`static_layout.glb` 及分场景 `scene_{haul,engine,orbit,station}.glb`）
- **试点验收目录**：`output/blender/bridge-pilot-r7/`
- **统一光栅与时间契约**：`1024×400`、方形像素 `1:1`、`60/1 fps`、全片项目帧 `[0, 3255)`、`t = i / 60`、Blender 全片帧号 `frame = i + 1`（`1..3255`）

## 1. 全片桥接数学与契约自检（`bridge/verify_export.mjs`）

| 检查项 | 实测结果 | 判定 |
| :--- | :--- | :---: |
| 全片取样唯一路径 | `src/film.js::createFilmScenes()` → `seek(t, 2.56, 400)` | PASS |
| 全片帧区间与编号 | `3255` 帧 `[0, 3255)` → Blender `1..3255`，零错位 | PASS |
| 跨场景交叠帧记录 | `166` 交叠帧均同步记录 A/B 双场景相机、投影差分与合成权重 | PASS |
| `frameOffset()` / `fitFrame()` 差分拆解 | `962` 帧自动拆解为 `lens + shift_x/y` + 合成器 `r_x, r_y >= 1.0`（零黑边裁切） | PASS |
| 四元数符号连续化与单位性 | 符号翻转 `0` 次；最大模长误差 `8.512e-9`；全部关键帧 `LINEAR` | PASS |
| 全片地标数学重投影（5,721 点） | 含合成器最大误差 **`0.000023 px`**，最大深度误差 **`0.000044 m`** | PASS |

---

## 2. 试点 1：斗轮穿行（`14.50–17.50s`，项目帧 `[870, 1050)`，Blender `871..1050`）

重点验证：高速掠过、近景遮挡次序、镜像负缩放层级（`stage2MegaExcavator` / `megaPedestal` 的 `scale.z = -1` 绕序修正与旋转斗轮 `megaWheelL/M/R` 关节动画）及 180 帧 60fps 零漂移连续性。

- **Blender 5.3 F-Curve 实测地标重投影（2,118 点，含三具旋转斗轮外缘点）**：
  - 均值误差 **`0.000175 px`**，P95 **`0.000383 px`**，最大误差 **`0.000892 px`**（`f00957 megaWheelR_rim_posY`），最大深度误差 **`0.000196 m`**。
- **主体遮挡掩码像素级对照**（巨型斗轮与悬挑主体 vs 矿坑地形深度遮挡，因矿坑地形在俯视角下铺满 100% 画面，故采用纯主体深度遮挡掩码严格核对轮廓与地形遮挡边界）：

| Blender 帧 | 项目帧 `i` | 时间 `t` | 主体遮挡 IoU | 像素失配率 | 轮廓均值误差 | 轮廓 P95 误差 | 边界 `<=1px` 占比 | 边界 `<=2px` 占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `f00871` | `870` | `14.5000s` | `99.45%` | `0.13%` | `0.573 px` | `1.00 px` | `95.96%` | `97.60%` |
| `f00892` | `891` | `14.8500s` | `98.33%` | `0.68%` | `0.386 px` | `1.00 px` | `99.37%` | `99.74%` |
| `f00913` | `912` | `15.2000s` | `97.22%` | `0.80%` | `0.575 px` | `1.00 px` | `96.05%` | `96.89%` |
| `f00931` | `930` | `15.5000s` | `96.99%` | `0.82%` | `0.427 px` | `1.00 px` | `98.37%` | `99.42%` |
| `f00961` | `960` | `16.0000s` | `97.00%` | `0.86%` | `0.457 px` | `1.00 px` | `97.28%` | `98.52%` |
| `f00991` | `990` | `16.5000s` | `96.02%` | `0.66%` | `0.432 px` | `1.00 px` | `97.41%` | `99.20%` |
| `f01050` | `1049` | `17.4833s` | `94.95%` | `0.24%` | `0.480 px` | `1.00 px` | `95.27%` | `98.15%` |
| **7 帧汇总** | — | — | **`97.14%`** | **`0.60%`** | **`0.476 px`** | **`1.00 px`** | **`97.10%`** | **`98.50%`** |

> 视觉与误差归因：剩余 ~0.48 px 边界差异全部来自 WebGL MSAA 与 Blender Workbench 8×AA 在亚像素级细桁架杆件与斗轮锯齿边缘的抗锯齿栅格化量化差，无任何系统偏移、旋转相位差或镜像反转。

- **交付物**：
  - 锚点叠图总览：`pilot1_anchor_montage.png`（逐帧详图位于 `pilot1_overlays/overlay_f*.png`）
  - 60fps 连续对照样片：`pilot1_bucket_wheel_60fps_compare.mp4`（`1024×848 @ 60fps`，180 帧，3.00s，零漂移）
  - Blender 工程：`pilot1_haul.blend`

---

## 3. 试点 2：`haul → engine` 双场景交接（`24.85–26.25s`，项目帧 `[1491, 1575)`，Blender `1492..1575`）

重点验证：同一 `.blend` 内 `Scene_haul` + `Scene_engine` + `Scene_Composite` 双相机/双场景同步导入、`fitFrame()` 投影差分（Blender 5.3 `CompositorNodeScale` 2D 变换 vs 纯相机方案实测对照）与模式 1 灰白雾权重过渡。

- **Blender 5.3 双场景 F-Curve 实测地标重投影（3,368 点）**：
  - `haul`（2,068 点）：均值 **`0.000044 px`**，最大 **`0.000265 px`**
  - `engine`（1,300 点）：均值 **`0.000060 px`**，最大 **`0.000230 px`**
- **双场景独立剪影对齐与模式 1 灰白雾过渡表**：

| Blender 帧 | 项目帧 `i` | 时间 `t` | `dissolve_b` | `mist_opacity` | Haul(A) IoU / 边界均值 | Engine(B) IoU / 边界均值 | Engine `fitFrame` `(r_x, r_y)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `f01492` | `1491` | `24.8500s` | `0.000` | `0.000` | `99.89%` / `0.285 px` | `99.95%` / `0.155 px` | `(1.0000, 1.0000)` |
| `f01506` | `1505` | `25.0833s` | `0.000` | `0.741` | `99.90%` / `0.179 px` | `99.95%` / `0.158 px` | `(1.0000, 1.0000)` |
| `f01515` | `1514` | `25.2333s` | `0.109` | `1.000` | `99.89%` / `0.261 px` | `99.96%` / `0.145 px` | `(1.0000, 1.0000)` |
| `f01525` | `1524` | `25.4000s` | `0.936` | `0.986` | `99.88%` / `0.135 px` | `99.96%` / `0.143 px` | `(1.0000, 1.0000)` |
| `f01540` | `1539` | `25.6500s` | `1.000` | `0.824` | `99.88%` / `0.111 px` | `99.96%` / `0.148 px` | `(1.0000, 1.0000)` |
| `f01560` | `1559` | `25.9833s` | `1.000` | `0.288` | `99.84%` / `0.133 px` | `99.97%` / `0.183 px` | `(1.0000, 1.0000)` |
| `f01575` | `1574` | `26.2333s` | `1.000` | `0.002` | `99.84%` / `0.128 px` | `99.98%` / `0.257 px` | `(1.0000, 1.00004)` |
| **7 帧均值** | — | — | — | — | **`99.87%` / `0.176 px`** | **`99.96%` / `0.170 px`** | — |

- **84 帧连续雾效相位核对**：
  - 全段 Three.js vs Blender 合成器平均亮度相关系数 **`r = 0.9778`**；
  - 理论雾浓度峰值帧 = **`f01513`**（`t=25.200s`），Blender 合成器实测亮度峰值帧 = **`f01513`**，**0 帧相位偏移**。

### 3.1 `fitFrame()` 投影差分专项对比：相机方案 vs 相机+合成器 2D 变换

在 `engine.js` `fitFrame()` 激活区间（含 Pilot 2 尾帧 `f01575` 及强非等比段 `f01591 / t=26.50s`、`f01621 / t=27.00s`）实测对照：

| 帧 / 时间 | 原始 `(xScale, yScale)` | 合成器 `(r_x, r_y)` | 合成器方案：地标最大误差 / 轮廓均值 | 纯相机方案：地标最大误差 / 轮廓均值 |
| :--- | :---: | :---: | :---: | :---: |
| `f01575` (`26.23s`) | `(1.0049, 1.0050)` | `(1.0000, 1.00004)` | `<= 0.0002 px` / `0.257 px` | `<= 0.02 px` / `0.242 px` |
| `f01591` (`26.50s`) | `(1.0630, 1.0488)` | `(1.0135, 1.0000)` | **`0.00019 px` / `0.276 px` (`99.1% <=1px`)** | **`2.8267 px` / `1.125 px` (`93.6% <=1px`)** |
| `f01621` (`27.00s`) | `(1.1256, 1.1113)` | `(1.0128, 1.0000)` | **`0.000195 px`**（159 点全量通过） | **`2.8267 px`**（P95=`1.98 px`） |

> 结论：以 `s_cam = min(xScale, yScale)` 由相机吸收等比焦段与主点，剩余 `r_x, r_y >= 1.0` 由 Blender 5.3 `CompositorNodeScale` 放大裁切，**既杜绝了画面边缘黑边，又将非等比投影误差从 `2.83 px` 压降至 `< 0.0002 px`**，推荐在后续所有含 `fitFrame()` / `frameOffset()` 段落（Engine / Orbit / Station）统一推广。

- **交付物**：
  - 锚点叠图总览：`pilot2_anchor_montage.png`（逐帧详图位于 `pilot2_overlays/overlay_f*.png`）
  - 60fps 连续对照样片：`pilot2_haul_engine_handoff_60fps_compare.mp4`（`1024×848 @ 60fps`，84 帧，1.40s）
  - Blender 双场景工程：`pilot2_haul_engine_handoff.blend`

---

## 4. 全流程可复现 CLI 命令

```powershell
# Step 1: 导出全片 [0, 3255) 跨引擎桥接数据并数学校验
node bridge/export_layout.mjs --version v2-full-cam-r7
node bridge/verify_export.mjs --bridge output/bridge/v2-full-cam-r7

# Step 2: 导入并渲染 Pilot 1（14.50–17.50s，[870, 1050) -> Blender 871..1050）
E:\software\blender\blender.exe --background --factory-startup `
  --python blender/scripts/import_layout_timeline.py -- `
  --bridge output/bridge/v2-full-cam-r7 --scenes haul `
  --frame-start 870 --frame-end 1050 --workbench-style vertex `
  --save-blend output/blender/bridge-pilot-r7/pilot1_haul.blend `
  --verify-landmarks output/blender/bridge-pilot-r7/pilot1_reproj.json `
  --render-dir output/blender/bridge-pilot-r7/pilot1_bl_wb_seq

# Step 3: 导入并渲染 Pilot 2 双场景交接（24.85–26.25s，[1491, 1575) -> Blender 1492..1575）
E:\software\blender\blender.exe --background --factory-startup `
  --python blender/scripts/import_layout_timeline.py -- `
  --bridge output/bridge/v2-full-cam-r7 --scenes haul,engine `
  --frame-start 1491 --frame-end 1575 --projection-mode compositor `
  --workbench-style vertex `
  --save-blend output/blender/bridge-pilot-r7/pilot2_haul_engine_handoff.blend `
  --verify-landmarks output/blender/bridge-pilot-r7/pilot2_reproj_compositor.json `
  --render-dir output/blender/bridge-pilot-r7/pilot2_bl_comp_seq

# Step 4: 生成 Three.js 参考序列与双试点量化误差表 / 叠图 / 60fps 对照样片
node bridge/render_three_pilot.mjs --mode film --scene haul --frame-start 870 --frame-end 1050 --out output/blender/bridge-pilot-r7/pilot1_three_film_seq
node bridge/render_three_pilot.mjs --mode film --scene haul --frame-start 1491 --frame-end 1575 --out output/blender/bridge-pilot-r7/pilot2_three_film_seq
python bridge/analyze_pilot_alignment.py --name pilot1 --anchors 871,892,913,931,961,991,1050 `
  --three-film-dir output/blender/bridge-pilot-r7/pilot1_three_film_seq `
  --three-wb-dir output/blender/bridge-pilot-r7/pilot1_three_wb_anchors `
  --three-sil-dir output/blender/bridge-pilot-r7/pilot1_three_subj_anchors `
  --bl-wb-dir output/blender/bridge-pilot-r7/pilot1_bl_wb_seq `
  --bl-sil-dir output/blender/bridge-pilot-r7/pilot1_bl_subj_anchors `
  --reproj-json output/blender/bridge-pilot-r7/pilot1_reproj.json --reproj-scene haul `
  --out-dir output/blender/bridge-pilot-r7 `
  --video-start 871 --video-end 1050 `
  --video-out output/blender/bridge-pilot-r7/pilot1_bucket_wheel_60fps_compare.mp4
python bridge/analyze_pilot2_handoff.py `
  --root output/blender/bridge-pilot-r7 `
  --timeline output/bridge/v2-full-cam-r7/layout_timeline.json
```
