# Milestone C 首站独立验模报告 · Hero 重型矿用运载车（`CN171`）

- **唯一视觉基准**：《流浪地球》（2019）原片 `0.00–5.50s`（`crop=920:360:0:0`），严禁沿用 Three.js 旧白模几何
- **资产源码**：[mesh_builder.py](file:///e:/workspace/blender/earth-longtake/blender/slib/mesh_builder.py)、[hero_haul_truck.py](file:///e:/workspace/blender/earth-longtake/blender/slib/assets/hero_haul_truck.py)
- **验模脚本**：[inspect_asset.py](file:///e:/workspace/blender/earth-longtake/blender/scripts/inspect_asset.py)、[compose_inspect_sheets.py](file:///e:/workspace/blender/earth-longtake/blender/scripts/compose_inspect_sheets.py)
- **当前状态**：已完成独立验模（未合入总装），等待人工签收放行后挂载至 `ANCHOR__haul__Hero` 进行 `0.00–5.50s` Workbench 原片叠图与 `4.73s` 起飞构图微调。

## 1. 原片多角度拆解与真实尺寸核对（对照旧 Three.js 白盒纠偏）

基于原片 12 帧代表帧（[movie_ref_0_to_5p5s_sheet.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect/movie_ref_0_to_5p5s_sheet.png)，特别是 `f0021 / f0030 / f0042 / f0063 / f0086 / f0098`）：

| 维度 / 结构项 | 旧 Three.js 白盒（已废弃） | 新建 Hero `CN171` 精模（原片基准） | 改进要点 |
| :--- | :---: | :---: | :--- |
| 总长 × 总宽 × 总高（局部米制） | `24.28 × 7.34 × 6.66 m` | **`25.27 × 9.52 × 8.99 m`** | 宽度 `+29.7%`、高度 `+35.0%`，彻底解决 `0–2.61s` 体量偏矮偏窄 |
| 宽长比 / 高长比 | `0.302` / `0.274` | **`0.377`** / **`0.356`** | 贴合原片 `f0098` 实测高长比（`~0.35`）与 `f0030/f0042` 车头压迫感 |
| 车轮直径 × 胎宽 | `2.88 × 1.36 m` | **`3.24 × 1.56 m`** | 超大矿用宽胎 + 32 组交错斜齿花纹 + 深凹行星减速轮毂 + 16 螺栓 + 青色内环 |
| 轴数与轴距布局 | 6 轴均匀分布 | **6 轴 12 轮（`1` 转向 + `2` 牵引双联 + `3` 挂车三联）** | 还原 `f0086/f0098` 牵引车大轴距高底盘与鹅颈大开口 |
| 车底主大梁离地间隙 | 偏低 | **`2.17 m`**（车轮底面 **`Z = 0.00003 m`**） | 严格落地 `Z = 0`，前视/3/4 视清晰可见高底盘、差速器与悬架减震支柱 |
| 车头与矿斗结构 | 一体平盒 | **高耸方正切角装甲车头 + 阶梯高度差 + 7 道梯形巨型加强筋矿斗 + 前探顶棚** | 还原前双层防撞大灯阵列、驾驶室侧后竖向暖黄示廓灯、登车梯、后视爬梯与护栏 |

## 2. 拓扑、层级、坐标与显存实测（`asset_metrics.json`）

- **局部轴契约（与 `ANCHOR__haul__Hero` 完全一致）**：前向 **`-Y`**、朝上 **`+Z`**、右侧（镜头侧）**`-X`**；左右对称误差 **`0.00000 m`**。
- **可动层级**：`HeroHaulTruck_CN171` → `CN171_ChassisAndSuspension` / `CN171_ArmoredCab` / `CN171_MiningDumpBed` / `CN171_GreeblesAndRails` / `CN171_LightingArray` / `CN171_WheelsGroup` → 12 组独立 `PivotSteer_*` + `PivotSpin_*`（前轴支持转向，全部 12 轮独立绕 `X` 轴滚动）。
- **网格与实例化开销**：
  - 唯一 Mesh Datablock：**6 个**（12 具车轮共享 1 个 `CN171_SharedMiningWheel_Mesh`）
  - 唯一顶点数 / 三角面数：**`8,853` 顶点 / `15,734` 三角面**
  - 实例化总三角面数：**`51,330` 三角面**（实例化节省 **`69.3%`** 几何内存）
  - 拓扑与法线自检：退化面 **`0`**、非法坐标 **`0`**；开启 `Backface Culling` 下四视图与线框无任何法线翻转或穿模。
- **独立 Cycles OptiX 渲染开销（RTX 4060 Ti，`1024×400`，`64 spp` + OptiX 降噪，`t=1.76s` 近景特写）**：
  - 单帧耗时：**`1.050 s`**
  - 显存占用：峰值 `3302 MiB`（增量 **`+819 MiB`**，含 OptiX 首次场景/降噪缓冲）。

## 3. 交付物清单与可复现 CLI

- 白膜标准四视图（正/侧/俯/透视）：[whitebox_4view.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect/whitebox_4view.png)
- 零件分色与线框拓扑审计图：[partcolor_and_wireframe.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect/partcolor_and_wireframe.png)
- `0.00s / 0.88s / 1.76s / 3.60s` 真实机位特写 vs 原片对照图：[movie_camera_comparison.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect/movie_camera_comparison.png)
- 独立 Cycles `t=1.76s` 质感/阴影预览：[cycles_hero_1p76s_64spp.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect/raw_views/cycles_hero_1p76s_64spp.png)
- 独立 Blender 工程与量化指标：[hero_haul_truck.blend](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect/hero_haul_truck.blend)、[asset_metrics.json](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect/asset_metrics.json)

```powershell
# 可复现独立验模命令
E:\software\blender\blender.exe --background --factory-startup `
  --python blender/scripts/inspect_asset.py -- `
  --asset hero_haul_truck `
  --bridge output/bridge/v2-full-cam-r7 `
  --ref-dir output/blender/milestone-c-truck-inspect/ref_frames `
  --out output/blender/milestone-c-truck-inspect

python blender/scripts/compose_inspect_sheets.py `
  --out output/blender/milestone-c-truck-inspect `
  --ref-dir output/blender/milestone-c-truck-inspect/ref_frames
```
