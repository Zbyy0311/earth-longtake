# 本机 Blender & GPU Cycles 实测报告（`bridge-pilot-r7`）

- **测试日期**：2026-12-07
- **冻结源版本**：`v2-full-cam-r7`
- **测试场景**：Pilot 1 斗轮穿行代表帧 `f00931`（项目帧 `i=930`，`t=15.5000s`，`pilot1_haul.blend`，约 `2,020,373` 三角面）
- **原始采集数据**：`env_inventory.json`、`cycles_bench/cycles_benchmark.json`

## 1. 本机软件与硬件环境清单

| 项目 | 实测值 |
| :--- | :--- |
| Blender 可执行路径 | `E:\software\blender\blender.exe`（后台批处理）/ `E:\software\blender\blender-launcher.exe`（GUI） |
| Blender 版本 | **5.3.0**（Release，hash `02f0899d78e3`，build date `2026-11-10`） |
| Blender 内置 Python | `3.13.13`（`E:\software\blender\5.3\python\bin\python.exe`，`numpy 2.3.4`） |
| 系统 Python | `3.14.3`（`numpy 2.5.5`，`Pillow 12.2.0`） |
| Node.js / FFmpeg | `Node v24.18.0` / `FFmpeg 9.0.2-full_build` |
| GPU 设备 | **NVIDIA GeForce RTX 4060 Ti**（Compute Capability `8.9`，Driver `617.14`，显存 `8188 MiB`） |
| CPU 设备 | `AMD Ryzen 5 7500F 6-Core Processor`（12 线程） |
| Cycles GPU 后端可用性 | **OPTIX（可用，推荐）**、**CUDA（可用）**；HIP / ONEAPI 不可用 |
| Blender 5.3 API 关键特性 | Layered/Slotted Action（`act.layers[0].strips[0].channelbag(slot)`）、`CompositorNodeTree` + `NodeGroupOutput` + `CompositorNodeScale(Type='Relative')` + `ShaderNodeMix(RGBA)` |

## 2. GPU Cycles 单帧耗时与显存实测（代表帧 `f00931 / t=15.50s`）

测试条件：白膜 Principled BSDF（读取顶点色 `COLOR_0`）、天空环境光 + 平行太阳光、`max_bounces=8`（diffuse=4 / glossy=4 / transmission=4 / volume=2）、自适应采样 `adaptive_threshold=0.02`、AgX 色彩管理。

| 配置标签 | 后端 | 采样 (spp) | 降噪器 | 分辨率 | 单帧墙钟耗时 | 峰值总显存 | 渲染增量显存 | 备注 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `warmup_optix_16spp` | OPTIX | 16 | OptiX | `1024×400` | `1.253 s` | `3647 MiB` | `+1113 MiB` | 首次 OptiX kernel 预热 |
| `optix_32spp_optix` | **OPTIX** | **32** | **OptiX** | `1024×400` | **`0.673 s`** | `3529 MiB` | `+640 MiB` | 极速布局/材质预览 |
| `optix_64spp_optix` | **OPTIX** | **64** | **OptiX** | `1024×400` | **`0.759 s`** | `3608 MiB` | `+587 MiB` | 1K 快速光照/动模样片 |
| `optix_64spp_oidn` | **OPTIX** | **64** | **OIDN** | `1024×400` | **`2.005 s`** | `3604 MiB` | `+595 MiB` | 1K 细结构/桁架高保真降噪 |
| `optix_128spp_oidn` | **OPTIX** | **128** | **OIDN** | `1024×400` | **`1.909 s`** | `3549 MiB` | `+596 MiB` | 自适应采样下与 64spp 耗时接近 |
| `cuda_64spp_oidn` | CUDA | 64 | OIDN | `1024×400` | `2.892 s` | `3511 MiB` | `+587 MiB` | 比 OptiX 慢约 `44%` |
| `cpu_32spp_oidn` | CPU | 32 | OIDN | `1024×400` | `7.278 s` | `2950 MiB` | `+31 MiB` | OptiX 64spp 约 **9.6×** 加速 |
| `optix_64spp_oidn_1920x750` | **OPTIX** | **64** | **OIDN** | `1920×750` | **`6.025 s`** | `3616 MiB` | `+672 MiB` | 2K 宽银幕成片成本基线 |

## 3. 推荐 Cycles 渲染与显存基线（Phase 3/4）

1. **后端锁定**：强制使用 **`OPTIX` + RTX 4060 Ti 独占 GPU**（关闭 CPU 混合渲染以免拖慢 tile/同步），相比 CUDA 提速 ~44%，相比纯 CPU 提速近 10 倍。
2. **显存预算（8 GiB VRAM）**：当前 ~202 万三角面场景增量显存仅 `~0.60–0.67 GiB`，留有约 **`4.5 GiB` 可用余量**供 Milestone C 精模实例化（`MeshBuilder` + Collection Instance）、程序化材质与局部体积雾使用。建议 Phase 4 体积雾与高模资产仍遵守**按镜头分场景（`haul` / `engine` / `orbit` / `station`）独立加载**并开启 `Persistent Data`。
3. **分阶段采样/降噪基线**：
   - **布局 / Lookdev 迭代（`1024×400`）**：`OPTIX`，`32–64 spp`，`adaptive_threshold=0.02`，`OptiX Denoiser`（实测 `0.67–0.76 s/帧`）。
   - **1K 验收样片（`1024×400 @ 60fps`）**：`OPTIX`，`64–128 spp`，`adaptive_threshold=0.015`，`OpenImageDenoise (RGB_ALBEDO_NORMAL)`（实测 `~1.9–2.0 s/帧`，180 帧约 6 分钟）。
   - **成片离线序列（`1920×750 @ 60fps`）**：`OPTIX`，`64–96 spp`（体积雾段 `128 spp`），`OpenImageDenoise (RGB_ALBEDO_NORMAL)`（白膜基准 `~6.0 s/帧`）。

## 4. 可复现命令行

```powershell
# 1. 环境与 GPU 探测
E:\software\blender\blender.exe --background --factory-startup `
  --python blender/scripts/check_env.py -- `
  --out output/blender/bridge-pilot-r7/env_inventory.json

# 2. GPU Cycles 单帧基准（代表帧 f00931 / t=15.50s）
E:\software\blender\blender.exe --background --factory-startup `
  --python blender/scripts/benchmark_cycles.py -- `
  --blend output/blender/bridge-pilot-r7/pilot1_haul.blend `
  --frame 931 `
  --out-dir output/blender/bridge-pilot-r7/cycles_bench
```
