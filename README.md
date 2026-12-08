# 地表至轨道

按用户提供的《流浪地球》长镜头对照视频重建的 54.25 秒三维短片。本版用矿场内的固定地标校准输送架的转折、平台下料斗、右侧灯架与地面高差，并按相机位移与场景深度生成近景拖影。独立成片为 3840 × 1502、60 fps，使用合成立体声音轨。

| 时间 | 画面 | 可编辑文件 |
| --- | --- | --- |
| 00:00–00:15 | 矿车、拉远、输送架、斗轮矿场和近景钢梁 | src/haul-scene.js、src/haul-path.js、src/haul-survey.js、src/haul-yard.js、src/haul-quarry-rig.js、src/haul-gravel.js、src/haul-loader.js、src/haul-reveal.js、src/haul-handoff.js |
| 00:15–00:24 | 斗轮挖掘机、工业坡道和发动机基座 | src/mine.js、src/quarry-works.js、src/engine-base.js |
| 00:24–00:30 | 穿云和行星发动机点火 | src/engine.js、src/cloud-ray.js |
| 00:30–00:43 | 地球表面、发动机喷流、背光地球 | src/orbit.js |
| 00:43–00:54 | 贴近空间站并拉开全景 | src/station.js |

各场景里的 cameraTrack 数组保存位置、视线、视场角与横滚关键帧。src/film.js 负责云层、蓝色喷流和耀光处的镜头衔接。src/score.js 负责合成配乐、工业声和风声。

src/haul-survey.js 保存从原片固定点估计的 111 组相机位姿，覆盖 5.25–14.42 秒。开头相机以主货车为参照，到 5.25 秒接入退镜轨迹。最后一组估计之后沿轨迹末端缓慢延伸，至 14.97–15.20 秒之间在钢梁掠过时接入矿机段。车辆、支架和钢梁在场景初始化时建立，随路径、取景和实体遮挡进出画面。

earth-longtake-quarry-parallax-comparison.mp4 从参考视频的首个解码帧起配对，共 1,301 对画面，24 fps。上半幅为参考视频中的电影画面，下半幅为 Three.js 重建。earth-longtake-quarry-parallax-detail.mp4 保留原始时码，截取 7.25–11.25 秒。60 fps 独立成片和 24 fps 对照下半幅采用对应帧率渲染。

## 运行

成品目录里的 earth-longtake.html 可直接用支持 WebGL 2 的浏览器打开。它支持离线播放、手动定位、静音与全屏。

修改源码后，在项目目录执行以下命令。MP4 导出需要 Chromium 系浏览器和 FFmpeg。

~~~powershell
npm ci
npm run build
npm run render -- --output=output/earth-longtake-quarry-parallax-24.mp4
~~~

输出位于 output。用 npm run preview 启动本地预览服务，也可以直接打开构建的 HTML。

使用支持 WebCodecs H.264 编码的 Chrome 或 Edge，可导出 60 fps 高分辨率版本。

~~~powershell
npm run render -- --width=3840 --height=1502 --fps=60 --encoder=webcodecs --output=output/earth-longtake-quarry-parallax-4k60.mp4
~~~

用 --start 和 --end 导出指定秒数区间，或用 --stills=4.7,27,51 保存指定时刻的画面。
