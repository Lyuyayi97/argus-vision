# RDK X5 装甲板台架视觉

C++17 ROS 2 相机与识别节点使用同一套话题。相机提供原图与对应的标定参数。识别节点也能处理录包中的原图，用 ONNX 建立后续与 BPU 比对的基准。

## 在 RDK X5 构建

把本目录放在 ROS 2 工作区的 `src/robomaster_bench` 下。在板端加载 ROS 2 Humble，安装 OpenCV 开发包、yaml-cpp 开发包和海康 Linux AArch64 MVS SDK。以下假定 SDK 位于 `/opt/MVS`。

```bash
colcon build --packages-select robomaster_bench --cmake-args -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
source install/setup.bash
```

CMake 找不到 MVS 头文件或库时，只构建识别节点。若安装结构不同，可指定 `MVS_INCLUDE_DIR` 和 `MVS_LIBRARY`。运行相机前关闭占用相机的 MVS 客户端。

```bash
ros2 run robomaster_bench mvs_camera_cpp --ros-args -p calibration:=/absolute/path/camera.yaml
```

首次标定时省略 `calibration` 参数。相机保持当前曝光设置。检查日志里的帧号缺口和 SDK 错误，以及话题帧率。原始设备计数保存在 `/camera/frame_metadata`，图像与内参的 ROS 时间戳使用板端主机收帧时刻。

## 运行识别

### SZURPVision 模型资料与本地标定

用 [SZURPVision 模型说明](https://github.com/SZURPVision/26_NNDeployment_Lib_and_Detection_Models#41-装甲板四关键点模型) 核对 Infantry V8 的输入输出契约。现有 FP32 文件已在 X5 跑通过样例，发布结果包含颜色、类别和原图四点。上游提供的 V5 模型使用另一种张量格式，直接替换模型文件会触发格式检查。上游 README 的速度数据来自其测试硬件和运行时，仅用于了解测试方法。X5 的性能以自己的日志为准。

本项目的相机参数以 X5 实测的 `~/robomaster_cpp_ws/camera.yaml` 和同一相机的 `/camera/camera_info` 回读为准。标定文件对应 1280×1024 原图，模型输入缩放后得到的四点已映射回原图像素。使用与标定时一致的镜头焦点和 ROI，并用未参与标定的棋盘图核对中心和外围误差。上游样例可用于验证二维识别输出。没有该视频对应相机的标定与距离真值时，不能用它验证本机的测距精度。

所附 Infantry v8 模型输入为 `[1,3,480,640]`，输出为 `[1,21,6300]`，依次为 4 路颜色、9 路装甲类型和 4 个二维关键点。节点将关键点映射回原图，并用四点外接矩形生成检测框。

```bash
ros2 run robomaster_bench armor_detector --check-video ./models/armor_infantry_v8_fp32.onnx ./samples/sample_armor.mp4
ros2 run robomaster_bench armor_detector --ros-args -p model:="$PWD/models/armor_infantry_v8_fp32.onnx"
```

从包源码目录执行上面两条命令。仅检测可省略尺寸。启用 PnP 时，添加 `-p light_spacing_m:=实测值 -p light_length_m:=实测值`，单位米，并让相机节点发布匹配的标定。四点发布顺序为左上、右上、右下、左下。无匹配内参、四点不满足几何条件或误差超过 `max_reprojection_px` 时保留二维结果。IPPE 的可见解按重投影误差选取，近平视的双解需要用已知台架角度验证。

单装甲板台架可以额外设置 `bench_axis` 和 `bench_zero_normal`，都用相机光学坐标系下的三维向量。程序先把法向投影到垂直台架轴的平面，再求相对零位的有符号角度。当一帧只有一个检测并且其位姿有效时，发布 `bench_raw_rad` 与 `bench_filtered_rad`。滤波用原帧时间差，测量间隔超过 250 ms 时重新初始化。初始滤波参数还需用同步台架角度数据校验。

- `/armor/detections` 每条 JSON 包含 `stamp_ns`、原图框、类别索引、四点、位姿状态、帧龄和累计覆盖数。用 `stamp_ns` 匹配原图。
- `/armor/raw_poses` 的 header 来自同一张原图。有效检测的 `pose_index` 指向该帧位姿列表。
- `frame_age_ms` 在 X5 同一系统时钟下计算。电脑回放板端录包时，要使用统一的模拟时钟并确认其与图像 header 对齐，或只比较检测结果并忽略该字段。

```bash
ros2 bag record -o bench_static /camera/image_raw /camera/camera_info \
  /camera/frame_metadata /armor/detections /armor/raw_poses
```

现有 `qt_preview.py` 可以预览及导出标定 YAML。BPU 后端仍待实现。BPU 需要装甲板专用的编译模型与实际张量布局，使用 ONNX 基准对照检测框、类别和置信度。

## 2026-12-04 优化：X5 实时窗口 + 免输入尺寸测距

- **X5 本地实时窗口**：`armor_detector` 内置显示线程，按相机帧率刷新画面，叠加最近一次识别的四点、颜色、类别、置信度、距离和准星。左上角显示相机 FPS、显示 FPS、识别 FPS、推理耗时和结果滞后。按 `q` / `ESC` 退出。没有 DISPLAY 时自动关窗口，改看 `/armor/debug_image`（缩小后的叠加图，有订阅才发布）。
- **免输入长宽**：按类别自动选尺寸。小装甲 `0.135 × 0.055 m`，大装甲 `0.225 × 0.055 m`，`large_armor_classes` 默认 `[1, 8]`（英雄、大基地）。平衡步兵用大装甲时追加 `3/4/5`。仍可用 `light_spacing_m` / `light_length_m` 手动覆盖。只要相机加载了 `camera.yaml` 就自动 PnP，JSON 新增 `armor_size`、`distance_m`、`depth_m`、`infer_ms`。
- **提速**：ONNX Runtime 推理线程默认 `CPU 核数 − 2`（原来固定 2），预处理缓冲复用；相机默认 `LatestImagesOnly` 取最新帧，可选 `exposure_us`、`gain_db`、`frame_rate`。
- 新增 `--view-video`：不接相机，用样例视频弹窗看识别效果。

```bash
bash run_armor.sh --view-video                 # 样例视频弹窗
bash run_armor.sh ~/robomaster_cpp_ws/camera.yaml   # 相机 + 识别 + 测距 + 窗口
EXPOSURE_US=3000 THREADS=6 bash run_armor.sh ~/robomaster_cpp_ws/camera.yaml
```
