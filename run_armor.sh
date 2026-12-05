#!/usr/bin/env bash
# 用法：
#   bash run_armor.sh                     相机 + 识别 + 光流追帧 + X5 实时窗口（二维识别）
#   bash run_armor.sh camera.yaml         同上，并加载标定：自动按大/小装甲板尺寸测距
#   bash run_armor.sh --check             样例视频自检（终端输出）
#   bash run_armor.sh --view-video        样例视频 + 窗口显示识别结果（不需要相机）
# 可选环境变量：SHOW=false 关闭窗口；EXPOSURE_US=2000 设置曝光；THREADS=6 推理线程数；
#               DISPLAY_MODE=matched 显示与识别结果同一帧；OPTICAL_FLOW=false 关闭光流追帧
set -eo pipefail

package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="$(cd -- "$package_dir/../.." && pwd)"
setup="$workspace_dir/install/setup.bash"

# 优先使用保精度 INT8 量化快速模型 (416x320 全局 + 320x256 ROI)，不存在时自动回退到 FP32
if [[ -n "${MODEL:-}" ]]; then
  model="$MODEL"
elif [[ -r "$package_dir/models/armor_infantry_v8_416_int8.onnx" ]]; then
  model="$package_dir/models/armor_infantry_v8_416_int8.onnx"
elif [[ -r "$package_dir/models/armor_infantry_v8_int8.onnx" ]]; then
  model="$package_dir/models/armor_infantry_v8_int8.onnx"
else
  model="$package_dir/models/armor_infantry_v8_fp32.onnx"
fi

roi_model="${ROI_MODEL:-}"
if [[ -z "$roi_model" && -r "$package_dir/models/armor_infantry_v8_roi320_int8.onnx" ]]; then
  roi_model="$package_dir/models/armor_infantry_v8_roi320_int8.onnx"
fi

if [[ ! -r "$setup" || ! -r "$model" ]]; then
  echo "找不到编译环境或模型。请先在 $workspace_dir 编译，并检查 models 目录。" >&2
  exit 1
fi

if [[ -r /opt/tros/humble/setup.bash ]]; then
  source /opt/tros/humble/setup.bash
else
  source /opt/ros/humble/setup.bash
fi
source "$setup"
export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 通过 SSH 启动时，把窗口显示到 X5 本机已登录的桌面（HDMI 显示器）。
if [[ -z "${DISPLAY:-}" && -S /tmp/.X11-unix/X0 ]]; then
  export DISPLAY=:0
  echo "未设置 DISPLAY，窗口将显示在 X5 本机桌面 :0" >&2
fi

if [[ "${1:-}" == --check && $# == 1 ]]; then
  exec ros2 run robomaster_bench armor_detector --check-video \
    "$model" "$package_dir/samples/sample_armor.mp4"
fi
if [[ "${1:-}" == --view-video && $# == 1 ]]; then
  exec ros2 run robomaster_bench armor_detector --view-video \
    "$model" "$package_dir/samples/sample_armor.mp4"
fi
if (( $# > 1 )); then
  echo "用法：bash $0 [--check | --view-video | 相机标定.yaml]" >&2
  exit 2
fi

camera_args=(--ros-args)
if (( $# == 1 )); then
  if [[ ! -r "$1" ]]; then
    echo "无法读取相机标定文件：$1" >&2
    exit 2
  fi
  camera_args+=(-p "calibration:=$(realpath "$1")")
fi
if [[ -n "${EXPOSURE_US:-}" ]]; then
  camera_args+=(-p "exposure_us:=${EXPOSURE_US}")
fi

# 自动读取亮度参数文件（hik_apply_params.py / hik_tuner.py 生成），没有就用相机 Flash 里的设置。
params_file="${CAMERA_PARAMS:-$workspace_dir/camera_params.yaml}"
if [[ -r "$params_file" ]]; then
  while IFS='=' read -r key value; do
    [[ -n "$value" && "$value" != None ]] || continue
    if [[ "$key" == exposure_us && -n "${EXPOSURE_US:-}" ]]; then continue; fi
    camera_args+=(-p "$key:=$value")
  done < <(python3 - "$params_file" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
for key in ("exposure_us", "gain_db", "gamma"):
    if cfg.get(key) is not None:
        print(f"{key}={float(cfg[key])}")
PY
)
  echo "已加载相机亮度参数：$params_file" >&2
fi

detector_args=(--ros-args -p "model:=$model" -p "show:=${SHOW:-true}"
  -p "threads:=${THREADS:-4}" -p "display_mode:=${DISPLAY_MODE:-live}"
  -p "optical_flow:=${OPTICAL_FLOW:-true}")
if [[ -n "$roi_model" ]]; then
  detector_args+=(-p "roi_model:=$roi_model")
fi

prefix="$(ros2 pkg prefix robomaster_bench)"
executables="$prefix/lib/robomaster_bench"
if [[ ! -x "$executables/mvs_camera_cpp" || ! -x "$executables/armor_detector" ]]; then
  echo "找不到相机或识别程序。请确认编译时找到了 MVS SDK。" >&2
  exit 1
fi
pids=()
cleanup() {
  if (( ${#pids[@]} )); then
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$executables/mvs_camera_cpp" "${camera_args[@]}" &
pids+=("$!")
"$executables/armor_detector" "${detector_args[@]}" &
pids+=("$!")
wait -n "${pids[@]}"
