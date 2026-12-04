#!/usr/bin/env bash
set -eo pipefail

if [[ $# != 3 ]]; then
  echo "用法：bash $0 内角点列数 内角点行数 方格边长毫米" >&2
  exit 2
fi
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  echo "请从 X5 图形桌面打开终端运行标定。" >&2
  exit 1
fi

package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="$(cd -- "$package_dir/../.." && pwd)"
source /opt/tros/humble/setup.bash
source "$workspace_dir/install/setup.bash"
export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

prefix="$(ros2 pkg prefix robomaster_bench)"
camera="$prefix/lib/robomaster_bench/mvs_camera_cpp"
if [[ ! -x "$camera" ]]; then
  echo "找不到 mvs_camera_cpp，请先编译相机节点。" >&2
  exit 1
fi

cd "$workspace_dir"
"$camera" &
camera_pid=$!
cleanup() {
  kill -TERM "$camera_pid" 2>/dev/null || true
  wait "$camera_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 "$package_dir/qt_preview.py" --columns "$1" --rows "$2" --square-mm "$3"
