#!/usr/bin/env bash
set -e
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="$(cd -- "$package_dir/../.." && pwd)"
if [[ -z "${ROS_DISTRO:-}" ]]; then
  source /opt/ros/humble/setup.bash
fi

# Keep compiler outputs on the guest filesystem, where symlinks work normally.
output_dir="${ROBOMASTER_BUILD_DIR:-$HOME/.local/state/robomaster_cpp}"
mkdir -p "$output_dir"
cd "$workspace_dir"
colcon --log-base "$output_dir/log" build \
  --base-paths "$package_dir" \
  --build-base "$output_dir/build" --install-base "$output_dir/install" \
  --packages-select robomaster_bench --cmake-args -DCMAKE_BUILD_TYPE=Release

source "$output_dir/install/setup.bash"
ros2 run robomaster_bench armor_detector --check-video \
  "$package_dir/models/armor_infantry_v8_fp32.onnx" \
  "$package_dir/samples/sample_armor.mp4"
