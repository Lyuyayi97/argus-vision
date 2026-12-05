#!/usr/bin/env python3
"""
测距诊断：读取一帧识别结果和相机内参，算出“像素尺寸 → 距离”的每一步，找出测距偏差原因。

用法（run_armor.sh 正在运行时，另开一个 X5 终端）：
  source /opt/tros/humble/setup.bash
  python3 diag_distance.py --true-distance 0.30      # 卷尺量的真实距离（米）
"""

import argparse
import json
import math
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--true-distance", type=float, help="卷尺测得的相机到装甲板中心的距离（米）")
    p.add_argument("--frames", type=int, default=10, help="取多少帧有检测的结果求平均")
    a = p.parse_args()

    rclpy.init()
    node = rclpy.create_node("diag_distance")
    state = {"info": None, "dets": []}
    node.create_subscription(CameraInfo, "/camera/camera_info",
                             lambda m: state.__setitem__("info", m), qos_profile_sensor_data)

    def on_det(msg):
        d = json.loads(msg.data)
        if d["detections"]:
            state["dets"].append(d["detections"][0])

    node.create_subscription(String, "/armor/detections", on_det, qos_profile_sensor_data)
    deadline = time.time() + 30
    while rclpy.ok() and len(state["dets"]) < a.frames and time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()

    info, dets = state["info"], state["dets"]
    if not dets:
        raise SystemExit("30 秒内没收到装甲板检测，请把装甲板放到画面中。")
    if info is None or info.k[0] <= 0:
        raise SystemExit("没收到有效 camera_info：run_armor.sh 需要带 camera.yaml 启动。")

    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    widths, heights, dists = [], [], []
    for det in dets:
        tl, tr, br, bl = det["points"]
        widths.append((math.dist(tl, tr) + math.dist(bl, br)) / 2)
        heights.append((math.dist(tl, bl) + math.dist(tr, br)) / 2)
        if det.get("pose_valid"):
            dists.append(det["distance_m"])
    w_px = sum(widths) / len(widths)
    h_px = sum(heights) / len(heights)
    det = dets[-1]
    size = det.get("armor_size", "?")
    assumed_w = {"small": 0.135, "large": 0.225}.get(size)

    print(f"相机内参       fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}  图像 {info.width}x{info.height}")
    print(f"畸变 D         {[round(v, 4) for v in info.d]}")
    print(f"识别类别       {det['color']} {det['class_name']}  按 {size} 装甲板尺寸计算")
    print(f"四点像素宽/高  {w_px:.1f} px / {h_px:.1f} px   (宽高比 {w_px / max(h_px, 1e-6):.2f}，"
          f"小装甲理论约 2.45，大装甲约 4.1)")
    print(f"程序输出距离   {sum(dists) / len(dists):.3f} m（{len(dists)}/{len(dets)} 帧位姿有效）" if dists
          else "程序输出距离   位姿全部无效")
    if assumed_w:
        print(f"针孔模型估算   fx × {assumed_w} / {w_px:.1f}px = {fx * assumed_w / w_px:.3f} m")
    if a.true_distance:
        real_w = w_px * a.true_distance / fx
        real_h = h_px * a.true_distance / fy
        expect_px = fx * (assumed_w or 0.135) / a.true_distance
        print(f"\n按真实距离 {a.true_distance:.2f} m 反推：")
        print(f"  关键点之间的实际宽度应为 {real_w * 100:.1f} cm，高度 {real_h * 100:.1f} cm")
        print(f"  如果真是标准装甲板，四点像素宽应约 {expect_px:.0f} px，实际只有 {w_px:.0f} px")
        print("\n判断：")
        if abs(real_w - (assumed_w or 0.135)) / (assumed_w or 0.135) > 0.25:
            print("  → 像素宽和尺寸对不上：要么四个关键点没落在灯条两端（看窗口里点的位置），")
            print("    要么实物不是标准装甲板。用尺子量灯条中心距/灯条长，运行时传：")
            print(f"    -p light_spacing_m:={real_w:.3f} -p light_length_m:={real_h:.3f}  (先核对点位)")
        else:
            print("  → 尺寸与像素一致，偏差来自标定 (fx 或畸变)，请重新标定 camera.yaml。")


if __name__ == "__main__":
    main()
