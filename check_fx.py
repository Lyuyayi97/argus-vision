#!/usr/bin/env python3
"""
用棋盘格单独检验标定 (fx/fy) 准不准，把“标定问题”和“装甲板尺寸/关键点问题”分开。

把标定用的棋盘格正对相机、放在卷尺量好的距离（如 0.5 m），run_armor.sh 或 mvs_camera_cpp 运行时：
  source /opt/tros/humble/setup.bash
  python3 check_fx.py --cols 10 --rows 7 --square-mm 25 --true-distance 0.50
"""

import argparse

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cols", type=int, required=True, help="内角点列数（标定时填的第一个数）")
    p.add_argument("--rows", type=int, required=True, help="内角点行数")
    p.add_argument("--square-mm", type=float, required=True, help="方格实测边长（毫米）")
    p.add_argument("--true-distance", type=float, help="卷尺量的距离（米），用于对比")
    p.add_argument("--frames", type=int, default=8)
    a = p.parse_args()

    rclpy.init()
    node = rclpy.create_node("check_fx")
    state = {"info": None, "images": []}
    node.create_subscription(CameraInfo, "/camera/camera_info",
                             lambda m: state.__setitem__("info", m), qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/image_raw",
                             lambda m: state["images"].append(m) if len(state["images"]) < 40 else None,
                             qos_profile_sensor_data)

    pattern = (a.cols, a.rows)
    obj = np.zeros((a.cols * a.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square_mm / 1000.0
    results = []
    tries = 0
    while rclpy.ok() and len(results) < a.frames and tries < 300:
        rclpy.spin_once(node, timeout_sec=0.1)
        tries += 1
        info = state["info"]
        if info is None or not state["images"] or info.k[0] <= 0:
            continue
        msg = state["images"].pop()
        state["images"].clear()
        frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        gray = cv2.cvtColor(frame.reshape(msg.height, msg.width, 3), cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH)
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        K = np.array(info.k, dtype=np.float64).reshape(3, 3)
        D = np.array(info.d, dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, corners, K, D)
        if not ok:
            continue
        center = obj.mean(axis=0)
        R, _ = cv2.Rodrigues(rvec)
        c = R @ center + tvec.ravel()
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))))
        results.append((float(np.linalg.norm(c)), float(c[2]), err))
        print(f"  棋盘中心距离 {results[-1][0]:.3f} m  深度 z {results[-1][1]:.3f} m  重投影误差 {err:.2f} px")
    node.destroy_node()
    rclpy.shutdown()

    if not results:
        raise SystemExit("没找到棋盘格：检查内角点数、整块棋盘是否入镜，并确认 run_armor.sh 带了 camera.yaml。")
    dist = float(np.median([r[0] for r in results]))
    print(f"\n棋盘格测得距离（中位数）: {dist:.3f} m")
    if a.true_distance:
        ratio = dist / a.true_distance
        print(f"卷尺距离: {a.true_distance:.3f} m   比值: {ratio:.3f}")
        if abs(ratio - 1) <= 0.05:
            print("→ 标定基本准确（误差 ≤5%）。装甲板测距偏差来自装甲板尺寸或四个关键点位置，用 diag_distance.py 找有效尺寸。")
        else:
            print("→ 棋盘格也测不准：标定 (fx/fy/畸变) 有问题，或标定时填的方格边长/卷尺起点不对。建议重新标定。")


if __name__ == "__main__":
    main()
