"""ROS 2 camera preview and chessboard calibration on a Linux desktop."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import time
from threading import Thread

import cv2
import numpy as np

# The GUI-enabled OpenCV wheel can redirect PyQt5 to its own Qt plugins.
opencv_dir = Path(cv2.__file__).resolve().parent
for variable in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    value = os.environ.get(variable)
    if value and Path(value).resolve().is_relative_to(opencv_dir):
        os.environ.pop(variable)

from PyQt5 import QtCore, QtGui, QtWidgets
import rclpy
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image
import yaml


@dataclass
class View:
    corners: np.ndarray
    size: tuple
    stamp: int
    started: float


def find_view(frame, pattern, stamp, started):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 640 / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCorners(
        small, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(small, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None, None
    ratio = np.array([gray.shape[1] / small.shape[1], gray.shape[0] / small.shape[0]])
    corners = ((corners + 0.5) * ratio - 0.5).astype(np.float32)
    corners = cv2.cornerSubPix(
        gray, corners, (5, 5), (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
    )
    view = View(corners, (frame.shape[1], frame.shape[0]), stamp, started)
    cv2.drawChessboardCorners(small, pattern, ((corners + 0.5) / ratio - 0.5).astype(np.float32), True)
    return view, small


def fit_views(views, cols, rows, square_mm):
    points = np.zeros((cols * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    rms, matrix, distortion, *_ = cv2.calibrateCamera(
        [points] * len(views), [view.corners for view in views], views[0].size, None, None
    )
    return rms, matrix, distortion


class Preview(QtWidgets.QWidget):
    def __init__(self, node, args):
        super().__init__()
        self.node, self.args = node, args
        self.frame = None
        self.received_count = 0
        self.previous_received = 0
        self.receive_fps = 0.0
        self.views = []
        self.last_saved_stamp = None
        self.calibrating = False
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.corner_job = self.fit_job = None
        self.fit_count = 0
        self.fit_result = None
        self.last_scan = 0.0
        self.setWindowTitle("装甲板台架 · 相机预览")
        self.image = QtWidgets.QLabel("等待 X5 相机图像")
        self.image.setAlignment(QtCore.Qt.AlignCenter)
        self.image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.result = QtWidgets.QLabel()
        self.result.setWordWrap(True)

        self.capture = QtWidgets.QPushButton("采集当前角点")
        self.capture.clicked.connect(self.save_view)
        self.solve = QtWidgets.QPushButton("保存标定 YAML")
        self.solve.clicked.connect(self.solve_calibration)
        self.capture.hide()
        self.solve.hide()
        calibration = QtWidgets.QPushButton("相机标定")
        calibration.clicked.connect(self.toggle_calibration)
        sidebar = QtWidgets.QVBoxLayout()
        sidebar.addWidget(calibration)
        sidebar.addWidget(self.capture)
        sidebar.addWidget(self.solve)
        sidebar.addWidget(self.status)
        sidebar.addWidget(self.result)
        self.corner_preview = QtWidgets.QLabel()
        sidebar.addWidget(self.corner_preview)
        sidebar.addStretch()
        layout = QtWidgets.QHBoxLayout(self)
        layout.addWidget(self.image, 3)
        layout.addLayout(sidebar, 1)
        qos = qos_profile_sensor_data
        qos = QoSProfile(depth=1, reliability=qos.reliability, durability=qos.durability)
        node.create_subscription(Image, "/camera/image_raw", self.receive, qos)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self.latest_view = None
        self.displayed_stamp = None
        self.display_start = time.monotonic()
        self.display_count = 0
        self.display_fps = 0.0
        self.resize(1100, 650)

    def receive(self, message):
        if message.encoding == "bgr8" and message.step >= 3 * message.width:
            self.frame = message
            self.received_count += 1

    def toggle_calibration(self):
        self.calibrating = not self.calibrating
        self.capture.setVisible(self.calibrating)
        self.solve.setVisible(self.calibrating)
        self.capture.setEnabled(False)
        self.latest_view = None
        self.corner_preview.clear()
        self.displayed_stamp = None

    def tick(self):
        self.poll_worker()
        msg = self.frame
        if msg is None:
            return
        now = time.monotonic()
        elapsed = now - self.display_start
        if elapsed >= 1.0:
            received = self.received_count
            self.receive_fps = (received - self.previous_received) / elapsed
            self.previous_received = received
            self.display_fps = self.display_count / elapsed
            self.display_count = 0
            self.display_start = now
        board_status = ""
        if self.calibrating:
            state = "已找到，可采集" if self.capture.isEnabled() else "等待新角点"
            board_status = f"\n{self.args.columns} × {self.args.rows} 内角点 · {state}"
        self.status.setText(
            f"{msg.width} × {msg.height}\n"
            f"接收 FPS {self.receive_fps:.1f} · 预览 FPS {self.display_fps:.1f}\n"
            f"已采集 {len(self.views)} 张{board_status}"
        )
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp == self.displayed_stamp:
            return
        self.displayed_stamp = stamp
        data = np.frombuffer(msg.data, dtype=np.uint8)
        if data.size != msg.height * msg.step:
            self.latest_view = None
            self.capture.setEnabled(False)
            return
        frame = data.reshape(msg.height, msg.step)[:, :3 * msg.width].reshape(msg.height, msg.width, 3)
        now = time.monotonic()
        if self.calibrating and self.corner_job is None and self.fit_job is None and now - self.last_scan >= 0.2:
            self.last_scan = now
            self.corner_job = self.worker.submit(
                find_view, frame, (self.args.columns, self.args.rows), stamp, now
            )
        if hasattr(QtGui.QImage, "Format_BGR888"):
            image = QtGui.QImage(msg.data, msg.width, msg.height, msg.step, QtGui.QImage.Format_BGR888)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = QtGui.QImage(rgb.data, msg.width, msg.height, rgb.strides[0], QtGui.QImage.Format_RGB888)
        self.image.setPixmap(QtGui.QPixmap.fromImage(image).scaled(
            self.image.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation
        ))
        self.display_count += 1

    def poll_worker(self):
        if self.corner_job is not None and self.corner_job.done():
            job, self.corner_job = self.corner_job, None
            try:
                view, thumbnail = job.result()
                if self.calibrating:
                    self.latest_view = view
                    if thumbnail is not None:
                        image = QtGui.QImage(thumbnail.data, thumbnail.shape[1], thumbnail.shape[0],
                                             thumbnail.strides[0], QtGui.QImage.Format_Grayscale8)
                        self.corner_preview.setPixmap(QtGui.QPixmap.fromImage(image).scaledToWidth(240))
                    else:
                        self.corner_preview.clear()
            except cv2.error as error:
                self.latest_view = None
                self.result.setText(str(error))
        if self.fit_job is not None and self.fit_job.done():
            job, self.fit_job = self.fit_job, None
            try:
                self.fit_result = job.result()
                self.result.setText(f"{self.fit_count} 张 · 重投影 RMS {self.fit_result[0]:.3f} px")
            except cv2.error as error:
                self.fit_result = None
                self.result.setText(str(error))
        if self.fit_job is None and len(self.views) >= 10 and len(self.views) != self.fit_count:
            self.fit_count = len(self.views)
            self.result.setText(f"正在用 {self.fit_count} 张图计算标定…")
            self.fit_job = self.worker.submit(
                fit_views, tuple(self.views), self.args.columns, self.args.rows, self.args.square_mm
            )
        self.capture.setEnabled(self.calibrating and self.capture_ready())
        self.solve.setEnabled(self.fit_result is not None and self.fit_job is None)

    def capture_ready(self):
        return (
            self.latest_view is not None
            and self.latest_view.stamp != self.last_saved_stamp
            and time.monotonic() - self.latest_view.started < 2.0
        )

    def save_view(self):
        if not self.capture_ready():
            return
        if self.views and self.views[0].size != self.latest_view.size:
            self.result.setText("采集分辨率已改变，请重启标定窗口。")
            return
        self.views.append(self.latest_view)
        self.last_saved_stamp = self.latest_view.stamp
        self.capture.setEnabled(False)

    def solve_calibration(self):
        if self.fit_result is None or self.fit_job is not None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存相机内参", "camera.yaml", "YAML (*.yaml)")
        if not path:
            return
        size = self.views[0].size
        rms, matrix, distortion = self.fit_result
        try:
            projection = np.column_stack((matrix, np.zeros(3)))
            with open(path, "w", encoding="utf-8") as file:
                yaml.safe_dump({
                    "camera_name": "MV-CU013-A0UC",
                    "image_width": size[0], "image_height": size[1],
                    "distortion_model": "plumb_bob",
                    "camera_matrix": {"rows": 3, "cols": 3, "data": matrix.ravel().tolist()},
                    "distortion_coefficients": {"rows": 1, "cols": 5, "data": distortion.ravel().tolist()},
                    "rectification_matrix": {"rows": 3, "cols": 3, "data": np.eye(3).ravel().tolist()},
                    "projection_matrix": {"rows": 3, "cols": 4, "data": projection.ravel().tolist()},
                }, file, sort_keys=False)
        except (cv2.error, OSError) as error:
            self.result.setText(str(error))
            return
        self.result.setText(f"重投影 RMS {rms:.3f} px\n{path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--columns", type=int, required=True, help="chessboard inner corners per row")
    parser.add_argument("--rows", type=int, required=True, help="chessboard inner corners per column")
    parser.add_argument("--square-mm", type=float, required=True)
    args = parser.parse_args()
    if min(args.columns, args.rows) < 3 or not np.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("Use at least 3 by 3 inner corners and a positive square size")
    rclpy.init(args=[])
    node = rclpy.create_node("mvs_qt_preview")
    app = QtWidgets.QApplication([])
    window = Preview(node, args)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    receiver = Thread(target=executor.spin)
    receiver.start()
    window.show()
    try:
        app.exec_()
    finally:
        executor.shutdown()
        receiver.join()
        window.worker.shutdown(wait=False, cancel_futures=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
