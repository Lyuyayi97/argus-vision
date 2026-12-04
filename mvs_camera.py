"""Publish a single Hikrobot USB camera from an RDK X5 ROS 2 environment."""

import argparse
import ctypes as ct
import json
import sys
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
import yaml


def check(code, operation):
    if code:
        raise RuntimeError(f"{operation}: 0x{code & 0xffffffff:08x}")


def calibration(path, width, height):
    info = CameraInfo(width=width, height=height)
    if path:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (config["image_width"], config["image_height"]) != (width, height):
            raise ValueError("Calibration dimensions differ from the camera stream")
        info.distortion_model = config["distortion_model"]
        info.k = config["camera_matrix"]["data"]
        info.d = config["distortion_coefficients"]["data"]
        info.r = config["rectification_matrix"]["data"]
        info.p = config["projection_matrix"]["data"]
    return info


def capture(node, args, sdk):
    devices = sdk.MV_CC_DEVICE_INFO_LIST()
    check(sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_USB_DEVICE, devices), "Enumerate USB cameras")
    matches = []
    for index in range(devices.nDeviceNum):
        device = devices.pDeviceInfo[index].contents
        usb = device.SpecialInfo.stUsb3VInfo
        model = bytes(usb.chModelName).split(b"\0", 1)[0].decode()
        serial = bytes(usb.chSerialNumber).split(b"\0", 1)[0].decode()
        if model == args.model and (args.serial is None or args.serial == serial):
            matches.append(device)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one matching camera, found {len(matches)}. Check model and serial.")

    camera = sdk.MvCamera()
    check(camera.MV_CC_CreateHandle(matches[0]), "Create camera handle")
    try:
        check(camera.MV_CC_OpenDevice(sdk.MV_ACCESS_Exclusive, 0), "Open camera")
        try:
            check(camera.MV_CC_SetEnumValue("TriggerMode", 0), "Set free-run mode")
            exposure = sdk.MVCC_FLOATVALUE()
            if camera.MV_CC_GetFloatValue("ExposureTime", exposure) == 0:
                node.get_logger().info(f"Initial exposure: {exposure.fCurValue:.1f} us")
            check(camera.MV_CC_StartGrabbing(), "Start acquisition")
            try:
                publish_frames(node, args, sdk, camera)
            finally:
                camera.MV_CC_StopGrabbing()
        finally:
            camera.MV_CC_CloseDevice()
    finally:
        camera.MV_CC_DestroyHandle()


def publish_frames(node, args, sdk, camera):
    images = node.create_publisher(Image, "/camera/image_raw", qos_profile_sensor_data)
    infos = node.create_publisher(CameraInfo, "/camera/camera_info", qos_profile_sensor_data)
    metadata = node.create_publisher(String, "/camera/frame_metadata", qos_profile_sensor_data)
    frame = sdk.MV_FRAME_OUT()
    info = None
    buffer = None
    received = failed = gaps = 0
    previous_frame = None
    from time import monotonic
    started = monotonic()
    while rclpy.ok():
        code = camera.MV_CC_GetImageBuffer(frame, 500)
        if code:
            failed += 1
            node.get_logger().warning(f"GetImageBuffer: 0x{code & 0xffffffff:08x}", throttle_duration_sec=2.0)
            continue
        stamp = node.get_clock().now().to_msg()
        try:
            header = frame.stFrameInfo
            width, height = header.nWidth, header.nHeight
            if info is None or (info.width, info.height) != (width, height):
                info = calibration(args.calibration, width, height)
                buffer = (ct.c_ubyte * (width * height * 3))()
            convert = sdk.MV_CC_PIXEL_CONVERT_PARAM()
            convert.nWidth = width
            convert.nHeight = height
            convert.pSrcData = frame.pBufAddr
            convert.nSrcDataLen = header.nFrameLen
            convert.enSrcPixelType = header.enPixelType
            convert.enDstPixelType = sdk.PixelType_Gvsp_BGR8_Packed
            convert.pDstBuffer = buffer
            convert.nDstBufferSize = len(buffer)
            check(camera.MV_CC_ConvertPixelType(convert), "Convert camera pixels to BGR")
            if convert.nDstLen != len(buffer):
                raise RuntimeError(f"Unexpected BGR byte count: {convert.nDstLen}")
            image = Image(width=width, height=height, encoding="bgr8", step=3 * width)
            image.header.stamp = stamp
            image.header.frame_id = args.frame_id
            image.data = bytes(buffer)
            frame_number = int(header.nFrameNum)
            device_ticks = (int(header.nDevTimeStampHigh) << 32) | int(header.nDevTimeStampLow)
        finally:
            check(camera.MV_CC_FreeImageBuffer(frame), "Release SDK image buffer")
        info.header = image.header
        images.publish(image)
        infos.publish(info)
        metadata.publish(String(data=json.dumps({
            "stamp_ns": stamp.sec * 1_000_000_000 + stamp.nanosec,
            "frame_number": frame_number,
            "device_ticks": device_ticks,
        })))
        if previous_frame is not None and frame_number > previous_frame + 1:
            gaps += frame_number - previous_frame - 1
        previous_frame = frame_number
        received += 1
        elapsed = monotonic() - started
        if elapsed >= 5:
            node.get_logger().info(
                f"{width}x{height} published={received / elapsed:.1f} fps "
                f"frame_gaps={gaps} get_errors={failed}"
            )
            received = failed = gaps = 0
            started = monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mvs-python-dir", type=Path, required=True)
    parser.add_argument("--model", default="MV-CU013-A0UC")
    parser.add_argument("--serial")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--frame-id", default="camera_optical_frame")
    args = parser.parse_args()
    if not (args.mvs_python_dir / "MvCameraControl_class.py").is_file():
        parser.error("--mvs-python-dir must contain MvCameraControl_class.py")
    sys.path.insert(0, str(args.mvs_python_dir.resolve()))
    import MvCameraControl_class as sdk

    rclpy.init(args=[])
    node = Node("mvs_camera")
    try:
        check(sdk.MvCamera.MV_CC_Initialize(), "Initialize MVS")
        try:
            capture(node, args, sdk)
        finally:
            sdk.MvCamera.MV_CC_Finalize()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
