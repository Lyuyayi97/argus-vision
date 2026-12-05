#!/usr/bin/env python3
"""
把曝光/增益/Gamma 写进海康相机内部 Flash（UserSet1，并设为上电默认），
这样相机插到 X5、Windows 或任何电脑上，一上电就是调好的亮度。

在 X5 上用法（无需桌面，SSH 也能跑；运行前先停掉 run_armor.sh / mvs_camera_cpp）：
  python3 hik_apply_params.py --show                         # 只读取当前相机参数
  python3 hik_apply_params.py --auto --save-flash            # 自动调到正常亮度并写入 Flash
  python3 hik_apply_params.py --exposure-us 3000 --gain-db 8 --gamma 0.8 --save-flash
  python3 hik_apply_params.py --params camera_params.yaml --save-flash
"""

import argparse
import ctypes as ct
import os
from pathlib import Path
import platform
import sys
import time


def load_sdk():
    if platform.system() == "Windows":
        roots = [Path(os.environ.get("MVCAM_COMMON_RUNENV", r"C:\Program Files (x86)\MVS\Development"))]
        mvimport = [r / "Samples" / "Python" / "MvImport" for r in roots]
        mvimport.append(Path(r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"))
        for d in (r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64",):
            if Path(d).is_dir():
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    else:
        os.environ.setdefault("MVCAM_COMMON_RUNENV", "/opt/MVS/lib")
        arch = "aarch64" if platform.machine() == "aarch64" else "64"
        mvimport = [Path(f"/opt/MVS/Samples/{arch}/Python/MvImport")]
    for d in mvimport:
        if (d / "MvCameraControl_class.py").is_file():
            sys.path.insert(0, str(d))
            import MvCameraControl_class as sdk  # type: ignore
            return sdk
    raise SystemExit("找不到海康 MVS Python SDK (MvCameraControl_class.py)，请确认已安装 MVS。")


def check(code, what):
    if code != 0:
        raise RuntimeError(f"{what} 失败: 0x{code & 0xFFFFFFFF:08X}")


def get_float(cam, sdk, key):
    v = sdk.MVCC_FLOATVALUE()
    return float(v.fCurValue) if cam.MV_CC_GetFloatValue(key, v) == 0 else None


def get_enum(cam, sdk, key):
    v = sdk.MVCC_ENUMVALUE()
    return int(v.nCurValue) if cam.MV_CC_GetEnumValue(key, v) == 0 else None


def show(cam, sdk, title):
    print(f"[{title}] 曝光={get_float(cam, sdk, 'ExposureTime')} us  "
          f"增益={get_float(cam, sdk, 'Gain')} dB  Gamma={get_float(cam, sdk, 'Gamma')}  "
          f"ExposureAuto={get_enum(cam, sdk, 'ExposureAuto')}  GainAuto={get_enum(cam, sdk, 'GainAuto')}  "
          f"UserSetDefault={get_enum(cam, sdk, 'UserSetDefault')}")


def apply(cam, exposure_us=None, gain_db=None, gamma=None):
    if exposure_us is not None:
        cam.MV_CC_SetEnumValue("ExposureAuto", 0)
        check(cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us)), "设置曝光")
    if gain_db is not None:
        cam.MV_CC_SetEnumValue("GainAuto", 0)
        check(cam.MV_CC_SetFloatValue("Gain", float(gain_db)), "设置增益")
    if gamma is not None:
        cam.MV_CC_SetBoolValue("GammaEnable", True)
        cam.MV_CC_SetEnumValue("GammaSelector", 1)
        cam.MV_CC_SetFloatValue("Gamma", float(gamma))


def mean_brightness(cam, sdk, frames=3):
    """取几帧，返回平均亮度 (0~255)。"""
    import numpy as np
    out = sdk.MV_FRAME_OUT()
    values = []
    for _ in range(frames + 2):  # 丢掉前两帧旧参数的图
        if cam.MV_CC_GetImageBuffer(out, 1000) != 0:
            continue
        try:
            st = out.stFrameInfo
            n = st.nWidth * st.nHeight * 3
            buf = (ct.c_ubyte * n)()
            conv = sdk.MV_CC_PIXEL_CONVERT_PARAM()
            conv.nWidth, conv.nHeight = st.nWidth, st.nHeight
            conv.pSrcData, conv.nSrcDataLen = out.pBufAddr, st.nFrameLen
            conv.enSrcPixelType = st.enPixelType
            conv.enDstPixelType = sdk.PixelType_Gvsp_BGR8_Packed
            conv.pDstBuffer, conv.nDstBufferSize = buf, n
            if cam.MV_CC_ConvertPixelType(conv) == 0:
                values.append(float(np.frombuffer(buf, np.uint8).mean()))
        finally:
            cam.MV_CC_FreeImageBuffer(out)
    return sum(values[-frames:]) / max(1, len(values[-frames:])) if values else -1.0


def auto_tune(cam, sdk, target, max_exposure, gamma):
    """曝光优先（不超过 max_exposure 防拖影），不够再加增益，把画面平均亮度调到 target。"""
    exposure = get_float(cam, sdk, "ExposureTime") or 3000.0
    gain = get_float(cam, sdk, "Gain") or 0.0
    apply(cam, exposure, gain, gamma)
    check(cam.MV_CC_StartGrabbing(), "开始取流")
    try:
        for step in range(20):
            lum = mean_brightness(cam, sdk)
            print(f"  第{step + 1:2d}次: 曝光 {exposure:7.0f} us  增益 {gain:5.2f} dB  -> 平均亮度 {lum:6.1f}")
            if lum < 0:
                raise RuntimeError("取不到图像")
            if abs(lum - target) <= 8:
                break
            ratio = min(4.0, max(0.25, target / max(lum, 1.0)))
            new_exposure = min(max_exposure, max(50.0, exposure * ratio))
            if abs(new_exposure - exposure) > 1:
                exposure = new_exposure
            else:  # 曝光到顶了，用增益补
                gain = min(16.0, max(0.0, gain + 20 * __import__("math").log10(ratio)))
                if gain in (0.0, 16.0) and abs(lum - target) > 8 and step > 3:
                    print("  已到曝光/增益极限：请拧大镜头光圈 (往 F2.8 方向) 或增加照明。")
                    break
            apply(cam, exposure, gain)
            time.sleep(0.05)
    finally:
        cam.MV_CC_StopGrabbing()
    return exposure, gain


def save_flash(cam):
    if cam.MV_CC_SetEnumValueByString("UserSetSelector", "UserSet1") != 0:
        cam.MV_CC_SetEnumValue("UserSetSelector", 1)
    check(cam.MV_CC_SetCommandValue("UserSetSave"), "写入 UserSet1")
    if cam.MV_CC_SetEnumValueByString("UserSetDefault", "UserSet1") != 0:
        cam.MV_CC_SetEnumValue("UserSetDefault", 1)
    print("已写入相机 Flash (UserSet1) 并设为上电默认。拔插相机后仍然生效。")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--show", action="store_true", help="只显示当前参数")
    p.add_argument("--params", type=Path, help="读取 camera_params.yaml (exposure_us / gain_db / gamma)")
    p.add_argument("--exposure-us", type=float)
    p.add_argument("--gain-db", type=float)
    p.add_argument("--gamma", type=float)
    p.add_argument("--auto", action="store_true", help="自动把平均亮度调到 --target")
    p.add_argument("--target", type=float, default=110, help="目标平均亮度，默认 110")
    p.add_argument("--max-exposure-us", type=float, default=5000,
                   help="自动调光时曝光上限，默认 5000us（防装甲板运动拖影）")
    p.add_argument("--save-flash", action="store_true", help="写入相机 Flash 并设为上电默认")
    p.add_argument("--write-yaml", type=Path, default=Path("camera_params.yaml"))
    a = p.parse_args()

    if a.params:
        import yaml
        cfg = yaml.safe_load(a.params.read_text(encoding="utf-8")) or {}
        a.exposure_us = a.exposure_us if a.exposure_us is not None else cfg.get("exposure_us")
        a.gain_db = a.gain_db if a.gain_db is not None else cfg.get("gain_db")
        a.gamma = a.gamma if a.gamma is not None else cfg.get("gamma")

    sdk = load_sdk()
    if hasattr(sdk.MvCamera, "MV_CC_Initialize"):
        sdk.MvCamera.MV_CC_Initialize()
    devices = sdk.MV_CC_DEVICE_INFO_LIST()
    check(sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_USB_DEVICE | sdk.MV_GIGE_DEVICE, devices), "枚举相机")
    if devices.nDeviceNum == 0:
        raise SystemExit("没找到海康相机：检查 USB3 线，并先停掉 run_armor.sh / mvs_camera_cpp / MVS 客户端。")
    info = ct.cast(devices.pDeviceInfo[0], ct.POINTER(sdk.MV_CC_DEVICE_INFO)).contents
    cam = sdk.MvCamera()
    check(cam.MV_CC_CreateHandle(info), "创建句柄")
    try:
        check(cam.MV_CC_OpenDevice(sdk.MV_ACCESS_Exclusive, 0), "打开相机（是否被其他程序占用？）")
        try:
            cam.MV_CC_SetEnumValue("TriggerMode", 0)
            show(cam, sdk, "修改前")
            if a.show:
                return
            if a.auto:
                a.exposure_us, a.gain_db = auto_tune(cam, sdk, a.target, a.max_exposure_us, a.gamma)
            else:
                apply(cam, a.exposure_us, a.gain_db, a.gamma)
            show(cam, sdk, "修改后")
            if a.save_flash:
                save_flash(cam)
            try:
                import yaml
                data = {"exposure_us": get_float(cam, sdk, "ExposureTime"),
                        "gain_db": get_float(cam, sdk, "Gain"),
                        "gamma": get_float(cam, sdk, "Gamma")}
                a.write_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
                print(f"参数已保存: {a.write_yaml.resolve()}")
            except Exception as e:  # noqa: BLE001
                print(f"保存 YAML 跳过: {e}")
        finally:
            cam.MV_CC_CloseDevice()
    finally:
        cam.MV_CC_DestroyHandle()
        if hasattr(sdk.MvCamera, "MV_CC_Finalize"):
            sdk.MvCamera.MV_CC_Finalize()


if __name__ == "__main__":
    main()
