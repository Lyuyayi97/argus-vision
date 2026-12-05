#include <MvCameraControl.h>
#include <yaml-cpp/yaml.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Image = sensor_msgs::msg::Image;
using Info = sensor_msgs::msg::CameraInfo;
using Clock = std::chrono::steady_clock;

void check(int code, const char *operation) {
  if (code != MV_OK) {
    std::ostringstream message;
    message << operation << ": 0x" << std::hex << static_cast<unsigned>(code);
    throw std::runtime_error(message.str());
  }
}

template <size_t N>
std::string sdk_text(const unsigned char (&text)[N]) {
  return std::string(text, std::find(text, text + N, 0));
}

struct Camera {
  void *handle = nullptr;
  bool opened = false;
  bool grabbing = false;
  ~Camera() {
    if (grabbing) MV_CC_StopGrabbing(handle);
    if (opened) MV_CC_CloseDevice(handle);
    if (handle) MV_CC_DestroyHandle(handle);
  }
};

struct Buffer {
  void *handle;
  MV_FRAME_OUT frame{};
  ~Buffer() {
    if (frame.pBufAddr) MV_CC_FreeImageBuffer(handle, &frame);
  }
};

template <size_t N>
void read_matrix(const YAML::Node &node, std::array<double, N> &result) {
  const auto values = node["data"].as<std::vector<double>>();
  if (values.size() != N) {
    throw std::runtime_error("Unexpected calibration matrix dimensions");
  }
  std::copy(values.begin(), values.end(), result.begin());
}

Info read_calibration(const std::string &path) {
  Info info;
  if (path.empty()) {
    return info;
  }
  const auto yaml = YAML::LoadFile(path);
  info.width = yaml["image_width"].as<unsigned>();
  info.height = yaml["image_height"].as<unsigned>();
  info.distortion_model = yaml["distortion_model"].as<std::string>();
  read_matrix(yaml["camera_matrix"], info.k);
  read_matrix(yaml["rectification_matrix"], info.r);
  read_matrix(yaml["projection_matrix"], info.p);
  info.d = yaml["distortion_coefficients"]["data"].as<std::vector<double>>();
  return info;
}

void capture(rclcpp::Node &node) {
  const auto model = node.declare_parameter<std::string>("model", "MV-CU013-A0UC");
  const auto serial = node.declare_parameter<std::string>("serial", "");
  const auto path = node.declare_parameter<std::string>("calibration", "");
  const auto frame_id = node.declare_parameter<std::string>("frame_id", "camera_optical_frame");
  auto info = read_calibration(path);
  const auto qos = rclcpp::SensorDataQoS();
  const auto images = node.create_publisher<Image>("/camera/image_raw", qos);
  const auto infos = node.create_publisher<Info>("/camera/camera_info", qos);
  const auto metadata = node.create_publisher<std_msgs::msg::String>("/camera/frame_metadata", qos);

  MV_CC_DEVICE_INFO_LIST devices{};
  check(MV_CC_EnumDevices(MV_USB_DEVICE, &devices), "Enumerate MVS USB devices");
  MV_CC_DEVICE_INFO *selected = nullptr;
  for (unsigned i = 0; i < devices.nDeviceNum; ++i) {
    auto *device = devices.pDeviceInfo[i];
    const auto &usb = device->SpecialInfo.stUsb3VInfo;
    if (sdk_text(usb.chModelName) == model && (serial.empty() || sdk_text(usb.chSerialNumber) == serial)) {
      if (selected) throw std::runtime_error("Multiple matching cameras, set the serial parameter");
      selected = device;
    }
  }
  if (!selected) throw std::runtime_error("MVS did not enumerate the requested camera");
  Camera camera;
  check(MV_CC_CreateHandle(&camera.handle, selected), "Create camera handle");
  check(MV_CC_OpenDevice(camera.handle, MV_ACCESS_Exclusive, 0), "Open camera");
  camera.opened = true;
  check(MV_CC_SetEnumValue(camera.handle, "TriggerMode", 0), "Set free-run mode");
  // Optional camera settings. 0 / negative keeps whatever the camera currently uses.
  const double exposure_us = node.declare_parameter<double>("exposure_us", 0.0);
  const double gain_db = node.declare_parameter<double>("gain_db", -1.0);
  const double frame_rate = node.declare_parameter<double>("frame_rate", 0.0);
  const bool latest_only = node.declare_parameter<bool>("latest_only", true);
  const auto warn = [&](int code, const char *what) {
    if (code != MV_OK) {
      RCLCPP_WARN(node.get_logger(), "%s failed: 0x%08x", what, static_cast<unsigned>(code));
    }
  };
  if (exposure_us > 0) {
    warn(MV_CC_SetEnumValue(camera.handle, "ExposureAuto", 0), "ExposureAuto=Off");
    warn(MV_CC_SetFloatValue(camera.handle, "ExposureTime", float(exposure_us)), "ExposureTime");
  }
  if (gain_db >= 0) {
    warn(MV_CC_SetEnumValue(camera.handle, "GainAuto", 0), "GainAuto=Off");
    warn(MV_CC_SetFloatValue(camera.handle, "Gain", float(gain_db)), "Gain");
  }
  const double gamma = node.declare_parameter<double>("gamma", 0.0);
  if (gamma > 0) {
    warn(MV_CC_SetBoolValue(camera.handle, "GammaEnable", true), "GammaEnable");
    warn(MV_CC_SetEnumValue(camera.handle, "GammaSelector", 1), "GammaSelector=User");
    warn(MV_CC_SetFloatValue(camera.handle, "Gamma", float(gamma)), "Gamma");
  }
  if (frame_rate > 0) {
    warn(MV_CC_SetBoolValue(camera.handle, "AcquisitionFrameRateEnable", true), "AcquisitionFrameRateEnable");
    warn(MV_CC_SetFloatValue(camera.handle, "AcquisitionFrameRate", float(frame_rate)), "AcquisitionFrameRate");
  }
  if (latest_only) {
    // Always hand out the newest frame instead of the oldest queued one: lower latency.
    warn(MV_CC_SetGrabStrategy(camera.handle, MV_GrabStrategy_LatestImagesOnly), "GrabStrategy=LatestImagesOnly");
  }
  MVCC_FLOATVALUE exposure{};
  MVCC_FLOATVALUE gain{};
  if (MV_CC_GetFloatValue(camera.handle, "ExposureTime", &exposure) == MV_OK) {
    MV_CC_GetFloatValue(camera.handle, "Gain", &gain);
    RCLCPP_INFO(node.get_logger(), "Exposure %.1f us, gain %.2f dB, latest_only=%s", exposure.fCurValue,
                gain.fCurValue, latest_only ? "true" : "false");
  }
  check(MV_CC_StartGrabbing(camera.handle), "Start capture");
  camera.grabbing = true;
  auto start = Clock::now();
  size_t received = 0, failures = 0, gaps = 0;
  uint32_t previous = 0;
  bool have_previous = false;
  while (rclcpp::ok()) {
    Buffer buffer{camera.handle};
    const int status = MV_CC_GetImageBuffer(camera.handle, &buffer.frame, 500);
    if (status != MV_OK) {
      ++failures;
      RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 2000,
                          "MVS GetImageBuffer: 0x%08x", static_cast<unsigned>(status));
      continue;
    }
    const auto stamp = node.now();
    const auto &raw = buffer.frame.stFrameInfo;
    if (!path.empty() && (info.width != raw.nWidth || info.height != raw.nHeight)) {
      throw std::runtime_error("Live dimensions differ from calibration");
    }
    auto image = std::make_unique<Image>();
    image->header.stamp = stamp;
    image->header.frame_id = frame_id;
    image->width = raw.nWidth;
    image->height = raw.nHeight;
    image->encoding = "bgr8";
    image->step = 3 * image->width;
    image->data.resize(size_t(image->step) * image->height);
    MV_CC_PIXEL_CONVERT_PARAM convert{};
    convert.nWidth = raw.nWidth;
    convert.nHeight = raw.nHeight;
    convert.pSrcData = buffer.frame.pBufAddr;
    convert.nSrcDataLen = raw.nFrameLen;
    convert.enSrcPixelType = raw.enPixelType;
    convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
    convert.pDstBuffer = image->data.data();
    convert.nDstBufferSize = image->data.size();
    check(MV_CC_ConvertPixelType(camera.handle, &convert), "Convert to BGR");
    if (convert.nDstLen != image->data.size()) throw std::runtime_error("Unexpected BGR byte count");
    info.header = image->header;
    info.width = image->width;
    info.height = image->height;
    infos->publish(info);
    images->publish(std::move(image));
    const uint64_t ticks = (uint64_t(raw.nDevTimeStampHigh) << 32) | raw.nDevTimeStampLow;
    std::ostringstream json;
    json << "{\"stamp_ns\":" << stamp.nanoseconds() << ",\"device_ticks\":" << ticks
         << ",\"frame_number\":" << raw.nFrameNum << "}";
    std_msgs::msg::String meta;
    meta.data = json.str();
    metadata->publish(meta);
    if (have_previous && raw.nFrameNum > previous && raw.nFrameNum - previous > 1) {
      gaps += raw.nFrameNum - previous - 1;
    }
    previous = raw.nFrameNum;
    have_previous = true;
    ++received;
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    if (elapsed >= 2) {
      RCLCPP_INFO(node.get_logger(), "%ux%u %.1f FPS, frame_gaps=%zu, get_errors=%zu",
                  info.width, info.height, received / elapsed, gaps, failures);
      received = gaps = failures = 0;
      start = Clock::now();
    }
  }
}
}  // namespace

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  const auto node = std::make_shared<rclcpp::Node>("mvs_camera");
  int result = 0;
  try {
    check(MV_CC_Initialize(), "Initialize MVS");
    struct Session {
      ~Session() { MV_CC_Finalize(); }
    } session;
    capture(*node);
  } catch (const std::exception &error) {
    RCLCPP_FATAL(node->get_logger(), "%s", error.what());
    result = 1;
  }
  rclcpp::shutdown();
  return result;
}
