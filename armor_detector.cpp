#include <opencv2/calib3d.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#ifdef ARMOR_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Image = sensor_msgs::msg::Image;
using Info = sensor_msgs::msg::CameraInfo;
using Clock = std::chrono::steady_clock;

constexpr const char *kWindow = "armor_detector";
constexpr const char *colors[] = {"blue", "red", "white", "purple"};
constexpr const char *classes[] = {"sentry", "hero", "engineer", "infantry_3",
    "infantry_4", "infantry_5", "outpost", "base_small", "base_large"};
// BGR drawing colors that match the armor color index.
const cv::Scalar draw_colors[] = {{255, 140, 0}, {0, 0, 255}, {230, 230, 230}, {255, 0, 255}};

int default_threads() {
  // Leave two cores for the camera node, DDS and the display thread.
  const unsigned cores = std::thread::hardware_concurrency();
  return cores > 2 ? int(cores) - 2 : 1;
}

bool has_display() {
  const char *x11 = std::getenv("DISPLAY");
  const char *wayland = std::getenv("WAYLAND_DISPLAY");
  return (x11 && *x11) || (wayland && *wayland);
}

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Detection {
  cv::Rect box;
  int label;
  int color;
  float confidence;
  std::vector<cv::Point2f> points;  // top-left, top-right, bottom-right, bottom-left
};

class Yolo {
public:
  Yolo(const std::string &path, float threshold, int threads)
#ifdef ARMOR_USE_ONNXRUNTIME
      : threshold_(threshold) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads > 0 ? threads : default_threads());
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, path.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
  }
#else
      : net_(cv::dnn::readNetFromONNX(path)), threshold_(threshold) {
    cv::setNumThreads(threads > 0 ? threads : default_threads());
  }
#endif

  std::vector<Detection> detect(const cv::Mat &frame) {
    constexpr int input_width = 640, input_height = 480;
    const double scale = std::min(double(input_width) / frame.cols, double(input_height) / frame.rows);
    const int width = std::clamp(cvRound(frame.cols * scale), 1, input_width);
    const int height = std::clamp(cvRound(frame.rows * scale), 1, input_height);
    const int left = (input_width - width) / 2;
    const int top = (input_height - height) / 2;
    input_.create(input_height, input_width, CV_8UC3);
    input_.setTo(cv::Scalar::all(124));
    cv::resize(frame, input_(cv::Rect(left, top, width, height)), {width, height}, 0, 0, cv::INTER_LINEAR);
    cv::dnn::blobFromImage(input_, blob_, 1.0 / 255, {}, {}, true);
#ifdef ARMOR_USE_ONNXRUNTIME
    const std::array<int64_t, 4> dims{1, 3, input_height, input_width};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, blob_.ptr<float>(), blob_.total(),
                                                  dims.data(), dims.size());
    const char *input_names[] = {input_name_.c_str()};
    const char *output_names[] = {output_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
    const auto shape = outputs.front().GetTensorTypeAndShapeInfo();
    if (shape.GetShape() != std::vector<int64_t>{1, 21, 6300} ||
        shape.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::runtime_error("Expected Infantry v8 output [1,21,6300] float32");
    }
    const cv::Mat rows(21, 6300, CV_32F, outputs.front().GetTensorMutableData<float>());
#else
    net_.setInput(blob_);
    const cv::Mat output = net_.forward();
    if (output.dims != 3 || output.size[0] != 1 || output.size[1] != 21 ||
        output.size[2] != 6300 || output.type() != CV_32F) {
      throw std::runtime_error("Expected Infantry v8 output [1,21,6300] float32");
    }
    const cv::Mat rows(21, 6300, CV_32F, const_cast<float *>(output.ptr<float>()));
#endif
    std::vector<Detection> detections;
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    const auto pixel = [](double value, int bound) {
      return cvRound(std::clamp(value, 0.0, double(bound)));
    };
    for (int i = 0; i < rows.cols; ++i) {
      int label = 0;
      for (int c = 1; c < 9; ++c) {
        if (rows.at<float>(4 + c, i) > rows.at<float>(4 + label, i)) label = c;
      }
      const float score = rows.at<float>(4 + label, i);
      if (!std::isfinite(score) || score <= threshold_) continue;
      int color = 0;
      for (int c = 1; c < 4; ++c) {
        if (rows.at<float>(c, i) > rows.at<float>(color, i)) color = c;
      }
      std::vector<cv::Point2f> points;
      for (int point : {0, 3, 2, 1}) {
        points.emplace_back((rows.at<float>(13 + 2 * point, i) - left) / scale,
                            (rows.at<float>(14 + 2 * point, i) - top) / scale);
      }
      if (!std::all_of(points.begin(), points.end(), [](const auto &p) {
        return std::isfinite(p.x) && std::isfinite(p.y);
      })) continue;
      const auto minmax_x = std::minmax_element(points.begin(), points.end(),
          [](const auto &a, const auto &b) { return a.x < b.x; });
      const auto minmax_y = std::minmax_element(points.begin(), points.end(),
          [](const auto &a, const auto &b) { return a.y < b.y; });
      const int x0 = pixel(minmax_x.first->x, frame.cols);
      const int x1 = pixel(minmax_x.second->x, frame.cols);
      const int y0 = pixel(minmax_y.first->y, frame.rows);
      const int y1 = pixel(minmax_y.second->y, frame.rows);
      if (x1 <= x0 || y1 <= y0) continue;
      const cv::Rect box(x0, y0, x1 - x0, y1 - y0);
      detections.push_back({box, label, color, score, std::move(points)});
      boxes.push_back(box);
      scores.push_back(score);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, threshold_, 0.45f, keep);
    std::vector<Detection> result;
    for (size_t i = 0; i < std::min<size_t>(16, keep.size()); ++i) {
      result.push_back(std::move(detections[keep[i]]));
    }
    return result;
  }

private:
#ifdef ARMOR_USE_ONNXRUNTIME
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "armor_detector"};
  Ort::Session session_{nullptr};
  std::string input_name_, output_name_;
#else
  cv::dnn::Net net_;
#endif
  cv::Mat input_, blob_;  // reused between frames to avoid per-frame allocation
  float threshold_;
};

struct Pose {
  cv::Mat rotation;
  cv::Vec3d translation;
  double rms;
};

std::optional<Pose> estimate_pose(const std::vector<cv::Point2f> &points, const Info &info,
                                  double width, double height, double error_limit) {
  if (points.size() != 4 || info.k[0] <= 0 || info.k[4] <= 0 || !cv::isContourConvex(points)) {
    return {};
  }
  const float x = width / 2, y = height / 2;
  const std::vector<cv::Point3f> object{{-x, -y, 0}, {x, -y, 0}, {x, y, 0}, {-x, y, 0}};
  const cv::Matx33d camera(info.k.data());
  std::vector<cv::Mat> rotations, translations;
  cv::solvePnPGeneric(object, points, camera, info.d, rotations, translations,
                      false, cv::SOLVEPNP_IPPE);
  std::optional<Pose> best;
  for (size_t i = 0; i < rotations.size(); ++i) {
    cv::Mat rotation;
    cv::Rodrigues(rotations[i], rotation);
    const auto t = cv::Vec3d(translations[i].ptr<double>());
    const bool in_front = std::all_of(object.begin(), object.end(), [&](const auto &point) {
      return t[2] + rotation.at<double>(2, 0) * point.x +
                    rotation.at<double>(2, 1) * point.y > 0;
    });
    if (!in_front) {
      continue;
    }
    std::vector<cv::Point2f> reprojection;
    cv::projectPoints(object, rotations[i], translations[i], camera, info.d, reprojection);
    const double rms = cv::norm(points, reprojection, cv::NORM_L2) / 2;
    if (rms <= error_limit && (!best || rms < best->rms)) {
      best = Pose{rotations[i], t, rms};
    }
  }
  return best;
}

int64_t stamp_ns(const builtin_interfaces::msg::Time &stamp) {
  return int64_t(stamp.sec) * 1000000000LL + stamp.nanosec;
}

class AngleFilter {
public:
  double update(double angle, int64_t stamp) {
    const double dt = (stamp - stamp_) * 1e-9;
    if (!stamp_ || dt <= 0 || dt > 0.25) {
      state_ = {angle, 0};
      covariance_ = cv::Matx22d(0.01, 0, 0, 1);
    } else {
      const cv::Matx22d transition(1, dt, 0, 1);
      const cv::Vec2d acceleration(dt * dt / 2, dt);
      state_ = transition * state_;
      covariance_ = transition * covariance_ * transition.t() +
          25 * (acceleration * acceleration.t());
      const double residual = std::remainder(angle - state_[0], 2 * CV_PI);
      const cv::Vec2d gain(covariance_(0, 0), covariance_(1, 0));
      const cv::Vec2d k = gain * (1 / (covariance_(0, 0) + 0.0004));
      state_ += k * residual;
      const cv::Matx22d correction(1 - k[0], 0, -k[1], 1);
      covariance_ = correction * covariance_ * correction.t() + 0.0004 * (k * k.t());
    }
    stamp_ = stamp;
    return std::remainder(state_[0], 2 * CV_PI);
  }

private:
  int64_t stamp_ = 0;
  cv::Vec2d state_{};
  cv::Matx22d covariance_{};
};

// ---------- drawing (shared by the live node and --view-video) ----------

struct Drawn {
  std::vector<cv::Point2f> points;
  int label = 0;
  int color = 0;
  float score = 0;
  bool pose_valid = false;
  double distance = 0;  // straight-line distance camera -> armor center, meters
  const char *size_name = "";
};

Drawn to_drawn(const Detection &detection) {
  Drawn item;
  item.points = detection.points;
  item.label = detection.label;
  item.color = detection.color;
  item.score = detection.confidence;
  return item;
}

void draw_items(cv::Mat &canvas, const std::vector<Drawn> &items, double scale, bool stale) {
  for (const auto &item : items) {
    const cv::Scalar color = stale ? cv::Scalar(120, 120, 120) : draw_colors[item.color & 3];
    std::vector<cv::Point> polygon;
    cv::Point2f center(0, 0);
    for (const auto &p : item.points) {
      polygon.emplace_back(cvRound(p.x * scale), cvRound(p.y * scale));
      center += p * float(scale / item.points.size());
    }
    cv::polylines(canvas, polygon, true, color, 2, cv::LINE_AA);
    for (size_t i = 0; i < polygon.size(); ++i) {
      cv::circle(canvas, polygon[i], 4, i == 0 ? cv::Scalar(0, 255, 255) : color, cv::FILLED);
    }
    const cv::Point c(cvRound(center.x), cvRound(center.y));
    cv::drawMarker(canvas, c, cv::Scalar(0, 255, 0), cv::MARKER_CROSS, 18, 2);
    char text[128];
    if (item.pose_valid) {
      std::snprintf(text, sizeof(text), "%s %s %.2f | %.2fm %s", colors[item.color & 3],
                    classes[item.label], item.score, item.distance, item.size_name);
    } else {
      std::snprintf(text, sizeof(text), "%s %s %.2f", colors[item.color & 3],
                    classes[item.label], item.score);
    }
    const auto top = std::min_element(polygon.begin(), polygon.end(),
        [](const auto &a, const auto &b) { return a.y < b.y; });
    const cv::Point origin(polygon.front().x, std::max(18, top->y - 8));
    cv::putText(canvas, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
    cv::putText(canvas, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv::LINE_AA);
  }
}

void draw_hud(cv::Mat &canvas, const std::vector<std::string> &lines) {
  int y = 24;
  for (const auto &line : lines) {
    cv::putText(canvas, line, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
    cv::putText(canvas, line, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    y += 24;
  }
}

class Detector : public rclcpp::Node {
public:
  Detector() : Node("armor_detector") {
    const auto model = declare_parameter<std::string>("model", "");
    const double threshold = declare_parameter<double>("score_threshold", 0.45);
    const int threads = int(declare_parameter<int64_t>("threads", 0));
    // Optional manual override. Leave at 0 to use the built-in RoboMaster armor sizes below.
    width_ = declare_parameter<double>("light_spacing_m", 0);
    height_ = declare_parameter<double>("light_length_m", 0);
    // Built-in sizes of the four light-bar end points (meters). Edit only if your armor differs.
    small_width_ = declare_parameter<double>("small_armor_width_m", 0.135);
    small_height_ = declare_parameter<double>("small_armor_height_m", 0.055);
    large_width_ = declare_parameter<double>("large_armor_width_m", 0.225);
    large_height_ = declare_parameter<double>("large_armor_height_m", 0.055);
    // Class indices that carry large armor: 1 hero, 8 base_large. Add 3/4/5 for balance infantry.
    for (const auto id : declare_parameter("large_armor_classes", std::vector<int64_t>{1, 8})) {
      large_classes_.insert(int(id));
    }
    max_error_ = declare_parameter<double>("max_reprojection_px", 3);
    show_ = declare_parameter<bool>("show", true);
    display_width_ = int(declare_parameter<int64_t>("display_width", 960));
    matched_display_ = declare_parameter<std::string>("display_mode", "live") == "matched";
    overlay_timeout_ms_ = declare_parameter<double>("overlay_timeout_ms", 1500);
    const auto axis = declare_parameter("bench_axis", std::vector<double>{});
    const auto zero = declare_parameter("bench_zero_normal", std::vector<double>{});
    if (!axis.empty() || !zero.empty()) {
      if (axis.size() != 3 || zero.size() != 3) {
        throw std::invalid_argument("Provide both bench_axis and bench_zero_normal in the camera optical frame");
      }
      const cv::Vec3d direction(axis.data()), normal(zero.data());
      const double magnitude = cv::norm(direction);
      if (!(magnitude > 0 && std::isfinite(magnitude))) {
        throw std::invalid_argument("Invalid bench_axis");
      }
      axis_ = direction * (1 / magnitude);
      const auto planar = normal - axis_ * axis_.dot(normal);
      const double length = cv::norm(planar);
      if (!(length > 1e-6 && std::isfinite(length))) {
        throw std::invalid_argument("Invalid bench_zero_normal");
      }
      zero_ = planar * (1 / length);
    }
    if (model.empty() || !(threshold > 0 && threshold < 1) || !(max_error_ > 0) ||
        !((width_ == 0 && height_ == 0) || (width_ > 0 && height_ > 0)) ||
        !(small_width_ > 0 && small_height_ > 0 && large_width_ > 0 && large_height_ > 0) ||
        display_width_ < 160) {
      throw std::invalid_argument("Provide model; armor sizes must be positive (manual override: both or neither)");
    }
    if (show_ && !has_display()) {
      RCLCPP_WARN(get_logger(), "No DISPLAY: local window disabled. View /armor/debug_image instead.");
      show_ = false;
    }
    yolo_ = std::make_unique<Yolo>(model, threshold, threads);
    RCLCPP_INFO(get_logger(), "inference threads=%d, window=%s, armor size=%s",
                threads > 0 ? threads : default_threads(), show_ ? "on" : "off",
                width_ > 0 ? "manual" : "auto (small/large by class)");
    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    output_ = create_publisher<std_msgs::msg::String>("/armor/detections", qos);
    poses_ = create_publisher<geometry_msgs::msg::PoseArray>("/armor/raw_poses", qos);
    debug_ = create_publisher<Image>("/armor/debug_image", qos);
    images_ = create_subscription<Image>("/camera/image_raw", qos, [this](Image::ConstSharedPtr msg) {
      ++received_;
      {
        std::lock_guard view_lock(view_mutex_);
        view_frame_ = msg;
      }
      std::lock_guard lock(mutex_);
      if (pending_) {
        ++overwritten_;
      }
      pending_ = std::move(msg);
      ready_.notify_one();
    });
    infos_ = create_subscription<Info>("/camera/camera_info", rclcpp::SensorDataQoS(),
        [this](Info::ConstSharedPtr msg) {
      std::lock_guard lock(mutex_);
      info_[stamp_ns(msg->header.stamp)] = std::move(msg);
      if (info_.size() > 16) {
        info_.erase(info_.begin());
      }
      ready_.notify_one();
    });
    worker_ = std::thread([this] { run(); });
    display_ = std::thread([this] { display_loop(); });
  }

  ~Detector() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    stop_display_ = true;
    ready_.notify_one();
    worker_.join();
    display_.join();
  }

private:
  struct Overlay {
    int64_t stamp = 0;
    Image::ConstSharedPtr frame;
    std::vector<Drawn> items;
    double infer_ms = 0;
    bool calibrated = false;
  };

  void run() {
    auto period_start = Clock::now();
    size_t processed = 0;
    while (true) {
      Image::ConstSharedPtr image;
      Info::ConstSharedPtr info;
      size_t overwritten;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || pending_; });
        if (stopping_) {
          return;
        }
        const auto deadline = Clock::now() + std::chrono::milliseconds(3);
        ready_.wait_until(lock, deadline, [this] {
          return stopping_ || info_.count(stamp_ns(pending_->header.stamp)) != 0;
        });
        if (stopping_) {
          return;
        }
        image = std::move(pending_);
        const auto entry = info_.find(stamp_ns(image->header.stamp));
        if (entry != info_.end()) {
          info = entry->second;
        }
        overwritten = overwritten_;
      }
      try {
        process(image, info.get(), overwritten);
        ++processed;
      } catch (const std::exception &error) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
      }
      const double seconds = std::chrono::duration<double>(Clock::now() - period_start).count();
      if (seconds >= 2) {
        detector_fps_ = processed / seconds;
        RCLCPP_INFO(get_logger(), "detector %.1f FPS, infer %.0f ms, overwritten=%zu",
                    processed / seconds, last_infer_ms_.load(), overwritten);
        period_start = Clock::now();
        processed = 0;
      }
    }
  }

  void select_size(int label, double &width, double &height, const char *&name) const {
    if (width_ > 0) {
      width = width_, height = height_, name = "manual";
    } else if (large_classes_.count(label)) {
      width = large_width_, height = large_height_, name = "large";
    } else {
      width = small_width_, height = small_height_, name = "small";
    }
  }

  void process(const Image::ConstSharedPtr &image_ptr, const Info *info, size_t overwritten) {
    const Image &image = *image_ptr;
    if (image.encoding != "bgr8" || image.width == 0 || image.height == 0 ||
        image.step < size_t(3) * image.width || image.data.size() < size_t(image.step) * image.height) {
      throw std::runtime_error("Expected a well-formed bgr8 image");
    }
    const cv::Mat frame(image.height, image.width, CV_8UC3,
                        const_cast<uint8_t *>(image.data.data()), image.step);
    const auto infer_start = Clock::now();
    const auto detections = yolo_->detect(frame);
    const double infer_ms = ms_since(infer_start);
    last_infer_ms_ = infer_ms;
    geometry_msgs::msg::PoseArray poses;
    poses.header = image.header;
    std::ostringstream json;
    const auto stamp = stamp_ns(image.header.stamp);
    json << "{\"stamp_ns\":" << stamp << ",\"overwritten\":" << overwritten
         << ",\"infer_ms\":" << infer_ms << ",\"detections\":[";
    bool first = true;
    // PnP only needs a matching camera_info; armor sizes come from the class when not given.
    const bool calibrated = info && info->width == image.width && info->height == image.height &&
        info->header.frame_id == image.header.frame_id && info->distortion_model == "plumb_bob" &&
        info->d.size() == 5 && info->k[0] > 0 && info->k[4] > 0;
    Overlay overlay;
    overlay.stamp = stamp;
    overlay.frame = image_ptr;
    overlay.infer_ms = infer_ms;
    overlay.calibrated = calibrated;
    for (const auto &detection : detections) {
      const auto &points = detection.points;
      double armor_width = 0, armor_height = 0;
      const char *size_name = "";
      select_size(detection.label, armor_width, armor_height, size_name);
      const auto pose = calibrated ? estimate_pose(points, *info, armor_width, armor_height, max_error_)
                                   : std::nullopt;
      Drawn item = to_drawn(detection);
      item.size_name = size_name;
      const auto &box = detection.box;
      json << (first ? "" : ",") << "{\"class_id\":" << detection.label
           << ",\"class_name\":\"" << classes[detection.label] << "\""
           << ",\"color\":\"" << colors[detection.color] << "\""
           << ",\"armor_size\":\"" << size_name << "\""
           << ",\"score\":" << detection.confidence << ",\"box\":[" << box.x << "," << box.y
           << "," << box.width << "," << box.height << "],\"points\":[";
      first = false;
      for (size_t i = 0; i < points.size(); ++i) {
        json << (i ? "," : "") << "[" << points[i].x << "," << points[i].y << "]";
      }
      json << "],\"pose_valid\":" << (pose ? "true" : "false");
      if (pose) {
        geometry_msgs::msg::Pose message;
        const auto r = cv::Vec3d(pose->rotation.ptr<double>());
        const double angle = cv::norm(r);
        const double factor = angle > 1e-12 ? std::sin(angle / 2) / angle : 0.5;
        message.position.x = pose->translation[0];
        message.position.y = pose->translation[1];
        message.position.z = pose->translation[2];
        message.orientation.x = r[0] * factor;
        message.orientation.y = r[1] * factor;
        message.orientation.z = r[2] * factor;
        message.orientation.w = std::cos(angle / 2);
        const double distance = cv::norm(pose->translation);
        item.pose_valid = true;
        item.distance = distance;
        json << ",\"pose_index\":" << poses.poses.size() << ",\"distance_m\":" << distance
             << ",\"depth_m\":" << pose->translation[2] << ",\"reprojection_px\":" << pose->rms;
        poses.poses.push_back(message);
        if (zero_ && detections.size() == 1) {
          cv::Mat rotation;
          cv::Rodrigues(pose->rotation, rotation);
          const cv::Vec3d normal(rotation.at<double>(0, 2), rotation.at<double>(1, 2),
                                rotation.at<double>(2, 2));
          const double x = zero_->dot(normal);
          const double y = axis_.dot(zero_->cross(normal));
          if (std::hypot(x, y) > 1e-6) {
            const double raw = std::atan2(y, x);
            json << ",\"bench_raw_rad\":" << raw
                 << ",\"bench_filtered_rad\":" << filter_.update(raw, stamp);
          }
        }
      }
      json << "}";
      overlay.items.push_back(std::move(item));
    }
    json << "],\"frame_age_ms\":" << (get_clock()->now().nanoseconds() - stamp) / 1e6 << "}";
    std_msgs::msg::String output;
    output.data = json.str();
    output_->publish(output);
    poses_->publish(poses);
    std::lock_guard view_lock(view_mutex_);
    overlay_ = std::move(overlay);
  }

  // Runs at camera rate, independent of the (slower) inference thread.
  void display_loop() {
    if (show_) {
      cv::namedWindow(kWindow, cv::WINDOW_NORMAL);
      cv::resizeWindow(kWindow, display_width_, display_width_ * 4 / 5);
    }
    int64_t shown_stamp = -1;
    auto fps_start = Clock::now();
    size_t shown = 0, received_start = received_.load();
    double display_fps = 0, camera_fps = 0;
    while (!stop_display_) {
      const double elapsed = std::chrono::duration<double>(Clock::now() - fps_start).count();
      if (elapsed >= 1.0) {
        const size_t received = received_.load();
        camera_fps = (received - received_start) / elapsed;
        display_fps = shown / elapsed;
        received_start = received;
        shown = 0;
        fps_start = Clock::now();
      }
      const bool publish = debug_->get_subscription_count() > 0;
      Image::ConstSharedPtr frame_msg;
      Overlay overlay;
      if (show_ || publish) {
        std::lock_guard view_lock(view_mutex_);
        overlay = overlay_;
        frame_msg = matched_display_ ? overlay_.frame : view_frame_;
      }
      if (frame_msg && stamp_ns(frame_msg->header.stamp) != shown_stamp &&
          frame_msg->encoding == "bgr8" && frame_msg->width > 0 &&
          frame_msg->data.size() >= size_t(frame_msg->step) * frame_msg->height) {
        const int64_t frame_stamp = stamp_ns(frame_msg->header.stamp);
        const cv::Mat frame(frame_msg->height, frame_msg->width, CV_8UC3,
                            const_cast<uint8_t *>(frame_msg->data.data()), frame_msg->step);
        const double scale = std::min(1.0, double(display_width_) / frame.cols);
        cv::Mat canvas;
        if (scale < 1.0) {
          cv::resize(frame, canvas, {}, scale, scale, cv::INTER_AREA);
        } else {
          frame.copyTo(canvas);
        }
        const double lag_ms = overlay.stamp ? (frame_stamp - overlay.stamp) / 1e6 : 0;
        const double age_ms = overlay.stamp ? (now().nanoseconds() - overlay.stamp) / 1e6 : 0;
        const bool stale = !overlay.stamp || age_ms > overlay_timeout_ms_;
        if (overlay.stamp && age_ms <= 2 * overlay_timeout_ms_) {
          draw_items(canvas, overlay.items, scale, stale);
        }
        char line1[160], line2[160], line3[160];
        std::snprintf(line1, sizeof(line1), "camera %.1f FPS | view %.1f FPS | %ux%u",
                      camera_fps, display_fps, frame_msg->width, frame_msg->height);
        std::snprintf(line2, sizeof(line2), "detector %.1f FPS | infer %.0f ms | result lag %.0f ms",
                      detector_fps_.load(), overlay.infer_ms, matched_display_ ? 0.0 : lag_ms);
        std::snprintf(line3, sizeof(line3), "armors %zu | PnP %s | %s", overlay.items.size(),
                      overlay.calibrated ? "on" : "off (load camera.yaml)",
                      matched_display_ ? "matched frame" : "live frame");
        draw_hud(canvas, {line1, line2, line3});
        if (show_) {
          cv::imshow(kWindow, canvas);
        }
        if (publish) {
          auto msg = std::make_unique<Image>();
          msg->header = frame_msg->header;
          msg->width = canvas.cols;
          msg->height = canvas.rows;
          msg->encoding = "bgr8";
          msg->step = canvas.cols * 3;
          msg->data.assign(canvas.data, canvas.data + size_t(msg->step) * canvas.rows);
          debug_->publish(std::move(msg));
        }
        shown_stamp = frame_stamp;
        ++shown;
      }
      if (show_) {
        const int key = cv::waitKey(5);
        if (key == 27 || key == 'q') {
          RCLCPP_INFO(get_logger(), "Window closed by user");
          rclcpp::shutdown();
          break;
        }
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
    if (show_) {
      cv::destroyAllWindows();
    }
  }

  std::unique_ptr<Yolo> yolo_;
  double width_, height_, max_error_;
  double small_width_, small_height_, large_width_, large_height_;
  std::set<int> large_classes_;
  bool show_ = true;
  bool matched_display_ = false;
  int display_width_ = 960;
  double overlay_timeout_ms_ = 1500;
  cv::Vec3d axis_{};
  std::optional<cv::Vec3d> zero_;
  AngleFilter filter_;
  std::mutex mutex_;
  std::condition_variable ready_;
  bool stopping_ = false;
  std::atomic<bool> stop_display_{false};
  std::atomic<size_t> received_{0};
  std::atomic<double> detector_fps_{0};
  std::atomic<double> last_infer_ms_{0};
  size_t overwritten_ = 0;
  Image::ConstSharedPtr pending_;
  std::map<int64_t, Info::ConstSharedPtr> info_;
  std::mutex view_mutex_;
  Image::ConstSharedPtr view_frame_;
  Overlay overlay_;
  std::thread worker_;
  std::thread display_;
  rclcpp::Subscription<Image>::SharedPtr images_;
  rclcpp::Subscription<Info>::SharedPtr infos_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr output_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr poses_;
  rclcpp::Publisher<Image>::SharedPtr debug_;
};

int check_video(const std::string &model_path, const std::string &video_path, bool view) {
  Yolo model(model_path, 0.45f, 0);
  cv::VideoCapture video(video_path);
  if (!video.isOpened()) throw std::runtime_error("Cannot open sample video");
  if (view && !has_display()) throw std::runtime_error("No DISPLAY: run from the X5 desktop or export DISPLAY=:0");
  cv::Mat frame;
  size_t frames = 0, detections = 0;
  double elapsed = 0;
  while ((view || frames < 30)) {
    if (!video.read(frame)) {
      if (!view || frames == 0) break;
      video.set(cv::CAP_PROP_POS_FRAMES, 0);  // loop the sample for the viewer
      continue;
    }
    const auto start = Clock::now();
    const auto result = model.detect(frame);
    const double ms = ms_since(start);
    elapsed += ms / 1000;
    detections += result.size();
    ++frames;
    if (view) {
      const double scale = std::min(1.0, 960.0 / frame.cols);
      cv::Mat canvas;
      cv::resize(frame, canvas, {}, scale, scale, cv::INTER_AREA);
      std::vector<Drawn> items;
      for (const auto &d : result) items.push_back(to_drawn(d));
      draw_items(canvas, items, scale, false);
      char line[128];
      std::snprintf(line, sizeof(line), "sample video | infer %.0f ms | armors %zu", ms, result.size());
      draw_hud(canvas, {line, "press q / ESC to quit"});
      cv::imshow(kWindow, canvas);
      const int key = cv::waitKey(1);
      if (key == 27 || key == 'q') break;
    }
  }
  if (!frames) throw std::runtime_error("Sample video contains no readable frame");
  std::cout << "frames=" << frames << " detections=" << detections
            << " mean_inference_ms=" << elapsed * 1000 / frames
            << " threads=" << default_threads() << '\n';
  return 0;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc == 4 && (std::string(argv[1]) == "--check-video" || std::string(argv[1]) == "--view-video")) {
    try {
      return check_video(argv[2], argv[3], std::string(argv[1]) == "--view-video");
    } catch (const std::exception &error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    rclcpp::spin(std::make_shared<Detector>());
  } catch (const std::exception &error) {
    RCLCPP_FATAL(rclcpp::get_logger("armor_detector"), "%s", error.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
