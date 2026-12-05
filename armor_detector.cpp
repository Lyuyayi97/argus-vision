#include <opencv2/calib3d.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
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
#include <deque>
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
const cv::Scalar draw_colors[] = {{255, 140, 0}, {0, 0, 255}, {230, 230, 230}, {255, 0, 255}};

int default_threads() {
  const unsigned cores = std::thread::hardware_concurrency();
  return cores >= 8 ? 4 : (cores > 2 ? int(cores) - 2 : 1);
}

bool has_display() {
  const char *x11 = std::getenv("DISPLAY");
  const char *wayland = std::getenv("WAYLAND_DISPLAY");
  return (x11 && *x11) || (wayland && *wayland);
}

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

cv::Point2f quad_center(const std::vector<cv::Point2f> &pts) {
  cv::Point2f c(0.f, 0.f);
  if (pts.empty()) return c;
  for (const auto &p : pts) c += p;
  return c * (1.f / float(pts.size()));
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

    const auto in_shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() == 4 && in_shape[2] > 0 && in_shape[3] > 0) {
      input_height_ = int(in_shape[2]);
      input_width_ = int(in_shape[3]);
    }
  }
#else
      : net_(cv::dnn::readNetFromONNX(path)), threshold_(threshold) {
    cv::setNumThreads(threads > 0 ? threads : default_threads());
  }
#endif

  int input_width() const { return input_width_; }
  int input_height() const { return input_height_; }

  std::vector<Detection> detect(const cv::Mat &frame, cv::Rect roi = {}, float min_score = -1.f,
                                float x_stretch = 1.f) {
    if (roi.empty()) {
      roi = cv::Rect(0, 0, frame.cols, frame.rows);
    } else {
      roi &= cv::Rect(0, 0, frame.cols, frame.rows);
      if (roi.width < 32 || roi.height < 32) {
        roi = cv::Rect(0, 0, frame.cols, frame.rows);
      }
    }
    const cv::Mat view = (roi.width == frame.cols && roi.height == frame.rows) ? frame : frame(roi);
    const float score_cut = min_score > 0.f ? min_score : threshold_;
    const double stretch = std::clamp(double(x_stretch), 1.0, 2.2);

    const double virtual_w = view.cols * stretch;
    const double virtual_h = view.rows;
    const double scale = std::min(double(input_width_) / virtual_w, double(input_height_) / virtual_h);
    const int width = std::clamp(cvRound(virtual_w * scale), 1, input_width_);
    const int height = std::clamp(cvRound(virtual_h * scale), 1, input_height_);
    const int left = (input_width_ - width) / 2;
    const int top = (input_height_ - height) / 2;
    const double scale_x = double(width) / view.cols;
    const double scale_y = double(height) / view.rows;

    input_.create(input_height_, input_width_, CV_8UC3);
    input_.setTo(cv::Scalar::all(124));
    // Use INTER_CUBIC when magnifying small distant (3-6m) crops so light-bar edges stay sharp
    const int interp = (scale_x > 1.05 || scale_y > 1.05) ? cv::INTER_CUBIC : cv::INTER_LINEAR;
    cv::resize(view, input_(cv::Rect(left, top, width, height)), {width, height}, 0, 0, interp);
    cv::dnn::blobFromImage(input_, blob_, 1.0 / 255, {}, {}, true);
#ifdef ARMOR_USE_ONNXRUNTIME
    const std::array<int64_t, 4> dims{1, 3, input_height_, input_width_};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, blob_.ptr<float>(), blob_.total(),
                                                  dims.data(), dims.size());
    const char *input_names[] = {input_name_.c_str()};
    const char *output_names[] = {output_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
    const auto shape_info = outputs.front().GetTensorTypeAndShapeInfo();
    const auto out_dims = shape_info.GetShape();
    if (out_dims.size() != 3 || out_dims[0] != 1 || out_dims[1] != 21 || out_dims[2] <= 0 ||
        shape_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::runtime_error("Expected Infantry v8 output [1,21,N] float32");
    }
    const cv::Mat rows(21, int(out_dims[2]), CV_32F, outputs.front().GetTensorMutableData<float>());
#else
    net_.setInput(blob_);
    const cv::Mat output = net_.forward();
    if (output.dims != 3 || output.size[0] != 1 || output.size[1] != 21 ||
        output.size[2] <= 0 || output.type() != CV_32F) {
      throw std::runtime_error("Expected Infantry v8 output [1,21,N] float32");
    }
    const cv::Mat rows(21, output.size[2], CV_32F, const_cast<float *>(output.ptr<float>()));
#endif
    std::vector<Detection> detections;
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    const auto pixel = [](double value, int bound) {
      return cvRound(std::clamp(value, 0.0, double(bound)));
    };
    const float ox = float(roi.x), oy = float(roi.y);
    for (int i = 0; i < rows.cols; ++i) {
      int label = 0;
      for (int c = 1; c < 9; ++c) {
        if (rows.at<float>(4 + c, i) > rows.at<float>(4 + label, i)) label = c;
      }
      const float score = rows.at<float>(4 + label, i);
      if (!std::isfinite(score) || score <= score_cut) continue;
      int color = 0;
      for (int c = 1; c < 4; ++c) {
        if (rows.at<float>(c, i) > rows.at<float>(color, i)) color = c;
      }
      std::vector<cv::Point2f> points;
      points.reserve(4);
      for (int point : {0, 3, 2, 1}) {
        points.emplace_back(float((rows.at<float>(13 + 2 * point, i) - left) / scale_x) + ox,
                            float((rows.at<float>(14 + 2 * point, i) - top) / scale_y) + oy);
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
    cv::dnn::NMSBoxes(boxes, scores, score_cut, 0.45f, keep);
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
  int input_width_ = 640;
  int input_height_ = 480;
  cv::Mat input_, blob_;
  float threshold_;
};

// ---------- Fast Distant (2m~6m) & High-Tilt (>45°) Light-Bar ROI Proposal ----------

struct Proposal {
  cv::Rect roi;
  float x_stretch = 1.f;
  float priority = 0.f;
};

std::vector<Proposal> propose_lightbar_rois(const cv::Mat &frame) {
  constexpr double s = 0.5;
  cv::Mat small;
  cv::resize(frame, small, {}, s, s, cv::INTER_LINEAR);
  cv::Mat mask(small.rows, small.cols, CV_8UC1, cv::Scalar(0));
  for (int y = 0; y < small.rows; ++y) {
    const auto *row = small.ptr<cv::Vec3b>(y);
    auto *out = mask.ptr<uint8_t>(y);
    for (int x = 0; x < small.cols; ++x) {
      const int b = row[x][0], g = row[x][1], r = row[x][2];
      const int mx = std::max(b, r);
      if ((mx >= 130 && std::abs(b - r) >= 26) || (mx >= 215 && g >= 175 && std::abs(b - r) >= 12)) {
        out[x] = 255;
      }
    }
  }
  static const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {3, 5});
  cv::dilate(mask, mask, kernel);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  struct Bar {
    cv::Point2f c;
    float h;
    float w;
    int color_sign;  // +1 blue, -1 red
  };
  std::vector<Bar> bars;
  for (const auto &cnt : contours) {
    const cv::Rect bb = cv::boundingRect(cnt);
    if (bb.height < 4 || bb.height > 150) continue;
    const cv::RotatedRect rr = cv::minAreaRect(cnt);
    float rw = rr.size.width, rh = rr.size.height, angle = rr.angle;
    if (rw > rh) {
      std::swap(rw, rh);
      angle += 90.f;
    }
    if (rh < 4.f || rh / std::max(1.f, rw) < 1.15f) continue;
    if (std::abs(angle) > 52.f && std::abs(angle - 180.f) > 52.f && std::abs(angle + 180.f) > 52.f) continue;
    const cv::Rect safe = bb & cv::Rect(0, 0, small.cols, small.rows);
    const cv::Scalar mean_bgr = cv::mean(small(safe));
    bars.push_back({rr.center, rh, std::max(1.f, rw), mean_bgr[0] >= mean_bgr[2] ? 1 : -1});
  }
  if (bars.size() > 28) {
    std::partial_sort(bars.begin(), bars.begin() + 28, bars.end(),
                      [](const Bar &a, const Bar &b) { return a.h > b.h; });
    bars.resize(28);
  }

  std::vector<Proposal> raw_props;
  for (size_t i = 0; i < bars.size(); ++i) {
    for (size_t j = i + 1; j < bars.size(); ++j) {
      if (bars[i].color_sign != bars[j].color_sign) continue;
      const float mh = 0.5f * (bars[i].h + bars[j].h);
      if (std::max(bars[i].h, bars[j].h) / std::max(1.f, std::min(bars[i].h, bars[j].h)) > 2.4f) continue;
      if (std::abs(bars[i].c.y - bars[j].c.y) > 1.15f * mh) continue;
      const float dx = std::abs(bars[i].c.x - bars[j].c.x);
      // 0.38*mh allows extreme >65 deg yaw foreshortening; 6.0*mh allows Hero large armor
      if (dx < 0.38f * mh || dx > 6.0f * mh) continue;

      const float cx_full = float((bars[i].c.x + bars[j].c.x) / (2.0 * s));
      const float cy_full = float((bars[i].c.y + bars[j].c.y) / (2.0 * s));
      const float w_full = float(dx / s);
      const float h_full = float(mh / s);

      const int span = std::clamp(int(std::max(w_full * 4.6f, h_full * 7.5f)), 192, 560);
      const int cw = std::min(span, frame.cols);
      const int ch = std::min(std::max(154, cw * 4 / 5), frame.rows);
      const int rx = std::clamp(cvRound(cx_full) - cw / 2, 0, frame.cols - cw);
      const int ry = std::clamp(cvRound(cy_full) - ch / 2, 0, frame.rows - ch);

      const float aspect = w_full / std::max(4.f, h_full);
      const float stretch = aspect < 1.60f ? std::clamp(2.25f / std::max(0.55f, aspect), 1.25f, 1.85f) : 1.0f;
      const float sym = 1.f - std::abs(bars[i].h - bars[j].h) / (2.f * mh);
      // Prioritize distant (<90px wide) or steeply tilted (stretch > 1.1) candidates
      const float boost = (w_full < 95.f || stretch > 1.1f) ? 2.0f : 1.0f;
      raw_props.push_back({cv::Rect(rx, ry, cw, ch), stretch, sym * boost * mh});
    }
  }
  std::sort(raw_props.begin(), raw_props.end(),
            [](const Proposal &a, const Proposal &b) { return a.priority > b.priority; });

  std::vector<Proposal> picked;
  for (const auto &p : raw_props) {
    bool overlap = false;
    for (const auto &q : picked) {
      const int inter = (p.roi & q.roi).area();
      if (inter > 0.35 * std::min(p.roi.area(), q.roi.area())) {
        overlap = true;
        break;
      }
    }
    if (!overlap) {
      picked.push_back(p);
      if (picked.size() >= 2) break;
    }
  }
  return picked;
}

struct Pose {
  cv::Mat rotation;
  cv::Vec3d translation;
  double rms;
};

std::optional<Pose> estimate_pose(const std::vector<cv::Point2f> &points, const Info &info,
                                  double width, double height, double error_limit,
                                  double distance_scale, double distance_offset_m) {
  if (points.size() != 4 || info.k[0] <= 0 || info.k[4] <= 0 || !cv::isContourConvex(points)) {
    return {};
  }
  const float x = width / 2, y = height / 2;
  const std::vector<cv::Point3f> object{{-x, -y, 0}, {x, -y, 0}, {x, y, 0}, {-x, y, 0}};
  const cv::Matx33d camera(info.k.data());

  // Guard against overfitted high-order k2/k3 distortion foldback near frame edges
  std::vector<double> dist = info.d;
  if (dist.size() >= 5 && (std::abs(dist[1]) > 2.0 || std::abs(dist[4]) > 5.0)) {
    dist[0] = std::clamp(dist[0], -0.35, 0.20);
    dist[1] = 0.0;
    dist[4] = 0.0;
  }

  std::vector<cv::Mat> rotations, translations;
  cv::solvePnPGeneric(object, points, camera, dist, rotations, translations,
                      false, cv::SOLVEPNP_IPPE);
  std::optional<Pose> best;
  for (size_t i = 0; i < rotations.size(); ++i) {
    cv::Mat rotation;
    cv::Rodrigues(rotations[i], rotation);
    auto t = cv::Vec3d(translations[i].ptr<double>());
    const bool in_front = std::all_of(object.begin(), object.end(), [&](const auto &point) {
      return t[2] + rotation.at<double>(2, 0) * point.x +
                    rotation.at<double>(2, 1) * point.y > 0;
    });
    if (!in_front) {
      continue;
    }
    std::vector<cv::Point2f> reprojection;
    cv::projectPoints(object, rotations[i], translations[i], camera, dist, reprojection);
    const double rms = cv::norm(points, reprojection, cv::NORM_L2) / 2;
    if (rms <= error_limit && (!best || rms < best->rms)) {
      const double raw_norm = cv::norm(t);
      if (raw_norm > 1e-4) {
        const double corrected_norm = std::max(0.05, raw_norm * distance_scale + distance_offset_m);
        t *= (corrected_norm / raw_norm);
      }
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

// ---------- drawing & optical-flow zero-lag tracking ----------

struct Drawn {
  std::vector<cv::Point2f> points;
  int label = 0;
  int color = 0;
  float score = 0;
  bool pose_valid = false;
  double distance = 0;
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

float median_of(std::vector<float> &v) {
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  return v[mid];
}

bool step_optical_flow(const cv::Mat &prev_gray, const cv::Mat &curr_gray, double flow_scale,
                       std::vector<Drawn> &items, int full_w, int full_h) {
  if (prev_gray.empty() || curr_gray.empty() || prev_gray.size() != curr_gray.size() || items.empty()) {
    return false;
  }
  std::vector<Drawn> next_items;
  next_items.reserve(items.size());
  for (auto item : items) {
    if (item.points.size() != 4) continue;
    std::vector<cv::Point2f> probes;
    probes.reserve(9);
    for (int i = 0; i < 4; ++i) {
      probes.push_back(item.points[i] * float(flow_scale));
      probes.push_back((item.points[i] + item.points[(i + 1) % 4]) * float(0.5 * flow_scale));
    }
    probes.push_back(quad_center(item.points) * float(flow_scale));

    std::vector<cv::Point2f> valid_p0;
    for (const auto &p : probes) {
      if (p.x >= 2.f && p.y >= 2.f && p.x < prev_gray.cols - 2 && p.y < prev_gray.rows - 2) {
        valid_p0.push_back(p);
      }
    }
    if (valid_p0.size() < 4) continue;

    std::vector<cv::Point2f> p1, p0_back;
    std::vector<uchar> st_f, st_b;
    std::vector<float> err_f, err_b;
    const cv::TermCriteria term(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 12, 0.03);
    cv::calcOpticalFlowPyrLK(prev_gray, curr_gray, valid_p0, p1, st_f, err_f, {19, 19}, 3, term);
    cv::calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, p0_back, st_b, err_b, {19, 19}, 3, term);

    std::vector<float> dxs, dys;
    for (size_t i = 0; i < valid_p0.size(); ++i) {
      if (!st_f[i] || !st_b[i]) continue;
      if (cv::norm(valid_p0[i] - p0_back[i]) > 4.5f) continue;
      dxs.push_back(float((p1[i].x - valid_p0[i].x) / flow_scale));
      dys.push_back(float((p1[i].y - valid_p0[i].y) / flow_scale));
    }
    if (dxs.size() < 3) continue;

    const float dx = median_of(dxs);
    const float dy = median_of(dys);
    for (auto &pt : item.points) {
      pt.x += dx;
      pt.y += dy;
    }
    const auto c = quad_center(item.points);
    if (c.x >= 6.f && c.y >= 6.f && c.x <= full_w - 6 && c.y <= full_h - 6) {
      next_items.push_back(std::move(item));
    }
  }
  items = std::move(next_items);
  return !items.empty();
}

void draw_items(cv::Mat &canvas, const std::vector<Drawn> &items, double scale) {
  for (const auto &item : items) {
    const cv::Scalar color = draw_colors[item.color & 3];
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
    const auto roi_model = declare_parameter<std::string>("roi_model", "");
    threshold_ = float(declare_parameter<double>("score_threshold", 0.36));
    low_threshold_ = float(declare_parameter<double>("low_score_threshold", 0.18));
    const int threads = int(declare_parameter<int64_t>("threads", 0));
    width_ = declare_parameter<double>("light_spacing_m", 0);
    height_ = declare_parameter<double>("light_length_m", 0);
    small_width_ = declare_parameter<double>("small_armor_width_m", 0.135);
    small_height_ = declare_parameter<double>("small_armor_height_m", 0.055);
    large_width_ = declare_parameter<double>("large_armor_width_m", 0.225);
    large_height_ = declare_parameter<double>("large_armor_height_m", 0.055);
    distance_scale_ = declare_parameter<double>("distance_scale", 0.84);
    distance_offset_m_ = declare_parameter<double>("distance_offset_m", -0.03);
    for (const auto id : declare_parameter("large_armor_classes", std::vector<int64_t>{1, 8})) {
      large_classes_.insert(int(id));
    }
    max_error_ = declare_parameter<double>("max_reprojection_px", 6.0);
    show_ = declare_parameter<bool>("show", true);
    display_width_ = int(declare_parameter<int64_t>("display_width", 960));
    matched_display_ = declare_parameter<std::string>("display_mode", "live") == "matched";
    overlay_timeout_ms_ = declare_parameter<double>("overlay_timeout_ms", 1500);
    coast_hold_ms_ = declare_parameter<double>("coast_hold_ms", 240);
    enable_flow_ = declare_parameter<bool>("optical_flow", true);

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
    if (model.empty() || !(threshold_ > 0 && threshold_ < 1) || !(low_threshold_ > 0 && low_threshold_ <= threshold_) ||
        !(max_error_ > 0) || !(distance_scale_ > 0) ||
        !((width_ == 0 && height_ == 0) || (width_ > 0 && height_ > 0)) ||
        !(small_width_ > 0 && small_height_ > 0 && large_width_ > 0 && large_height_ > 0) ||
        display_width_ < 160) {
      throw std::invalid_argument("Provide model; thresholds and armor sizes must be valid");
    }
    if (show_ && !has_display()) {
      RCLCPP_WARN(get_logger(), "No DISPLAY: local window disabled. View /armor/debug_image instead.");
      show_ = false;
    }
    yolo_ = std::make_unique<Yolo>(model, threshold_, threads);
    if (!roi_model.empty()) {
      roi_yolo_ = std::make_unique<Yolo>(roi_model, threshold_, threads);
    }
    RCLCPP_INFO(get_logger(), "global=%dx%d, roi=%s, threads=%d, dist_scale=%.2f, offset=%.2fm",
                yolo_->input_width(), yolo_->input_height(),
                roi_yolo_ ? (std::to_string(roi_yolo_->input_width()) + "x" +
                             std::to_string(roi_yolo_->input_height())).c_str() : "off",
                threads > 0 ? threads : default_threads(), distance_scale_, distance_offset_m_);

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    output_ = create_publisher<std_msgs::msg::String>("/armor/detections", qos);
    poses_ = create_publisher<geometry_msgs::msg::PoseArray>("/armor/raw_poses", qos);
    debug_ = create_publisher<Image>("/armor/debug_image", qos);
    images_ = create_subscription<Image>("/camera/image_raw", qos, [this](Image::ConstSharedPtr msg) {
      ++received_;
      if (msg->encoding == "bgr8" && msg->width > 0 && msg->height > 0 &&
          msg->data.size() >= size_t(msg->step) * msg->height) {
        cv::Mat gray_small;
        if (enable_flow_ && !matched_display_) {
          const cv::Mat raw(msg->height, msg->width, CV_8UC3,
                            const_cast<uint8_t *>(msg->data.data()), msg->step);
          cv::Mat small_bgr;
          cv::resize(raw, small_bgr, {}, kFlowScale, kFlowScale, cv::INTER_LINEAR);
          cv::cvtColor(small_bgr, gray_small, cv::COLOR_BGR2GRAY);
        }
        std::lock_guard view_lock(view_mutex_);
        view_frame_ = msg;
        if (!gray_small.empty()) {
          gray_ring_.push_back({stamp_ns(msg->header.stamp), std::move(gray_small)});
          if (gray_ring_.size() > 20) {
            gray_ring_.pop_front();
          }
        }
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
  static constexpr double kFlowScale = 0.5;

  struct GrayFrame {
    int64_t stamp = 0;
    cv::Mat gray;
  };

  struct TrackState {
    cv::Point2f center{};
    cv::Point2f velocity{};
    cv::Size size{};
    int color = 0;
    int label = 0;
    int64_t stamp = 0;
  };

  struct Overlay {
    int64_t stamp = 0;
    Image::ConstSharedPtr frame;
    std::vector<Drawn> items;
    double infer_ms = 0;
    bool calibrated = false;
    const char *mode = "FULL";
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
        const auto deadline = Clock::now() + std::chrono::milliseconds(2);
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

  std::vector<Detection> filter_hysteresis(const std::vector<Detection> &raw, int64_t stamp,
                                           bool zoomed_patch = false) const {
    const float high_cut = zoomed_patch ? std::max(0.28f, threshold_ - 0.06f) : threshold_;
    std::vector<Detection> kept;
    for (const auto &det : raw) {
      if (det.confidence >= high_cut) {
        kept.push_back(det);
        continue;
      }
      const auto c = quad_center(det.points);
      for (const auto &trk : tracks_) {
        const double dt = (stamp - trk.stamp) * 1e-9;
        if (dt <= 0 || dt > 0.35 || trk.color != det.color) continue;
        const cv::Point2f pred = trk.center + trk.velocity * float(std::min(dt, 0.12));
        const double gate = std::max(220.0, 3.5 * std::hypot(trk.size.width, trk.size.height));
        if (cv::norm(c - pred) <= gate) {
          kept.push_back(det);
          break;
        }
      }
    }
    return kept;
  }

  void update_tracks(const std::vector<Detection> &detections, int64_t stamp) {
    if (detections.empty()) return;
    std::vector<TrackState> updated;
    updated.reserve(detections.size());
    for (const auto &det : detections) {
      const auto c = quad_center(det.points);
      cv::Point2f vel(0.f, 0.f);
      for (const auto &prev : tracks_) {
        const double dt = (stamp - prev.stamp) * 1e-9;
        if (dt > 1e-3 && dt <= 0.25 && prev.color == det.color &&
            cv::norm(c - prev.center) <= 320.0) {
          const cv::Point2f inst_v = (c - prev.center) * float(1.0 / dt);
          vel = prev.velocity * 0.35f + inst_v * 0.65f;
          break;
        }
      }
      updated.push_back({c, vel, det.box.size(), det.color, det.label, stamp});
    }
    tracks_ = std::move(updated);
  }

  void process(const Image::ConstSharedPtr &image_ptr, const Info *info, size_t overwritten) {
    const Image &image = *image_ptr;
    if (image.encoding != "bgr8" || image.width == 0 || image.height == 0 ||
        image.step < size_t(3) * image.width || image.data.size() < size_t(image.step) * image.height) {
      throw std::runtime_error("Expected a well-formed bgr8 image");
    }
    const cv::Mat frame(image.height, image.width, CV_8UC3,
                        const_cast<uint8_t *>(image.data.data()), image.step);
    const auto stamp = stamp_ns(image.header.stamp);
    const auto infer_start = Clock::now();

    std::vector<Detection> detections;
    const char *mode = "FULL";
    Yolo &zoom_net = roi_yolo_ ? *roi_yolo_ : *yolo_;

    // 1. Adaptive-zoom ROI tracking (zooms down to 192x154 at 5m; stretches X for >45° tilt)
    if (roi_yolo_ && tracks_.size() == 1 && roi_streak_ < 12) {
      const auto &trk = tracks_.front();
      const double dt = (stamp - trk.stamp) * 1e-9;
      if (dt > 0 && dt <= 0.24) {
        const cv::Point2f pred = trk.center + trk.velocity * float(std::min(dt, 0.08));
        const int span = std::max(trk.size.width * 5, trk.size.height * 8);
        const int cw = std::clamp(span, 192, std::min(600, frame.cols));
        const int ch = std::clamp(cw * 4 / 5, 154, std::min(480, frame.rows));
        const int rx = std::clamp(cvRound(pred.x) - cw / 2, 0, frame.cols - cw);
        const int ry = std::clamp(cvRound(pred.y) - ch / 2, 0, frame.rows - ch);
        const cv::Rect crop_rect(rx, ry, cw, ch);

        const float aspect = float(trk.size.width) / std::max(1, trk.size.height);
        const float stretch = aspect < 1.65f ? std::clamp(2.25f / std::max(0.55f, aspect), 1.25f, 1.85f) : 1.0f;
        auto raw_roi = zoom_net.detect(frame, crop_rect, low_threshold_, stretch);
        detections = filter_hysteresis(raw_roi, stamp, cw < 420);
        // Sudden >50° twist rescue inside tracked ROI
        if (detections.empty() && stretch < 1.15f) {
          raw_roi = zoom_net.detect(frame, crop_rect, low_threshold_, 1.50f);
          detections = filter_hysteresis(raw_roi, stamp, true);
        }
        if (!detections.empty()) {
          mode = stretch > 1.1f ? "ROI-TILT" : "ROI-ZOOM";
          ++roi_streak_;
        }
      }
    }

    // 2. Cold-start acquisition: Light-bar proposals (catches 5m+ & >60° glowing LEDs in ~42ms)
    if (detections.empty()) {
      roi_streak_ = 0;
      const auto proposals = propose_lightbar_rois(frame);
      for (const auto &prop : proposals) {
        const auto raw_p = zoom_net.detect(frame, prop.roi, low_threshold_, prop.x_stretch);
        auto kept = filter_hysteresis(raw_p, stamp, true);
        if (!kept.empty()) {
          detections = std::move(kept);
          mode = prop.x_stretch > 1.1f ? "PROP-TILT" : "PROP-5M";
          break;
        }
      }
    }

    // 3. Full-frame WDR 640x480 + cycling 2.5x native-zoom zones (catches 5m unlit/tilted targets too)
    if (detections.empty()) {
      const auto raw_full = yolo_->detect(frame, {}, low_threshold_, 1.0f);
      detections = filter_hysteresis(raw_full, stamp, false);
      mode = "FULL";

      if (detections.empty() && roi_yolo_) {
        // Cycle 5 overlapping high-magnification zones across the aiming field (2.7x zoom vs full frame)
        const int zw = std::min(448, frame.cols), zh = std::min(358, frame.rows);
        const int cx = (frame.cols - zw) / 2, cy = (frame.rows - zh) / 2;
        const int lx = std::max(0, cx - zw * 3 / 5), rx = std::min(frame.cols - zw, cx + zw * 3 / 5);
        const std::array<std::pair<cv::Rect, float>, 5> zones{{
            {cv::Rect(cx, cy, zw, zh), 1.0f},
            {cv::Rect(cx, cy, zw, zh), 1.50f},
            {cv::Rect(lx, cy, zw, zh), 1.0f},
            {cv::Rect(rx, cy, zw, zh), 1.0f},
            {cv::Rect(cx, std::max(0, cy - zh / 2), zw, zh), 1.0f},
        }};
        const auto &[zrect, zstretch] = zones[scan_zone_++ % zones.size()];
        const auto raw_z = roi_yolo_->detect(frame, zrect, low_threshold_, zstretch);
        detections = filter_hysteresis(raw_z, stamp, true);
        if (!detections.empty()) {
          mode = zstretch > 1.1f ? "SCAN-TILT" : "SCAN-5M";
        }
      }
    }

    update_tracks(detections, stamp);

    const double infer_ms = ms_since(infer_start);
    last_infer_ms_ = infer_ms;

    geometry_msgs::msg::PoseArray poses;
    poses.header = image.header;
    std::ostringstream json;
    json << "{\"stamp_ns\":" << stamp << ",\"overwritten\":" << overwritten
         << ",\"infer_ms\":" << infer_ms << ",\"mode\":\"" << mode << "\",\"detections\":[";
    bool first = true;
    const bool calibrated = info && info->width == image.width && info->height == image.height &&
        info->header.frame_id == image.header.frame_id && info->distortion_model == "plumb_bob" &&
        info->d.size() == 5 && info->k[0] > 0 && info->k[4] > 0;

    Overlay overlay;
    overlay.stamp = stamp;
    overlay.frame = image_ptr;
    overlay.infer_ms = infer_ms;
    overlay.calibrated = calibrated;
    overlay.mode = mode;

    for (const auto &detection : detections) {
      const auto &points = detection.points;
      double armor_width = 0, armor_height = 0;
      const char *size_name = "";
      select_size(detection.label, armor_width, armor_height, size_name);
      const auto pose = calibrated ? estimate_pose(points, *info, armor_width, armor_height,
                                                   max_error_, distance_scale_, distance_offset_m_)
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

  void display_loop() {
    if (show_) {
      cv::namedWindow(kWindow, cv::WINDOW_NORMAL);
      cv::resizeWindow(kWindow, display_width_, display_width_ * 4 / 5);
    }
    int64_t shown_stamp = -1;
    int64_t synced_det_stamp = 0;
    int64_t last_hit_stamp = 0;
    int64_t tracked_gray_stamp = 0;
    bool coasting = false;
    std::vector<Drawn> live_items;

    auto last_draw = Clock::now();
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
      std::vector<GrayFrame> grays;
      if (show_ || publish) {
        std::lock_guard view_lock(view_mutex_);
        overlay = overlay_;
        frame_msg = matched_display_ ? overlay_.frame : view_frame_;
        if (enable_flow_ && !matched_display_) {
          grays.assign(gray_ring_.begin(), gray_ring_.end());
        }
      }

      const int64_t frame_stamp = frame_msg ? stamp_ns(frame_msg->header.stamp) : -1;
      const bool new_frame = frame_stamp != shown_stamp;
      const bool new_det = overlay.stamp != synced_det_stamp;
      const bool refresh_status = show_ && Clock::now() - last_draw >= std::chrono::milliseconds(250);

      if (frame_msg && (new_frame || new_det || refresh_status) &&
          frame_msg->encoding == "bgr8" && frame_msg->width > 0 &&
          frame_msg->data.size() >= size_t(frame_msg->step) * frame_msg->height) {

        const int full_w = int(frame_msg->width), full_h = int(frame_msg->height);

        if (matched_display_ || !enable_flow_) {
          const double age_ms = overlay.stamp ? (now().nanoseconds() - overlay.stamp) / 1e6 : 1e9;
          live_items = (overlay.stamp && age_ms <= overlay_timeout_ms_) ? overlay.items : std::vector<Drawn>{};
          coasting = false;
          synced_det_stamp = overlay.stamp;
        } else {
          if (new_det && overlay.stamp > 0) {
            synced_det_stamp = overlay.stamp;
            if (!overlay.items.empty()) {
              live_items = overlay.items;
              last_hit_stamp = overlay.stamp;
              coasting = false;
              tracked_gray_stamp = overlay.stamp;
              for (size_t k = 1; k < grays.size(); ++k) {
                if (grays[k - 1].stamp >= tracked_gray_stamp && grays[k].stamp <= frame_stamp) {
                  step_optical_flow(grays[k - 1].gray, grays[k].gray, kFlowScale, live_items, full_w, full_h);
                  tracked_gray_stamp = grays[k].stamp;
                }
              }
            } else {
              coasting = true;
            }
          }
          if (new_frame && !live_items.empty() && frame_stamp > tracked_gray_stamp) {
            bool stepped = false;
            bool ok = true;
            for (size_t k = 1; k < grays.size(); ++k) {
              if (grays[k - 1].stamp >= tracked_gray_stamp && grays[k].stamp <= frame_stamp) {
                ok = step_optical_flow(grays[k - 1].gray, grays[k].gray, kFlowScale, live_items, full_w, full_h);
                tracked_gray_stamp = grays[k].stamp;
                stepped = true;
                if (!ok) break;
              }
            }
            if (coasting && (!ok || !stepped)) {
              live_items.clear();
            }
          }
          if (coasting && !live_items.empty()) {
            const double since_hit_ms = (frame_stamp - last_hit_stamp) / 1e6;
            if (since_hit_ms > coast_hold_ms_) {
              live_items.clear();
            }
          }
        }

        const cv::Mat frame(frame_msg->height, frame_msg->width, CV_8UC3,
                            const_cast<uint8_t *>(frame_msg->data.data()), frame_msg->step);
        const double scale = std::min(1.0, double(display_width_) / frame.cols);
        cv::Mat canvas;
        if (scale < 1.0) {
          cv::resize(frame, canvas, {}, scale, scale, cv::INTER_AREA);
        } else {
          frame.copyTo(canvas);
        }
        if (!live_items.empty()) {
          draw_items(canvas, live_items, scale);
        }

        const double raw_lag_ms = overlay.stamp ? std::max(0.0, (frame_stamp - overlay.stamp) / 1e6) : 0.0;
        char line1[160], line2[160], line3[160];
        std::snprintf(line1, sizeof(line1), "camera %.1f FPS | view %.1f FPS | %ux%u",
                      camera_fps, display_fps, frame_msg->width, frame_msg->height);
        std::snprintf(line2, sizeof(line2), "detector %.1f FPS | infer %.0f ms (%s)",
                      detector_fps_.load(), overlay.infer_ms, overlay.mode);
        std::snprintf(line3, sizeof(line3), "armors %zu | track %s | PnP %s (gap %.0f ms)",
                      live_items.size(),
                      !enable_flow_ ? "off" : (coasting && !live_items.empty() ? "LK-hold" : "LK-sync"),
                      overlay.calibrated ? "on" : "off",
                      raw_lag_ms);
        draw_hud(canvas, {line1, line2, line3});

        if (show_) {
          cv::imshow(kWindow, canvas);
        }
        if (publish && (new_frame || new_det)) {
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
        last_draw = Clock::now();
        shown += new_frame;
      }
      if (show_) {
        const int key = cv::waitKey(3);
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
  std::unique_ptr<Yolo> roi_yolo_;
  float threshold_ = 0.36f;
  float low_threshold_ = 0.18f;
  size_t roi_streak_ = 0;
  size_t scan_zone_ = 0;
  std::vector<TrackState> tracks_;

  double width_, height_, max_error_;
  double small_width_, small_height_, large_width_, large_height_;
  double distance_scale_ = 0.84;
  double distance_offset_m_ = -0.03;
  std::set<int> large_classes_;
  bool show_ = true;
  bool matched_display_ = false;
  bool enable_flow_ = true;
  int display_width_ = 960;
  double overlay_timeout_ms_ = 1500;
  double coast_hold_ms_ = 240;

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
  std::deque<GrayFrame> gray_ring_;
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
      video.set(cv::CAP_PROP_POS_FRAMES, 0);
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
      draw_items(canvas, items, scale);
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
            << " input=" << model.input_width() << "x" << model.input_height()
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
