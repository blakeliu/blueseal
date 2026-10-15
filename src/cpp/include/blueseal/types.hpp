#pragma once

#include "export.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace blueseal {

struct BLUESEAL_API Box {
    float x1{0.0f};
    float y1{0.0f};
    float x2{0.0f};
    float y2{0.0f};

    float width() const { return std::max(0.0f, x2 - x1); }
    float height() const { return std::max(0.0f, y2 - y1); }
    float area() const { return width() * height(); }
};

struct BLUESEAL_API Detection {
    Box box;
    float score{0.0f};
    int class_id{0};
    std::string class_name{"person"};
};

struct BLUESEAL_API DetectionResult {
    std::vector<Detection> detections;
    double inference_time_ms{0.0};

    bool empty() const { return detections.empty(); }
    size_t size() const { return detections.size(); }
    const Detection& operator[](size_t idx) const { return detections[idx]; }
    Detection& operator[](size_t idx) { return detections[idx]; }
    auto begin() { return detections.begin(); }
    auto end() { return detections.end(); }
    auto begin() const { return detections.begin(); }
    auto end() const { return detections.end(); }
};

struct BLUESEAL_API LetterboxInfo {
    float r{1.0f};
    float dw{0.0f};
    float dh{0.0f};
    int orig_w{0};
    int orig_h{0};
};

struct BLUESEAL_API PatchConfig {
    bool enabled{false};
    int patch_w{640};
    int patch_h{640};
    int overlap_w{64};
    int overlap_h{64};
};

enum class BackendType {
    AUTO = 0,
    OPENCV = 1,
    RKNN = 2
};

struct BLUESEAL_API InitOptions {
    std::string model_path;
    std::string data_yaml_path;
    std::map<int, std::string> class_names = {{0, "person"}};
    BackendType backend = BackendType::AUTO;
    int imgsz = 640;
    int npu_core = 3; // 0: AUTO, 1: Core0, 2: Core0_1 (Dual parallel), 3: Core0_1_2 (Triple-core parallel 3x acceleration, default)
};

struct BLUESEAL_API InferOptions {
    float conf_thresh = 0.25f;
    float iou_thresh = 0.45f;
    bool enable_patch = false;
    int patch_w = 640;
    int patch_h = 640;
    int overlap_w = 64;
    int overlap_h = 64;
};

}  // namespace blueseal
