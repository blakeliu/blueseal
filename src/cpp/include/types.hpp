#pragma once

#include <string>
#include <vector>
#include <algorithm>
#include <opencv2/core.hpp>

namespace blueseal {

struct Box {
    float x1{0.0f};
    float y1{0.0f};
    float x2{0.0f};
    float y2{0.0f};

    float width() const { return std::max(0.0f, x2 - x1); }
    float height() const { return std::max(0.0f, y2 - y1); }
    float area() const { return width() * height(); }
};

struct Detection {
    Box box;
    float score{0.0f};
    int class_id{0};
    std::string class_name{"person"};
};

struct DetectionResult {
    std::vector<Detection> detections;
    double inference_time_ms{0.0};
};

struct LetterboxInfo {
    float r{1.0f};
    float dw{0.0f};
    float dh{0.0f};
    int orig_w{0};
    int orig_h{0};
};

struct PatchConfig {
    bool enabled{false};
    int patch_w{640};
    int patch_h{640};
    int overlap_w{64};
    int overlap_h{64};
    bool use_ios{false};
};

enum class BackendType {
    AUTO,
    OPENCV,
    RKNN
};

}  // namespace blueseal
