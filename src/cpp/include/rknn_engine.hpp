#pragma once

#include "engine.hpp"

#include <memory>
#include <vector>

namespace blueseal {

class RknnEngine : public BaseInferenceEngine {
public:
    explicit RknnEngine(
        std::map<int, std::string> class_names = {{0, "person"}},
        int imgsz = 640
    );

    ~RknnEngine() override;

    bool load(const std::string& model_path) override;

    DetectionResult predict_image(
        const cv::Mat& img_bgr,
        float conf_thresh = 0.25f,
        float iou_thresh = 0.45f
    ) override;

private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};

}  // namespace blueseal
