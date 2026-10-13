#pragma once

#include "engine.hpp"

#include <opencv2/dnn.hpp>

namespace blueseal {

class OpenCvEngine : public BaseInferenceEngine {
public:
    explicit OpenCvEngine(
        std::map<int, std::string> class_names = {{0, "person"}},
        int imgsz = 640,
        bool use_cuda = false
    );

    ~OpenCvEngine() override = default;

    bool load(const std::string& model_path) override;

    DetectionResult predict_image(
        const cv::Mat& img_bgr,
        float conf_thresh = 0.25f,
        float iou_thresh = 0.45f
    ) override;

private:
    cv::dnn::Net net_;
    bool use_cuda_{false};
};

}  // namespace blueseal
