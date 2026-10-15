#pragma once

#include "engine.hpp"

#include <memory>
#include <vector>

namespace blueseal {

class RknnEngine : public BaseInferenceEngine {
public:
    explicit RknnEngine(
        std::map<int, std::string> class_names = {{0, "person"}},
        int imgsz = 640,
        int npu_core = 3
    );

    ~RknnEngine() override;

    bool load(const std::string& model_path) override;

    DetectionResult predict_image(
        const cv::Mat& img_bgr,
        float conf_thresh = 0.25f,
        float iou_thresh = 0.45f
    ) override;

    DetectionResult predict_image_patched(
        const cv::Mat& img_bgr,
        float conf_thresh = 0.25f,
        float iou_thresh = 0.45f,
        int patch_w = 640,
        int patch_h = 640,
        int overlap_w = 64,
        int overlap_h = 64
    ) override;

    int npu_core() const { return npu_core_; }
    void set_npu_core(int npu_core) { npu_core_ = npu_core; }

private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
    int npu_core_{3};
};

}  // namespace blueseal
