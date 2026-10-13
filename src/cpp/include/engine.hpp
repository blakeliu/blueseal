#pragma once

#include "types.hpp"

#include <map>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace blueseal {

class BaseInferenceEngine {
public:
    explicit BaseInferenceEngine(
        std::map<int, std::string> class_names = {{0, "person"}},
        int imgsz = 640
    ) : class_names_(std::move(class_names)), imgsz_(imgsz) {}

    virtual ~BaseInferenceEngine() = default;

    // Load model from file path (.onnx or .rknn)
    virtual bool load(const std::string& model_path) = 0;

    // Standard single-image inference
    virtual DetectionResult predict_image(
        const cv::Mat& img_bgr,
        float conf_thresh = 0.25f,
        float iou_thresh = 0.45f
    ) = 0;

    // Sliding-window patched inference for high-resolution images (patched-yolo-infer C++ equivalent)
    virtual DetectionResult predict_image_patched(
        const cv::Mat& img_bgr,
        float conf_thresh = 0.25f,
        float iou_thresh = 0.45f,
        int patch_w = 640,
        int patch_h = 640,
        int overlap_w = 64,
        int overlap_h = 64,
        bool use_ios = false
    );

    const std::map<int, std::string>& class_names() const { return class_names_; }
    void set_class_names(const std::map<int, std::string>& names) { class_names_ = names; }
    int imgsz() const { return imgsz_; }
    void set_imgsz(int imgsz) { imgsz_ = imgsz; }

protected:
    std::map<int, std::string> class_names_;
    int imgsz_{640};
    std::string model_path_;
};

}  // namespace blueseal
