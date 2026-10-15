#pragma once

#include "export.hpp"
#include "types.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace blueseal {

/**
 * @brief BlueSeal Modern C++17 Detector
 *
 * Provides a unified, high-performance object detection interface supporting
 * both whole-image and high-resolution sliding-window patched inference.
 * Backends (OpenCV DNN / Rockchip RKNN) are managed internally using Pimpl.
 */
class BLUESEAL_API Detector {
public:
    explicit Detector(const InitOptions& options);
    explicit Detector(
        const std::string& model_path,
        BackendType backend = BackendType::AUTO,
        const std::string& data_yaml_path = "",
        int imgsz = 640,
        int npu_core = 1
    );
    ~Detector();

    // Move-only semantics (RAII)
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) noexcept;
    Detector& operator=(Detector&&) noexcept;

    // Status checks
    bool is_valid() const;
    const std::string& last_error() const;

    // Inference on cv::Mat
    DetectionResult predict(
        const cv::Mat& img_bgr,
        const InferOptions& options = {}
    );

    // Inference directly from image file
    DetectionResult predict(
        const std::string& image_path,
        const InferOptions& options = {}
    );

    // Inference on raw image buffer (e.g., from camera SDK)
    DetectionResult predict_raw(
        const uint8_t* data,
        int width,
        int height,
        int stride = 0,
        bool is_rgb = false,
        const InferOptions& options = {}
    );

    // Class names configuration
    const std::map<int, std::string>& class_names() const;
    void set_class_names(const std::map<int, std::string>& names);

    // Drawing visualization helper (annotates a copy of the input image)
    cv::Mat draw(
        const cv::Mat& image,
        const DetectionResult& result,
        float conf_thresh = 0.25f
    ) const;

    // Static drawing helper
    static cv::Mat draw_detections(
        const cv::Mat& image,
        const std::vector<Detection>& detections,
        const std::map<int, std::string>& class_names,
        float conf_thresh = 0.25f
    );

    // Version info
    static std::string version();

private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};

}  // namespace blueseal
