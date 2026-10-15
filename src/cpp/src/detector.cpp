#include "blueseal/detector.hpp"
#include "blueseal/version.hpp"
#include "engine.hpp"
#include "opencv_engine.hpp"
#include "rknn_engine.hpp"
#include "utils.hpp"

#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

namespace blueseal {

struct Detector::Impl {
    InitOptions options;
    std::unique_ptr<BaseInferenceEngine> engine;
    std::map<int, std::string> class_names;
    std::string last_error;
    bool is_loaded{false};
    mutable std::mutex mutex;

    explicit Impl(InitOptions opts) : options(std::move(opts)) {
        init();
    }

    void init() {
        // Resolve class names: if data_yaml_path provided, load from it; otherwise use options.class_names
        if (!options.data_yaml_path.empty() && fs::exists(options.data_yaml_path)) {
            class_names = load_class_names(options.data_yaml_path);
        } else if (!options.class_names.empty()) {
            class_names = options.class_names;
        } else {
            class_names = {{0, "person"}};
        }

        // Resolve model path
        std::string model_path = options.model_path;
        if (!model_path.empty() && !fs::exists(model_path)) {
            // Check fallback candidates
            std::vector<std::string> fallbacks = {
                "model/onnx/yolo26s_airesq.onnx",
                "model/onnx/yolo26s.onnx",
                "model/rknn/yolo26s_airesq_rk3588_i8.rknn",
                "weights/yolo26s.onnx"
            };
            for (const auto& fb : fallbacks) {
                if (fs::exists(fb)) {
                    model_path = fb;
                    break;
                }
            }
        }

        if (model_path.empty() || !fs::exists(model_path)) {
            last_error = "Model file not found: " + options.model_path;
            is_loaded = false;
            return;
        }

        // Resolve backend type
        BackendType resolved_backend = options.backend;
        if (resolved_backend == BackendType::AUTO) {
            std::string ext = fs::path(model_path).extension().string();
            if (ext == ".rknn") {
                resolved_backend = BackendType::RKNN;
            } else {
                resolved_backend = BackendType::OPENCV;
            }
        }

        try {
            if (resolved_backend == BackendType::OPENCV) {
                engine = std::make_unique<OpenCvEngine>(class_names, options.imgsz);
            } else {
                engine = std::make_unique<RknnEngine>(class_names, options.imgsz, options.npu_core);
            }

            if (!engine->load(model_path)) {
                last_error = "Failed to load model from path: " + model_path;
                is_loaded = false;
                return;
            }

            is_loaded = true;
        } catch (const std::exception& e) {
            last_error = std::string("Exception during engine init: ") + e.what();
            is_loaded = false;
        }
    }

    DetectionResult predict(const cv::Mat& img_bgr, const InferOptions& opts) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!is_loaded || !engine) {
            last_error = "Detector is not loaded or initialization failed: " + last_error;
            return {{}, 0.0};
        }
        if (img_bgr.empty()) {
            last_error = "Input cv::Mat image is empty.";
            return {{}, 0.0};
        }

        try {
            if (opts.enable_patch) {
                return engine->predict_image_patched(
                    img_bgr,
                    opts.conf_thresh,
                    opts.iou_thresh,
                    opts.patch_w,
                    opts.patch_h,
                    opts.overlap_w,
                    opts.overlap_h
                );
            } else {
                return engine->predict_image(
                    img_bgr,
                    opts.conf_thresh,
                    opts.iou_thresh
                );
            }
        } catch (const std::exception& e) {
            last_error = std::string("Exception during inference: ") + e.what();
            return {{}, 0.0};
        }
    }
};

Detector::Detector(const InitOptions& options)
    : pimpl_(std::make_unique<Impl>(options)) {}

Detector::Detector(
    const std::string& model_path,
    BackendType backend,
    const std::string& data_yaml_path,
    int imgsz,
    int npu_core
) {
    InitOptions opts;
    opts.model_path = model_path;
    opts.backend = backend;
    opts.data_yaml_path = data_yaml_path;
    opts.imgsz = imgsz;
    opts.npu_core = npu_core;
    pimpl_ = std::make_unique<Impl>(std::move(opts));
}

Detector::~Detector() = default;
Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;

bool Detector::is_valid() const {
    if (!pimpl_) return false;
    std::lock_guard<std::mutex> lock(pimpl_->mutex);
    return pimpl_->is_loaded;
}

const std::string& Detector::last_error() const {
    static const std::string kUninit = "Detector uninitialized";
    if (!pimpl_) return kUninit;
    // Keep the reference-returning API while giving concurrent readers a stable snapshot.
    thread_local std::string snapshot;
    {
        std::lock_guard<std::mutex> lock(pimpl_->mutex);
        snapshot = pimpl_->last_error;
    }
    return snapshot;
}

DetectionResult Detector::predict(const cv::Mat& img_bgr, const InferOptions& options) {
    if (!pimpl_) {
        return {{}, 0.0};
    }
    return pimpl_->predict(img_bgr, options);
}

DetectionResult Detector::predict(const std::string& image_path, const InferOptions& options) {
    if (!pimpl_) {
        return {{}, 0.0};
    }
    try {
        cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
        if (img.empty()) {
            std::lock_guard<std::mutex> lock(pimpl_->mutex);
            pimpl_->last_error = "Failed to load image from path: " + image_path;
            return {{}, 0.0};
        }
        return pimpl_->predict(img, options);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(pimpl_->mutex);
        pimpl_->last_error = std::string("Exception while loading image: ") + e.what();
        return {{}, 0.0};
    }
}

DetectionResult Detector::predict_raw(
    const uint8_t* data,
    int width,
    int height,
    int stride,
    bool is_rgb,
    const InferOptions& options
) {
    if (!pimpl_) {
        return {{}, 0.0};
    }
    if (!data || width <= 0 || height <= 0 || stride < 0 ||
        width > std::numeric_limits<int>::max() / 3) {
        std::lock_guard<std::mutex> lock(pimpl_->mutex);
        pimpl_->last_error = "Invalid raw buffer arguments.";
        return {{}, 0.0};
    }

    const size_t min_step = static_cast<size_t>(width) * 3;
    const size_t step = (stride > 0) ? static_cast<size_t>(stride) : min_step;
    if (step < min_step || step > std::numeric_limits<size_t>::max() / static_cast<size_t>(height)) {
        std::lock_guard<std::mutex> lock(pimpl_->mutex);
        pimpl_->last_error = "Invalid raw buffer stride.";
        return {{}, 0.0};
    }

    try {
        cv::Mat mat(height, width, CV_8UC3, const_cast<uint8_t*>(data), step);
        if (is_rgb) {
            cv::Mat bgr;
            cv::cvtColor(mat, bgr, cv::COLOR_RGB2BGR);
            return pimpl_->predict(bgr, options);
        }
        return pimpl_->predict(mat, options);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(pimpl_->mutex);
        pimpl_->last_error = std::string("Exception while wrapping raw image: ") + e.what();
        return {{}, 0.0};
    }
}

const std::map<int, std::string>& Detector::class_names() const {
    static const std::map<int, std::string> kEmpty;
    if (!pimpl_) return kEmpty;
    // Returning a snapshot avoids exposing the map while set_class_names mutates it.
    thread_local std::map<int, std::string> snapshot;
    {
        std::lock_guard<std::mutex> lock(pimpl_->mutex);
        snapshot = pimpl_->class_names;
    }
    return snapshot;
}

void Detector::set_class_names(const std::map<int, std::string>& names) {
    if (pimpl_) {
        std::lock_guard<std::mutex> lock(pimpl_->mutex);
        pimpl_->class_names = names;
        if (pimpl_->engine) {
            pimpl_->engine->set_class_names(names);
        }
    }
}

cv::Mat Detector::draw(
    const cv::Mat& image,
    const DetectionResult& result,
    float conf_thresh
) const {
    const auto& names = class_names();
    return draw_detections(image, result.detections, names, conf_thresh);
}

cv::Mat Detector::draw_detections(
    const cv::Mat& image,
    const std::vector<Detection>& detections,
    const std::map<int, std::string>& class_names,
    float conf_thresh
) {
    return ::blueseal::draw_detections(image, detections, class_names, conf_thresh);
}

std::string Detector::version() {
    return get_version();
}

}  // namespace blueseal
