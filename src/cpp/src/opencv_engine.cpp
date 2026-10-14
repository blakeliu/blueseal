#include "opencv_engine.hpp"
#include "utils.hpp"

#include <chrono>
#include <iostream>

namespace blueseal {

OpenCvEngine::OpenCvEngine(
    std::map<int, std::string> class_names,
    int imgsz,
    bool use_cuda
) : BaseInferenceEngine(std::move(class_names), imgsz), use_cuda_(use_cuda) {}

bool OpenCvEngine::load(const std::string& model_path) {
    model_path_ = model_path;
    try {
        net_ = cv::dnn::readNetFromONNX(model_path);
        if (net_.empty()) {
            std::cerr << "[Error] Failed to read ONNX model from: " << model_path << "\n";
            return false;
        }

        if (use_cuda_) {
            net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
            net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
        } else {
            net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        }
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[Error] Exception while loading ONNX model: " << e.what() << "\n";
        return false;
    }
}

DetectionResult OpenCvEngine::predict_image(
    const cv::Mat& img_bgr,
    float conf_thresh,
    float iou_thresh
) {
    if (net_.empty()) {
        std::cerr << "[Error] OpenCvEngine network is empty. Did you call load()?\n";
        return {{}, 0.0};
    }

    int orig_w = img_bgr.cols;
    int orig_h = img_bgr.rows;

    cv::Mat padded;
    LetterboxInfo lb = letterbox(img_bgr, padded, cv::Size(imgsz_, imgsz_));

    // OpenCV blobFromImage converts BGR -> RGB and normalizes [0, 255] to [0.0, 1.0]
    cv::Mat blob = cv::dnn::blobFromImage(
        padded,
        1.0 / 255.0,
        cv::Size(imgsz_, imgsz_),
        cv::Scalar(0, 0, 0),
        true,
        false
    );

    net_.setInput(blob);

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());
    auto t1 = std::chrono::high_resolution_clock::now();
    double infer_time = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (outputs.empty()) {
        return {{}, infer_time};
    }

    std::vector<Detection> candidates;

    if (outputs.size() == 2) {
        // Dual outputs: one is boxes [1, 4, 8400], one is scores [1, nc, 8400]
        int box_idx = (outputs[0].size[1] == 4 || (outputs[0].dims == 2 && outputs[0].size[0] == 4)) ? 0 : 1;
        int score_idx = 1 - box_idx;

        const cv::Mat& box_mat = outputs[box_idx];
        const cv::Mat& score_mat = outputs[score_idx];

        int anchors = (box_mat.dims == 3) ? box_mat.size[2] : box_mat.size[1];
        int num_classes = (score_mat.dims == 3) ? score_mat.size[1] : score_mat.size[0];

        const float* box_data = reinterpret_cast<const float*>(box_mat.data);
        const float* score_data = reinterpret_cast<const float*>(score_mat.data);

        for (int i = 0; i < anchors; ++i) {
            float max_score = -1.0f;
            int max_cls = -1;

            for (int c = 0; c < num_classes; ++c) {
                float score = score_data[c * anchors + i];
                if (score > max_score) {
                    max_score = score;
                    max_cls = c;
                }
            }

            if (max_score >= conf_thresh) {
                float cx = box_data[0 * anchors + i];
                float cy = box_data[1 * anchors + i];
                float w  = box_data[2 * anchors + i];
                float h  = box_data[3 * anchors + i];

                float x1 = cx - w / 2.0f;
                float y1 = cy - h / 2.0f;
                float x2 = cx + w / 2.0f;
                float y2 = cy + h / 2.0f;

                x1 = std::clamp((x1 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w));
                y1 = std::clamp((y1 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h));
                x2 = std::clamp((x2 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w));
                y2 = std::clamp((y2 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h));

                std::string cname = "person";
                auto nit = class_names_.find(max_cls);
                if (nit != class_names_.end()) {
                    cname = nit->second;
                }

                candidates.push_back({Box{x1, y1, x2, y2}, max_score, max_cls, cname});
            }
        }
    } else {
        // Single output: [1, 4+nc, 8400] or [1, 8400, 4+nc]
        const cv::Mat& out = outputs[0];
        const float* data = reinterpret_cast<const float*>(out.data);

        int dim_c = 0;
        int dim_a = 0;
        bool transposed = false;

        if (out.dims == 3) {
            if (out.size[1] < out.size[2]) {
                dim_c = out.size[1];  // 4 + nc
                dim_a = out.size[2];  // 8400
                transposed = false;
            } else {
                dim_a = out.size[1];  // 8400
                dim_c = out.size[2];  // 4 + nc
                transposed = true;
            }
        } else if (out.dims == 2) {
            if (out.size[0] < out.size[1]) {
                dim_c = out.size[0];
                dim_a = out.size[1];
                transposed = false;
            } else {
                dim_a = out.size[0];
                dim_c = out.size[1];
                transposed = true;
            }
        }

        int num_classes = dim_c - 4;
        if (num_classes <= 0) {
            std::cerr << "[Warning] Unexpected ONNX output channel size: " << dim_c << "\n";
            return {{}, infer_time};
        }

        for (int i = 0; i < dim_a; ++i) {
            float max_score = -1.0f;
            int max_cls = -1;

            if (!transposed) {
                for (int c = 0; c < num_classes; ++c) {
                    float s = data[(4 + c) * dim_a + i];
                    if (s > max_score) {
                        max_score = s;
                        max_cls = c;
                    }
                }
            } else {
                for (int c = 0; c < num_classes; ++c) {
                    float s = data[i * dim_c + 4 + c];
                    if (s > max_score) {
                        max_score = s;
                        max_cls = c;
                    }
                }
            }

            if (max_score >= conf_thresh) {
                float cx = !transposed ? data[0 * dim_a + i] : data[i * dim_c + 0];
                float cy = !transposed ? data[1 * dim_a + i] : data[i * dim_c + 1];
                float w  = !transposed ? data[2 * dim_a + i] : data[i * dim_c + 2];
                float h  = !transposed ? data[3 * dim_a + i] : data[i * dim_c + 3];

                float x1 = cx - w / 2.0f;
                float y1 = cy - h / 2.0f;
                float x2 = cx + w / 2.0f;
                float y2 = cy + h / 2.0f;

                x1 = std::clamp((x1 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w));
                y1 = std::clamp((y1 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h));
                x2 = std::clamp((x2 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w));
                y2 = std::clamp((y2 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h));

                std::string cname = "person";
                auto nit = class_names_.find(max_cls);
                if (nit != class_names_.end()) {
                    cname = nit->second;
                }

                candidates.push_back({Box{x1, y1, x2, y2}, max_score, max_cls, cname});
            }
        }
    }

    if (candidates.empty()) {
        return {{}, infer_time};
    }

    // Per-class NMS
    std::map<int, std::vector<size_t>> class_groups;
    for (size_t i = 0; i < candidates.size(); ++i) {
        class_groups[candidates[i].class_id].push_back(i);
    }

    std::vector<Detection> final_detections;
    for (const auto& [cid, indices] : class_groups) {
        std::vector<Box> c_boxes;
        std::vector<float> c_scores;
        c_boxes.reserve(indices.size());
        c_scores.reserve(indices.size());

        for (size_t idx : indices) {
            c_boxes.push_back(candidates[idx].box);
            c_scores.push_back(candidates[idx].score);
        }

        std::vector<int> keep = nms_boxes(c_boxes, c_scores, iou_thresh, false);
        for (int k : keep) {
            final_detections.push_back(candidates[indices[k]]);
        }
    }

    std::sort(
        final_detections.begin(),
        final_detections.end(),
        [](const Detection& a, const Detection& b) {
            return a.score > b.score;
        }
    );

    return {final_detections, infer_time};
}

}  // namespace blueseal
