#include "engine.hpp"
#include "utils.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace blueseal {

DetectionResult BaseInferenceEngine::predict_image_patched(
    const cv::Mat& img_bgr,
    float conf_thresh,
    float iou_thresh,
    int patch_w,
    int patch_h,
    int overlap_w,
    int overlap_h
) {
    if (img_bgr.empty() || patch_w <= 0 || patch_h <= 0 ||
        overlap_w < 0 || overlap_h < 0 || overlap_w >= patch_w || overlap_h >= patch_h) {
        throw std::invalid_argument("patched inference requires a non-empty image, positive patch size, and valid overlap");
    }

    int h_img = img_bgr.rows;
    int w_img = img_bgr.cols;

    int crop_w = patch_w;
    int crop_h = patch_h;

    int y_stride = crop_h - overlap_h;
    int x_stride = crop_w - overlap_w;

    const auto count_steps = [](int extent, int crop, int stride) {
        const std::int64_t remaining = std::max<std::int64_t>(static_cast<std::int64_t>(extent) - crop, 0);
        const std::int64_t steps = remaining / stride + (remaining % stride != 0) + 1;
        if (steps > std::numeric_limits<int>::max()) {
            throw std::length_error("patched inference requires too many patches");
        }
        return static_cast<int>(steps);
    };
    int y_steps = count_steps(h_img, crop_h, y_stride);
    int x_steps = count_steps(w_img, crop_w, x_stride);

    std::vector<Detection> all_detections;
    auto t0 = std::chrono::high_resolution_clock::now();

    for (int y_idx = 0; y_idx < y_steps; ++y_idx) {
        for (int x_idx = 0; x_idx < x_steps; ++x_idx) {
            const std::int64_t start_y = static_cast<std::int64_t>(y_idx) * y_stride;
            const std::int64_t start_x = static_cast<std::int64_t>(x_idx) * x_stride;
            const std::int64_t end_y = std::min(start_y + crop_h - 1, static_cast<std::int64_t>(h_img) - 1);
            const std::int64_t end_x = std::min(start_x + crop_w - 1, static_cast<std::int64_t>(w_img) - 1);
            int y1 = static_cast<int>(std::max<std::int64_t>(end_y - crop_h + 1, 0));
            int x1 = static_cast<int>(std::max<std::int64_t>(end_x - crop_w + 1, 0));
            int y2 = static_cast<int>(end_y);
            int x2 = static_cast<int>(end_x);

            int cw = x2 - x1 + 1;
            int ch = y2 - y1 + 1;
            cv::Rect crop_rect(x1, y1, cw, ch);
            cv::Mat crop_img = img_bgr(crop_rect);

            DetectionResult crop_res = predict_image(crop_img, conf_thresh, iou_thresh);
            for (auto& det : crop_res.detections) {
                det.box.x1 += static_cast<float>(x1);
                det.box.y1 += static_cast<float>(y1);
                det.box.x2 += static_cast<float>(x1);
                det.box.y2 += static_cast<float>(y1);
                all_detections.push_back(det);
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double infer_time = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (all_detections.empty()) {
        return {{}, infer_time};
    }

    // Per-class NMS cross-patch suppression
    std::map<int, std::vector<size_t>> class_groups;
    for (size_t i = 0; i < all_detections.size(); ++i) {
        class_groups[all_detections[i].class_id].push_back(i);
    }

    std::vector<Detection> merged_detections;
    for (const auto& [cid, indices] : class_groups) {
        std::vector<Box> c_boxes;
        std::vector<float> c_scores;
        c_boxes.reserve(indices.size());
        c_scores.reserve(indices.size());

        for (size_t idx : indices) {
            c_boxes.push_back(all_detections[idx].box);
            c_scores.push_back(all_detections[idx].score);
        }

        std::vector<int> keep = nms_boxes(c_boxes, c_scores, iou_thresh);
        for (int k : keep) {
            merged_detections.push_back(all_detections[indices[k]]);
        }
    }

    std::sort(
        merged_detections.begin(),
        merged_detections.end(),
        [](const Detection& a, const Detection& b) {
            return a.score > b.score;
        }
    );

    return {merged_detections, infer_time};
}

}  // namespace blueseal
