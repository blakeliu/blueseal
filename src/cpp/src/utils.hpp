#pragma once

#include "blueseal/export.hpp"
#include "blueseal/types.hpp"

#include <map>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace blueseal {

// Resize and pad image while preserving aspect ratio
BLUESEAL_API LetterboxInfo letterbox(
    const cv::Mat& src,
    cv::Mat& dst,
    cv::Size target_size = cv::Size(640, 640),
    cv::Scalar pad_color = cv::Scalar(114, 114, 114)
);

// Standard greedy NMS using IoU metric
BLUESEAL_API std::vector<int> nms_boxes(
    const std::vector<Box>& boxes,
    const std::vector<float>& scores,
    float iou_thresh = 0.45f
);

// Load class names from data.yaml, class list txt, or default {0: "person"}
BLUESEAL_API std::map<int, std::string> load_class_names(const std::string& data_path = "");

// Render bounding boxes, colored tags, and confidence scores onto BGR image
BLUESEAL_API cv::Mat draw_detections(
    const cv::Mat& image,
    const std::vector<Detection>& detections,
    const std::map<int, std::string>& class_names,
    float conf_thresh = 0.25f
);

// Save detection bounding boxes in normalized YOLO txt format
BLUESEAL_API bool save_detections_txt(
    const std::string& txt_path,
    const std::vector<Detection>& detections,
    int img_w,
    int img_h
);

// Save structured summary to predictions.json matching predict.py schema
BLUESEAL_API bool save_predictions_json(
    const std::string& json_path,
    const std::string& model_path,
    int total_images,
    double avg_latency_ms,
    const std::map<std::string, int>& defect_counts,
    const std::vector<std::pair<std::string, DetectionResult>>& image_results
);

// Collect images from single file path, directory, or wildcard pattern
BLUESEAL_API std::vector<std::string> collect_image_files(const std::string& source_path);

}  // namespace blueseal
