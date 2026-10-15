#include "utils.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

namespace blueseal {

static const std::map<int, cv::Scalar> PALETTE = {
    {0, cv::Scalar(0, 165, 255)},  // Foreign matter / Person (Amber / Orange BGR)
    {1, cv::Scalar(0, 0, 230)},    // Scratch (Red / Crimson)
    {2, cv::Scalar(220, 180, 0)},  // Bubble (Cyan / Sky Blue)
    {3, cv::Scalar(180, 50, 150)}  // Sag (Violet / Purple)
};

LetterboxInfo letterbox(
    const cv::Mat& src,
    cv::Mat& dst,
    cv::Size target_size,
    cv::Scalar pad_color
) {
    if (src.empty() || target_size.width <= 0 || target_size.height <= 0) {
        throw std::invalid_argument("letterbox requires a non-empty image and positive target size");
    }

    LetterboxInfo info;
    info.orig_w = src.cols;
    info.orig_h = src.rows;

    const double r = std::min(
        static_cast<double>(target_size.width) / static_cast<double>(src.cols),
        static_cast<double>(target_size.height) / static_cast<double>(src.rows)
    );
    info.r = static_cast<float>(r);

    const double scaled_w = std::round(static_cast<double>(src.cols) * r);
    const double scaled_h = std::round(static_cast<double>(src.rows) * r);
    int new_unpad_w = static_cast<int>(std::clamp(scaled_w, 1.0, static_cast<double>(target_size.width)));
    int new_unpad_h = static_cast<int>(std::clamp(scaled_h, 1.0, static_cast<double>(target_size.height)));

    float dw = (target_size.width - new_unpad_w) / 2.0f;
    float dh = (target_size.height - new_unpad_h) / 2.0f;
    info.dw = dw;
    info.dh = dh;

    cv::Mat resized;
    if (src.cols != new_unpad_w || src.rows != new_unpad_h) {
        cv::resize(src, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = src;
    }

    int top = static_cast<int>(std::round(dh - 0.1f));
    int bottom = static_cast<int>(std::round(dh + 0.1f));
    int left = static_cast<int>(std::round(dw - 0.1f));
    int right = static_cast<int>(std::round(dw + 0.1f));

    cv::copyMakeBorder(resized, dst, top, bottom, left, right, cv::BORDER_CONSTANT, pad_color);
    return info;
}

std::vector<int> nms_boxes(
    const std::vector<Box>& boxes,
    const std::vector<float>& scores,
    float iou_thresh
) {
    if (boxes.empty() || boxes.size() != scores.size()) {
        return {};
    }

    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const float score_a = std::isfinite(scores[a]) ? scores[a] : -std::numeric_limits<float>::infinity();
        const float score_b = std::isfinite(scores[b]) ? scores[b] : -std::numeric_limits<float>::infinity();
        if (score_a == score_b) {
            return a < b;
        }
        return score_a > score_b;
    });

    std::vector<float> areas(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        areas[i] = boxes[i].area();
    }

    std::vector<int> keep;
    std::vector<bool> suppressed(boxes.size(), false);

    for (size_t idx = 0; idx < order.size(); ++idx) {
        int i = order[idx];
        if (suppressed[i]) {
            continue;
        }
        keep.push_back(i);

        for (size_t jdx = idx + 1; jdx < order.size(); ++jdx) {
            int j = order[jdx];
            if (suppressed[j]) {
                continue;
            }

            float xx1 = std::max(boxes[i].x1, boxes[j].x1);
            float yy1 = std::max(boxes[i].y1, boxes[j].y1);
            float xx2 = std::min(boxes[i].x2, boxes[j].x2);
            float yy2 = std::min(boxes[i].y2, boxes[j].y2);

            float w = std::max(0.0f, xx2 - xx1);
            float h = std::max(0.0f, yy2 - yy1);
            float inter = w * h;

            if (inter > 0.0f) {
                float union_area = areas[i] + areas[j] - inter;
                float ovr = inter / (union_area + 1e-6f);

                if (ovr > iou_thresh) {
                    suppressed[j] = true;
                }
            }
        }
    }

    return keep;
}

std::map<int, std::string> load_class_names(const std::string& data_path) {
    std::map<int, std::string> names{{0, "person"}};
    if (data_path.empty() || !fs::exists(data_path)) {
        return names;
    }

    std::ifstream file(data_path);
    if (!file.is_open()) {
        return names;
    }

    std::string line;
    bool in_names_block = false;

    while (std::getline(file, line)) {
        // Trim leading and trailing whitespace
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        size_t last = line.find_last_not_of(" \t\r\n");
        std::string trimmed = line.substr(first, last - first + 1);

        if (trimmed.rfind("names:", 0) == 0) {
            names.clear();
            in_names_block = true;
            // Check inline dict: names: {0: person, 1: car}
            size_t brace_open = trimmed.find('{');
            size_t brace_close = trimmed.find('}');
            if (brace_open != std::string::npos && brace_close != std::string::npos) {
                std::string dict_str = trimmed.substr(brace_open + 1, brace_close - brace_open - 1);
                std::stringstream ss(dict_str);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    size_t colon = item.find(':');
                    if (colon != std::string::npos) {
                        try {
                            int id = std::stoi(item.substr(0, colon));
                            std::string val = item.substr(colon + 1);
                            size_t vf = val.find_first_not_of(" '\"");
                            size_t vl = val.find_last_not_of(" '\"");
                            if (vf != std::string::npos) {
                                names[id] = val.substr(vf, vl - vf + 1);
                            }
                        } catch (...) {}
                    }
                }
                return names;
            }
            continue;
        }

        if (in_names_block) {
            // Check list format: - person
            if (trimmed[0] == '-') {
                std::string val = trimmed.substr(1);
                size_t vf = val.find_first_not_of(" '\"");
                size_t vl = val.find_last_not_of(" '\"");
                if (vf != std::string::npos) {
                    int next_id = names.empty() ? 0 : names.rbegin()->first + 1;
                    names[next_id] = val.substr(vf, vl - vf + 1);
                }
            } else {
                size_t colon = trimmed.find(':');
                if (colon != std::string::npos) {
                    try {
                        int id = std::stoi(trimmed.substr(0, colon));
                        std::string val = trimmed.substr(colon + 1);
                        size_t vf = val.find_first_not_of(" '\"");
                        size_t vl = val.find_last_not_of(" '\"");
                        if (vf != std::string::npos) {
                            names[id] = val.substr(vf, vl - vf + 1);
                        }
                    } catch (...) {
                        in_names_block = false;
                    }
                } else if (first == 0) {
                    in_names_block = false;
                }
            }
        } else if (data_path.find(".txt") != std::string::npos) {
            // Plain text lines format
            int next_id = names.empty() ? 0 : names.rbegin()->first + 1;
            names[next_id] = trimmed;
        }
    }

    if (names.empty()) {
        names[0] = "person";
    }
    return names;
}

cv::Mat draw_detections(
    const cv::Mat& image,
    const std::vector<Detection>& detections,
    const std::map<int, std::string>& class_names,
    float conf_thresh
) {
    cv::Mat annotated = image.clone();
    if (annotated.empty()) {
        return annotated;
    }
    int h = annotated.rows;
    int w = annotated.cols;

    for (const auto& det : detections) {
        if (!std::isfinite(det.score) || det.score < conf_thresh ||
            !std::isfinite(det.box.x1) || !std::isfinite(det.box.y1) ||
            !std::isfinite(det.box.x2) || !std::isfinite(det.box.y2)) {
            continue;
        }

        const auto to_pixel = [](float value, int limit) {
            const double rounded = std::round(static_cast<double>(value));
            if (rounded <= 0.0) return 0;
            if (rounded >= static_cast<double>(limit - 1)) return limit - 1;
            return static_cast<int>(rounded);
        };

        int x1 = to_pixel(det.box.x1, w);
        int y1 = to_pixel(det.box.y1, h);
        int x2 = to_pixel(det.box.x2, w);
        int y2 = to_pixel(det.box.y2, h);

        cv::Scalar color(0, 255, 0);
        auto it = PALETTE.find(det.class_id);
        if (it != PALETTE.end()) {
            color = it->second;
        }

        std::string label = det.class_name;
        auto nit = class_names.find(det.class_id);
        if (nit != class_names.end()) {
            label = nit->second;
        }

        std::ostringstream ss;
        ss << label << " " << std::fixed << std::setprecision(2) << det.score;
        std::string label_text = ss.str();

        // Draw bounding box
        cv::rectangle(annotated, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

        // Label background tag
        int font = cv::FONT_HERSHEY_SIMPLEX;
        double font_scale = 0.5;
        int font_thickness = 1;
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label_text, font, font_scale, font_thickness, &baseline);

        int ty1 = std::max(0, y1 - text_size.height - baseline - 4);
        int ty2 = y1;

        cv::rectangle(
            annotated,
            cv::Point(x1, ty1),
            cv::Point(x1 + text_size.width + 6, ty2),
            color,
            -1
        );
        cv::putText(
            annotated,
            label_text,
            cv::Point(x1 + 3, ty2 - baseline),
            font,
            font_scale,
            cv::Scalar(255, 255, 255),
            font_thickness,
            cv::LINE_AA
        );
    }

    return annotated;
}

bool save_detections_txt(
    const std::string& txt_path,
    const std::vector<Detection>& detections,
    int img_w,
    int img_h
) {
    if (detections.empty() || img_w <= 0 || img_h <= 0) {
        return false;
    }

    fs::path p(txt_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }

    std::ofstream out(txt_path);
    if (!out.is_open()) {
        return false;
    }

    out << std::fixed << std::setprecision(6);
    for (const auto& det : detections) {
        float xc = (det.box.x1 + det.box.x2) / (2.0f * img_w);
        float yc = (det.box.y1 + det.box.y2) / (2.0f * img_h);
        float bw = det.box.width() / static_cast<float>(img_w);
        float bh = det.box.height() / static_cast<float>(img_h);

        out << det.class_id << " "
            << xc << " " << yc << " "
            << bw << " " << bh << " "
            << std::setprecision(4) << det.score << "\n";
    }

    return true;
}

bool save_predictions_json(
    const std::string& json_path,
    const std::string& model_path,
    int total_images,
    double avg_latency_ms,
    const std::map<std::string, int>& defect_counts,
    const std::vector<std::pair<std::string, DetectionResult>>& image_results
) {
    fs::path p(json_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }

    std::ofstream out(json_path);
    if (!out.is_open()) {
        return false;
    }

    double fps = avg_latency_ms > 0.0 ? (1000.0 / avg_latency_ms) : 0.0;

    out << "{\n";
    out << "  \"model\": \"" << model_path << "\",\n";
    out << "  \"total_images\": " << total_images << ",\n";
    out << "  \"avg_latency_ms\": " << std::fixed << std::setprecision(2) << avg_latency_ms << ",\n";
    out << "  \"fps\": " << std::fixed << std::setprecision(1) << fps << ",\n";
    out << "  \"defect_counts\": {\n";

    size_t cnt_idx = 0;
    for (const auto& [name, count] : defect_counts) {
        out << "    \"" << name << "\": " << count;
        if (++cnt_idx < defect_counts.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << "  },\n";
    out << "  \"results\": [\n";

    for (size_t i = 0; i < image_results.size(); ++i) {
        const auto& [img_file, res] = image_results[i];
        fs::path ip(img_file);
        out << "    {\n";
        out << "      \"image\": \"" << ip.filename().string() << "\",\n";
        out << "      \"path\": \"" << img_file << "\",\n";
        out << "      \"inference_ms\": " << std::fixed << std::setprecision(2) << res.inference_time_ms << ",\n";
        out << "      \"detections\": [\n";

        for (size_t d = 0; d < res.detections.size(); ++d) {
            const auto& det = res.detections[d];
            out << "        {\n";
            out << "          \"class_id\": " << det.class_id << ",\n";
            out << "          \"class_name\": \"" << det.class_name << "\",\n";
            out << "          \"confidence\": " << std::fixed << std::setprecision(4) << det.score << ",\n";
            out << "          \"box_xyxy\": ["
                << std::fixed << std::setprecision(2)
                << det.box.x1 << ", " << det.box.y1 << ", "
                << det.box.x2 << ", " << det.box.y2 << "]\n";
            out << "        }";
            if (d + 1 < res.detections.size()) {
                out << ",";
            }
            out << "\n";
        }

        out << "      ]\n";
        out << "    }";
        if (i + 1 < image_results.size()) {
            out << ",";
        }
        out << "\n";
    }

    out << "  ]\n";
    out << "}\n";

    return true;
}

std::vector<std::string> collect_image_files(const std::string& source_path) {
    std::vector<std::string> files;
    fs::path p(source_path);

    const std::vector<std::string> exts = {
        ".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP"
    };

    if (fs::is_regular_file(p)) {
        files.push_back(fs::absolute(p).string());
    } else if (fs::is_directory(p)) {
        for (const auto& entry : fs::recursive_directory_iterator(p)) {
            if (entry.is_regular_file()) {
                std::string ext = entry.path().extension().string();
                if (std::find(exts.begin(), exts.end(), ext) != exts.end()) {
                    files.push_back(fs::absolute(entry.path()).string());
                }
            }
        }
        std::sort(files.begin(), files.end());
    }

    return files;
}

}  // namespace blueseal
