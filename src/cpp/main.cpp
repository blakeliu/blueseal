#include "blueseal/detector.hpp"
#include "blueseal/types.hpp"
#include "blueseal/version.hpp"
#include "utils.hpp"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n\n"
              << "Options:\n"
              << "  --source <path>         Path to image, directory, or pattern (default: data/AIResQ/images)\n"
              << "  --weights <path>        Path to model (.onnx or .rknn) (default: model/onnx/yolo26s_airesq.onnx)\n"
              << "  --backend <opencv|rknn|auto> Inference backend (default: auto based on extension)\n"
              << "  --data <path>           Dataset YAML or names list file (default: data/AIResQ_crop/data.yaml)\n"
              << "  --imgsz <int>           Inference input dimension (default: 640)\n"
              << "  --conf <float>          Confidence threshold (default: 0.25)\n"
              << "  --iou <float>           NMS IoU threshold (default: 0.45)\n"
              << "  --npu_core <int|auto>   RKNN NPU core count: 1, 2, 3, auto (default: 1 for RK3588 Core0 single core)\n"
              << "  --patch                 Enable high-resolution patched sliding-window inference\n"
              << "  --patch_shape <w> <h>   Crop window width and height (default: 640 640)\n"
              << "  --patch_overlap <w> <h> Overlap width and height (default: 64 64)\n"
              << "  --save_dir <path>       Directory to save visualizations and reports (default: runs/det/predict_cpp)\n"
              << "  --save_txt              Save detection bounding boxes to label txt files\n"
              << "  --no_json               Do not save predictions.json\n"
              << "  --max_images <int>      Maximum number of images to infer\n"
              << "  -v, --version           Print BlueSeal library version\n"
              << "  -h, --help              Show this help message\n";
}

int main(int argc, char** argv) {
    std::string source = "data/AIResQ/images";
    std::string weights = "model/onnx/yolo26s_airesq.onnx";
    std::string backend_str = "auto";
    std::string data_file = "data/AIResQ_crop/data.yaml";
    int imgsz = 640;
    float conf = 0.25f;
    float iou = 0.45f;
    int npu_core = 1; // Default 1 (Single-core Core0) for lowest latency in sequential inference
    bool patch = false;
    int patch_w = 640, patch_h = 640;
    int overlap_w = 64, overlap_h = 64;
    std::string save_dir = "runs/det/predict_cpp";
    bool save_txt = false;
    bool save_json = true;
    int max_images = -1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--source" && i + 1 < argc) {
            source = argv[++i];
        } else if (arg == "--weights" && i + 1 < argc) {
            weights = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            backend_str = argv[++i];
        } else if (arg == "--data" && i + 1 < argc) {
            data_file = argv[++i];
        } else if (arg == "--imgsz" && i + 1 < argc) {
            imgsz = std::stoi(argv[++i]);
        } else if (arg == "--conf" && i + 1 < argc) {
            conf = std::stof(argv[++i]);
        } else if (arg == "--iou" && i + 1 < argc) {
            iou = std::stof(argv[++i]);
        } else if (arg == "--npu_core" && i + 1 < argc) {
            std::string core_val = argv[++i];
            if (core_val == "auto" || core_val == "0") {
                npu_core = 0;
            } else if (core_val == "all") {
                npu_core = 0xffff;
            } else {
                npu_core = std::stoi(core_val);
            }
        } else if (arg == "--patch") {
            patch = true;
        } else if (arg == "--patch_shape" && i + 2 < argc) {
            patch_w = std::stoi(argv[++i]);
            patch_h = std::stoi(argv[++i]);
        } else if (arg == "--patch_overlap" && i + 2 < argc) {
            overlap_w = std::stoi(argv[++i]);
            overlap_h = std::stoi(argv[++i]);
        } else if (arg == "--save_dir" && i + 1 < argc) {
            save_dir = argv[++i];
        } else if (arg == "--save_txt") {
            save_txt = true;
        } else if (arg == "--no_json") {
            save_json = false;
        } else if (arg == "--max_images" && i + 1 < argc) {
            max_images = std::stoi(argv[++i]);
        } else if (arg == "-v" || arg == "--version") {
            std::cout << "BlueSeal Detector SDK Version: " << blueseal::Detector::version() << "\n";
            return 0;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[Warning] Unknown argument: " << arg << "\n";
        }
    }

    // Resolve BackendType
    blueseal::BackendType backend = blueseal::BackendType::AUTO;
    if (backend_str == "opencv") {
        backend = blueseal::BackendType::OPENCV;
    } else if (backend_str == "rknn") {
        backend = blueseal::BackendType::RKNN;
    }

    // Initialize BlueSeal Detector via Modern C++ API
    blueseal::InitOptions init_opts;
    init_opts.model_path = weights;
    init_opts.backend = backend;
    init_opts.data_yaml_path = data_file;
    init_opts.imgsz = imgsz;
    init_opts.npu_core = npu_core;

    blueseal::Detector detector(init_opts);
    if (!detector.is_valid()) {
        std::cerr << "[Error] Failed to initialize detector: " << detector.last_error() << "\n";
        return 1;
    }

    // Collect source images
    auto image_files = blueseal::collect_image_files(source);
    if (image_files.empty()) {
        std::cerr << "[Error] No valid images found at: " << source << "\n";
        return 1;
    }

    if (max_images > 0 && static_cast<size_t>(max_images) < image_files.size()) {
        image_files.resize(max_images);
    }

    fs::create_directories(save_dir);
    if (save_txt) {
        fs::create_directories(fs::path(save_dir) / "labels");
    }

    std::cout << "=================================================================\n";
    std::cout << "🔍 Running YOLO Defect Detection Inference (C++17 Shared SDK)\n";
    std::cout << "  - SDK Version:  " << blueseal::Detector::version() << "\n";
    std::cout << "  - Weights:      " << weights << "\n";
    std::cout << "  - Backend:      " << (backend == blueseal::BackendType::OPENCV ? "OPENCV" : "RKNN") << "\n";
    if (backend == blueseal::BackendType::RKNN || backend_str == "auto") {
        std::cout << "  - NPU Cores:    " << (npu_core == 0 ? "AUTO" : std::to_string(npu_core)) << "\n";
    }
    std::cout << "  - Images:       " << image_files.size() << "\n";
    std::cout << "  - Conf Thresh:  " << conf << "\n";
    std::cout << "  - IoU Thresh:   " << iou << "\n";
    std::cout << "  - Patch Mode:   " << (patch ? "True" : "False")
              << " (shape=(" << patch_w << ", " << patch_h << "), overlap=(" << overlap_w << ", " << overlap_h << "))\n";
    std::cout << "  - Output Dir:   " << fs::absolute(save_dir).string() << "\n";
    std::cout << "=================================================================\n";

    blueseal::InferOptions infer_opts;
    infer_opts.conf_thresh = conf;
    infer_opts.iou_thresh = iou;
    infer_opts.enable_patch = patch;
    infer_opts.patch_w = patch_w;
    infer_opts.patch_h = patch_h;
    infer_opts.overlap_w = overlap_w;
    infer_opts.overlap_h = overlap_h;

    const auto& class_names = detector.class_names();
    std::vector<std::pair<std::string, blueseal::DetectionResult>> all_results;
    std::map<std::string, int> defect_counts;
    for (const auto& [cid, cname] : class_names) {
        defect_counts[cname] = 0;
    }

    double total_infer_time_ms = 0.0;

    for (size_t idx = 0; idx < image_files.size(); ++idx) {
        const std::string& img_path = image_files[idx];
        cv::Mat im = cv::imread(img_path);
        if (im.empty()) {
            std::cerr << "[Warning] Failed to read image: " << img_path << "\n";
            continue;
        }

        // Modern C++ predict call returning DetectionResult
        blueseal::DetectionResult res = detector.predict(im, infer_opts);
        total_infer_time_ms += res.inference_time_ms;

        // Count defect classes
        for (const auto& det : res.detections) {
            defect_counts[det.class_name]++;
        }

        // Draw and save visualization
        cv::Mat annotated = detector.draw(im, res, conf);
        fs::path p(img_path);
        std::string out_img_path = (fs::path(save_dir) / p.filename()).string();
        cv::imwrite(out_img_path, annotated);

        // Save TXT labels if requested
        if (save_txt && !res.detections.empty()) {
            std::string txt_path = (fs::path(save_dir) / "labels" / (p.stem().string() + ".txt")).string();
            blueseal::save_detections_txt(txt_path, res.detections, im.cols, im.rows);
        }

        all_results.push_back({img_path, res});

        std::cout << "[" << (idx + 1) << "/" << image_files.size() << "] "
                  << p.filename().string() << " -> " << res.detections.size() << " detections ("
                  << std::fixed << std::setprecision(2) << res.inference_time_ms << " ms)\n";
    }

    double avg_latency = total_infer_time_ms / std::max<size_t>(image_files.size(), 1);
    double fps = avg_latency > 0.0 ? (1000.0 / avg_latency) : 0.0;

    std::cout << "\n=================================================================\n";
    std::cout << " Inference Summary:\n";
    std::cout << "  - Total Images:    " << image_files.size() << "\n";
    std::cout << "  - Avg Latency:     " << std::fixed << std::setprecision(2) << avg_latency << " ms ("
              << std::fixed << std::setprecision(1) << fps << " FPS)\n";
    std::cout << "  - Detected Defects Breakdown:\n";
    for (const auto& [cname, cnt] : defect_counts) {
        std::cout << "    • " << std::left << std::setw(18) << cname << ": " << cnt << "\n";
    }
    std::cout << "  - Visualizations:  " << fs::absolute(save_dir).string() << "\n";
    std::cout << "=================================================================\n";

    if (save_json) {
        std::string json_path = (fs::path(save_dir) / "predictions.json").string();
        blueseal::save_predictions_json(
            json_path,
            weights,
            static_cast<int>(image_files.size()),
            avg_latency,
            defect_counts,
            all_results
        );
        std::cout << "[Success] Saved prediction JSON to: " << json_path << "\n";
    }

    return 0;
}
