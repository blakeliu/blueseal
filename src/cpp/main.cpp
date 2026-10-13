#include "types.hpp"
#include "utils.hpp"
#include "opencv_engine.hpp"
#include "rknn_engine.hpp"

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
              << "  --patch                 Enable high-resolution patched sliding-window inference\n"
              << "  --patch_shape <w> <h>   Crop window width and height (default: 640 640)\n"
              << "  --patch_overlap <w> <h> Overlap width and height (default: 64 64)\n"
              << "  --use_ios               Use Intersection-Over-Smaller (IOS) metric in patched NMS\n"
              << "  --cuda                  Use CUDA for OpenCV DNN backend\n"
              << "  --save_dir <path>       Directory to save visualizations and reports (default: runs/det/predict_cpp)\n"
              << "  --save_txt              Save detection bounding boxes to label txt files\n"
              << "  --no_json               Do not save predictions.json\n"
              << "  --max_images <int>      Maximum number of images to infer\n"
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
    bool patch = false;
    int patch_w = 640, patch_h = 640;
    int overlap_w = 64, overlap_h = 64;
    bool use_ios = false;
    bool use_cuda = false;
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
        } else if (arg == "--patch") {
            patch = true;
        } else if (arg == "--patch_shape" && i + 2 < argc) {
            patch_w = std::stoi(argv[++i]);
            patch_h = std::stoi(argv[++i]);
        } else if (arg == "--patch_overlap" && i + 2 < argc) {
            overlap_w = std::stoi(argv[++i]);
            overlap_h = std::stoi(argv[++i]);
        } else if (arg == "--use_ios") {
            use_ios = true;
        } else if (arg == "--cuda") {
            use_cuda = true;
        } else if (arg == "--save_dir" && i + 1 < argc) {
            save_dir = argv[++i];
        } else if (arg == "--save_txt") {
            save_txt = true;
        } else if (arg == "--no_json") {
            save_json = false;
        } else if (arg == "--max_images" && i + 1 < argc) {
            max_images = std::stoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[Warning] Unknown argument: " << arg << "\n";
        }
    }

    // Resolve weights path
    fs::path weights_path(weights);
    if (!fs::exists(weights_path)) {
        // Fallback candidates
        std::vector<std::string> fallbacks = {
            "model/onnx/yolo26s_airesq.onnx",
            "model/onnx/yolo26s.onnx",
            "model/rknn/yolo26s_airesq_rk3588_i8.rknn",
            "weights/yolo26s.onnx"
        };
        for (const auto& fb : fallbacks) {
            if (fs::exists(fb)) {
                std::cout << "[Warning] '" << weights << "' not found, falling back to '" << fb << "'\n";
                weights_path = fb;
                break;
            }
        }
    }

    if (!fs::exists(weights_path)) {
        std::cerr << "[Error] Model file not found: " << weights << "\n";
        return 1;
    }

    // Resolve backend
    blueseal::BackendType backend = blueseal::BackendType::AUTO;
    std::string ext = weights_path.extension().string();
    if (backend_str == "opencv") {
        backend = blueseal::BackendType::OPENCV;
    } else if (backend_str == "rknn") {
        backend = blueseal::BackendType::RKNN;
    } else {
        if (ext == ".rknn") {
            backend = blueseal::BackendType::RKNN;
        } else {
            backend = blueseal::BackendType::OPENCV;
        }
    }

    // Load class names
    auto class_names = blueseal::load_class_names(data_file);

    // Instantiate engine
    std::unique_ptr<blueseal::BaseInferenceEngine> engine;
    if (backend == blueseal::BackendType::OPENCV) {
        engine = std::make_unique<blueseal::OpenCvEngine>(class_names, imgsz, use_cuda);
    } else {
        engine = std::make_unique<blueseal::RknnEngine>(class_names, imgsz);
    }

    std::cout << "--> Initializing inference backend: "
              << (backend == blueseal::BackendType::OPENCV ? "OPENCV (ONNX)" : "RKNN")
              << " with weights: " << weights_path.string() << "\n";

    if (!engine->load(weights_path.string())) {
        std::cerr << "[Error] Failed to initialize backend with weights: " << weights_path << "\n";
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
    std::cout << "🔍 Running YOLO Defect Detection Inference (C++17)\n";
    std::cout << "  - Backend:      " << (backend == blueseal::BackendType::OPENCV ? "OPENCV" : "RKNN")
              << " (" << weights_path.filename().string() << ")\n";
    std::cout << "  - Images:       " << image_files.size() << "\n";
    std::cout << "  - Conf Thresh:  " << conf << "\n";
    std::cout << "  - Patch Mode:   " << (patch ? "True" : "False")
              << " (shape=(" << patch_w << ", " << patch_h << "), overlap=(" << overlap_w << ", " << overlap_h << "))\n";
    std::cout << "  - Output Dir:   " << fs::absolute(save_dir).string() << "\n";
    std::cout << "=================================================================\n";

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

        blueseal::DetectionResult res;
        if (patch) {
            res = engine->predict_image_patched(
                im, conf, iou, patch_w, patch_h, overlap_w, overlap_h, use_ios
            );
        } else {
            res = engine->predict_image(im, conf, iou);
        }

        total_infer_time_ms += res.inference_time_ms;

        // Count defect classes
        for (const auto& det : res.detections) {
            std::string cname = det.class_name;
            defect_counts[cname]++;
        }

        // Draw and save visualization
        cv::Mat annotated = blueseal::draw_detections(im, res.detections, class_names, conf);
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
            weights_path.string(),
            static_cast<int>(image_files.size()),
            avg_latency,
            defect_counts,
            all_results
        );
        std::cout << "[Success] Saved prediction JSON to: " << json_path << "\n";
    }

    return 0;
}
