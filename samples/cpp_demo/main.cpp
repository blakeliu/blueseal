#include <blueseal/detector.hpp>
#include <iostream>
#include <opencv2/opencv.hpp>

int main(int argc, char** argv) {
    std::string model_path = (argc > 1) ? argv[1] : "model/onnx/yolo26s_airesq.onnx";
    std::string image_path = (argc > 2) ? argv[2] : "data/AIResQ/images/AA011900_1.png";
    std::string data_file  = (argc > 3) ? argv[3] : "data/AIResQ_crop/data.yaml";

    std::cout << "=========================================================\n";
    std::cout << " BlueSeal Modern C++ Dynamic Library Integration Sample\n";
    std::cout << " SDK Version: " << blueseal::Detector::version() << "\n";
    std::cout << "=========================================================\n";

    // 1. Initialize Detector options
    blueseal::InitOptions init_opts;
    init_opts.model_path = model_path;
    init_opts.data_yaml_path = data_file;
    init_opts.backend = blueseal::BackendType::AUTO;

    // 2. Instantiate Detector using RAII
    blueseal::Detector detector(init_opts);
    if (!detector.is_valid()) {
        std::cerr << "[Error] Detector initialization failed: "
                  << detector.last_error() << std::endl;
        return 1;
    }

    std::cout << "[Success] Detector initialized successfully with model: " << model_path << "\n";

    // 3. Load image using OpenCV
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "[Error] Failed to read test image: " << image_path << std::endl;
        return 1;
    }
    std::cout << "[Info] Loaded image (" << image.cols << "x" << image.rows << "): " << image_path << "\n";

    // 4. Configure Inference (high-resolution sliding-window patched inference)
    blueseal::InferOptions infer_opts;
    infer_opts.conf_thresh = 0.25f;
    infer_opts.iou_thresh = 0.45f;
    infer_opts.enable_patch = true; // Enable sliding window for high-resolution images
    infer_opts.patch_w = 640;
    infer_opts.patch_h = 640;
    infer_opts.overlap_w = 64;
    infer_opts.overlap_h = 64;

    // 5. Run inference - returns RAII DetectionResult
    blueseal::DetectionResult result = detector.predict(image, infer_opts);

    std::cout << "\n================ Inference Results ================\n";
    std::cout << " Total Detections: " << result.size() << "\n";
    std::cout << " Latency:          " << result.inference_time_ms << " ms\n";
    for (size_t i = 0; i < result.size(); ++i) {
        const auto& d = result[i];
        std::cout << "  #" << i << " [" << d.class_name << "] score="
                  << d.score << " bbox=[" << d.box.x1 << ", " << d.box.y1
                  << ", " << d.box.x2 << ", " << d.box.y2 << "]\n";
    }

    // 6. Draw detections onto image
    cv::Mat visual = detector.draw(image, result);
    std::string out_path = "sample_output.png";
    cv::imwrite(out_path, visual);
    std::cout << "[Success] Annotated visual result saved to: " << out_path << "\n";

    return 0;
}
