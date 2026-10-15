#include "rknn_engine.hpp"
#include "utils.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstring>
#include <opencv2/imgproc.hpp>

#ifdef ENABLE_RKNN
#include "rknn_api.h"
#endif

namespace blueseal {

#ifdef ENABLE_RKNN

struct RknnEngine::Impl {
    rknn_context ctx{0};
    rknn_input_output_num io_num{0, 0};
    std::vector<rknn_tensor_attr> input_attrs;
    std::vector<rknn_tensor_attr> output_attrs;
    int model_w{640};
    int model_h{640};
    int model_c{3};
    bool is_loaded{false};

    ~Impl() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
    }
};

RknnEngine::RknnEngine(std::map<int, std::string> class_names, int imgsz, int npu_core)
    : BaseInferenceEngine(std::move(class_names), imgsz),
      pimpl_(std::make_unique<Impl>()),
      npu_core_(npu_core) {}

RknnEngine::~RknnEngine() = default;

bool RknnEngine::load(const std::string& model_path) {
    model_path_ = model_path;

    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[Error] Cannot open RKNN model file: " << model_path << "\n";
        return false;
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        std::cerr << "[Error] Failed to read RKNN model buffer from: " << model_path << "\n";
        return false;
    }

    int ret = rknn_init(&(pimpl_->ctx), buffer.data(), static_cast<uint32_t>(size), 0, nullptr);
    if (ret < 0) {
        std::cerr << "[Error] rknn_init failed with error code: " << ret << "\n";
        std::cerr << "[Note] If running on x86_64 PC, ensure connected board with rknn_server is active via ADB,\n"
                  << "       or run with --backend opencv for local ONNX inference.\n";
        return false;
    }

    // Set NPU Core Mask for RK3588 multi-core acceleration
    rknn_core_mask mask = RKNN_NPU_CORE_AUTO;
    if (npu_core_ == 1) {
        mask = RKNN_NPU_CORE_0;
    } else if (npu_core_ == 2) {
        mask = RKNN_NPU_CORE_0_1;
    } else if (npu_core_ == 3 || npu_core_ >= 7) {
        mask = RKNN_NPU_CORE_0_1_2;
    } else if (npu_core_ == 0xffff) {
        mask = RKNN_NPU_CORE_ALL;
    } else if (npu_core_ == 0) {
        mask = RKNN_NPU_CORE_AUTO;
    } else {
        mask = static_cast<rknn_core_mask>(npu_core_);
    }

    if (mask != RKNN_NPU_CORE_AUTO) {
        int ret_mask = rknn_set_core_mask(pimpl_->ctx, mask);
        if (ret_mask == RKNN_SUCC) {
            std::cout << "[Info] RKNN NPU Core Mask set successfully: "
                      << (mask == RKNN_NPU_CORE_0_1_2 ? "RKNN_NPU_CORE_0_1_2 (Triple-Core)" :
                          mask == RKNN_NPU_CORE_0_1 ? "RKNN_NPU_CORE_0_1 (Dual-Core)" :
                          mask == RKNN_NPU_CORE_0 ? "RKNN_NPU_CORE_0 (Single-Core)" : "Custom")
                      << " (mask=" << static_cast<int>(mask) << ")\n";
        } else {
            std::cerr << "[Warning] Failed to set RKNN core mask (ret=" << ret_mask << ")\n";
        }
    }

    ret = rknn_query(pimpl_->ctx, RKNN_QUERY_IN_OUT_NUM, &(pimpl_->io_num), sizeof(pimpl_->io_num));
    if (ret != RKNN_SUCC) {
        std::cerr << "[Error] rknn_query RKNN_QUERY_IN_OUT_NUM failed: " << ret << "\n";
        return false;
    }

    pimpl_->input_attrs.resize(pimpl_->io_num.n_input);
    for (uint32_t i = 0; i < pimpl_->io_num.n_input; ++i) {
        pimpl_->input_attrs[i].index = i;
        rknn_query(pimpl_->ctx, RKNN_QUERY_INPUT_ATTR, &(pimpl_->input_attrs[i]), sizeof(rknn_tensor_attr));
    }

    pimpl_->output_attrs.resize(pimpl_->io_num.n_output);
    for (uint32_t i = 0; i < pimpl_->io_num.n_output; ++i) {
        pimpl_->output_attrs[i].index = i;
        rknn_query(pimpl_->ctx, RKNN_QUERY_OUTPUT_ATTR, &(pimpl_->output_attrs[i]), sizeof(rknn_tensor_attr));
    }

    if (pimpl_->input_attrs[0].fmt == RKNN_TENSOR_NCHW) {
        pimpl_->model_c = pimpl_->input_attrs[0].dims[1];
        pimpl_->model_h = pimpl_->input_attrs[0].dims[2];
        pimpl_->model_w = pimpl_->input_attrs[0].dims[3];
    } else {
        pimpl_->model_h = pimpl_->input_attrs[0].dims[1];
        pimpl_->model_w = pimpl_->input_attrs[0].dims[2];
        pimpl_->model_c = pimpl_->input_attrs[0].dims[3];
    }

    imgsz_ = pimpl_->model_w;
    pimpl_->is_loaded = true;
    std::cout << "[Info] RKNN Model Loaded successfully: " << model_path
              << " (" << pimpl_->model_w << "x" << pimpl_->model_h << "x" << pimpl_->model_c
              << ", outputs=" << pimpl_->io_num.n_output << ")\n";
    return true;
}

DetectionResult RknnEngine::predict_image(
    const cv::Mat& img_bgr,
    float conf_thresh,
    float iou_thresh
) {
    if (!pimpl_->is_loaded || pimpl_->ctx == 0) {
        std::cerr << "[Error] RknnEngine: model not loaded!\n";
        return {{}, 0.0};
    }

    int orig_w = img_bgr.cols;
    int orig_h = img_bgr.rows;

    cv::Mat padded;
    LetterboxInfo lb = letterbox(img_bgr, padded, cv::Size(pimpl_->model_w, pimpl_->model_h));

    // Convert BGR -> RGB for RKNN NHWC input
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    rknn_input input;
    std::memset(&input, 0, sizeof(input));
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.size = pimpl_->model_w * pimpl_->model_h * pimpl_->model_c;
    input.fmt = RKNN_TENSOR_NHWC;
    input.buf = rgb.data;

    int ret = rknn_inputs_set(pimpl_->ctx, 1, &input);
    if (ret < 0) {
        std::cerr << "[Error] rknn_inputs_set failed: " << ret << "\n";
        return {{}, 0.0};
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    ret = rknn_run(pimpl_->ctx, nullptr);
    if (ret < 0) {
        std::cerr << "[Error] rknn_run failed: " << ret << "\n";
        return {{}, 0.0};
    }

    std::vector<rknn_output> outputs(pimpl_->io_num.n_output);
    std::memset(outputs.data(), 0, sizeof(rknn_output) * outputs.size());
    for (uint32_t i = 0; i < pimpl_->io_num.n_output; ++i) {
        outputs[i].index = i;
        outputs[i].want_float = 1;
    }

    ret = rknn_outputs_get(pimpl_->ctx, pimpl_->io_num.n_output, outputs.data(), nullptr);
    auto t1 = std::chrono::high_resolution_clock::now();
    double infer_time = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (ret < 0) {
        std::cerr << "[Error] rknn_outputs_get failed: " << ret << "\n";
        return {{}, infer_time};
    }

    std::vector<Detection> candidates;

    if (pimpl_->io_num.n_output == 2) {
        // Dual outputs: (1, 4, 8400) boxes and (1, nc, 8400) scores
        int box_idx = -1;
        int score_idx = -1;

        for (uint32_t i = 0; i < pimpl_->io_num.n_output; ++i) {
            const auto& attr = pimpl_->output_attrs[i];
            if (attr.dims[1] == 4 || attr.dims[2] == 4) {
                box_idx = static_cast<int>(i);
            } else {
                score_idx = static_cast<int>(i);
            }
        }

        if (box_idx >= 0 && score_idx >= 0) {
            const auto& b_attr = pimpl_->output_attrs[box_idx];
            const auto& s_attr = pimpl_->output_attrs[score_idx];

            int anchors = (static_cast<int>(b_attr.dims[1]) == 4) ? static_cast<int>(b_attr.dims[2]) : static_cast<int>(b_attr.dims[1]);
            int num_classes = (static_cast<int>(s_attr.dims[1]) == anchors) ? static_cast<int>(s_attr.dims[2]) : static_cast<int>(s_attr.dims[1]);

            const float* box_data = reinterpret_cast<const float*>(outputs[box_idx].buf);
            const float* score_data = reinterpret_cast<const float*>(outputs[score_idx].buf);

            for (int i = 0; i < anchors; ++i) {
                float max_score = -1.0f;
                int max_cls = -1;

                for (int c = 0; c < num_classes; ++c) {
                    float s = (static_cast<int>(s_attr.dims[1]) == num_classes) ?
                              score_data[c * anchors + i] : score_data[i * num_classes + c];
                    if (s > max_score) {
                        max_score = s;
                        max_cls = c;
                    }
                }

                if (max_score >= conf_thresh) {
                    float cx = (b_attr.dims[1] == 4) ? box_data[0 * anchors + i] : box_data[i * 4 + 0];
                    float cy = (b_attr.dims[1] == 4) ? box_data[1 * anchors + i] : box_data[i * 4 + 1];
                    float w  = (b_attr.dims[1] == 4) ? box_data[2 * anchors + i] : box_data[i * 4 + 2];
                    float h  = (b_attr.dims[1] == 4) ? box_data[3 * anchors + i] : box_data[i * 4 + 3];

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
    } else if (pimpl_->io_num.n_output == 1) {
        // Single output: [1, 4+nc, anchors] or [1, anchors, 4+nc]
        const auto& attr = pimpl_->output_attrs[0];
        int dim_c = 0;
        int dim_a = 0;
        bool transposed = false;

        if (attr.dims[1] < attr.dims[2]) {
            dim_c = attr.dims[1];
            dim_a = attr.dims[2];
            transposed = false;
        } else {
            dim_a = attr.dims[1];
            dim_c = attr.dims[2];
            transposed = true;
        }

        int num_classes = dim_c - 4;
        const float* data = reinterpret_cast<const float*>(outputs[0].buf);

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

    rknn_outputs_release(pimpl_->ctx, pimpl_->io_num.n_output, outputs.data());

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

        std::vector<int> keep = nms_boxes(c_boxes, c_scores, iou_thresh);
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

#else

// RKNN backend disabled fallback stub
struct RknnEngine::Impl {};

RknnEngine::RknnEngine(std::map<int, std::string> class_names, int imgsz, int npu_core)
    : BaseInferenceEngine(std::move(class_names), imgsz),
      pimpl_(std::make_unique<Impl>()),
      npu_core_(npu_core) {}

RknnEngine::~RknnEngine() = default;

bool RknnEngine::load(const std::string& model_path) {
    std::cerr << "[Error] RKNN backend is not enabled in this build.\n"
              << "        Recompile CMake with -DENABLE_RKNN=ON to enable RKNN support.\n";
    return false;
}

DetectionResult RknnEngine::predict_image(const cv::Mat&, float, float) {
    return {{}, 0.0};
}

#endif

}  // namespace blueseal
