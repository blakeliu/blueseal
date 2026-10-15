#include "rknn_engine.hpp"
#include "utils.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstring>
#include <thread>
#include <atomic>
#include <algorithm>
#include <map>
#include <opencv2/imgproc.hpp>

#ifdef ENABLE_RKNN
#include "rknn_api.h"
#endif

namespace blueseal {

#ifdef ENABLE_RKNN

struct RknnContextWrapper {
    rknn_context ctx{0};
    rknn_core_mask core_mask{RKNN_NPU_CORE_AUTO};
    int core_id{0};
};

static std::vector<Detection> apply_nms(
    const std::vector<Detection>& candidates,
    float iou_thresh
) {
    if (candidates.empty()) {
        return {};
    }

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

    return final_detections;
}

struct RknnEngine::Impl {
    std::vector<RknnContextWrapper> contexts;
    rknn_input_output_num io_num{0, 0};
    std::vector<rknn_tensor_attr> input_attrs;
    std::vector<rknn_tensor_attr> output_attrs;
    int model_w{640};
    int model_h{640};
    int model_c{3};
    bool is_loaded{false};

    ~Impl() {
        // Destroy duplicated contexts first, then primary context
        for (int i = static_cast<int>(contexts.size()) - 1; i >= 0; --i) {
            if (contexts[i].ctx != 0) {
                rknn_destroy(contexts[i].ctx);
                contexts[i].ctx = 0;
            }
        }
        contexts.clear();
    }

    std::vector<Detection> decode_outputs(
        const std::vector<rknn_output>& outputs,
        const std::map<int, std::string>& class_names,
        float conf_thresh,
        const LetterboxInfo& lb,
        int orig_w,
        int orig_h,
        float offset_x,
        float offset_y
    ) const {
        std::vector<Detection> candidates;

        if (io_num.n_output == 2) {
            // Dual outputs: boxes [1, 4, anchors] and scores [1, classes, anchors]
            int box_idx = -1;
            int score_idx = -1;

            for (uint32_t i = 0; i < io_num.n_output; ++i) {
                const auto& attr = output_attrs[i];
                if (attr.dims[1] == 4 || attr.dims[2] == 4) {
                    box_idx = static_cast<int>(i);
                } else {
                    score_idx = static_cast<int>(i);
                }
            }

            if (box_idx >= 0 && score_idx >= 0) {
                const auto& b_attr = output_attrs[box_idx];
                const auto& s_attr = output_attrs[score_idx];

                int anchors = (static_cast<int>(b_attr.dims[1]) == 4) ?
                              static_cast<int>(b_attr.dims[2]) : static_cast<int>(b_attr.dims[1]);
                int num_classes = (static_cast<int>(s_attr.dims[1]) == anchors) ?
                                  static_cast<int>(s_attr.dims[2]) : static_cast<int>(s_attr.dims[1]);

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

                        x1 = std::clamp((x1 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w)) + offset_x;
                        y1 = std::clamp((y1 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h)) + offset_y;
                        x2 = std::clamp((x2 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w)) + offset_x;
                        y2 = std::clamp((y2 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h)) + offset_y;

                        std::string cname = "person";
                        auto nit = class_names.find(max_cls);
                        if (nit != class_names.end()) {
                            cname = nit->second;
                        }

                        candidates.push_back({Box{x1, y1, x2, y2}, max_score, max_cls, cname});
                    }
                }
            }
        } else if (io_num.n_output == 1) {
            // Single output: [1, 4+nc, anchors] or [1, anchors, 4+nc]
            const auto& attr = output_attrs[0];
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

                    x1 = std::clamp((x1 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w)) + offset_x;
                    y1 = std::clamp((y1 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h)) + offset_y;
                    x2 = std::clamp((x2 - lb.dw) / lb.r, 0.0f, static_cast<float>(orig_w)) + offset_x;
                    y2 = std::clamp((y2 - lb.dh) / lb.r, 0.0f, static_cast<float>(orig_h)) + offset_y;

                    std::string cname = "person";
                    auto nit = class_names.find(max_cls);
                    if (nit != class_names.end()) {
                        cname = nit->second;
                    }

                    candidates.push_back({Box{x1, y1, x2, y2}, max_score, max_cls, cname});
                }
            }
        }

        return candidates;
    }

    std::vector<Detection> infer_single_image(
        rknn_context ctx,
        const std::map<int, std::string>& class_names,
        const cv::Mat& img_bgr,
        float conf_thresh,
        float iou_thresh,
        float offset_x,
        float offset_y
    ) const {
        int orig_w = img_bgr.cols;
        int orig_h = img_bgr.rows;

        cv::Mat padded;
        LetterboxInfo lb = letterbox(img_bgr, padded, cv::Size(model_w, model_h));

        cv::Mat rgb;
        cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

        rknn_input input;
        std::memset(&input, 0, sizeof(input));
        input.index = 0;
        input.type = RKNN_TENSOR_UINT8;
        input.size = model_w * model_h * model_c;
        input.fmt = RKNN_TENSOR_NHWC;
        input.buf = rgb.data;

        int ret = rknn_inputs_set(ctx, 1, &input);
        if (ret < 0) {
            std::cerr << "[Error] rknn_inputs_set failed: " << ret << "\n";
            return {};
        }

        ret = rknn_run(ctx, nullptr);
        if (ret < 0) {
            std::cerr << "[Error] rknn_run failed: " << ret << "\n";
            return {};
        }

        std::vector<rknn_output> outputs(io_num.n_output);
        std::memset(outputs.data(), 0, sizeof(rknn_output) * outputs.size());
        for (uint32_t i = 0; i < io_num.n_output; ++i) {
            outputs[i].index = i;
            outputs[i].want_float = 1;
        }

        ret = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
        if (ret < 0) {
            std::cerr << "[Error] rknn_outputs_get failed: " << ret << "\n";
            return {};
        }

        std::vector<Detection> candidates = decode_outputs(
            outputs,
            class_names,
            conf_thresh,
            lb,
            orig_w,
            orig_h,
            offset_x,
            offset_y
        );

        rknn_outputs_release(ctx, io_num.n_output, outputs.data());

        return apply_nms(candidates, iou_thresh);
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

    rknn_context main_ctx = 0;
    int ret = rknn_init(&main_ctx, buffer.data(), static_cast<uint32_t>(size), 0, nullptr);
    if (ret < 0) {
        std::cerr << "[Error] rknn_init failed with error code: " << ret << "\n";
        std::cerr << "[Note] If running on x86_64 PC, ensure connected board with rknn_server is active via ADB,\n"
                  << "       or run with --backend opencv for local ONNX inference.\n";
        return false;
    }

    // Determine target number of worker cores and masks
    int target_cores = 1;
    if (npu_core_ == 2) {
        target_cores = 2;
    } else if (npu_core_ == 3 || npu_core_ >= 7 || npu_core_ == 0xffff || npu_core_ == 0) {
        target_cores = 3;
    }

    // Set primary context (Core 0)
    rknn_core_mask mask0 = (target_cores > 1) ? RKNN_NPU_CORE_0 :
                           (npu_core_ == 0 ? RKNN_NPU_CORE_AUTO : RKNN_NPU_CORE_0);
    rknn_set_core_mask(main_ctx, mask0);
    pimpl_->contexts.push_back({main_ctx, mask0, 0});

#if defined(__aarch64__)
    // Duplicate lightweight contexts sharing weight memory for true multi-core parallel execution on RK3588
    for (int i = 1; i < target_cores; ++i) {
        rknn_context dup_ctx = 0;
        int dup_ret = rknn_dup_context(&main_ctx, &dup_ctx);
        if (dup_ret == RKNN_SUCC && dup_ctx != 0) {
            rknn_core_mask mask_i = (i == 1) ? RKNN_NPU_CORE_1 : RKNN_NPU_CORE_2;
            rknn_set_core_mask(dup_ctx, mask_i);
            pimpl_->contexts.push_back({dup_ctx, mask_i, i});
        } else {
            std::cerr << "[Warning] Failed to duplicate RKNN context " << i
                      << " (ret=" << dup_ret << "), will run with "
                      << pimpl_->contexts.size() << " context(s)\n";
            break;
        }
    }
#endif

    ret = rknn_query(main_ctx, RKNN_QUERY_IN_OUT_NUM, &(pimpl_->io_num), sizeof(pimpl_->io_num));
    if (ret != RKNN_SUCC) {
        std::cerr << "[Error] rknn_query RKNN_QUERY_IN_OUT_NUM failed: " << ret << "\n";
        return false;
    }

    pimpl_->input_attrs.resize(pimpl_->io_num.n_input);
    for (uint32_t i = 0; i < pimpl_->io_num.n_input; ++i) {
        pimpl_->input_attrs[i].index = i;
        rknn_query(main_ctx, RKNN_QUERY_INPUT_ATTR, &(pimpl_->input_attrs[i]), sizeof(rknn_tensor_attr));
    }

    pimpl_->output_attrs.resize(pimpl_->io_num.n_output);
    for (uint32_t i = 0; i < pimpl_->io_num.n_output; ++i) {
        pimpl_->output_attrs[i].index = i;
        rknn_query(main_ctx, RKNN_QUERY_OUTPUT_ATTR, &(pimpl_->output_attrs[i]), sizeof(rknn_tensor_attr));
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
    std::cout << "[Info] RKNN Engine Multi-Core Pipeline ready with " << pimpl_->contexts.size()
              << " dedicated worker context(s) [";
    for (size_t i = 0; i < pimpl_->contexts.size(); ++i) {
        std::cout << "Core " << pimpl_->contexts[i].core_id
                  << (i + 1 < pimpl_->contexts.size() ? ", " : "");
    }
    std::cout << "]\n";

    return true;
}

DetectionResult RknnEngine::predict_image(
    const cv::Mat& img_bgr,
    float conf_thresh,
    float iou_thresh
) {
    if (!pimpl_->is_loaded || pimpl_->contexts.empty() || pimpl_->contexts[0].ctx == 0) {
        std::cerr << "[Error] RknnEngine: model not loaded!\n";
        return {{}, 0.0};
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<Detection> dets = pimpl_->infer_single_image(
        pimpl_->contexts[0].ctx,
        class_names_,
        img_bgr,
        conf_thresh,
        iou_thresh,
        0.0f,
        0.0f
    );
    auto t1 = std::chrono::high_resolution_clock::now();
    double infer_time = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {std::move(dets), infer_time};
}

DetectionResult RknnEngine::predict_image_patched(
    const cv::Mat& img_bgr,
    float conf_thresh,
    float iou_thresh,
    int patch_w,
    int patch_h,
    int overlap_w,
    int overlap_h
) {
    if (!pimpl_->is_loaded || pimpl_->contexts.empty() || pimpl_->contexts[0].ctx == 0) {
        std::cerr << "[Error] RknnEngine: model not loaded!\n";
        return {{}, 0.0};
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    int h_img = img_bgr.rows;
    int w_img = img_bgr.cols;

    int crop_w = patch_w;
    int crop_h = patch_h;

    int y_stride = std::max(crop_h - overlap_h, 1);
    int x_stride = std::max(crop_w - overlap_w, 1);

    int y_steps = std::max(h_img - crop_h + y_stride - 1, 0) / y_stride + 1;
    int x_steps = std::max(w_img - crop_w + x_stride - 1, 0) / x_stride + 1;

    struct PatchTask {
        int x1, y1, cw, ch;
    };
    std::vector<PatchTask> tasks;
    tasks.reserve(y_steps * x_steps);

    for (int y_idx = 0; y_idx < y_steps; ++y_idx) {
        for (int x_idx = 0; x_idx < x_steps; ++x_idx) {
            int y1 = y_idx * y_stride;
            int x1 = x_idx * x_stride;
            int y2 = std::min(y1 + crop_h - 1, h_img - 1);
            int x2 = std::min(x1 + crop_w - 1, w_img - 1);
            y1 = std::max(y2 - crop_h + 1, 0);
            x1 = std::max(x2 - crop_w + 1, 0);

            int cw = x2 - x1 + 1;
            int ch = y2 - y1 + 1;
            tasks.push_back({x1, y1, cw, ch});
        }
    }

    int num_contexts = static_cast<int>(pimpl_->contexts.size());
    int num_workers = std::max(1, std::min(num_contexts, static_cast<int>(tasks.size())));

    std::vector<std::vector<Detection>> task_results(tasks.size());
    std::atomic<size_t> task_cursor{0};

    auto worker_fn = [&](int worker_id) {
        rknn_context ctx = pimpl_->contexts[worker_id].ctx;
        while (true) {
            size_t idx = task_cursor.fetch_add(1);
            if (idx >= tasks.size()) {
                break;
            }
            const auto& t = tasks[idx];
            cv::Rect rect(t.x1, t.y1, t.cw, t.ch);
            cv::Mat crop = img_bgr(rect);
            task_results[idx] = pimpl_->infer_single_image(
                ctx,
                class_names_,
                crop,
                conf_thresh,
                iou_thresh,
                static_cast<float>(t.x1),
                static_cast<float>(t.y1)
            );
        }
    };

    if (num_workers == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(num_workers);
        for (int w = 0; w < num_workers; ++w) {
            workers.emplace_back(worker_fn, w);
        }
        for (auto& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    // Merge detections across all patches
    std::vector<Detection> all_detections;
    for (auto& res : task_results) {
        all_detections.insert(all_detections.end(), res.begin(), res.end());
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double infer_time = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (all_detections.empty()) {
        return {{}, infer_time};
    }

    // Per-class global cross-patch NMS suppression
    std::vector<Detection> merged_detections = apply_nms(all_detections, iou_thresh);
    return {std::move(merged_detections), infer_time};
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

DetectionResult RknnEngine::predict_image_patched(const cv::Mat&, float, float, int, int, int, int) {
    return {{}, 0.0};
}

#endif

}  // namespace blueseal
