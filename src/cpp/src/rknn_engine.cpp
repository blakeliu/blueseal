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
#include <limits>
#include <stdexcept>
#include <exception>
#include <cstdint>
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

struct RknnOutputGuard {
    rknn_context ctx;
    std::uint32_t count;
    rknn_output* outputs;
    bool active{true};

    void release() noexcept {
        if (active) {
            rknn_outputs_release(ctx, count, outputs);
            active = false;
        }
    }

    ~RknnOutputGuard() { release(); }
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
        if (outputs.size() != io_num.n_output) {
            return candidates;
        }
        for (const auto& output : outputs) {
            if (!output.buf || output.size < sizeof(float) || output.size % sizeof(float) != 0) {
                return candidates;
            }
        }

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

                if (anchors <= 0 || num_classes <= 0) {
                    return candidates;
                }
                const std::uint64_t box_elements = static_cast<std::uint64_t>(anchors) * 4;
                const std::uint64_t score_elements = static_cast<std::uint64_t>(anchors) * num_classes;
                if (box_elements * sizeof(float) > outputs[box_idx].size ||
                    score_elements * sizeof(float) > outputs[score_idx].size) {
                    return candidates;
                }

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
            if (num_classes <= 0 || dim_a <= 0) {
                return candidates;
            }
            const std::uint64_t required_elements = static_cast<std::uint64_t>(dim_c) * dim_a;
            if (required_elements * sizeof(float) > outputs[0].size) {
                return candidates;
            }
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

        const size_t input_bytes = rgb.total() * rgb.elemSize();
        if (!rgb.isContinuous() || input_bytes > std::numeric_limits<std::uint32_t>::max() ||
            model_c != 3 || rgb.cols != model_w || rgb.rows != model_h) {
            std::cerr << "[Error] RKNN input buffer does not match the model input shape.\n";
            return {};
        }

        rknn_input input;
        std::memset(&input, 0, sizeof(input));
        input.index = 0;
        input.type = RKNN_TENSOR_UINT8;
        input.size = static_cast<std::uint32_t>(input_bytes);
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

        RknnOutputGuard output_guard{ctx, io_num.n_output, outputs.data()};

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

        output_guard.release();

        return apply_nms(candidates, iou_thresh);
    }
};

RknnEngine::RknnEngine(std::map<int, std::string> class_names, int imgsz, int npu_core)
    : BaseInferenceEngine(std::move(class_names), imgsz),
      pimpl_(std::make_unique<Impl>()),
      npu_core_(npu_core) {}

RknnEngine::~RknnEngine() = default;

bool RknnEngine::load(const std::string& model_path) {
    auto candidate = std::make_unique<Impl>();
    candidate->contexts.reserve(3);
    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[Error] Cannot open RKNN model file: " << model_path << "\n";
        return false;
    }

    const std::streamoff file_size = file.tellg();
    if (file_size <= 0 || static_cast<std::uintmax_t>(file_size) > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "[Error] RKNN model file has an invalid or unsupported size: " << model_path << "\n";
        return false;
    }
    const std::streamsize size = static_cast<std::streamsize>(file_size);
    file.seekg(0, std::ios::beg);

    std::vector<char> buffer(static_cast<size_t>(size));
    if (!file.read(buffer.data(), size)) {
        std::cerr << "[Error] Failed to read RKNN model buffer from: " << model_path << "\n";
        return false;
    }

    rknn_context main_ctx = 0;
    int ret = rknn_init(&main_ctx, buffer.data(), static_cast<std::uint32_t>(size), 0, nullptr);
    if (ret < 0) {
        if (main_ctx != 0) {
            rknn_destroy(main_ctx);
        }
        std::cerr << "[Error] rknn_init failed with error code: " << ret << "\n";
        std::cerr << "[Note] If running on x86_64 PC, ensure connected board with rknn_server is active via ADB,\n"
                  << "       or run with --backend opencv for local ONNX inference.\n";
        return false;
    }
    candidate->contexts.push_back({main_ctx, RKNN_NPU_CORE_AUTO, 0});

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
    ret = rknn_set_core_mask(main_ctx, mask0);
    if (ret != RKNN_SUCC) {
        std::cerr << "[Error] rknn_set_core_mask failed with error code: " << ret << "\n";
        return false;
    }
    candidate->contexts[0] = {main_ctx, mask0, 0};

#if defined(__aarch64__)
    // Duplicate lightweight contexts sharing weight memory for true multi-core parallel execution on RK3588
    for (int i = 1; i < target_cores; ++i) {
        rknn_context dup_ctx = 0;
        int dup_ret = rknn_dup_context(&main_ctx, &dup_ctx);
        if (dup_ret == RKNN_SUCC && dup_ctx != 0) {
            rknn_core_mask mask_i = (i == 1) ? RKNN_NPU_CORE_1 : RKNN_NPU_CORE_2;
            const int mask_ret = rknn_set_core_mask(dup_ctx, mask_i);
            if (mask_ret == RKNN_SUCC) {
                candidate->contexts.push_back({dup_ctx, mask_i, i});
            } else {
                rknn_destroy(dup_ctx);
                std::cerr << "[Warning] Failed to set core mask for duplicated context " << i
                          << " (ret=" << mask_ret << ")\n";
                break;
            }
        } else {
            if (dup_ctx != 0) {
                rknn_destroy(dup_ctx);
            }
            std::cerr << "[Warning] Failed to duplicate RKNN context " << i
                      << " (ret=" << dup_ret << "), will run with "
                      << candidate->contexts.size() << " context(s)\n";
            break;
        }
    }
#endif

    ret = rknn_query(main_ctx, RKNN_QUERY_IN_OUT_NUM, &(candidate->io_num), sizeof(candidate->io_num));
    if (ret != RKNN_SUCC) {
        std::cerr << "[Error] rknn_query RKNN_QUERY_IN_OUT_NUM failed: " << ret << "\n";
        return false;
    }

    if (candidate->io_num.n_input != 1 ||
        (candidate->io_num.n_output != 1 && candidate->io_num.n_output != 2)) {
        std::cerr << "[Error] Unsupported RKNN model I/O count.\n";
        return false;
    }

    candidate->input_attrs.resize(candidate->io_num.n_input);
    for (uint32_t i = 0; i < candidate->io_num.n_input; ++i) {
        candidate->input_attrs[i].index = i;
        ret = rknn_query(main_ctx, RKNN_QUERY_INPUT_ATTR, &(candidate->input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "[Error] rknn_query RKNN_QUERY_INPUT_ATTR failed: " << ret << "\n";
            return false;
        }
    }

    candidate->output_attrs.resize(candidate->io_num.n_output);
    for (uint32_t i = 0; i < candidate->io_num.n_output; ++i) {
        candidate->output_attrs[i].index = i;
        ret = rknn_query(main_ctx, RKNN_QUERY_OUTPUT_ATTR, &(candidate->output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "[Error] rknn_query RKNN_QUERY_OUTPUT_ATTR failed: " << ret << "\n";
            return false;
        }
        const auto& attr = candidate->output_attrs[i];
        if (attr.n_dims != 3 || attr.dims[0] != 1 || attr.dims[1] == 0 || attr.dims[2] == 0 ||
            static_cast<std::uint64_t>(attr.dims[1]) * attr.dims[2] > attr.n_elems) {
            std::cerr << "[Error] Unsupported RKNN output tensor shape.\n";
            return false;
        }
    }

    const auto& input_attr = candidate->input_attrs[0];
    if (input_attr.n_dims != 4 || input_attr.dims[0] != 1) {
        std::cerr << "[Error] Unsupported RKNN input tensor rank or batch size.\n";
        return false;
    }
    for (uint32_t i = 1; i < 4; ++i) {
        if (input_attr.dims[i] == 0 || input_attr.dims[i] > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
            std::cerr << "[Error] RKNN input tensor dimension is outside supported bounds.\n";
            return false;
        }
    }
    if (input_attr.fmt == RKNN_TENSOR_NCHW) {
        candidate->model_c = static_cast<int>(input_attr.dims[1]);
        candidate->model_h = static_cast<int>(input_attr.dims[2]);
        candidate->model_w = static_cast<int>(input_attr.dims[3]);
    } else if (input_attr.fmt == RKNN_TENSOR_NHWC) {
        candidate->model_h = static_cast<int>(input_attr.dims[1]);
        candidate->model_w = static_cast<int>(input_attr.dims[2]);
        candidate->model_c = static_cast<int>(input_attr.dims[3]);
    } else {
        std::cerr << "[Error] Unsupported RKNN input tensor format.\n";
        return false;
    }

    if (candidate->model_w <= 0 || candidate->model_h <= 0 || candidate->model_c != 3 ||
        static_cast<std::uint64_t>(candidate->model_w) * candidate->model_h * candidate->model_c >
            std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "[Error] RKNN model must have positive dimensions and a 3-channel input.\n";
        return false;
    }

    candidate->is_loaded = true;
    const size_t num_contexts = candidate->contexts.size();
    const int model_w = candidate->model_w;
    const int model_h = candidate->model_h;
    const int model_c = candidate->model_c;
    pimpl_ = std::move(candidate);
    model_path_ = model_path;
    imgsz_ = model_w;

    std::cout << "[Info] RKNN Model Loaded successfully: " << model_path
              << " (" << model_w << "x" << model_h << "x" << model_c
              << ", outputs=" << pimpl_->io_num.n_output << ")\n";
    std::cout << "[Info] RKNN Engine Multi-Core Pipeline ready with " << num_contexts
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

    if (img_bgr.empty() || patch_w <= 0 || patch_h <= 0 ||
        overlap_w < 0 || overlap_h < 0 || overlap_w >= patch_w || overlap_h >= patch_h) {
        throw std::invalid_argument("patched inference requires a non-empty image, positive patch size, and valid overlap");
    }

    auto t0 = std::chrono::high_resolution_clock::now();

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

    struct PatchTask {
        int x1, y1, cw, ch;
    };
    std::vector<PatchTask> tasks;
    const size_t y_count = static_cast<size_t>(y_steps);
    const size_t x_count = static_cast<size_t>(x_steps);
    if (x_count > tasks.max_size() / y_count) {
        throw std::length_error("patched inference requires too many patch tasks");
    }
    tasks.reserve(y_count * x_count);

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
            tasks.push_back({x1, y1, cw, ch});
        }
    }

    const size_t worker_count = std::max<size_t>(
        1,
        std::min(pimpl_->contexts.size(), tasks.size())
    );
    const int num_workers = static_cast<int>(worker_count);

    std::vector<std::vector<Detection>> task_results(tasks.size());
    std::atomic<size_t> task_cursor{0};
    std::atomic<bool> stop_workers{false};

    auto worker_body = [&](int worker_id) {
        rknn_context ctx = pimpl_->contexts[worker_id].ctx;
        while (true) {
            if (stop_workers.load()) {
                break;
            }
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
        worker_body(0);
    } else {
        std::vector<std::exception_ptr> worker_errors(static_cast<size_t>(num_workers));
        std::vector<std::thread> workers;
        workers.reserve(num_workers);
        struct ThreadJoiner {
            std::vector<std::thread>& threads;
            ~ThreadJoiner() {
                for (auto& thread : threads) {
                    if (thread.joinable()) thread.join();
                }
            }
        } joiner{workers};

        for (int w = 0; w < num_workers; ++w) {
            workers.emplace_back([&, w] {
                try {
                    worker_body(w);
                } catch (...) {
                    worker_errors[static_cast<size_t>(w)] = std::current_exception();
                    stop_workers.store(true);
                }
            });
        }
        for (auto& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        for (const auto& error : worker_errors) {
            if (error) std::rethrow_exception(error);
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
