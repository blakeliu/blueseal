#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

BUILD_DIR="build_aarch64"
TOOLCHAIN="cmake/toolchain_aarch64.cmake"

echo "=========================================================="
echo " Building BlueSeal Detector C++17 for AArch64 (RK3588)"
echo " Toolchain: ${TOOLCHAIN}"
echo " Build Dir:  ${BUILD_DIR}"
echo "=========================================================="

if ! command -v aarch64-linux-gnu-g++ &> /dev/null; then
    echo "[Error] aarch64-linux-gnu-g++ not found! Install via: sudo apt-get install g++-aarch64-linux-gnu"
    exit 1
fi

cmake -B "${BUILD_DIR}" -S . \
    -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_RKNN=ON

cmake --build "${BUILD_DIR}" -j"$(nproc)"

# Create predict_demo alias symlink
ln -sf blueseal_detect "${BUILD_DIR}/predict_demo"

echo ""
echo "[Success] Build complete: ${BUILD_DIR}/blueseal_detect"
file "${BUILD_DIR}/blueseal_detect"

if [[ "$1" == "--package" || "$2" == "--package" ]]; then
    PKG_NAME="deploy_rk3588_yolo26"
    PKG_DIR="${BUILD_DIR}/${PKG_NAME}"
    echo ""
    echo "--> Packaging standalone deployment bundle to ${PKG_DIR}..."
    rm -rf "${PKG_DIR}"
    mkdir -p "${PKG_DIR}/bin" "${PKG_DIR}/lib" "${PKG_DIR}/model/rknn" "${PKG_DIR}/model/onnx" "${PKG_DIR}/data/images"

    # Binaries and shared libraries
    cp "${BUILD_DIR}/blueseal_detect" "${PKG_DIR}/bin/"
    cp 3rdparty/rknpu2/lib/aarch64/librknnrt.so "${PKG_DIR}/lib/"
    cp -r 3rdparty/opencv/aarch64/lib/libopencv_*.so* "${PKG_DIR}/lib/"

    # Models
    cp model/rknn/*.rknn "${PKG_DIR}/model/rknn/" 2>/dev/null || true
    cp model/onnx/*.onnx "${PKG_DIR}/model/onnx/" 2>/dev/null || true

    # Test data
    if [ -f "data/AIResQ/images/AA011900_1.png" ]; then
        cp data/AIResQ/images/AA011900_1.png "${PKG_DIR}/data/images/"
    fi
    if [ -f "data/AIResQ_crop/data.yaml" ]; then
        cp data/AIResQ_crop/data.yaml "${PKG_DIR}/data/"
    fi

    # Runtime script on RK3588 / OrangePi board
    cat << 'EOF' > "${PKG_DIR}/run_demo.sh"
#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="${DIR}/lib:${LD_LIBRARY_PATH}"
cd "${DIR}"

# 模式选择：i8（默认，极速量化版）、fp16（非量化浮点无损版）、all（两者均测试对比）、cpu（ONNX CPU 回退）
MODE="${1:-i8}"

print_usage() {
    echo "用法: $0 [i8 | fp16 | all | cpu]"
    echo ""
    echo "模式说明:"
    echo "  i8   : [默认] RKNN INT8 量化推理（推理极速，延迟最低，适合高帧率实时在线巡检）"
    echo "  fp16 : RKNN FP16 非量化推理（无损浮点精度，适合对微弱/微小目标缺陷敏感的高精度场景）"
    echo "  all  : 依次运行 INT8、FP16 及 CPU Fallback，方便进行延时与检出精度全面横向评测"
    echo "  cpu  : OpenCV DNN CPU 端推理（使用 ONNX 模型作为基准回退测试）"
}

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
    print_usage
    exit 0
fi

echo "=========================================================="
echo " Running BlueSeal YOLO Patched Inference on RK3588 NPU"
echo " 目标模式: [${MODE}] (可选: i8 | fp16 | all | cpu)"
echo "=========================================================="

run_i8() {
    local MODEL="model/rknn/yolo26s_airesq_rk3588_i8.rknn"
    if [ ! -f "$MODEL" ]; then
        MODEL="model/rknn/yolo26s_airesq_rk3588s_i8.rknn"
    fi
    if [ -f "$MODEL" ]; then
        echo ""
        echo "--> [1] 运行 RKNN NPU INT8 量化版推理 (${MODEL})..."
        ./bin/blueseal_detect \
            --backend rknn \
            --weights "$MODEL" \
            --source data/images/AA011900_1.png \
            --data data/data.yaml \
            --patch \
            --patch_shape 640 640 \
            --patch_overlap 64 64 \
            --save_dir runs/rknn_i8_patched \
            --save_txt
        echo "[Success] INT8 切片推理完成！结果已存至 runs/rknn_i8_patched"
    else
        echo "[Warning] 未找到 INT8 模型: $MODEL"
    fi
}

run_fp16() {
    local MODEL="model/rknn/yolo26s_airesq_rk3588_fp16.rknn"
    if [ ! -f "$MODEL" ]; then
        MODEL="model/rknn/yolo26s_airesq_rk3588s_fp16.rknn"
    fi
    if [ -f "$MODEL" ]; then
        echo ""
        echo "--> [2] 运行 RKNN NPU FP16 非量化版推理 (${MODEL})..."
        ./bin/blueseal_detect \
            --backend rknn \
            --weights "$MODEL" \
            --source data/images/AA011900_1.png \
            --data data/data.yaml \
            --patch \
            --patch_shape 640 640 \
            --patch_overlap 64 64 \
            --save_dir runs/rknn_fp16_patched \
            --save_txt
        echo "[Success] FP16 切片推理完成！结果已存至 runs/rknn_fp16_patched"
    else
        echo "[Warning] 未找到 FP16 模型: $MODEL"
    fi
}

run_cpu() {
    if [ -f "model/onnx/yolo26s_airesq.onnx" ]; then
        echo ""
        echo "--> [3] 运行 OpenCV CPU 回退验证 (model/onnx/yolo26s_airesq.onnx)..."
        ./bin/blueseal_detect \
            --backend opencv \
            --weights model/onnx/yolo26s_airesq.onnx \
            --source data/images/AA011900_1.png \
            --data data/data.yaml \
            --patch \
            --save_dir runs/opencv_patched \
            --save_txt
        echo "[Success] CPU 切片推理完成！结果已存至 runs/opencv_patched"
    else
        echo "[Warning] 未找到 ONNX 模型: model/onnx/yolo26s_airesq.onnx"
    fi
}

case "$MODE" in
    i8)
        run_i8
        ;;
    fp16)
        run_fp16
        ;;
    all)
        run_i8
        run_fp16
        run_cpu
        ;;
    cpu)
        run_cpu
        ;;
    *)
        echo "[Error] 未知模式: $MODE"
        print_usage
        exit 1
        ;;
esac
EOF
    chmod +x "${PKG_DIR}/run_demo.sh"

    tar -czf "${BUILD_DIR}/${PKG_NAME}.tar.gz" -C "${BUILD_DIR}" "${PKG_NAME}"
    echo "[Success] Standalone package created: ${BUILD_DIR}/${PKG_NAME}.tar.gz"
    echo "To deploy to board:"
    echo "  scp ${BUILD_DIR}/${PKG_NAME}.tar.gz orangepi@<board-ip>:~/"
    echo "  ssh orangepi@<board-ip> 'tar -xzf ${PKG_NAME}.tar.gz && cd ${PKG_NAME} && ./run_demo.sh'"
fi
