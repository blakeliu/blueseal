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
    PKG_NAME="deploy_rk3588"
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

echo "=========================================================="
echo " Running BlueSeal YOLO Patched Inference on RK3588 NPU"
echo "=========================================================="

# 1. RKNN NPU Backend (INT8 Quantized Model)
if [ -f "model/rknn/yolo26s_airesq_rk3588_i8.rknn" ]; then
    echo "--> Running with RKNN NPU Backend..."
    ./bin/blueseal_detect \
        --backend rknn \
        --weights model/rknn/yolo26s_airesq_rk3588_i8.rknn \
        --source data/images/AA011900_1.png \
        --data data/data.yaml \
        --patch \
        --patch_shape 640 640 \
        --patch_overlap 64 64 \
        --save_dir runs/rknn_patched \
        --save_txt
    echo "[Success] RKNN NPU Patched Inference finished! Output saved to runs/rknn_patched"
fi

# 2. OpenCV CPU Backend (ONNX Model fallback)
if [ -f "model/onnx/yolo26s_airesq.onnx" ]; then
    echo ""
    echo "--> Running with OpenCV CPU Fallback..."
    ./bin/blueseal_detect \
        --backend opencv \
        --weights model/onnx/yolo26s_airesq.onnx \
        --source data/images/AA011900_1.png \
        --data data/data.yaml \
        --patch \
        --save_dir runs/opencv_patched \
        --save_txt
    echo "[Success] OpenCV CPU Patched Inference finished! Output saved to runs/opencv_patched"
fi
EOF
    chmod +x "${PKG_DIR}/run_demo.sh"

    tar -czf "${BUILD_DIR}/${PKG_NAME}.tar.gz" -C "${BUILD_DIR}" "${PKG_NAME}"
    echo "[Success] Standalone package created: ${BUILD_DIR}/${PKG_NAME}.tar.gz"
    echo "To deploy to board:"
    echo "  scp ${BUILD_DIR}/${PKG_NAME}.tar.gz orangepi@<board-ip>:~/"
    echo "  ssh orangepi@<board-ip> 'tar -xzf ${PKG_NAME}.tar.gz && cd ${PKG_NAME} && ./run_demo.sh'"
fi
