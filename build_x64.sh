#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

BUILD_DIR="build"

echo "=========================================================="
echo " Building BlueSeal Detector C++17 for x86_64 (Linux PC)"
echo " Build Dir:  ${BUILD_DIR}"
echo "=========================================================="

CMAKE_EXTRA_ARGS=()

# Prefer modern C++ compiler (g++ >= 11)
if [ -x "/home/tf/miniconda3/envs/mesh_cpp_env/bin/g++" ]; then
    echo "[Info] Using modern g++ from /home/tf/miniconda3/envs/mesh_cpp_env/bin/g++"
    CMAKE_EXTRA_ARGS+=("-DCMAKE_CXX_COMPILER=/home/tf/miniconda3/envs/mesh_cpp_env/bin/g++")
fi

# Prefer modern OpenCV
if [ -n "${OpenCV_DIR}" ]; then
    echo "[Info] Using user-specified OpenCV_DIR: ${OpenCV_DIR}"
    CMAKE_EXTRA_ARGS+=("-DOpenCV_DIR=${OpenCV_DIR}")
elif [ -d "/home/tf/miniconda3/envs/mesh_cpp_env/lib/cmake/opencv4" ]; then
    echo "[Info] Using OpenCV 4.12 from /home/tf/miniconda3/envs/mesh_cpp_env"
    CMAKE_EXTRA_ARGS+=("-DOpenCV_DIR=/home/tf/miniconda3/envs/mesh_cpp_env/lib/cmake/opencv4")
fi

cmake -B "${BUILD_DIR}" -S . -DCMAKE_BUILD_TYPE=Release "${CMAKE_EXTRA_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"

# Create predict_demo alias symlink
ln -sf blueseal_detect "${BUILD_DIR}/predict_demo"

echo ""
echo "[Success] Build complete:"
echo "  - Dynamic Library: ${BUILD_DIR}/libblueseal.so"
echo "  - CLI Executable : ${BUILD_DIR}/blueseal_detect"
file "${BUILD_DIR}/blueseal_detect"
file "${BUILD_DIR}/libblueseal.so"

if [[ "$1" == "--no-test" ]]; then
    exit 0
fi

echo ""
echo "=========================================================="
echo " Running Local x64 Validation Test (Patched Inference)..."
echo "=========================================================="

TEST_IMG="data/AIResQ/images/AA011900_1.png"
TEST_WEIGHTS="model/onnx/yolo26s_airesq.onnx"
OUTPUT_DIR="runs/det/predict_cpp_x64"

if [ -f "${TEST_IMG}" ] && [ -f "${TEST_WEIGHTS}" ]; then
    "./${BUILD_DIR}/blueseal_detect" \
        --backend opencv \
        --weights "${TEST_WEIGHTS}" \
        --source "${TEST_IMG}" \
        --data data/AIResQ_crop/data.yaml \
        --patch \
        --patch_shape 640 640 \
        --patch_overlap 64 64 \
        --save_dir "${OUTPUT_DIR}" \
        --save_txt

    echo ""
    echo "[Success] Local x64 Patched Demo execution completed!"
    echo "  - Output Visual: ${OUTPUT_DIR}/AA011900_1.png"
    echo "  - Output Labels: ${OUTPUT_DIR}/labels/AA011900_1.txt"
    echo "  - Output JSON  : ${OUTPUT_DIR}/predictions.json"
else
    echo "[Notice] Sample image or weights not found for auto-test, skipping execution."
fi
