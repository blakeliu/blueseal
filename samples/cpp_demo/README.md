# BlueSeal Modern C++17 SDK 集成示例 (Sample)

本示例展示第三方 C++ 应用程序如何集成并调用 BlueSeal 动态库（`libblueseal.so`）。

---

## 1. 核心特性
- **纯粹的 Modern C++17**：使用标准 STL 容器与 `cv::Mat`，零手动 `free` / `malloc`，由 RAII 保证内存安全。
- **高分辨率切片滑窗**：仅需在 [InferOptions](file:///home/tf/PycharmProjects/munitions/blueseal/src/cpp/include/blueseal/types.hpp) 中设置 `enable_patch = true` 即可无缝处理 2048x1536+ 超大分辨率图像。
- **Pimpl 隔离**：第三方工程无需包含 RKNN SDK 底层头文件或感知具体的底层硬件驱动。

---

## 2. 编译方法

### 方式 A：独立编译（通过 CMake）
```bash
cd samples/cpp_demo
mkdir -p build && cd build
cmake ..
cmake --build . -j4
```

### 方式 B：若 SDK 已安装到系统或自定义前缀
```bash
cd samples/cpp_demo
mkdir -p build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/blueseal_sdk ..
cmake --build . -j4
```

---

## 3. 运行测试

```bash
# 语法: ./blueseal_sample_cpp [model_path] [image_path] [data_yaml]

# x86_64 CPU 测试 (ONNX 模型):
./build/blueseal_sample_cpp \
    ../../model/onnx/yolo26s_airesq.onnx \
    ../../data/AIResQ/images/AA011900_1.png \
    ../../data/AIResQ_crop/data.yaml

# RK3588 开发板测试 (RKNN 模型):
./build/blueseal_sample_cpp \
    ../../model/rknn/yolo26s_airesq_rk3588_i8.rknn \
    ../../data/AIResQ/images/AA011900_1.png \
    ../../data/AIResQ_crop/data.yaml
```

运行完成后，检出目标坐标与置信度将打印至终端，标注结果将保存为 `sample_output.png`。
