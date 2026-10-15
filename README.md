# BlueSeal: 高分辨率目标检测与 RKNN 边缘端部署套件

BlueSeal 是专为高分辨率大图、微小密集目标检测场景设计的高性能计算机视觉套件。基于前沿的 **YOLO26** 架构，针对无人机搜救与空中巡检场景（**AIResQ** 高分辨率数据集），提供从**大图切片生成 (Crop Dataset)、模型微调训练、独立精度评估、原图 Patch 滑窗推理 (`patched-yolo-infer`)、ONNX 优化瘦身、Rockchip RKNN-Toolkit2 边缘 NPU 模型量化转换 (RK3588 INT8)** 到 **高性能 C++17 跨平台推理引擎（OpenCV DNN / RKNN 双后端，支持 x86_64 本地与 AArch64 边缘板端）** 的工业级全流程解决方案。

---

## 目录
- [1. 数据集定义与切片规范 (AIResQ)](#1-数据集定义与切片规范-airesq)
- [2. 软件环境配置与代码规范](#2-软件环境配置与代码规范)
  - [2.1 环境要求与依赖](#21-环境要求与依赖)
  - [2.2 一键环境安装与同步](#22-一键环境安装与同步)
  - [2.3 代码风格检查与格式化 (Ruff)](#23-代码风格检查与格式化-ruff)
- [3. 快速上手端到端全流程 (Quick Start - Python)](#3-快速上手端到端全流程-quick-start---python)
  - [3.1 生成切片训练数据集 (Crop Dataset)](#31-生成切片训练数据集-crop-dataset)
  - [3.2 YOLO26 模型微调训练 (Training)](#32-yolo26-模型微调训练-training)
  - [3.3 验证集精度独立评估 (Evaluation)](#33-验证集精度独立评估-evaluation)
  - [3.4 原图大分辨率 Patch 滑窗推理 (`patched_yolo_infer`)](#34-原图大分辨率-patch-滑窗推理-patched_yolo_infer)
  - [3.5 导出 ONNX 优化计算图 (ONNX Export)](#35-导出-onnx-优化计算图-onnx-export)
  - [3.6 转换为 RKNN NPU 部署模型 (RKNN Conversion)](#36-转换为-rknn-npu-部署模型-rknn-conversion)
- [4. 高性能 C++17 边缘推理与部署引擎 (`src/cpp`)](#4-高性能-c17-边缘推理与部署引擎-srccpp)
  - [4.1 架构设计与双后端实现 (OpenCV DNN & RKNN)](#41-架构设计与双后端实现-opencv-dnn--rknn)
  - [4.2 C++ 原生实现 `patched-yolo-infer` 滑窗切片预测与跨切片融合](#42-c-原生实现-patched-yolo-infer-滑窗切片预测与跨切片融合)
  - [4.3 本地 PC (x86_64) 一键编译与测试 (`build_x64.sh`)](#43-本地-pc-x86_64-一键编译与测试-build_x64sh)
  - [4.4 开发板 (AArch64 / RK3588) 交叉编译与独立打包 (`build_aarch64.sh`)](#44-开发板-aarch64--rk3588-交叉编译与独立打包-build_aarch64sh)
  - [4.5 Python 与 C++17 精度对齐验证 (Verification)](#45-python-与-c17-精度对齐验证-verification)
  - [4.6 动态链接库与第三方 Modern C++17 SDK (`libblueseal.so`)](#46-动态链接库与第三方-modern-c17-sdk-libbluesealso)
- [5. 统一命令行入口 (Unified CLI)](#5-统一命令行入口-unified-cli)
- [6. RKNN 目标硬件与量化模式说明](#6-rknn-目标硬件与量化模式说明)
- [7. 项目工程结构](#7-项目工程结构)
- [8. 许可证与贡献说明](#8-许可证与贡献说明)

---

## 1. 数据集定义与切片规范 (AIResQ)

本项目以 **AIResQ** 航空/应急搜救微小人体目标检测数据集为核心。原始图像具有高分辨率特征（主要为 2048×1536 / 1024×768），目标物体在全图中所占像素极小。

### 1.1 数据集分布与类别

- **检测目标**: `person`（人体 / 遇险人员，类别 ID: `0`）
- **数据路径**:
  - 原始大图集：`data/AIResQ/`（包含原始图片与标注）
  - 生成切片集：`data/AIResQ_crop/`
    - 训练集 (`train`)：**17,465** 张切片图像（640×640）
    - 验证集 (`val`)：**4,529** 张切片图像（640×640）
- **标注格式**: 标准 YOLO 归一化矩形框格式：`<class_id> <x_center> <y_center> <width> <height>`

---

## 2. 软件环境配置与代码规范

本项目使用超高速包管理器 **`uv`** 及 `pyproject.toml` 进行标准化工程隔离与依赖锁定。

### 2.1 环境要求与依赖
- **操作系统**: Linux x86_64 (如 Ubuntu 20.04 / 22.04 LTS)
- **Python**: 3.10
- **C++ 编译器**: GCC/G++ >= 9 (C++17 支持)；交叉编译工具链 `aarch64-linux-gnu-g++`
- **核心依赖**:
  - `torch==2.4.0` (支持 CUDA 12.1/12.4 加速)
  - `ultralytics>=8.4.159` (内置 YOLO26 算法支持)
  - `rknn-toolkit2==2.5.0` (Rockchip NPU 官方最新转换套件，位于 `3rdparty/wheels/`)
  - `patched-yolo-infer>=1.3.10` (高分辨率滑窗切片推理与 NMS 跨框融合引擎)
  - `onnx==1.16.1`、`onnxruntime`、`onnxslim>=0.1.82`
  - `opencv>=4.5` (C++ 支持 OpenCV-DNN 与高性能图像编解码)
  - `ruff>=0.17.0` (极速代码检查与格式化工具)

### 2.2 一键环境安装与同步

```bash
# 1. 使用 uv 依据 pyproject.toml 自动同步安装所有依赖（含本地 RKNN-Toolkit2 Wheel）
uv sync

# 2. 激活虚拟环境
source .venv/bin/activate
```

### 2.3 代码风格检查与格式化 (Ruff)

```bash
# 运行静态代码检查并自动修复常见规范问题
ruff check --fix src tools

# 统一格式化 Python 代码（双引号、100 字符行宽）
ruff format src tools
```

---

## 3. 快速上手端到端全流程 (Quick Start - Python)

所有检测与部署功能位于 `src/det` 模块中，支持直接命令行工具或 `python` 脚本启动。

### 3.1 生成切片训练数据集 (Crop Dataset)

针对高分辨率航空大图，使用 [gen_crop_yolo.py](file:///home/tf/PycharmProjects/munitions/blueseal/tools/gen_crop_yolo.py) 进行滑窗重叠裁剪，脚本会自动转换局部相对坐标并过滤跨边缘残损框：

```bash
python tools/gen_crop_yolo.py \
    --input_dir data/AIResQ \
    --output_dir data/AIResQ_crop \
    --crop_size 640 \
    --overlap 64 \
    --min_visibility 0.3
```

### 3.2 YOLO26 模型微调训练 (Training)

```bash
blueseal-train --config src/det/configs/yolo26s_airesq.yaml
```

### 3.3 验证集精度独立评估 (Evaluation)

```bash
blueseal-val \
    --weights runs/det/yolo26s_airesq/weights/best.pt \
    --data data/AIResQ_crop/data.yaml \
    --imgsz 640
```

### 3.4 原图大分辨率 Patch 滑窗推理 (`patched_yolo_infer`)

在搜救实战中，针对未裁剪的原始高分辨率大图（2048×1536），若直接 Resize 至 640×640 会导致微小人体严重失真漏检。开启 `--patch` 参数自动调度滑窗切片预测与跨图层融合：

```bash
blueseal-predict \
    --weights runs/det/yolo26s_airesq/weights/best.pt \
    --source data/AIResQ/images \
    --patch \
    --patch_shape 640 640 \
    --patch_overlap 64 64 \
    --save_dir runs/det/predict_patched
```

### 3.5 导出 ONNX 优化计算图 (ONNX Export)

```bash
blueseal-export \
    --weights runs/det/yolo26s_airesq/weights/best.pt \
    --output model/onnx/yolo26s_airesq.onnx \
    --imgsz 640 \
    --batch 1 \
    --slim
```

### 3.6 转换为 RKNN NPU 部署模型 (RKNN Conversion)

针对 Rockchip 芯片端侧 NPU（**RK3588S / RK3588**），使用升级后的 **`rknn-toolkit2==2.5.0`** 将 ONNX 模型编译为 INT8 量化模型。

转换过程全面对齐官方 [rknn_model_zoo/examples/yolo26](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolo26) 最佳实践：
- **输出截断优化**: 自动截断输出至 `/model.23/Sigmoid_output_0` (分类得分 `[1, C, 8400]`) 与 `/model.23/Mul_2_output_0` (边界框 `[1, 4, 8400]`)，省去 NPU 冗余 Concat 操作。
- **免 NMS 后处理**: YOLO26 采用 one2one 预测头，宿主 CPU 无需昂贵的 NMS 计算，直接通过分数阈值过滤与 TopK 排序。
- **校准数据集**: 自动从 `data/AIResQ_crop` 采样真实切片图生成 `calib_dataset.txt`。

```bash
blueseal-rknn \
    --onnx model/onnx/yolo26s_airesq.onnx \
    --target_platform rk3588s \
    --dtype i8 \
    --num_calib 100 \
    --output_dir model/rknn \
    --output_name yolo26s_airesq_rk3588s_i8.rknn
```

---

## 4. 高性能 C++17 边缘推理与部署引擎 (`src/cpp`)

为满足工控机、无人机机载端（如 Orange Pi 5 / RK3588）的超低延迟与低资源占用部署需求，本项目参考 **[Ultralytics OpenCV-DNN C++](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/OpenCV-DNN)** 与 **[Rockchip rknn_model_zoo YOLO26 C++](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolo26/cpp)**，使用现代 C++17 完整重构了 [src/det/predict.py](file:///home/tf/PycharmProjects/munitions/blueseal/src/det/predict.py) 的推理引擎。

### 4.1 架构设计与双后端实现 (OpenCV DNN & RKNN)

工程位于 `src/cpp`，采用面向对象的纯虚基类与 PIMPL 设计模式隔离后端依赖：

```text
                     ┌──────────────────────────────┐
                     │     BaseInferenceEngine      │
                     │  (types.hpp / engine.hpp)    │
                     └──────────────┬───────────────┘
                                    │
           ┌────────────────────────┴────────────────────────┐
           ▼                                                 ▼
┌────────────────────────┐                        ┌────────────────────────┐
│     OpenCvEngine       │                        │       RknnEngine       │
│  - cv::dnn 读取 ONNX   │                        │  - librknnrt C API     │
│  - 支持 CPU / CUDA      │                        │  - 支持 x86_64 / ARM   │
│  - 纯 C++ 零 Python 依赖│                        │  - 双输出 One2One/单输出│
└────────────────────────┘                        └────────────────────────┘
```

1. **OpenCV DNN 后端 (`OpenCvEngine`)**:
   - 载入 `.onnx` 模型，适配 YOLO 单输出 `[1, 4+nc, 8400]` / `[1, 8400, 4+nc]` 及双输出格式。
   - 极速 Letterbox 等比缩放与坐标逆映射。
   - 可以在开发机（x86_64）与开发板（AArch64）的 CPU / CUDA 上直接运行。
2. **Rockchip RKNN 后端 (`RknnEngine`)**:
   - 直接调用 Rockchip NPU 运行时 C API (`rknn_init`, `rknn_inputs_set`, `rknn_run`, `rknn_outputs_get`)。
   - 采用零拷贝 / UINT8 输入内存绑定（硬件级归一化），支持 INT8 量化硬件加速。
   - 支持官方 yolo26 双输出（BBox `[1, 4, 8400]` + Score `[1, C, 8400]`）与通用单输出，免 NMS 极速 TopK 过滤。
   - **双平台链接支持**:
     - **x86_64**: 链接 `3rdparty/rknpu2/lib/x86_64/librknnrt.so`，支持通过 ADB Proxy / rknn_server 联调开发。
     - **AArch64**: 链接 `3rdparty/rknpu2/lib/aarch64/librknnrt.so`，直接驱动板载 NPU 硬件内核。

### 4.2 C++ 原生实现 `patched-yolo-infer` 滑窗切片预测与跨切片融合

针对高分辨率（如 2048×1536）大图，C++ 引擎实现了与 Python `patched_yolo_infer` 数学完全等价的滑窗切片算法：

1. **精确步长网格计算**:
   $$\text{stride}_y = \max(\text{crop}_h - \text{overlap}_h, 1),\quad \text{steps}_y = \lfloor \frac{H - \text{crop}_h + \text{stride}_y - 1}{\text{stride}_y} \rfloor + 1$$
2. **边缘贴边滑动校正**:
   当窗口超出图像边界时自动贴靠右侧/下侧边缘，无像素死角。
3. **坐标投影与跨图层 NMS 融合**:
   局部切片检测结果实时偏移回全局全图坐标系统 $(x_1 + x_{\text{offset}}, y_1 + y_{\text{offset}})$，并支持按类别执行 IoU 及 IOS（Intersection Over Smaller）非极大值抑制融合，消除重叠边缘处重复检出。

### 4.3 本地 PC (x86_64) 一键编译与测试 (`build_x64.sh`)

项目提供了重构后的 [build_x64.sh](file:///home/tf/PycharmProjects/munitions/blueseal/build_x64.sh)：

```bash
# 编译 x86_64 目标二进制并自动运行本地大图切片验证测试
bash build_x64.sh

# 手动执行推理命令
./build/blueseal_detect \
    --backend opencv \
    --weights model/onnx/yolo26s_airesq.onnx \
    --source data/AIResQ/images/AA011900_1.png \
    --data data/AIResQ_crop/data.yaml \
    --patch \
    --patch_shape 640 640 \
    --patch_overlap 64 64 \
    --save_dir runs/det/predict_cpp \
    --save_txt
```

### 4.4 开发板 (AArch64 / RK3588) 交叉编译与独立打包 (`build_aarch64.sh`)

无需在嵌入式板端安装繁琐的编译环境，使用重构后的 [build_aarch64.sh](file:///home/tf/PycharmProjects/munitions/blueseal/build_aarch64.sh) 在 PC 上秒级完成交叉编译并自动打包独立运行环境：

```bash
# 1. 交叉编译并在 build_aarch64/ 生成部署包
bash build_aarch64.sh --package
```

打包产物 `build_aarch64/deploy_rk3588_yolo26.tar.gz` 包含：
- `bin/blueseal_detect`: AArch64 架构高性能推理可执行程序
- `lib/`: `libblueseal.so` 动态库、嵌入式 OpenCV 4.5.4 与 Rockchip NPU `librknnrt.so` 运行库
- `include/blueseal/`: 提供给第三方的 C++17 SDK 头文件
- `model/rknn/`: `yolo26s_airesq_rk3588_i8.rknn`（INT8 量化版）与 `yolo26s_airesq_rk3588_fp16.rknn`（FP16 非量化版）
- `data/`: 验证图像与配置
- `run_demo.sh`: 一键运行脚本（支持 `./run_demo.sh [模式] [置信度] [IoU] [NPU核心数]`，默认单核最高效）

**部署至板端运行：**
```bash
# 将压缩包推送到开发板（以 OrangePi 5 Pro 为例）
scp build_aarch64/deploy_rk3588_yolo26.tar.gz orangepi@<board-ip>:~/

# 在开发板上解压并运行（默认推荐单核极速 INT8 量化，亦可指定 fp16 或 all）
ssh orangepi@<board-ip> 'tar -xzf deploy_rk3588_yolo26.tar.gz && cd deploy_rk3588_yolo26 && ./run_demo.sh i8 0.25 0.45 1'
```

> 详细的板端驱动检查、环境更新、NPU 性能定频及单核/多核原理解析请参阅 [deploy.md](file:///home/tf/PycharmProjects/munitions/blueseal/deploy.md)。


### 4.5 Python 与 C++17 精度对齐验证 (Verification)

项目提供了全自动精度对齐验证脚本 [tools/verify_cpp_vs_python.py](file:///home/tf/PycharmProjects/munitions/blueseal/tools/verify_cpp_vs_python.py)，对高分辨率大图执行 Python 原版与 C++17 滑窗切片推理的逐框比对：

```bash
python tools/verify_cpp_vs_python.py
```

**测试结果对齐报告：**

| 目标索引 | 类别 | Python 置信度 | C++17 置信度 | Python 矩形框坐标 [x1, y1, x2, y2] | C++17 矩形框坐标 [x1, y1, x2, y2] |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `person` | **0.7376** | **0.7376** | `[1408.0, 1051.2, 1519.6, 1156.8]` | `[1408.0, 1051.2, 1519.6, 1156.8]` |
| 1 | `person` | **0.7347** | **0.7347** | `[1144.2, 937.6, 1203.5, 1008.0]` | `[1144.2, 937.6, 1203.5, 1008.0]` |
| 2 | `person` | **0.7318** | **0.7318** | `[1178.5, 709.0, 1216.0, 774.2]` | `[1178.5, 709.0, 1216.0, 774.2]` |
| 3 | `person` | **0.7155** | **0.7155** | `[1079.5, 429.0, 1171.9, 513.9]` | `[1079.5, 429.0, 1171.9, 513.9]` |
| 4 | `person` | **0.6088** | **0.6088** | `[1112.1, 1116.3, 1160.4, 1167.9]` | `[1112.1, 1116.3, 1160.4, 1167.9]` |
| 5 | `person` | **0.5016** | **0.5016** | `[645.0, 345.1, 688.9, 404.4]` | `[645.0, 345.1, 688.9, 404.4]` |
| 6 | `person` | **0.4686** | **0.4686** | `[1158.0, 593.6, 1216.0, 640.0]` | `[1158.0, 593.6, 1216.0, 640.0]` |
| 7 | `person` | **0.4060** | **0.4060** | `[1217.0, 1108.9, 1258.6, 1185.0]` | `[1217.0, 1108.9, 1258.6, 1185.0]` |

- **最大置信度误差**: **`0.000000`**
- **最大像素坐标误差**: **`0.00 px`**
- **结论**: C++17 原生切片与跨框融合逻辑与 Python 官方实现达到 **100% 绝对等价对齐**。

### 4.6 动态链接库与第三方 Modern C++17 SDK (`libblueseal.so`)

`src/cpp` 提供面向第三方业务集成的动态链接库 `libblueseal.so`，具备以下现代化特性：
- **纯粹的 Modern C++17 与 RAII 保证**：返回对象值语义结构 `blueseal::DetectionResult`，支持返回值优化（RVO），彻底杜绝手动 `free` 引起的内存泄露。
- **Pimpl 编译期防火墙**：第三方调用方只需引入 `<blueseal/detector.hpp>`，底层 RKNN SDK 及硬件驱动完全私有化隔离。
- **多输入源与切片自适应**：原生支持 `cv::Mat`、文件路径及裸内存 Buffer，通过 `InferOptions.enable_patch = true` 自动调度大图滑窗切片。
- **集成示例**：完整第三方 CMake 与调用工程位于 `samples/cpp_demo/`。

```cpp
#include <blueseal/detector.hpp>
#include <opencv2/opencv.hpp>

// 初始化
blueseal::InitOptions opt;
opt.model_path = "model/onnx/yolo26s_airesq.onnx";
blueseal::Detector detector(opt);

// 读取图像并执行大图切片推理
cv::Mat img = cv::imread("data/AIResQ/images/AA011900_1.png");
blueseal::InferOptions infer_opt;
infer_opt.enable_patch = true; // 开启高分辨率切片滑窗
blueseal::DetectionResult result = detector.predict(img, infer_opt);

// 渲染结果
cv::Mat visual = detector.draw(img, result);
cv::imwrite("result.png", visual);
```

---

## 5. 统一命令行入口 (Unified CLI)

项目提供统一命令入口 `python -m src.det`，涵盖全研发与部署闭环：

```bash
# 查看帮助文档
python -m src.det --help

# 1. 模型训练
python -m src.det train --config src/det/configs/yolo26s_airesq.yaml

# 2. 精度评估
python -m src.det val --weights runs/det/yolo26s_airesq/weights/best.pt --data data/AIResQ_crop/data.yaml

# 3. 滑窗推理
python -m src.det predict --weights runs/det/yolo26s_airesq/weights/best.pt --source data/AIResQ/images --use_patched

# 4. 导出 ONNX
python -m src.det export --weights runs/det/yolo26s_airesq/weights/best.pt --output model/onnx/yolo26s_airesq.onnx --slim

# 5. 编译 RKNN
python -m src.det rknn --onnx model/onnx/yolo26s_airesq.onnx --target_platform rk3588 --dtype i8
```

---

## 6. RKNN 目标硬件与量化模式说明

| 目标芯片平台 | NPU 理论算力 | 适用硬件形态 | 推荐量化模式 |
| :--- | :---: | :--- | :--- |
| **RK3588 / RK3588S** | 6.0 TOPS | 工控机、车载计算单元、高算力边缘盒子 (OrangePi 5, Firefly) | `i8` (极速) / `hybrid` (敏感层保精度) |
| **RK3576** | 6.0 TOPS | 新一代中高端视觉边缘终端 | `i8` / `hybrid` |
| **RK3568 / RK3566** | 1.0 TOPS | 工业平板、嵌入式物联网网关 | `i8` |
| **RV1106 / RV1103** | 0.5 TOPS | 低功耗 IPC 摄像头微模块 | `i8` |

---

## 7. 项目工程结构

```text
blueseal/
├── CMakeLists.txt              # C++17 跨平台构建规范 (支持 x86_64 与 aarch64 交叉编译)
├── build_x64.sh                # Linux x86_64 本地极速编译与运行验证脚本
├── build_aarch64.sh            # AArch64 / RK3588 交叉编译与独立便携发布包打包脚本
├── pyproject.toml              # 项目配置、uv 依赖与 ruff 代码格式化规则
├── uv.lock                     # 锁定的确定性依赖清单
├── README.md                   # 项目全景使用与部署文档
├── 3rdparty/
│   ├── wheels/                 # RKNN-Toolkit2 离线安装 Wheel (cp310)
│   ├── rknpu2/                 # Rockchip NPU C++ 运行时头文件与跨架构动态库
│   │   ├── include/            # rknn_api.h, rknn_matmul_api.h
│   │   └── lib/                # aarch64 (板载) 与 x86_64 (代理) librknnrt.so
│   └── opencv/                 # 预编译 OpenCV C++ 运行库 (aarch64 lib/ & include/)
├── cmake/
│   └── toolchain_aarch64.cmake # aarch64-linux-gnu 交叉编译工具链定义
├── data/
│   ├── AIResQ/                 # 原始大分辨率图像集 (2048x1536 等)
│   └── AIResQ_crop/            # 自动化切片训练集 (train: 17465, val: 4529)
│       └── data.yaml           # 数据集结构与类别定义
├── weights/
│   └── yolo26s.pt              # YOLO26s 初始预训练基础权重
├── model/
│   ├── onnx/
│   │   ├── yolo26s_airesq.onnx       # 优化后的 ONNX 模型 (36.39 MB)
│   │   └── yolo26s_airesq.onnx.json  # ONNX 模型元数据
│   └── rknn/
│       ├── calib_dataset.txt         # INT8 PTQ 采样校准数据集列表
│       └── yolo26s_airesq_rk3588_i8.rknn # RK3588 INT8 边缘模型 (11.49 MB)
├── runs/
│   └── det/
│       ├── yolo26s_airesq/           # 微调训练权重与收敛图表
│       ├── val_airesq/               # 独立验证评估报告与 metrics_summary.json
│       ├── predict_patched/          # Python 原版 patched_yolo_infer 预测结果
│       └── predict_cpp_x64/          # C++17 本地切片推理输出 (图像、标签、JSON)
├── tools/
│   ├── gen_crop_yolo.py        # 图像重叠切片与 YOLO 标注转换核心工具
│   └── verify_cpp_vs_python.py # C++17 与 Python 推理精度一致性自动校验脚本
└── src/
    ├── cpp/                    # 高性能 C++17 推理工程
    │   ├── include/
    │   │   ├── types.hpp       # Box, Detection, DetectionResult, PatchConfig 核心数据结构
    │   │   ├── utils.hpp       # Letterbox, NMS (IoU / IOS), 颜色绘制, JSON/TXT 导出
    │   │   ├── engine.hpp      # BaseInferenceEngine 虚基类与 C++ 原生 Patched 切片滑窗
    │   │   ├── opencv_engine.hpp # OpenCV DNN 后端接口声明
    │   │   └── rknn_engine.hpp   # Rockchip RKNN 后端接口声明 (PIMPL 隔离)
    │   ├── src/
    │   │   ├── utils.cpp       # 实用工具实现与 JSON 序列化
    │   │   ├── engine.cpp      # Patched-YOLO-Infer 原生跨图层切片预测与 NMS 融合实现
    │   │   ├── opencv_engine.cpp # OpenCV ONNX 解码实现 (单输出/双输出)
    │   │   └── rknn_engine.cpp   # RKNN C API 驱动与 NPU 硬件调用实现
    │   └── main.cpp            # 统一 CLI 推理命令行程序
    └── det/                    # Python 核心算法与工具套件
        ├── __init__.py         # 模块公开接口
        ├── __main__.py         # 模块 CLI 入口
        ├── cli.py              # 统一命令行子命令分发
        ├── train.py            # YOLO26 训练主控脚本
        ├── val.py              # 精度评估与多维度指标计算脚本
        ├── predict.py          # 多后端缺陷预测与 patched_yolo_infer 滑窗推理
        ├── export_onnx.py      # ONNX 导出与 onnxslim 图优化
        ├── convert_rknn.py     # Rockchip RKNN 模型量化编译
        ├── utils.py            # 数据集解析、校准生成、绘图辅助函数
        └── configs/            # 训练超参数配置文件
            └── yolo26s_airesq.yaml
```

---

## 8. 许可证与贡献说明
- 代码遵循 AGPL-3.0 / 内部工程授权许可。
- RKNN-Toolkit2 及 RKNPU Runtime 遵循 Rockchip 官方许可协议。
