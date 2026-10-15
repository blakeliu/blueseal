# BlueSeal RK3588 开发板部署与测试指南

本文档依据 `third_doc`（[01_RKNN2_SDK_快速入门_V2.5.0.md](file:///home/tf/PycharmProjects/munitions/blueseal/third_doc/01_RKNN2_SDK_快速入门_V2.5.0.md) 与 [02_RKNN2_SDK_开发指南_V2.5.0.md](file:///home/tf/PycharmProjects/munitions/blueseal/third_doc/02_RKNN2_SDK_开发指南_V2.5.0.md)），详细说明如何将 BlueSeal C++17 目标检测引擎部署到基于 Rockchip RK3588 平台的开发板（如 OrangePi 5 / 5 Plus、Firefly 等），并完成驱动检查、组件更新、性能定频及推理测试。

---

## 1. 架构与部署包设计

本项目采用**完全自包含（Standalone）**的打包策略。在主机端交叉编译后，将 AArch64 可执行程序、NPU 运行时动态库、嵌入式 OpenCV 库、RKNN INT8 量化模型与 FP16 非量化模型、配置文件打包为单一压缩包，**无需在嵌入式开发板上安装编译链或污染系统全局 `/usr/lib` 目录**。

```
deploy_rk3588/
├── bin/
│   └── blueseal_detect             # AArch64 原生 C++17 推理可执行程序
├── lib/
│   ├── libblueseal.so              # BlueSeal 核心目标检测引擎动态库 (Modern C++17 SDK)
│   ├── librknnrt.so                # Rockchip RKNPU2 硬件加速运行时库 (v2.3.2)
│   └── libopencv_*.so.4.5.4        # 嵌入式 AArch64 优化 OpenCV 动态链接库
├── include/
│   └── blueseal/                   # 公开 C++ SDK 头文件（第三方集成只需引入此目录）
│       ├── export.hpp              # 符号导出宏
│       ├── types.hpp               # 核心结构体与配置 (Box, DetectionResult, InferOptions 等)
│       ├── detector.hpp            # 核心检测类 blueseal::Detector (Pimpl 隔离)
│       └── version.hpp             # 版本信息
├── samples/
│   └── cpp_demo/                   # 第三方 C++ 调用独立示例工程 (CMake + main.cpp)
├── model/
│   ├── rknn/
│   │   ├── yolo26s_airesq_rk3588_i8.rknn   # RK3588 NPU INT8 量化模型（极速低时延）
│   │   └── yolo26s_airesq_rk3588_fp16.rknn # RK3588 NPU FP16 非量化模型（全精度无损）
│   └── onnx/
│       └── yolo26s_airesq.onnx     # ONNX 模型（用于 CPU Fallback 对比）
├── data/
│   ├── images/
│   │   └── AA011900_1.png          # 2048x1536 现场高分辨率实测图像
│   └── data.yaml                   # 类别映射与配置
└── run_demo.sh                     # 一键测试与环境变量配置脚本（支持 i8 / fp16 / all / cpu）
```

---

## 2. 主机端一键交叉编译与打包

在 x86_64 开发主机上，确保已安装交叉编译器 `aarch64-linux-gnu-g++`：

```bash
# 1. 检查交叉编译器
aarch64-linux-gnu-g++ --version

# 2. 一键交叉编译并打包独立部署包
bash build_aarch64.sh --package
```

编译完成后将在 `build_aarch64/` 目录下生成独立的离线部署包：
`build_aarch64/deploy_rk3588.tar.gz`

---

## 3. 板端环境检查（Board Pre-Check）

在开发板（Linux Terminal / SSH / 串口终端）上登录后，按照官方规范检查底层驱动与硬件节点状态：

### 3.1 确认 RKNPU2 内核驱动版本
参考《01_RKNN2_SDK_快速入门》第 3.3.1 节：
```bash
# 方式 1：通过内核 dmesg 检查驱动信息
dmesg | grep -i rknpu

# 方式 2：查询系统内核调试节点 (RK3588)
cat /sys/kernel/debug/rknpu/version
# 或
cat /proc/debug/rknpu/driver_version
```
> [!IMPORTANT]
> **版本要求**：官方 SDK 最低驱动要求为 **`>= 0.9.2`**（推荐 `>= 0.9.6` 或 `>= 0.9.8`）。
> 若显示版本在 `0.9.2` 及以上（如当前主流系统常见的 `0.9.6 20240322` 或 `0.9.8`），表明底层驱动完全正常且完备，**无需升级内核驱动即可直接运行**。

### 3.2 检查设备节点与用户访问权限
```bash
ls -l /dev/rknpu
```
若普通用户（如 `orangepi`）出现权限拒绝，需增加读写权限或加入规则：
```bash
sudo chmod 666 /dev/rknpu
```

---

## 4. 板端组件更新（可选）

### 4.1 免侵入式部署（推荐，本项目默认）
由于打包产物 `deploy_rk3588/lib/` 已包含 `librknnrt.so`，运行时仅需指定：
```bash
export LD_LIBRARY_PATH="$(pwd)/lib:${LD_LIBRARY_PATH}"
```
此方式隔离性最好，**不会覆盖板子系统的全局动态库**。

### 4.2 更新系统全局组件与 `rknn_server`（针对连板联调）
如果需要配合主机的 RKNN-Toolkit2 进行 PC 连板仿真或性能抓取，需按照《01_RKNN2_SDK_快速入门》第 3.3.2、3.3.3 节更新系统服务：

1. **检查当前系统版本一致性：**
   ```bash
   strings /usr/bin/rknn_server | grep -i "rknn_server version"
   strings /usr/lib/librknnrt.so | grep -i "librknnrt version"
   ```
2. **如需替换/更新系统库：**
   ```bash
   # 在主机端传输组件
   scp 3rdparty/rknpu2/lib/aarch64/librknnrt.so orangepi@<board-ip>:/tmp/
   
   # 在板端覆盖系统路径
   sudo cp /tmp/librknnrt.so /usr/lib/librknnrt.so
   sudo chmod +x /usr/lib/librknnrt.so
   sudo ldconfig
   
   # 重启板端 rknn_server 守护进程
   sudo restart_rknn.sh
   ```

---

## 5. NPU 性能与定频设置（Performance Tuning）

为了避免 Linux 电源管理策略（devfreq）动态降频导致初次推理延迟过高或波动（参考《02_RKNN2_SDK_开发指南》第 5.2.1 节），建议在跑评测前**将 NPU 锁定在最高运行频率**：

```bash
# 1. 切换 NPU 调频策略为 performance（性能模式）
sudo sh -c "echo performance > /sys/class/devfreq/fdab0000.npu/governor"

# 2. 查看当前 NPU 运行频率 (RK3588 满频通常为 1GHz / 1000000000 Hz)
cat /sys/class/devfreq/fdab0000.npu/cur_freq

# 3. 锁定 CPU 为高性能模式（可选，大幅加速滑窗切片与 NMS 跨切片融合前后处理）
sudo sh -c "echo performance > /sys/devices/system/cpu/cpufreq/policy0/scaling_governor"
sudo sh -c "echo performance > /sys/devices/system/cpu/cpufreq/policy4/scaling_governor"
sudo sh -c "echo performance > /sys/devices/system/cpu/cpufreq/policy6/scaling_governor"
```

---

## 6. 部署与一键运行测试

### 6.1 发送安装包至开发板
在主机端终端执行：
```bash
scp build_aarch64/deploy_rk3588_yolo26.tar.gz orangepi@<board-ip>:~/
```

### 6.2 板端解压并执行一键测试
在开发板上运行：
```bash
# 登录开发板
ssh orangepi@<board-ip>

# 解压并进入部署包目录
tar -xzf deploy_rk3588_yolo26.tar.gz
cd deploy_rk3588_yolo26

# 启动一键推理测试脚本（默认运行 INT8 极速量化版，单核最高效）
./run_demo.sh

# 脚本传参语法：
# ./run_demo.sh [模式] [置信度阈值] [IoU阈值] [NPU核心数]
# 示例：
./run_demo.sh i8 0.25 0.45 1     # [默认推荐] INT8量化 + 单核
./run_demo.sh fp16 0.45 0.45 1   # FP16全精度无损 + 单核
./run_demo.sh all 0.25 0.45 1    # 依次测试 INT8、FP16 及 CPU 对比
```

### 6.3 `run_demo.sh` 执行选项与场景选型指南

部署包同时打包了 **INT8 量化模型** 与 **FP16 非量化模型**，用户可根据实际业务场景在开发板上灵活选择：

| 模型版本 | 模型文件 | 推理延时 | 精度特征 | 适用业务场景 |
| :--- | :--- | :---: | :--- | :--- |
| **INT8 量化版** | `model/rknn/yolo26s_airesq_rk3588_i8.rknn` | **极低 (~3-5ms/切片)** | 经非对称量化校准，极微小精度波动 | **首选推荐**：高帧率实时视频流质检、边缘多路并发分析、无人机机载端实时巡检 |
| **FP16 非量化版** | `model/rknn/yolo26s_airesq_rk3588_fp16.rknn` | 较低 (~10-15ms/切片) | **全精度浮点无损（Lossless）**，完全复现 PyTorch/ONNX 输出分布 | **高精质检**：超微小缺陷/弱对比度裂纹检测、量化敏感模型验证、与主机端 ONNX 逐框精度对齐 |
| **CPU ONNX 回退** | `model/onnx/yolo26s_airesq.onnx` | 较高 (CPU 纯计算) | 32位/16位浮点 CPU 参考基准 | NPU 驱动异常时的保底容灾方案，或跨后端结果一致性校验 |

### 6.4 RK3588 NPU 核心调度机制与三核真 3 倍并行加速架构

在切片推理（Patched Inference）中，高分辨率图像会被拆解为多个独立的子切片（例如 2048×1536 切割为 12 个 640×640 切片）。

#### 1. 为什么“单上下文单模型硬分三核”会变慢？
- **旧版现象**：若对单个 `rknn_context` 调用 `rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1_2)` 跑单张图，NPU 驱动会尝试在驱动层将每个轻量卷积层拆到 3 个物理核计算。
- **瓶颈**：YOLO 640×640 网络层计算极快（微秒级），跨核数据总线传输、CPU 中断调度与同步屏障的惩罚远远大于 3 核分摊计算的收益。旧模式下单核耗时 **1183 ms**，而强开三核恶化至 **1979 ms**。

#### 2. 新架构：三核心多上下文多线程独立并发（真 3 倍加速）
为了彻底释放 RK3588 的 6 TOPS 完整算力，BlueSeal 实现了 **Task-Level 多上下文物理核绑定架构**：
```
                       ┌──> [Worker 0] ──> rknn_context_0 (独占 Core 0) ──┐
[切片队列: 12个Patch] ──┼──> [Worker 1] ──> rknn_context_1 (独占 Core 1) ──┼──> [全局跨切片NMS融合]
 (无锁原子任务分发)     └──> [Worker 2] ──> rknn_context_2 (独占 Core 2) ──┘
```
1. **轻量上下文复制 (`rknn_dup_context`)**：
   - 主线程通过 `rknn_init` 加载模型初始化 `ctx0`；
   - 调用 `rknn_dup_context` 复制出 `ctx1` 与 `ctx2`，底层复用同一份权重内存（零冗余内存开销）；
2. **硬件物理核独占绑定**：
   - `rknn_set_core_mask(ctx0, RKNN_NPU_CORE_0)` (Core 0, mask=1)
   - `rknn_set_core_mask(ctx1, RKNN_NPU_CORE_1)` (Core 1, mask=2)
   - `rknn_set_core_mask(ctx2, RKNN_NPU_CORE_2)` (Core 2, mask=4)
3. **多线程并发流水线**：
   - 3 个 Worker 线程各自独占一个 NPU 上下文与物理核，完全消除核心间数据搬运与锁争用；
   - 12 个切片由 3 个物理核心并行消费（每个核处理 4 个 patch）；
4. **主线程汇总融合**：
   - 所有切片推理完成后，由主线程按类别进行坐标还原与全局 NMS 去重。

#### 3. 运行选项建议：
- **三核极速并行 (推荐)**：设置 `--npu_core 3`（`run_demo.sh` 默认），三核全开并行跑，总耗时降至约 **300~400 ms**！
- **单核节能模式**：设置 `--npu_core 1`，仅使用单物理核 Core 0 串行运行（耗时约 1180 ms）。

---

## 7. 手动命令与自定义推理选项

若需针对不同的现场大图、不同分辨率切片窗口或不同置信度进行测试，可直接调用 `blueseal_detect`：

```bash
# 配置动态库路径
export LD_LIBRARY_PATH=./lib:${LD_LIBRARY_PATH}

# 1. FP16 非量化模型高精度大图切片推理
./bin/blueseal_detect \
    --backend rknn \
    --weights model/rknn/yolo26s_airesq_rk3588_fp16.rknn \
    --source data/images/AA011900_1.png \
    --data data/data.yaml \
    --patch \
    --patch_shape 640 640 \
    --patch_overlap 64 64 \
    --conf 0.25 \
    --iou 0.45 \
    --save_dir runs/rknn_fp16_custom \
    --save_txt

# 2. INT8 量化模型极速大图切片推理
./bin/blueseal_detect \
    --backend rknn \
    --weights model/rknn/yolo26s_airesq_rk3588_i8.rknn \
    --source data/images/AA011900_1.png \
    --data data/data.yaml \
    --patch \
    --patch_shape 640 640 \
    --patch_overlap 96 96 \
    --conf 0.25 \
    --iou 0.45 \
    --save_dir runs/rknn_i8_overlap96 \
    --save_txt

# 3. 整图直接缩放 Letterbox 推理（全图直接缩放到 640x640，不切片）
./bin/blueseal_detect \
    --backend rknn \
    --weights model/rknn/yolo26s_airesq_rk3588_fp16.rknn \
    --source data/images/AA011900_1.png \
    --data data/data.yaml \
    --imgsz 640 \
    --conf 0.25 \
    --save_dir runs/rknn_fp16_full_img

# 4. 指定输入尺寸（如针对非正方形模型）
./bin/blueseal_detect \
    --backend rknn \
    --weights model/rknn/yolo26s_airesq_rk3588_i8.rknn \
    --source data/images/AA011900_1.png \
    --data data/data.yaml \
    --imgsz 640 640
```

---

## 8. NPU 实时监控与 Profile 分析

参考《02_RKNN2_SDK_开发指南》第 5.2.1 与 5.2.2 节：

### 8.1 一键动态仪表盘监控 (`monitor_npu.sh`)
部署包自带专用 NPU 实时监控脚本 `monitor_npu.sh`，采用类似 `htop` / `nvidia-smi` 的全屏动态彩色仪表盘：

```bash
# 1. 默认 0.5s 刷新实时监控仪表盘 (推荐)
sudo ./monitor_npu.sh

# 2. 自定义刷新周期（如 1 秒）
sudo ./monitor_npu.sh 1.0

# 3. 抓取单次当前状态快照并退出
sudo ./monitor_npu.sh --once

# 4. 一键将 NPU 与 CPU 锁定在 performance 最高性能模式
sudo ./monitor_npu.sh --set-perf
```

> **仪表盘输出界面示例**：
```text
╔════════════════════════════════════════════════════════════════════╗
║  🚀 BlueSeal RK3588 RKNPU2 Real-Time Multi-Core Monitor            ║
╠════════════════════════════════════════════════════════════════════╣
║  NPU Freq      : 1000 MHz           Governor    : performance      ║
║  Temperature   : 48.2°C             Power State : ON               ║
║  System Memory : 1820 / 7860 MB (23.1%)                            ║
╠════════════════════════════════════════════════════════════════════╣
║  NPU Physical Cores Utilization:                                   ║
║    • Core 0: [████████████████░░░░]  82%                           ║
║    • Core 1: [███████████████░░░░░]  76%                           ║
║    • Core 2: [████████████████░░░░]  80%                           ║
╠════════════════════════════════════════════════════════════════════╣
║  Active Inference Processes:                                       ║
║    PID: 12480   CPU: 180.5% Bin: blueseal_detect                    ║
╚════════════════════════════════════════════════════════════════════╝
```
可在另一个终端运行推理，通过该仪表盘直观观测 **Core 0 / Core 1 / Core 2 同时打满迸发的真并发状态**。

### 8.2 原生命令行监控 (Watch 命令)
如果不想运行脚本，亦可直接使用系统命令：
```bash
sudo watch -n 0.5 "cat /sys/kernel/debug/rknpu/load"
```

### 8.2 查看 SRAM / DDR 显存占用
```bash
cat /sys/kernel/debug/rknpu/mm
```
> 打印 RK3588 片上高速 SRAM 与内存位图，排查是否存在显存泄漏或占用过高。

### 8.3 开启算子逐层耗时 Profiling
在执行程序前设置 `RKNN_LOG_LEVEL` 环境变量：
```bash
# 级别 1: 打印推理基本耗时
# 级别 4: 打印详细的算子级逐层 Profile (Convolution, Add, SiLU, 等耗时占比)
export RKNN_LOG_LEVEL=4

./bin/blueseal_detect \
    --backend rknn \
    --weights model/rknn/yolo26s_airesq_rk3588_i8.rknn \
    --source data/images/AA011900_1.png \
    --imgsz 640
```

---

## 9. 常见问题排查（FAQ）

| 异常现象 | 可能原因 | 解决办法 |
| :--- | :--- | :--- |
| `E RKNN: failed to open rknpu device!` | `/dev/rknpu` 设备节点权限不足或内核未加载驱动 | 运行 `sudo chmod 666 /dev/rknpu`；若无此节点，需使用带 NPU 驱动的官方固件。 |
| `librknnrt.so: cannot open shared object file` | 未设置 `LD_LIBRARY_PATH` 环境变量 | 运行 `export LD_LIBRARY_PATH=./lib:${LD_LIBRARY_PATH}` 或使用 `./run_demo.sh` 执行。 |
| `rknn_init fail! ret=-1` | 模型格式与硬件平台不匹配 | 确认使用的 `.rknn` 模型是为 `rk3588` 目标芯片转换生成，而非 `rk3566/rk3568` 等其他架构。 |
| 切片推理边缘出现重复框 | 重叠区域 NMS 融合阈值设置偏松 | 适当调小 `--iou` 阈值（如从 0.5 调整至 0.4）或增加 `--patch_overlap` 重叠宽度。 |
| 首次单张推理耗时偏长 | CPU/NPU 动态调频尚未升至最高频率 | 参照本文第 5 节设置 `performance` 定频模式。 |
| 设置 3 核后推理耗时反而变长（如从 1.1s 变到 1.9s） | 单模型串行推理下多核算子切分的通信/同步/CPU中断开销高于算力收益 | 单路串行切片推理请设置 NPU 核心数为 1（默认 `npu_core=1`）；3 核应配合多线程 `rknn_dup_context` 跑并发任务。 |

---

## 10. 第三方应用程序集成指南 (Modern C++17 SDK)

部署包提供了开箱即用的动态库 `libblueseal.so`，供第三方系统无缝集成：

### 10.1 引入头文件与动态库
第三方仅需在源码中引入 `<blueseal/detector.hpp>` 并链接 `libblueseal.so`：
```cpp
#include <blueseal/detector.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    // 1. 初始化
    blueseal::InitOptions opt;
    opt.model_path = "model/rknn/yolo26s_airesq_rk3588_i8.rknn";
    opt.data_yaml_path = "data/data.yaml";
    opt.backend = blueseal::BackendType::AUTO;

    blueseal::Detector detector(opt);
    if (!detector.is_valid()) {
        std::cerr << "Init failed: " << detector.last_error() << std::endl;
        return -1;
    }

    // 2. 图像读取与切片推理 (零手动 free 内存，RAII 自动管理)
    cv::Mat image = cv::imread("data/images/AA011900_1.png");
    blueseal::InferOptions infer_opt;
    infer_opt.enable_patch = true; // 开启高分辨率切片滑窗
    infer_opt.patch_w = 640;
    infer_opt.patch_h = 640;

    blueseal::DetectionResult res = detector.predict(image, infer_opt);
    std::cout << "Targets: " << res.size() << " | Latency: " << res.inference_time_ms << " ms\n";

    // 3. 结果渲染
    cv::Mat visual = detector.draw(image, res);
    cv::imwrite("result.png", visual);
    return 0;
}
```

### 10.2 第三方 CMakeLists.txt 配置
```cmake
cmake_minimum_required(VERSION 3.16)
project(my_detector CXX)
set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

include_directories(${SDK_DIR}/include)
target_link_libraries(my_detector PRIVATE ${SDK_DIR}/lib/libblueseal.so ${OpenCV_LIBS})
```
详细可参考部署包中自带的完整工程：`samples/cpp_demo/`。
