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
│   ├── librknnrt.so                # Rockchip RKNPU2 硬件加速运行时库 (v2.3.2)
│   └── libopencv_*.so.4.5.4        # 嵌入式 AArch64 优化 OpenCV 动态链接库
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
scp build_aarch64/deploy_rk3588.tar.gz orangepi@<board-ip>:~/
```

### 6.2 板端解压并执行一键测试
在开发板上运行：
```bash
# 登录开发板
ssh orangepi@<board-ip>

# 解压并进入部署包目录
tar -xzf deploy_rk3588.tar.gz
cd deploy_rk3588

# 启动一键推理测试脚本（默认运行 INT8 极速量化版）
./run_demo.sh

# 或按需选择模式：
# ./run_demo.sh i8    # [默认] INT8 量化模型（推理时延最低）
# ./run_demo.sh fp16  # FP16 非量化模型（全精度无损）
# ./run_demo.sh all   # 依次测试 INT8、FP16 及 CPU Fallback 对比
# ./run_demo.sh cpu   # OpenCV DNN CPU 端 ONNX 回退
```

### 6.3 `run_demo.sh` 执行选项与场景选型指南

部署包同时打包了 **INT8 量化模型** 与 **FP16 非量化模型**，用户可根据实际业务场景在开发板上灵活选择：

| 模型版本 | 模型文件 | 推理延时 | 精度特征 | 适用业务场景 |
| :--- | :--- | :---: | :--- | :--- |
| **INT8 量化版** | `model/rknn/yolo26s_airesq_rk3588_i8.rknn` | **极低 (~3-5ms/切片)** | 经非对称量化校准，极微小精度波动 | **首选推荐**：高帧率实时视频流质检、边缘多路并发分析、无人机机载端实时巡检 |
| **FP16 非量化版** | `model/rknn/yolo26s_airesq_rk3588_fp16.rknn` | 较低 (~10-15ms/切片) | **全精度浮点无损（Lossless）**，完全复现 PyTorch/ONNX 输出分布 | **高精质检**：超微小缺陷/弱对比度裂纹检测、量化敏感模型验证、与主机端 ONNX 逐框精度对齐 |
| **CPU ONNX 回退** | `model/onnx/yolo26s_airesq.onnx` | 较高 (CPU 纯计算) | 32位/16位浮点 CPU 参考基准 | NPU 驱动异常时的保底容灾方案，或跨后端结果一致性校验 |

#### 常用一键运行命令：
```bash
# 1. 运行 INT8 量化推理（默认）
./run_demo.sh i8
# 输出保存至 runs/rknn_i8_patched/

# 2. 运行 FP16 非量化高精推理
./run_demo.sh fp16
# 输出保存至 runs/rknn_fp16_patched/

# 3. 运行全量横向基准评测（INT8 + FP16 + CPU）
./run_demo.sh all
```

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

### 8.1 监控 3 核 NPU 实时负载
在板端开启新的终端窗口执行：
```bash
watch -n 0.5 "cat /sys/kernel/debug/rknpu/load"
```
> **输出示例**：
> `NPU load: Core0: 42%, Core1: 0%, Core2: 0%`
> 可以直观观察到切片推理时 NPU 核心被连续调度的过程。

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
