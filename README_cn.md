[English](./README.md) | 简体中文

# LocomotionWithNP3O（Go2 运控策略）

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

四足机器人 Unitree Go2 强化学习运动控制策略 NP3O，输入 225 维历史观测向量，输出 12 维关节动作目标。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：四足运动控制策略
- **论文 / 参考**：https://github.com/ZiwenZhuang/parkour
- **上游实现**：[LocomotionWithNP3O](https://github.com/ludanstacks/LocomotionWithNP3O)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0

训练代码不包含在本仓库中。

### 部署说明

- 输入：`[1, 225]` 历史观测向量，量化为 INT16（DWH 通道对齐到 240）。
- 输出：12 维关节动作目标。

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (次/秒) | NX-5000-D016-M (次/秒) |
|-|-|-|-:|-:|-:|
| `np3o-go2-policy` | 具身/运控策略 | 1x225x1x1 | 1 | [2055.67](benchmarks/a1000/np3o-go2-policy-a1000/policy.md) | [2425.65](benchmarks/c1200/np3o-go2-policy-c1200/policy.md) |

一次调用将 225 维观测转换为 12 维动作。折算速率仅描述上述计算量。每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。每秒折算次数为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。 [测试方法](./evaluator/README_cn.md)

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `np3o-go2-policy` | 1000 held-out windows | Action cosine (mean / min) | 1.0000 / 1.0000 | - | 0.9999 / 0.9992 |

评测方法见 [evaluator/README_cn.md](./evaluator/README_cn.md)。

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `np3o-go2-policy` | `np3o-go2-policy-a1000` | 0.5 MiB | [1](conversion/configs/a1000/np3o-go2-policy-a1000/policy.yaml) | [1](benchmarks/a1000/np3o-go2-policy-a1000/policy.md) |
| NX-5000-D016-M | `np3o-go2-policy` | `np3o-go2-policy-c1200` | 0.5 MiB | [1](conversion/configs/c1200/np3o-go2-policy-c1200/policy.yaml) | [1](benchmarks/c1200/np3o-go2-policy-c1200/policy.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 浮点资产与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp*,python}/          # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
└── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

在目标板从仓库根目录执行。C++ 示例需要 CMake、C++17 编译器及 OpenCV、libbsnnrt 和 libbsrpc 开发文件。构建目录与启动脚本使用相同的芯片后缀。NX-3000-D008-M 上设 `CHIP=a1000`，NX-5000-D016-M 上设 `CHIP=c1200`。

```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" np3o-go2-policy
sh tools/run.sh np3o-go2-policy --chip "$CHIP"
sh tools/benchmark.sh np3o-go2-policy --chip "$CHIP"

# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

自行编译模型请参考 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库中的代码与文档遵循 MIT 许可，见 [LICENSE](./LICENSE)。

模型衍生自以下第三方项目与数据集，使用和分发编译后的模型同样须遵守其对应许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| Policy code and checkpoint | [LocomotionWithNP3O](https://github.com/ludanstacks/LocomotionWithNP3O) | BSD-3-Clause |
