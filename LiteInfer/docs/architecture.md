# LiteInfer 架构设计文档

## 1. 项目概述

LiteInfer 是一个自研的轻量化嵌入式 AI 推理框架，采用 **C 底层 + Python 上层** 的混合架构设计。

### 设计目标
- **轻量化**: 纯 C 实现，零第三方依赖，可移植到嵌入式 ARM 设备
- **模块化**: 按功能拆分模块，方便迭代扩展
- **易用性**: Python 上层工具链，降低使用门槛
- **可扩展**: 预留量化、硬件加速、更多算子的扩展接口

## 2. 分层架构

```
┌─────────────────────────────────────────────────┐
│              Python 工具链 (上层)                 │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐ │
│  │ binding  │ │  model   │ │  utils/examples  │ │
│  │ (ctypes) │ │ (封装)    │ │  (工具/示例)     │ │
│  └────┬─────┘ └────┬─────┘ └────────┬─────────┘ │
│       │            │                │            │
├───────┼────────────┼────────────────┼────────────┤
│       ▼            ▼                ▼            │
│  ┌─────────────────────────────────────────────┐ │
│  │         C 动态库导出接口 (export)            │ │
│  │         liteinfer.h / liteinfer.c           │ │
│  └─────────────────────┬───────────────────────┘ │
│                        │                         │
│  ┌─────────────────────┼───────────────────────┐ │
│  │              C 推理引擎 (core)              │ │
│  │  ┌──────────┐ ┌──────────┐ ┌─────────────┐ │ │
│  │  │  tensor  │ │  memory  │ │infer_engine │ │ │
│  │  │  (张量)  │ │  (内存)  │ │  (推理引擎) │ │ │
│  │  └──────────┘ └──────────┘ └─────────────┘ │ │
│  └─────────────────────┬───────────────────────┘ │
│                        │                         │
│  ┌─────────────────────┼───────────────────────┐ │
│  │              C 算子层 (ops)                 │ │
│  │  ┌────────┐ ┌────────────┐ ┌──────────┐    │ │
│  │  │ linear │ │ activation │ │ pooling  │    │ │
│  │  │(全连接)│ │  (激活)    │ │  (池化)  │    │ │
│  │  └────────┘ └────────────┘ └──────────┘    │ │
│  │  ┌────────┐ ┌────────────────────────────┐ │ │
│  │  │  conv  │ │     ops.h (统一入口)       │ │ │
│  │  │ (卷积) │ │                            │ │ │
│  │  └────────┘ └────────────────────────────┘ │ │
│  └─────────────────────────────────────────────┘ │
│                                                  │
│  ┌─────────────────────────────────────────────┐ │
│  │           C 工具层 (utils)                  │ │
│  │  ┌──────────┐ ┌──────────────────────────┐ │ │
│  │  │  logger  │ │       common.h           │ │ │
│  │  │  (日志)  │ │  (通用定义/错误码/宏)    │ │ │
│  │  └──────────┘ └──────────────────────────┘ │ │
│  └─────────────────────────────────────────────┘ │
│              C 语言底层推理核心                    │
└─────────────────────────────────────────────────┘
```

## 3. 模块详解

### 3.1 工具层 (utils)

| 文件 | 功能 |
|------|------|
| `common.h` | 通用定义：错误码、数据类型、平台检测、动态库导出宏、工具宏 |
| `logger.h/c` | 轻量级日志系统：多级别日志、文件输出、时间戳 |

### 3.2 核心层 (core)

| 文件 | 功能 |
|------|------|
| `tensor.h/c` | NCHW 四维张量：创建/销毁、数据操作、元素访问、reshape、转置 |
| `memory.h/c` | 内存管理：分配/释放、对齐分配、内存统计、内存池预留 |
| `infer_engine.h/c` | 推理引擎：层管理、顺序执行、双缓冲策略 |

### 3.3 算子层 (ops)

| 文件 | 功能 |
|------|------|
| `ops.h` | 算子统一入口，汇总所有算子头文件 |
| `linear.h/c` | 全连接层：矩阵乘法 + 偏置 |
| `activation.h/c` | 激活函数：ReLU、Sigmoid、Tanh、LeakyReLU、GELU、Softmax |
| `pooling.h/c` | 池化层：最大池化、平均池化、全局平均池化 |
| `conv.h/c` | 卷积层：2D 卷积、深度可分离卷积(预留)、转置卷积(预留) |

### 3.4 导出层 (export)

| 文件 | 功能 |
|------|------|
| `liteinfer.h/c` | 对外统一 API：版本查询、初始化/清理、快捷推理接口、内存统计 |

### 3.5 Python 工具链

| 文件 | 功能 |
|------|------|
| `binding.py` | ctypes 绑定：加载动态库、定义函数签名、错误处理 |
| `model.py` | 高层封装：Pythonic 接口、自动类型转换、numpy 集成 |
| `utils.py` | 工具函数：数据转换、验证、调试打印 |
| `demo_infer.py` | 推理演示：全连接、ReLU、卷积、池化完整示例 |
| `test_ops.py` | Python 端算子测试 |

## 4. 数据流

### 4.1 推理流程

```
输入数据 (Python numpy)
    │
    ▼
ctypes 类型转换 (Python binding)
    │
    ▼
C 动态库 API 调用 (export/liteinfer.c)
    │
    ▼
推理引擎逐层执行 (core/infer_engine.c)
    │
    ├── 第 1 层: Linear + ReLU
    │   ├── linear.c: 矩阵乘法
    │   └── activation.c: ReLU
    │
    ├── 第 2 层: Conv2D + ReLU
    │   ├── conv.c: 2D 卷积
    │   └── activation.c: ReLU
    │
    ├── 第 3 层: MaxPool
    │   └── pooling.c: 最大池化
    │
    └── 第 N 层: ...
    │
    ▼
输出数据 (float* → Python numpy)
```

### 4.2 内存布局 (NCHW)

```
张量 [N=2, C=3, H=4, W=4]:

内存地址:  0                              N*C*H*W
           ├────────────┬────────────┤
           │  Batch 0   │  Batch 1   │
           ├─────┬──────┼─────┬──────┤
           │ Ch0 │ Ch1  │ Ch0 │ Ch1  │ ...
           ├─────┼──────┼─────┼──────┤
           │ H×W │ H×W  │ H×W │ H×W  │
           └─────┴──────┴─────┴──────┘

索引计算:
  data[n][c][h][w] = data[n*C*H*W + c*H*W + h*W + w]
```

## 5. 扩展方向

### 5.1 算子扩展

在 `src/ops/` 下新增算子文件，然后在 `ops.h` 中添加 `#include`：

```c
// src/ops/batchnorm.h
LITEINFER_API LiteInferStatus liteinfer_batchnorm_forward(...);

// src/ops/ops.h
#include "batchnorm.h"
```

### 5.2 量化支持

张量结构体已预留量化参数：
```c
typedef struct {
    ...
    float scale;        // 量化缩放因子
    int32_t zero_point; // 量化零点
} LiteInferTensor;
```

### 5.3 硬件适配

设备枚举已预留：
```c
typedef enum {
    LITEINFER_DEVICE_CPU = 0,
    LITEINFER_DEVICE_ARM = 1,  // ARM NEON
    LITEINFER_DEVICE_DSP = 2,  // DSP 加速
    LITEINFER_DEVICE_NPU = 3   // NPU 加速
} LiteInferDeviceType;
```

### 5.4 模型转换

预留接口：
```c
LITEINFER_API LiteInferStatus liteinfer_engine_load_model(
    LiteInferEngine* engine, const char* filepath);
```

## 6. 构建系统

### CMake 目标

| 目标 | 类型 | 说明 |
|------|------|------|
| `liteinfer` | SHARED | 动态库 (.dll/.so/.dylib) |
| `liteinfer_static` | STATIC | 静态库 (.lib/.a) |
| `test_tensor` | EXECUTABLE | 张量测试 |
| `test_ops` | EXECUTABLE | 算子测试 |
| `test_infer` | EXECUTABLE | 推理引擎测试 |

### 编译命令

```bash
# Windows (MSVC)
mkdir build && cd build
cmake .. -G "Visual Studio 17 2022"
cmake --build . --config Release

# Linux/macOS
mkdir build && cd build
cmake ..
make -j$(nproc)

# ARM 交叉编译
cmake .. -DCMAKE_TOOLCHAIN_FILE=arm-toolchain.cmake
```

## 7. 编码规范

- **命名**: 模块前缀 `liteinfer_`，小写下划线风格
- **注释**: Doxygen 风格，每个函数/结构体/枚举都有文档
- **错误处理**: 统一使用 `LiteInferStatus` 返回码
- **内存管理**: 通过 `memory.h` 统一管理，支持统计和泄漏检测
- **头文件保护**: `#ifndef LITEINFER_XXX_H` 格式
- **C++ 兼容**: 所有头文件使用 `extern "C"` 包裹