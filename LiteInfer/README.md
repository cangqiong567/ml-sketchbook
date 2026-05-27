# LiteInfer - 轻量化嵌入式 AI 推理框架

## 项目简介

LiteInfer 是一个自研的轻量化嵌入式 AI 推理框架，采用纯 C 语言实现底层推理核心，Python 上层工具链混合开发的架构设计。

## 技术栈

- **底层核心**: 纯 C 语言，无第三方依赖
- **上层工具**: Python + ctypes
- **构建系统**: CMake
- **目标平台**: 跨平台，支持嵌入式 ARM 设备

## 项目结构

```
LiteInfer/
├── CMakeLists.txt              # CMake 构建配置
├── README.md                   # 项目说明
├── src/                        # C 源码目录
│   ├── core/                   # 核心模块
│   │   ├── tensor.h/c          # 张量结构与操作
│   │   ├── memory.h/c          # 内存管理
│   │   └── infer_engine.h/c    # 推理引擎
│   ├── ops/                    # 算子模块
│   │   ├── ops.h               # 算子统一接口
│   │   ├── linear.h/c          # 全连接层
│   │   ├── activation.h/c      # 激活函数
│   │   ├── pooling.h/c         # 池化层
│   │   └── conv.h/c            # 卷积层
│   ├── export/                 # 导出接口
│   │   ├── liteinfer.h         # 对外 API 头文件
│   │   └── liteinfer.c         # 对外 API 实现
│   └── utils/                  # 工具模块
│       ├── logger.h/c          # 日志系统
│       └── common.h            # 通用定义
├── python/                     # Python 工具链
│   ├── liteinfer/              # Python 包
│   │   ├── __init__.py
│   │   ├── binding.py          # ctypes 绑定
│   │   ├── model.py            # 模型封装
│   │   └── utils.py            # 工具函数
│   └── examples/               # 示例代码
│       ├── demo_infer.py       # 推理演示
│       └── test_ops.py         # 算子测试
├── tests/                      # C 单元测试
│   ├── test_tensor.c
│   ├── test_ops.c
│   └── test_infer.c
├── include/                    # 公共头文件
│   └── liteinfer/
│       └── liteinfer.h
└── docs/                       # 文档
    └── architecture.md
```

## 构建说明

### 编译 C 动态库

```bash
# 创建构建目录
mkdir build && cd build

# 配置 CMake
cmake ..

# 编译
cmake --build .

# 或者使用 make
make
```

### Python 调用

```python
from liteinfer import LiteInfer

# 初始化推理引擎
engine = LiteInfer("./build/libliteinfer.dll")  # Windows
# engine = LiteInfer("./build/libliteinfer.so")  # Linux

# 执行推理
result = engine.linear_forward(input_data, weights, bias, in_features, out_features, batch_size)
```

## 已实现算子

- [x] 全连接层 (Linear/Fully Connected)
- [x] ReLU 激活函数
- [x] 最大池化 (Max Pooling)
- [x] 基础卷积 (Conv2D)

## 扩展方向

- [ ] 更多卷积优化算法 (Winograd, im2col)
- [ ] INT8 量化支持
- [ ] PyTorch 模型权重解析转换
- [ ] 图像预处理模块
- [ ] 嵌入式部署适配 (ARM NEON, DSP)
- [ ] 更多算子支持 (BatchNorm, Softmax, LSTM)

## 许可证

MIT License