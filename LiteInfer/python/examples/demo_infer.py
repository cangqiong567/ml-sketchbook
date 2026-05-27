"""
LiteInfer 推理演示脚本

演示如何使用 Python 调用 LiteInfer C 动态库进行推理。
包含全连接、ReLU、卷积、池化的完整示例。

运行前提:
    1. 先编译 C 动态库: cd build && cmake .. && cmake --build .
    2. 安装 numpy: pip install numpy
    3. 运行: python demo_infer.py

使用方式:
    cd LiteInfer/python/examples
    python demo_infer.py
"""

import sys
import os
import numpy as np

# 添加父目录到路径，以便导入 liteinfer 包
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liteinfer import LiteInfer
from liteinfer.utils import verify_output, print_array


def demo_version_info(engine: LiteInfer):
    """演示：版本信息查询"""
    print("=" * 60)
    print("  Demo 1: Version Info")
    print("=" * 60)
    print(f"  LiteInfer Version: {engine.version}")
    print()


def demo_linear_layer(engine: LiteInfer):
    """演示：全连接层推理"""
    print("=" * 60)
    print("  Demo 2: Linear Layer (Fully Connected)")
    print("=" * 60)
    
    # 输入: batch=1, in_features=4
    input_data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    
    # 权重: out_features=3, in_features=4
    weight = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float32)
    
    # 偏置: out_features=3
    bias = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    
    # 执行推理
    output = engine.linear_forward(input_data, weight, bias)
    
    print(f"  Input shape:  {input_data.shape}")
    print(f"  Weight shape: {weight.shape}")
    print(f"  Bias shape:   {bias.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Input:  {input_data}")
    print(f"  Output: {output}")
    
    # 验证: output = input @ weight.T + bias = [1.1, 2.2, 3.3]
    expected = np.array([[1.1, 2.2, 3.3]], dtype=np.float32)
    verify_output(output, expected, name="Linear Output")
    print()


def demo_relu_activation(engine: LiteInfer):
    """演示：ReLU 激活函数"""
    print("=" * 60)
    print("  Demo 3: ReLU Activation")
    print("=" * 60)
    
    input_data = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]], dtype=np.float32)
    output = engine.relu(input_data)
    
    print(f"  Input:  {input_data}")
    print(f"  Output: {output}")
    
    expected = np.array([[0.0, 0.0, 0.0, 1.0, 2.0]], dtype=np.float32)
    verify_output(output, expected, name="ReLU Output")
    print()


def demo_conv2d(engine: LiteInfer):
    """演示：2D 卷积"""
    print("=" * 60)
    print("  Demo 4: 2D Convolution")
    print("=" * 60)
    
    # 输入: [N=1, C=1, H=4, W=4]
    input_data = np.array([[[ 
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16]
    ]]], dtype=np.float32)
    
    # 卷积核: [C_out=1, C_in=1, kH=2, kW=2] - 边缘检测核
    weight = np.array([[[ 
        [1, -1],
        [-1, 1]
    ]]], dtype=np.float32)
    
    # 执行卷积: stride=1, padding=0
    output = engine.conv2d(input_data, weight, stride=(1, 1), padding=(0, 0))
    
    print(f"  Input shape:  {input_data.shape}")
    print(f"  Kernel shape: {weight.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Input:")
    print(f"    {input_data[0, 0]}")
    print(f"  Kernel:")
    print(f"    {weight[0, 0]}")
    print(f"  Output:")
    print(f"    {output[0, 0]}")
    
    # 手工验证第一个输出值:
    # 1*1 + 2*(-1) + 5*(-1) + 6*1 = 1 - 2 - 5 + 6 = 0
    print(f"  Expected output[0,0,0,0] = 1*1 + 2*(-1) + 5*(-1) + 6*1 = 0")
    print()


def demo_maxpool(engine: LiteInfer):
    """演示：最大池化"""
    print("=" * 60)
    print("  Demo 5: Max Pooling")
    print("=" * 60)
    
    # 输入: [N=1, C=1, H=4, W=4]
    input_data = np.array([[[ 
        [1, 3, 2, 4],
        [5, 7, 6, 8],
        [9, 11, 10, 12],
        [13, 15, 14, 16]
    ]]], dtype=np.float32)
    
    # 2x2 最大池化, stride=2
    output = engine.maxpool(input_data, kernel_size=(2, 2), stride=(2, 2))
    
    print(f"  Input shape:  {input_data.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Input:")
    print(f"    {input_data[0, 0]}")
    print(f"  Output (2x2 maxpool, stride=2):")
    print(f"    {output[0, 0]}")
    
    # 验证: 每个 2x2 窗口取最大值
    expected = np.array([[
        [7, 8],
        [15, 16]
    ]], dtype=np.float32)
    verify_output(output, expected, name="MaxPool Output")
    print()


def demo_two_layer_network(engine: LiteInfer):
    """演示：两层全连接网络"""
    print("=" * 60)
    print("  Demo 6: Two-Layer FC Network")
    print("=" * 60)
    
    # 模拟一个简单的分类网络
    # Input(4) -> Linear(4->8) -> ReLU -> Linear(8->3) -> Output(3)
    
    np.random.seed(42)
    
    # 输入
    input_data = np.random.randn(1, 4).astype(np.float32)
    
    # 第一层
    w1 = np.random.randn(8, 4).astype(np.float32) * 0.5
    b1 = np.zeros(8, dtype=np.float32)
    
    # 第二层
    w2 = np.random.randn(3, 8).astype(np.float32) * 0.5
    b2 = np.zeros(3, dtype=np.float32)
    
    # 前向传播
    h1 = engine.linear_forward(input_data, w1, b1)  # Linear 1
    h1_relu = engine.relu(h1)                         # ReLU
    output = engine.linear_forward(h1_relu, w2, b2)   # Linear 2
    
    print(f"  Input shape:      {input_data.shape}")
    print(f"  Hidden layer:     {h1.shape}")
    print(f"  After ReLU:       {h1_relu.shape}")
    print(f"  Output shape:     {output.shape}")
    print(f"  Input:  {input_data}")
    print(f"  Output: {output}")
    print(f"  (Output values are random weights, just verifying shapes)")
    print()


def demo_memory_stats(engine: LiteInfer):
    """演示：内存统计"""
    print("=" * 60)
    print("  Demo 7: Memory Statistics")
    print("=" * 60)
    
    print(f"  Current memory usage: {engine.memory_usage} bytes")
    print(f"  Peak memory usage:    {engine.peak_memory_usage} bytes")
    print()


def main():
    """主函数"""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " LiteInfer Python Demo".center(58) + "║")
    print("║" + " Lightweight Embedded AI Inference Framework".center(58) + "║")
    print("╚" + "═" * 58 + "╝")
    print()
    
    # 初始化引擎
    # 注意：需要先编译 C 动态库
    try:
        engine = LiteInfer()
    except Exception as e:
        print(f"Error: {e}")
        print()
        print("Please build the C library first:")
        print("  cd LiteInfer")
        print("  mkdir build && cd build")
        print("  cmake ..")
        print("  cmake --build .")
        print()
        return
    
    # 运行所有演示
    demo_version_info(engine)
    demo_linear_layer(engine)
    demo_relu_activation(engine)
    demo_conv2d(engine)
    demo_maxpool(engine)
    demo_two_layer_network(engine)
    demo_memory_stats(engine)
    
    # 打印内存报告
    engine.print_memory_report()
    
    print("=" * 60)
    print("  All demos completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()