"""
LiteInfer Python 算子测试脚本

通过 Python 调用 C 动态库，验证各算子的正确性。
与 C 端的 test_ops.c 对应，实现 Python 端的数据校验。

运行前提:
    1. 先编译 C 动态库
    2. pip install numpy

使用方式:
    cd LiteInfer/python/examples
    python test_ops.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liteinfer import LiteInfer
from liteinfer.utils import verify_output


# 测试计数器
tests_passed = 0
tests_failed = 0


def check(condition: bool, msg: str):
    """检查测试条件"""
    global tests_passed, tests_failed
    if condition:
        tests_passed += 1
        print(f"  [PASS] {msg}")
    else:
        tests_failed += 1
        print(f"  [FAIL] {msg}")


def test_linear(engine: LiteInfer):
    """测试全连接层"""
    print("\n--- Test: Linear Layer ---")
    
    # 输入: [[1, 2, 3]]
    input_data = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    
    # 权重: [[1,0,0], [0,1,0]]
    weight = np.array([[1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0]], dtype=np.float32)
    
    # 偏置: [0.5, -0.5]
    bias = np.array([0.5, -0.5], dtype=np.float32)
    
    output = engine.linear_forward(input_data, weight, bias)
    
    # 期望: [1+0.5, 2-0.5] = [1.5, 1.5]
    check(abs(output[0, 0] - 1.5) < 1e-5, "Linear output[0] == 1.5")
    check(abs(output[0, 1] - 1.5) < 1e-5, "Linear output[1] == 1.5")
    
    # 无偏置测试
    output2 = engine.linear_forward(input_data, weight)
    check(abs(output2[0, 0] - 1.0) < 1e-5, "Linear no bias output[0] == 1.0")
    check(abs(output2[0, 1] - 2.0) < 1e-5, "Linear no bias output[1] == 2.0")


def test_relu(engine: LiteInfer):
    """测试 ReLU"""
    print("\n--- Test: ReLU ---")
    
    input_data = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]], dtype=np.float32)
    output = engine.relu(input_data)
    
    expected = np.array([[0.0, 0.0, 0.0, 1.0, 2.0]], dtype=np.float32)
    check(np.allclose(output, expected, atol=1e-6), "ReLU forward correct")
    
    # 测试 2D 输入
    input_2d = np.array([[-1, 2], [3, -4]], dtype=np.float32)
    output_2d = engine.relu(input_2d)
    expected_2d = np.array([[0, 2], [3, 0]], dtype=np.float32)
    check(np.allclose(output_2d, expected_2d, atol=1e-6), "ReLU 2D correct")


def test_maxpool(engine: LiteInfer):
    """测试最大池化"""
    print("\n--- Test: MaxPool ---")
    
    # 输入 [1, 1, 4, 4]
    input_data = np.array([[
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16]
    ]], dtype=np.float32)
    
    output = engine.maxpool(input_data, kernel_size=(2, 2), stride=(2, 2))
    
    expected = np.array([[[[6, 8], [14, 16]]]], dtype=np.float32)
    check(np.allclose(output, expected, atol=1e-6), "MaxPool 2x2 stride=2 correct")
    
    # 测试 stride=1
    output_s1 = engine.maxpool(input_data, kernel_size=(2, 2), stride=(1, 1))
    check(output_s1.shape == (1, 1, 3, 3), "MaxPool stride=1 shape correct")
    check(abs(output_s1[0, 0, 0, 0] - 6) < 1e-6, "MaxPool stride=1 [0,0] == 6")


def test_conv2d(engine: LiteInfer):
    """测试 2D 卷积"""
    print("\n--- Test: Conv2D ---")
    
    # 输入 [1, 1, 3, 3]
    input_data = np.array([[
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ]], dtype=np.float32)
    
    # 卷积核 [1, 1, 2, 2]: 对角线检测
    weight = np.array([[[[1, 0], [0, 1]]]], dtype=np.float32)
    
    output = engine.conv2d(input_data, weight, stride=(1, 1), padding=(0, 0))
    
    # 期望:
    # [0,0]: 1*1+2*0+4*0+5*1 = 6
    # [0,1]: 2*1+3*0+5*0+6*1 = 8
    # [1,0]: 4*1+5*0+7*0+8*1 = 12
    # [1,1]: 5*1+6*0+8*0+9*1 = 14
    expected = np.array([[[[6, 8], [12, 14]]]], dtype=np.float32)
    check(np.allclose(output, expected, atol=1e-5), "Conv2D 3x3 kernel 2x2 correct")


def test_conv2d_multichannel(engine: LiteInfer):
    """测试多通道卷积"""
    print("\n--- Test: Conv2D Multi-Channel ---")
    
    # 输入 [1, 2, 3, 3]: 通道0全1, 通道1全2
    ch0 = np.ones((1, 1, 3, 3), dtype=np.float32)
    ch1 = np.full((1, 1, 3, 3), 2.0, dtype=np.float32)
    input_data = np.concatenate([ch0, ch1], axis=1)
    
    # 卷积核 [1, 2, 2, 2]: 通道0全1, 通道1全0.5
    w_ch0 = np.ones((1, 1, 2, 2), dtype=np.float32)
    w_ch1 = np.full((1, 1, 2, 2), 0.5, dtype=np.float32)
    weight = np.concatenate([w_ch0, w_ch1], axis=1)
    
    output = engine.conv2d(input_data, weight, stride=(1, 1), padding=(0, 0))
    
    # 每个输出位置: 4*1 + 4*0.5*2 = 4 + 4 = 8
    expected = np.full((1, 1, 2, 2), 8.0, dtype=np.float32)
    check(np.allclose(output, expected, atol=1e-5), "Conv2D multi-channel correct")


def test_batch_linear(engine: LiteInfer):
    """测试批量全连接"""
    print("\n--- Test: Batch Linear ---")
    
    # batch=2
    input_data = np.array([[1, 2], [3, 4]], dtype=np.float32)
    weight = np.array([[1, 0], [0, 1]], dtype=np.float32)
    
    output = engine.linear_forward(input_data, weight)
    
    # 恒等映射
    check(np.allclose(output, input_data, atol=1e-6), "Batch linear identity")


def main():
    """主函数"""
    print("=" * 60)
    print("  LiteInfer Python Ops Tests")
    print("=" * 60)
    
    try:
        engine = LiteInfer()
    except Exception as e:
        print(f"Error: {e}")
        print("Please build the C library first.")
        return
    
    engine.set_log_level(5)  # 关闭日志输出
    
    test_linear(engine)
    test_relu(engine)
    test_maxpool(engine)
    test_conv2d(engine)
    test_conv2d_multichannel(engine)
    test_batch_linear(engine)
    
    print("\n" + "=" * 60)
    print(f"  Results: {tests_passed} passed, {tests_failed} failed")
    print("=" * 60)
    
    return 0 if tests_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())