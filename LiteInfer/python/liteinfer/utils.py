"""
LiteInfer Python 工具函数模块

提供数据转换、验证、调试等辅助功能。

使用方式:
    from liteinfer.utils import numpy_to_c_array, verify_output
"""

import ctypes
from ctypes import POINTER, c_float, c_int
from typing import Optional, List, Tuple, Union


def numpy_to_c_array(arr) -> Tuple:
    """
    将 numpy 数组转换为 ctypes 数组
    
    Args:
        arr: numpy.ndarray，dtype 应为 float32
    
    Returns:
        (ctypes 指针, 元素个数, 引用对象)
        引用对象需要保持存活以防止 GC 回收
    """
    import numpy as np
    
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    ptr = arr.ctypes.data_as(POINTER(c_float))
    return ptr, arr.size, arr


def c_array_to_numpy(ptr, shape: tuple) -> 'numpy.ndarray':
    """
    将 ctypes 指针转换为 numpy 数组
    
    Args:
        ptr:   ctypes float 指针
        shape: 数组形状
    
    Returns:
        numpy.ndarray
    """
    import numpy as np
    
    total = 1
    for s in shape:
        total *= s
    
    # 从指针创建数组
    arr_type = c_float * total
    buf = ctypes.cast(ptr, POINTER(arr_type)).contents
    result = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
    
    return result


def print_array(data, name: str = "Array", max_elements: int = 20):
    """
    打印数组内容（用于调试）
    
    Args:
        data:        numpy 数组或 Python 列表
        name:        数组名称
        max_elements: 最多打印的元素数
    """
    import numpy as np
    
    if isinstance(data, np.ndarray):
        print(f"{name} shape={data.shape}, dtype={data.dtype}")
        flat = data.flatten()
        count = min(len(flat), max_elements)
        print(f"  [{', '.join(f'{x:.4f}' for x in flat[:count])}"
              + (", ..." if count < len(flat) else "") + "]")
    elif isinstance(data, (list, tuple)):
        flat = _flatten_list(data)
        count = min(len(flat), max_elements)
        print(f"{name} (list, size={len(flat)})")
        print(f"  [{', '.join(f'{x:.4f}' for x in flat[:count])}"
              + (", ..." if count < len(flat) else "") + "]")
    else:
        print(f"{name}: {data}")


def _flatten_list(nested) -> list:
    """递归扁平化嵌套列表"""
    result = []
    for item in nested:
        if isinstance(item, (list, tuple)):
            result.extend(_flatten_list(item))
        else:
            result.append(float(item))
    return result


def verify_output(actual, expected, tolerance: float = 1e-5, 
                  name: str = "Output") -> bool:
    """
    验证输出是否与期望值匹配
    
    Args:
        actual:    实际输出（numpy 数组或列表）
        expected:  期望输出（numpy 数组或列表）
        tolerance: 容差
        name:      输出名称（用于打印）
    
    Returns:
        True 如果匹配，False 如果不匹配
    """
    import numpy as np
    
    actual = np.array(actual, dtype=np.float32).flatten()
    expected = np.array(expected, dtype=np.float32).flatten()
    
    if len(actual) != len(expected):
        print(f"[FAIL] {name}: size mismatch ({len(actual)} vs {len(expected)})")
        return False
    
    max_diff = np.max(np.abs(actual - expected))
    match = max_diff <= tolerance
    
    if match:
        print(f"[PASS] {name}: max_diff={max_diff:.6f} (tolerance={tolerance})")
    else:
        print(f"[FAIL] {name}: max_diff={max_diff:.6f} (tolerance={tolerance})")
        # 打印前几个不匹配的值
        for i in range(min(len(actual), 10)):
            if abs(actual[i] - expected[i]) > tolerance:
                print(f"  [{i}] actual={actual[i]:.6f}, expected={expected[i]:.6f}")
    
    return match


def create_test_input(shape: tuple, value: float = 1.0) -> 'numpy.ndarray':
    """
    创建测试用输入数据
    
    Args:
        shape: 数组形状
        value: 填充值
    
    Returns:
        numpy.ndarray (float32)
    """
    import numpy as np
    return np.full(shape, value, dtype=np.float32)


def create_random_input(shape: tuple, low: float = -1.0, 
                        high: float = 1.0) -> 'numpy.ndarray':
    """
    创建随机测试输入数据
    
    Args:
        shape: 数组形状
        low:   最小值
        high:  最大值
    
    Returns:
        numpy.ndarray (float32)
    """
    import numpy as np
    return np.random.uniform(low, high, shape).astype(np.float32)


def create_identity_matrix(size: int) -> 'numpy.ndarray':
    """
    创建单位矩阵
    
    Args:
        size: 矩阵大小
    
    Returns:
        numpy.ndarray (float32)
    """
    import numpy as np
    return np.eye(size, dtype=np.float32)