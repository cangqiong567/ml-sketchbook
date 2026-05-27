"""
LiteInfer Python 高层模型封装

提供面向用户的高级 Python 接口，封装底层 ctypes 调用细节。
用户无需关心内存管理和 C 类型转换。

使用方式:
    from liteinfer import LiteInfer
    
    # 初始化
    engine = LiteInfer("./build/liteinfer.dll")
    
    # 全连接推理
    output = engine.linear_forward(input_data, weight_data, bias_data)
    
    # ReLU
    output = engine.relu(input_data)
    
    # 卷积
    output = engine.conv2d(input_data, weight_data, bias_data, ...)
    
    # 池化
    output = engine.maxpool(input_data, ...)
"""

import ctypes
from ctypes import POINTER, c_float, c_int
from typing import Optional, List, Tuple

from .binding import LiteInferLib, LiteInferError


class LiteInfer:
    """
    LiteInfer 高层推理接口
    
    封装底层 C 库调用，提供 Pythonic 的推理接口。
    自动处理数据类型转换和内存管理。
    
    Example:
        >>> engine = LiteInfer("./build/liteinfer.dll")
        >>> import numpy as np
        >>> input_data = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        >>> weight = np.eye(3, dtype=np.float32)
        >>> output = engine.linear_forward(input_data, weight)
        >>> print(output)
        [[1. 2. 3.]]
    """
    
    def __init__(self, lib_path: Optional[str] = None):
        """
        初始化 LiteInfer 引擎
        
        Args:
            lib_path: C 动态库路径。若为 None，自动搜索。
        """
        self._lib = LiteInferLib(lib_path)
        self._lib.init()
        self._initialized = True
    
    def __del__(self):
        """析构函数，自动清理资源"""
        if hasattr(self, '_initialized') and self._initialized:
            try:
                self._lib.cleanup()
            except Exception:
                pass
    
    def __enter__(self):
        """支持 with 语句"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """with 语句退出时清理"""
        self._lib.cleanup()
        self._initialized = False
        return False
    
    # ======================================================================
    # 属性
    # ======================================================================
    
    @property
    def version(self) -> str:
        """获取版本字符串"""
        return self._lib.version()
    
    @property
    def memory_usage(self) -> int:
        """获取当前内存使用量（字节）"""
        return self._lib.get_memory_usage()
    
    @property
    def peak_memory_usage(self) -> int:
        """获取峰值内存使用量（字节）"""
        return self._lib.get_peak_memory_usage()
    
    # ======================================================================
    # 配置
    # ======================================================================
    
    def set_log_level(self, level: int):
        """
        设置日志级别
        
        Args:
            level: 0=DEBUG, 1=INFO, 2=WARN, 3=ERROR, 4=FATAL, 5=NONE
        """
        self._lib.set_log_level(level)
    
    # ======================================================================
    # 数据转换辅助
    # ======================================================================
    
    @staticmethod
    def _to_float_ptr(data) -> Tuple[POINTER(c_float), int]:
        """
        将 Python 列表或 numpy 数组转换为 ctypes float 指针
        
        Args:
            data: Python list, tuple, 或 numpy.ndarray
        
        Returns:
            (ctypes float 指针, 元素个数)
        """
        import numpy as np
        
        if isinstance(data, np.ndarray):
            # 确保是 float32 连续数组
            arr = np.ascontiguousarray(data, dtype=np.float32)
            ptr = arr.ctypes.data_as(POINTER(c_float))
            return ptr, arr.size, arr  # 返回 arr 以防止 GC
        elif isinstance(data, (list, tuple)):
            # 扁平化嵌套列表
            flat = LiteInfer._flatten(data)
            arr = (c_float * len(flat))(*flat)
            return ctypes.cast(arr, POINTER(c_float)), len(flat), arr
        else:
            raise LiteInferError(-1, f"Unsupported data type: {type(data)}")
    
    @staticmethod
    def _flatten(nested) -> list:
        """递归扁平化嵌套列表"""
        result = []
        for item in nested:
            if isinstance(item, (list, tuple)):
                result.extend(LiteInfer._flatten(item))
            else:
                result.append(float(item))
        return result
    
    @staticmethod
    def _get_shape(data) -> list:
        """获取嵌套列表或 numpy 数组的形状"""
        import numpy as np
        if isinstance(data, np.ndarray):
            return list(data.shape)
        elif isinstance(data, (list, tuple)):
            shape = []
            current = data
            while isinstance(current, (list, tuple)):
                shape.append(len(current))
                if len(current) > 0:
                    current = current[0]
                else:
                    break
            return shape
        return [len(data)]
    
    # ======================================================================
    # 算子接口
    # ======================================================================
    
    def linear_forward(self, input_data, weight_data, 
                       bias_data=None) -> 'numpy.ndarray':
        """
        全连接层前向计算
        
        Args:
            input_data:  输入数据 [batch_size, in_features]
            weight_data: 权重数据 [out_features, in_features]
            bias_data:   偏置数据 [out_features]，可选
        
        Returns:
            输出数据 [batch_size, out_features]
        """
        import numpy as np
        
        input_shape = self._get_shape(input_data)
        weight_shape = self._get_shape(weight_data)
        
        if len(input_shape) != 2 or len(weight_shape) != 2:
            raise LiteInferError(-1, "input and weight must be 2D")
        
        batch_size = input_shape[0]
        in_features = input_shape[1]
        out_features = weight_shape[0]
        
        if weight_shape[1] != in_features:
            raise LiteInferError(-4, 
                f"weight in_features ({weight_shape[1]}) != input in_features ({in_features})")
        
        # 转换数据
        in_ptr, _, in_ref = self._to_float_ptr(input_data)
        w_ptr, _, w_ref = self._to_float_ptr(weight_data)
        
        if bias_data is not None:
            b_ptr, _, b_ref = self._to_float_ptr(bias_data)
        else:
            b_ptr = None
            b_ref = None
        
        # 分配输出
        output = np.zeros((batch_size, out_features), dtype=np.float32)
        out_ptr = output.ctypes.data_as(POINTER(c_float))
        
        # 调用 C
        self._lib.quick_linear(
            in_ptr, w_ptr, b_ptr, out_ptr,
            batch_size, in_features, out_features
        )
        
        return output
    
    def relu(self, input_data) -> 'numpy.ndarray':
        """
        ReLU 激活函数
        
        Args:
            input_data: 输入数据（任意形状）
        
        Returns:
            输出数据（同形状）
        """
        import numpy as np
        
        arr = np.ascontiguousarray(input_data, dtype=np.float32)
        output = np.zeros_like(arr)
        
        in_ptr = arr.ctypes.data_as(POINTER(c_float))
        out_ptr = output.ctypes.data_as(POINTER(c_float))
        
        self._lib.quick_relu(in_ptr, out_ptr, arr.size)
        
        return output.reshape(arr.shape)
    
    def conv2d(self, input_data, weight_data, bias_data=None,
               stride=(1, 1), padding=(0, 0)) -> 'numpy.ndarray':
        """
        2D 卷积前向计算
        
        Args:
            input_data:  输入数据 [N, C_in, H, W]
            weight_data: 权重数据 [C_out, C_in, kH, kW]
            bias_data:   偏置数据 [C_out]，可选
            stride:      步长 (stride_h, stride_w)
            padding:     填充 (pad_h, pad_w)
        
        Returns:
            输出数据 [N, C_out, out_h, out_w]
        """
        import numpy as np
        
        in_shape = self._get_shape(input_data)
        w_shape = self._get_shape(weight_data)
        
        if len(in_shape) != 4 or len(w_shape) != 4:
            raise LiteInferError(-1, "input and weight must be 4D")
        
        batch, in_channels, in_h, in_w = in_shape
        out_channels, _, kernel_h, kernel_w = w_shape
        
        stride_h, stride_w = stride
        pad_h, pad_w = padding
        
        # 计算输出尺寸
        out_h = (in_h - kernel_h + 2 * pad_h) // stride_h + 1
        out_w = (in_w - kernel_w + 2 * pad_w) // stride_w + 1
        
        # 转换数据
        in_ptr, _, in_ref = self._to_float_ptr(input_data)
        w_ptr, _, w_ref = self._to_float_ptr(weight_data)
        
        if bias_data is not None:
            b_ptr, _, b_ref = self._to_float_ptr(bias_data)
        else:
            b_ptr = None
            b_ref = None
        
        # 分配输出
        output = np.zeros((batch, out_channels, out_h, out_w), dtype=np.float32)
        out_ptr = output.ctypes.data_as(POINTER(c_float))
        
        # 调用 C
        self._lib.quick_conv2d(
            in_ptr, w_ptr, b_ptr, out_ptr,
            batch, in_channels, out_channels,
            in_h, in_w, kernel_h, kernel_w,
            stride_h, stride_w, pad_h, pad_w
        )
        
        return output
    
    def maxpool(self, input_data, kernel_size=(2, 2),
                stride=(2, 2), padding=(0, 0)) -> 'numpy.ndarray':
        """
        最大池化前向计算
        
        Args:
            input_data:  输入数据 [N, C, H, W]
            kernel_size: 池化窗口大小 (kernel_h, kernel_w)
            stride:      步长 (stride_h, stride_w)
            padding:     填充 (pad_h, pad_w)
        
        Returns:
            输出数据 [N, C, out_h, out_w]
        """
        import numpy as np
        
        in_shape = self._get_shape(input_data)
        
        if len(in_shape) != 4:
            raise LiteInferError(-1, "input must be 4D [N, C, H, W]")
        
        batch, channels, in_h, in_w = in_shape
        kernel_h, kernel_w = kernel_size
        stride_h, stride_w = stride
        pad_h, pad_w = padding
        
        # 计算输出尺寸
        out_h = (in_h - kernel_h + 2 * pad_h) // stride_h + 1
        out_w = (in_w - kernel_w + 2 * pad_w) // stride_w + 1
        
        # 转换数据
        in_ptr, _, in_ref = self._to_float_ptr(input_data)
        
        # 分配输出
        output = np.zeros((batch, channels, out_h, out_w), dtype=np.float32)
        out_ptr = output.ctypes.data_as(POINTER(c_float))
        
        # 调用 C
        self._lib.quick_maxpool(
            in_ptr, out_ptr,
            batch, channels, in_h, in_w,
            kernel_h, kernel_w,
            stride_h, stride_w,
            pad_h, pad_w
        )
        
        return output
    
    # ======================================================================
    # 诊断
    # ======================================================================
    
    def print_memory_report(self):
        """打印内存使用报告"""
        self._lib.print_memory_report()