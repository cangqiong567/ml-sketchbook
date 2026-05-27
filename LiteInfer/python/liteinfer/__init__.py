"""
LiteInfer Python 工具链

提供 Python 接口调用 C 底层推理引擎。
通过 ctypes 调用编译好的动态库，实现跨语言调用。

使用方式:
    from liteinfer import LiteInfer
    
    engine = LiteInfer("./build/liteinfer.dll")
    result = engine.linear_forward(input_data, weight_data, bias_data, ...)
"""

from .binding import LiteInferLib
from .model import LiteInfer
from .utils import (
    numpy_to_c_array,
    c_array_to_numpy,
    print_array,
    verify_output,
)

__version__ = "1.0.0"
__all__ = [
    "LiteInfer",
    "LiteInferLib",
    "numpy_to_c_array",
    "c_array_to_numpy",
    "print_array",
    "verify_output",
]