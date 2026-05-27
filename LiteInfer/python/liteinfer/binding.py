"""
LiteInfer Python ctypes 绑定模块

通过 ctypes 加载 C 编译的动态库，定义所有导出函数的 Python 接口。
这是 Python 调用 C 底层的桥梁。

使用方式:
    lib = LiteInferLib("./build/liteinfer.dll")
    lib.init()
    result = lib.quick_linear(input_data, weight_data, bias_data, ...)
    lib.cleanup()
"""

import ctypes
import os
import sys
from ctypes import (
    c_int, c_float, c_char_p, c_void_p, c_longlong,
    POINTER, byref, Array
)
from typing import Optional, List


# ============================================================================
# 错误码定义（与 C 端 common.h 保持一致）
# ============================================================================

class LiteInferStatus:
    """LiteInfer 错误码"""
    OK                  =  0
    ERR_INVALID_PARAM   = -1
    ERR_NULL_POINTER    = -2
    ERR_OUT_OF_MEMORY   = -3
    ERR_SHAPE_MISMATCH  = -4
    ERR_UNSUPPORTED_OP  = -5
    ERR_FILE_NOT_FOUND  = -6
    ERR_FILE_READ       = -7
    ERR_FILE_WRITE      = -8
    ERR_INVALID_MODEL   = -9
    ERR_INFERENCE_FAILED = -10
    ERR_NOT_INITIALIZED = -11
    ERR_ALREADY_INIT    = -12
    ERR_UNKNOWN         = -99

    @staticmethod
    def to_string(code: int) -> str:
        """将错误码转换为可读字符串"""
        names = {
            0: "OK",
            -1: "ERR_INVALID_PARAM",
            -2: "ERR_NULL_POINTER",
            -3: "ERR_OUT_OF_MEMORY",
            -4: "ERR_SHAPE_MISMATCH",
            -5: "ERR_UNSUPPORTED_OP",
            -6: "ERR_FILE_NOT_FOUND",
            -7: "ERR_FILE_READ",
            -8: "ERR_FILE_WRITE",
            -9: "ERR_INVALID_MODEL",
            -10: "ERR_INFERENCE_FAILED",
            -11: "ERR_NOT_INITIALIZED",
            -12: "ERR_ALREADY_INIT",
            -99: "ERR_UNKNOWN",
        }
        return names.get(code, f"UNKNOWN({code})")


# ============================================================================
# 异常类
# ============================================================================

class LiteInferError(Exception):
    """LiteInfer 运行时异常"""
    def __init__(self, code: int, message: str = ""):
        self.code = code
        self.message = message or LiteInferStatus.to_string(code)
        super().__init__(f"[LiteInfer Error {code}] {self.message}")


# ============================================================================
# 动态库加载与绑定
# ============================================================================

class LiteInferLib:
    """
    LiteInfer C 动态库绑定类
    
    负责加载编译好的动态库，并绑定所有导出函数的 ctypes 签名。
    
    Attributes:
        lib_path: 动态库文件路径
        lib: ctypes 加载的库对象
    """
    
    def __init__(self, lib_path: Optional[str] = None):
        """
        初始化并加载动态库
        
        Args:
            lib_path: 动态库路径。若为 None，自动搜索默认构建目录。
        
        Raises:
            LiteInferError: 动态库加载失败
        """
        self.lib_path = lib_path or self._find_library()
        self.lib = None
        self._load_library()
        self._setup_functions()
    
    def _find_library(self) -> str:
        """
        自动搜索动态库文件
        
        搜索顺序:
        1. 当前目录下的 build/ 子目录
        2. 上级目录下的 build/ 子目录
        3. 环境变量 LITEINFER_LIB_PATH 指定的路径
        
        Returns:
            动态库文件路径
        """
        # 确定平台对应的库文件名
        if sys.platform == "win32":
            lib_names = ["liteinfer.dll", "libliteinfer.dll"]
        elif sys.platform == "darwin":
            lib_names = ["libliteinfer.dylib"]
        else:
            lib_names = ["libliteinfer.so"]
        
        # 搜索路径列表（包含 Release/Debug 子目录）
        base_dirs = [
            os.path.join(os.path.dirname(__file__), "..", "..", "build"),
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "build"),
            os.getcwd(),
        ]
        search_dirs = []
        for d in base_dirs:
            search_dirs.append(d)
            search_dirs.append(os.path.join(d, "Release"))
            search_dirs.append(os.path.join(d, "Debug"))
        
        # 环境变量
        env_path = os.environ.get("LITEINFER_LIB_PATH")
        if env_path:
            search_dirs.insert(0, env_path)
        
        for search_dir in search_dirs:
            for lib_name in lib_names:
                full_path = os.path.join(search_dir, lib_name)
                if os.path.isfile(full_path):
                    return os.path.abspath(full_path)
        
        raise LiteInferError(
            LiteInferStatus.ERR_FILE_NOT_FOUND,
            f"Cannot find LiteInfer library. Searched: {search_dirs}. "
            f"Expected names: {lib_names}. "
            f"Please build the project first or set LITEINFER_LIB_PATH environment variable."
        )
    
    def _load_library(self):
        """加载动态库"""
        try:
            self.lib = ctypes.CDLL(self.lib_path)
            print(f"[LiteInfer] Loaded library: {self.lib_path}")
        except OSError as e:
            raise LiteInferError(
                LiteInferStatus.ERR_FILE_NOT_FOUND,
                f"Failed to load library '{self.lib_path}': {e}"
            )
    
    def _setup_functions(self):
        """设置所有导出函数的 ctypes 签名"""
        lib = self.lib
        
        # ------------------------------------------------------------------
        # 版本查询
        # ------------------------------------------------------------------
        
        # const char* liteinfer_version(void)
        lib.liteinfer_version.restype = c_char_p
        lib.liteinfer_version.argtypes = []
        
        # void liteinfer_version_info(int* major, int* minor, int* patch)
        lib.liteinfer_version_info.restype = None
        lib.liteinfer_version_info.argtypes = [
            POINTER(c_int), POINTER(c_int), POINTER(c_int)
        ]
        
        # ------------------------------------------------------------------
        # 初始化与清理
        # ------------------------------------------------------------------
        
        # LiteInferStatus liteinfer_init(void)
        lib.liteinfer_init.restype = c_int
        lib.liteinfer_init.argtypes = []
        
        # void liteinfer_cleanup(void)
        lib.liteinfer_cleanup.restype = None
        lib.liteinfer_cleanup.argtypes = []
        
        # void liteinfer_set_log_level(int level)
        lib.liteinfer_set_log_level.restype = None
        lib.liteinfer_set_log_level.argtypes = [c_int]
        
        # ------------------------------------------------------------------
        # 快捷推理接口
        # ------------------------------------------------------------------
        
        # float* 类型用 POINTER(c_float)
        float_ptr = POINTER(c_float)
        
        # LiteInferStatus liteinfer_quick_linear(...)
        lib.liteinfer_quick_linear.restype = c_int
        lib.liteinfer_quick_linear.argtypes = [
            float_ptr,  # input_data
            float_ptr,  # weight_data
            float_ptr,  # bias_data (nullable)
            float_ptr,  # output_data
            c_int,      # batch_size
            c_int,      # in_features
            c_int,      # out_features
        ]
        
        # LiteInferStatus liteinfer_quick_relu(...)
        lib.liteinfer_quick_relu.restype = c_int
        lib.liteinfer_quick_relu.argtypes = [
            float_ptr,  # input_data
            float_ptr,  # output_data
            c_int,      # size
        ]
        
        # LiteInferStatus liteinfer_quick_conv2d(...)
        lib.liteinfer_quick_conv2d.restype = c_int
        lib.liteinfer_quick_conv2d.argtypes = [
            float_ptr,  # input_data
            float_ptr,  # weight_data
            float_ptr,  # bias_data (nullable)
            float_ptr,  # output_data
            c_int, c_int, c_int,  # batch, in_channels, out_channels
            c_int, c_int,         # in_h, in_w
            c_int, c_int,         # kernel_h, kernel_w
            c_int, c_int,         # stride_h, stride_w
            c_int, c_int,         # pad_h, pad_w
        ]
        
        # LiteInferStatus liteinfer_quick_maxpool(...)
        lib.liteinfer_quick_maxpool.restype = c_int
        lib.liteinfer_quick_maxpool.argtypes = [
            float_ptr,  # input_data
            float_ptr,  # output_data
            c_int, c_int,  # batch, channels
            c_int, c_int,  # in_h, in_w
            c_int, c_int,  # kernel_h, kernel_w
            c_int, c_int,  # stride_h, stride_w
            c_int, c_int,  # pad_h, pad_w
        ]
        
        # ------------------------------------------------------------------
        # 内存统计
        # ------------------------------------------------------------------
        
        # long long liteinfer_get_memory_usage(void)
        lib.liteinfer_get_memory_usage.restype = c_longlong
        lib.liteinfer_get_memory_usage.argtypes = []
        
        # long long liteinfer_get_peak_memory_usage(void)
        lib.liteinfer_get_peak_memory_usage.restype = c_longlong
        lib.liteinfer_get_peak_memory_usage.argtypes = []
        
        # void liteinfer_print_memory_report(void)
        lib.liteinfer_print_memory_report.restype = None
        lib.liteinfer_print_memory_report.argtypes = []
    
    # ======================================================================
    # Python 封装方法
    # ======================================================================
    
    def _check_status(self, status: int, func_name: str = ""):
        """检查 C 函数返回状态码"""
        if status != LiteInferStatus.OK:
            raise LiteInferError(status, f"Function '{func_name}' failed")
    
    def init(self):
        """初始化 LiteInfer 框架"""
        status = self.lib.liteinfer_init()
        self._check_status(status, "liteinfer_init")
    
    def cleanup(self):
        """清理 LiteInfer 框架"""
        self.lib.liteinfer_cleanup()
    
    def version(self) -> str:
        """获取版本字符串"""
        return self.lib.liteinfer_version().decode("utf-8")
    
    def version_info(self) -> tuple:
        """获取版本号 (major, minor, patch)"""
        major = c_int()
        minor = c_int()
        patch = c_int()
        self.lib.liteinfer_version_info(byref(major), byref(minor), byref(patch))
        return (major.value, minor.value, patch.value)
    
    def set_log_level(self, level: int):
        """设置日志级别 (0=DEBUG, 1=INFO, 2=WARN, 3=ERROR, 4=FATAL, 5=NONE)"""
        self.lib.liteinfer_set_log_level(level)
    
    def quick_linear(self, input_data, weight_data, bias_data, output_data,
                     batch_size: int, in_features: int, out_features: int):
        """快捷全连接推理"""
        status = self.lib.liteinfer_quick_linear(
            input_data, weight_data, bias_data, output_data,
            batch_size, in_features, out_features
        )
        self._check_status(status, "quick_linear")
    
    def quick_relu(self, input_data, output_data, size: int):
        """快捷 ReLU 推理"""
        status = self.lib.liteinfer_quick_relu(input_data, output_data, size)
        self._check_status(status, "quick_relu")
    
    def quick_conv2d(self, input_data, weight_data, bias_data, output_data,
                     batch, in_channels, out_channels,
                     in_h, in_w, kernel_h, kernel_w,
                     stride_h, stride_w, pad_h, pad_w):
        """快捷 2D 卷积推理"""
        status = self.lib.liteinfer_quick_conv2d(
            input_data, weight_data, bias_data, output_data,
            batch, in_channels, out_channels,
            in_h, in_w, kernel_h, kernel_w,
            stride_h, stride_w, pad_h, pad_w
        )
        self._check_status(status, "quick_conv2d")
    
    def quick_maxpool(self, input_data, output_data,
                      batch, channels, in_h, in_w,
                      kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w):
        """快捷最大池化推理"""
        status = self.lib.liteinfer_quick_maxpool(
            input_data, output_data,
            batch, channels, in_h, in_w,
            kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w
        )
        self._check_status(status, "quick_maxpool")
    
    def get_memory_usage(self) -> int:
        """获取当前内存使用量（字节）"""
        return self.lib.liteinfer_get_memory_usage()
    
    def get_peak_memory_usage(self) -> int:
        """获取峰值内存使用量（字节）"""
        return self.lib.liteinfer_get_peak_memory_usage()
    
    def print_memory_report(self):
        """打印内存报告"""
        self.lib.liteinfer_print_memory_report()