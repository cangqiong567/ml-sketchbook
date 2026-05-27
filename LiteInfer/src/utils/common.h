/**
 * @file common.h
 * @brief LiteInfer 通用定义头文件
 * 
 * 定义项目中通用的宏、枚举、错误码等基础类型，
 * 是所有模块的基础依赖。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 * @date 2024-01-01
 */

#ifndef LITEINFER_COMMON_H
#define LITEINFER_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <float.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/*                              版本信息                                       */
/* ========================================================================== */

#define LITEINFER_VERSION_MAJOR    1
#define LITEINFER_VERSION_MINOR    0
#define LITEINFER_VERSION_PATCH    0
#define LITEINFER_VERSION_STRING   "1.0.0"

/* ========================================================================== */
/*                              平台检测                                       */
/* ========================================================================== */

#if defined(_WIN32) || defined(_WIN64)
    #define LITEINFER_PLATFORM_WINDOWS
    #ifdef _WIN64
        #define LITEINFER_PLATFORM_WIN64
    #else
        #define LITEINFER_PLATFORM_WIN32
    #endif
#elif defined(__linux__)
    #define LITEINFER_PLATFORM_LINUX
#elif defined(__APPLE__)
    #define LITEINFER_PLATFORM_MACOS
#elif defined(__arm__) || defined(__aarch64__)
    #define LITEINFER_PLATFORM_ARM
#endif

/* ========================================================================== */
/*                              动态库导出宏                                    */
/* ========================================================================== */

#ifdef LITEINFER_PLATFORM_WINDOWS
    #ifdef LITEINFER_BUILD_DLL
        #define LITEINFER_API __declspec(dllexport)
    #elif defined(LITEINFER_STATIC)
        #define LITEINFER_API
    #else
        #define LITEINFER_API __declspec(dllimport)
    #endif
#else
    #define LITEINFER_API __attribute__((visibility("default")))
#endif

/* ========================================================================== */
/*                              内联宏                                         */
/* ========================================================================== */

#if defined(_MSC_VER)
    #define LITEINFER_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
    #define LITEINFER_INLINE static inline __attribute__((always_inline))
#else
    #define LITEINFER_INLINE static inline
#endif

/* ========================================================================== */
/*                              对齐宏                                         */
/* ========================================================================== */

#if defined(_MSC_VER)
    #define LITEINFER_ALIGNED(x) __declspec(align(x))
#elif defined(__GNUC__) || defined(__clang__)
    #define LITEINFER_ALIGNED(x) __attribute__((aligned(x)))
#else
    #define LITEINFER_ALIGNED(x)
#endif

/* ========================================================================== */
/*                              错误码定义                                      */
/* ========================================================================== */

/**
 * @brief LiteInfer 错误码枚举
 * 
 * 定义框架中所有可能的错误类型，便于错误追踪和调试。
 */
typedef enum {
    LITEINFER_OK                    =  0,   /**< 操作成功 */
    LITEINFER_ERR_INVALID_PARAM     = -1,   /**< 无效参数 */
    LITEINFER_ERR_NULL_POINTER      = -2,   /**< 空指针错误 */
    LITEINFER_ERR_OUT_OF_MEMORY     = -3,   /**< 内存分配失败 */
    LITEINFER_ERR_SHAPE_MISMATCH    = -4,   /**< 张量形状不匹配 */
    LITEINFER_ERR_UNSUPPORTED_OP    = -5,   /**< 不支持的操作 */
    LITEINFER_ERR_FILE_NOT_FOUND    = -6,   /**< 文件未找到 */
    LITEINFER_ERR_FILE_READ         = -7,   /**< 文件读取错误 */
    LITEINFER_ERR_FILE_WRITE        = -8,   /**< 文件写入错误 */
    LITEINFER_ERR_INVALID_MODEL     = -9,   /**< 无效的模型 */
    LITEINFER_ERR_INFERENCE_FAILED  = -10,  /**< 推理失败 */
    LITEINFER_ERR_NOT_INITIALIZED   = -11,  /**< 未初始化 */
    LITEINFER_ERR_ALREADY_INIT      = -12,  /**< 已经初始化 */
    LITEINFER_ERR_UNKNOWN           = -99   /**< 未知错误 */
} LiteInferStatus;

/* ========================================================================== */
/*                              数据类型枚举                                    */
/* ========================================================================== */

/**
 * @brief 数据类型枚举
 * 
 * 支持的数据类型，预留量化类型扩展。
 */
typedef enum {
    LITEINFER_DTYPE_FLOAT32 = 0,    /**< 32位浮点数 */
    LITEINFER_DTYPE_FLOAT16 = 1,    /**< 16位浮点数 (预留) */
    LITEINFER_DTYPE_INT32   = 2,    /**< 32位整数 */
    LITEINFER_DTYPE_INT16   = 3,    /**< 16位整数 (预留) */
    LITEINFER_DTYPE_INT8    = 4,    /**< 8位整数 (量化预留) */
    LITEINFER_DTYPE_UINT8   = 5     /**< 无符号8位整数 (图像数据预留) */
} LiteInferDataType;

/* ========================================================================== */
/*                              设备类型枚举                                    */
/* ========================================================================== */

/**
 * @brief 计算设备类型枚举
 * 
 * 预留硬件适配扩展。
 */
typedef enum {
    LITEINFER_DEVICE_CPU    = 0,    /**< CPU 计算 */
    LITEINFER_DEVICE_ARM    = 1,    /**< ARM 设备 (预留) */
    LITEINFER_DEVICE_DSP    = 2,    /**< DSP 加速 (预留) */
    LITEINFER_DEVICE_NPU    = 3     /**< NPU 加速 (预留) */
} LiteInferDeviceType;

/* ========================================================================== */
/*                              填充模式枚举                                    */
/* ========================================================================== */

/**
 * @brief 卷积/池化填充模式
 */
typedef enum {
    LITEINFER_PADDING_VALID  = 0,   /**< 不填充 */
    LITEINFER_PADDING_SAME   = 1,   /**< 填充使输出尺寸与输入相同 */
    LITEINFER_PADDING_CUSTOM = 2    /**< 自定义填充 */
} LiteInferPaddingMode;

/* ========================================================================== */
/*                              激活函数类型                                    */
/* ========================================================================== */

/**
 * @brief 激活函数类型枚举
 * 
 * 预留更多激活函数扩展。
 */
typedef enum {
    LITEINFER_ACTIVATION_NONE    = 0,   /**< 无激活 (线性) */
    LITEINFER_ACTIVATION_RELU    = 1,   /**< ReLU */
    LITEINFER_ACTIVATION_SIGMOID = 2,   /**< Sigmoid (预留) */
    LITEINFER_ACTIVATION_TANH    = 3,   /**< Tanh (预留) */
    LITEINFER_ACTIVATION_LEAKY   = 4,   /**< LeakyReLU (预留) */
    LITEINFER_ACTIVATION_GELU    = 5    /**< GELU (预留) */
} LiteInferActivationType;

/* ========================================================================== */
/*                              通用工具宏                                      */
/* ========================================================================== */

/** @brief 获取数组元素个数 */
#define LITEINFER_ARRAY_SIZE(arr) (sizeof(arr) / sizeof((arr)[0]))

/** @brief 最大值 */
#define LITEINFER_MAX(a, b) ((a) > (b) ? (a) : (b))

/** @brief 最小值 */
#define LITEINFER_MIN(a, b) ((a) < (b) ? (a) : (b))

/** @brief 限制值在范围内 */
#define LITEINFER_CLAMP(val, min_val, max_val) \
    ((val) < (min_val) ? (min_val) : ((val) > (max_val) ? (max_val) : (val)))

/** @brief 向上对齐 */
#define LITEINFER_ALIGN_UP(x, align) (((x) + ((align) - 1)) & ~((align) - 1))

/** @brief 安全释放内存 */
#define LITEINFER_SAFE_FREE(ptr) do { \
    if ((ptr) != NULL) {              \
        free(ptr);                    \
        (ptr) = NULL;                 \
    }                                 \
} while(0)

/** @brief 安全释放并置空 */
#define LITEINFER_SAFE_DELETE(ptr) do { \
    if ((ptr) != NULL) {                \
        free(ptr);                      \
        (ptr) = NULL;                   \
    }                                   \
} while(0)

/* ========================================================================== */
/*                              调试宏                                         */
/* ========================================================================== */

#ifdef LITEINFER_DEBUG
    #define LITEINFER_ASSERT(cond) do { \
        if (!(cond)) {                  \
            fprintf(stderr, "[LiteInfer] Assertion failed: %s, file %s, line %d\n", \
                    #cond, __FILE__, __LINE__); \
            abort();                    \
        }                               \
    } while(0)
#else
    #define LITEINFER_ASSERT(cond) ((void)0)
#endif

/* ========================================================================== */
/*                              函数返回值检查宏                                 */
/* ========================================================================== */

/** @brief 检查函数返回值，若失败则返回错误码 */
#define LITEINFER_CHECK(call) do {          \
    LiteInferStatus _status = (call);       \
    if (_status != LITEINFER_OK) {          \
        return _status;                     \
    }                                       \
} while(0)

/** @brief 检查函数返回值，若失败则跳转到清理标签 */
#define LITEINFER_CHECK_GOTO(call, label) do { \
    LiteInferStatus _status = (call);          \
    if (_status != LITEINFER_OK) {             \
        goto label;                            \
    }                                          \
} while(0)

/** @brief 检查指针是否为空 */
#define LITEINFER_CHECK_NULL(ptr) do {      \
    if ((ptr) == NULL) {                    \
        return LITEINFER_ERR_NULL_POINTER;  \
    }                                       \
} while(0)

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_COMMON_H */