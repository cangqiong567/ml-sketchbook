/**
 * @file tensor.h
 * @brief LiteInfer 张量结构定义
 * 
 * 定义 NCHW 四维张量数据结构及相关操作函数。
 * 张量是框架中最核心的数据结构，所有算子都基于张量进行计算。
 * 
 * 内存布局说明 (NCHW):
 *   N - Batch Size (批大小)
 *   C - Channel (通道数)
 *   H - Height (高度)
 *   W - Width (宽度)
 * 
 * 内存中按行优先顺序存储：data[n][c][h][w] = data[n*C*H*W + c*H*W + h*W + w]
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_TENSOR_H
#define LITEINFER_TENSOR_H

#include "../utils/common.h"
#include "../utils/logger.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/*                              常量定义                                        */
/* ========================================================================== */

/** @brief 张量最大维度数 (NCHW 四维) */
#define LITEINFER_TENSOR_MAX_DIMS  4

/** @brief 张量名称最大长度 */
#define LITEINFER_TENSOR_NAME_LEN 64

/* ========================================================================== */
/*                              张量结构体                                      */
/* ========================================================================== */

/**
 * @brief LiteInfer 张量结构体
 * 
 * 核心数据结构，存储多维数组数据及其元信息。
 * 支持 NCHW 四维布局，适用于图像和卷积网络数据。
 * 
 * 内存管理策略：
 *   - data 指针由框架统一管理，用户不应直接 free
 *   - 使用 liteinfer_tensor_destroy() 释放张量
 *   - is_view 为 true 时，张量不拥有内存，销毁时不释放 data
 */
typedef struct {
    char name[LITEINFER_TENSOR_NAME_LEN];  /**< 张量名称（用于调试） */
    
    int32_t dims[LITEINFER_TENSOR_MAX_DIMS]; /**< 各维度大小 [N, C, H, W] */
    int32_t ndim;                           /**< 实际维度数 (1-4) */
    int32_t total_size;                     /**< 总元素个数 */
    
    LiteInferDataType dtype;                /**< 数据类型 */
    LiteInferDeviceType device;             /**< 所在设备 */
    
    float* data;                            /**< 数据指针 (当前统一使用 float32) */
    bool is_view;                           /**< 是否为视图（不拥有内存） */
    
    /* 预留：量化参数 */
    float scale;                            /**< 量化缩放因子 (量化预留) */
    int32_t zero_point;                     /**< 量化零点 (量化预留) */
} LiteInferTensor;

/* ========================================================================== */
/*                              张量创建与销毁                                  */
/* ========================================================================== */

/**
 * @brief 创建张量
 * 
 * 根据指定的形状创建张量，分配内存并初始化为零。
 * 
 * @param tensor    输出张量指针
 * @param name      张量名称（可为 NULL）
 * @param dims      各维度大小数组
 * @param ndim      维度数 (1-4)
 * @param dtype     数据类型
 * @return LiteInferStatus 错误码
 * 
 * @example
 *   LiteInferTensor* t;
 *   int32_t dims[] = {1, 3, 224, 224};  // N=1, C=3, H=224, W=224
 *   liteinfer_tensor_create(&t, "input", dims, 4, LITEINFER_DTYPE_FLOAT32);
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_create(
    LiteInferTensor** tensor,
    const char* name,
    const int32_t* dims,
    int32_t ndim,
    LiteInferDataType dtype
);

/**
 * @brief 创建指定形状的张量（不初始化数据）
 * 
 * @param tensor    输出张量指针
 * @param name      张量名称
 * @param dims      各维度大小数组
 * @param ndim      维度数
 * @param dtype     数据类型
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_create_uninit(
    LiteInferTensor** tensor,
    const char* name,
    const int32_t* dims,
    int32_t ndim,
    LiteInferDataType dtype
);

/**
 * @brief 从已有数据创建张量视图
 * 
 * 创建的张量不拥有内存，销毁时不会释放 data。
 * 
 * @param tensor    输出张量指针
 * @param name      张量名称
 * @param data      已有数据指针
 * @param dims      各维度大小数组
 * @param ndim      维度数
 * @param dtype     数据类型
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_create_from_data(
    LiteInferTensor** tensor,
    const char* name,
    float* data,
    const int32_t* dims,
    int32_t ndim,
    LiteInferDataType dtype
);

/**
 * @brief 销毁张量，释放内存
 * 
 * @param tensor 张量指针
 */
LITEINFER_API void liteinfer_tensor_destroy(LiteInferTensor* tensor);

/**
 * @brief 批量销毁张量数组
 * 
 * @param tensors   张量指针数组
 * @param count     张量数量
 */
LITEINFER_API void liteinfer_tensor_destroy_batch(LiteInferTensor** tensors, int32_t count);

/* ========================================================================== */
/*                              张量数据操作                                    */
/* ========================================================================== */

/**
 * @brief 将张量所有元素设置为零
 * 
 * @param tensor 张量指针
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_zero(LiteInferTensor* tensor);

/**
 * @brief 将张量所有元素设置为指定值
 * 
 * @param tensor 张量指针
 * @param value  填充值
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_fill(LiteInferTensor* tensor, float value);

/**
 * @brief 用随机值填充张量（均匀分布）
 * 
 * @param tensor 张量指针
 * @param low    最小值
 * @param high   最大值
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_random_uniform(
    LiteInferTensor* tensor, float low, float high);

/**
 * @brief 用随机值填充张量（正态分布）
 * 
 * @param tensor 张量指针
 * @param mean   均值
 * @param std    标准差
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_random_normal(
    LiteInferTensor* tensor, float mean, float std);

/**
 * @brief 深拷贝张量
 * 
 * @param src   源张量
 * @param dst   输出目标张量指针
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_clone(
    const LiteInferTensor* src, LiteInferTensor** dst);

/**
 * @brief 张量形状是否相等
 * 
 * @param a 张量 A
 * @param b 张量 B
 * @return true 形状相等，false 不相等
 */
LITEINFER_API bool liteinfer_tensor_shape_equal(
    const LiteInferTensor* a, const LiteInferTensor* b);

/* ========================================================================== */
/*                              张量元素访问                                    */
/* ========================================================================== */

/**
 * @brief 获取张量指定位置的元素值
 * 
 * @param tensor 张量指针
 * @param n      batch 索引
 * @param c      channel 索引
 * @param h      height 索引
 * @param w      width 索引
 * @return 元素值
 */
LITEINFER_API float liteinfer_tensor_get_element(
    const LiteInferTensor* tensor, int32_t n, int32_t c, int32_t h, int32_t w);

/**
 * @brief 设置张量指定位置的元素值
 * 
 * @param tensor 张量指针
 * @param n      batch 索引
 * @param c      channel 索引
 * @param h      height 索引
 * @param w      width 索引
 * @param value  要设置的值
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_set_element(
    LiteInferTensor* tensor, int32_t n, int32_t c, int32_t h, int32_t w, float value);

/**
 * @brief 通过线性索引获取元素值
 * 
 * @param tensor 张量指针
 * @param index  线性索引
 * @return 元素值
 */
LITEINFER_API float liteinfer_tensor_get_by_index(
    const LiteInferTensor* tensor, int32_t index);

/**
 * @brief 通过线性索引设置元素值
 * 
 * @param tensor 张量指针
 * @param index  线性索引
 * @param value  要设置的值
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_set_by_index(
    LiteInferTensor* tensor, int32_t index, float value);

/* ========================================================================== */
/*                              张量信息与调试                                  */
/* ========================================================================== */

/**
 * @brief 打印张量信息（形状、数据类型等）
 * 
 * @param tensor 张量指针
 */
LITEINFER_API void liteinfer_tensor_print_info(const LiteInferTensor* tensor);

/**
 * @brief 打印张量数据内容（用于调试，限制输出大小）
 * 
 * @param tensor    张量指针
 * @param max_elems 最多打印的元素数量
 */
LITEINFER_API void liteinfer_tensor_print_data(const LiteInferTensor* tensor, int32_t max_elems);

/**
 * @brief 获取张量数据类型的字节大小
 * 
 * @param dtype 数据类型
 * @return 字节大小
 */
LITEINFER_API int32_t liteinfer_dtype_size(LiteInferDataType dtype);

/**
 * @brief 获取张量指定维度的大小
 * 
 * @param tensor 张量指针
 * @param dim    维度索引 (0-3)
 * @return 维度大小，若无效返回 -1
 */
LITEINFER_API int32_t liteinfer_tensor_get_dim(
    const LiteInferTensor* tensor, int32_t dim);

/* ========================================================================== */
/*                              预留扩展接口                                    */
/* ========================================================================== */

/**
 * @brief 张量 reshape（预留接口）
 * 
 * @param tensor    张量指针
 * @param new_dims  新的维度数组
 * @param new_ndim  新的维度数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_reshape(
    LiteInferTensor* tensor, const int32_t* new_dims, int32_t new_ndim);

/**
 * @brief 张量转置（预留接口，仅支持 2D）
 * 
 * @param src 源张量
 * @param dst 输出张量
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_tensor_transpose(
    const LiteInferTensor* src, LiteInferTensor** dst);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_TENSOR_H */