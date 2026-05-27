/**
 * @file liteinfer.h
 * @brief LiteInfer 对外统一 API 头文件
 * 
 * 这是 LiteInfer 框架对外暴露的唯一头文件。
 * 所有外部调用者（包括 Python ctypes）只需包含此文件。
 * 
 * 使用方式:
 *   #include "liteinfer.h"
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_EXPORT_H
#define LITEINFER_EXPORT_H

/* 包含所有需要的类型定义 */
#include "../utils/common.h"
#include "../core/tensor.h"
#include "../core/memory.h"
#include "../core/infer_engine.h"
#include "../ops/ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/*                              版本查询                                       */
/* ========================================================================== */

/**
 * @brief 获取 LiteInfer 版本字符串
 * @return 版本字符串指针
 */
LITEINFER_API const char* liteinfer_version(void);

/**
 * @brief 获取 LiteInfer 版本号
 * @param major 主版本号指针
 * @param minor 次版本号指针
 * @param patch 补丁版本号指针
 */
LITEINFER_API void liteinfer_version_info(int* major, int* minor, int* patch);

/* ========================================================================== */
/*                              初始化与清理                                    */
/* ========================================================================== */

/**
 * @brief 初始化 LiteInfer 框架
 * 
 * 设置日志级别、初始化内存统计等。
 * 应在使用其他 API 之前调用。
 * 
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_init(void);

/**
 * @brief 清理 LiteInfer 框架
 * 
 * 释放全局资源、打印内存报告等。
 * 应在程序结束时调用。
 */
LITEINFER_API void liteinfer_cleanup(void);

/**
 * @brief 设置日志级别
 * @param level 日志级别
 */
LITEINFER_API void liteinfer_set_log_level(int level);

/* ========================================================================== */
/*                              快捷推理接口                                    */
/* ========================================================================== */

/**
 * @brief 快捷全连接推理
 * 
 * 一步完成全连接层前向计算，无需创建引擎。
 * 适用于简单的单层推理场景。
 * 
 * @param input_data      输入数据
 * @param weight_data     权重数据
 * @param bias_data       偏置数据，可为 NULL
 * @param output_data     输出数据
 * @param batch_size      批大小
 * @param in_features     输入特征数
 * @param out_features    输出特征数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_quick_linear(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int batch_size,
    int in_features,
    int out_features
);

/**
 * @brief 快捷 ReLU 推理
 * 
 * @param input_data  输入数据
 * @param output_data 输出数据
 * @param size        数据元素个数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_quick_relu(
    const float* input_data,
    float* output_data,
    int size
);

/**
 * @brief 快捷卷积推理
 * 
 * @param input_data    输入数据 [N, C_in, H, W]
 * @param weight_data   权重数据 [C_out, C_in, kH, kW]
 * @param bias_data     偏置数据 [C_out]，可为 NULL
 * @param output_data   输出数据 [N, C_out, out_h, out_w]
 * @param batch         批大小
 * @param in_channels   输入通道数
 * @param out_channels  输出通道数
 * @param in_h          输入高度
 * @param in_w          输入宽度
 * @param kernel_h      卷积核高度
 * @param kernel_w      卷积核宽度
 * @param stride_h      垂直步长
 * @param stride_w      水平步长
 * @param pad_h         垂直填充
 * @param pad_w         水平填充
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_quick_conv2d(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int batch, int in_channels, int out_channels,
    int in_h, int in_w,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w
);

/**
 * @brief 快捷最大池化推理
 * 
 * @param input_data   输入数据 [N, C, H, W]
 * @param output_data  输出数据 [N, C, out_h, out_w]
 * @param batch        批大小
 * @param channels     通道数
 * @param in_h         输入高度
 * @param in_w         输入宽度
 * @param kernel_h     池化窗口高度
 * @param kernel_w     池化窗口宽度
 * @param stride_h     垂直步长
 * @param stride_w     水平步长
 * @param pad_h        垂直填充
 * @param pad_w        水平填充
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_quick_maxpool(
    const float* input_data,
    float* output_data,
    int batch, int channels,
    int in_h, int in_w,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w
);

/* ========================================================================== */
/*                              内存统计接口                                    */
/* ========================================================================== */

/**
 * @brief 获取当前内存使用量（字节）
 * @return 当前内存使用量
 */
LITEINFER_API long long liteinfer_get_memory_usage(void);

/**
 * @brief 获取峰值内存使用量（字节）
 * @return 峰值内存使用量
 */
LITEINFER_API long long liteinfer_get_peak_memory_usage(void);

/**
 * @brief 打印内存报告
 */
LITEINFER_API void liteinfer_print_memory_report(void);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_EXPORT_H */