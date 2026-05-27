/**
 * @file pooling.h
 * @brief LiteInfer 池化层算子
 * 
 * 实现最大池化（Max Pooling）前向计算。
 * 预留平均池化（Average Pooling）扩展。
 * 
 * 输入形状: [batch, channels, height, width]
 * 输出形状: [batch, channels, out_h, out_w]
 *   out_h = (height - kernel_h + 2*padding) / stride_h + 1
 *   out_w = (width  - kernel_w + 2*padding) / stride_w + 1
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_POOLING_H
#define LITEINFER_POOLING_H

#include "../utils/common.h"
#include "../core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 最大池化前向计算（张量接口）
 * 
 * @param input       输入张量 [N, C, H, W]
 * @param output      输出张量 [N, C, out_h, out_w]
 * @param kernel_h    池化窗口高度
 * @param kernel_w    池化窗口宽度
 * @param stride_h    垂直步长
 * @param stride_w    水平步长
 * @param pad_h       垂直填充
 * @param pad_w       水平填充
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_maxpool_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w
);

/**
 * @brief 最大池化前向计算（纯函数接口）
 * 
 * @param input_data   输入数据指针 [N*C*H*W]
 * @param output_data  输出数据指针 [N*C*out_h*out_w]
 * @param batch        批大小
 * @param channels     通道数
 * @param in_h         输入高度
 * @param in_w         输入宽度
 * @param out_h        输出高度
 * @param out_w        输出宽度
 * @param kernel_h     池化窗口高度
 * @param kernel_w     池化窗口宽度
 * @param stride_h     垂直步长
 * @param stride_w     水平步长
 * @param pad_h        垂直填充
 * @param pad_w        水平填充
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_maxpool_forward_raw(
    const float* input_data,
    float* output_data,
    int32_t batch, int32_t channels,
    int32_t in_h, int32_t in_w,
    int32_t out_h, int32_t out_w,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w
);

/**
 * @brief 计算池化输出尺寸
 * 
 * @param input_size   输入尺寸
 * @param kernel_size  核大小
 * @param stride       步长
 * @param padding      填充
 * @return 输出尺寸
 */
LITEINFER_API int32_t liteinfer_pool_output_size(
    int32_t input_size, int32_t kernel_size,
    int32_t stride, int32_t padding);

/* ========================================================================== */
/*                              预留扩展接口                                    */
/* ========================================================================== */

/**
 * @brief 平均池化前向计算（预留接口）
 */
LITEINFER_API LiteInferStatus liteinfer_avgpool_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w
);

/**
 * @brief 全局平均池化（预留接口）
 * 
 * 将每个通道的 H×W 特征图压缩为单个值。
 * 常用于分类网络的最后一层替代全连接层。
 */
LITEINFER_API LiteInferStatus liteinfer_global_avgpool_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output
);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_POOLING_H */