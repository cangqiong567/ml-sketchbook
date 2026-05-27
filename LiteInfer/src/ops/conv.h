/**
 * @file conv.h
 * @brief LiteInfer 2D 卷积层算子
 * 
 * 实现基础 2D 卷积前向计算。
 * 
 * 输入形状: [batch, in_channels, in_h, in_w]
 * 权重形状: [out_channels, in_channels, kernel_h, kernel_w]
 * 偏置形状: [out_channels]
 * 输出形状: [batch, out_channels, out_h, out_w]
 * 
 * 输出尺寸计算:
 *   out_h = (in_h - kernel_h + 2*pad_h) / stride_h + 1
 *   out_w = (in_w - kernel_w + 2*pad_w) / stride_w + 1
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_CONV_H
#define LITEINFER_CONV_H

#include "../utils/common.h"
#include "../core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 2D 卷积前向计算（张量接口）
 * 
 * @param input      输入张量 [N, C_in, H, W]
 * @param weight     权重张量 [C_out, C_in, kH, kW]
 * @param bias       偏置张量 [C_out]，可为 NULL
 * @param output     输出张量 [N, C_out, out_h, out_w]
 * @param stride_h   垂直步长
 * @param stride_w   水平步长
 * @param pad_h      垂直填充
 * @param pad_w      水平填充
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_conv2d_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w
);

/**
 * @brief 2D 卷积前向计算（纯函数接口）
 * 
 * @param input_data    输入数据 [N*C_in*in_h*in_w]
 * @param weight_data   权重数据 [C_out*C_in*kH*kW]
 * @param bias_data     偏置数据 [C_out]，可为 NULL
 * @param output_data   输出数据 [N*C_out*out_h*out_w]
 * @param batch         批大小
 * @param in_channels   输入通道数
 * @param out_channels  输出通道数
 * @param in_h          输入高度
 * @param in_w          输入宽度
 * @param out_h         输出高度
 * @param out_w         输出宽度
 * @param kernel_h      卷积核高度
 * @param kernel_w      卷积核宽度
 * @param stride_h      垂直步长
 * @param stride_w      水平步长
 * @param pad_h         垂直填充
 * @param pad_w         水平填充
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_conv2d_forward_raw(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int32_t batch, int32_t in_channels, int32_t out_channels,
    int32_t in_h, int32_t in_w,
    int32_t out_h, int32_t out_w,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w
);

/**
 * @brief 计算卷积输出尺寸
 * 
 * @param input_size   输入尺寸
 * @param kernel_size  卷积核大小
 * @param stride       步长
 * @param padding      填充
 * @return 输出尺寸
 */
LITEINFER_API int32_t liteinfer_conv_output_size(
    int32_t input_size, int32_t kernel_size,
    int32_t stride, int32_t padding);

/* ========================================================================== */
/*                              预留扩展接口                                    */
/* ========================================================================== */

/**
 * @brief 深度可分离卷积（预留接口）
 * 
 * 用于 MobileNet 等轻量化网络。
 * 由 depthwise conv + pointwise conv 组成。
 */
LITEINFER_API LiteInferStatus liteinfer_depthwise_conv2d_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w
);

/**
 * @brief 1x1 卷积（预留接口）
 * 
 * 用于通道数变换，等价于逐点卷积。
 */
LITEINFER_API LiteInferStatus liteinfer_conv1x1_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output
);

/**
 * @brief 转置卷积/反卷积（预留接口）
 */
LITEINFER_API LiteInferStatus liteinfer_conv_transpose2d_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w
);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_CONV_H */