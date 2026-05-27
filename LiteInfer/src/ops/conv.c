/**
 * @file conv.c
 * @brief LiteInfer 2D 卷积层算子实现
 * 
 * 实现基础 2D 卷积前向计算。
 * 使用朴素滑窗方式实现，便于理解和后续优化。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "conv.h"
#include "../utils/logger.h"

/* ========================================================================== */
/*                              内部辅助函数                                    */
/* ========================================================================== */

/**
 * @brief 计算卷积输出尺寸
 */
int32_t liteinfer_conv_output_size(
    int32_t input_size, int32_t kernel_size,
    int32_t stride, int32_t padding)
{
    return (input_size - kernel_size + 2 * padding) / stride + 1;
}

/* ========================================================================== */
/*                              2D 卷积实现                                    */
/* ========================================================================== */

LiteInferStatus liteinfer_conv2d_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w)
{
    /* 参数检查 */
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(weight);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(weight->data);
    LITEINFER_CHECK_NULL(output->data);
    
    /* 输入必须是 4D: [N, C_in, H, W] */
    if (input->ndim != 4) {
        LITEINFER_LOG_ERROR("Conv2D: input must be 4D, got %dD", input->ndim);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 权重必须是 4D: [C_out, C_in, kH, kW] */
    if (weight->ndim != 4) {
        LITEINFER_LOG_ERROR("Conv2D: weight must be 4D, got %dD", weight->ndim);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    int32_t batch       = input->dims[0];
    int32_t in_channels = input->dims[1];
    int32_t in_h        = input->dims[2];
    int32_t in_w        = input->dims[3];
    
    int32_t out_channels = weight->dims[0];
    int32_t w_in_channels = weight->dims[1];
    int32_t kernel_h     = weight->dims[2];
    int32_t kernel_w     = weight->dims[3];
    
    /* 验证输入通道数匹配 */
    if (w_in_channels != in_channels) {
        LITEINFER_LOG_ERROR("Conv2D: weight in_channels (%d) != input in_channels (%d)",
                           w_in_channels, in_channels);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 计算输出尺寸 */
    int32_t out_h = liteinfer_conv_output_size(in_h, kernel_h, stride_h, pad_h);
    int32_t out_w = liteinfer_conv_output_size(in_w, kernel_w, stride_w, pad_w);
    
    if (out_h <= 0 || out_w <= 0) {
        LITEINFER_LOG_ERROR("Conv2D: invalid output size (%d x %d)", out_h, out_w);
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /* 验证输出形状 */
    if (output->dims[0] != batch || output->dims[1] != out_channels ||
        output->dims[2] != out_h || output->dims[3] != out_w) {
        LITEINFER_LOG_ERROR("Conv2D: output shape mismatch, expected [%d,%d,%d,%d]",
                           batch, out_channels, out_h, out_w);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 验证偏置 */
    if (bias != NULL) {
        if (bias->data == NULL || bias->total_size != out_channels) {
            LITEINFER_LOG_ERROR("Conv2D: bias size mismatch");
            return LITEINFER_ERR_SHAPE_MISMATCH;
        }
    }
    
    return liteinfer_conv2d_forward_raw(
        input->data, weight->data,
        bias ? bias->data : NULL,
        output->data,
        batch, in_channels, out_channels,
        in_h, in_w, out_h, out_w,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w
    );
}

LiteInferStatus liteinfer_conv2d_forward_raw(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int32_t batch, int32_t in_channels, int32_t out_channels,
    int32_t in_h, int32_t in_w,
    int32_t out_h, int32_t out_w,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w)
{
    /* 参数检查 */
    if (input_data == NULL || weight_data == NULL || output_data == NULL) {
        return LITEINFER_ERR_NULL_POINTER;
    }
    
    /*
     * 2D 卷积计算过程:
     * 
     * 对于每个输出位置 (n, oc, oh, ow):
     *   output[n][oc][oh][ow] = bias[oc] + 
     *     sum_{ic=0}^{C_in-1} sum_{kh=0}^{kH-1} sum_{kw=0}^{kW-1} (
     *       input[n][ic][oh*stride_h + kh - pad_h][ow*stride_w + kw - pad_w] *
     *       weight[oc][ic][kh][kw]
     *     )
     * 
     * 内存布局 (NCHW):
     *   input:  [N, C_in, H, W]
     *   weight: [C_out, C_in, kH, kW]
     *   output: [N, C_out, out_h, out_w]
     */
    
    for (int32_t n = 0; n < batch; n++) {
        for (int32_t oc = 0; oc < out_channels; oc++) {
            /* 输出在当前 batch 和 output channel 的偏移 */
            int32_t out_base = (n * out_channels + oc) * out_h * out_w;
            
            for (int32_t oh = 0; oh < out_h; oh++) {
                for (int32_t ow = 0; ow < out_w; ow++) {
                    /* 计算卷积结果 */
                    float sum = 0.0f;
                    
                    /* 遍历输入通道和卷积核 */
                    for (int32_t ic = 0; ic < in_channels; ic++) {
                        int32_t in_base = (n * in_channels + ic) * in_h * in_w;
                        int32_t w_base = (oc * in_channels + ic) * kernel_h * kernel_w;
                        
                        for (int32_t kh = 0; kh < kernel_h; kh++) {
                            for (int32_t kw = 0; kw < kernel_w; kw++) {
                                /* 计算输入位置（考虑步长和填充） */
                                int32_t h_idx = oh * stride_h + kh - pad_h;
                                int32_t w_idx = ow * stride_w + kw - pad_w;
                                
                                /* 边界检查 */
                                if (h_idx >= 0 && h_idx < in_h &&
                                    w_idx >= 0 && w_idx < in_w) {
                                    float in_val = input_data[in_base + h_idx * in_w + w_idx];
                                    float w_val = weight_data[w_base + kh * kernel_w + kw];
                                    sum += in_val * w_val;
                                }
                            }
                        }
                    }
                    
                    /* 加偏置 */
                    if (bias_data != NULL) {
                        sum += bias_data[oc];
                    }
                    
                    output_data[out_base + oh * out_w + ow] = sum;
                }
            }
        }
    }
    
    return LITEINFER_OK;
}

/* ========================================================================== */
/*                              预留扩展实现                                    */
/* ========================================================================== */

LiteInferStatus liteinfer_depthwise_conv2d_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(weight);
    LITEINFER_CHECK_NULL(output);
    
    /*
     * 深度可分离卷积:
     *   每个输入通道独立进行空间卷积，不进行通道间混合。
     *   weight 形状: [C_in, 1, kH, kW] 或 [C_out, 1, kH, kW]
     * 
     * TODO: 完整实现
     */
    LITEINFER_LOG_WARN("Depthwise conv2d not fully implemented yet");
    return LITEINFER_ERR_UNSUPPORTED_OP;
}

LiteInferStatus liteinfer_conv1x1_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(weight);
    LITEINFER_CHECK_NULL(output);
    
    /*
     * 1x1 卷积等价于逐像素的全连接层。
     * 可以直接调用 conv2d_forward，kernel=1, stride=1, pad=0。
     */
    return liteinfer_conv2d_forward(
        input, weight, bias, output, 1, 1, 0, 0);
}

LiteInferStatus liteinfer_conv_transpose2d_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(weight);
    LITEINFER_CHECK_NULL(output);
    
    /*
     * 转置卷积（反卷积）:
     *   用于上采样操作，常见于语义分割和生成模型。
     * 
     * TODO: 完整实现
     */
    LITEINFER_LOG_WARN("Conv transpose2d not fully implemented yet");
    return LITEINFER_ERR_UNSUPPORTED_OP;
}