/**
 * @file pooling.c
 * @brief LiteInfer 池化层算子实现
 * 
 * 实现最大池化前向计算。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "pooling.h"
#include "../utils/logger.h"
#include <float.h>

/* ========================================================================== */
/*                              内部辅助函数                                    */
/* ========================================================================== */

/**
 * @brief 计算池化输出尺寸
 */
int32_t liteinfer_pool_output_size(
    int32_t input_size, int32_t kernel_size,
    int32_t stride, int32_t padding)
{
    return (input_size - kernel_size + 2 * padding) / stride + 1;
}

/* ========================================================================== */
/*                              最大池化实现                                    */
/* ========================================================================== */

LiteInferStatus liteinfer_maxpool_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w)
{
    /* 参数检查 */
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    /* 输入必须是 4D: [N, C, H, W] */
    if (input->ndim != 4) {
        LITEINFER_LOG_ERROR("MaxPool: input must be 4D [N,C,H,W], got %dD", input->ndim);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    int32_t batch    = input->dims[0];
    int32_t channels = input->dims[1];
    int32_t in_h     = input->dims[2];
    int32_t in_w     = input->dims[3];
    
    /* 计算输出尺寸 */
    int32_t out_h = liteinfer_pool_output_size(in_h, kernel_h, stride_h, pad_h);
    int32_t out_w = liteinfer_pool_output_size(in_w, kernel_w, stride_w, pad_w);
    
    if (out_h <= 0 || out_w <= 0) {
        LITEINFER_LOG_ERROR("MaxPool: invalid output size (%d x %d)", out_h, out_w);
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /* 验证输出形状 */
    if (output->dims[0] != batch || output->dims[1] != channels ||
        output->dims[2] != out_h || output->dims[3] != out_w) {
        LITEINFER_LOG_ERROR("MaxPool: output shape mismatch, expected [%d,%d,%d,%d]",
                           batch, channels, out_h, out_w);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    return liteinfer_maxpool_forward_raw(
        input->data, output->data,
        batch, channels, in_h, in_w, out_h, out_w,
        kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w
    );
}

LiteInferStatus liteinfer_maxpool_forward_raw(
    const float* input_data,
    float* output_data,
    int32_t batch, int32_t channels,
    int32_t in_h, int32_t in_w,
    int32_t out_h, int32_t out_w,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w)
{
    /* 参数检查 */
    if (input_data == NULL || output_data == NULL) {
        return LITEINFER_ERR_NULL_POINTER;
    }
    
    /*
     * 最大池化计算过程:
     * 
     * 对于每个输出位置 (n, c, oh, ow):
     *   1. 计算对应的输入窗口起始位置:
     *      h_start = oh * stride_h - pad_h
     *      w_start = ow * stride_w - pad_w
     *   2. 在 kernel_h × kernel_w 窗口内找最大值
     *   3. 超出输入边界的位置不参与计算（等效于 -inf）
     * 
     * 内存布局 (NCHW):
     *   input[n][c][h][w] = input_data[n*C*in_h*in_w + c*in_h*in_w + h*in_w + w]
     *   output[n][c][oh][ow] = output_data[n*C*out_h*out_w + c*out_h*out_w + oh*out_w + ow]
     */
    
    for (int32_t n = 0; n < batch; n++) {
        for (int32_t c = 0; c < channels; c++) {
            /* 计算当前 batch 和 channel 在输入/输出中的偏移 */
            int32_t in_offset  = (n * channels + c) * in_h * in_w;
            int32_t out_offset = (n * channels + c) * out_h * out_w;
            
            for (int32_t oh = 0; oh < out_h; oh++) {
                for (int32_t ow = 0; ow < out_w; ow++) {
                    /* 计算输入窗口起始位置 */
                    int32_t h_start = oh * stride_h - pad_h;
                    int32_t w_start = ow * stride_w - pad_w;
                    
                    /* 在窗口内找最大值 */
                    float max_val = -FLT_MAX;
                    
                    for (int32_t kh = 0; kh < kernel_h; kh++) {
                        for (int32_t kw = 0; kw < kernel_w; kw++) {
                            int32_t h_idx = h_start + kh;
                            int32_t w_idx = w_start + kw;
                            
                            /* 检查边界 */
                            if (h_idx >= 0 && h_idx < in_h &&
                                w_idx >= 0 && w_idx < in_w) {
                                float val = input_data[in_offset + h_idx * in_w + w_idx];
                                if (val > max_val) {
                                    max_val = val;
                                }
                            }
                        }
                    }
                    
                    output_data[out_offset + oh * out_w + ow] = max_val;
                }
            }
        }
    }
    
    return LITEINFER_OK;
}

/* ========================================================================== */
/*                              预留扩展实现                                    */
/* ========================================================================== */

LiteInferStatus liteinfer_avgpool_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t pad_h, int32_t pad_w)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    if (input->ndim != 4) {
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    int32_t batch    = input->dims[0];
    int32_t channels = input->dims[1];
    int32_t in_h     = input->dims[2];
    int32_t in_w     = input->dims[3];
    int32_t out_h    = liteinfer_pool_output_size(in_h, kernel_h, stride_h, pad_h);
    int32_t out_w    = liteinfer_pool_output_size(in_w, kernel_w, stride_w, pad_w);
    
    /*
     * 平均池化: 窗口内所有值的平均值
     * 与最大池化类似，但用 sum/count 替代 max
     */
    for (int32_t n = 0; n < batch; n++) {
        for (int32_t c = 0; c < channels; c++) {
            int32_t in_offset  = (n * channels + c) * in_h * in_w;
            int32_t out_offset = (n * channels + c) * out_h * out_w;
            
            for (int32_t oh = 0; oh < out_h; oh++) {
                for (int32_t ow = 0; ow < out_w; ow++) {
                    int32_t h_start = oh * stride_h - pad_h;
                    int32_t w_start = ow * stride_w - pad_w;
                    
                    float sum = 0.0f;
                    int32_t count = 0;
                    
                    for (int32_t kh = 0; kh < kernel_h; kh++) {
                        for (int32_t kw = 0; kw < kernel_w; kw++) {
                            int32_t h_idx = h_start + kh;
                            int32_t w_idx = w_start + kw;
                            
                            if (h_idx >= 0 && h_idx < in_h &&
                                w_idx >= 0 && w_idx < in_w) {
                                sum += input->data[in_offset + h_idx * in_w + w_idx];
                                count++;
                            }
                        }
                    }
                    
                    output->data[out_offset + oh * out_w + ow] = 
                        (count > 0) ? (sum / (float)count) : 0.0f;
                }
            }
        }
    }
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_global_avgpool_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    
    if (input->ndim != 4) {
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 使用 kernel = input spatial size, stride = 1, pad = 0 */
    return liteinfer_avgpool_forward(
        input, output,
        input->dims[2], input->dims[3],  /* kernel = H, W */
        1, 1,                             /* stride */
        0, 0                              /* padding */
    );
}