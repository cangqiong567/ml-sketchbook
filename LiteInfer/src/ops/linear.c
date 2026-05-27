/**
 * @file linear.c
 * @brief LiteInfer 全连接层算子实现
 * 
 * 实现全连接层（线性层）前向计算。
 * 使用纯 C 实现矩阵乘法，不依赖任何第三方库。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "linear.h"
#include "../utils/logger.h"

/* ========================================================================== */
/*                              全连接层实现                                    */
/* ========================================================================== */

LiteInferStatus liteinfer_linear_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output)
{
    /* 参数检查 */
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(weight);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(weight->data);
    LITEINFER_CHECK_NULL(output->data);
    
    /* 验证输入维度: [batch_size, in_features] */
    if (input->ndim != 2) {
        LITEINFER_LOG_ERROR("Linear: input must be 2D, got %dD", input->ndim);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 验证权重维度: [out_features, in_features] */
    if (weight->ndim != 2) {
        LITEINFER_LOG_ERROR("Linear: weight must be 2D, got %dD", weight->ndim);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    int32_t batch_size   = input->dims[0];
    int32_t in_features  = input->dims[1];
    int32_t out_features = weight->dims[0];
    
    /* 验证维度匹配 */
    if (weight->dims[1] != in_features) {
        LITEINFER_LOG_ERROR("Linear: weight in_features (%d) != input in_features (%d)",
                           weight->dims[1], in_features);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 验证输出形状 */
    if (output->dims[0] != batch_size || output->dims[1] != out_features) {
        LITEINFER_LOG_ERROR("Linear: output shape mismatch");
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 验证偏置 */
    if (bias != NULL) {
        if (bias->data == NULL || bias->total_size != out_features) {
            LITEINFER_LOG_ERROR("Linear: bias size (%d) != out_features (%d)",
                               bias ? bias->total_size : 0, out_features);
            return LITEINFER_ERR_SHAPE_MISMATCH;
        }
    }
    
    return liteinfer_linear_forward_raw(
        input->data, weight->data,
        bias ? bias->data : NULL,
        output->data,
        batch_size, in_features, out_features
    );
}

LiteInferStatus liteinfer_linear_forward_raw(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int32_t batch_size,
    int32_t in_features,
    int32_t out_features)
{
    /* 参数检查 */
    if (input_data == NULL || weight_data == NULL || output_data == NULL) {
        return LITEINFER_ERR_NULL_POINTER;
    }
    if (batch_size <= 0 || in_features <= 0 || out_features <= 0) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /*
     * 全连接层计算公式:
     * output[b][j] = sum_{i=0}^{in_features-1} (input[b][i] * weight[j][i]) + bias[j]
     * 
     * 内存布局:
     *   input:  [batch_size x in_features]  行优先
     *   weight: [out_features x in_features] 行优先
     *   output: [batch_size x out_features]  行优先
     */
    
    for (int32_t b = 0; b < batch_size; b++) {
        for (int32_t j = 0; j < out_features; j++) {
            float sum = 0.0f;
            
            /* 点积计算: input[b,:] · weight[j,:] */
            for (int32_t i = 0; i < in_features; i++) {
                sum += input_data[b * in_features + i] * weight_data[j * in_features + i];
            }
            
            /* 加偏置 */
            if (bias_data != NULL) {
                sum += bias_data[j];
            }
            
            output_data[b * out_features + j] = sum;
        }
    }
    
    return LITEINFER_OK;
}