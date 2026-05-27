/**
 * @file activation.c
 * @brief LiteInfer 激活函数算子实现
 * 
 * 实现各种激活函数的前向计算。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "activation.h"
#include "../utils/logger.h"

/* ========================================================================== */
/*                              ReLU 实现                                      */
/* ========================================================================== */

LiteInferStatus liteinfer_relu_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    /* 验证形状匹配 */
    if (!liteinfer_tensor_shape_equal(input, output)) {
        LITEINFER_LOG_ERROR("ReLU: input and output shape mismatch");
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    return liteinfer_relu_forward_raw(input->data, output->data, input->total_size);
}

LiteInferStatus liteinfer_relu_forward_raw(
    const float* input_data,
    float* output_data,
    int32_t size)
{
    if (input_data == NULL || output_data == NULL) {
        return LITEINFER_ERR_NULL_POINTER;
    }
    if (size <= 0) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /*
     * ReLU 计算: output[i] = max(0, input[i])
     * 
     * 逐元素比较，若输入大于 0 则保留，否则置零。
     * 这是最简单的激活函数，计算量极小。
     */
    for (int32_t i = 0; i < size; i++) {
        output_data[i] = (input_data[i] > 0.0f) ? input_data[i] : 0.0f;
    }
    
    return LITEINFER_OK;
}

/* ========================================================================== */
/*                              通用激活函数                                    */
/* ========================================================================== */

LiteInferStatus liteinfer_activation_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    LiteInferActivationType activation)
{
    switch (activation) {
        case LITEINFER_ACTIVATION_NONE:
            /* 无激活，直接拷贝数据 */
            if (input->data != output->data) {
                memcpy(output->data, input->data, 
                       (size_t)input->total_size * sizeof(float));
            }
            return LITEINFER_OK;
            
        case LITEINFER_ACTIVATION_RELU:
            return liteinfer_relu_forward(input, output);
            
        case LITEINFER_ACTIVATION_SIGMOID:
            return liteinfer_sigmoid_forward(input, output);
            
        case LITEINFER_ACTIVATION_TANH:
            return liteinfer_tanh_forward(input, output);
            
        case LITEINFER_ACTIVATION_LEAKY:
            return liteinfer_leaky_relu_forward(input, output, 0.01f);
            
        case LITEINFER_ACTIVATION_GELU:
            return liteinfer_gelu_forward(input, output);
            
        default:
            LITEINFER_LOG_ERROR("Unsupported activation type: %d", (int)activation);
            return LITEINFER_ERR_UNSUPPORTED_OP;
    }
}

/* ========================================================================== */
/*                              预留扩展实现                                    */
/* ========================================================================== */

LiteInferStatus liteinfer_sigmoid_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    if (!liteinfer_tensor_shape_equal(input, output)) {
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /*
     * Sigmoid 计算: output[i] = 1 / (1 + exp(-input[i]))
     * 
     * 注意：对于大负数，exp(-x) 可能溢出，需要做数值稳定处理。
     * 当 x >= 0: sigmoid = 1 / (1 + exp(-x))
     * 当 x <  0: sigmoid = exp(x) / (1 + exp(x))
     */
    for (int32_t i = 0; i < input->total_size; i++) {
        float x = input->data[i];
        if (x >= 0.0f) {
            output->data[i] = 1.0f / (1.0f + expf(-x));
        } else {
            float ex = expf(x);
            output->data[i] = ex / (1.0f + ex);
        }
    }
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tanh_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    if (!liteinfer_tensor_shape_equal(input, output)) {
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* Tanh 计算: output[i] = tanh(input[i]) */
    for (int32_t i = 0; i < input->total_size; i++) {
        output->data[i] = tanhf(input->data[i]);
    }
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_leaky_relu_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    float alpha)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    if (!liteinfer_tensor_shape_equal(input, output)) {
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /*
     * LeakyReLU 计算:
     *   output[i] = input[i]       if input[i] > 0
     *   output[i] = alpha * input[i]  otherwise
     */
    for (int32_t i = 0; i < input->total_size; i++) {
        float x = input->data[i];
        output->data[i] = (x > 0.0f) ? x : alpha * x;
    }
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_gelu_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    if (!liteinfer_tensor_shape_equal(input, output)) {
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /*
     * GELU 近似计算:
     *   GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
     */
    const float sqrt_2_over_pi = 0.7978845608f;  /* sqrt(2/π) */
    const float coeff = 0.044715f;
    
    for (int32_t i = 0; i < input->total_size; i++) {
        float x = input->data[i];
        float inner = sqrt_2_over_pi * (x + coeff * x * x * x);
        output->data[i] = 0.5f * x * (1.0f + tanhf(inner));
    }
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_softmax_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    int32_t axis)
{
    LITEINFER_CHECK_NULL(input);
    LITEINFER_CHECK_NULL(output);
    LITEINFER_CHECK_NULL(input->data);
    LITEINFER_CHECK_NULL(output->data);
    
    if (!liteinfer_tensor_shape_equal(input, output)) {
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 当前仅支持 2D 张量在 axis=1 上的 softmax */
    if (input->ndim != 2 || axis != 1) {
        LITEINFER_LOG_ERROR("Softmax currently only supports 2D tensor with axis=1");
        return LITEINFER_ERR_UNSUPPORTED_OP;
    }
    
    int32_t batch_size = input->dims[0];
    int32_t classes = input->dims[1];
    
    for (int32_t b = 0; b < batch_size; b++) {
        const float* row_in = input->data + b * classes;
        float* row_out = output->data + b * classes;
        
        /* 找最大值（数值稳定） */
        float max_val = row_in[0];
        for (int32_t i = 1; i < classes; i++) {
            if (row_in[i] > max_val) {
                max_val = row_in[i];
            }
        }
        
        /* 计算 exp(x - max) 并求和 */
        float sum = 0.0f;
        for (int32_t i = 0; i < classes; i++) {
            row_out[i] = expf(row_in[i] - max_val);
            sum += row_out[i];
        }
        
        /* 归一化 */
        for (int32_t i = 0; i < classes; i++) {
            row_out[i] /= sum;
        }
    }
    
    return LITEINFER_OK;
}