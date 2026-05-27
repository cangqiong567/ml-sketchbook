/**
 * @file activation.h
 * @brief LiteInfer 激活函数算子
 * 
 * 实现各种激活函数的前向计算。
 * 当前已实现：ReLU
 * 预留扩展：Sigmoid, Tanh, LeakyReLU, GELU
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_ACTIVATION_H
#define LITEINFER_ACTIVATION_H

#include "../utils/common.h"
#include "../core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief ReLU 激活函数前向计算（张量接口）
 * 
 * 计算公式: output[i] = max(0, input[i])
 * 
 * @param input  输入张量
 * @param output 输出张量（形状与输入相同）
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_relu_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output
);

/**
 * @brief ReLU 激活函数前向计算（纯函数接口）
 * 
 * @param input_data  输入数据指针
 * @param output_data 输出数据指针
 * @param size        数据元素个数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_relu_forward_raw(
    const float* input_data,
    float* output_data,
    int32_t size
);

/**
 * @brief 通用激活函数前向计算（张量接口）
 * 
 * 根据指定的激活函数类型执行前向计算。
 * 
 * @param input      输入张量
 * @param output     输出张量
 * @param activation 激活函数类型
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_activation_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    LiteInferActivationType activation
);

/* ========================================================================== */
/*                              预留扩展接口                                    */
/* ========================================================================== */

/**
 * @brief Sigmoid 激活函数（预留接口）
 * 
 * 计算公式: output[i] = 1 / (1 + exp(-input[i]))
 */
LITEINFER_API LiteInferStatus liteinfer_sigmoid_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output
);

/**
 * @brief Tanh 激活函数（预留接口）
 */
LITEINFER_API LiteInferStatus liteinfer_tanh_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output
);

/**
 * @brief LeakyReLU 激活函数（预留接口）
 * 
 * 计算公式: output[i] = input[i] if input[i] > 0, else alpha * input[i]
 */
LITEINFER_API LiteInferStatus liteinfer_leaky_relu_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    float alpha
);

/**
 * @brief GELU 激活函数（预留接口）
 */
LITEINFER_API LiteInferStatus liteinfer_gelu_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output
);

/**
 * @brief Softmax 函数（预留接口）
 * 
 * 计算公式: output[i] = exp(input[i]) / sum(exp(input[j]))
 * 通常用于分类网络最后一层。
 */
LITEINFER_API LiteInferStatus liteinfer_softmax_forward(
    const LiteInferTensor* input,
    LiteInferTensor* output,
    int32_t axis
);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_ACTIVATION_H */