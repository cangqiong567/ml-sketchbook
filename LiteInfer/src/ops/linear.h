/**
 * @file linear.h
 * @brief LiteInfer 全连接层（线性层）算子
 * 
 * 实现全连接层前向计算：output = input * weight^T + bias
 * 
 * 输入形状: [batch_size, in_features]
 * 权重形状: [out_features, in_features]
 * 偏置形状: [out_features]
 * 输出形状: [batch_size, out_features]
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_LINEAR_H
#define LITEINFER_LINEAR_H

#include "../utils/common.h"
#include "../core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 全连接层前向计算
 * 
 * 计算公式: output[b][j] = sum(input[b][i] * weight[j][i]) + bias[j]
 * 
 * @param input      输入张量 [batch_size, in_features]
 * @param weight     权重张量 [out_features, in_features]
 * @param bias       偏置张量 [out_features]，可为 NULL
 * @param output     输出张量 [batch_size, out_features]，需预先创建
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_linear_forward(
    const LiteInferTensor* input,
    const LiteInferTensor* weight,
    const LiteInferTensor* bias,
    LiteInferTensor* output
);

/**
 * @brief 全连接层前向计算（纯函数接口，不依赖张量结构体）
 * 
 * @param input_data      输入数据指针
 * @param weight_data     权重数据指针
 * @param bias_data       偏置数据指针，可为 NULL
 * @param output_data     输出数据指针
 * @param batch_size      批大小
 * @param in_features     输入特征数
 * @param out_features    输出特征数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_linear_forward_raw(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int32_t batch_size,
    int32_t in_features,
    int32_t out_features
);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_LINEAR_H */