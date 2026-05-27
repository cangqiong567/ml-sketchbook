/**
 * @file ops.h
 * @brief LiteInfer 算子统一接口头文件
 * 
 * 汇总所有算子模块的头文件，提供统一的包含入口。
 * 新增算子时只需在此文件中添加 #include 即可。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_OPS_H
#define LITEINFER_OPS_H

#include "../utils/common.h"
#include "../core/tensor.h"

/* 包含所有算子头文件 */
#include "linear.h"
#include "activation.h"
#include "pooling.h"
#include "conv.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/*                              算子注册预留                                    */
/* ========================================================================== */

/**
 * @brief 算子类型枚举（预留算子注册机制）
 */
typedef enum {
    LITEINFER_OP_LINEAR     = 0,    /**< 全连接层 */
    LITEINFER_OP_CONV2D     = 1,    /**< 2D 卷积 */
    LITEINFER_OP_MAXPOOL    = 2,    /**< 最大池化 */
    LITEINFER_OP_AVGPOOL    = 3,    /**< 平均池化 (预留) */
    LITEINFER_OP_RELU       = 4,    /**< ReLU 激活 */
    LITEINFER_OP_SIGMOID    = 5,    /**< Sigmoid (预留) */
    LITEINFER_OP_BATCHNORM  = 6,    /**< 批归一化 (预留) */
    LITEINFER_OP_SOFTMAX    = 7,    /**< Softmax (预留) */
    LITEINFER_OP_DROPOUT    = 8,    /**< Dropout (预留) */
    LITEINFER_OP_FLATTEN    = 9,    /**< Flatten (预留) */
    LITEINFER_OP_ADD        = 10,   /**< 逐元素加法 (预留) */
    LITEINFER_OP_CONCAT     = 11,   /**< 拼接 (预留) */
    LITEINFER_OP_COUNT              /**< 算子总数 */
} LiteInferOpType;

/**
 * @brief 算子描述结构体（预留算子注册机制）
 */
typedef struct {
    LiteInferOpType type;               /**< 算子类型 */
    char name[64];                      /**< 算子名称 */
    /* 预留：函数指针、参数结构等 */
} LiteInferOpDesc;

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_OPS_H */