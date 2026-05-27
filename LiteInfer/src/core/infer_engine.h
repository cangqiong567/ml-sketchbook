/**
 * @file infer_engine.h
 * @brief LiteInfer 推理引擎
 * 
 * 提供简单的顺序推理引擎，支持按层执行前向计算。
 * 预留图执行引擎扩展。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_INFER_ENGINE_H
#define LITEINFER_INFER_ENGINE_H

#include "../utils/common.h"
#include "../utils/logger.h"
#include "tensor.h"
#include "memory.h"
#include "../ops/ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/*                              常量定义                                        */
/* ========================================================================== */

/** @brief 模型最大层数 */
#define LITEINFER_MAX_LAYERS 64

/** @brief 层名称最大长度 */
#define LITEINFER_LAYER_NAME_LEN 64

/* ========================================================================== */
/*                              层类型枚举                                      */
/* ========================================================================== */

/**
 * @brief 网络层类型枚举
 */
typedef enum {
    LITEINFER_LAYER_LINEAR      = 0,    /**< 全连接层 */
    LITEINFER_LAYER_CONV2D      = 1,    /**< 2D 卷积层 */
    LITEINFER_LAYER_MAXPOOL     = 2,    /**< 最大池化层 */
    LITEINFER_LAYER_AVGPOOL     = 3,    /**< 平均池化层 */
    LITEINFER_LAYER_RELU        = 4,    /**< ReLU 激活层 */
    LITEINFER_LAYER_SIGMOID     = 5,    /**< Sigmoid 激活层 */
    LITEINFER_LAYER_SOFTMAX     = 6,    /**< Softmax 层 */
    LITEINFER_LAYER_FLATTEN     = 7,    /**< Flatten 层 (预留) */
    LITEINFER_LAYER_DROPOUT     = 8,    /**< Dropout 层 (预留，推理时跳过) */
    LITEINFER_LAYER_BATCHNORM   = 9     /**< 批归一化层 (预留) */
} LiteInferLayerType;

/* ========================================================================== */
/*                              层参数联合体                                    */
/* ========================================================================== */

/**
 * @brief 全连接层参数
 */
typedef struct {
    int32_t in_features;    /**< 输入特征数 */
    int32_t out_features;   /**< 输出特征数 */
} LiteInferLinearParams;

/**
 * @brief 卷积层参数
 */
typedef struct {
    int32_t in_channels;    /**< 输入通道数 */
    int32_t out_channels;   /**< 输出通道数 */
    int32_t kernel_h;       /**< 卷积核高度 */
    int32_t kernel_w;       /**< 卷积核宽度 */
    int32_t stride_h;       /**< 垂直步长 */
    int32_t stride_w;       /**< 水平步长 */
    int32_t pad_h;          /**< 垂直填充 */
    int32_t pad_w;          /**< 水平填充 */
} LiteInferConvParams;

/**
 * @brief 池化层参数
 */
typedef struct {
    int32_t kernel_h;       /**< 池化窗口高度 */
    int32_t kernel_w;       /**< 池化窗口宽度 */
    int32_t stride_h;       /**< 垂直步长 */
    int32_t stride_w;       /**< 水平步长 */
    int32_t pad_h;          /**< 垂直填充 */
    int32_t pad_w;          /**< 水平填充 */
} LiteInferPoolParams;

/* ========================================================================== */
/*                              网络层结构体                                    */
/* ========================================================================== */

/**
 * @brief 网络层描述结构体
 */
typedef struct {
    char name[LITEINFER_LAYER_NAME_LEN];   /**< 层名称 */
    LiteInferLayerType type;                /**< 层类型 */
    
    /* 权重和偏置 */
    LiteInferTensor* weight;                /**< 权重张量 */
    LiteInferTensor* bias;                  /**< 偏置张量（可为 NULL） */
    
    /* 层参数 */
    union {
        LiteInferLinearParams linear;       /**< 全连接层参数 */
        LiteInferConvParams   conv;         /**< 卷积层参数 */
        LiteInferPoolParams   pool;         /**< 池化层参数 */
    } params;
    
    /* 激活函数 */
    LiteInferActivationType activation;     /**< 后接激活函数类型 */
    
    bool is_initialized;                    /**< 是否已初始化 */
} LiteInferLayer;

/* ========================================================================== */
/*                              推理引擎结构体                                  */
/* ========================================================================== */

/**
 * @brief 推理引擎结构体
 */
typedef struct {
    LiteInferLayer layers[LITEINFER_MAX_LAYERS];  /**< 网络层列表 */
    int32_t num_layers;                            /**< 当前层数 */
    
    LiteInferTensor* input_tensor;                 /**< 输入张量缓存 */
    LiteInferTensor* output_tensor;                /**< 输出张量缓存 */
    LiteInferTensor* temp_tensors[2];              /**< 临时张量（双缓冲） */
    
    bool is_initialized;                           /**< 引擎是否已初始化 */
    LiteInferDeviceType device;                    /**< 计算设备 */
} LiteInferEngine;

/* ========================================================================== */
/*                              推理引擎 API                                    */
/* ========================================================================== */

/**
 * @brief 创建推理引擎
 * 
 * @param engine 输出引擎指针
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_engine_create(LiteInferEngine** engine);

/**
 * @brief 销毁推理引擎
 * 
 * @param engine 引擎指针
 */
LITEINFER_API void liteinfer_engine_destroy(LiteInferEngine* engine);

/**
 * @brief 添加全连接层
 * 
 * @param engine        引擎指针
 * @param name          层名称
 * @param in_features   输入特征数
 * @param out_features  输出特征数
 * @param weight_data   权重数据 [out_features x in_features]
 * @param bias_data     偏置数据 [out_features]，可为 NULL
 * @param activation    后接激活函数类型
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_engine_add_linear(
    LiteInferEngine* engine,
    const char* name,
    int32_t in_features,
    int32_t out_features,
    const float* weight_data,
    const float* bias_data,
    LiteInferActivationType activation
);

/**
 * @brief 添加卷积层
 * 
 * @param engine        引擎指针
 * @param name          层名称
 * @param params        卷积参数
 * @param weight_data   权重数据
 * @param bias_data     偏置数据，可为 NULL
 * @param activation    后接激活函数类型
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_engine_add_conv2d(
    LiteInferEngine* engine,
    const char* name,
    const LiteInferConvParams* params,
    const float* weight_data,
    const float* bias_data,
    LiteInferActivationType activation
);

/**
 * @brief 添加池化层
 * 
 * @param engine  引擎指针
 * @param name    层名称
 * @param type    池化类型 (LITEINFER_LAYER_MAXPOOL 或 LITEINFER_LAYER_AVGPOOL)
 * @param params  池化参数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_engine_add_pool(
    LiteInferEngine* engine,
    const char* name,
    LiteInferLayerType type,
    const LiteInferPoolParams* params
);

/**
 * @brief 执行推理
 * 
 * @param engine       引擎指针
 * @param input_data   输入数据指针
 * @param input_dims   输入维度数组
 * @param input_ndim   输入维度数
 * @param output_data  输出数据指针（由调用者分配）
 * @param output_size  输出数据大小（元素个数）
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_engine_run(
    LiteInferEngine* engine,
    const float* input_data,
    const int32_t* input_dims,
    int32_t input_ndim,
    float* output_data,
    int32_t output_size
);

/**
 * @brief 获取引擎层数
 * 
 * @param engine 引擎指针
 * @return 层数
 */
LITEINFER_API int32_t liteinfer_engine_get_num_layers(const LiteInferEngine* engine);

/**
 * @brief 打印引擎信息
 * 
 * @param engine 引擎指针
 */
LITEINFER_API void liteinfer_engine_print_info(const LiteInferEngine* engine);

/* ========================================================================== */
/*                              预留扩展接口                                    */
/* ========================================================================== */

/**
 * @brief 从文件加载模型权重（预留接口）
 * 
 * @param engine    引擎指针
 * @param filepath  模型文件路径
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_engine_load_model(
    LiteInferEngine* engine, const char* filepath);

/**
 * @brief 保存模型权重到文件（预留接口）
 * 
 * @param engine    引擎指针
 * @param filepath  文件路径
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_engine_save_model(
    const LiteInferEngine* engine, const char* filepath);

/**
 * @brief 设置计算设备（预留接口）
 */
LITEINFER_API LiteInferStatus liteinfer_engine_set_device(
    LiteInferEngine* engine, LiteInferDeviceType device);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_INFER_ENGINE_H */