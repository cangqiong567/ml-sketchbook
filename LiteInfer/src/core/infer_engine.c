/**
 * @file infer_engine.c
 * @brief LiteInfer 推理引擎实现
 * 
 * 实现简单的顺序推理引擎，按层执行前向计算。
 * 使用双缓冲策略减少内存分配。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "infer_engine.h"

/* ========================================================================== */
/*                              内部辅助函数                                    */
/* ========================================================================== */

/**
 * @brief 计算全连接层输出形状
 */
static void calc_linear_output_dims(
    const LiteInferTensor* input, int32_t out_features, int32_t* dims, int32_t* ndim)
{
    dims[0] = input->dims[0];  /* batch_size */
    dims[1] = out_features;
    *ndim = 2;
}

/**
 * @brief 计算卷积/池化层输出形状
 */
static void calc_conv_output_dims(
    const LiteInferTensor* input,
    int32_t out_channels, int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w,
    int32_t* dims, int32_t* ndim)
{
    dims[0] = input->dims[0];  /* batch */
    dims[1] = out_channels;
    dims[2] = liteinfer_conv_output_size(input->dims[2], kernel_h, stride_h, pad_h);
    dims[3] = liteinfer_conv_output_size(input->dims[3], kernel_w, stride_w, pad_w);
    *ndim = 4;
}

/**
 * @brief 计算池化层输出形状
 */
static void calc_pool_output_dims(
    const LiteInferTensor* input,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w,
    int32_t* dims, int32_t* ndim)
{
    dims[0] = input->dims[0];  /* batch */
    dims[1] = input->dims[1];  /* channels */
    dims[2] = liteinfer_pool_output_size(input->dims[2], kernel_h, stride_h, pad_h);
    dims[3] = liteinfer_pool_output_size(input->dims[3], kernel_w, stride_w, pad_w);
    *ndim = 4;
}

/**
 * @brief 确保临时张量形状匹配，必要时重新创建
 */
static LiteInferStatus ensure_temp_tensor(
    LiteInferTensor** tensor, const char* name,
    const int32_t* dims, int32_t ndim)
{
    /* 检查是否需要重新创建 */
    if (*tensor != NULL) {
        bool shape_match = true;
        if ((*tensor)->ndim != ndim) {
            shape_match = false;
        } else {
            for (int32_t i = 0; i < ndim; i++) {
                if ((*tensor)->dims[i] != dims[i]) {
                    shape_match = false;
                    break;
                }
            }
        }
        
        if (shape_match) {
            return LITEINFER_OK;
        }
        
        /* 形状不匹配，销毁旧张量 */
        liteinfer_tensor_destroy(*tensor);
        *tensor = NULL;
    }
    
    /* 创建新张量 */
    return liteinfer_tensor_create(tensor, name, dims, ndim, LITEINFER_DTYPE_FLOAT32);
}

/**
 * @brief 执行单层前向计算
 */
static LiteInferStatus run_layer(
    LiteInferLayer* layer,
    LiteInferTensor* input,
    LiteInferTensor* output)
{
    LiteInferStatus status = LITEINFER_OK;
    
    switch (layer->type) {
        case LITEINFER_LAYER_LINEAR: {
            status = liteinfer_linear_forward(input, layer->weight, layer->bias, output);
            break;
        }
        
        case LITEINFER_LAYER_CONV2D: {
            status = liteinfer_conv2d_forward(
                input, layer->weight, layer->bias, output,
                layer->params.conv.stride_h, layer->params.conv.stride_w,
                layer->params.conv.pad_h, layer->params.conv.pad_w);
            break;
        }
        
        case LITEINFER_LAYER_MAXPOOL: {
            status = liteinfer_maxpool_forward(
                input, output,
                layer->params.pool.kernel_h, layer->params.pool.kernel_w,
                layer->params.pool.stride_h, layer->params.pool.stride_w,
                layer->params.pool.pad_h, layer->params.pool.pad_w);
            break;
        }
        
        case LITEINFER_LAYER_AVGPOOL: {
            status = liteinfer_avgpool_forward(
                input, output,
                layer->params.pool.kernel_h, layer->params.pool.kernel_w,
                layer->params.pool.stride_h, layer->params.pool.stride_w,
                layer->params.pool.pad_h, layer->params.pool.pad_w);
            break;
        }
        
        case LITEINFER_LAYER_RELU: {
            status = liteinfer_relu_forward(input, output);
            break;
        }
        
        case LITEINFER_LAYER_SIGMOID: {
            status = liteinfer_sigmoid_forward(input, output);
            break;
        }
        
        case LITEINFER_LAYER_SOFTMAX: {
            status = liteinfer_softmax_forward(input, output, 1);
            break;
        }
        
        default:
            LITEINFER_LOG_ERROR("Unsupported layer type: %d", (int)layer->type);
            status = LITEINFER_ERR_UNSUPPORTED_OP;
            break;
    }
    
    return status;
}

/* ========================================================================== */
/*                              推理引擎 API 实现                               */
/* ========================================================================== */

LiteInferStatus liteinfer_engine_create(LiteInferEngine** engine) {
    LITEINFER_CHECK_NULL(engine);
    
    LiteInferEngine* e = (LiteInferEngine*)calloc(1, sizeof(LiteInferEngine));
    if (e == NULL) {
        return LITEINFER_ERR_OUT_OF_MEMORY;
    }
    
    e->num_layers = 0;
    e->is_initialized = true;
    e->device = LITEINFER_DEVICE_CPU;
    e->input_tensor = NULL;
    e->output_tensor = NULL;
    e->temp_tensors[0] = NULL;
    e->temp_tensors[1] = NULL;
    
    *engine = e;
    
    LITEINFER_LOG_INFO("Inference engine created");
    return LITEINFER_OK;
}

void liteinfer_engine_destroy(LiteInferEngine* engine) {
    if (engine == NULL) {
        return;
    }
    
    /* 释放所有层的权重 */
    for (int32_t i = 0; i < engine->num_layers; i++) {
        LiteInferLayer* layer = &engine->layers[i];
        if (layer->weight != NULL) {
            liteinfer_tensor_destroy(layer->weight);
            layer->weight = NULL;
        }
        if (layer->bias != NULL) {
            liteinfer_tensor_destroy(layer->bias);
            layer->bias = NULL;
        }
    }
    
    /* 释放临时张量 */
    if (engine->input_tensor != NULL) {
        liteinfer_tensor_destroy(engine->input_tensor);
    }
    if (engine->output_tensor != NULL) {
        liteinfer_tensor_destroy(engine->output_tensor);
    }
    if (engine->temp_tensors[0] != NULL) {
        liteinfer_tensor_destroy(engine->temp_tensors[0]);
    }
    if (engine->temp_tensors[1] != NULL) {
        liteinfer_tensor_destroy(engine->temp_tensors[1]);
    }
    
    free(engine);
    LITEINFER_LOG_INFO("Inference engine destroyed");
}

LiteInferStatus liteinfer_engine_add_linear(
    LiteInferEngine* engine,
    const char* name,
    int32_t in_features,
    int32_t out_features,
    const float* weight_data,
    const float* bias_data,
    LiteInferActivationType activation)
{
    LITEINFER_CHECK_NULL(engine);
    
    if (engine->num_layers >= LITEINFER_MAX_LAYERS) {
        LITEINFER_LOG_ERROR("Maximum number of layers reached (%d)", LITEINFER_MAX_LAYERS);
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    LiteInferLayer* layer = &engine->layers[engine->num_layers];
    
    /* 设置层名称 */
    if (name != NULL) {
        strncpy(layer->name, name, LITEINFER_LAYER_NAME_LEN - 1);
        layer->name[LITEINFER_LAYER_NAME_LEN - 1] = '\0';
    } else {
        snprintf(layer->name, LITEINFER_LAYER_NAME_LEN, "linear_%d", engine->num_layers);
    }
    
    layer->type = LITEINFER_LAYER_LINEAR;
    layer->activation = activation;
    
    /* 设置参数 */
    layer->params.linear.in_features = in_features;
    layer->params.linear.out_features = out_features;
    
    /* 创建权重张量 [out_features, in_features] */
    int32_t w_dims[2] = { out_features, in_features };
    LITEINFER_CHECK(liteinfer_tensor_create(
        &layer->weight, "weight", w_dims, 2, LITEINFER_DTYPE_FLOAT32));
    
    /* 拷贝权重数据 */
    if (weight_data != NULL) {
        memcpy(layer->weight->data, weight_data,
               (size_t)out_features * in_features * sizeof(float));
    }
    
    /* 创建偏置张量 */
    if (bias_data != NULL) {
        int32_t b_dims[1] = { out_features };
        LITEINFER_CHECK(liteinfer_tensor_create(
            &layer->bias, "bias", b_dims, 1, LITEINFER_DTYPE_FLOAT32));
        memcpy(layer->bias->data, bias_data, (size_t)out_features * sizeof(float));
    } else {
        layer->bias = NULL;
    }
    
    layer->is_initialized = true;
    engine->num_layers++;
    
    LITEINFER_LOG_INFO("Added linear layer '%s': %d -> %d, activation=%d",
                       layer->name, in_features, out_features, (int)activation);
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_engine_add_conv2d(
    LiteInferEngine* engine,
    const char* name,
    const LiteInferConvParams* params,
    const float* weight_data,
    const float* bias_data,
    LiteInferActivationType activation)
{
    LITEINFER_CHECK_NULL(engine);
    LITEINFER_CHECK_NULL(params);
    
    if (engine->num_layers >= LITEINFER_MAX_LAYERS) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    LiteInferLayer* layer = &engine->layers[engine->num_layers];
    
    /* 设置层名称 */
    if (name != NULL) {
        strncpy(layer->name, name, LITEINFER_LAYER_NAME_LEN - 1);
        layer->name[LITEINFER_LAYER_NAME_LEN - 1] = '\0';
    } else {
        snprintf(layer->name, LITEINFER_LAYER_NAME_LEN, "conv2d_%d", engine->num_layers);
    }
    
    layer->type = LITEINFER_LAYER_CONV2D;
    layer->activation = activation;
    layer->params.conv = *params;
    
    /* 创建权重张量 [C_out, C_in, kH, kW] */
    int32_t w_dims[4] = {
        params->out_channels, params->in_channels,
        params->kernel_h, params->kernel_w
    };
    LITEINFER_CHECK(liteinfer_tensor_create(
        &layer->weight, "weight", w_dims, 4, LITEINFER_DTYPE_FLOAT32));
    
    if (weight_data != NULL) {
        memcpy(layer->weight->data, weight_data,
               (size_t)layer->weight->total_size * sizeof(float));
    }
    
    /* 创建偏置 */
    if (bias_data != NULL) {
        int32_t b_dims[1] = { params->out_channels };
        LITEINFER_CHECK(liteinfer_tensor_create(
            &layer->bias, "bias", b_dims, 1, LITEINFER_DTYPE_FLOAT32));
        memcpy(layer->bias->data, bias_data,
               (size_t)params->out_channels * sizeof(float));
    } else {
        layer->bias = NULL;
    }
    
    layer->is_initialized = true;
    engine->num_layers++;
    
    LITEINFER_LOG_INFO("Added conv2d layer '%s': C_in=%d, C_out=%d, kernel=%dx%d",
                       layer->name, params->in_channels, params->out_channels,
                       params->kernel_h, params->kernel_w);
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_engine_add_pool(
    LiteInferEngine* engine,
    const char* name,
    LiteInferLayerType type,
    const LiteInferPoolParams* params)
{
    LITEINFER_CHECK_NULL(engine);
    LITEINFER_CHECK_NULL(params);
    
    if (engine->num_layers >= LITEINFER_MAX_LAYERS) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    LiteInferLayer* layer = &engine->layers[engine->num_layers];
    
    if (name != NULL) {
        strncpy(layer->name, name, LITEINFER_LAYER_NAME_LEN - 1);
        layer->name[LITEINFER_LAYER_NAME_LEN - 1] = '\0';
    } else {
        snprintf(layer->name, LITEINFER_LAYER_NAME_LEN, "pool_%d", engine->num_layers);
    }
    
    layer->type = type;
    layer->activation = LITEINFER_ACTIVATION_NONE;
    layer->params.pool = *params;
    layer->weight = NULL;
    layer->bias = NULL;
    layer->is_initialized = true;
    engine->num_layers++;
    
    LITEINFER_LOG_INFO("Added pool layer '%s': kernel=%dx%d, stride=%dx%d",
                       layer->name, params->kernel_h, params->kernel_w,
                       params->stride_h, params->stride_w);
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_engine_run(
    LiteInferEngine* engine,
    const float* input_data,
    const int32_t* input_dims,
    int32_t input_ndim,
    float* output_data,
    int32_t output_size)
{
    LITEINFER_CHECK_NULL(engine);
    LITEINFER_CHECK_NULL(input_data);
    LITEINFER_CHECK_NULL(output_data);
    
    if (!engine->is_initialized) {
        return LITEINFER_ERR_NOT_INITIALIZED;
    }
    
    if (engine->num_layers == 0) {
        LITEINFER_LOG_ERROR("Engine has no layers");
        return LITEINFER_ERR_INVALID_MODEL;
    }
    
    /* 创建/更新输入张量 */
    LITEINFER_CHECK(ensure_temp_tensor(
        &engine->temp_tensors[0], "input_buf", input_dims, input_ndim));
    
    /* 拷贝输入数据 */
    LiteInferTensor* current_input = engine->temp_tensors[0];
    memcpy(current_input->data, input_data,
           (size_t)current_input->total_size * sizeof(float));
    
    /* 双缓冲索引 */
    int buf_idx = 0;
    
    /* 逐层执行 */
    for (int32_t i = 0; i < engine->num_layers; i++) {
        LiteInferLayer* layer = &engine->layers[i];
        
        /* 计算输出形状 */
        int32_t out_dims[4];
        int32_t out_ndim = 0;
        
        switch (layer->type) {
            case LITEINFER_LAYER_LINEAR:
                calc_linear_output_dims(current_input, 
                    layer->params.linear.out_features, out_dims, &out_ndim);
                break;
                
            case LITEINFER_LAYER_CONV2D:
                calc_conv_output_dims(current_input,
                    layer->params.conv.out_channels,
                    layer->params.conv.kernel_h, layer->params.conv.kernel_w,
                    layer->params.conv.stride_h, layer->params.conv.stride_w,
                    layer->params.conv.pad_h, layer->params.conv.pad_w,
                    out_dims, &out_ndim);
                break;
                
            case LITEINFER_LAYER_MAXPOOL:
            case LITEINFER_LAYER_AVGPOOL:
                calc_pool_output_dims(current_input,
                    layer->params.pool.kernel_h, layer->params.pool.kernel_w,
                    layer->params.pool.stride_h, layer->params.pool.stride_w,
                    layer->params.pool.pad_h, layer->params.pool.pad_w,
                    out_dims, &out_ndim);
                break;
                
            case LITEINFER_LAYER_RELU:
            case LITEINFER_LAYER_SIGMOID:
            case LITEINFER_LAYER_SOFTMAX:
                /* 激活层不改变形状 */
                for (int32_t d = 0; d < current_input->ndim; d++) {
                    out_dims[d] = current_input->dims[d];
                }
                out_ndim = current_input->ndim;
                break;
                
            default:
                LITEINFER_LOG_ERROR("Unsupported layer type: %d", (int)layer->type);
                return LITEINFER_ERR_UNSUPPORTED_OP;
        }
        
        /* 确保输出缓冲区形状正确 */
        int next_buf = 1 - buf_idx;
        LITEINFER_CHECK(ensure_temp_tensor(
            &engine->temp_tensors[next_buf], "temp_buf", out_dims, out_ndim));
        
        LiteInferTensor* output = engine->temp_tensors[next_buf];
        
        /* 执行层计算 */
        LiteInferStatus status = run_layer(layer, current_input, output);
        if (status != LITEINFER_OK) {
            LITEINFER_LOG_ERROR("Layer '%s' execution failed: %d", layer->name, status);
            return status;
        }
        
        /* 应用后接激活函数（如果层本身不是激活层） */
        if (layer->activation != LITEINFER_ACTIVATION_NONE &&
            layer->type != LITEINFER_LAYER_RELU &&
            layer->type != LITEINFER_LAYER_SIGMOID &&
            layer->type != LITEINFER_LAYER_SOFTMAX) {
            
            /* 激活函数原地操作 */
            LITEINFER_CHECK(liteinfer_activation_forward(
                output, output, layer->activation));
        }
        
        /* 切换缓冲区 */
        current_input = output;
        buf_idx = next_buf;
    }
    
    /* 拷贝最终输出 */
    if (current_input->total_size > output_size) {
        LITEINFER_LOG_ERROR("Output buffer too small: need %d, got %d",
                           current_input->total_size, output_size);
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    memcpy(output_data, current_input->data,
           (size_t)current_input->total_size * sizeof(float));
    
    return LITEINFER_OK;
}

int32_t liteinfer_engine_get_num_layers(const LiteInferEngine* engine) {
    if (engine == NULL) {
        return 0;
    }
    return engine->num_layers;
}

void liteinfer_engine_print_info(const LiteInferEngine* engine) {
    if (engine == NULL) {
        fprintf(stderr, "[LiteInfer] Engine: NULL\n");
        return;
    }
    
    fprintf(stderr, "============ Engine Info ============\n");
    fprintf(stderr, "  Layers: %d\n", engine->num_layers);
    fprintf(stderr, "  Device: %d\n", (int)engine->device);
    fprintf(stderr, "-------------------------------------\n");
    
    for (int32_t i = 0; i < engine->num_layers; i++) {
        const LiteInferLayer* layer = &engine->layers[i];
        fprintf(stderr, "  [%d] %-20s type=%d", i, layer->name, (int)layer->type);
        
        if (layer->weight != NULL) {
            fprintf(stderr, "  weight=[");
            for (int32_t d = 0; d < layer->weight->ndim; d++) {
                fprintf(stderr, "%d%s", layer->weight->dims[d],
                        (d < layer->weight->ndim - 1) ? "," : "");
            }
            fprintf(stderr, "]");
        }
        
        if (layer->activation != LITEINFER_ACTIVATION_NONE) {
            fprintf(stderr, "  act=%d", (int)layer->activation);
        }
        
        fprintf(stderr, "\n");
    }
    
    fprintf(stderr, "=====================================\n");
}

/* ========================================================================== */
/*                              预留扩展接口实现                                 */
/* ========================================================================== */

LiteInferStatus liteinfer_engine_load_model(
    LiteInferEngine* engine, const char* filepath)
{
    LITEINFER_CHECK_NULL(engine);
    LITEINFER_CHECK_NULL(filepath);
    
    /* TODO: 实现模型文件加载 */
    LITEINFER_LOG_WARN("Model loading not implemented yet: %s", filepath);
    return LITEINFER_ERR_UNSUPPORTED_OP;
}

LiteInferStatus liteinfer_engine_save_model(
    const LiteInferEngine* engine, const char* filepath)
{
    LITEINFER_CHECK_NULL(engine);
    LITEINFER_CHECK_NULL(filepath);
    
    /* TODO: 实现模型文件保存 */
    LITEINFER_LOG_WARN("Model saving not implemented yet: %s", filepath);
    return LITEINFER_ERR_UNSUPPORTED_OP;
}

LiteInferStatus liteinfer_engine_set_device(
    LiteInferEngine* engine, LiteInferDeviceType device)
{
    LITEINFER_CHECK_NULL(engine);
    
    if (device != LITEINFER_DEVICE_CPU) {
        LITEINFER_LOG_WARN("Only CPU device is supported currently");
        return LITEINFER_ERR_UNSUPPORTED_OP;
    }
    
    engine->device = device;
    return LITEINFER_OK;
}