/**
 * @file tensor.c
 * @brief LiteInfer 张量结构实现
 * 
 * 实现 NCHW 四维张量的创建、销毁、数据操作等核心功能。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "tensor.h"
#include <math.h>
#include <time.h>

/* ========================================================================== */
/*                              内部辅助函数                                    */
/* ========================================================================== */

/**
 * @brief 计算张量总元素个数
 * @param dims  维度数组
 * @param ndim  维度数
 * @return 总元素个数，若参数无效返回 -1
 */
static int32_t calc_total_size(const int32_t* dims, int32_t ndim) {
    if (dims == NULL || ndim <= 0 || ndim > LITEINFER_TENSOR_MAX_DIMS) {
        return -1;
    }
    
    int32_t total = 1;
    for (int32_t i = 0; i < ndim; i++) {
        if (dims[i] <= 0) {
            return -1;
        }
        total *= dims[i];
    }
    return total;
}

/**
 * @brief 验证 NCHW 索引是否合法
 * @param tensor 张量指针
 * @param n  batch 索引
 * @param c  channel 索引
 * @param h  height 索引
 * @param w  width 索引
 * @return true 合法，false 非法
 */
static bool validate_ncwh_index(const LiteInferTensor* tensor, 
                                 int32_t n, int32_t c, int32_t h, int32_t w) {
    if (tensor == NULL || tensor->data == NULL) {
        return false;
    }
    
    /* 根据实际维度数检查索引 */
    switch (tensor->ndim) {
        case 4:
            if (n < 0 || n >= tensor->dims[0]) return false;
            if (c < 0 || c >= tensor->dims[1]) return false;
            if (h < 0 || h >= tensor->dims[2]) return false;
            if (w < 0 || w >= tensor->dims[3]) return false;
            break;
        case 3:
            if (c < 0 || c >= tensor->dims[0]) return false;
            if (h < 0 || h >= tensor->dims[1]) return false;
            if (w < 0 || w >= tensor->dims[2]) return false;
            break;
        case 2:
            if (h < 0 || h >= tensor->dims[0]) return false;
            if (w < 0 || w >= tensor->dims[1]) return false;
            break;
        case 1:
            if (w < 0 || w >= tensor->dims[0]) return false;
            break;
        default:
            return false;
    }
    
    return true;
}

/**
 * @brief 将 NCHW 四维索引转换为线性索引
 * @param tensor 张量指针
 * @param n  batch 索引
 * @param c  channel 索引
 * @param h  height 索引
 * @param w  width 索引
 * @return 线性索引
 */
static int32_t ncwh_to_linear(const LiteInferTensor* tensor,
                               int32_t n, int32_t c, int32_t h, int32_t w) {
    /* 对于 4D: index = n*C*H*W + c*H*W + h*W + w */
    /* 对于 3D: index = c*H*W + h*W + w (n 忽略) */
    /* 对于 2D: index = h*W + w */
    /* 对于 1D: index = w */
    
    int32_t index = 0;
    
    switch (tensor->ndim) {
        case 4:
            index = n * tensor->dims[1] * tensor->dims[2] * tensor->dims[3]
                  + c * tensor->dims[2] * tensor->dims[3]
                  + h * tensor->dims[3]
                  + w;
            break;
        case 3:
            index = c * tensor->dims[1] * tensor->dims[2]
                  + h * tensor->dims[2]
                  + w;
            break;
        case 2:
            index = h * tensor->dims[1] + w;
            break;
        case 1:
            index = w;
            break;
        default:
            index = -1;
            break;
    }
    
    return index;
}

/**
 * @brief 初始化张量内部字段
 * @param tensor 张量指针
 * @param name   张量名称
 * @param dims   维度数组
 * @param ndim   维度数
 * @param dtype  数据类型
 * @param data   数据指针
 * @param is_view 是否为视图
 */
static void init_tensor_fields(LiteInferTensor* tensor,
                                const char* name,
                                const int32_t* dims,
                                int32_t ndim,
                                LiteInferDataType dtype,
                                float* data,
                                bool is_view) {
    /* 设置名称 */
    if (name != NULL) {
        strncpy(tensor->name, name, LITEINFER_TENSOR_NAME_LEN - 1);
        tensor->name[LITEINFER_TENSOR_NAME_LEN - 1] = '\0';
    } else {
        strcpy(tensor->name, "unnamed");
    }
    
    /* 设置维度 */
    memset(tensor->dims, 0, sizeof(tensor->dims));
    for (int32_t i = 0; i < ndim; i++) {
        tensor->dims[i] = dims[i];
    }
    tensor->ndim = ndim;
    tensor->total_size = calc_total_size(dims, ndim);
    
    /* 设置类型和设备 */
    tensor->dtype = dtype;
    tensor->device = LITEINFER_DEVICE_CPU;
    
    /* 设置数据 */
    tensor->data = data;
    tensor->is_view = is_view;
    
    /* 量化参数默认值 */
    tensor->scale = 1.0f;
    tensor->zero_point = 0;
}

/* ========================================================================== */
/*                              张量创建与销毁实现                               */
/* ========================================================================== */

LiteInferStatus liteinfer_tensor_create(
    LiteInferTensor** tensor,
    const char* name,
    const int32_t* dims,
    int32_t ndim,
    LiteInferDataType dtype)
{
    /* 参数检查 */
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(dims);
    
    if (ndim <= 0 || ndim > LITEINFER_TENSOR_MAX_DIMS) {
        LITEINFER_LOG_ERROR("Invalid ndim: %d (must be 1-%d)", ndim, LITEINFER_TENSOR_MAX_DIMS);
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    for (int32_t i = 0; i < ndim; i++) {
        if (dims[i] <= 0) {
            LITEINFER_LOG_ERROR("Invalid dim[%d] = %d", i, dims[i]);
            return LITEINFER_ERR_INVALID_PARAM;
        }
    }
    
    /* 计算总元素数 */
    int32_t total = calc_total_size(dims, ndim);
    if (total <= 0) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /* 分配张量结构体 */
    LiteInferTensor* t = (LiteInferTensor*)calloc(1, sizeof(LiteInferTensor));
    if (t == NULL) {
        LITEINFER_LOG_ERROR("Failed to allocate tensor struct");
        return LITEINFER_ERR_OUT_OF_MEMORY;
    }
    
    /* 分配数据内存（使用 float32） */
    size_t data_bytes = (size_t)total * sizeof(float);
    float* data = (float*)calloc(total, sizeof(float));
    if (data == NULL) {
        LITEINFER_LOG_ERROR("Failed to allocate tensor data: %zu bytes", data_bytes);
        free(t);
        return LITEINFER_ERR_OUT_OF_MEMORY;
    }
    
    /* 初始化字段 */
    init_tensor_fields(t, name, dims, ndim, dtype, data, false);
    
    *tensor = t;
    
    LITEINFER_LOG_DEBUG("Created tensor '%s': shape=[", t->name);
    for (int32_t i = 0; i < ndim; i++) {
        fprintf(stderr, "%d%s", dims[i], (i < ndim - 1) ? "," : "");
    }
    fprintf(stderr, "], total=%d\n", total);
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tensor_create_uninit(
    LiteInferTensor** tensor,
    const char* name,
    const int32_t* dims,
    int32_t ndim,
    LiteInferDataType dtype)
{
    /* 参数检查 */
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(dims);
    
    if (ndim <= 0 || ndim > LITEINFER_TENSOR_MAX_DIMS) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    int32_t total = calc_total_size(dims, ndim);
    if (total <= 0) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /* 分配张量结构体 */
    LiteInferTensor* t = (LiteInferTensor*)calloc(1, sizeof(LiteInferTensor));
    if (t == NULL) {
        return LITEINFER_ERR_OUT_OF_MEMORY;
    }
    
    /* 分配数据内存（不初始化） */
    float* data = (float*)malloc((size_t)total * sizeof(float));
    if (data == NULL) {
        free(t);
        return LITEINFER_ERR_OUT_OF_MEMORY;
    }
    
    /* 初始化字段 */
    init_tensor_fields(t, name, dims, ndim, dtype, data, false);
    
    *tensor = t;
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tensor_create_from_data(
    LiteInferTensor** tensor,
    const char* name,
    float* data,
    const int32_t* dims,
    int32_t ndim,
    LiteInferDataType dtype)
{
    /* 参数检查 */
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(data);
    LITEINFER_CHECK_NULL(dims);
    
    if (ndim <= 0 || ndim > LITEINFER_TENSOR_MAX_DIMS) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    int32_t total = calc_total_size(dims, ndim);
    if (total <= 0) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /* 分配张量结构体 */
    LiteInferTensor* t = (LiteInferTensor*)calloc(1, sizeof(LiteInferTensor));
    if (t == NULL) {
        return LITEINFER_ERR_OUT_OF_MEMORY;
    }
    
    /* 初始化字段（视图模式，不拥有内存） */
    init_tensor_fields(t, name, dims, ndim, dtype, data, true);
    
    *tensor = t;
    return LITEINFER_OK;
}

void liteinfer_tensor_destroy(LiteInferTensor* tensor) {
    if (tensor == NULL) {
        return;
    }
    
    /* 只有非视图才释放数据 */
    if (!tensor->is_view && tensor->data != NULL) {
        free(tensor->data);
        tensor->data = NULL;
    }
    
    free(tensor);
}

void liteinfer_tensor_destroy_batch(LiteInferTensor** tensors, int32_t count) {
    if (tensors == NULL || count <= 0) {
        return;
    }
    
    for (int32_t i = 0; i < count; i++) {
        liteinfer_tensor_destroy(tensors[i]);
        tensors[i] = NULL;
    }
}

/* ========================================================================== */
/*                              张量数据操作实现                                 */
/* ========================================================================== */

LiteInferStatus liteinfer_tensor_zero(LiteInferTensor* tensor) {
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(tensor->data);
    
    memset(tensor->data, 0, (size_t)tensor->total_size * sizeof(float));
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tensor_fill(LiteInferTensor* tensor, float value) {
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(tensor->data);
    
    for (int32_t i = 0; i < tensor->total_size; i++) {
        tensor->data[i] = value;
    }
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tensor_random_uniform(
    LiteInferTensor* tensor, float low, float high)
{
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(tensor->data);
    
    if (low >= high) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /* 使用简单的伪随机数生成器 */
    static bool seeded = false;
    if (!seeded) {
        srand((unsigned int)time(NULL));
        seeded = true;
    }
    
    float range = high - low;
    for (int32_t i = 0; i < tensor->total_size; i++) {
        tensor->data[i] = low + ((float)rand() / (float)RAND_MAX) * range;
    }
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tensor_random_normal(
    LiteInferTensor* tensor, float mean, float std)
{
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(tensor->data);
    
    /* 使用 Box-Muller 变换生成正态分布随机数 */
    static bool seeded = false;
    if (!seeded) {
        srand((unsigned int)time(NULL));
        seeded = true;
    }
    
    for (int32_t i = 0; i < tensor->total_size; i += 2) {
        /* 生成两个均匀分布随机数 (0, 1] */
        float u1 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 1.0f);
        float u2 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 1.0f);
        
        /* Box-Muller 变换 */
        float z0 = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
        float z1 = sqrtf(-2.0f * logf(u1)) * sinf(2.0f * 3.14159265f * u2);
        
        tensor->data[i] = mean + std * z0;
        if (i + 1 < tensor->total_size) {
            tensor->data[i + 1] = mean + std * z1;
        }
    }
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tensor_clone(
    const LiteInferTensor* src, LiteInferTensor** dst)
{
    LITEINFER_CHECK_NULL(src);
    LITEINFER_CHECK_NULL(dst);
    LITEINFER_CHECK_NULL(src->data);
    
    /* 创建同形状张量 */
    LiteInferStatus status = liteinfer_tensor_create(
        dst, src->name, src->dims, src->ndim, src->dtype);
    if (status != LITEINFER_OK) {
        return status;
    }
    
    /* 拷贝数据 */
    memcpy((*dst)->data, src->data, (size_t)src->total_size * sizeof(float));
    
    return LITEINFER_OK;
}

bool liteinfer_tensor_shape_equal(
    const LiteInferTensor* a, const LiteInferTensor* b)
{
    if (a == NULL || b == NULL) {
        return false;
    }
    
    if (a->ndim != b->ndim) {
        return false;
    }
    
    for (int32_t i = 0; i < a->ndim; i++) {
        if (a->dims[i] != b->dims[i]) {
            return false;
        }
    }
    
    return true;
}

/* ========================================================================== */
/*                              张量元素访问实现                                 */
/* ========================================================================== */

float liteinfer_tensor_get_element(
    const LiteInferTensor* tensor, int32_t n, int32_t c, int32_t h, int32_t w)
{
    if (!validate_ncwh_index(tensor, n, c, h, w)) {
        LITEINFER_LOG_ERROR("Invalid tensor index");
        return 0.0f;
    }
    
    int32_t index = ncwh_to_linear(tensor, n, c, h, w);
    return tensor->data[index];
}

LiteInferStatus liteinfer_tensor_set_element(
    LiteInferTensor* tensor, int32_t n, int32_t c, int32_t h, int32_t w, float value)
{
    if (!validate_ncwh_index(tensor, n, c, h, w)) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    int32_t index = ncwh_to_linear(tensor, n, c, h, w);
    tensor->data[index] = value;
    
    return LITEINFER_OK;
}

float liteinfer_tensor_get_by_index(
    const LiteInferTensor* tensor, int32_t index)
{
    if (tensor == NULL || tensor->data == NULL) {
        return 0.0f;
    }
    if (index < 0 || index >= tensor->total_size) {
        LITEINFER_LOG_ERROR("Index %d out of range [0, %d)", index, tensor->total_size);
        return 0.0f;
    }
    
    return tensor->data[index];
}

LiteInferStatus liteinfer_tensor_set_by_index(
    LiteInferTensor* tensor, int32_t index, float value)
{
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(tensor->data);
    
    if (index < 0 || index >= tensor->total_size) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    tensor->data[index] = value;
    return LITEINFER_OK;
}

/* ========================================================================== */
/*                              张量信息与调试实现                               */
/* ========================================================================== */

void liteinfer_tensor_print_info(const LiteInferTensor* tensor) {
    if (tensor == NULL) {
        fprintf(stderr, "[LiteInfer] Tensor: NULL\n");
        return;
    }
    
    fprintf(stderr, "=== Tensor Info ===\n");
    fprintf(stderr, "  Name    : %s\n", tensor->name);
    fprintf(stderr, "  NDim    : %d\n", tensor->ndim);
    fprintf(stderr, "  Shape   : [");
    for (int32_t i = 0; i < tensor->ndim; i++) {
        fprintf(stderr, "%d%s", tensor->dims[i], (i < tensor->ndim - 1) ? ", " : "");
    }
    fprintf(stderr, "]\n");
    fprintf(stderr, "  Total   : %d elements\n", tensor->total_size);
    fprintf(stderr, "  Dtype   : %d\n", (int)tensor->dtype);
    fprintf(stderr, "  Device  : %d\n", (int)tensor->device);
    fprintf(stderr, "  IsView  : %s\n", tensor->is_view ? "true" : "false");
    fprintf(stderr, "  DataPtr : %p\n", (void*)tensor->data);
    fprintf(stderr, "==================\n");
}

void liteinfer_tensor_print_data(const LiteInferTensor* tensor, int32_t max_elems) {
    if (tensor == NULL || tensor->data == NULL) {
        fprintf(stderr, "[LiteInfer] Tensor data: NULL\n");
        return;
    }
    
    int32_t count = (max_elems > 0 && max_elems < tensor->total_size) 
                    ? max_elems : tensor->total_size;
    
    fprintf(stderr, "Tensor '%s' data (showing %d/%d):\n  [", 
            tensor->name, count, tensor->total_size);
    
    for (int32_t i = 0; i < count; i++) {
        fprintf(stderr, "%.4f", tensor->data[i]);
        if (i < count - 1) {
            fprintf(stderr, ", ");
        }
    }
    
    if (count < tensor->total_size) {
        fprintf(stderr, ", ...");
    }
    
    fprintf(stderr, "]\n");
}

int32_t liteinfer_dtype_size(LiteInferDataType dtype) {
    switch (dtype) {
        case LITEINFER_DTYPE_FLOAT32: return 4;
        case LITEINFER_DTYPE_FLOAT16: return 2;
        case LITEINFER_DTYPE_INT32:   return 4;
        case LITEINFER_DTYPE_INT16:   return 2;
        case LITEINFER_DTYPE_INT8:    return 1;
        case LITEINFER_DTYPE_UINT8:   return 1;
        default: return 0;
    }
}

int32_t liteinfer_tensor_get_dim(const LiteInferTensor* tensor, int32_t dim) {
    if (tensor == NULL || dim < 0 || dim >= tensor->ndim) {
        return -1;
    }
    return tensor->dims[dim];
}

/* ========================================================================== */
/*                              预留扩展接口实现                                 */
/* ========================================================================== */

LiteInferStatus liteinfer_tensor_reshape(
    LiteInferTensor* tensor, const int32_t* new_dims, int32_t new_ndim)
{
    LITEINFER_CHECK_NULL(tensor);
    LITEINFER_CHECK_NULL(new_dims);
    
    if (new_ndim <= 0 || new_ndim > LITEINFER_TENSOR_MAX_DIMS) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    /* 计算新形状的总元素数 */
    int32_t new_total = calc_total_size(new_dims, new_ndim);
    if (new_total != tensor->total_size) {
        LITEINFER_LOG_ERROR("Reshape: total size mismatch (%d != %d)", 
                           new_total, tensor->total_size);
        return LITEINFER_ERR_SHAPE_MISMATCH;
    }
    
    /* 更新形状信息 */
    memset(tensor->dims, 0, sizeof(tensor->dims));
    for (int32_t i = 0; i < new_ndim; i++) {
        tensor->dims[i] = new_dims[i];
    }
    tensor->ndim = new_ndim;
    
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_tensor_transpose(
    const LiteInferTensor* src, LiteInferTensor** dst)
{
    LITEINFER_CHECK_NULL(src);
    LITEINFER_CHECK_NULL(dst);
    
    /* 当前仅支持 2D 张量转置 */
    if (src->ndim != 2) {
        LITEINFER_LOG_ERROR("Transpose only supports 2D tensors, got %dD", src->ndim);
        return LITEINFER_ERR_UNSUPPORTED_OP;
    }
    
    int32_t new_dims[2] = { src->dims[1], src->dims[0] };
    
    LiteInferStatus status = liteinfer_tensor_create(
        dst, "transposed", new_dims, 2, src->dtype);
    if (status != LITEINFER_OK) {
        return status;
    }
    
    /* 执行转置 */
    for (int32_t i = 0; i < src->dims[0]; i++) {
        for (int32_t j = 0; j < src->dims[1]; j++) {
            (*dst)->data[j * src->dims[0] + i] = src->data[i * src->dims[1] + j];
        }
    }
    
    return LITEINFER_OK;
}