/**
 * @file test_tensor.c
 * @brief LiteInfer 张量模块测试
 * 
 * 测试张量的创建、销毁、数据操作等核心功能。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "../src/export/liteinfer.h"
#include <assert.h>
#include <math.h>

/* 测试计数器 */
static int tests_passed = 0;
static int tests_failed = 0;

/* 测试宏 */
#define TEST_ASSERT(cond, msg) do { \
    if (cond) { \
        tests_passed++; \
        fprintf(stderr, "  [PASS] %s\n", msg); \
    } else { \
        tests_failed++; \
        fprintf(stderr, "  [FAIL] %s (line %d)\n", msg, __LINE__); \
    } \
} while(0)

/* ========================================================================== */
/*                              测试用例                                        */
/* ========================================================================== */

/**
 * @brief 测试张量创建与销毁
 */
static void test_tensor_create_destroy(void) {
    fprintf(stderr, "\n--- Test: Tensor Create & Destroy ---\n");
    
    /* 创建 2D 张量 */
    int32_t dims[] = {3, 4};
    LiteInferTensor* t = NULL;
    LiteInferStatus status = liteinfer_tensor_create(&t, "test_2d", dims, 2, LITEINFER_DTYPE_FLOAT32);
    
    TEST_ASSERT(status == LITEINFER_OK, "Create 2D tensor");
    TEST_ASSERT(t != NULL, "Tensor not NULL");
    TEST_ASSERT(t->ndim == 2, "ndim == 2");
    TEST_ASSERT(t->dims[0] == 3, "dims[0] == 3");
    TEST_ASSERT(t->dims[1] == 4, "dims[1] == 4");
    TEST_ASSERT(t->total_size == 12, "total_size == 12");
    TEST_ASSERT(t->data != NULL, "data not NULL");
    TEST_ASSERT(strcmp(t->name, "test_2d") == 0, "name == 'test_2d'");
    
    liteinfer_tensor_destroy(t);
    
    /* 创建 4D 张量 (NCHW) */
    int32_t dims4[] = {1, 3, 8, 8};
    t = NULL;
    status = liteinfer_tensor_create(&t, "input", dims4, 4, LITEINFER_DTYPE_FLOAT32);
    
    TEST_ASSERT(status == LITEINFER_OK, "Create 4D tensor");
    TEST_ASSERT(t->total_size == 192, "4D total_size == 192");
    
    liteinfer_tensor_destroy(t);
    
    /* 测试无效参数 */
    int32_t bad_dims[] = {0, 4};
    t = NULL;
    status = liteinfer_tensor_create(&t, "bad", bad_dims, 2, LITEINFER_DTYPE_FLOAT32);
    TEST_ASSERT(status != LITEINFER_OK, "Reject zero dim");
    
    /* 测试 NULL 参数 */
    status = liteinfer_tensor_create(NULL, "null", dims, 2, LITEINFER_DTYPE_FLOAT32);
    TEST_ASSERT(status == LITEINFER_ERR_NULL_POINTER, "Reject NULL output pointer");
}

/**
 * @brief 测试张量数据操作
 */
static void test_tensor_data_ops(void) {
    fprintf(stderr, "\n--- Test: Tensor Data Operations ---\n");
    
    int32_t dims[] = {2, 3};
    LiteInferTensor* t = NULL;
    liteinfer_tensor_create(&t, "data_test", dims, 2, LITEINFER_DTYPE_FLOAT32);
    
    /* 测试 fill */
    LiteInferStatus status = liteinfer_tensor_fill(t, 3.14f);
    TEST_ASSERT(status == LITEINFER_OK, "Fill tensor");
    TEST_ASSERT(fabsf(t->data[0] - 3.14f) < 1e-6f, "data[0] == 3.14");
    TEST_ASSERT(fabsf(t->data[5] - 3.14f) < 1e-6f, "data[5] == 3.14");
    
    /* 测试 zero */
    status = liteinfer_tensor_zero(t);
    TEST_ASSERT(status == LITEINFER_OK, "Zero tensor");
    TEST_ASSERT(t->data[0] == 0.0f, "data[0] == 0.0");
    
    /* 测试 set/get by index */
    status = liteinfer_tensor_set_by_index(t, 3, 42.0f);
    TEST_ASSERT(status == LITEINFER_OK, "Set by index");
    float val = liteinfer_tensor_get_by_index(t, 3);
    TEST_ASSERT(fabsf(val - 42.0f) < 1e-6f, "Get by index == 42.0");
    
    /* 测试 set/get element (2D: h, w) */
    status = liteinfer_tensor_set_element(t, 0, 0, 1, 2, 99.0f);
    TEST_ASSERT(status == LITEINFER_OK, "Set element");
    val = liteinfer_tensor_get_element(t, 0, 0, 1, 2);
    TEST_ASSERT(fabsf(val - 99.0f) < 1e-6f, "Get element == 99.0");
    
    /* 测试越界 */
    val = liteinfer_tensor_get_by_index(t, -1);
    TEST_ASSERT(val == 0.0f, "Out of bounds returns 0");
    val = liteinfer_tensor_get_by_index(t, 100);
    TEST_ASSERT(val == 0.0f, "Out of bounds returns 0");
    
    liteinfer_tensor_destroy(t);
}

/**
 * @brief 测试张量克隆
 */
static void test_tensor_clone(void) {
    fprintf(stderr, "\n--- Test: Tensor Clone ---\n");
    
    int32_t dims[] = {2, 3};
    LiteInferTensor* src = NULL;
    liteinfer_tensor_create(&src, "src", dims, 2, LITEINFER_DTYPE_FLOAT32);
    
    /* 填充数据 */
    for (int32_t i = 0; i < src->total_size; i++) {
        src->data[i] = (float)i;
    }
    
    /* 克隆 */
    LiteInferTensor* dst = NULL;
    LiteInferStatus status = liteinfer_tensor_clone(src, &dst);
    
    TEST_ASSERT(status == LITEINFER_OK, "Clone tensor");
    TEST_ASSERT(dst != NULL, "Cloned tensor not NULL");
    TEST_ASSERT(liteinfer_tensor_shape_equal(src, dst), "Shape equal");
    
    /* 验证数据 */
    bool data_match = true;
    for (int32_t i = 0; i < src->total_size; i++) {
        if (fabsf(src->data[i] - dst->data[i]) > 1e-6f) {
            data_match = false;
            break;
        }
    }
    TEST_ASSERT(data_match, "Cloned data matches");
    
    /* 修改源不影响克隆 */
    src->data[0] = 999.0f;
    TEST_ASSERT(fabsf(dst->data[0] - 0.0f) < 1e-6f, "Clone is independent");
    
    liteinfer_tensor_destroy(src);
    liteinfer_tensor_destroy(dst);
}

/**
 * @brief 测试张量 reshape
 */
static void test_tensor_reshape(void) {
    fprintf(stderr, "\n--- Test: Tensor Reshape ---\n");
    
    int32_t dims[] = {2, 6};
    LiteInferTensor* t = NULL;
    liteinfer_tensor_create(&t, "reshape_test", dims, 2, LITEINFER_DTYPE_FLOAT32);
    
    /* reshape 到 3D */
    int32_t new_dims[] = {2, 2, 3};
    LiteInferStatus status = liteinfer_tensor_reshape(t, new_dims, 3);
    
    TEST_ASSERT(status == LITEINFER_OK, "Reshape to 3D");
    TEST_ASSERT(t->ndim == 3, "ndim == 3 after reshape");
    TEST_ASSERT(t->dims[0] == 2, "dims[0] == 2");
    TEST_ASSERT(t->dims[1] == 2, "dims[1] == 2");
    TEST_ASSERT(t->dims[2] == 3, "dims[2] == 3");
    TEST_ASSERT(t->total_size == 12, "total_size unchanged");
    
    /* 测试不匹配的 reshape */
    int32_t bad_dims[] = {3, 5};
    status = liteinfer_tensor_reshape(t, bad_dims, 2);
    TEST_ASSERT(status == LITEINFER_ERR_SHAPE_MISMATCH, "Reject mismatched reshape");
    
    liteinfer_tensor_destroy(t);
}

/**
 * @brief 测试张量形状比较
 */
static void test_tensor_shape_equal(void) {
    fprintf(stderr, "\n--- Test: Tensor Shape Equal ---\n");
    
    int32_t dims1[] = {2, 3, 4};
    int32_t dims2[] = {2, 3, 4};
    int32_t dims3[] = {2, 3, 5};
    
    LiteInferTensor* t1 = NULL;
    LiteInferTensor* t2 = NULL;
    LiteInferTensor* t3 = NULL;
    
    liteinfer_tensor_create(&t1, "t1", dims1, 3, LITEINFER_DTYPE_FLOAT32);
    liteinfer_tensor_create(&t2, "t2", dims2, 3, LITEINFER_DTYPE_FLOAT32);
    liteinfer_tensor_create(&t3, "t3", dims3, 3, LITEINFER_DTYPE_FLOAT32);
    
    TEST_ASSERT(liteinfer_tensor_shape_equal(t1, t2) == true, "Same shape equal");
    TEST_ASSERT(liteinfer_tensor_shape_equal(t1, t3) == false, "Different shape not equal");
    TEST_ASSERT(liteinfer_tensor_shape_equal(t1, NULL) == false, "NULL not equal");
    
    liteinfer_tensor_destroy(t1);
    liteinfer_tensor_destroy(t2);
    liteinfer_tensor_destroy(t3);
}

/* ========================================================================== */
/*                              主函数                                          */
/* ========================================================================== */

int main(void) {
    fprintf(stderr, "========================================\n");
    fprintf(stderr, "  LiteInfer Tensor Module Tests\n");
    fprintf(stderr, "========================================\n");
    
    liteinfer_init();
    
    test_tensor_create_destroy();
    test_tensor_data_ops();
    test_tensor_clone();
    test_tensor_reshape();
    test_tensor_shape_equal();
    
    fprintf(stderr, "\n========================================\n");
    fprintf(stderr, "  Results: %d passed, %d failed\n", tests_passed, tests_failed);
    fprintf(stderr, "========================================\n");
    
    liteinfer_cleanup();
    
    return (tests_failed > 0) ? 1 : 0;
}