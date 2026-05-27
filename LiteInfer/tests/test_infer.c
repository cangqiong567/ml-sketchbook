/**
 * @file test_infer.c
 * @brief LiteInfer 推理引擎测试
 * 
 * 测试推理引擎的构建和前向推理功能。
 * 模拟一个简单的两层全连接网络。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "../src/export/liteinfer.h"
#include <math.h>

static int tests_passed = 0;
static int tests_failed = 0;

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
 * @brief 测试推理引擎创建与销毁
 */
static void test_engine_create_destroy(void) {
    fprintf(stderr, "\n--- Test: Engine Create & Destroy ---\n");
    
    LiteInferEngine* engine = NULL;
    LiteInferStatus status = liteinfer_engine_create(&engine);
    
    TEST_ASSERT(status == LITEINFER_OK, "Engine create OK");
    TEST_ASSERT(engine != NULL, "Engine not NULL");
    TEST_ASSERT(liteinfer_engine_get_num_layers(engine) == 0, "Initial layers == 0");
    
    liteinfer_engine_destroy(engine);
}

/**
 * @brief 测试添加层
 */
static void test_engine_add_layers(void) {
    fprintf(stderr, "\n--- Test: Engine Add Layers ---\n");
    
    LiteInferEngine* engine = NULL;
    liteinfer_engine_create(&engine);
    
    /* 添加全连接层 */
    float w1[] = {1, 0, 0, 1};  /* 2x2 identity-like */
    float b1[] = {0, 0};
    
    LiteInferStatus status = liteinfer_engine_add_linear(
        engine, "fc1", 2, 2, w1, b1, LITEINFER_ACTIVATION_RELU);
    
    TEST_ASSERT(status == LITEINFER_OK, "Add linear layer OK");
    TEST_ASSERT(liteinfer_engine_get_num_layers(engine) == 1, "Layers == 1 after add");
    
    /* 添加第二个全连接层 */
    float w2[] = {1, 1};  /* 1x2 */
    float b2[] = {0};
    
    status = liteinfer_engine_add_linear(
        engine, "fc2", 2, 1, w2, b2, LITEINFER_ACTIVATION_NONE);
    
    TEST_ASSERT(status == LITEINFER_OK, "Add second linear layer OK");
    TEST_ASSERT(liteinfer_engine_get_num_layers(engine) == 2, "Layers == 2 after add");
    
    /* 打印引擎信息 */
    liteinfer_engine_print_info(engine);
    
    liteinfer_engine_destroy(engine);
}

/**
 * @brief 测试两层全连接网络推理
 * 
 * 网络结构:
 *   Input(2) -> Linear(2->2) -> ReLU -> Linear(2->1) -> Output(1)
 * 
 * 输入: [1.0, -1.0]
 * 第一层权重: [[1, 0], [0, 1]], 偏置: [0, 0]
 * 第一层输出: [1, -1]
 * ReLU 输出: [1, 0]
 * 第二层权重: [[1, 1]], 偏置: [0]
 * 最终输出: [1*1 + 0*1] = [1]
 */
static void test_engine_two_layer_fc(void) {
    fprintf(stderr, "\n--- Test: Two-Layer FC Inference ---\n");
    
    LiteInferEngine* engine = NULL;
    liteinfer_engine_create(&engine);
    
    /* 第一层: 2 -> 2, ReLU */
    float w1[] = {1.0f, 0.0f,
                  0.0f, 1.0f};
    float b1[] = {0.0f, 0.0f};
    liteinfer_engine_add_linear(engine, "fc1", 2, 2, w1, b1, LITEINFER_ACTIVATION_RELU);
    
    /* 第二层: 2 -> 1, 无激活 */
    float w2[] = {1.0f, 1.0f};
    float b2[] = {0.0f};
    liteinfer_engine_add_linear(engine, "fc2", 2, 1, w2, b2, LITEINFER_ACTIVATION_NONE);
    
    /* 执行推理 */
    float input[] = {1.0f, -1.0f};
    int32_t input_dims[] = {1, 2};
    float output[1];
    
    LiteInferStatus status = liteinfer_engine_run(
        engine, input, input_dims, 2, output, 1);
    
    TEST_ASSERT(status == LITEINFER_OK, "Engine run OK");
    TEST_ASSERT(fabsf(output[0] - 1.0f) < 1e-5f, "Output == 1.0");
    
    liteinfer_engine_destroy(engine);
}

/**
 * @brief 测试带偏置的推理
 * 
 * 网络: Input(2) -> Linear(2->2, bias=[1, -1]) -> ReLU -> Linear(2->1)
 * 输入: [0, 0]
 * 第一层: [0+1, 0-1] = [1, -1]
 * ReLU: [1, 0]
 * 第二层 (权重 [1,1], 偏置 [0]): 1+0 = 1
 */
static void test_engine_with_bias(void) {
    fprintf(stderr, "\n--- Test: Engine With Bias ---\n");
    
    LiteInferEngine* engine = NULL;
    liteinfer_engine_create(&engine);
    
    float w1[] = {1.0f, 0.0f,
                  0.0f, 1.0f};
    float b1[] = {1.0f, -1.0f};
    liteinfer_engine_add_linear(engine, "fc1", 2, 2, w1, b1, LITEINFER_ACTIVATION_RELU);
    
    float w2[] = {1.0f, 1.0f};
    float b2[] = {0.0f};
    liteinfer_engine_add_linear(engine, "fc2", 2, 1, w2, b2, LITEINFER_ACTIVATION_NONE);
    
    float input[] = {0.0f, 0.0f};
    int32_t input_dims[] = {1, 2};
    float output[1];
    
    LiteInferStatus status = liteinfer_engine_run(
        engine, input, input_dims, 2, output, 1);
    
    TEST_ASSERT(status == LITEINFER_OK, "Engine run with bias OK");
    TEST_ASSERT(fabsf(output[0] - 1.0f) < 1e-5f, "Output with bias == 1.0");
    
    liteinfer_engine_destroy(engine);
}

/**
 * @brief 测试批量推理
 * 
 * batch_size = 2，同时处理两个输入
 */
static void test_engine_batch_inference(void) {
    fprintf(stderr, "\n--- Test: Batch Inference ---\n");
    
    LiteInferEngine* engine = NULL;
    liteinfer_engine_create(&engine);
    
    /* 恒等映射 + ReLU */
    float w[] = {1.0f, 0.0f,
                 0.0f, 1.0f};
    float b[] = {0.0f, 0.0f};
    liteinfer_engine_add_linear(engine, "fc", 2, 2, w, b, LITEINFER_ACTIVATION_RELU);
    
    /* batch=2 输入 */
    float input[] = {1.0f, -2.0f,   /* 样本 1 */
                     -3.0f, 4.0f};  /* 样本 2 */
    int32_t input_dims[] = {2, 2};
    float output[4];
    
    LiteInferStatus status = liteinfer_engine_run(
        engine, input, input_dims, 2, output, 4);
    
    TEST_ASSERT(status == LITEINFER_OK, "Batch inference OK");
    TEST_ASSERT(fabsf(output[0] - 1.0f) < 1e-5f, "Batch[0][0] == 1.0");
    TEST_ASSERT(fabsf(output[1] - 0.0f) < 1e-5f, "Batch[0][1] == 0.0 (ReLU)");
    TEST_ASSERT(fabsf(output[2] - 0.0f) < 1e-5f, "Batch[1][0] == 0.0 (ReLU)");
    TEST_ASSERT(fabsf(output[3] - 4.0f) < 1e-5f, "Batch[1][1] == 4.0");
    
    liteinfer_engine_destroy(engine);
}

/**
 * @brief 测试错误处理
 */
static void test_engine_error_handling(void) {
    fprintf(stderr, "\n--- Test: Error Handling ---\n");
    
    /* NULL 引擎 */
    LiteInferStatus status = liteinfer_engine_create(NULL);
    TEST_ASSERT(status == LITEINFER_ERR_NULL_POINTER, "Reject NULL engine pointer");
    
    /* 空引擎运行 */
    LiteInferEngine* engine = NULL;
    liteinfer_engine_create(&engine);
    
    float input[] = {1.0f};
    int32_t dims[] = {1, 1};
    float output[1];
    
    status = liteinfer_engine_run(engine, input, dims, 2, output, 1);
    TEST_ASSERT(status == LITEINFER_ERR_INVALID_MODEL, "Reject empty engine run");
    
    liteinfer_engine_destroy(engine);
}

/* ========================================================================== */
/*                              主函数                                          */
/* ========================================================================== */

int main(void) {
    fprintf(stderr, "========================================\n");
    fprintf(stderr, "  LiteInfer Inference Engine Tests\n");
    fprintf(stderr, "========================================\n");
    
    liteinfer_init();
    
    test_engine_create_destroy();
    test_engine_add_layers();
    test_engine_two_layer_fc();
    test_engine_with_bias();
    test_engine_batch_inference();
    test_engine_error_handling();
    
    fprintf(stderr, "\n========================================\n");
    fprintf(stderr, "  Results: %d passed, %d failed\n", tests_passed, tests_failed);
    fprintf(stderr, "========================================\n");
    
    liteinfer_cleanup();
    
    return (tests_failed > 0) ? 1 : 0;
}