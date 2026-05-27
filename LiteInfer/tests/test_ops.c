/**
 * @file test_ops.c
 * @brief LiteInfer 算子模块测试
 * 
 * 测试全连接、ReLU、池化、卷积等算子的正确性。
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
 * @brief 测试全连接层
 * 
 * 手工构造输入和权重，验证输出是否正确。
 */
static void test_linear(void) {
    fprintf(stderr, "\n--- Test: Linear Layer ---\n");
    
    /*
     * 输入: [[1.0, 2.0, 3.0]]  (batch=1, in_features=3)
     * 权重: [[1.0, 0.0, 0.0],   (out_features=2, in_features=3)
     *        [0.0, 1.0, 0.0]]
     * 偏置: [0.5, -0.5]
     * 
     * 期望输出:
     *   out[0] = 1*1 + 2*0 + 3*0 + 0.5 = 1.5
     *   out[1] = 1*0 + 2*1 + 3*0 - 0.5 = 1.5
     */
    float input[]  = {1.0f, 2.0f, 3.0f};
    float weight[] = {1.0f, 0.0f, 0.0f,
                      0.0f, 1.0f, 0.0f};
    float bias[]   = {0.5f, -0.5f};
    float output[2];
    
    LiteInferStatus status = liteinfer_quick_linear(
        input, weight, bias, output, 1, 3, 2);
    
    TEST_ASSERT(status == LITEINFER_OK, "Linear forward OK");
    TEST_ASSERT(fabsf(output[0] - 1.5f) < 1e-5f, "Linear output[0] == 1.5");
    TEST_ASSERT(fabsf(output[1] - 1.5f) < 1e-5f, "Linear output[1] == 1.5");
    
    /* 测试无偏置 */
    float output2[2];
    status = liteinfer_quick_linear(input, weight, NULL, output2, 1, 3, 2);
    TEST_ASSERT(status == LITEINFER_OK, "Linear without bias OK");
    TEST_ASSERT(fabsf(output2[0] - 1.0f) < 1e-5f, "Linear no bias output[0] == 1.0");
    TEST_ASSERT(fabsf(output2[1] - 2.0f) < 1e-5f, "Linear no bias output[1] == 2.0");
}

/**
 * @brief 测试 ReLU 激活函数
 */
static void test_relu(void) {
    fprintf(stderr, "\n--- Test: ReLU ---\n");
    
    float input[]  = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    float output[5];
    
    LiteInferStatus status = liteinfer_quick_relu(input, output, 5);
    
    TEST_ASSERT(status == LITEINFER_OK, "ReLU forward OK");
    TEST_ASSERT(fabsf(output[0] - 0.0f) < 1e-6f, "ReLU(-2) == 0");
    TEST_ASSERT(fabsf(output[1] - 0.0f) < 1e-6f, "ReLU(-1) == 0");
    TEST_ASSERT(fabsf(output[2] - 0.0f) < 1e-6f, "ReLU(0) == 0");
    TEST_ASSERT(fabsf(output[3] - 1.0f) < 1e-6f, "ReLU(1) == 1");
    TEST_ASSERT(fabsf(output[4] - 2.0f) < 1e-6f, "ReLU(2) == 2");
}

/**
 * @brief 测试最大池化
 * 
 * 构造 2x2 输入，2x2 池化窗口，stride=2
 */
static void test_maxpool(void) {
    fprintf(stderr, "\n--- Test: MaxPool ---\n");
    
    /*
     * 输入 [1, 1, 4, 4]:
     *   1  2  3  4
     *   5  6  7  8
     *   9 10 11 12
     *  13 14 15 16
     * 
     * 2x2 池化, stride=2:
     *   6  8
     *  14 16
     */
    float input[] = {
        1,  2,  3,  4,
        5,  6,  7,  8,
        9, 10, 11, 12,
        13, 14, 15, 16
    };
    float output[4];
    
    LiteInferStatus status = liteinfer_quick_maxpool(
        input, output, 1, 1, 4, 4, 2, 2, 2, 2, 0, 0);
    
    TEST_ASSERT(status == LITEINFER_OK, "MaxPool forward OK");
    TEST_ASSERT(fabsf(output[0] - 6.0f) < 1e-6f, "MaxPool[0,0] == 6");
    TEST_ASSERT(fabsf(output[1] - 8.0f) < 1e-6f, "MaxPool[0,1] == 8");
    TEST_ASSERT(fabsf(output[2] - 14.0f) < 1e-6f, "MaxPool[1,0] == 14");
    TEST_ASSERT(fabsf(output[3] - 16.0f) < 1e-6f, "MaxPool[1,1] == 16");
}

/**
 * @brief 测试 2D 卷积
 * 
 * 构造简单的 3x3 输入和 2x2 卷积核
 */
static void test_conv2d(void) {
    fprintf(stderr, "\n--- Test: Conv2D ---\n");
    
    /*
     * 输入 [1, 1, 3, 3]:
     *   1 2 3
     *   4 5 6
     *   7 8 9
     * 
     * 卷积核 [1, 1, 2, 2]:
     *   1 0
     *   0 1
     * 
     * 无偏置, stride=1, pad=0
     * 输出 [1, 1, 2, 2]:
     *   1*1+2*0+4*0+5*1 = 6
     *   2*1+3*0+5*0+6*1 = 8
     *   4*1+5*0+7*0+8*1 = 12
     *   5*1+6*0+8*0+9*1 = 14
     */
    float input[]  = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    float weight[] = {1, 0, 0, 1};
    float output[4];
    
    LiteInferStatus status = liteinfer_quick_conv2d(
        input, weight, NULL, output,
        1, 1, 1, 3, 3, 2, 2, 1, 1, 0, 0);
    
    TEST_ASSERT(status == LITEINFER_OK, "Conv2D forward OK");
    TEST_ASSERT(fabsf(output[0] - 6.0f) < 1e-5f, "Conv2D[0,0] == 6");
    TEST_ASSERT(fabsf(output[1] - 8.0f) < 1e-5f, "Conv2D[0,1] == 8");
    TEST_ASSERT(fabsf(output[2] - 12.0f) < 1e-5f, "Conv2D[1,0] == 12");
    TEST_ASSERT(fabsf(output[3] - 14.0f) < 1e-5f, "Conv2D[1,1] == 14");
}

/**
 * @brief 测试多通道卷积
 */
static void test_conv2d_multichannel(void) {
    fprintf(stderr, "\n--- Test: Conv2D Multi-Channel ---\n");
    
    /*
     * 输入 [1, 2, 3, 3]: 2 个通道的 3x3
     * 通道 0: 全 1
     * 通道 1: 全 2
     * 
     * 卷积核 [1, 2, 2, 2]: 1 个输出通道, 2 个输入通道, 2x2
     * 通道 0: 全 1
     * 通道 1: 全 0.5
     * 
     * stride=1, pad=0
     * 输出位置 (0,0):
     *   通道0: 1*1+1*1+1*1+1*1 = 4
     *   通道1: 2*0.5+2*0.5+2*0.5+2*0.5 = 4
     *   总和 = 8
     */
    float input[18];   /* 2 * 3 * 3 = 18 */
    float weight[8];   /* 1 * 2 * 2 * 2 = 8 */
    float output[4];   /* 1 * 1 * 2 * 2 = 4 */
    
    /* 填充输入 */
    for (int i = 0; i < 9; i++) input[i] = 1.0f;
    for (int i = 9; i < 18; i++) input[i] = 2.0f;
    
    /* 填充权重 */
    for (int i = 0; i < 4; i++) weight[i] = 1.0f;
    for (int i = 4; i < 8; i++) weight[i] = 0.5f;
    
    LiteInferStatus status = liteinfer_quick_conv2d(
        input, weight, NULL, output,
        1, 2, 1, 3, 3, 2, 2, 1, 1, 0, 0);
    
    TEST_ASSERT(status == LITEINFER_OK, "Multi-channel Conv2D OK");
    TEST_ASSERT(fabsf(output[0] - 8.0f) < 1e-5f, "Multi-channel output[0] == 8");
    TEST_ASSERT(fabsf(output[1] - 8.0f) < 1e-5f, "Multi-channel output[1] == 8");
    TEST_ASSERT(fabsf(output[2] - 8.0f) < 1e-5f, "Multi-channel output[2] == 8");
    TEST_ASSERT(fabsf(output[3] - 8.0f) < 1e-5f, "Multi-channel output[3] == 8");
}

/* ========================================================================== */
/*                              主函数                                          */
/* ========================================================================== */

int main(void) {
    fprintf(stderr, "========================================\n");
    fprintf(stderr, "  LiteInfer Ops Module Tests\n");
    fprintf(stderr, "========================================\n");
    
    liteinfer_init();
    
    test_linear();
    test_relu();
    test_maxpool();
    test_conv2d();
    test_conv2d_multichannel();
    
    fprintf(stderr, "\n========================================\n");
    fprintf(stderr, "  Results: %d passed, %d failed\n", tests_passed, tests_failed);
    fprintf(stderr, "========================================\n");
    
    liteinfer_cleanup();
    
    return (tests_failed > 0) ? 1 : 0;
}