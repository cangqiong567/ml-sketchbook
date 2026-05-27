/**
 * @file liteinfer.c
 * @brief LiteInfer 对外统一 API 实现
 * 
 * 实现对外暴露的所有 API 函数。
 * 这些函数是对底层模块的封装，提供简洁的调用接口。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "liteinfer.h"

/* ========================================================================== */
/*                              版本查询实现                                    */
/* ========================================================================== */

const char* liteinfer_version(void) {
    return LITEINFER_VERSION_STRING;
}

void liteinfer_version_info(int* major, int* minor, int* patch) {
    if (major != NULL) *major = LITEINFER_VERSION_MAJOR;
    if (minor != NULL) *minor = LITEINFER_VERSION_MINOR;
    if (patch != NULL) *patch = LITEINFER_VERSION_PATCH;
}

/* ========================================================================== */
/*                              初始化与清理实现                                 */
/* ========================================================================== */

LiteInferStatus liteinfer_init(void) {
    /* 设置默认日志级别 */
    liteinfer_log_set_level(LITEINFER_LOG_INFO);
    
    /* 重置内存统计 */
    liteinfer_memory_reset_stats();
    
    LITEINFER_LOG_INFO("LiteInfer v%s initialized", LITEINFER_VERSION_STRING);

    /* 确定平台名称（避免在宏参数中使用预处理器指令，兼容 MSVC） */
    const char* platform_name = "Unknown";
#if defined(LITEINFER_PLATFORM_WINDOWS)
    platform_name = "Windows";
#elif defined(LITEINFER_PLATFORM_LINUX)
    platform_name = "Linux";
#elif defined(LITEINFER_PLATFORM_MACOS)
    platform_name = "macOS";
#elif defined(LITEINFER_PLATFORM_ARM)
    platform_name = "ARM";
#endif
    LITEINFER_LOG_INFO("  Platform: %s", platform_name);
    
    return LITEINFER_OK;
}

void liteinfer_cleanup(void) {
    LITEINFER_LOG_INFO("LiteInfer cleanup");
    
    /* 打印内存报告 */
    liteinfer_memory_print_report();
    
    /* 关闭日志文件 */
    liteinfer_log_close_file();
}

void liteinfer_set_log_level(int level) {
    liteinfer_log_set_level((LiteInferLogLevel)level);
}

/* ========================================================================== */
/*                              快捷推理接口实现                                 */
/* ========================================================================== */

LiteInferStatus liteinfer_quick_linear(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int batch_size,
    int in_features,
    int out_features)
{
    return liteinfer_linear_forward_raw(
        input_data, weight_data, bias_data, output_data,
        batch_size, in_features, out_features);
}

LiteInferStatus liteinfer_quick_relu(
    const float* input_data,
    float* output_data,
    int size)
{
    return liteinfer_relu_forward_raw(input_data, output_data, size);
}

LiteInferStatus liteinfer_quick_conv2d(
    const float* input_data,
    const float* weight_data,
    const float* bias_data,
    float* output_data,
    int batch, int in_channels, int out_channels,
    int in_h, int in_w,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w)
{
    /* 计算输出尺寸 */
    int out_h = liteinfer_conv_output_size(in_h, kernel_h, stride_h, pad_h);
    int out_w = liteinfer_conv_output_size(in_w, kernel_w, stride_w, pad_w);
    
    if (out_h <= 0 || out_w <= 0) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    return liteinfer_conv2d_forward_raw(
        input_data, weight_data, bias_data, output_data,
        batch, in_channels, out_channels,
        in_h, in_w, out_h, out_w,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w);
}

LiteInferStatus liteinfer_quick_maxpool(
    const float* input_data,
    float* output_data,
    int batch, int channels,
    int in_h, int in_w,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w)
{
    /* 计算输出尺寸 */
    int out_h = liteinfer_pool_output_size(in_h, kernel_h, stride_h, pad_h);
    int out_w = liteinfer_pool_output_size(in_w, kernel_w, stride_w, pad_w);
    
    if (out_h <= 0 || out_w <= 0) {
        return LITEINFER_ERR_INVALID_PARAM;
    }
    
    return liteinfer_maxpool_forward_raw(
        input_data, output_data,
        batch, channels, in_h, in_w, out_h, out_w,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w);
}

/* ========================================================================== */
/*                              内存统计接口实现                                 */
/* ========================================================================== */

long long liteinfer_get_memory_usage(void) {
    LiteInferMemoryStats stats = liteinfer_memory_get_stats();
    return (long long)stats.current_usage;
}

long long liteinfer_get_peak_memory_usage(void) {
    LiteInferMemoryStats stats = liteinfer_memory_get_stats();
    return (long long)stats.peak_usage;
}

void liteinfer_print_memory_report(void) {
    liteinfer_memory_print_report();
}