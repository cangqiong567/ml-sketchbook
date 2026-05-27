/**
 * @file memory.h
 * @brief LiteInfer 内存管理模块
 * 
 * 提供统一的内存分配、释放、统计功能。
 * 便于后续扩展内存池、对齐分配、嵌入式内存适配等。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_MEMORY_H
#define LITEINFER_MEMORY_H

#include "../utils/common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/*                              内存统计结构                                    */
/* ========================================================================== */

/**
 * @brief 内存使用统计信息
 */
typedef struct {
    int64_t total_allocated;    /**< 累计分配的总字节数 */
    int64_t total_freed;        /**< 累计释放的总字节数 */
    int64_t current_usage;      /**< 当前内存使用量 */
    int64_t peak_usage;         /**< 峰值内存使用量 */
    int32_t alloc_count;        /**< 分配次数 */
    int32_t free_count;         /**< 释放次数 */
} LiteInferMemoryStats;

/* ========================================================================== */
/*                              内存管理 API                                    */
/* ========================================================================== */

/**
 * @brief 分配内存（带零初始化）
 * 
 * @param size 要分配的字节数
 * @return 分配的内存指针，失败返回 NULL
 */
LITEINFER_API void* liteinfer_malloc(size_t size);

/**
 * @brief 分配内存（不初始化）
 * 
 * @param size 要分配的字节数
 * @return 分配的内存指针，失败返回 NULL
 */
LITEINFER_API void* liteinfer_malloc_uninit(size_t size);

/**
 * @brief 分配对齐内存
 * 
 * @param size   要分配的字节数
 * @param align  对齐字节数（必须是 2 的幂）
 * @return 对齐的内存指针，失败返回 NULL
 */
LITEINFER_API void* liteinfer_aligned_malloc(size_t size, size_t align);

/**
 * @brief 释放对齐内存
 * 
 * @param ptr liteinfer_aligned_malloc 返回的指针
 */
LITEINFER_API void liteinfer_aligned_free(void* ptr);

/**
 * @brief 重新分配内存
 * 
 * @param ptr      原始指针
 * @param new_size 新的字节数
 * @return 重新分配的内存指针
 */
LITEINFER_API void* liteinfer_realloc(void* ptr, size_t new_size);

/**
 * @brief 释放内存
 * 
 * @param ptr 要释放的指针
 */
LITEINFER_API void liteinfer_free(void* ptr);

/**
 * @brief 内存拷贝
 * 
 * @param dst  目标地址
 * @param src  源地址
 * @param size 拷贝字节数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_memcpy(void* dst, const void* src, size_t size);

/**
 * @brief 内存设置
 * 
 * @param dst   目标地址
 * @param value 填充值
 * @param size  填充字节数
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_memset(void* dst, int value, size_t size);

/* ========================================================================== */
/*                              内存统计                                        */
/* ========================================================================== */

/**
 * @brief 获取内存使用统计
 * @return 内存统计信息结构体
 */
LITEINFER_API LiteInferMemoryStats liteinfer_memory_get_stats(void);

/**
 * @brief 重置内存统计
 */
LITEINFER_API void liteinfer_memory_reset_stats(void);

/**
 * @brief 打印内存使用报告
 */
LITEINFER_API void liteinfer_memory_print_report(void);

/* ========================================================================== */
/*                              预留扩展接口                                    */
/* ========================================================================== */

/**
 * @brief 初始化内存池（预留接口）
 * 
 * @param pool_size 内存池大小（字节）
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_memory_pool_init(size_t pool_size);

/**
 * @brief 销毁内存池（预留接口）
 * @return LiteInferStatus 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_memory_pool_destroy(void);

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_MEMORY_H */