/**
 * @file memory.c
 * @brief LiteInfer 内存管理模块实现
 * 
 * 实现统一的内存分配、释放、统计功能。
 * 所有内存操作通过此模块进行，便于追踪和调试。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "memory.h"
#include "../utils/logger.h"

/* ========================================================================== */
/*                              内部变量                                        */
/* ========================================================================== */

/** @brief 全局内存统计 */
static LiteInferMemoryStats g_mem_stats = {0, 0, 0, 0, 0, 0};

/** @brief 内存池是否已初始化 (预留) */
static bool g_memory_pool_initialized = false;

/* ========================================================================== */
/*                              内部辅助函数                                    */
/* ========================================================================== */

/**
 * @brief 更新内存统计信息（分配时调用）
 * @param size 分配的字节数
 */
static void update_alloc_stats(size_t size) {
    g_mem_stats.total_allocated += (int64_t)size;
    g_mem_stats.current_usage += (int64_t)size;
    g_mem_stats.alloc_count++;
    
    if (g_mem_stats.current_usage > g_mem_stats.peak_usage) {
        g_mem_stats.peak_usage = g_mem_stats.current_usage;
    }
}

/**
 * @brief 更新内存统计信息（释放时调用）
 * @param size 释放的字节数
 */
static void update_free_stats(size_t size) {
    g_mem_stats.total_freed += (int64_t)size;
    g_mem_stats.current_usage -= (int64_t)size;
    g_mem_stats.free_count++;
    
    /* 防止下溢 */
    if (g_mem_stats.current_usage < 0) {
        g_mem_stats.current_usage = 0;
    }
}

/* ========================================================================== */
/*                              内存管理 API 实现                               */
/* ========================================================================== */

void* liteinfer_malloc(size_t size) {
    if (size == 0) {
        return NULL;
    }
    
    void* ptr = calloc(1, size);
    if (ptr != NULL) {
        update_alloc_stats(size);
    } else {
        LITEINFER_LOG_ERROR("Memory allocation failed: %zu bytes", size);
    }
    
    return ptr;
}

void* liteinfer_malloc_uninit(size_t size) {
    if (size == 0) {
        return NULL;
    }
    
    void* ptr = malloc(size);
    if (ptr != NULL) {
        update_alloc_stats(size);
    } else {
        LITEINFER_LOG_ERROR("Memory allocation failed: %zu bytes", size);
    }
    
    return ptr;
}

void* liteinfer_aligned_malloc(size_t size, size_t align) {
    if (size == 0 || align == 0) {
        return NULL;
    }
    
    /* align 必须是 2 的幂 */
    if ((align & (align - 1)) != 0) {
        LITEINFER_LOG_ERROR("Alignment must be power of 2, got %zu", align);
        return NULL;
    }
    
    /* 分配额外空间用于对齐和存储原始指针 */
    size_t total_size = size + align + sizeof(void*);
    void* raw_ptr = malloc(total_size);
    if (raw_ptr == NULL) {
        LITEINFER_LOG_ERROR("Aligned memory allocation failed: %zu bytes", size);
        return NULL;
    }
    
    /* 计算对齐后的地址 */
    uintptr_t raw_addr = (uintptr_t)raw_ptr + sizeof(void*);
    uintptr_t aligned_addr = (raw_addr + align - 1) & ~(align - 1);
    void* aligned_ptr = (void*)aligned_addr;
    
    /* 在对齐指针前存储原始指针 */
    ((void**)aligned_ptr)[-1] = raw_ptr;
    
    update_alloc_stats(size);
    
    return aligned_ptr;
}

void liteinfer_aligned_free(void* ptr) {
    if (ptr == NULL) {
        return;
    }
    
    /* 获取原始指针 */
    void* raw_ptr = ((void**)ptr)[-1];
    free(raw_ptr);
}

void* liteinfer_realloc(void* ptr, size_t new_size) {
    if (new_size == 0) {
        liteinfer_free(ptr);
        return NULL;
    }
    
    if (ptr == NULL) {
        return liteinfer_malloc(new_size);
    }
    
    void* new_ptr = realloc(ptr, new_size);
    if (new_ptr != NULL) {
        /* 简化统计：不追踪旧大小 */
        update_alloc_stats(new_size);
    } else {
        LITEINFER_LOG_ERROR("Memory reallocation failed: %zu bytes", new_size);
    }
    
    return new_ptr;
}

void liteinfer_free(void* ptr) {
    if (ptr == NULL) {
        return;
    }
    
    free(ptr);
}

LiteInferStatus liteinfer_memcpy(void* dst, const void* src, size_t size) {
    if (dst == NULL || src == NULL) {
        return LITEINFER_ERR_NULL_POINTER;
    }
    if (size == 0) {
        return LITEINFER_OK;
    }
    
    memcpy(dst, src, size);
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_memset(void* dst, int value, size_t size) {
    if (dst == NULL) {
        return LITEINFER_ERR_NULL_POINTER;
    }
    if (size == 0) {
        return LITEINFER_OK;
    }
    
    memset(dst, value, size);
    return LITEINFER_OK;
}

/* ========================================================================== */
/*                              内存统计实现                                    */
/* ========================================================================== */

LiteInferMemoryStats liteinfer_memory_get_stats(void) {
    return g_mem_stats;
}

void liteinfer_memory_reset_stats(void) {
    memset(&g_mem_stats, 0, sizeof(LiteInferMemoryStats));
}

void liteinfer_memory_print_report(void) {
    fprintf(stderr, "============ Memory Report ============\n");
    fprintf(stderr, "  Total Allocated : %lld bytes\n", (long long)g_mem_stats.total_allocated);
    fprintf(stderr, "  Total Freed     : %lld bytes\n", (long long)g_mem_stats.total_freed);
    fprintf(stderr, "  Current Usage   : %lld bytes\n", (long long)g_mem_stats.current_usage);
    fprintf(stderr, "  Peak Usage      : %lld bytes\n", (long long)g_mem_stats.peak_usage);
    fprintf(stderr, "  Alloc Count     : %d\n", g_mem_stats.alloc_count);
    fprintf(stderr, "  Free Count      : %d\n", g_mem_stats.free_count);
    fprintf(stderr, "  Leak Check      : %s\n", 
            (g_mem_stats.current_usage == 0) ? "PASS" : "LEAK DETECTED!");
    fprintf(stderr, "=======================================\n");
}

/* ========================================================================== */
/*                              预留扩展接口实现                                 */
/* ========================================================================== */

LiteInferStatus liteinfer_memory_pool_init(size_t pool_size) {
    if (g_memory_pool_initialized) {
        LITEINFER_LOG_WARN("Memory pool already initialized");
        return LITEINFER_ERR_ALREADY_INIT;
    }
    
    /* TODO: 实现内存池分配逻辑 */
    /* 预留接口，后续可实现固定大小内存池、slab 分配器等 */
    LITEINFER_LOG_INFO("Memory pool init: %zu bytes (not implemented yet)", pool_size);
    
    g_memory_pool_initialized = true;
    return LITEINFER_OK;
}

LiteInferStatus liteinfer_memory_pool_destroy(void) {
    if (!g_memory_pool_initialized) {
        return LITEINFER_ERR_NOT_INITIALIZED;
    }
    
    /* TODO: 实现内存池销毁逻辑 */
    LITEINFER_LOG_INFO("Memory pool destroy (not implemented yet)");
    
    g_memory_pool_initialized = false;
    return LITEINFER_OK;
}