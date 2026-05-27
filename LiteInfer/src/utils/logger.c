/**
 * @file logger.c
 * @brief LiteInfer 日志系统实现
 * 
 * 实现轻量级日志输出功能，支持多级别日志和文件输出。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#include "logger.h"
#include <stdarg.h>
#include <time.h>

/* ========================================================================== */
/*                              内部变量                                        */
/* ========================================================================== */

/** @brief 当前日志级别 */
static LiteInferLogLevel g_log_level = LITEINFER_LOG_INFO;

/** @brief 日志输出文件指针 */
static FILE* g_log_file = NULL;

/** @brief 日志级别名称 */
static const char* g_log_level_names[] = {
    "DEBUG",
    "INFO",
    "WARN",
    "ERROR",
    "FATAL",
    "NONE"
};

/* ========================================================================== */
/*                              内部函数                                        */
/* ========================================================================== */

/**
 * @brief 获取当前时间字符串
 * @param buf 输出缓冲区
 * @param size 缓冲区大小
 */
static void get_time_string(char* buf, size_t size) {
    time_t now = time(NULL);
    struct tm* tm_info = localtime(&now);
    strftime(buf, size, "%Y-%m-%d %H:%M:%S", tm_info);
}

/**
 * @brief 从文件路径中提取文件名
 * @param path 完整文件路径
 * @return 文件名指针
 */
static const char* get_filename(const char* path) {
    const char* filename = path;
    const char* p = path;
    
    while (*p != '\0') {
        if (*p == '/' || *p == '\\') {
            filename = p + 1;
        }
        p++;
    }
    
    return filename;
}

/* ========================================================================== */
/*                              公共 API 实现                                   */
/* ========================================================================== */

void liteinfer_log_set_level(LiteInferLogLevel level) {
    g_log_level = level;
}

LiteInferLogLevel liteinfer_log_get_level(void) {
    return g_log_level;
}

LiteInferStatus liteinfer_log_set_file(const char* filepath) {
    /* 关闭之前的文件 */
    liteinfer_log_close_file();
    
    if (filepath == NULL) {
        /* NULL 表示使用 stderr */
        return LITEINFER_OK;
    }
    
    /* 打开日志文件 */
    g_log_file = fopen(filepath, "a");
    if (g_log_file == NULL) {
        fprintf(stderr, "[LiteInfer] Failed to open log file: %s\n", filepath);
        return LITEINFER_ERR_FILE_NOT_FOUND;
    }
    
    return LITEINFER_OK;
}

void liteinfer_log_close_file(void) {
    if (g_log_file != NULL && g_log_file != stderr) {
        fclose(g_log_file);
        g_log_file = NULL;
    }
}

void liteinfer_log_output(LiteInferLogLevel level, 
                           const char* file, 
                           int line, 
                           const char* fmt, ...) {
    /* 检查日志级别 */
    if (level < g_log_level) {
        return;
    }
    
    /* 获取输出目标 */
    FILE* output = (g_log_file != NULL) ? g_log_file : stderr;
    
    /* 获取时间字符串 */
    char time_buf[64];
    get_time_string(time_buf, sizeof(time_buf));
    
    /* 获取文件名 */
    const char* filename = get_filename(file);
    
    /* 输出日志头 */
    fprintf(output, "[%s] [%s] %s:%d: ", 
            time_buf, g_log_level_names[level], filename, line);
    
    /* 输出日志内容 */
    va_list args;
    va_start(args, fmt);
    vfprintf(output, fmt, args);
    va_end(args);
    
    /* 换行 */
    fprintf(output, "\n");
    
    /* 刷新缓冲区 */
    fflush(output);
}