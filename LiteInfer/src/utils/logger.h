/**
 * @file logger.h
 * @brief LiteInfer 日志系统头文件
 * 
 * 提供轻量级日志输出功能，支持多级别日志，
 * 便于调试和运行时状态追踪。
 * 
 * @author LiteInfer Team
 * @version 1.0.0
 */

#ifndef LITEINFER_LOGGER_H
#define LITEINFER_LOGGER_H

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/*                              日志级别定义                                    */
/* ========================================================================== */

/**
 * @brief 日志级别枚举
 */
typedef enum {
    LITEINFER_LOG_DEBUG   = 0,  /**< 调试信息 */
    LITEINFER_LOG_INFO    = 1,  /**< 一般信息 */
    LITEINFER_LOG_WARNING = 2,  /**< 警告信息 */
    LITEINFER_LOG_ERROR   = 3,  /**< 错误信息 */
    LITEINFER_LOG_FATAL   = 4,  /**< 致命错误 */
    LITEINFER_LOG_NONE    = 5   /**< 关闭日志 */
} LiteInferLogLevel;

/* ========================================================================== */
/*                              日志 API                                       */
/* ========================================================================== */

/**
 * @brief 设置全局日志级别
 * @param level 日志级别
 */
LITEINFER_API void liteinfer_log_set_level(LiteInferLogLevel level);

/**
 * @brief 获取当前日志级别
 * @return 当前日志级别
 */
LITEINFER_API LiteInferLogLevel liteinfer_log_get_level(void);

/**
 * @brief 设置日志输出文件
 * @param filepath 文件路径，NULL 表示输出到 stderr
 * @return 错误码
 */
LITEINFER_API LiteInferStatus liteinfer_log_set_file(const char* filepath);

/**
 * @brief 关闭日志文件（恢复到 stderr 输出）
 */
LITEINFER_API void liteinfer_log_close_file(void);

/**
 * @brief 日志输出函数（内部使用，建议使用宏）
 */
LITEINFER_API void liteinfer_log_output(LiteInferLogLevel level, 
                                         const char* file, 
                                         int line, 
                                         const char* fmt, ...);

/* ========================================================================== */
/*                              日志宏                                         */
/* ========================================================================== */

/** @brief 调试日志 */
#define LITEINFER_LOG_DEBUG(fmt, ...) \
    liteinfer_log_output(LITEINFER_LOG_DEBUG, __FILE__, __LINE__, fmt, ##__VA_ARGS__)

/** @brief 信息日志 */
#define LITEINFER_LOG_INFO(fmt, ...) \
    liteinfer_log_output(LITEINFER_LOG_INFO, __FILE__, __LINE__, fmt, ##__VA_ARGS__)

/** @brief 警告日志 */
#define LITEINFER_LOG_WARN(fmt, ...) \
    liteinfer_log_output(LITEINFER_LOG_WARNING, __FILE__, __LINE__, fmt, ##__VA_ARGS__)

/** @brief 错误日志 */
#define LITEINFER_LOG_ERROR(fmt, ...) \
    liteinfer_log_output(LITEINFER_LOG_ERROR, __FILE__, __LINE__, fmt, ##__VA_ARGS__)

/** @brief 致命错误日志 */
#define LITEINFER_LOG_FATAL(fmt, ...) \
    liteinfer_log_output(LITEINFER_LOG_FATAL, __FILE__, __LINE__, fmt, ##__VA_ARGS__)

#ifdef __cplusplus
}
#endif

#endif /* LITEINFER_LOGGER_H */