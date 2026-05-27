# ============================================================================
# LiteInfer - 轻量化嵌入式 AI 推理框架
# CMake 构建配置文件
# ============================================================================

cmake_minimum_required(VERSION 3.14)

# 项目信息
project(LiteInfer
    VERSION 1.0.0
    DESCRIPTION "Lightweight Embedded AI Inference Framework"
    LANGUAGES C
)

# ============================================================================
# 编译选项
# ============================================================================

# C 标准
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# 构建类型默认 Release
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 编译选项（区分 MSVC 和 GCC/Clang）
if(MSVC)
    # MSVC 编译选项
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /W3 /utf-8")
    set(CMAKE_C_FLAGS_DEBUG "/Zi /Od /DLITEINFER_DEBUG")
    set(CMAKE_C_FLAGS_RELEASE "/O2 /DNDEBUG")
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
else()
    # GCC/Clang 编译选项
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra -Wpedantic")
    set(CMAKE_C_FLAGS_DEBUG "-g -O0 -DLITEINFER_DEBUG")
    set(CMAKE_C_FLAGS_RELEASE "-O2 -DNDEBUG")
endif()

# ============================================================================
# 源文件收集
# ============================================================================

# 工具模块
set(UTILS_SOURCES
    src/utils/logger.c
)

# 核心模块
set(CORE_SOURCES
    src/core/tensor.c
    src/core/memory.c
    src/core/infer_engine.c
)

# 算子模块
set(OPS_SOURCES
    src/ops/linear.c
    src/ops/activation.c
    src/ops/pooling.c
    src/ops/conv.c
)

# 导出接口模块
set(EXPORT_SOURCES
    src/export/liteinfer.c
)

# 所有源文件
set(ALL_SOURCES
    ${UTILS_SOURCES}
    ${CORE_SOURCES}
    ${OPS_SOURCES}
    ${EXPORT_SOURCES}
)

# ============================================================================
# 构建动态库
# ============================================================================

# 添加动态库目标
add_library(liteinfer SHARED ${ALL_SOURCES})

# 设置动态库属性
set_target_properties(liteinfer PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    OUTPUT_NAME liteinfer
    # Windows 下 DLL 导出宏
    DEFINE_SYMBOL LITEINFER_BUILD_DLL
)

# 添加编译定义（构建 DLL 时导出符号）
target_compile_definitions(liteinfer PRIVATE LITEINFER_BUILD_DLL)

# 包含目录
target_include_directories(liteinfer
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# 链接数学库（Linux/ARM 需要）
if(UNIX OR (CMAKE_SYSTEM_NAME MATCHES "Linux"))
    target_link_libraries(liteinfer PRIVATE m)
endif()

# ============================================================================
# 构建静态库（可选）
# ============================================================================

add_library(liteinfer_static STATIC ${ALL_SOURCES})

set_target_properties(liteinfer_static PROPERTIES
    OUTPUT_NAME liteinfer
    POSITION_INDEPENDENT_CODE ON
)

# 静态库不需要 DLL 导出/导入修饰
target_compile_definitions(liteinfer_static PUBLIC LITEINFER_STATIC)

target_include_directories(liteinfer_static
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(UNIX OR (CMAKE_SYSTEM_NAME MATCHES "Linux"))
    target_link_libraries(liteinfer_static PRIVATE m)
endif()

# ============================================================================
# 测试可执行文件
# ============================================================================

# 测试：张量操作
add_executable(test_tensor tests/test_tensor.c)
target_link_libraries(test_tensor PRIVATE liteinfer_static)
target_compile_definitions(test_tensor PRIVATE LITEINFER_STATIC)
if(UNIX)
    target_link_libraries(test_tensor PRIVATE m)
endif()

# 测试：算子
add_executable(test_ops tests/test_ops.c)
target_link_libraries(test_ops PRIVATE liteinfer_static)
target_compile_definitions(test_ops PRIVATE LITEINFER_STATIC)
if(UNIX)
    target_link_libraries(test_ops PRIVATE m)
endif()

# 测试：推理引擎
add_executable(test_infer tests/test_infer.c)
target_link_libraries(test_infer PRIVATE liteinfer_static)
target_compile_definitions(test_infer PRIVATE LITEINFER_STATIC)
if(UNIX)
    target_link_libraries(test_infer PRIVATE m)
endif()

# ============================================================================
# 安装规则
# ============================================================================

# 安装动态库
install(TARGETS liteinfer
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# 安装静态库
install(TARGETS liteinfer_static
    ARCHIVE DESTINATION lib
)

# 安装头文件
install(FILES src/export/liteinfer.h
    DESTINATION include/liteinfer
)

# ============================================================================
# 输出信息
# ============================================================================

message(STATUS "============================================")
message(STATUS "  LiteInfer v${PROJECT_VERSION}")
message(STATUS "  Build Type  : ${CMAKE_BUILD_TYPE}")
message(STATUS "  C Compiler  : ${CMAKE_C_COMPILER}")
message(STATUS "  C Standard  : C${CMAKE_C_STANDARD}")
message(STATUS "  Platform    : ${CMAKE_SYSTEM_NAME}")
message(STATUS "  Install Dir : ${CMAKE_INSTALL_PREFIX}")
message(STATUS "============================================")