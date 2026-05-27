@echo off
REM ============================================================================
REM LiteInfer 构建脚本 (Windows)
REM 
REM 使用方法:
REM   build.bat          - 编译 Release 版本
REM   build.bat debug    - 编译 Debug 版本
REM   build.bat clean    - 清理构建目录
REM   build.bat test     - 编译并运行测试
REM ============================================================================

setlocal enabledelayedexpansion

set "CMAKE_EXE=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "CONFIG=Release"

REM 切换到脚本所在目录（项目根目录）
pushd "%~dp0"

REM 检查 CMake 是否存在
if not exist "%CMAKE_EXE%" (
    echo [ERROR] CMake not found at: %CMAKE_EXE%
    echo Please install CMake or Visual Studio 2022 with C++ CMake tools.
    pause
    popd
    exit /b 1
)

REM 处理参数
if "%1"=="clean" goto :clean
if "%1"=="debug" set "CONFIG=Debug"
if "%1"=="test" goto :build_and_test

REM 默认：编译
goto :build

:clean
echo [LiteInfer] Cleaning build directory...
if exist build rmdir /s /q build
echo [LiteInfer] Clean done.
popd
goto :eof

:build
echo.
echo ============================================================
echo   LiteInfer Build Script
echo   Config: %CONFIG%
echo ============================================================
echo.

REM 创建构建目录
if not exist build mkdir build

REM CMake 配置（使用相对路径避免中文路径问题）
echo [Step 1/2] Configuring with CMake...
"%CMAKE_EXE%" -S . -B build -G "Visual Studio 17 2022"
if errorlevel 1 (
    echo [ERROR] CMake configuration failed!
    pause
    exit /b 1
)

REM CMake 编译
echo.
echo [Step 2/2] Building (%CONFIG%)...
"%CMAKE_EXE%" --build build --config %CONFIG%
if errorlevel 1 (
    echo [ERROR] Build failed!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Build successful!
echo   Output: build\%CONFIG%\
echo ============================================================
echo.
echo   Run tests:
echo     build\%CONFIG%\test_tensor.exe
echo     build\%CONFIG%\test_ops.exe
echo     build\%CONFIG%\test_infer.exe
echo.
echo   Run Python demo:
echo     cd python\examples
echo     python demo_infer.py
echo.
goto :eof

:build_and_test
call :build
if errorlevel 1 goto :eof

echo.
echo ============================================================
echo   Running Tests...
echo ============================================================
echo.

echo --- test_tensor ---
"%~dp0build\%CONFIG%\test_tensor.exe"
echo.

echo --- test_ops ---
"%~dp0build\%CONFIG%\test_ops.exe"
echo.

echo --- test_infer ---
"%~dp0build\%CONFIG%\test_infer.exe"
echo.

echo ============================================================
echo   All tests completed!
echo ============================================================
popd
goto :eof
