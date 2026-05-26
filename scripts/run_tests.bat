@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

echo ============================================
echo   VulkanPCG 功能测试套件
echo ============================================
echo.

set BUILD_DIR=%~dp0build
set TEST_LOG=%BUILD_DIR%\test_results.log
set REPORT_FILE=%BUILD_DIR%\test_report.json

if not exist "%BUILD_DIR%" (
    echo [ERROR] 构建目录不存在: %BUILD_DIR%
    echo 请先运行 cmake 构建
    exit /b 1
)

cd /d "%BUILD_DIR%"

echo [1/8] 运行统一测试框架...
if exist "testRunner.exe" (
    testRunner.exe --report > "%TEST_LOG%" 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] 统一测试通过
    ) else (
        echo   [WARN] 部分测试失败，查看 %TEST_LOG%
    )
) else (
    echo   [SKIP] testRunner.exe 未构建
)

echo.
echo [2/8] 运行 BLAS 测试...
if exist "testBLAS_mini.exe" (
    testBLAS_mini.exe > nul 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] BLAS 测试通过
    ) else (
        echo   [FAIL] BLAS 测试失败
    )
) else (
    echo   [SKIP] testBLAS_mini.exe 未构建
)

echo.
echo [3/8] 运行 SpMV 测试...
if exist "testVulkanSpMV_standalone.exe" (
    testVulkanSpMV_standalone.exe > nul 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] SpMV 测试通过
    ) else (
        echo   [FAIL] SpMV 测试失败
    )
) else (
    echo   [SKIP] testVulkanSpMV_standalone.exe 未构建
)

echo.
echo [4/8] 运行预条件器测试...
if exist "testPrecond_mini.exe" (
    testPrecond_mini.exe > nul 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] 预条件器测试通过
    ) else (
        echo   [FAIL] 预条件器测试失败
    )
) else (
    echo   [SKIP] testPrecond_mini.exe 未构建
)

echo.
echo [5/8] 运行 Block-Diagonal 测试...
if exist "testBlockDiag_mini.exe" (
    testBlockDiag_mini.exe > nul 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] Block-Diagonal 测试通过
    ) else (
        echo   [FAIL] Block-Diagonal 测试失败
    )
) else (
    echo   [SKIP] testBlockDiag_mini.exe 未构建
)

echo.
echo [6/8] 运行 ILU 测试...
if exist "testILU_mini.exe" (
    testILU_mini.exe > nul 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] ILU 测试通过
    ) else (
        echo   [FAIL] ILU 测试失败
    )
) else (
    echo   [SKIP] testILU_mini.exe 未构建
)

echo.
echo [7/8] 运行矩阵装配测试...
if exist "testAssemble_mini.exe" (
    testAssemble_mini.exe > nul 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] 矩阵装配测试通过
    ) else (
        echo   [FAIL] 矩阵装配测试失败
    )
) else (
    echo   [SKIP] testAssemble_mini.exe 未构建
)

echo.
echo [8/8] 运行 PBiCG 核测试...
if exist "testPbicgKernel.exe" (
    testPbicgKernel.exe > nul 2>&1
    if !ERRORLEVEL! equ 0 (
        echo   [PASS] PBiCG Kernel 测试通过
    ) else (
        echo   [FAIL] PBiCG Kernel 测试失败
    )
) else (
    echo   [SKIP] testPbicgKernel.exe 未构建
)

echo.
echo ============================================
echo   测试完成
if exist "%REPORT_FILE%" (
    echo   报告文件: %REPORT_FILE%
)
echo ============================================

endlocal
