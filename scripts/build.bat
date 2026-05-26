@echo off
REM ============================================================================
REM VulkanSolver CMake Build Script for Windows
REM ============================================================================
REM Prerequisites:
REM   1. CMake >= 3.18
REM   2. Vulkan SDK (LunarG) - https://vulkan.lunarg.com/
REM   3. Compiler: Visual Studio, MinGW-w64, or LLVM/Clang
REM
REM Usage:
REM   build.bat [options]
REM
REM Options:
REM   --clean      : Clean build directory first
REM   --test       : Build with test executable
REM   --shared     : Build shared library
REM   --vs2022     : Force Visual Studio 2022
REM   --mingw      : Use MinGW Makefiles
REM   --ninja      : Use Ninja generator
REM   --msvc       : Use MSVC (default if available)
REM ============================================================================

setlocal enabledelayedexpansion

REM Parse arguments
set "CLEAN="
set "BUILD_TEST=ON"
set "BUILD_SHARED=OFF"
set "FORCE_GENERATOR="

:parse_args
if "%~1"=="" goto :detect_generator
if /i "%~1"=="--clean"    set "CLEAN=1" & shift & goto :parse_args
if /i "%~1"=="--test"     set "BUILD_TEST=ON" & shift & goto :parse_args
if /i "%~1"=="--shared"   set "BUILD_SHARED=ON" & shift & goto :parse_args
if /i "%~1"=="--vs2022"   set "FORCE_GENERATOR=Visual Studio 17 2022" & shift & goto :parse_args
if /i "%~1"=="--mingw"    set "FORCE_GENERATOR=MinGW Makefiles" & shift & goto :parse_args
if /i "%~1"=="--ninja"    set "FORCE_GENERATOR=Ninja" & shift & goto :parse_args
if /i "%~1"=="--msvc"     set "FORCE_GENERATOR=Visual Studio 17 2022" & shift & goto :parse_args
echo Unknown option: %~1
echo Usage: build.bat [--clean] [--test] [--shared] [--vs2022] [--mingw] [--ninja]
exit /b 1

:detect_generator
if defined FORCE_GENERATOR (
    set "GENERATOR=%FORCE_GENERATOR%"
    goto :check_vulkan
)

REM Auto-detect available generator
echo Detecting available build tools...

REM Check for Visual Studio
where msbuild.exe >nul 2>&1
if %ERRORLEVEL%==0 (
    REM VS found via msbuild
    set "GENERATOR=Visual Studio 17 2022"
    goto :check_vulkan
)

REM Check for Ninja
where ninja.exe >nul 2>&1
if %ERRORLEVEL%==0 (
    set "GENERATOR=Ninja"
    goto :check_vulkan
)

REM Check for MinGW
where mingw32-make.exe >nul 2>&1
if %ERRORLEVEL%==0 (
    set "GENERATOR=MinGW Makefiles"
    goto :check_vulkan
)

REM Check for GCC (MSYS2)
where gcc.exe >nul 2>&1
if %ERRORLEVEL%==0 (
    set "GENERATOR=MinGW Makefiles"
    goto :check_vulkan
)

REM Fallback to CMake default
echo WARNING: No known generator detected. Using CMake default.
set "GENERATOR="

:check_vulkan
REM Check Vulkan SDK
if not defined VULKAN_SDK (
    if exist "E:\VulkanSDK" (
        REM Find latest version
        for /d %%D in ("E:\VulkanSDK\1.*") do set "VULKAN_SDK=%%~fD"
    ) else if exist "C:\VulkanSDK" (
        for /d %%D in ("C:\VulkanSDK\1.*") do set "VULKAN_SDK=%%~fD"
    ) else if exist "%USERPROFILE%\VulkanSDK" (
        for /d %%D in ("%USERPROFILE%\VulkanSDK\1.*") do set "VULKAN_SDK=%%~fD"
    )
)

if not defined VULKAN_SDK (
    echo ERROR: VULKAN_SDK environment variable not set.
    echo.
    echo Please either:
    echo   1. Download LunarG Vulkan SDK from: https://vulkan.lunarg.com/sdk/home
    echo   2. Set VULKAN_SDK to the installation path
    echo      Example: setx VULKAN_SDK "E:\VulkanSDK\1.4.341.1"
    echo.
    echo Current searched locations:
    echo   E:\VulkanSDK
    echo   C:\VulkanSDK
    echo   %USERPROFILE%\VulkanSDK
    exit /b 1
)

echo Using Vulkan SDK: %VULKAN_SDK%

REM Check CMake
cmake --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: CMake not found. Please install CMake >= 3.18
    echo Download from: https://cmake.org/download/
    exit /b 1
)
echo CMake version:
cmake --version | findstr /r "^cmake"

REM Setup build directory
set "BUILD_DIR=%~dp0build"
set "INSTALL_DIR=%~dp0install"

if "%CLEAN%"=="1" (
    echo Cleaning build directory...
    if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
)

if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

cd /d "%BUILD_DIR%"

REM Configure
echo.
echo Configuring VulkanSolver...
if defined GENERATOR (
    echo Using generator: %GENERATOR%
    cmake .. ^
        -G "%GENERATOR%" ^
        -DCMAKE_BUILD_TYPE=Release ^
        -DVULKAN_SDK=%VULKAN_SDK% ^
        -DBUILD_TEST=%BUILD_TEST% ^
        -DBUILD_SHARED_LIB=%BUILD_SHARED% ^
        -DEMBED_SPIRV=ON ^
        -DCMAKE_INSTALL_PREFIX="%INSTALL_DIR%"
) else (
    cmake .. ^
        -DCMAKE_BUILD_TYPE=Release ^
        -DVULKAN_SDK=%VULKAN_SDK% ^
        -DBUILD_TEST=%BUILD_TEST% ^
        -DBUILD_SHARED_LIB=%BUILD_SHARED% ^
        -DEMBED_SPIRV=ON ^
        -DCMAKE_INSTALL_PREFIX="%INSTALL_DIR%"
)

if errorlevel 1 (
    echo Configuration failed!
    echo.
    echo If you see compiler errors, try installing MinGW-w64:
    echo   winget install --id=MartinFriis.Mingw -e
    echo Or download from: https://www.mingw-w64.org/
    exit /b 1
)

REM Build
echo.
echo Building VulkanSolver...
if defined GENERATOR (
    if "%GENERATOR%"=="Ninja" (
        cmake --build . --parallel
    ) else if "%GENERATOR%"=="MinGW Makefiles" (
        cmake --build . --parallel
    ) else (
        cmake --build . --config Release --parallel
    )
) else (
    cmake --build . --parallel
)

if errorlevel 1 (
    echo Build failed!
    echo.
    echo Troubleshooting:
    echo   1. Check that Vulkan SDK is installed and VULKAN_SDK is set correctly
    echo   2. For MinGW: ensure mingw32-make is in PATH
    echo   3. For Visual Studio: ensure MSVC is installed
    echo   4. Try running: cmake --build . --config Release --verbose
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Build completed successfully!
echo ============================================================
echo.
echo Build artifacts:
if exist "bin\test\testVulkanSolver.exe" (
    echo   bin\test\testVulkanSolver.exe
)
if exist "lib\vulkanSolverCore.lib" (
    echo   lib\vulkanSolverCore.lib
)
if exist "lib\vulkanSolver.dll" (
    echo   lib\vulkanSolver.dll
)
echo.
echo To run tests:
echo   cd "%BUILD_DIR%"
echo   bin\test\Release\testVulkanSolver.exe
echo.
echo To install:
echo   cmake --install . --prefix "%INSTALL_DIR%"

endlocal
