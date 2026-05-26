# VulkanPCG Windows 安装与使用指南

## 系统要求

- Windows 10/11 (64-bit)
- OpenFOAM v2512 for Windows (MSYS2/MinGW 或 WSL)
- Vulkan SDK 1.2 或更高版本
- CMake 3.18+
- MinGW-w64 或 MSVC 编译器

## 安装步骤

### 1. 安装 Vulkan SDK

1. 下载 Vulkan SDK 从 https://vulkan.lunarg.com/
2. 运行安装程序，选择默认安装路径 `C:\VulkanSDK\`
3. 安装完成后，设置环境变量：
   ```batch
   setx VULKAN_SDK "C:\VulkanSDK\1.3.290.0"
   setx PATH "%VULKAN_SDK%\Bin;%PATH%"
   ```

### 2. 准备 OpenFOAM 环境

确保 OpenFOAM 环境已正确设置：

```batch
:: 如果使用 MSYS2/MinGW 版本的 OpenFOAM
call C:\OpenFOAM\OpenFOAM-v2512\etc\batchrc.bat

:: 验证环境
echo %FOAM_DIR%
echo %FOAM_USER_LIBBIN%
```

### 3. 构建和部署

使用提供的部署脚本自动完成构建和安装：

```batch
cd C:\Users\hp\Desktop\OpenFOAM-v2512\src\vulkanSolver

:: 运行部署脚本
deploy_windows.bat
```

脚本会自动完成：
1. 检测 Vulkan SDK
2. 使用 CMake 配置项目
3. 编译 vulkanSolverLdu DLL
4. 运行功能测试
5. 安装 DLL 到 `%FOAM_USER_LIBBIN%`
6. 复制 SPIR-V 着色器文件
7. 创建配置文件

### 4. 手动构建（可选）

如果自动部署失败，可以手动构建：

```batch
:: 创建构建目录
mkdir build_windows && cd build_windows

:: 配置
cmake .. -G "MinGW Makefiles" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DVulkan_ROOT="%VULKAN_SDK%" ^
    -DFOAM_DIR="%FOAM_DIR%" ^
    -DFOAM_USER_LIBBIN="%FOAM_USER_LIBBIN%" ^
    -DBUILD_SHARED_LIB=ON

:: 构建
cmake --build . --config Release --target vulkanSolverLdu -j4

:: 安装
copy libvulkanSolverLdu.dll "%FOAM_USER_LIBBIN%\" ^
    || copy vulkanSolverLdu.dll "%FOAM_USER_LIBBIN%\"
```

## 使用 VulkanPCG 求解器

### 在 fvSolution 中配置

编辑算例的 `system/fvSolution` 文件：

```foam
solvers
{
    p
    {
        solver          VulkanPCG;
        preconditioner  diagonal;
        tolerance       1e-07;
        relTol          0;
        maxIter         1000;
    }

    U
    {
        solver          VulkanPBiCG;
        preconditioner  diagonal;
        tolerance       1e-06;
        relTol          0.1;
        maxIter         500;
    }
}
```

### 环境变量

| 变量 | 说明 | 默认值 |
|-----|------|--------|
| `FOAM_VULKAN_VERBOSE` | 启用详细日志输出 | `0` |
| `FOAM_VULKAN_PHASE5` | 启用 GPU 矩阵装配 | `0` |
| `FOAM_DISABLE_VULKAN` | 禁用 Vulkan（使用 CPU） | 未设置 |
| `VULKAN_SHADER_PATH` | SPIR-V 着色器搜索路径 | 自动检测 |

### 运行算例

```batch
:: 设置环境
call C:\OpenFOAM\OpenFOAM-v2512\etc\batchrc.bat

:: 启用详细日志（可选）
set FOAM_VULKAN_VERBOSE=1

:: 运行算例
cd your_case_directory
simpleFoam
```

## 故障排除

### 问题 1: "Failed to initialize Vulkan context"

**原因**: Vulkan 运行时未找到

**解决方案**:
1. 确认已安装 Vulkan SDK
2. 检查 `vulkan-1.dll` 是否在系统路径中：
   ```batch
   where vulkan-1.dll
   ```
3. 手动添加 Vulkan SDK bin 目录到 PATH：
   ```batch
   set PATH=%VULKAN_SDK%\Bin;%PATH%
   ```

### 问题 2: "Failed to load shader"

**原因**: SPIR-V 着色器文件未找到

**解决方案**:
1. 检查着色器文件是否正确安装：
   ```batch
   dir "%FOAM_USER_LIBBIN%\vulkanSolver_shaders\*.spv"
   ```
2. 手动设置着色器路径：
   ```batch
   set VULKAN_SHADER_PATH=C:\path\to\shaders
   ```

### 问题 3: "DLL load failed"

**原因**: 缺少依赖 DLL

**解决方案**:
1. 使用 Dependency Walker 检查依赖：
   ```batch
   "C:\Program Files (x86)\Dependencies\DependenciesGui.exe" %FOAM_USER_LIBBIN%\libvulkanSolverLdu.dll
   ```
2. 确保以下 DLL 在 PATH 中：
   - `vulkan-1.dll` (Vulkan Runtime)
   - OpenFOAM 库 (`libOpenFOAM.dll` 等)
   - MinGW 运行时 (`libgcc_s_seh-1.dll`, `libstdc++-6.dll`)

### 问题 4: 求解结果不正确

**原因**: GPU 计算精度问题或着色器错误

**解决方案**:
1. 启用验证层：
   ```batch
   set VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
   ```
2. 对比 CPU 结果：
   ```batch
   set FOAM_DISABLE_VULKAN=1
   simpleFoam > cpu_log.txt
   
   set FOAM_DISABLE_VULKAN=
   simpleFoam > gpu_log.txt
   
   fc cpu_log.txt gpu_log.txt
   ```

### 问题 5: 性能不如预期

**优化建议**:
1. 确保使用 Release 模式构建
2. 启用 Phase 5 GPU 装配：
   ```batch
   set FOAM_VULKAN_PHASE5=1
   ```
3. 检查 GPU 利用率：
   ```batch
   %VULKAN_SDK%\Bin\vulkaninfo.exe | findstr "deviceName"
   ```

## 验证安装

运行测试套件验证安装：

```batch
cd C:\Users\hp\Desktop\OpenFOAM-v2512\src\vulkanSolver\build_windows

:: 运行所有测试
ctest -C Release --output-on-failure

:: 或运行特定测试
testBLAS_mini.exe
testPrecond_mini.exe
testRunner.exe --list
testRunner.exe --run BLAS_Level1
```

## 卸载

删除以下文件：

```batch
del "%FOAM_USER_LIBBIN%\libvulkanSolverLdu.dll"
del "%FOAM_USER_LIBBIN%\vulkanSolver.cfg"
rmdir /s /q "%FOAM_USER_LIBBIN%\vulkanSolver_shaders"
```

## 技术支持

遇到问题请检查：
1. OpenFOAM 版本兼容性 (v2512)
2. Vulkan SDK 版本 (推荐 1.3.x)
3. GPU 驱动是否支持 Vulkan Compute
4. 查看详细日志：`set FOAM_VULKAN_VERBOSE=1`
