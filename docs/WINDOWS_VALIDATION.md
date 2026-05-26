# VulkanPCG Windows集成验证指南

## 📋 验证清单

使用此清单验证Windows集成是否成功。

---

## ✅ 1. 环境准备验证

### 1.1 检查OpenFOAM环境
```batch
:: 加载OpenFOAM环境
call C:\OpenFOAM\OpenFOAM-v2512\etc\batchrc.bat

:: 验证环境变量
echo FOAM_DIR=%FOAM_DIR%
echo FOAM_USER_LIBBIN=%FOAM_USER_LIBBIN%
echo WM_PROJECT_DIR=%WM_PROJECT_DIR%

:: 验证OpenFOAM命令可用
blockMesh -help
simpleFoam -help
```

**预期结果**:
- 所有环境变量都已设置
- OpenFOAM命令可以执行

### 1.2 检查Vulkan SDK
```batch
:: 检查Vulkan SDK环境变量
echo VULKAN_SDK=%VULKAN_SDK%

:: 如果未设置，手动设置（根据实测路径调整）
set VULKAN_SDK=C:\VulkanSDK\1.3.290.0
set PATH=%VULKAN_SDK%\Bin;%PATH%

:: 验证vulkaninfo
vulkaninfo --summary
```

**预期结果**:
```
Vulkan Instance Version: 1.3.290
GPU0: XXX (discrete)
  Vulkan API: 1.3.XXX
  Driver: XXX
```

### 1.3 检查构建工具
```batch
:: 检查CMake
cmake --version
:: 预期: cmake version 3.18+

:: 检查MinGW
gcc --version
:: 预期: gcc (MinGW) XX.X.X

:: 或检查MSVC
cl
:: 预期: Microsoft (R) C/C++ Optimizing Compiler
```

---

## ✅ 2. 构建验证

### 2.1 运行自动部署脚本
```batch
cd C:\Users\hp\Desktop\OpenFOAM-v2512\src\vulkanSolver
deploy_windows.bat
```

**预期输出**:
```
============================================
  VulkanPCG Windows Deployment Script
============================================

[INFO] OpenFOAM directory: C:\OpenFOAM\...
[INFO] User library directory: C:\Users\hp\AppData\...
[INFO] Found Vulkan SDK: C:\VulkanSDK\1.3.290.0
[INFO] CMake found

============================================
[1/5] Configuring with CMake...
============================================
-- Vulkan SDK: C:/VulkanSDK/1.3.290.0
-- Vulkan Include: C:/VulkanSDK/1.3.290.0/Include
-- Vulkan Library: C:/VulkanSDK/1.3.290.0/Lib/vulkan-1.lib
-- vulkanSolverCore will be built (OpenFOAM found)
-- vulkanSolverLdu will be built (OpenFOAM LDU plugin)
-- Windows-specific integration enabled
-- Configuring done
-- Generating done

============================================
[2/5] Building vulkanSolver library...
============================================
[ 50%] Building CXX object CMakeFiles/...
[100%] Linking CXX shared library libvulkanSolverLdu.dll
[100%] Built target vulkanSolverLdu

============================================
[3/5] Running tests...
============================================
Running testILU_mini...
[INFO] testILU_mini PASSED

Running testBlockDiag_mini...
[INFO] testBlockDiag_mini PASSED

============================================
[4/5] Installing to OpenFOAM...
============================================
[INFO] Installed libvulkanSolverLdu.dll to C:\Users\...
[INFO] Installed pcg_kernel.spv
[INFO] Installed spmv_csr.spv
...

============================================
[5/5] Creating configuration file...
============================================
[INFO] Created configuration: C:\Users\...\vulkanSolver.cfg

============================================
  Deployment Complete!
============================================
```

### 2.2 验证构建产物
```batch
:: 检查DLL是否已安装
dir "%FOAM_USER_LIBBIN%\libvulkanSolverLdu.dll"
:: 预期: 存在此文件

:: 检查SPIR-V着色器是否已安装
dir "%FOAM_USER_LIBBIN%\vulkanSolver_shaders\*.spv"
:: 预期: 至少包含 pcg_kernel.spv, spmv_csr.spv 等

:: 检查配置文件
type "%FOAM_USER_LIBBIN%\vulkanSolver.cfg"
:: 预期: 包含配置项
```

---

## ✅ 3. 功能测试验证

### 3.1 运行独立测试程序
```batch
cd C:\Users\hp\Desktop\OpenFOAM-v2512\src\vulkanSolver\build_windows

:: 测试1: BLAS基础运算
testILU_mini.exe
:: 预期: "testILU_mini PASSED"

:: 测试2: 预条件器
testBlockDiag_mini.exe
:: 预期: "testBlockDiag_mini PASSED"

:: 测试3: 统一测试套件
testRunner.exe --list
:: 预期: 列出所有测试用例

testRunner.exe --run BLAS_Level1
:: 预期: "BLAS_Level1: PASSED"

testRunner.exe --run SpMV_CSR
:: 预期: "SpMV_CSR: PASSED"

testRunner.exe --run Preconditioner
:: 预期: "Preconditioner: PASSED"
```

### 3.2 使用CTest运行所有测试
```batch
cd C:\Users\hp\Desktop\OpenFOAM-v2512\src\vulkanSolver\build_windows
ctest -C Release --output-on-failure
```

**预期结果**:
```
Test project C:/.../build_windows
    Start 1: VulkanPCG_BLAS
1/7 Test #1: VulkanPCG_BLAS ................   Passed    X.XX sec
    Start 2: VulkanPCG_SpMV
2/7 Test #2: VulkanPCG_SpMV ...............   Passed    X.XX sec
...
100% tests passed, 0 tests failed out of 7
```

---

## ✅ 4. OpenFOAM集成验证

### 4.1 准备测试算例
```batch
:: 复制cavity算例
cp -r %FOAM_TUTORIALS%\incompressible\icoFoam\cavity\cavity .
cd cavity

:: 修改system/fvSolution，使用VulkanPCG
notepad system/fvSolution
```

**fvSolution内容**:
```foam
solvers
{
    p
    {
        solver          VulkanPCG;
        preconditioner  diagonal;
        tolerance       1e-06;
        relTol          0.1;
        maxIter         1000;
    }

    U
    {
        solver          VulkanPBiCG;
        preconditioner  diagonal;
        tolerance       1e-05;
        relTol          0.1;
        maxIter         500;
    }
}
```

### 4.2 运行算例（启用详细日志）
```batch
:: 设置环境变量
set FOAM_VULKAN_VERBOSE=1
set FOAM_VULKAN_PHASE5=0

:: 运行网格生成
blockMesh

:: 运行求解器
icoFoam
```

**预期输出**:
```
=== VulkanPCG: Initializing...
[VulkanSolver] Using GPU: NVIDIA GeForce RTX 3060
[VulkanSolver] Allocated 256 MB GPU memory
[VulkanSolver] Loaded shader: pcg_kernel.spv
[VulkanSolver] Starting PCG solver (maxIter=1000, tol=1e-06)
Iter  GPU Resid.    RelResid.    CPU Resid.    Speedup
0     X.XXXXXX     X.XXXXXX     X.XXXXXX     X.Xx
1     X.XXXXXX     X.XXXXXX     X.XXXXXX     X.Xx
...
50    X.XXXXXX     X.XXXXXX     X.XXXXXX     X.Xx

=== VulkanPCG: Converged in 50 iterations
=== VulkanPCG: Total time: 0.XX sec (GPU) vs 0.XX sec (CPU theoretical)
=== VulkanPCG: Speedup: X.Xx
```

### 4.3 验证结果正确性
```batch
:: 禁用Vulkan，使用CPU求解器
set FOAM_DISABLE_VULKAN=1
icoFoam > cpu_log.txt

:: 启用Vulkan，使用GPU求解器
set FOAM_DISABLE_VULKAN=
icoFoam > gpu_log.txt

:: 比较结果
fc cpu_log.txt gpu_log.txt
```

**预期**: 残差收敛历史应该非常接近（误差 < 1e-6）

---

## ✅ 5. 性能基准测试

### 5.1 运行基准测试套件
```batch
cd C:\Users\hp\Desktop\OpenFOAM-v2512\src\vulkanSolver\build_windows
benchmarkRunner.exe --runs 5
```

**预期输出**:
```
===========================================
  VulkanPCG Performance Benchmark
===========================================

Test 1: SpMV (CSR, n=10000, nnz=69000)
  CPU time:   0.001234 sec
  GPU time:   0.000456 sec
  Speedup:    2.70x

Test 2: PCG Solver (n=10000, nnz=69000)
  CPU time:   0.012345 sec
  GPU time:   0.004567 sec
  Speedup:    2.70x

Test 3: Preconditioner (Block-Diag, n=10000)
  CPU time:   0.000987 sec
  GPU time:   0.000123 sec
  Speedup:    8.02x

===========================================
  Average Speedup: 4.47x
===========================================
```

### 5.2 在实际算例中测试性能
```batch
:: 使用较大的算例（如pitzDaily）
cp -r %FOAM_TUTORIALS%\incompressible\simpleFoam\pitzDaily .
cd pitzDaily

:: 设置较大网格
blockMesh -dict system/blockMeshDict.coarse  # 例如 50x20x1

:: 运行并计时
set FOAM_VULKAN_VERBOSE=1
simpleFoam > gpu_perf_log.txt
```

查看日志中的时间统计：
```
ExecutionTime = 10.23 s  ClockTime = 12 s
GPU Acceleration: Enabled (VulkanPCG)
  - SpMV time: 0.34 s (45% faster than CPU)
  - Preconditioner time: 0.12 s (60% faster than CPU)
```

---

## ❌ 常见失败场景与诊断

### 失败1: "Vulkan SDK not found"
**诊断**:
```batch
dir C:\VulkanSDK\
echo %VULKAN_SDK%
where vulkaninfo
```

**解决**:
1. 安装Vulkan SDK: https://vulkan.lunarg.com/
2. 设置环境变量: `setx VULKAN_SDK "C:\VulkanSDK\1.3.290.0"`

---

### 失败2: "FOAM_DIR not set"
**诊断**:
```batch
echo %FOAM_DIR%
call C:\OpenFOAM\OpenFOAM-v2512\etc\batchrc.bat
echo %FOAM_DIR%
```

**解决**:
1. 确保已安装OpenFOAM for Windows
2. 运行OpenFOAM环境脚本

---

### 失败3: "Failed to load shader"
**诊断**:
```batch
dir "%FOAM_USER_LIBBIN%\vulkanSolver_shaders\*.spv"
set VULKAN_SHADER_PATH=C:\path\to\shaders
```

**解决**:
1. 手动复制着色器文件
2. 设置`VULKAN_SHADER_PATH`环境变量

---

### 失败4: "DLL load failed"
**诊断**:
```batch
:: 检查依赖
dumpbin /dependents "%FOAM_USER_LIBBIN%\libvulkanSolverLdu.dll"

:: 检查是否在PATH中
where libOpenFOAM.dll
where vulkan-1.dll
```

**解决**:
1. 确保OpenFOAM的bin目录在PATH中
2. 确保Vulkan Runtime已安装

---

### 失败5: 求解结果不正确
**诊断**:
```batch
:: 启用验证层
set VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation

:: 比较CPU和GPU结果
set FOAM_DISABLE_VULKAN=1
simpleFoam > cpu.txt

set FOAM_DISABLE_VULKAN=
simpleFoam > gpu.txt

diff cpu.txt gpu.txt
```

**解决**:
1. 检查着色器是否正确编译（重新运行CMake）
2. 检查GPU内存分配是否足够
3. 在GitHub上报告issue

---

## ✅ 6. 验证清单总结

在完成所有验证步骤后，您应该能够检查：

- [ ] OpenFOAM环境正确加载
- [ ] Vulkan SDK已安装且vulkaninfo可运行
- [ ] CMake和编译器（MinGW或MSVC）可用
- [ ] `deploy_windows.bat`成功运行
- [ ] `libvulkanSolverLdu.dll`已安装到`%FOAM_USER_LIBBIN%`
- [ ] SPIR-V着色器已安装到`%FOAM_USER_LIBBIN%\vulkanSolver_shaders\`
- [ ] 独立测试程序（testILU_mini等）全部通过
- [ ] CTest所有测试通过
- [ ] 在实际OpenFOAM算例中成功使用VulkanPCG/VulkanPBiCG求解器
- [ ] GPU加速生效（查看日志中的"Speedup"）
- [ ] 计算结果与CPU版本一致（误差 < 1e-6）

---

## 📞 技术支持

如果遇到问题，请收集以下信息：

1. **系统信息**:
   ```batch
   systeminfo | findstr /B /C:"OS Name" /C:"OS Version"
   wmic path win32_VideoController get name
   ```

2. **Vulkan信息**:
   ```batch
   vulkaninfo --summary > vulkan_info.txt
   ```

3. **OpenFOAM信息**:
   ```batch
   foamVersion > openfoam_info.txt
   ```

4. **构建日志**:
   ```batch
   deploy_windows.bat > build_log.txt 2>&1
   ```

5. **运行时日志**:
   ```batch
   set FOAM_VULKAN_VERBOSE=1
   simpleFoam > runtime_log.txt 2>&1
   ```

然后打开GitHub Issue或联系开发者。

---

**文档版本**: 1.0  
**最后更新**: 2026-05-08  
**适用于**: VulkanPCG v1.0.0, OpenFOAM v2512, Windows 10/11
