# VulkanSolver CMake Build System

CMake 构建系统作为 OpenFOAM 原生 `wmake` 的替代方案，支持跨平台构建。

## 目录结构

```
vulkanSolver/
├── CMakeLists.txt          # 主 CMake 配置文件
├── CMakeLists.wrapper.txt  # 从 vulkanSolver 目录构建的入口
├── build.sh                # Linux/macOS 构建脚本
├── build.bat               # Windows 构建脚本
└── VulkanSolverConfig.cmake.in  # find_package 配置
```

## 快速开始

### Windows (Visual Studio)

```powershell
cd src/vulkanSolver
.\build.bat --test
```

或手动构建：

```powershell
mkdir build
cd build
cmake .. -G "Visual Studio 17 2022" -DVULKAN_SDK=C:\VulkanSDK\1.3.x.x
cmake --build . --config Release
```

### Linux

```bash
cd src/vulkanSolver
chmod +x build.sh
./build.sh --test
```

### macOS

```bash
cd src/vulkanSolver
chmod +x build.sh
./build.sh --test
```

## 构建选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `VULKAN_SDK` | 环境变量 | Vulkan SDK 路径 |
| `BUILD_TEST` | ON | 构建测试可执行文件 |
| `BUILD_SHARED_LIB` | OFF | 构建共享库 (.dll/.so/.dylib) |
| `EMBED_SPIRV` | ON | 使用 xxd 将 SPIR-V 嵌入代码 |
| `FOAM_DIR` | 空 | OpenFOAM 安装路径（可选） |

## 示例

### 仅构建库

```bash
cd src/vulkanSolver
mkdir build && cd build
cmake .. -DBUILD_TEST=OFF
cmake --build .
```

### 使用 Ninja 构建器

```bash
cmake .. -G Ninja -DBUILD_TEST=ON
cmake --build .
```

### 连接到已有的 OpenFOAM

```bash
cmake .. -DFOAM_DIR=/opt/OpenFOAM-v2512 -DBUILD_TEST=ON
```

## 输出

构建完成后：

```
build/
├── lib/
│   ├── libvulkanSolverCore.a   # 静态库
│   └── libvulkanSolver.so      # 共享库（如果启用）
├── bin/
│   └── test/
│       └── testVulkanSolver    # 测试程序
└── shaders/
    └── spmv_planB.spv          # 编译后的 SPIR-V
```

## 依赖

### 必须

- CMake >= 3.18
- Vulkan SDK (LunarG) 或系统 Vulkan 头文件
- C++17 编译器 (MSVC, GCC, Clang)
- SPIR-V 编译器（二选一）：
  - `glslangValidator`（Vulkan SDK 自带）
  - `dxc`（LLVM/Clang SPIR-V 后端）

### 可选

- OpenFOAM（用于集成测试）
- xxd（用于 SPIR-V 嵌入）
- Ninja（更快的构建）

## 安装

```bash
cmake --install . --prefix /usr/local
```

安装后可通过 `find_package(VulkanSolver)` 使用：

```cmake
find_package(VulkanSolver REQUIRED)
target_link_libraries(your_target PRIVATE VulkanSolver::vulkanSolverCore)
```

## 故障排除

### "Vulkan SDK not found"

设置 `VULKAN_SDK` 环境变量：

```bash
# Linux
export VULKAN_SDK=/opt/VulkanSDK/1.3.x.x

# Windows
set VULKAN_SDK=C:\VulkanSDK\1.3.x.x
```

### "glslangvalidator not found"

安装 glslang：

```bash
# Ubuntu/Debian
sudo apt install glslang-tools

# Fedora
sudo dnf install glslang

# Arch
sudo pacman -S glslang

# macOS
brew install glslang
```

### 着色器编译失败

检查 Vulkan SDK 版本：

```bash
vulkaninfo | grep "Vulkan Version"
```

确保版本 >= 1.2。

## 与 wmake 对比

| 特性 | wmake | CMake |
|------|-------|-------|
| OpenFOAM 集成 | 原生 | 可选 |
| IDE 支持 | 无 | Visual Studio, CLion, VSCode |
| 跨平台 | 仅 Linux | Windows/Linux/macOS |
| 依赖解析 | 手动 | 自动 |
| 安装支持 | `make install` | 完整 CMake install |
