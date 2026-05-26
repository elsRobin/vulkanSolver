# VulkanSolver

GPU-accelerated sparse linear solvers using Vulkan Compute Shaders.

Provides Conjugate Gradient (PCG) and PBiCGStab solvers with multiple GPU preconditioners
(diagonal, block-Jacobi, incomplete LU), BLAS operations, and sparse matrix assembly — all
running on Vulkan compute pipelines. No OpenFOAM dependency.

## Features

- **PCG**: Preconditioned Conjugate Gradient for SPD matrices
- **PBiCGStab**: Preconditioned BiCGStab for general non-symmetric matrices
- **Preconditioners**: Diagonal (Jacobi), Block-Jacobi, Incomplete LU (ILU(0))
- **BLAS**: axpy, dot, scale, copy, elementwise multiply — GPU-accelerated
- **Field Ops**: Gradient computation, interpolation, velocity correction
- **Matrix Assembly**: Cell-centred and face-flux assembly for 7-point stencils (CFD)
- **Halo Exchange**: GPU-side MPI halo packing/unpacking for multi-GPU
- **CSR Matrix**: Generic CSR sparse matrix with CPU SpMV reference implementation
- **CPU Solvers**: BiCGStab and CG CPU implementations for validation

## Requirements

- **Vulkan SDK** 1.3+ ([LunarG Vulkan SDK](https://vulkan.lunarg.com/))
- **C++17** compiler (MSVC 2022, GCC 8+, Clang 10+)
- **CMake** 3.18+

## Quick Start

### Build

```bash
# Windows (Visual Studio)
mkdir build && cd build
cmake .. -DVulkan_ROOT="C:/VulkanSDK/1.3.xxx"
cmake --build . --config Release

# Windows (MSVC Developer Command Prompt)
mkdir build && cd build
cmake .. -G "Visual Studio 17 2022" -DVulkan_ROOT="E:/VulkanSDK/1.4.341.1"
cmake --build . --config Release

# Linux
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
```

Or use the convenience scripts:

```bash
# Windows
scripts\build.bat --msvc

# Linux
bash scripts/build.sh
```

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_TEST` | ON | Build test executables |
| `BUILD_BENCHMARK` | ON | Build benchmark executables |
| `BUILD_SHARED_LIB` | OFF | Build as shared library (.dll/.so) |

### Run Tests

```bash
# Run all tests
bash scripts/run_tests.sh

# Or individual
./build/test_spmv_standalone
./build/test_pbicg_kernel
```

## Project Structure

```
vulkanSolver/
├── src/               # Core library
│   ├── vulkan_solver.hpp/.cpp      # Top-level solver orchestration
│   ├── vulkan_pcg.hpp/.cpp         # GPU PCG solver
│   ├── vulkan_pbicg.hpp/.cpp       # GPU PBiCGStab solver
│   ├── vulkan_preconditioner.hpp/.cpp  # GPU preconditioners
│   ├── vulkan_blas.hpp/.cpp        # GPU BLAS operations
│   ├── vulkan_field_ops.hpp/.cpp   # GPU field operations
│   ├── vulkan_assembler.hpp/.cpp   # GPU matrix assembly
│   ├── vulkan_mesh_topology.hpp/.cpp  # Mesh → CSR conversion
│   ├── vulkan_halo.hpp/.cpp        # Multi-GPU halo exchange
│   ├── vulkan_config.hpp/.cpp      # Configuration
│   ├── vulkan_standalone.hpp/.cpp  # Standalone type stubs
│   ├── vk_utils.hpp               # Vulkan utility wrappers
│   ├── csr_matrix.hpp             # Generic CSR matrix + CPU SpMV
│   ├── cpu_solver.hpp             # CPU BiCGStab/CG solvers
│   └── gpu_solver.hpp             # GPU PBiCGStab (header-only)
│
├── shaders/           # GLSL compute shaders (.comp source + .spv binaries)
├── test/              # Test programs
├── benchmark/         # Benchmark programs
├── scripts/           # Build and test scripts
└── docs/              # Documentation
```

## Architecture

The solver uses a **multi-dispatch** approach: each algorithmic step (SpMV, dot product,
axpy, etc.) is a separate `vkCmdDispatch`. This avoids the single-dispatch cross-workgroup
`barrier()` limitation in GLSL.

CPU-side reference implementations (in `csr_matrix.hpp` and `cpu_solver.hpp`) enable
direct validation of GPU results.

## License

MIT License — see [LICENSE](LICENSE) file for details.
