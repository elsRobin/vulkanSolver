# vulkanSolver MPI 问题详细分析与解决方案

## 一、MPI 架构概览

vulkanSolver 的 MPI 通信分为两条独立路径：

| 路径 | 功能 | 文件 | 用途 |
|------|------|------|------|
| **路径 1: 全局归约** | GPU localDot → MPI_Allreduce | `vulkanMPI.H/C` | 求解器收敛性判据 |
| **路径 2: Halo 交换** | GPU field → pack → MPI_Isend/Irecv → unpack | `vulkanHalo.H/C` | 边界 ghost cell 同步 |

---

## 二、7 个已识别问题（按严重性排序）

### P0-1 (GREEN): 全局归约回调 — 完整可用 ✅

**状态**: `vulkanGSumProdCallback` 在 `vulkanSolverLdu.C` 的 4 条求解路径中均已连接。

**代码位置**:
- `vulkanSolverLdu.C:235-239` (PCG GPU-assembly)
- `vulkanSolverLdu.C:326-330` (PCG CSR)
- `vulkanSolverLdu.C:510-514` (PBiCG GPU-assembly)
- `vulkanSolverLdu.C:601-605` (PBiCG CSR)

```cpp
if (Pstream::parRun())
{
    pcg.setMPIComm(0);
    pcg.setGSumProdScalarCallback(vulkanGSumProdCallback);
}
```

**回调桥接**: `vulkanSolverLdu.C:722-727`
```cpp
float vulkanGSumProdCallback(float localDot, int /*comm*/)
{
    return VulkanMPI::gSumProd(localDot, 0);
}
```

**结论**: 框架正确，MPI_Allreduce 路径在代码逻辑上已完整连接。

---

### P0-2 (GREEN): 边界 Patch 提取 — 完整可用 ✅

**状态**: `extractBoundaryPatches()` 正确识别 `processorPolyPatch` 并提取 `neighbProcNo()`。

**代码位置**: `vulkanSolverLdu.C:732-811`

```cpp
if (isA<processorPolyPatch>(patch))
{
    const processorPolyPatch& procPatch =
        refCast<const processorPolyPatch>(patch);
    desc.neighborRank = procPatch.neighbProcNo();
}
```

**初始化**: `vulkanSolverLdu.C:814-845` — `initializePhase5()` 创建 `VulkanHalo` 实例。

**结论**: CPU 侧的 patch 描述提取逻辑完整正确。

---

### P1 (AMBER): 宏守卫不匹配 — HAVE_MPI vs FOAM_USING_MPI

**问题描述**:
- `vulkanMPI.H/C` 使用 `#ifdef HAVE_MPI` 守卫所有 MPI 调用
- `vulkanHalo.H/C` 使用 `#ifdef FOAM_USING_MPI` 守卫所有 MPI 调用
- CMakeLists.txt 仅定义 `FOAM_USING_MPI`
- **结果**: `vulkanMPI.C` 中所有 MPI 函数体（`gSum`, `gMax`, `gMin`, `isParallel` 等）全部编译为 serial no-op 路径

**代码证据**:

`vulkanMPI.H:46-48`:
```cpp
#ifdef HAVE_MPI    // <-- CMake 从不定义此宏
    #include <mpi.h>
#endif
```

`vulkanHalo.H:46-49`:
```cpp
#ifdef FOAM_USING_MPI    // <-- CMake 定义此宏
#include <mpi.h>
#else
typedef int MPI_Comm;     // 兜底
#endif
```

`CMakeLists.txt:471-474`:
```cpp
if(MPI_CXX_FOUND)
    target_compile_definitions(vulkanSolver PRIVATE "FOAM_USING_MPI")
    # 没有 "HAVE_MPI"
endif()
```

**影响**:
- `VulkanMPI::isParallel()` 永远返回 `false`（即使 MPI 已初始化）
- `VulkanMPI::gSumProd()` 永远是 no-op（返回 localDot 不变）
- `VulkanHalo::beginBoundary()` 在 `if (!VulkanMPI::isParallel()) return true;` 处直接返回
- **即使 MPI 库正确链接，所有 MPI 通信都不会发生**

**解决方案**:

方案 A（推荐）— 统一宏名：
```cmake
# CMakeLists.txt 添加:
if(MPI_CXX_FOUND)
    target_compile_definitions(vulkanSolver PRIVATE "FOAM_USING_MPI" "HAVE_MPI")
endif()
```

方案 B — 修改 vulkanMPI.H/C 使用 FOAM_USING_MPI：
```cpp
// vulkanMPI.H: 将所有 HAVE_MPI 替换为 FOAM_USING_MPI
#ifdef FOAM_USING_MPI
    #include <mpi.h>
#endif
```

**推荐方案 A**，因为两个宏语义不同：
- `HAVE_MPI`: MPI 运行时可用（vulkanMPI 内部使用）
- `FOAM_USING_MPI`: OpenFOAM 集成模式下 MPI 可用（vulkanHalo 使用）

---

### P2 (RED): 迭代循环中未调用 syncBoundary()

**问题描述**:
`VulkanHalo` 在 `initializePhase5()` 中被创建并初始化，但在求解器迭代循环中，`syncBoundary()` / `beginBoundary()` / `endBoundary()` **从未被调用**。

**代码证据**:

`vulkanSolverLdu.C:814-845` — Halo 被创建：
```cpp
g_vkHalo = new VulkanHalo(*g_vkCtx);
g_vkHalo->initialize(patches, nCells, nInteriorCells);
```

但 `VulkanPCG::solve()` 和 `VulkanPBiCG::solve()` 的迭代循环中：
```cpp
// vulkanPCG.C:780+ — 多次 dispatch 的 solve() 循环
// Step 1: w = A * psi      ← 需要 halo 数据！
// Step 2: r = source - w
// Step 3: z = M^-1 * r
// Step 4: ... (无 halo 同步)
// 每次迭代都没有 syncBoundary(fieldBuf, ...)
```

**影响**:
- 并行求解时 ghost cell 值永远不更新
- SpMV 中涉及 ghost cell 的矩阵行使用错误值
- 求解结果**完全错误**（可能不收敛或收敛到错误解）

**解决方案**:

在 `vulkanPCG.C` 的 `solve()` 多分发路径中插入 halo 同步：

```cpp
// 在每次 SpMV 之后、残差计算之前
VulkanPCG::Result VulkanPCG::solve(float* psi, const float* source, const float* diag, uint32_t nCells)
{
    // ... upload initial data ...

    for (uint32_t iter = 0; iter < config_.maxIterations; iter++)
    {
        // === Halo 同步 (新增) ===
        if (halo_ && halo_->isValid())
        {
            halo_->beginBoundary(bufPsi_, mpiComm_);
        }

        // Step 1: w = A * psi (SpMV)
        spmv_.uploadPsi(psi, nCells);
        spmv_.multiplyGpuDirect(nCells);

        // === Halo 完成 (新增) ===
        if (halo_ && halo_->isValid())
        {
            halo_->endBoundary(bufPsi_);
        }

        // Step 2: r = source - w (继续原有逻辑)
        blas_.copy(bufSource_, bufR_, nCells);
        blas_.axpy(bufW_, bufR_, -1.0f, nCells);

        // ... rest of iteration ...
    }
}
```

**需要修改的文件**:
- `vulkanPCG.H` — 添加 `VulkanHalo* halo_` 成员 + setter
- `vulkanPCG.C` — 在 `solve()` 迭代循环中插入同步
- `vulkanPBiCG.H/C` — 同上
- `vulkanSolverLdu.C` — 在 `initializePhase5()` 后将 halo 实例传给求解器

---

### P3 (RED): packHalo 使用 vkCmdCopyBuffer 而非 gather

**问题描述**:
`vulkanHalo.C:406-551` 的 `packHalo()` 使用 `vkCmdCopyBuffer` 从 `fieldBuf` 偏移 0 处拷贝连续数据到 staging buffer。这是 **bulk copy 而非 scatter/gather**，对于非结构网格完全错误。

**代码证据**:
`vulkanHalo.C:506-521`:
```cpp
if (!patch.interiorCellIds.empty() && patch.nFaces > 0)
{
    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    VkBufferCopy copy{};
    copy.srcOffset = 0;   // ← BUG: 应该读取 fieldBuf[interiorCellIds[i]]
    copy.dstOffset = 0;
    copy.size = stageSize;
    vkCmdCopyBuffer(cmd, fieldBuf, stageBuf, 1, &copy);
    ctx_.submitCommandBuffer(cmd);
}
```

**正确行为**: 应该读取 `fieldBuf[interiorCellIds[0]], fieldBuf[interiorCellIds[1]], ...` 并写入 `sendBuf[0], sendBuf[1], ...`

**当前行为**: 读取 `fieldBuf[0..nFaces-1]` 写入 `sendBuf[0..nFaces-1]`，忽略了 scatter 索引。

**解决方案**: 编写 GPU compute shader 进行 gather：

```glsl
// pack_halo.comp
#version 450
layout(local_size_x = 64) in;

layout(push_constant) uniform PushConst {
    uint nFaces;
    uint pad0; uint pad1; uint pad2;
} pc;

layout(set = 0, binding = 0) readonly buffer BufField { float field[]; };
layout(set = 0, binding = 1) buffer BufSend  { float send[]; };
layout(set = 0, binding = 2) readonly buffer BufIdx { uint interiorCellIds[]; };

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.nFaces) return;
    send[i] = field[interiorCellIds[i]];  // gather
}
```

**同时修改** `vulkanHalo.C`:
- 将 `interiorCellIds` 上传到 GPU `idxBuf`（已在 `PatchBuffers` 中预留）
- 用 `vkCmdDispatch(packPipeline_, ...)` 替换 `vkCmdCopyBuffer`
- 消除 staging buffer 分配（直接写入 HOST_CACHED sendBuf）

---

### P4 (RED): unpack_halo.comp 写入错误索引

**问题描述**:
`unpack_halo.comp:51` 写入 `field[localIdx] = val`，即 `field[0..nFaces-1] = recv[0..nFaces-1]`。

**代码证据**:
```glsl
// unpack_halo.comp:38-51
float val = recv[localIdx];
// NOTE: 注释说明需要 haloCellIdOfFace[localIdx] 间接寻址
// 但实际代码直接写入 localIdx
field[localIdx] = val;  // ← BUG
```

**正确行为**: `field[haloCellIdOfFace[localIdx]] = recv[localIdx]`

**对于非结构网格**: halo cell 的索引不等于 face 的局部编号。OpenFOAM 的 ghost cell 通常排列在 `nOwnCells .. nOwnCells + nGhostCells` 范围内，但这不是连续映射到 face 编号的。

**解决方案**: 添加 indirection buffer：

```glsl
// unpack_halo.comp (修正版)
#version 450
layout(local_size_x = 64) in;

layout(push_constant) uniform PushConst {
    uint nFaces;
    uint pad0; uint pad1; uint pad2;
} pc;

layout(set = 0, binding = 0) readonly buffer BufRecv { float recv[]; };
layout(set = 0, binding = 1) buffer BufField { float field[]; };
layout(set = 0, binding = 2) readonly buffer BufHaloCellIds { uint haloCellIds[]; };

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.nFaces) return;
    field[haloCellIds[i]] = recv[i];  // scatter
}
```

**同步修改 `vulkanHalo`**:
- `PatchDesc` 中新增 `haloCellIds` 向量（从 `processorPolyPatch` 的 `faceCells()` 获取）
- `PatchBuffers::idxBuf` 重用为 haloCellIds 上传缓冲区
- `unpackHalo()` 中更新 descriptor set bindings 从 2 个扩展到 3 个

---

### P5 (AMBER): MPI_FLOAT 与 WM_DP 精度不匹配

**问题描述**:
`vulkanMPI.C` 中所有 `MPI_Allreduce` 使用 `MPI_FLOAT`（32-bit float），但 CMakeLists.txt 定义了 `WM_DP`（double precision）。OpenFOAM 在 `WM_DP` 模式下 `scalar = double`。

**代码证据**:
`vulkanMPI.C:125`:
```cpp
MPI_Allreduce(&value, &result, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
```

**影响**:
- `gSumProdCallback` 接收 `float localDot`（GPU 输出为 float，已丢失精度）
- `MPI_Allreduce` 使用 `MPI_FLOAT` 不会进一步截断（输入已是 float）
- 但如果 OpenFOAM 侧需要 `double` 精度的残差比较，float→double 提升是安全的
- **实际风险较低**：GPU 路径全程 float，精度损失发生在 GPU→CPU readback 时

**解决方案**（长期）:
```cpp
#ifdef WM_DP
    MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#else
    MPI_Allreduce(&value, &result, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
#endif
```

---

## 三、额外发现

### 3.1 MPI_COMM_WORLD 硬编码

**位置**: `vulkanMPI.C:126, 144, 169, 187`

所有归约操作使用 `MPI_COMM_WORLD`，忽略 `comm` 参数：
```cpp
(void)comm;  // comm label not directly mapped; uses MPI_COMM_WORLD
```

**影响**: 不支持 sub-communicator（如 GAMG 多层次求解器中的 communicator 分组）。

**解决方案**: 在 OpenFOAM callback 模式下，通过 `Foam::UPstream::mpiComm(comm)` 获取真正的 MPI_Comm：
```cpp
float gSumProd(float localDot, int comm)
{
#ifdef FOAM_USING_MPI
    // 尝试使用 Foam communicator
    MPI_Comm actualComm = MPI_COMM_WORLD;
    if (comm > 0) {
        // 需要 Foam::UPstream::mpiComm() 翻译
        // 但 vulkanMPI 不依赖 OpenFOAM 头文件
        // 只能通过 callback 注入解决
    }
    ...
#endif
}
```

### 3.2 单核模式在并行下被禁用

**位置**: `vulkanPCG.C:775`, `vulkanPBiCG.C:798`

```cpp
if (config_.useSingleKernel && singleKernelReady_ && !isParallel())
{
    return solveSingleKernel(psi, source, diag, nCells);
}
```

并行运行时强制使用多分发路径（multi-dispatch），性能显著低于单核模式。这是因为 `pcg_kernel.comp` / `pbicg_kernel.comp` 中的 spin-wait 和 atomic 机制不适合 MPI 中断。

### 3.3 每次迭代创建 staging buffer

`packHalo()` 在每次调用时创建和销毁 staging buffer（`vkCreateBuffer` + `vkAllocateMemory` + `vkFreeMemory` + `vkDestroyBuffer`），这在性能上是不可接受的。应改为预分配复用。

### 3.4 buildPatchDescs() 内联函数不完整

`vulkanHalo.H:230-260` 的 `buildPatchDescs()` 只处理 internal faces 中 neighbour < 0 的情况，不处理 boundary patches。这只是一个 utility 函数，实际的 `extractBoundaryPatches()` 在 `vulkanSolverLdu.C` 中正确实现。

---

## 四、修复优先级与实施路线

### 阶段 1: 修复宏守卫（30分钟）

| 步骤 | 文件 | 修改 |
|------|------|------|
| 1.1 | `CMakeLists.txt` | 添加 `target_compile_definitions(vulkanSolver PRIVATE "HAVE_MPI")` |
| 1.2 | `Make/options` | 添加 `-DHAVE_MPI $(PLIBS)` |
| 1.3 | 验证 | 确认 `VulkanMPI::isParallel()` 在 MPI 运行时返回 true |

### 阶段 2: 修复 halo 数据搬运（2-3小时）

| 步骤 | 文件 | 修改 |
|------|------|------|
| 2.1 | 新建 `shaders/pack_halo.comp` | GPU gather shader: `send[i] = field[interiorCellIds[i]]` |
| 2.2 | 修改 `shaders/unpack_halo.comp` | 添加 binding 2 (haloCellIds): `field[haloCellIds[i]] = recv[i]` |
| 2.3 | 修改 `vulkanHalo.C` | packHalo: dispatch pack shader 替代 vkCmdCopyBuffer |
| 2.4 | 修改 `vulkanHalo.C` | unpackHalo: 3 bindings 替代 2 bindings |
| 2.5 | 修改 `vulkanHalo.H` | PatchDesc 新增 `haloCellIds` |
| 2.6 | 修改 `vulkanSolverLdu.C` | extractBoundaryPatches: 提取 ghost cell IDs |
| 2.7 | 修改 `vulkanHalo.C` | allocatePatchBuffers: 上传 haloCellIds 到 idxBuf |

### 阶段 3: 连接 halo 到迭代循环（1-2小时）

| 步骤 | 文件 | 修改 |
|------|------|------|
| 3.1 | 修改 `vulkanPCG.H` | 添加 `VulkanHalo* halo_` 成员 + setter |
| 3.2 | 修改 `vulkanPCG.C` | solve() 循环中添加 beginBoundary/endBoundary |
| 3.3 | 修改 `vulkanPBiCG.H/C` | 同上 |
| 3.4 | 修改 `vulkanSolverLdu.C` | 将 g_vkHalo 传递给求解器实例 |

### 阶段 4: 精度与性能优化（1小时）

| 步骤 | 文件 | 修改 |
|------|------|------|
| 4.1 | 修改 `vulkanMPI.C` | 条件编译 MPI_DOUBLE for WM_DP |
| 4.2 | 修改 `vulkanHalo.C` | packHalo 预分配 staging buffer |
| 4.3 | 新增 MPI 测试 | testHaloMPI.C: 多 rank halo 正确性验证 |

---

## 五、结论

**当前状态**: MPI 代码框架设计正确（HOST_CACHED buffer + 异步 Isend/Irecv + async interior overlap），但实现存在 5 个功能缺陷。

**阻塞并行运行的关键问题**: P1（宏不匹配）+ P2（迭代循环未调用 halo sync），这两个问题导致即使安装了 MPI，并行求解也不会执行任何 MPI 通信。

**修复后预期**: 阶段 1-3 完成后，vulkanSolver 可以在 MPI 并行环境下正确运行 PCG/PBiCG 求解器，支持 2-rank 及以上的算例分解。
