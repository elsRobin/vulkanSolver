/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanPreconditioner — GPU Preconditioner Operations

  Provides:
    - Diagonal (Jacobi) preconditioner: y = D^{-1} x
      y[i] = x[i] / diag[i]  (with near-zero diagonal protection)

    - Block-diagonal LU preconditioner: y = M^{-1} x
      CPU builds dense LU per block; GPU executes forward+backward
      substitution with nBlocks fully-independent workgroups.
      Approximation quality: Jacobi < BlockDiag < full DIC.
      Block size bs is a tunable parameter (default 64).

    - Multi-color ILU(0) preconditioner: y = M^{-1} x
      CPU performs graph coloring (greedy) + ILU(0) factorization,
      then reorders L/U factors by color level for parallel execution.
      GPU executes forward/backward substitution per color level
      (one dispatch per level, all cells in same color are independent).
      Approximation quality: best among the three (near-DIC).
      Data: CSR-format L and U with color-ordered cell indexing.

  Dependencies:
    - VulkanComputeContext (from vulkanSolver.H)
    - SPIR-V binaries: precond_diag.spv,
                       precond_block_fwd.spv, precond_block_bwd.spv,
                       precond_ilu_fwd.spv, precond_ilu_bwd.spv

\*---------------------------------------------------------------------------*/

// ============================================================================
// VK_BUFFER_CLASS_NAME — must be defined OUTSIDE the guard so it is ALWAYS
// set. Without this, the second #include of this file has Foam_VulkanSolver_H
// already defined (from the first pass), so vulkanSolver.H is skipped and
// VK_BUFFER_CLASS_NAME is never #defined → "missing type specifier" error.
// By setting it before the guard, both passes see the same macro value.
// Matches the same logic as vulkanSolver.H lines 48-52.
// ============================================================================
#ifdef _WIN32
    #define VK_BUFFER_CLASS_NAME VulkanBufferWrapper
#else
    #define VK_BUFFER_CLASS_NAME VkBuffer
#endif

// Guard must be AFTER VK_BUFFER_CLASS_NAME is set.
#ifndef Foam_VulkanPreconditioner_H
#define Foam_VulkanPreconditioner_H

#include "vulkan_solver.hpp"
#include <vulkan/vulkan.h>
namespace Foam {
    typedef VK_BUFFER_CLASS_NAME VkBuffer;
}
#include <cstdint>
#include <vector>

// Remaining content uses a SECONDARY guard so it is skipped on second pass
#ifndef Foam_VulkanPreconditioner_BODY
#define Foam_VulkanPreconditioner_BODY

namespace Foam
{

// Forward declaration — VulkanBufferWrapper is defined in vulkanSolver.H
// ONLY when NOT in VULKAN_STANDALONE mode (it's in the legacy integration branch).
// In VULKAN_STANDALONE mode, VulkanBufferWrapper does not exist (only VkBuffer_T*).

// Forward declaration
class VulkanComputeContext;

/*---------------------------------------------------------------------------*\
                   Class VulkanPreconditioner Declaration
\*---------------------------------------------------------------------------*/

class VulkanPreconditioner
{
public:

    // Enum for preconditioner kernel types
    enum Kernel
    {
        DIAG = 0,           // Diagonal (Jacobi) preconditioner
        BLOCK_DIAG_FWD,     // Block-diagonal forward substitution  (L\x)
        BLOCK_DIAG_BWD,     // Block-diagonal backward substitution (U\y)
        ILU_FWD,            // ILU(0) forward substitution  (L\x) by color
        ILU_BWD,            // ILU(0) backward substitution (U\y) by color
        N_KERNELS
    };

    // ================================================================
    //  Block-diagonal configuration
    // ================================================================

    // CPU-side block partitioner result.
    // Cells are grouped into nBlocks consecutive ranges:
    //   block b occupies cells [blockOffsets[b] .. blockOffsets[b+1])
    // Requires cells to be renumbered (or we use an indirection array).
    // For simplicity, we use a *uniform* partition: block b = [b*bs .. (b+1)*bs).
    // blockLU[b * bs * bs .. (b+1)*bs*bs - 1] stores the dense LU of block b.
    struct BlockDiagData
    {
        uint32_t nBlocks   = 0;    // number of blocks
        uint32_t blockSize = 64;   // bs: cells per block (last block may be smaller)
        uint32_t n         = 0;    // total cells

        // Packed LU factors: float[nBlocks * blockSize * blockSize]
        // lu[b*bs*bs + i*bs + j]:
        //   j < i : L[i][j]  (L diagonal = 1, implicit)
        //   j >= i: U[i][j]  (U diagonal = U[i][i])
        std::vector<float> blockLU;
    };

    // ================================================================
    //  Multi-color ILU(0) configuration
    // ================================================================

    // CPU-side ILU(0) data produced by graph coloring + incomplete LU.
    // The matrix A is factored as A ≈ L*U where:
    //   - L has the same sparsity pattern as lower(A) + diagonal (diag = 1)
    //   - U has the same sparsity pattern as upper(A) + diagonal
    //   - ILU(0) drops fill-in: L and U keep only A's original non-zero positions
    //
    // Cells are colored via greedy graph coloring so that no two adjacent cells
    // (sharing a face) have the same color. Forward/backward substitution then
    // proceeds color-by-color: all cells of the same color can be processed
    // in parallel since they only depend on earlier/later colors.
    //
    // Storage layout (CSR, reordered by color):
    //   cellColor[c]     : original cell → color assignment [n]
    //   colorPtr[cl]      : start index into sortedCells for color cl [nColors+1]
    //   sortedCells[i]    : cell index at position i in color order [n]
    //   iluDiag[c]        : U's diagonal for cell c (L's diag = 1 implicit) [n]
    //   iluLowerVals[f]   : L coefficient for face f (lower triangle) [nFaces]
    //   iluUpperVals[f]   : U coefficient for face f (upper triangle) [nFaces]
    //   rowPtr[nFaces+1]  : CSR row pointer (per cell) [n+1]
    //   colIdx[nFaces]    : CSR column index per non-zero [nFaces]
    struct ILUData
    {
        uint32_t n         = 0;       // total cells
        uint32_t nFaces    = 0;       // internal faces
        uint32_t nColors   = 0;       // number of colors from greedy coloring

        // Color ordering
        std::vector<int32_t> cellColor;   // cellColor[cell] = color [n]
        std::vector<uint32_t> colorPtr;   // colorPtr[c] = start in sortedCells [nColors+1]
        std::vector<uint32_t> sortedCells;// sortedCells[pos] = cell [n]

        // ILU factors (in CSR format, indexed by sorted/original cell)
        std::vector<float>  iluDiag;       // U diagonal [n]  (L diag = 1)
        std::vector<float>  iluLowerVals;  // L off-diagonal values [nFaces]
        std::vector<float>  iluUpperVals;  // U off-diagonal values [nFaces]

        // CSR addressing (same as input lduMatrix addressing)
        std::vector<int32_t> lAddr;        // owner/neighbour per face [nFaces]
        std::vector<int32_t> uAddr;        // neighbour/owner per face [nFaces]

        // P1 Optimized: CSR row format for O(degree) GPU traversal
        // Forward (L substitution): for each cell i as owner, list neighbour+L-val
        std::vector<int32_t>  fwdRowPtr;    // [n+1] row pointers into fwdColIdx/fwdLVal
        std::vector<int32_t>  fwdColIdx;    // [Nz_fwd] neighbour column indices
        std::vector<float>    fwdLVal;      // [Nz_fwd] L coefficients
        // Backward (U substitution): for each cell i as neighbour, list owner+U-val
        std::vector<int32_t>  bwdRowPtr;    // [n+1] row pointers into bwdColIdx/bwdUVal
        std::vector<int32_t>  bwdColIdx;    // [Nz_bwd] owner column indices
        std::vector<float>    bwdUVal;      // [Nz_bwd] U coefficients
    };

private:

    // Vulkan context reference (NOT owned)
    const VulkanComputeContext& ctx_;

    // ----------------------------------------------------------------
    //  Diagonal (Jacobi) pipeline
    // ----------------------------------------------------------------
    VkShaderModule diagModule_;
    VkPipeline diagPipeline_;
    VkPipelineLayout diagLayout_;
    VkDescriptorSetLayout diagDsl_;
    VkDescriptorPool diagPool_;

    // ----------------------------------------------------------------
    //  Block-diagonal pipelines (fwd + bwd share same DSL/pool)
    // ----------------------------------------------------------------
    VkShaderModule blockFwdModule_;
    VkShaderModule blockBwdModule_;
    VkPipeline blockFwdPipeline_;
    VkPipeline blockBwdPipeline_;
    VkPipelineLayout blockFwdLayout_;
    VkPipelineLayout blockBwdLayout_;
    VkDescriptorSetLayout blockDsl_;   // binding 0: blockLU, binding 1: x or y
    VkDescriptorPool blockPool_;

    // GPU buffers for block LU data (owned by this class)
    VkBuffer blockLUBuf_;
    VkDeviceMemory blockLUMem_;
    VkDeviceSize blockLUSize_;

    // Cached block metadata (set during initBlockDiag)
    uint32_t bdNBlocks_;
    uint32_t bdBlockSize_;
    uint32_t bdN_;

    // ----------------------------------------------------------------
    //  Multi-color ILU(0) pipelines (fwd + bwd share same DSL/pool)
    // ----------------------------------------------------------------
    VkShaderModule iluFwdModule_;
    VkShaderModule iluBwdModule_;
    VkPipeline iluFwdPipeline_;
    VkPipeline iluBwdPipeline_;
    VkPipelineLayout iluFwdLayout_;
    VkPipelineLayout iluBwdLayout_;
    VkDescriptorSetLayout iluDsl_;   // 11-binding: lower,diag,upper,addr,cellColor,vec,fwdRowPtr,fwdColL,bwdInt,bwdUVal,sortedCells
    VkDescriptorPool iluPool_;

    // GPU buffers for ILU(0) data (owned by this class)
    VkBuffer iluDiagBuf_;       // U diagonal [n floats]
    VkBuffer iluLowerBuf_;      // L off-diag values [nFaces floats]
    VkBuffer iluUpperBuf_;      // U off-diag values [nFaces floats]
    VkBuffer iluAddrBuf_;       // addressing: {lAddr, uAddr} packed [nFaces*2 ints]
    VkBuffer iluColorPtrBuf_;   // cellColor assignments [n uints] (binding 4)
    VkBuffer iluSortedCellsBuf_;// sortedCells color-order array [n uints] (binding 9)
    VkDeviceMemory iluDiagMem_;
    VkDeviceMemory iluLowerMem_;
    VkDeviceMemory iluUpperMem_;
    VkDeviceMemory iluAddrMem_;
    VkDeviceMemory iluColorPtrMem_;
    VkDeviceMemory iluSortedCellsMem_;

    // P1 Optimized: CSR row format buffers
    VkBuffer iluFwdRowPtrBuf_;   // binding 6: forward row pointers [n+1 int32]
    VkBuffer iluFwdColBuf_;      // binding 7: packed {colIdx, L-val} per entry
    VkBuffer iluBwdIntBuf_;      // binding 8: bwdRowPtr + bwdColIdx (int32 only, no UVal)
    VkBuffer iluBwdUValBuf_;     // binding 10: bwdUVal [Nz_bwd] (pure float, no bit-cast)
    VkDeviceMemory iluFwdRowPtrMem_;
    VkDeviceMemory iluFwdColMem_;
    VkDeviceMemory iluBwdIntMem_;
    VkDeviceMemory iluBwdUValMem_;
    uint32_t iluBwdRowPtrCount_;   // number of int32s in bwdRowPtr = n+1
    uint32_t iluBwdColIdxOffset_;  // byte offset of bwdColIdx in bwdIntBuf

    // Cached ILU metadata
    uint32_t iluNColors_;
    uint32_t iluN_;
    uint32_t iluNFaces_;

    // ----------------------------------------------------------------
    bool initialized_;
    bool blockDiagInitialized_;
    bool iluInitialized_;
    uint32_t workgroupSize_;
    float defaultDiagMin_;

    // --- Internal helpers ---

    bool loadShaderModule(const char* spvPath, VkShaderModule& outModule);
    bool createComputePipeline
    (
        VkShaderModule shaderModule,
        VkDescriptorSetLayout dsl,
        uint32_t pushSize,
        VkPipelineLayout& outLayout,
        VkPipeline& outPipeline
    );
    bool createDescriptorSetLayout(uint32_t nBindings, VkDescriptorSetLayout& outDsl);
    bool createDescriptorPool
    (
        uint32_t nSets,
        uint32_t nBindingsPerSet,
        VkDescriptorPool& outPool
    );
    bool allocateDescriptorSets
    (
        VkDescriptorSetLayout dsl,
        VkDescriptorPool pool,
        uint32_t nSets,
        VkDescriptorSet* outSets
    );

    void writeDescriptors2
    (
        VkDescriptorSet ds,
        const VK_BUFFER_RAW_TYPE buf0,
        const VK_BUFFER_RAW_TYPE buf1
    );
    void writeDescriptors3
    (
        VkDescriptorSet ds,
        const VK_BUFFER_RAW_TYPE buf0,
        const VK_BUFFER_RAW_TYPE buf1,
        const VK_BUFFER_RAW_TYPE buf2
    );
    void writeDescriptorsILU
    (
        VkDescriptorSet ds,
        const VK_BUFFER_RAW_TYPE bufLower,
        const VK_BUFFER_RAW_TYPE bufDiag,
        const VK_BUFFER_RAW_TYPE bufUpper,
        const VK_BUFFER_RAW_TYPE bufAddr,
        const VK_BUFFER_RAW_TYPE bufColor,
        const VK_BUFFER_RAW_TYPE bufVec
    );

    // Upload host data to a new device-local (or HOST_VISIBLE) VkBuffer
    bool uploadBuffer
    (
        const void* data,
        VkDeviceSize size,
        VkBuffer& outBuf,
        VkDeviceMemory& outMem
    );

    void destroyBuffer(VkBuffer& buf, VkDeviceMemory& mem);

    // Legacy helpers (kept for backward compat with old Diag code)
    bool loadModule(const char* spvPath);
    bool createPipeline(VkDescriptorSetLayout dsl, uint32_t pushSize);

public:

    // Constructor / Destructor
    explicit VulkanPreconditioner(const VulkanComputeContext& ctx);
    ~VulkanPreconditioner();

    // No copy
    VulkanPreconditioner(const VulkanPreconditioner&) = delete;
    VulkanPreconditioner& operator=(const VulkanPreconditioner&) = delete;

    // Initialize diagonal (Jacobi) preconditioner kernels
    bool init();

    // Initialize block-diagonal preconditioner:
    //   - performs CPU-side LU factorization of each block
    //   - uploads LU data to GPU
    // Call after init().
    bool initBlockDiag
    (
        const float* matrixDiag,  // diagonal of the full matrix [n]
        const float* upper,       // upper coefficients (CSR/lduMatrix style) [nFaces]
        const int*   lAddr,       // lower cell index per face [nFaces]
        const int*   uAddr,       // upper cell index per face [nFaces]
        uint32_t     n,           // nCells
        uint32_t     nFaces,      // number of internal faces
        uint32_t     blockSize = 64   // cells per block (bs)
    );

    // Initialize multi-color ILU(0) preconditioner:
    //   1. CPU: greedy graph coloring + ILU(0) factorization
    //   2. Upload L/U/diag/color data to GPU
    //   3. Load SPIR-V shaders and create pipelines
    // Call after init().
    bool initILU
    (
        const float* matrixDiag,  // diagonal of the full matrix [n]
        const float* upper,       // upper coefficients (symmetric) [nFaces]
        const int*   lAddr,       // owner/lower cell per face [nFaces]
        const int*   uAddr,       // neighbour/upper cell per face [nFaces]
        uint32_t     n,           // nCells
        uint32_t     nFaces       // number of internal faces
    );

    // Cleanup
    void destroy();

    bool isValid() const { return initialized_; }
    bool isBlockDiagValid() const { return blockDiagInitialized_; }

    // ================================================================
    //  Preconditioner Operations
    //  NOTE: All buffer parameters use VK_BUFFER_RAW_TYPE (VkBuffer_T*) for
    //  cross-platform compatibility. On Windows, the VulkanBufferWrapper
    //  provides implicit conversion via operator VkBuffer_T*().
    // ================================================================

    // Diagonal (Jacobi) preconditioner: y = D^{-1} x
    bool applyDiag
    (
        VK_BUFFER_RAW_TYPE bufDiag,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float diagMin = 1e-12f
    );

    // Record diagonal preconditioner into external command buffer
    bool applyDiagInto
    (
        VkCommandBuffer cmd,
        VK_BUFFER_RAW_TYPE bufDiag,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float diagMin,
        VkDescriptorSet ds
    );

    // Block-diagonal preconditioner: y = M^{-1} x
    //   bufX: input vector (read-only)
    //   bufY: output vector (overwritten with M^{-1} x)
    // Internally dispatches forward then backward substitution.
    bool applyBlockDiag
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY
    );

    // Record block-diagonal preconditioner into external command buffer.
    // Caller provides two pre-allocated descriptor sets (one per pass).
    bool applyBlockDiagInto
    (
        VkCommandBuffer cmd,
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        VkDescriptorSet dsFwd,   // for forward pass (binding 0=LU, 1=x→y)
        VkDescriptorSet dsBwd    // for backward pass (binding 0=LU, 1=y in-place)
    );

    // Multi-color ILU(0) preconditioner: y = M^{-1} x
    //   Performs forward then backward substitution, one dispatch per color level.
    //   Internally manages command buffers and synchronization barriers.
    bool applyILU
    (
        VK_BUFFER_RAW_TYPE bufX,   // input vector (read-only)
        VK_BUFFER_RAW_TYPE bufY   // output vector (overwritten with M^{-1} x)
    );

    // Record multi-color ILU(0) preconditioner into external command buffer.
    // Caller must provide nColors*2 pre-allocated descriptor sets
    // (one pair per color level: fwd + bwd), or use allocILUDsl().
    bool applyILUInto
    (
        VkCommandBuffer cmd,
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        VkDescriptorSet* dsFwd,   // array of nColors descriptor sets for fwd
        VkDescriptorSet* dsBwd    // array of nColors descriptor sets for bwd
    );

    // ================================================================
    //  Descriptor Set Allocation Helpers
    // ================================================================

    bool allocDsl(VkDescriptorSet* ds);
    void freeDsl(VkDescriptorSet ds);

    // Allocate a descriptor set from the block-diagonal pool
    bool allocBlockDsl(VkDescriptorSet* ds);
    void freeBlockDsl(VkDescriptorSet ds);

    // Allocate a descriptor set from the ILU(0) pool (5-binding)
    bool allocILUDsl(VkDescriptorSet* ds);
    void freeILUDsl(VkDescriptorSet ds);

    // Expose descriptor set layouts
    VkDescriptorSetLayout dslLayout() const { return diagDsl_; }
    VkDescriptorSetLayout blockDslLayout() const { return blockDsl_; }
    VkDescriptorSetLayout iluDslLayout() const { return iluDsl_; }

    bool isILUValid() const { return iluInitialized_; }
    uint32_t iluNColors() const { return iluNColors_; }

    // Diagnostics
    void printInfo() const;

    // ================================================================
    //  Static CPU Utilities
    // ================================================================

    // Build BlockDiagData from lduMatrix topology + diagonal.
    // Uses a uniform block partition: block b = cells [b*bs .. (b+1)*bs).
    // Returns populated BlockDiagData with LU factors.
    static BlockDiagData buildBlockDiagData
    (
        const float* matDiag,
        const float* upper,
        const int*   lAddr,
        const int*   uAddr,
        uint32_t     n,
        uint32_t     nFaces,
        uint32_t     blockSize
    );

    // Build ILUData from lduMatrix topology + diagonal.
    // Performs greedy graph coloring + ILU(0) factorization on CPU.
    // Returns populated ILUData with color ordering and L/U factors.
    static ILUData buildILUData
    (
        const float* matDiag,
        const float* upper,
        const int*   lAddr,
        const int*   uAddr,
        uint32_t     n,
        uint32_t     nFaces
    );
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif  // Foam_VulkanPreconditioner_BODY

#endif  // Foam_VulkanPreconditioner_H

// ************************************************************************* //
