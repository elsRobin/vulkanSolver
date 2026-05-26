/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanBLAS — GPU BLAS Level 1 Operations

  Provides:
    - copy:  y = x
    - scale: y = alpha * x
    - axpy:  y = y + alpha * x
    - add:   y = alpha * x + beta * y
    - dot:   result = x^T y  (two-pass reduction)
    - nrm2:  result = ||x||_2^2  (= dot(x,x), NO sqrt)
    - mul:   z = x * y  (element-wise)

  Dependencies:
    - VulkanComputeContext (from vulkanSolver.H)
    - SPIR-V binaries: blas_*.spv

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanBLAS_H
#define Foam_VulkanBLAS_H

#include "vulkan_solver.hpp"
#include <vulkan/vulkan.h>
#include <cstdint>

namespace Foam
{

// Forward declaration
class VulkanComputeContext;

/*---------------------------------------------------------------------------*\
                      Class VulkanBLAS Declaration
\*---------------------------------------------------------------------------*/

class VulkanBLAS
{
public:

    // Enum for kernel identification
    enum Kernel
    {
        COPY = 0,
        SCALE,
        AXPY,
        ADD,
        DOT_PASS1,
        DOT_PASS2,
        ELEMENTWISE_MUL,
        DOT_PASS1_OFFSET,   // dot pass1 with offset into shared dotPartBuf
        DOT_PASS2_MULTI,    // multi-dot parallel pass2 (nDots WGs)
        N_KERNELS
    };

private:

    // Vulkan context reference (NOT owned)
    const VulkanComputeContext& ctx_;

    // SPIR-V shader modules
    VkShaderModule modules_[N_KERNELS];

    // Pipelines (one per kernel)
    VkPipeline pipelines_[N_KERNELS];

    // Pipeline layouts (one per kernel)
    VkPipelineLayout layouts_[N_KERNELS];

    // Descriptor set layouts (per kernel, cached)
    VkDescriptorSetLayout dsl2_;   // 2-buffer kernels (copy, scale, axpy, add)
    VkDescriptorSetLayout dsl3_;   // 3-buffer kernels (dot_pass1, elementwise_mul)
    VkDescriptorSetLayout dslDot2_;// dot_pass2 (2 buffers: in + out)

    // Descriptor pool (reusable)
    VkDescriptorPool descPool_;

    // Scratch buffer for dot product partial sums
    VkBuffer dotPartialBuf_;
    VkDeviceMemory dotPartialMem_;
    VkDeviceSize dotPartialSize_;

    // Host-readable buffer for final dot result
    VkBuffer dotResultBuf_;
    VkDeviceMemory dotResultMem_;
    void* dotResultMapped_;

    // Host-readable buffer for multi-dot results (up to 4 floats)
    // Used by dotOffset() and dotMulti() for BiCGStab solver
    VkBuffer dotResultsBuf_;
    VkDeviceMemory dotResultsMem_;
    void* dotResultsMapped_;
    static const uint32_t MAX_MULTI_DOT = 4;

    bool initialized_;
    uint32_t workgroupSize_;

    // --- Internal helpers ---

    bool loadModule(Kernel kid, const char* spvPath);
    bool createPipeline(Kernel kid, VkDescriptorSetLayout dsl, uint32_t pushSize);
    bool allocateDescriptorSets
    (
        VkDescriptorSetLayout dsl,
        uint32_t nSets,
        VkDescriptorSet* outSets
    );

    // Dispatch a simple elementwise kernel (with descriptor set binding)
    bool dispatchKernel
    (
        Kernel kid,
        VkDescriptorSetLayout dsl,
        VkDescriptorSet ds,
        uint32_t nElements
    );

    // Dispatch with push constants (8 bytes = 2 floats or 1 uint + 1 float)
    bool dispatchPush8
    (
        Kernel kid,
        VkDescriptorSetLayout dsl,
        VkDescriptorSet ds,
        uint32_t nElements,
        const void* pushData
    );

    // Dispatch with push constants (12 bytes = 1 uint + 2 floats)
    bool dispatchPush12
    (
        Kernel kid,
        VkDescriptorSetLayout dsl,
        VkDescriptorSet ds,
        uint32_t nElements,
        const void* pushData
    );

    // Write 2 buffer descriptors
    void writeDescriptors2
    (
        VkDescriptorSet ds,
        const VK_BUFFER_RAW_TYPE buf0,
        const VK_BUFFER_RAW_TYPE buf1
    );

    // Write 3 buffer descriptors
    void writeDescriptors3
    (
        VkDescriptorSet ds,
        const VK_BUFFER_RAW_TYPE buf0,
        const VK_BUFFER_RAW_TYPE buf1,
        const VK_BUFFER_RAW_TYPE buf2
    );

    // Allocate scratch buffers for dot product
    bool allocateDotBuffers(uint32_t maxElements);

public:

    // Constructor / Destructor
    explicit VulkanBLAS(const VulkanComputeContext& ctx);
    ~VulkanBLAS();

    // No copy
    VulkanBLAS(const VulkanBLAS&) = delete;
    VulkanBLAS& operator=(const VulkanBLAS&) = delete;

    // Initialize all kernels
    // maxVecSize: maximum vector length (for dot product scratch allocation)
    bool init(uint32_t maxVecSize = 10 * 1024 * 1024);

    // Cleanup
    void destroy();

    bool isValid() const { return initialized_; }

    // ================================================================
    //  BLAS Level 1 Operations
    //  All GPU buffers must be pre-allocated by the caller.
    // ================================================================

    // y = x
    bool copy
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n
    );

    // y = alpha * x
    bool scale
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float alpha
    );

    // y = y + alpha * x
    bool axpy
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float alpha
    );

    // y = alpha * x + beta * y
    bool add
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float alpha,
        float beta
    );

    // result = x^T y (two-pass GPU reduction, blocking)
    bool dot
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float& result
    );

    // result = ||x||_2^2  (squared norm, = dot(x,x); caller takes sqrt if needed)
    bool nrm2
    (
        VK_BUFFER_RAW_TYPE bufX,
        uint32_t n,
        float& result
    );

    // z[i] = x[i] * y[i]
    bool mul
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        VK_BUFFER_RAW_TYPE bufZ,
        uint32_t n
    );

    // ================================================================
    //  Multi-dot operations (for BiCGStab solver optimization)
    //  These use shared dotPartBuf with per-dot offsets to avoid
    //  full-vector GPU→CPU readback.
    // ================================================================

    // GPU dot with offset: result = x^T y
    // Writes partials to dotPartBuf[offset .. offset+nWg-1],
    // final result written to dotResultsBuf[dotIdx], then read back.
    bool dotOffset
    (
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        uint32_t offset,   // base offset into dotPartBuf
        uint32_t dotIdx,   // which slot in dotResultsBuf to use (0..MAX_MULTI_DOT-1)
        float& result
    );

    // GPU multi-dot: compute nDots dot products simultaneously
    // pass1: dispatch nDots times, each at offset = dotIdx * nWg
    // pass2: dispatch nDots WGs in parallel
    // results in dotResultsBuf[0..nDots-1], read back to results[]
    bool dotMulti
    (
        const VK_BUFFER_RAW_TYPE* xBufs,  // array of nDots x-vectors
        const VK_BUFFER_RAW_TYPE* yBufs,  // array of nDots y-vectors
        uint32_t n,
        uint32_t nDots,
        float* results
    );

    // ================================================================
    //  Into Variants — Record Into External Command Buffer
    //  Caller creates cmd buffer, calls Into methods, then submits once.
    //  Caller must provide pre-allocated descriptor sets.
    //  Descriptor sets must remain valid until submit completes.
    // ================================================================

    // y = x
    bool copyInto
    (
        VkCommandBuffer cmd,
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        VkDescriptorSet ds
    );

    // y = alpha * x
    bool scaleInto
    (
        VkCommandBuffer cmd,
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float alpha,
        VkDescriptorSet ds
    );

    // y = y + alpha * x
    bool axpyInto
    (
        VkCommandBuffer cmd,
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float alpha,
        VkDescriptorSet ds
    );

    // y = alpha * x + beta * y
    bool addInto
    (
        VkCommandBuffer cmd,
        VK_BUFFER_RAW_TYPE bufX,
        VK_BUFFER_RAW_TYPE bufY,
        uint32_t n,
        float alpha,
        float beta,
        VkDescriptorSet ds
    );

    // ================================================================
    //  Descriptor Set Allocation Helpers (for batch/Into usage)
    // ================================================================

    // Allocate a descriptor set from the dsl2_ pool (2-buffer layout)
    bool allocDsl2(VkDescriptorSet* ds);

    // Free a descriptor set back to the pool
    void freeDsl2(VkDescriptorSet ds);

    // Expose descriptor set layout for external allocation
    VkDescriptorSetLayout dsl2Layout() const { return dsl2_; }

    // Expose pipeline layout for a given kernel
    VkPipelineLayout blasLayout(Kernel kid) const { return layouts_[kid]; }

    // Expose workgroup size for dispatch calculation
    uint32_t workgroupSize() const { return workgroupSize_; }

    // Diagnostics
    void printInfo() const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
