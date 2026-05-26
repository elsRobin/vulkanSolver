/*---------------------------------------------------------------------------*\
  VulkanPreconditioner Implementation — GPU Preconditioner Operations
  (Diagonal Jacobi + Block-Diagonal LU)
\*---------------------------------------------------------------------------*/

#include "vulkan_preconditioner.hpp"
#include <cstring>
#include <fstream>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>

namespace Foam
{

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                        Construction / Destruction
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VulkanPreconditioner::VulkanPreconditioner(const VulkanComputeContext& ctx)
:
    ctx_(ctx),
    // Diagonal (Jacobi)
    diagModule_(VK_NULL_HANDLE),
    diagPipeline_(VK_NULL_HANDLE),
    diagLayout_(VK_NULL_HANDLE),
    diagDsl_(VK_NULL_HANDLE),
    diagPool_(VK_NULL_HANDLE),
    // Block-diagonal
    blockFwdModule_(VK_NULL_HANDLE),
    blockBwdModule_(VK_NULL_HANDLE),
    blockFwdPipeline_(VK_NULL_HANDLE),
    blockBwdPipeline_(VK_NULL_HANDLE),
    blockFwdLayout_(VK_NULL_HANDLE),
    blockBwdLayout_(VK_NULL_HANDLE),
    blockDsl_(VK_NULL_HANDLE),
    blockPool_(VK_NULL_HANDLE),
    blockLUBuf_(VK_NULL_HANDLE),
    blockLUMem_(VK_NULL_HANDLE),
    blockLUSize_(0),
    bdNBlocks_(0),
    bdBlockSize_(0),
    bdN_(0),
    // Multi-color ILU(0)
    iluFwdModule_(VK_NULL_HANDLE),
    iluBwdModule_(VK_NULL_HANDLE),
    iluFwdPipeline_(VK_NULL_HANDLE),
    iluBwdPipeline_(VK_NULL_HANDLE),
    iluFwdLayout_(VK_NULL_HANDLE),
    iluBwdLayout_(VK_NULL_HANDLE),
    iluDsl_(VK_NULL_HANDLE),
    iluPool_(VK_NULL_HANDLE),
    iluDiagBuf_(VK_NULL_HANDLE), iluLowerBuf_(VK_NULL_HANDLE),
    iluUpperBuf_(VK_NULL_HANDLE), iluAddrBuf_(VK_NULL_HANDLE),
    iluColorPtrBuf_(VK_NULL_HANDLE), iluSortedCellsBuf_(VK_NULL_HANDLE),
    iluDiagMem_(VK_NULL_HANDLE), iluLowerMem_(VK_NULL_HANDLE),
    iluUpperMem_(VK_NULL_HANDLE), iluAddrMem_(VK_NULL_HANDLE),
    iluColorPtrMem_(VK_NULL_HANDLE), iluSortedCellsMem_(VK_NULL_HANDLE),
    iluFwdRowPtrBuf_(VK_NULL_HANDLE), iluFwdColBuf_(VK_NULL_HANDLE),
    iluBwdIntBuf_(VK_NULL_HANDLE), iluBwdUValBuf_(VK_NULL_HANDLE),
    iluFwdRowPtrMem_(VK_NULL_HANDLE), iluFwdColMem_(VK_NULL_HANDLE),
    iluBwdIntMem_(VK_NULL_HANDLE), iluBwdUValMem_(VK_NULL_HANDLE),
    iluBwdRowPtrCount_(0), iluBwdColIdxOffset_(0),
    iluNColors_(0), iluN_(0), iluNFaces_(0),
    //
    initialized_(false),
    blockDiagInitialized_(false),
    iluInitialized_(false),
    workgroupSize_(256),
    defaultDiagMin_(1e-12f)
{}


Foam::VulkanPreconditioner::~VulkanPreconditioner()
{
    destroy();
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Initialization
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanPreconditioner::init()
{
    if (initialized_) return true;

    VkDevice dev = ctx_.device();

    // --- Load diagonal shader ---
    if (!loadShaderModule("shaders/precond_diag.spv", diagModule_))
    {
        std::cerr << "VulkanPreconditioner::init: failed to load precond_diag.spv\n";
        return false;
    }

    // --- Create DSL: 2 bindings (diag, y) ---
    if (!createDescriptorSetLayout(2, diagDsl_))
    {
        std::cerr << "VulkanPreconditioner::init: failed to create diagDsl\n";
        return false;
    }

    // --- Create pipeline (push: uint n, float diagMin = 8 bytes) ---
    if (!createComputePipeline(diagModule_, diagDsl_, 8, diagLayout_, diagPipeline_))
    {
        std::cerr << "VulkanPreconditioner::init: failed to create diag pipeline\n";
        return false;
    }

    // --- Create descriptor pool ---
    if (!createDescriptorPool(8, 2, diagPool_))
    {
        std::cerr << "VulkanPreconditioner::init: failed to create diag pool\n";
        return false;
    }

    initialized_ = true;
    return true;
}


bool Foam::VulkanPreconditioner::initBlockDiag
(
    const float* matrixDiag,
    const float* upper,
    const int*   lAddr,
    const int*   uAddr,
    uint32_t     n,
    uint32_t     nFaces,
    uint32_t     blockSize
)
{
    if (!initialized_)
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: call init() first\n";
        return false;
    }
    if (blockDiagInitialized_) return true;

    VkDevice dev = ctx_.device();

    // --- Build CPU-side BlockDiagData ---
    BlockDiagData bd = buildBlockDiagData
    (
        matrixDiag, upper, lAddr, uAddr,
        n, nFaces, blockSize
    );

    bdNBlocks_   = bd.nBlocks;
    bdBlockSize_ = bd.blockSize;
    bdN_         = bd.n;

    // --- Upload LU buffer to GPU ---
    VkDeviceSize luBytes = bd.blockLU.size() * sizeof(float);
    if (!uploadBuffer(bd.blockLU.data(), luBytes, blockLUBuf_, blockLUMem_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to upload LU buffer\n";
        return false;
    }
    blockLUSize_ = luBytes;

    // --- Load block shaders ---
    if (!loadShaderModule("shaders/precond_block_fwd.spv", blockFwdModule_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to load precond_block_fwd.spv\n";
        return false;
    }
    if (!loadShaderModule("shaders/precond_block_bwd.spv", blockBwdModule_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to load precond_block_bwd.spv\n";
        return false;
    }

    // --- Create shared DSL for block passes ---
    // Forward: binding 0 = blockLU (RO), binding 1 = x (RO), binding 2 = y (RW)
    // Backward: binding 0 = blockLU (RO), binding 1 = y (RW, in-place)
    // We use a 3-binding DSL for forward (x,y separate) and 2-binding for backward.
    // For simplicity: use a 3-binding DSL for both (bwd just ignores binding 2).
    if (!createDescriptorSetLayout(3, blockDsl_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to create blockDsl\n";
        return false;
    }

    // Push constants: { uint nBlocks, uint blockSize, uint n } = 12 bytes
    if (!createComputePipeline(blockFwdModule_, blockDsl_, 12, blockFwdLayout_, blockFwdPipeline_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to create fwd pipeline\n";
        return false;
    }

    // For backward pass, we reuse the 3-binding DSL but only bind 2 buffers
    // (blockLU + y in-place); we create a separate DSL with 2 bindings.
    // Actually, for cleanness, use a separate 2-binding DSL for backward.
    VkDescriptorSetLayout blockBwdDsl;
    if (!createDescriptorSetLayout(2, blockBwdDsl))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to create blockBwdDsl\n";
        return false;
    }
    if (!createComputePipeline(blockBwdModule_, blockBwdDsl, 12, blockBwdLayout_, blockBwdPipeline_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to create bwd pipeline\n";
        return false;
    }
    // We store the bwd DSL in blockDsl_ is not quite right – let's track both.
    // For the public allocBlockDsl() we'll allocate from a pool that supports
    // both 3-binding (fwd) and 2-binding (bwd) descriptor sets.
    // Simplification: always allocate 3-binding sets (bwd will just ignore binding 2).
    // Override blockBwdDsl with the 3-binding one.
    vkDestroyDescriptorSetLayout(dev, blockBwdDsl, nullptr);

    // Recreate bwd pipeline with 3-binding DSL
    vkDestroyPipeline(dev, blockBwdPipeline_, nullptr);
    vkDestroyPipelineLayout(dev, blockBwdLayout_, nullptr);
    if (!createComputePipeline(blockBwdModule_, blockDsl_, 12, blockBwdLayout_, blockBwdPipeline_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to create bwd pipeline (v2)\n";
        return false;
    }

    // --- Create descriptor pool (nBlocks * 2 sets max) ---
    uint32_t nSets = std::max(16u, bdNBlocks_ * 2 + 4);
    if (!createDescriptorPool(nSets, 3, blockPool_))
    {
        std::cerr << "VulkanPreconditioner::initBlockDiag: failed to create block pool\n";
        return false;
    }

    blockDiagInitialized_ = true;
    std::cout << "VulkanPreconditioner: BlockDiag initialized"
              << " nBlocks=" << bdNBlocks_
              << " blockSize=" << bdBlockSize_
              << " n=" << bdN_
              << " LU_bytes=" << luBytes << "\n";
    return true;
}


void Foam::VulkanPreconditioner::destroy()
{
    VkDevice dev = ctx_.device();

    // --- ILU(0) ---
    destroyBuffer(iluSortedCellsBuf_, iluSortedCellsMem_);
    destroyBuffer(iluColorPtrBuf_, iluColorPtrMem_);
    destroyBuffer(iluAddrBuf_, iluAddrMem_);
    destroyBuffer(iluUpperBuf_, iluUpperMem_);
    destroyBuffer(iluLowerBuf_, iluLowerMem_);
    destroyBuffer(iluDiagBuf_, iluDiagMem_);
    destroyBuffer(iluFwdRowPtrBuf_, iluFwdRowPtrMem_);
    destroyBuffer(iluFwdColBuf_, iluFwdColMem_);
    destroyBuffer(iluBwdIntBuf_, iluBwdIntMem_);
    destroyBuffer(iluBwdUValBuf_, iluBwdUValMem_);

    if (iluBwdPipeline_)
    {
        vkDestroyPipeline(dev, iluBwdPipeline_, nullptr);
        iluBwdPipeline_ = VK_NULL_HANDLE;
    }
    if (iluFwdPipeline_)
    {
        vkDestroyPipeline(dev, iluFwdPipeline_, nullptr);
        iluFwdPipeline_ = VK_NULL_HANDLE;
    }
    if (iluBwdLayout_)
    {
        vkDestroyPipelineLayout(dev, iluBwdLayout_, nullptr);
        iluBwdLayout_ = VK_NULL_HANDLE;
    }
    if (iluFwdLayout_)
    {
        vkDestroyPipelineLayout(dev, iluFwdLayout_, nullptr);
        iluFwdLayout_ = VK_NULL_HANDLE;
    }
    if (iluPool_)
    {
        vkDestroyDescriptorPool(dev, iluPool_, nullptr);
        iluPool_ = VK_NULL_HANDLE;
    }
    if (iluDsl_)
    {
        vkDestroyDescriptorSetLayout(dev, iluDsl_, nullptr);
        iluDsl_ = VK_NULL_HANDLE;
    }
    if (iluBwdModule_)
    {
        vkDestroyShaderModule(dev, iluBwdModule_, nullptr);
        iluBwdModule_ = VK_NULL_HANDLE;
    }
    if (iluFwdModule_)
    {
        vkDestroyShaderModule(dev, iluFwdModule_, nullptr);
        iluFwdModule_ = VK_NULL_HANDLE;
    }

    // Block-diagonal
    destroyBuffer(blockLUBuf_, blockLUMem_);

    if (blockBwdPipeline_)
    {
        vkDestroyPipeline(dev, blockBwdPipeline_, nullptr);
        blockBwdPipeline_ = VK_NULL_HANDLE;
    }
    if (blockFwdPipeline_)
    {
        vkDestroyPipeline(dev, blockFwdPipeline_, nullptr);
        blockFwdPipeline_ = VK_NULL_HANDLE;
    }
    if (blockBwdLayout_)
    {
        vkDestroyPipelineLayout(dev, blockBwdLayout_, nullptr);
        blockBwdLayout_ = VK_NULL_HANDLE;
    }
    if (blockFwdLayout_)
    {
        vkDestroyPipelineLayout(dev, blockFwdLayout_, nullptr);
        blockFwdLayout_ = VK_NULL_HANDLE;
    }
    if (blockPool_)
    {
        vkDestroyDescriptorPool(dev, blockPool_, nullptr);
        blockPool_ = VK_NULL_HANDLE;
    }
    if (blockDsl_)
    {
        vkDestroyDescriptorSetLayout(dev, blockDsl_, nullptr);
        blockDsl_ = VK_NULL_HANDLE;
    }
    if (blockFwdModule_)
    {
        vkDestroyShaderModule(dev, blockFwdModule_, nullptr);
        blockFwdModule_ = VK_NULL_HANDLE;
    }
    if (blockBwdModule_)
    {
        vkDestroyShaderModule(dev, blockBwdModule_, nullptr);
        blockBwdModule_ = VK_NULL_HANDLE;
    }

    // Diagonal
    if (diagPipeline_)
    {
        vkDestroyPipeline(dev, diagPipeline_, nullptr);
        diagPipeline_ = VK_NULL_HANDLE;
    }
    if (diagLayout_)
    {
        vkDestroyPipelineLayout(dev, diagLayout_, nullptr);
        diagLayout_ = VK_NULL_HANDLE;
    }
    if (diagPool_)
    {
        vkDestroyDescriptorPool(dev, diagPool_, nullptr);
        diagPool_ = VK_NULL_HANDLE;
    }
    if (diagDsl_)
    {
        vkDestroyDescriptorSetLayout(dev, diagDsl_, nullptr);
        diagDsl_ = VK_NULL_HANDLE;
    }
    if (diagModule_)
    {
        vkDestroyShaderModule(dev, diagModule_, nullptr);
        diagModule_ = VK_NULL_HANDLE;
    }

    initialized_ = false;
    blockDiagInitialized_ = false;
    iluInitialized_ = false;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                     Preconditioner Operations
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanPreconditioner::applyDiag
(
    VK_BUFFER_RAW_TYPE bufDiag,
    VK_BUFFER_RAW_TYPE bufY,
    uint32_t n,
    float diagMin
)
{
    if (!initialized_)
    {
        std::cerr << "VulkanPreconditioner::applyDiag: not initialized\n";
        return false;
    }

    VkDescriptorSet ds;
    if (!allocateDescriptorSets(diagDsl_, diagPool_, 1, &ds))
    {
        std::cerr << "VulkanPreconditioner::applyDiag: failed to allocate DS\n";
        return false;
    }

    writeDescriptors2(ds, bufDiag, bufY);

    struct { uint32_t n; float diagMin; } push = { n, diagMin };

    uint32_t nWG = (n + workgroupSize_ - 1) / workgroupSize_;
    VkCommandBuffer cmd = ctx_.createCommandBuffer();

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, diagPipeline_);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        diagLayout_, 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, diagLayout_,
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);

    ctx_.submitCommandBuffer(cmd);
    vkFreeDescriptorSets(ctx_.device(), diagPool_, 1, &ds);
    return true;
}


bool Foam::VulkanPreconditioner::applyDiagInto
(
    VkCommandBuffer cmd,
    VK_BUFFER_RAW_TYPE bufDiag,
    VK_BUFFER_RAW_TYPE bufY,
    uint32_t n,
    float diagMin,
    VkDescriptorSet ds
)
{
    if (!initialized_)
    {
        std::cerr << "VulkanPreconditioner::applyDiagInto: not initialized\n";
        return false;
    }

    writeDescriptors2(ds, bufDiag, bufY);

    struct { uint32_t n; float diagMin; } push = { n, diagMin };

    uint32_t nWG = (n + workgroupSize_ - 1) / workgroupSize_;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, diagPipeline_);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        diagLayout_, 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, diagLayout_,
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


bool Foam::VulkanPreconditioner::applyBlockDiag
(
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY
)
{
    if (!blockDiagInitialized_)
    {
        std::cerr << "VulkanPreconditioner::applyBlockDiag: not initialized\n";
        return false;
    }

    // Push constants shared by both passes
    struct PushBlock { uint32_t nBlocks; uint32_t blockSize; uint32_t n; };
    PushBlock push = { bdNBlocks_, bdBlockSize_, bdN_ };

    // ---------- Forward pass: L * y = x (dispatch nBlocks workgroups) ----------
    {
        VkDescriptorSet dsFwd;
        if (!allocateDescriptorSets(blockDsl_, blockPool_, 1, &dsFwd))
        {
            std::cerr << "VulkanPreconditioner::applyBlockDiag: alloc dsFwd failed\n";
            return false;
        }
        // Forward shader bindings: 0=blockLU, 1=x(RO), 2=y(RW)
        writeDescriptors3(dsFwd, blockLUBuf_, bufX, bufY);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blockFwdPipeline_);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            blockFwdLayout_, 0, 1, &dsFwd, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, blockFwdLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
        );
        vkCmdDispatch(cmd, bdNBlocks_, 1, 1);

        ctx_.submitCommandBuffer(cmd);
        vkFreeDescriptorSets(ctx_.device(), blockPool_, 1, &dsFwd);
    }

    // ---------- Backward pass: U * z = y (in-place, dispatch nBlocks) ----------
    {
        VkDescriptorSet dsBwd;
        if (!allocateDescriptorSets(blockDsl_, blockPool_, 1, &dsBwd))
        {
            std::cerr << "VulkanPreconditioner::applyBlockDiag: alloc dsBwd failed\n";
            return false;
        }
        // Backward shader bindings: 0=blockLU, 1=y(RW in-place), 2=unused(reuse bufY)
        writeDescriptors3(dsBwd, blockLUBuf_, bufY, bufY);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blockBwdPipeline_);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            blockBwdLayout_, 0, 1, &dsBwd, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, blockBwdLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
        );
        vkCmdDispatch(cmd, bdNBlocks_, 1, 1);

        ctx_.submitCommandBuffer(cmd);
        vkFreeDescriptorSets(ctx_.device(), blockPool_, 1, &dsBwd);
        return true;
    }
}


bool Foam::VulkanPreconditioner::applyBlockDiagInto
(
    VkCommandBuffer cmd,
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY,
    VkDescriptorSet dsFwd,
    VkDescriptorSet dsBwd
)
{
    if (!blockDiagInitialized_)
    {
        std::cerr << "VulkanPreconditioner::applyBlockDiagInto: not initialized\n";
        return false;
    }

    struct PushBlock { uint32_t nBlocks; uint32_t blockSize; uint32_t n; };
    PushBlock push = { bdNBlocks_, bdBlockSize_, bdN_ };

    // --- Forward ---
    writeDescriptors3(dsFwd, blockLUBuf_, bufX, bufY);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blockFwdPipeline_);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        blockFwdLayout_, 0, 1, &dsFwd, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, blockFwdLayout_,
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, bdNBlocks_, 1, 1);

    // Memory barrier between fwd and bwd: bufY written in fwd, read in bwd
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier
    (
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr
    );

    // --- Backward ---
    writeDescriptors3(dsBwd, blockLUBuf_, bufY, bufY);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blockBwdPipeline_);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        blockBwdLayout_, 0, 1, &dsBwd, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, blockBwdLayout_,
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, bdNBlocks_, 1, 1);

    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//            Multi-color ILU(0) Preconditioner Implementation
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanPreconditioner::initILU
(
    const float* matrixDiag,
    const float* upper,
    const int*   lAddr,
    const int*   uAddr,
    uint32_t     n,
    uint32_t     nFaces
)
{
    if (!initialized_)
    {
        std::cerr << "VulkanPreconditioner::initILU: call init() first\n";
        return false;
    }
    if (iluInitialized_) return true;

    VkDevice dev = ctx_.device();

    // --- Step 1: Build CPU-side ILU data ---
    ILUData ilu = buildILUData(matrixDiag, upper, lAddr, uAddr, n, nFaces);

    iluNColors_ = ilu.nColors;
    iluN_       = ilu.n;
    iluNFaces_  = ilu.nFaces;

    // --- Step 2: Upload buffers to GPU ---

    // 2a. U diagonal [n floats]
    if (!uploadBuffer(ilu.iluDiag.data(), ilu.iluDiag.size() * sizeof(float),
                      iluDiagBuf_, iluDiagMem_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to upload diag buffer\n";
        return false;
    }

    // 2b. L off-diagonal values [nFaces floats]
    if (!uploadBuffer(ilu.iluLowerVals.data(),
                      ilu.iluLowerVals.size() * sizeof(float),
                      iluLowerBuf_, iluLowerMem_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to upload lower buffer\n";
        return false;
    }

    // 2c. U off-diagonal values [nFaces floats]
    if (!uploadBuffer(ilu.iluUpperVals.data(),
                      ilu.iluUpperVals.size() * sizeof(float),
                      iluUpperBuf_, iluUpperMem_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to upload upper buffer\n";
        return false;
    }

    // 2d. Addressing: pack lAddr[u32] + uAddr[u32] per face as int array [2*nFaces]
    {
        std::vector<int> packedAddr(2 * nFaces);
        for (uint32_t f = 0; f < nFaces; f++)
        {
            packedAddr[2 * f]     = ilu.lAddr[f];
            packedAddr[2 * f + 1] = ilu.uAddr[f];
        }
        if (!uploadBuffer(packedAddr.data(), packedAddr.size() * sizeof(int),
                          iluAddrBuf_, iluAddrMem_))
        {
            std::cerr << "VulkanPreconditioner::initILU: failed to upload addr buffer\n";
            return false;
        }
    }

    // 2e. Cell color assignments [n uints]
    {
        std::vector<uint32_t> colors(n);
        for (uint32_t i = 0; i < n; i++)
            colors[i] = (uint32_t)ilu.cellColor[i];
        VkBuffer colorBuf;
        VkDeviceMemory colorMem;
        if (!uploadBuffer(colors.data(), colors.size() * sizeof(uint32_t),
                          colorBuf, colorMem))
        {
            std::cerr << "VulkanPreconditioner::initILU: failed to upload color buffer\n";
            return false;
        }
        // Store in the colorPtr slot (reuse that buffer pair for cellColor)
        iluColorPtrBuf_ = colorBuf;
        iluColorPtrMem_ = colorMem;
    }

    // 2f. CSR row format buffers (P1 optimization)
    // binding 6: fwdRowPtr [n+1 int32]
    if (!uploadBuffer(ilu.fwdRowPtr.data(), ilu.fwdRowPtr.size() * sizeof(int32_t),
                      iluFwdRowPtrBuf_, iluFwdRowPtrMem_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to upload fwdRowPtr\n";
        return false;
    }

    // binding 7: packed {colIdx(int), lVal(float)} per fwd entry
    // Store as float array: even index = intBitsToFloat(colIdx), odd = lVal
    {
        size_t nPairs = ilu.fwdColIdx.size();
        std::vector<float> packedFwd(nPairs * 2);
        for (size_t k = 0; k < nPairs; k++) {
            // Pack int32 colIdx as float bit pattern
            uint32_t bits = (uint32_t)(int32_t)ilu.fwdColIdx[k];
            memcpy(&packedFwd[2*k], &bits, sizeof(float));
            packedFwd[2*k + 1] = ilu.fwdLVal[k];
        }
        if (!uploadBuffer(packedFwd.data(), packedFwd.size() * sizeof(float),
                          iluFwdColBuf_, iluFwdColMem_))
        {
            std::cerr << "VulkanPreconditioner::initILU: failed to upload fwdCol+L\n";
            return false;
        }
    }

    // FIX #1: Upload sortedCells [n uints] to binding 9
    // sortedCells is needed by P2 compact-dispatch shader
    {
        if (!uploadBuffer(ilu.sortedCells.data(),
                          ilu.sortedCells.size() * sizeof(uint32_t),
                          iluSortedCellsBuf_, iluSortedCellsMem_))
        {
            std::cerr << "VulkanPreconditioner::initILU: failed to upload sortedCells\n";
            return false;
        }
    }

    // binding 8: bwdInt = {bwdRowPtr[n+1], bwdColIdx[NzBwd]} — int32 ONLY
    // FIX #3: bwdUVal extracted to separate binding 10 (no float bit-casting)
    {
        size_t nInts = ilu.bwdRowPtr.size() + ilu.bwdColIdx.size();  // (n+1) + NzBwd
        std::vector<uint8_t> raw(nInts * sizeof(int32_t));
        uint8_t* ptr = raw.data();
        memcpy(ptr, ilu.bwdRowPtr.data(), ilu.bwdRowPtr.size() * sizeof(int32_t));
        ptr += ilu.bwdRowPtr.size() * sizeof(int32_t);
        memcpy(ptr, ilu.bwdColIdx.data(), ilu.bwdColIdx.size() * sizeof(int32_t));
        if (!uploadBuffer(raw.data(), raw.size(), iluBwdIntBuf_, iluBwdIntMem_))
        {
            std::cerr << "VulkanPreconditioner::initILU: failed to upload bwdInt\n";
            return false;
        }
        // Save layout info for shader descriptor writes
        iluBwdRowPtrCount_  = (uint32_t)ilu.bwdRowPtr.size();
        iluBwdColIdxOffset_ = (uint32_t)(ilu.bwdRowPtr.size() * sizeof(int32_t));
    }

    // binding 10: bwdUVal [Nz_bwd] — pure float, eliminates intBitsToFloat hack
    {
        if (!uploadBuffer(ilu.bwdUVal.data(),
                          ilu.bwdUVal.size() * sizeof(float),
                          iluBwdUValBuf_, iluBwdUValMem_))
        {
            std::cerr << "VulkanPreconditioner::initILU: failed to upload bwdUVal\n";
            return false;
        }
    }

    // --- Step 3: Load shaders ---
    if (!loadShaderModule("shaders/precond_ilu_fwd.spv", iluFwdModule_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to load precond_ilu_fwd.spv\n";
        return false;
    }
    if (!loadShaderModule("shaders/precond_ilu_bwd.spv", iluBwdModule_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to load precond_ilu_bwd.spv\n";
        return false;
    }

    // --- Step 4: Create 11-binding DSL for ILU passes (P2 compact-dispatch) ---
    // Bindings: 0=lowerVals, 1=diag, 2=upperVals, 3=addr(lAddr+uAddr),
    //   4=cellColor, 5=vec, 6=fwdRowPtr, 7=fwdColL(packed),
    //   8=bwdInt(ro), 9=sortedCells(ro), 10=bwdUVal(ro)
    if (!createDescriptorSetLayout(11, iluDsl_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to create iluDsl\n";
        return false;
    }

    // Push constants: { uint currentColor, uint n, uint colorStart, uint colorCount } = 16 bytes
    if (!createComputePipeline(iluFwdModule_, iluDsl_, 16, iluFwdLayout_, iluFwdPipeline_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to create fwd pipeline\n";
        return false;
    }
    if (!createComputePipeline(iluBwdModule_, iluDsl_, 16, iluBwdLayout_, iluBwdPipeline_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to create bwd pipeline\n";
        return false;
    }

    // --- Step 5: Descriptor pool ---
    // Need up to nColors*2 sets per apply + some extra for external callers
    // FIX #2: 11 bindings per set (not 6)
    uint32_t nSets = std::max(32u, iluNColors_ * 4 + 8);
    if (!createDescriptorPool(nSets, 11, iluPool_))
    {
        std::cerr << "VulkanPreconditioner::initILU: failed to create ILU pool\n";
        return false;
    }

    iluInitialized_ = true;
    std::cout << "VulkanPreconditioner: ILU(0) initialized"
              << " n=" << iluN_
              << " nFaces=" << iluNFaces_
              << " nColors=" << iluNColors_
              << "\n";
    return true;
}


bool Foam::VulkanPreconditioner::applyILU(VK_BUFFER_RAW_TYPE bufX, VK_BUFFER_RAW_TYPE bufY)
{
    if (!iluInitialized_)
    {
        std::cerr << "VulkanPreconditioner::applyILU: not initialized\n";
        return false;
    }

    // Copy x → y first (y will be overwritten in-place during forward+backward)
    // We need a copy kernel or use y directly.
    // Strategy: write x into y via the vector buffer binding.
    // For simplicity, we'll do the copy on CPU side conceptually:
    // The caller should ensure bufY starts as a copy of bufX.
    // Actually, let's just use bufY as both input and output (in-place).
    // The caller must have copied bufX → bufY before calling.

    struct ILUPush { uint32_t currentColor; uint32_t n; uint32_t colorStart; uint32_t colorCount; };

    // Pre-allocate descriptor sets for all color levels (P1: single batch)
    uint32_t totalSets = iluNColors_ * 2;
    std::vector<VkDescriptorSet> allDS(totalSets);
    if (!allocateDescriptorSets(iluDsl_, iluPool_, totalSets, allDS.data()))
    {
        std::cerr << "VulkanPreconditioner::applyILU: alloc ds failed\n";
        return false;
    }
    for (uint32_t s = 0; s < totalSets; s++)
    {
        writeDescriptorsILU(allDS[s], iluLowerBuf_, iluDiagBuf_, iluUpperBuf_,
                            iluAddrBuf_, iluColorPtrBuf_, bufY);
    }

    // P1: Single command buffer with batched dispatches
    VkCommandBuffer cmd = ctx_.createCommandBuffer();

    // Forward pass: L*y = x (colors 0 .. nColors-1)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, iluFwdPipeline_);
    for (uint32_t c = 0; c < iluNColors_; c++)
    {
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            iluFwdLayout_, 0, 1, &allDS[c], 0, nullptr
        );
        ILUPush push = { c, iluN_, 0, iluN_ };
        vkCmdPushConstants(cmd, iluFwdLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (iluN_ + 63) / 64, 1, 1);  // P1: WG=64

        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Global barrier between forward and backward
    {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Backward pass: U*z = y (colors nColors-1 .. 0)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, iluBwdPipeline_);
    for (uint32_t c = 0; c < iluNColors_; c++)
    {
        uint32_t revC = iluNColors_ - 1 - c;
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            iluBwdLayout_, 0, 1, &allDS[iluNColors_ + c], 0, nullptr
        );
        ILUPush push = { revC, iluN_, 0, iluN_ };
        vkCmdPushConstants(cmd, iluBwdLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (iluN_ + 63) / 64, 1, 1);

        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    ctx_.submitCommandBuffer(cmd);
    vkFreeDescriptorSets(ctx_.device(), iluPool_, totalSets, allDS.data());
    return true;
}


bool Foam::VulkanPreconditioner::applyILUInto
(
    VkCommandBuffer cmd,
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY,
    VkDescriptorSet* dsFwd,
    VkDescriptorSet* dsBwd
)
{
    if (!iluInitialized_)
    {
        std::cerr << "VulkanPreconditioner::applyILUInto: not initialized\n";
        return false;
    }

    // Push constants: { uint currentColor, uint n, uint colorStart, uint colorCount } = 16 bytes
    // Bug fix: struct must have 4 fields to match shader expectation
    struct ILUPush { uint32_t currentColor; uint32_t n; uint32_t colorStart; uint32_t colorCount; };

    // --- Forward pass (color 0 → nColors-1) ---
    for (uint32_t c = 0; c < iluNColors_; c++)
    {
        writeDescriptorsILU(dsFwd[c], iluLowerBuf_, iluDiagBuf_, iluUpperBuf_,
                            iluAddrBuf_, iluColorPtrBuf_, bufY);

        // P1 version: dispatch n threads, shader filters by color
        // P2 optimization would use: ILUPush push = { c, iluN_, colorPtr[c], colorCount[c] };
        ILUPush push = { c, iluN_, 0, iluN_ };

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, iluFwdPipeline_);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            iluFwdLayout_, 0, 1, &dsFwd[c], 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, iluFwdLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
        );
        vkCmdDispatch(cmd, (iluN_ + 63) / 64, 1, 1);  // P1: WG=64

        // Barrier between color levels (within forward pass)
        if (c < iluNColors_ - 1)
        {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier
            (
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr
            );
        }
    }

    // Barrier between forward and backward
    {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier
        (
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
    }

    // --- Backward pass (color nColors-1 → 0) ---
    for (uint32_t c = 0; c < iluNColors_; c++)
    {
        uint32_t revC = iluNColors_ - 1 - c;

        writeDescriptorsILU(dsBwd[c], iluLowerBuf_, iluDiagBuf_, iluUpperBuf_,
                            iluAddrBuf_, iluColorPtrBuf_, bufY);

        // P1 version: dispatch n threads, shader filters by color
        ILUPush push = { revC, iluN_, 0, iluN_ };

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, iluBwdPipeline_);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            iluBwdLayout_, 0, 1, &dsBwd[c], 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, iluBwdLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
        );
        vkCmdDispatch(cmd, (iluN_ + 63) / 64, 1, 1);  // P1: WG=64

        // Barrier between color levels (within backward pass)
        if (c < iluNColors_ - 1)
        {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier
            (
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr
            );
        }
    }

    return true;
}


bool Foam::VulkanPreconditioner::allocILUDsl(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(iluDsl_, iluPool_, 1, ds);
}


void Foam::VulkanPreconditioner::freeILUDsl(VkDescriptorSet ds)
{
    if (ds != VK_NULL_HANDLE)
        vkFreeDescriptorSets(ctx_.device(), iluPool_, 1, &ds);
}


bool Foam::VulkanPreconditioner::allocDsl(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(diagDsl_, diagPool_, 1, ds);
}


void Foam::VulkanPreconditioner::freeDsl(VkDescriptorSet ds)
{
    if (ds != VK_NULL_HANDLE)
        vkFreeDescriptorSets(ctx_.device(), diagPool_, 1, &ds);
}


bool Foam::VulkanPreconditioner::allocBlockDsl(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(blockDsl_, blockPool_, 1, ds);
}


void Foam::VulkanPreconditioner::freeBlockDsl(VkDescriptorSet ds)
{
    if (ds != VK_NULL_HANDLE)
        vkFreeDescriptorSets(ctx_.device(), blockPool_, 1, &ds);
}


void Foam::VulkanPreconditioner::writeDescriptorsILU
(
    VkDescriptorSet ds,
    const VK_BUFFER_RAW_TYPE bufLower,
    const VK_BUFFER_RAW_TYPE bufDiag,
    const VK_BUFFER_RAW_TYPE bufUpper,
    const VK_BUFFER_RAW_TYPE bufAddr,
    const VK_BUFFER_RAW_TYPE bufColor,
    const VK_BUFFER_RAW_TYPE bufVec
)
{
    // P2: 11-binding DSL
    //   0=lowerVals, 1=diag, 2=upperVals, 3=addr, 4=cellColor, 5=vec,
    //   6=fwdRowPtr, 7=fwdColL(packed), 8=bwdInt(int-only),
    //   9=sortedCells, 10=bwdUVal(pure float)
    VkDescriptorBufferInfo info[11]{};
    info[0].buffer = VK_BUFFER_TO_HANDLE(bufLower);   info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = VK_BUFFER_TO_HANDLE(bufDiag);    info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
    info[2].buffer = VK_BUFFER_TO_HANDLE(bufUpper);   info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;
    info[3].buffer = VK_BUFFER_TO_HANDLE(bufAddr);    info[3].offset = 0; info[3].range = VK_WHOLE_SIZE;
    info[4].buffer = VK_BUFFER_TO_HANDLE(bufColor);   info[4].offset = 0; info[4].range = VK_WHOLE_SIZE;
    info[5].buffer = VK_BUFFER_TO_HANDLE(bufVec);    info[5].offset = 0; info[5].range = VK_WHOLE_SIZE;
    info[6].buffer = VK_BUFFER_TO_HANDLE(iluFwdRowPtrBuf_);  info[6].offset = 0; info[6].range = VK_WHOLE_SIZE;
    info[7].buffer = VK_BUFFER_TO_HANDLE(iluFwdColBuf_);     info[7].offset = 0; info[7].range = VK_WHOLE_SIZE;
    info[8].buffer = VK_BUFFER_TO_HANDLE(iluBwdIntBuf_);      info[8].offset = 0; info[8].range = VK_WHOLE_SIZE; // int-only
    info[9].buffer = VK_BUFFER_TO_HANDLE(iluSortedCellsBuf_); info[9].offset = 0; info[9].range = VK_WHOLE_SIZE;
    info[10].buffer = VK_BUFFER_TO_HANDLE(iluBwdUValBuf_);  info[10].offset = 0; info[10].range = VK_WHOLE_SIZE; // pure float

    VkWriteDescriptorSet writes[11]{};
    for (int i = 0; i < 11; i++)
    {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = ds;
        writes[i].dstBinding      = (uint32_t)i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &info[i];
    }
    vkUpdateDescriptorSets(ctx_.device(), 11, writes, 0, nullptr);
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Diagnostics
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void Foam::VulkanPreconditioner::printInfo() const
{
    std::cout << "VulkanPreconditioner Status:\n";
    std::cout << "  Diagonal (Jacobi): "
              << (initialized_ ? "OK" : "NOT INITIALIZED") << "\n";
    std::cout << "  Block-diagonal LU: "
              << (blockDiagInitialized_ ? "OK" : "NOT INITIALIZED") << "\n";
    if (blockDiagInitialized_)
    {
        std::cout << "    nBlocks=" << bdNBlocks_
                  << " blockSize=" << bdBlockSize_
                  << " n=" << bdN_
                  << " LU_MB=" << (float(blockLUSize_) / (1024*1024)) << "\n";
    }
    std::cout << "  Multi-color ILU(0): "
              << (iluInitialized_ ? "OK" : "NOT INITIALIZED") << "\n";
    if (iluInitialized_)
    {
        std::cout << "    n=" << iluN_
                  << " nFaces=" << iluNFaces_
                  << " nColors=" << iluNColors_ << "\n";
    }
    std::cout << "  Workgroup size: " << workgroupSize_ << "\n";
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//              Static CPU Utility: buildBlockDiagData
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VulkanPreconditioner::BlockDiagData
Foam::VulkanPreconditioner::buildBlockDiagData
(
    const float* matDiag,
    const float* upper,
    const int*   lAddr,
    const int*   uAddr,
    uint32_t     n,
    uint32_t     nFaces,
    uint32_t     blockSize
)
{
    BlockDiagData bd;
    bd.n         = n;
    bd.blockSize = blockSize;
    bd.nBlocks   = (n + blockSize - 1) / blockSize;

    uint32_t luTotal = bd.nBlocks * blockSize * blockSize;
    bd.blockLU.assign(luTotal, 0.0f);

    // 1. Fill each block with its dense sub-matrix
    //    Uniform partition: block b = cells [b*bs .. (b+1)*bs)
    //    On-diagonal: A[i][i] = matDiag[i]
    //    Off-diagonal from faces: if both lAddr[f] and uAddr[f] in same block

    for (uint32_t i = 0; i < n; i++)
    {
        uint32_t b  = i / blockSize;
        uint32_t li = i % blockSize;   // local row in block
        uint32_t luOff = b * blockSize * blockSize;
        // Diagonal element
        bd.blockLU[luOff + li * blockSize + li] = matDiag[i];
    }

    // Off-diagonal: use symmetric (upper = lower) assumption for DIC
    // DIC/DILU: upper[f] is the coefficient at (lAddr[f], uAddr[f])
    // For block extraction: include face if both cells in same block
    for (uint32_t f = 0; f < nFaces; f++)
    {
        uint32_t l = (uint32_t)lAddr[f];
        uint32_t u = (uint32_t)uAddr[f];
        uint32_t bl = l / blockSize;
        uint32_t bu = u / blockSize;

        if (bl != bu) continue;  // inter-block face: skip (Jacobi across blocks)

        uint32_t b    = bl;
        uint32_t lRow = l % blockSize;
        uint32_t uRow = u % blockSize;
        uint32_t luOff = b * blockSize * blockSize;

        float coeff = upper[f];  // typically negative

        // A[lRow][uRow] and A[uRow][lRow] (symmetric)
        bd.blockLU[luOff + lRow * blockSize + uRow] += coeff;
        bd.blockLU[luOff + uRow * blockSize + lRow] += coeff;
    }

    // 2. Dense LU factorization per block (in-place, Doolittle's algorithm)
    //    L diag = 1 (implicit), U diag stored
    for (uint32_t b = 0; b < bd.nBlocks; b++)
    {
        uint32_t luOff = b * blockSize * blockSize;

        // Actual block size for last partial block
        uint32_t actualBs = blockSize;
        if (b == bd.nBlocks - 1 && (n % blockSize) != 0)
            actualBs = n % blockSize;

        // Doolittle's LU factorization (in-place)
        for (uint32_t k = 0; k < actualBs; k++)
        {
            float pivot = bd.blockLU[luOff + k * blockSize + k];

            // Guard against zero pivot
            if (std::abs(pivot) < 1e-15f)
            {
                std::cerr << "VulkanPreconditioner::buildBlockDiagData: "
                          << "near-zero pivot at block=" << b << " k=" << k
                          << ", using 1.0 fallback\n";
                pivot = 1.0f;
                bd.blockLU[luOff + k * blockSize + k] = pivot;
            }

            // Compute L column (rows k+1..bs-1)
            for (uint32_t i = k + 1; i < actualBs; i++)
            {
                float factor = bd.blockLU[luOff + i * blockSize + k] / pivot;
                bd.blockLU[luOff + i * blockSize + k] = factor;  // L[i][k]

                // Update remaining sub-matrix (Schur complement)
                for (uint32_t j = k + 1; j < actualBs; j++)
                {
                    bd.blockLU[luOff + i * blockSize + j]
                        -= factor * bd.blockLU[luOff + k * blockSize + j];
                }
            }
        }
    }

    return bd;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//           Static CPU Utility: buildILUData (Graph Coloring + ILU(0))
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VulkanPreconditioner::ILUData
Foam::VulkanPreconditioner::buildILUData
(
    const float* matDiag,
    const float* upper,
    const int*   lAddr,
    const int*   uAddr,
    uint32_t     n,
    uint32_t     nFaces
)
{
    ILUData ilu;
    ilu.n      = n;
    ilu.nFaces = nFaces;

    // Allocate output arrays
    ilu.cellColor.resize(n, -1);
    ilu.iluDiag.assign(matDiag, matDiag + n);       // copy original diagonal
    ilu.iluLowerVals.assign(nFaces, 0.0f);          // L off-diagonal (initially = upper)
    ilu.iluUpperVals.assign(upper, upper + nFaces); // U off-diagonal (initially = upper)
    ilu.lAddr.assign(lAddr, lAddr + nFaces);
    ilu.uAddr.assign(uAddr, uAddr + nFaces);

    // =====================================================================
    // Step 1: Greedy Graph Coloring
    // =====================================================================
    // Build adjacency: for each cell, track neighbour colors.
    // Two cells are adjacent if they share a face.
    // Greedy: assign each cell the smallest color not used by neighbours.

    std::vector<std::vector<int>> adj(n);  // adjacency list
    for (uint32_t f = 0; f < nFaces; f++)
    {
        int lo = lAddr[f];
        int hi = uAddr[f];
        if (lo >= 0 && lo < (int)n && hi >= 0 && hi < (int)n)
        {
            adj[lo].push_back(hi);
            adj[hi].push_back(lo);
        }
    }

    std::vector<bool> neighborColorUsed;  // scratch per cell

    for (uint32_t i = 0; i < n; i++)
    {
        // Find max color among neighbours to size the marker array
        int maxCol = -1;
        for (int nb : adj[i])
        {
            if (ilu.cellColor[nb] > maxCol)
                maxCol = ilu.cellColor[nb];
        }

        neighborColorUsed.assign(maxCol + 2, false);
        for (int nb : adj[i])
        {
            if (ilu.cellColor[nb] >= 0)
                neighborColorUsed[ilu.cellColor[nb]] = true;
        }

        // Assign smallest available color
        int color = 0;
        while (color <= maxCol + 1 && neighborColorUsed[color]) color++;

        ilu.cellColor[i] = color;
    }

    // Count colors and build sorted cell array
    int maxColorFound = -1;
    for (uint32_t i = 0; i < n; i++)
        if (ilu.cellColor[i] > maxColorFound)
            maxColorFound = ilu.cellColor[i];

    ilu.nColors = (uint32_t)(maxColorFound + 1);

    // Build colorPtr and sortedCells
    std::vector<uint32_t> colorCount(ilu.nColors, 0);
    for (uint32_t i = 0; i < n; i++)
        colorCount[ilu.cellColor[i]]++;

    ilu.colorPtr.resize(ilu.nColors + 1);
    ilu.colorPtr[0] = 0;
    for (uint32_t c = 0; c < ilu.nColors; c++)
        ilu.colorPtr[c + 1] = ilu.colorPtr[c] + colorCount[c];

    // Fill sortedCells
    std::vector<uint32_t> colorTmpPtr = ilu.colorPtr;  // running write positions
    ilu.sortedCells.resize(n);
    for (uint32_t i = 0; i < n; i++)
    {
        uint32_t c = (uint32_t)ilu.cellColor[i];
        ilu.sortedCells[colorTmpPtr[c]] = i;
        colorTmpPtr[c]++;
    }

    // =====================================================================
    // Step 2: ILU(0) Factorization in Color Order (DILU-style)
    // =====================================================================
    //
    // For symmetric lduMatrix A = D + L + U^T where:
    //   diag[i] = A[i][i]  (stored in matDiag[])
    //   upper[f] = coefficient at (lAddr[f], uAddr[f]) for face f
    //   (the matrix is symmetric, so lower[f] = upper[f])
    //
    // ILU(0) computes A ≈ L*U where:
    //   L has unit diagonal + lower sparsity pattern
    //   U has non-unit diagonal + upper sparsity pattern
    //   Fill-in from the exact LU product is dropped.
    //
    // Algorithm (process cells in color-ordered sequence):
    //   For each cell i (in sorted order):
    //     1. Initialize U[i][i] = matDiag[i]
    //     2. For each neighbour j of i with cellColor[j] < cellColor[i]:
    //          a. L[i][j] = A[i][j] / U[j][j]
    //             (A[i][j] is the matrix entry at position (i,j))
    //          b. U[i][i] -= L[i][j] * A[j][i]
    //     3. For each neighbour j with cellColor[j] >= cellColor[i]:
    //          U[i][j] = A[i][j]  (keep original)
    //
    // Note on addressing: In lduMatrix format, face f connects owner=lAddr[f]
    // and neighbour=uAddr[f]. The matrix entry at (owner, neighbour) is upper[f].
    // For the symmetric case, (neighbour, owner) also has value upper[f].

    // Build per-cell neighbour list for efficient access
    std::vector<std::vector<uint32_t>> cellFaces(n);  // faces touching each cell
    for (uint32_t f = 0; f < nFaces; f++)
    {
        if ((uint32_t)lAddr[f] < n) cellFaces[(uint32_t)lAddr[f]].push_back(f);
        if ((uint32_t)uAddr[f] < n) cellFaces[(uint32_t)uAddr[f]].push_back(f);
    }

    // Process cells in color order (sortedCells is ordered by increasing color)
    for (uint32_t ci = 0; ci < n; ci++)
    {
        uint32_t i = ilu.sortedCells[ci];
        int myColor = ilu.cellColor[i];

        float uii = ilu.iluDiag[i];  // start with original diagonal

        // Iterate over all faces of cell i
        for (uint32_t fi : cellFaces[i])
        {
            int owner = lAddr[fi];
            int neigh = uAddr[fi];

            // Determine the other cell connected by this face
            int other = -1;
            bool iIsOwner = ((int)i == owner);
            if (iIsOwner)
                other = neigh;
            else if ((int)i == neigh)
                other = owner;
            else
                continue;  // this face doesn't connect to cell i (shouldn't happen)

            if (other < 0 || other >= (int)n) continue;

            int otherColor = ilu.cellColor[other];

            // Neighbour with LOWER color → contributes to L factor
            if (otherColor < myColor)
            {
                // A[i][other] = upper[fi] (matrix coefficient at (i, other))
                // Note: if i is owner, then (i, other) = (owner, neigh) → upper[fi]
                //       if i is neigh, then (i, other) = (neigh, owner) → also upper[fi] (symmetric)
                float a_ij = upper[fi];

                // L[i][other] = A[i][other] / U[other][other]
                float u_jj = ilu.iluDiag[(uint32_t)other];
                float lij = (std::abs(u_jj) > 1e-15f) ? (a_ij / u_jj) : 0.0f;

                // Store L coefficient in iluLowerVals
                // Face fi connects (owner=i, other=neigh) when iIsOwner,
                // or (owner=other, neigh=i) when !iIsOwner
                // We store L at face fi regardless — it represents L[i][other]
                ilu.iluLowerVals[fi] = lij;

                // A[other][i]: need to find the coefficient at (other, i)
                // Since matrix is symmetric, A[other][i] = A[i][other] = upper[fi]
                float a_ji = upper[fi];

                // Update U diagonal: U[i][i] -= L[i][other] * A[other][i]
                uii -= lij * a_ji;
            }
            // Neighbour with SAME or HIGHER color → keep as U factor (no change needed)
            // iluUpperVals[fi] already initialized to upper[fi] = A[i][other]
        }

        // Write back updated U diagonal
        ilu.iluDiag[i] = uii;

        // Guard against zero pivot (replace with 1.0 to avoid division by zero)
        if (std::abs(ilu.iluDiag[i]) < 1e-15f)
        {
            ilu.iluDiag[i] = 1.0f;
        }
    }

    // DISABLED Phase 1.1: DIC Symmetric Enhancement - Second Pass
    // Temporarily disabled due to conflict with P2. See testILU_mini.C comments.

    // P2 DISABLED: Same-color symmetric fill-in
    // Commenting out to restore stable baseline. P2 may cause CSR data inconsistency.
    /*
    // P2: Same-color symmetric fill-in (replaces DIC averaging)
    // For same-color faces where L=0, apply conservative fill-in
    {
        for (uint32_t f = 0; f < nFaces; f++)
        {
            int o = lAddr[f];
            int nb = uAddr[f];
            if (o < 0 || o >= (int)n || nb < 0 || nb >= (int)n) continue;

            int co = ilu.cellColor[(uint32_t)o];
            int cn = ilu.cellColor[(uint32_t)nb];

            if (co == cn && std::abs(ilu.iluLowerVals[f]) < 1e-30f)
            {
                float do_ = ilu.iluDiag[(uint32_t)o];
                float dnb = ilu.iluDiag[(uint32_t)nb];
                float a_of = upper[f];

                float maxBeta = 0.25f;
                if (std::abs(a_of) > 1e-30f && std::abs(do_) > 1e-15f && std::abs(dnb) > 1e-15f)
                {
                    float beta = std::min(maxBeta,
                        std::min(std::abs(do_)/std::abs(a_of),
                                 std::abs(dnb)/std::abs(a_of)) * maxBeta);
                    float fill = beta * a_of;
                    ilu.iluLowerVals[f] = fill;
                    ilu.iluUpperVals[f] = fill;
                    ilu.iluDiag[(uint32_t)o] -= fill * fill;
                    ilu.iluDiag[(uint32_t)nb] -= fill * fill;
                    if (std::abs(ilu.iluDiag[(uint32_t)o]) < 1e-15f) ilu.iluDiag[(uint32_t)o] = 1e-10f;
                    if (std::abs(ilu.iluDiag[(uint32_t)nb]) < 1e-15f) ilu.iluDiag[(uint32_t)nb] = 1e-10f;
                }
            }
        }
    }
    */

    // =====================================================================
    // Step 3: Build CSR row format for O(degree) GPU traversal (P1 opt)
    // =====================================================================
    // Forward: cell i as owner → collect {neighbour, L_coeff}
    // Backward: cell i as neighbour → collect {owner, U_coeff}
    {
        // Count entries per row
        std::vector<uint32_t> fwdCount(n, 0);
        std::vector<uint32_t> bwdCount(n, 0);
        for (uint32_t f = 0; f < nFaces; f++)
        {
            int ow = lAddr[f];
            int nb = uAddr[f];
            if (ow >= 0 && ow < (int)n) fwdCount[(uint32_t)ow]++;
            if (nb >= 0 && nb < (int)n) bwdCount[(uint32_t)nb]++;
        }

        // Build forward row pointers
        ilu.fwdRowPtr.resize(n + 1);
        ilu.fwdRowPtr[0] = 0;
        for (uint32_t i = 0; i < n; i++)
            ilu.fwdRowPtr[i + 1] = ilu.fwdRowPtr[i] + fwdCount[i];
        uint32_t nzFwd = ilu.fwdRowPtr[n];

        // Allocate and fill forward data
        ilu.fwdColIdx.resize(nzFwd, -1);
        ilu.fwdLVal.resize(nzFwd, 0.0f);
        std::vector<uint32_t> fwdTmpPtr = fwdCount; // reuse as write positions (prefix sum)
        for (uint32_t i = 0; i < n; i++) fwdTmpPtr[i] = ilu.fwdRowPtr[i];
        for (uint32_t f = 0; f < nFaces; f++)
        {
            int ow = lAddr[f];
            if (ow >= 0 && ow < (int)n)
            {
                uint32_t p = fwdTmpPtr[(uint32_t)ow]++;
                ilu.fwdColIdx[p] = uAddr[f];       // neighbour column
                ilu.fwdLVal[p]   = ilu.iluLowerVals[f];  // L coefficient at this face
            }
        }

        // Build backward row pointers
        ilu.bwdRowPtr.resize(n + 1);
        ilu.bwdRowPtr[0] = 0;
        for (uint32_t i = 0; i < n; i++)
            ilu.bwdRowPtr[i + 1] = ilu.bwdRowPtr[i] + bwdCount[i];
        uint32_t nzBwd = ilu.bwdRowPtr[n];

        // Allocate and fill backward data
        ilu.bwdColIdx.resize(nzBwd, -1);
        ilu.bwdUVal.resize(nzBwd, 0.0f);
        std::vector<uint32_t> bwdTmpPtr = bwdCount;
        for (uint32_t i = 0; i < n; i++) bwdTmpPtr[i] = ilu.bwdRowPtr[i];
        for (uint32_t f = 0; f < nFaces; f++)
        {
            int nb = uAddr[f];
            if (nb >= 0 && nb < (int)n)
            {
                uint32_t p = bwdTmpPtr[(uint32_t)nb]++;
                ilu.bwdColIdx[p] = lAddr[f];         // owner column
                ilu.bwdUVal[p]   = ilu.iluUpperVals[f];  // U coefficient at this face
            }
        }

        std::cout << "  ILU CSR: nzFwd=" << nzFwd << " nzBwd=" << nzBwd
                  << " (vs nFaces=" << nFaces << ")\n";
    }

    return ilu;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                          Internal Helpers
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanPreconditioner::loadShaderModule
(
    const char* spvPath,
    VkShaderModule& outModule
)
{
    std::ifstream file(spvPath, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "VulkanPreconditioner: cannot open " << spvPath << "\n";
        return false;
    }
    size_t sz = file.tellg();
    file.seekg(0);
    std::vector<char> code(sz);
    file.read(code.data(), sz);
    file.close();

    VkShaderModuleCreateInfo ci{};
    ci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode    = reinterpret_cast<const uint32_t*>(code.data());
    return vkCreateShaderModule(ctx_.device(), &ci, nullptr, &outModule) == VK_SUCCESS;
}


bool Foam::VulkanPreconditioner::createComputePipeline
(
    VkShaderModule shaderModule,
    VkDescriptorSetLayout dsl,
    uint32_t pushSize,
    VkPipelineLayout& outLayout,
    VkPipeline& outPipeline
)
{
    VkDevice dev = ctx_.device();

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size   = pushSize;

    VkPipelineLayoutCreateInfo lc{};
    lc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lc.setLayoutCount = 1;
    lc.pSetLayouts    = &dsl;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges    = &pcr;

    if (vkCreatePipelineLayout(dev, &lc, nullptr, &outLayout) != VK_SUCCESS)
        return false;

    VkPipelineShaderStageCreateInfo sc{};
    sc.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    sc.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    sc.module = shaderModule;
    sc.pName  = "main";

    VkComputePipelineCreateInfo ci{};
    ci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage  = sc;
    ci.layout = outLayout;

    return vkCreateComputePipelines
    (
        dev, VK_NULL_HANDLE, 1, &ci, nullptr, &outPipeline
    ) == VK_SUCCESS;
}


bool Foam::VulkanPreconditioner::createDescriptorSetLayout
(
    uint32_t nBindings,
    VkDescriptorSetLayout& outDsl
)
{
    std::vector<VkDescriptorSetLayoutBinding> b(nBindings);
    for (uint32_t i = 0; i < nBindings; i++)
    {
        b[i].binding         = i;
        b[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = nBindings;
    ci.pBindings    = b.data();
    return vkCreateDescriptorSetLayout(ctx_.device(), &ci, nullptr, &outDsl) == VK_SUCCESS;
}


bool Foam::VulkanPreconditioner::createDescriptorPool
(
    uint32_t nSets,
    uint32_t nBindingsPerSet,
    VkDescriptorPool& outPool
)
{
    VkDescriptorPoolSize ps{};
    ps.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = nSets * nBindingsPerSet;

    VkDescriptorPoolCreateInfo ci{};
    ci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets       = nSets;
    ci.poolSizeCount = 1;
    ci.pPoolSizes    = &ps;
    ci.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;

    return vkCreateDescriptorPool(ctx_.device(), &ci, nullptr, &outPool) == VK_SUCCESS;
}


bool Foam::VulkanPreconditioner::allocateDescriptorSets
(
    VkDescriptorSetLayout dsl,
    VkDescriptorPool pool,
    uint32_t nSets,
    VkDescriptorSet* outSets
)
{
    VkDescriptorSetAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool     = pool;
    ai.descriptorSetCount = nSets;
    ai.pSetLayouts        = &dsl;
    return vkAllocateDescriptorSets(ctx_.device(), &ai, outSets) == VK_SUCCESS;
}


void Foam::VulkanPreconditioner::writeDescriptors2
(
    VkDescriptorSet ds,
    const VK_BUFFER_RAW_TYPE buf0,
    const VK_BUFFER_RAW_TYPE buf1
)
{
    VkDescriptorBufferInfo info[2]{};
    info[0].buffer = VK_BUFFER_TO_HANDLE(buf0); info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = VK_BUFFER_TO_HANDLE(buf1); info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[2]{};
    for (int i = 0; i < 2; i++)
    {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = ds;
        writes[i].dstBinding      = (uint32_t)i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &info[i];
    }
    vkUpdateDescriptorSets(ctx_.device(), 2, writes, 0, nullptr);
}


void Foam::VulkanPreconditioner::writeDescriptors3
(
    VkDescriptorSet ds,
    const VK_BUFFER_RAW_TYPE buf0,
    const VK_BUFFER_RAW_TYPE buf1,
    const VK_BUFFER_RAW_TYPE buf2
)
{
    VkDescriptorBufferInfo info[3]{};
    info[0].buffer = VK_BUFFER_TO_HANDLE(buf0); info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = VK_BUFFER_TO_HANDLE(buf1); info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
    info[2].buffer = VK_BUFFER_TO_HANDLE(buf2); info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; i++)
    {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = ds;
        writes[i].dstBinding      = (uint32_t)i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &info[i];
    }
    vkUpdateDescriptorSets(ctx_.device(), 3, writes, 0, nullptr);
}


bool Foam::VulkanPreconditioner::uploadBuffer
(
    const void* data,
    VkDeviceSize size,
    VkBuffer& outBuf,
    VkDeviceMemory& outMem
)
{
    VkDevice dev = ctx_.device();

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size  = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
             | VK_BUFFER_USAGE_TRANSFER_DST_BIT
             | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(dev, &bi, nullptr, &outBuf) != VK_SUCCESS) return false;

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, outBuf, &mr);

    VkPhysicalDeviceMemoryProperties mp = ctx_.memProps();

    // Prefer HOST_VISIBLE | HOST_COHERENT for simplicity (avoids staging)
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mt = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    {
        if ((mr.memoryTypeBits & (1u << i))
         && (mp.memoryTypes[i].propertyFlags & flags) == flags)
        {
            mt = i;
            break;
        }
    }
    if (mt == ~0u)
    {
        // Fallback: any compatible type
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        {
            if (mr.memoryTypeBits & (1u << i))
            {
                mt = i;
                break;
            }
        }
    }
    if (mt == ~0u)
    {
        vkDestroyBuffer(dev, outBuf, nullptr);
        outBuf = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize  = mr.size;
    ai.memoryTypeIndex = mt;

    if (vkAllocateMemory(dev, &ai, nullptr, &outMem) != VK_SUCCESS)
    {
        vkDestroyBuffer(dev, outBuf, nullptr);
        outBuf = VK_NULL_HANDLE;
        return false;
    }
    vkBindBufferMemory(dev, outBuf, outMem, 0);

    // Upload data
    void* mapped;
    vkMapMemory(dev, outMem, 0, size, 0, &mapped);
    std::memcpy(mapped, data, (size_t)size);
    vkUnmapMemory(dev, outMem);

    return true;
}


void Foam::VulkanPreconditioner::destroyBuffer
(
    VkBuffer& buf,
    VkDeviceMemory& mem
)
{
    VkDevice dev = ctx_.device();
    if (buf != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(dev, buf, nullptr);
        buf = VK_NULL_HANDLE;
    }
    if (mem != VK_NULL_HANDLE)
    {
        vkFreeMemory(dev, mem, nullptr);
        mem = VK_NULL_HANDLE;
    }
}


// Legacy helpers for backward compatibility
bool Foam::VulkanPreconditioner::loadModule(const char* spvPath)
{
    return loadShaderModule(spvPath, diagModule_);
}

bool Foam::VulkanPreconditioner::createPipeline
(
    VkDescriptorSetLayout dsl,
    uint32_t pushSize
)
{
    return createComputePipeline(diagModule_, dsl, pushSize, diagLayout_, diagPipeline_);
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
