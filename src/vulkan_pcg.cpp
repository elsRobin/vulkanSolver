/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanPCG.C — GPU Preconditioned Conjugate Gradient Solver

  Two solve modes:
    - Multi-dispatch (Phase 1): separate SpMV, BLAS, precond dispatches
    - Single-kernel (Phase 2): entire PCG loop in pcg_kernel.comp

  FIX NOTES (2026-05):
  - Eliminated GPU→CPU→GPU roundtrips in SpMV via multiplyGpuDirect+blas_copy.
  - Added gSumProd MPI support for parallel runs.
  - Unified multi-dispatch dot product path: all dot products go through
    GPU BLAS (blas_.dot/nrm2) → scalar MPI (globalDotProduct). Eliminated
    per-iteration full-vector downloads that existed in the gSumProdFieldCb_
    callback path. Now matches VulkanPBiCG's optimized strategy.

  PCG_KERNEL NOTES (2026-05):
  - Single-kernel mode runs entire PCG loop in one dispatch.
  - Only 1 CPU-GPU sync per solve (info buffer readback).
  - In serial mode: truly zero CPU intervention during iterations.
  - In MPI mode: dot products still need CPU-side MPI_Allreduce,
    so single-kernel mode is NOT used for parallel runs
    (falls back to multi-dispatch automatically).

\*---------------------------------------------------------------------------*/

#include "vulkan_pcg.hpp"
#include "vulkan_solver.hpp"
#include "vulkan_mpi.hpp"
#include <iostream>
#include <cmath>
#include <cstring>

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{

// Push constant struct matching pcg_kernel.comp layout (32 bytes)
struct PCGPushConstants
{
    uint32_t nCells;
    uint32_t maxIterations;
    uint32_t minIterations;
    uint32_t nWorkgroups;
    float    tolerance;
    float    relTolerance;
    float    diagMin;
    float    normFactor;
};

// Info buffer struct matching pcg_kernel.comp output layout
struct PCGInfo
{
    uint32_t iterations;
    uint32_t converged;
    float    finalResidual;
    float    residualRatio;
};

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

VulkanPCG::VulkanPCG
(
    const VulkanComputeContext& ctx,
    VulkanSpMV&               spmv,
    VulkanBLAS&               blas,
    VulkanPreconditioner&     precond,
    const Config&              cfg
)
:
    ctx_(ctx),
    spmv_(spmv),
    blas_(blas),
    precond_(precond),
    config_(cfg),
    nCells_(0),
    initialized_(false),
    mpiComm_(0),
    gSumProdScalarCb_(nullptr),
    halo_(nullptr),
    pcgModule_(VK_NULL_HANDLE),
    pcgPipeline_(VK_NULL_HANDLE),
    pcgLayout_(VK_NULL_HANDLE),
    pcgDsl_(VK_NULL_HANDLE),
    pcgDescPool_(VK_NULL_HANDLE),
    pcgDescSet_(VK_NULL_HANDLE),
    bufCsrRowPtr_(),
    bufCsrColIdx_(),
    bufCsrValues_(),
    bufDotPartial_(),
    bufDotResult_(),
    bufAtomicCtr_(),
    bufInfo_(),
    singleKernelReady_(false),
    pcgNWorkgroups_(0)
{}


VulkanPCG::~VulkanPCG()
{
    destroy();
}


// * * * * * * * * * * * * * * * * Initialization  * * * * * * * * * * * * * //

bool VulkanPCG::createDeviceBuffer(VkBuffer& buf, VkDeviceSize size)
{
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();
    return buf.create
    (
        ctx_.device(),
        memProps,
        size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
      | VK_BUFFER_USAGE_TRANSFER_DST_BIT
      | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );
}


bool VulkanPCG::ensureStagingSize(VkDeviceSize requiredSize)
{
    if (stageBuf_.isValid() && stageBuf_.size() >= requiredSize)
        return true;

    if (stageBuf_.isValid())
        stageBuf_.destroy();

    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();
    return stageBuf_.createStaging
    (
        ctx_.device(),
        memProps,
        requiredSize
    );
}


bool VulkanPCG::uploadToBuffer
(
    VkBuffer&     devBuf,
    const float*  data,
    uint32_t      n
)
{
    VkDeviceSize sz = n * sizeof(float);
    if (!ensureStagingSize(sz))
        return false;

    if (!stageBuf_.map(0, sz))
        return false;
    stageBuf_.upload(data, sz);
    stageBuf_.unmap();

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    VkBufferCopy copyRegion = {0, 0, sz};
    // Cross-platform: use VK_BUFFER_TO_HANDLE macro
    vkCmdCopyBuffer(cmd, VK_BUFFER_TO_HANDLE(stageBuf_), VK_BUFFER_TO_HANDLE(devBuf), 1, &copyRegion);
    ctx_.submitCommandBuffer(cmd);
    return true;
}


bool VulkanPCG::downloadFromBuffer
(
    VkBuffer&     devBuf,
    float*        data,
    uint32_t      n
)
{
    VkDeviceSize sz = n * sizeof(float);
    if (!ensureStagingSize(sz))
        return false;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    VkBufferCopy copyRegion = {0, 0, sz};
    // Cross-platform: use VK_BUFFER_TO_HANDLE macro
    vkCmdCopyBuffer(cmd, VK_BUFFER_TO_HANDLE(devBuf), VK_BUFFER_TO_HANDLE(stageBuf_), 1, &copyRegion);
    ctx_.submitCommandBuffer(cmd);

    if (!stageBuf_.map(0, sz))
        return false;
    stageBuf_.download(data, sz);
    stageBuf_.unmap();

    return true;
}


// * * * * * * * * * * * * * * * MPI Helpers  * * * * * * * * * * * * * * * //

float VulkanPCG::computeNormFactor
(
    const float* source,
    uint32_t     n
) const
{
    float maxSrc = 0.0f;
    for (uint32_t i = 0; i < n; i++)
    {
        float absVal = std::abs(source[i]);
        if (absVal > maxSrc) maxSrc = absVal;
    }

    float globalMax = VulkanMPI::gMax(maxSrc, mpiComm_);

    if (globalMax < 1e-15f) globalMax = 1.0f;
    return globalMax;
}


float VulkanPCG::globalDotProduct(float localDot) const
{
    if (gSumProdScalarCb_)
        return gSumProdScalarCb_(localDot, mpiComm_);

    return VulkanMPI::gSumProd(localDot, mpiComm_);
}


void VulkanPCG::setGSumProdScalarCallback(GSumProdScalarCallback cb)
{
    gSumProdScalarCb_ = cb;
}


bool VulkanPCG::isParallel() const
{
    if (gSumProdScalarCb_)
        return true;
    return VulkanMPI::isParallel();
}


// * * * * * * * * * * * * * * Buffer Init / Destroy  * * * * * * * * * * //

bool VulkanPCG::initialize(uint32_t nCells)
{
    if (initialized_)
        destroy();

    nCells_ = nCells;
    VkDeviceSize bufSize = nCells * sizeof(float);

    if (!createDeviceBuffer(bufPsi_,   bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufSource_, bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufDiag_,   bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufP_,      bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufW_,     bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufR_,      bufSize)) { destroy(); return false; }

    if (!ensureStagingSize(bufSize))             { destroy(); return false; }

    // Number of workgroups for single-kernel dispatch
    pcgNWorkgroups_ = (nCells + 255) / 256;

    // Initialize single-kernel pipeline if requested
    if (config_.useSingleKernel && !isParallel())
    {
        initSingleKernel();
    }

    initialized_ = true;
    return true;
}


void VulkanPCG::destroy()
{
    // Destroy multi-dispatch buffers
    bufPsi_.destroy();
    bufSource_.destroy();
    bufDiag_.destroy();
    bufP_.destroy();
    bufW_.destroy();
    bufR_.destroy();
    stageBuf_.destroy();

    // Destroy single-kernel resources
    destroySingleKernel();

    nCells_ = 0;
    initialized_ = false;
}


// * * * * * * * * * * * * * Single-Kernel Mode  * * * * * * * * * * * * * * //

bool VulkanPCG::initSingleKernel()
{
    if (singleKernelReady_)
        return true;

    // Load pcg_kernel.spv
    // NOTE: In a real build, this would use the embedded SPIR-V or
    // a configurable path. For now, look in standard locations.
    const char* spvPaths[] = {
        "shaders/pcg_kernel.spv",
        "pcg_kernel.spv",
        "../shaders/pcg_kernel.spv"
    };

    std::vector<char> spvCode;
    bool found = false;
    for (const char* path : spvPaths)
    {
        FILE* f = fopen(path, "rb");
        if (f)
        {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            spvCode.resize(sz);
            fread(spvCode.data(), 1, sz, f);
            fclose(f);
            found = true;
            if (config_.verbose)
                std::cout << "  PCG: Loaded pcg_kernel.spv from " << path << std::endl;
            break;
        }
    }

    if (!found)
    {
        if (config_.verbose)
            std::cout << "  PCG: pcg_kernel.spv not found, "
                      << "falling back to multi-dispatch mode" << std::endl;
        singleKernelReady_ = false;
        return false;
    }

    VkDevice device = ctx_.device();

    // Create shader module
    VkShaderModuleCreateInfo smci = {};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spvCode.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(spvCode.data());

    if (vkCreateShaderModule(device, &smci, nullptr, &pcgModule_) != VK_SUCCESS)
    {
        std::cerr << "  PCG: Failed to create pcg_kernel shader module" << std::endl;
        singleKernelReady_ = false;
        return false;
    }

    // Descriptor set layout: 13 storage buffer bindings
    VkDescriptorSetLayoutBinding bindings[13] = {};
    VkDescriptorBindingFlags flags[13] = {};
    for (int i = 0; i < 13; i++)
    {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        flags[i] = 0;
    }

    // dot_partial and dot_result need coherent access
    flags[9] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;  // may not be needed
    flags[10] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;

    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {};
    bfci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bfci.bindingCount = 13;
    bfci.pBindingFlags = flags;

    VkDescriptorSetLayoutCreateInfo dslci = {};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.pNext = &bfci;
    dslci.bindingCount = 13;
    dslci.pBindings = bindings;

    if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &pcgDsl_) != VK_SUCCESS)
    {
        std::cerr << "  PCG: Failed to create pcg descriptor set layout" << std::endl;
        destroySingleKernel();
        return false;
    }

    // Pipeline layout (push constants + descriptor set)
    VkPushConstantRange pcr = {};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PCGPushConstants);

    VkPipelineLayoutCreateInfo plci = {};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &pcgDsl_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;

    if (vkCreatePipelineLayout(device, &plci, nullptr, &pcgLayout_) != VK_SUCCESS)
    {
        std::cerr << "  PCG: Failed to create pcg pipeline layout" << std::endl;
        destroySingleKernel();
        return false;
    }

    // Compute pipeline
    VkComputePipelineCreateInfo cpci = {};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = pcgModule_;
    cpci.stage.pName = "main";
    cpci.layout = pcgLayout_;

    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pcgPipeline_) != VK_SUCCESS)
    {
        std::cerr << "  PCG: Failed to create pcg compute pipeline" << std::endl;
        destroySingleKernel();
        return false;
    }

    singleKernelReady_ = true;
    if (config_.verbose)
        std::cout << "  PCG: Single-kernel pipeline initialized" << std::endl;
    return true;
}


void VulkanPCG::destroySingleKernel()
{
    VkDevice device = ctx_.device();

    if (pcgPipeline_ != VK_NULL_HANDLE)
        vkDestroyPipeline(device, pcgPipeline_, nullptr);
    pcgPipeline_ = VK_NULL_HANDLE;

    if (pcgLayout_ != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(device, pcgLayout_, nullptr);
    pcgLayout_ = VK_NULL_HANDLE;

    if (pcgDsl_ != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device, pcgDsl_, nullptr);
    pcgDsl_ = VK_NULL_HANDLE;

    if (pcgDescPool_ != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(device, pcgDescPool_, nullptr);
    pcgDescPool_ = VK_NULL_HANDLE;

    if (pcgModule_ != VK_NULL_HANDLE)
        vkDestroyShaderModule(device, pcgModule_, nullptr);
    pcgModule_ = VK_NULL_HANDLE;

    bufCsrRowPtr_.destroy();
    bufCsrColIdx_.destroy();
    bufCsrValues_.destroy();
    bufDotPartial_.destroy();
    bufDotResult_.destroy();
    bufAtomicCtr_.destroy();
    bufInfo_.destroy();

    pcgDescSet_ = VK_NULL_HANDLE;
    singleKernelReady_ = false;
}


bool VulkanPCG::uploadCSRData
(
    const int*   rowPtr,
    const int*   colIdx,
    const float* values,
    uint32_t     nCells,
    uint32_t     nNonZeros
)
{
    VkDevice device = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    // Create CSR buffers
    VkDeviceSize rpSize = (nCells + 1) * sizeof(int);
    VkDeviceSize ciSize = nNonZeros * sizeof(int);
    VkDeviceSize vSize  = nNonZeros * sizeof(float);

    if (!bufCsrRowPtr_.create(device, memProps, rpSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return false;
    if (!bufCsrColIdx_.create(device, memProps, ciSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return false;
    if (!bufCsrValues_.create(device, memProps, vSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return false;

    // Dot partial sums buffer (nWorkgroups floats)
    VkDeviceSize dpSize = pcgNWorkgroups_ * sizeof(float);
    if (!bufDotPartial_.create(device, memProps, dpSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Dot result buffer (1 float, host-visible)
    if (!bufDotResult_.create(device, memProps, sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Atomic counter buffer (1 uint)
    if (!bufAtomicCtr_.create(device, memProps, sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Info output buffer (host-visible)
    if (!bufInfo_.create(device, memProps, sizeof(PCGInfo),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Upload CSR data via staging
    // Use the shared stageBuf_ (ensure it's large enough)
    // RowPtr
    if (!ensureStagingSize(rpSize)) return false;
    if (!stageBuf_.map(0, rpSize)) return false;
    stageBuf_.upload(rowPtr, rpSize);
    stageBuf_.unmap();
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy cr = {0, 0, rpSize};
        // Cross-platform: use VK_BUFFER_TO_HANDLE macro
        vkCmdCopyBuffer(cmd, VK_BUFFER_TO_HANDLE(stageBuf_), VK_BUFFER_TO_HANDLE(bufCsrRowPtr_), 1, &cr);
        ctx_.submitCommandBuffer(cmd);
    }

    // ColIdx
    if (!ensureStagingSize(ciSize)) return false;
    if (!stageBuf_.map(0, ciSize)) return false;
    stageBuf_.upload(colIdx, ciSize);
    stageBuf_.unmap();
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy cr = {0, 0, ciSize};
        // Cross-platform: use VK_BUFFER_TO_HANDLE macro
        vkCmdCopyBuffer(cmd, VK_BUFFER_TO_HANDLE(stageBuf_), VK_BUFFER_TO_HANDLE(bufCsrColIdx_), 1, &cr);
        ctx_.submitCommandBuffer(cmd);
    }

    // Values
    if (!ensureStagingSize(vSize)) return false;
    if (!stageBuf_.map(0, vSize)) return false;
    stageBuf_.upload(values, vSize);
    stageBuf_.unmap();
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy cr = {0, 0, vSize};
        // Cross-platform: use VK_BUFFER_TO_HANDLE macro
        vkCmdCopyBuffer(cmd, VK_BUFFER_TO_HANDLE(stageBuf_), VK_BUFFER_TO_HANDLE(bufCsrValues_), 1, &cr);
        ctx_.submitCommandBuffer(cmd);
    }

    // Initialize atomic counter to nWorkgroups
    if (bufAtomicCtr_.map(0, sizeof(uint32_t)))
    {
        uint32_t initCtr = pcgNWorkgroups_;
        bufAtomicCtr_.upload(&initCtr, sizeof(uint32_t));
        bufAtomicCtr_.unmap();
    }

    // Create descriptor pool and set
    VkDescriptorPoolSize dps = {};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 13;

    VkDescriptorPoolCreateInfo dpci = {};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;

    if (vkCreateDescriptorPool(device, &dpci, nullptr, &pcgDescPool_) != VK_SUCCESS)
        return false;

    VkDescriptorSetAllocateInfo dsai = {};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pcgDescPool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pcgDsl_;

    if (vkAllocateDescriptorSets(device, &dsai, &pcgDescSet_) != VK_SUCCESS)
        return false;

    // Write descriptor set bindings
    VkDescriptorBufferInfo bufInfos[13] = {};
    // 0: psi, 1: source, 2: diag, 3: p, 4: w, 5: r
    // Cross-platform: use VK_BUFFER_TO_HANDLE macro
    bufInfos[0].buffer = VK_BUFFER_TO_HANDLE(bufPsi_);     bufInfos[0].offset = 0; bufInfos[0].range = nCells * sizeof(float);
    bufInfos[1].buffer = VK_BUFFER_TO_HANDLE(bufSource_);  bufInfos[1].offset = 0; bufInfos[1].range = nCells * sizeof(float);
    bufInfos[2].buffer = VK_BUFFER_TO_HANDLE(bufDiag_);    bufInfos[2].offset = 0; bufInfos[2].range = nCells * sizeof(float);
    bufInfos[3].buffer = VK_BUFFER_TO_HANDLE(bufP_);       bufInfos[3].offset = 0; bufInfos[3].range = nCells * sizeof(float);
    bufInfos[4].buffer = VK_BUFFER_TO_HANDLE(bufW_);       bufInfos[4].offset = 0; bufInfos[4].range = nCells * sizeof(float);
    bufInfos[5].buffer = VK_BUFFER_TO_HANDLE(bufR_);       bufInfos[5].offset = 0; bufInfos[5].range = nCells * sizeof(float);
    // 6: csr_rowPtr, 7: csr_colIdx, 8: csr_values
    bufInfos[6].buffer = VK_BUFFER_TO_HANDLE(bufCsrRowPtr_); bufInfos[6].offset = 0; bufInfos[6].range = rpSize;
    bufInfos[7].buffer = VK_BUFFER_TO_HANDLE(bufCsrColIdx_); bufInfos[7].offset = 0; bufInfos[7].range = ciSize;
    bufInfos[8].buffer = VK_BUFFER_TO_HANDLE(bufCsrValues_); bufInfos[8].offset = 0; bufInfos[8].range = vSize;
    // 9: dot_partial, 10: dot_result, 11: atomic_counter, 12: info
    bufInfos[9].buffer  = VK_BUFFER_TO_HANDLE(bufDotPartial_); bufInfos[9].offset  = 0; bufInfos[9].range  = dpSize;
    bufInfos[10].buffer = VK_BUFFER_TO_HANDLE(bufDotResult_);  bufInfos[10].offset = 0; bufInfos[10].range = sizeof(float);
    bufInfos[11].buffer = VK_BUFFER_TO_HANDLE(bufAtomicCtr_);  bufInfos[11].offset = 0; bufInfos[11].range = sizeof(uint32_t);
    bufInfos[12].buffer = VK_BUFFER_TO_HANDLE(bufInfo_);       bufInfos[12].offset = 0; bufInfos[12].range = sizeof(PCGInfo);

    VkWriteDescriptorSet wd[13] = {};
    for (int i = 0; i < 13; i++)
    {
        wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wd[i].dstSet = pcgDescSet_;
        wd[i].dstBinding = i;
        wd[i].descriptorCount = 1;
        wd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wd[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(device, 13, wd, 0, nullptr);

    if (config_.verbose)
        std::cout << "  PCG: CSR data uploaded, descriptor set bound" << std::endl;
    return true;
}


bool VulkanPCG::initializeCSR
(
    const int*   rowPtr,
    const int*   colIdx,
    const float* values,
    uint32_t     nCells,
    uint32_t     nNonZeros
)
{
    if (!singleKernelReady_)
    {
        if (!initSingleKernel())
            return false;
    }
    return uploadCSRData(rowPtr, colIdx, values, nCells, nNonZeros);
}


// * * * * * * * * * * Single-Kernel Solve * * * * * * * * * * * * * * * * //

VulkanPCG::Result VulkanPCG::solveSingleKernel
(
    float*       psi,
    const float* source,
    const float* diag,
    uint32_t     nCells
)
{
    Result result = {false, 0, 0.0f, 0.0f, 1.0f};

    if (!singleKernelReady_ || !pcgDescSet_)
        return result;

    // Upload psi, source, diag
    uploadToBuffer(bufPsi_,    psi,    nCells);
    uploadToBuffer(bufSource_, source, nCells);
    uploadToBuffer(bufDiag_,   diag,   nCells);

    // Compute normFactor (on CPU, then pass as push constant)
    float normFactor = computeNormFactor(source, nCells);

    // Initialize atomic counter
    if (bufAtomicCtr_.map(0, sizeof(uint32_t)))
    {
        uint32_t initCtr = pcgNWorkgroups_;
        bufAtomicCtr_.upload(&initCtr, sizeof(uint32_t));
        bufAtomicCtr_.unmap();
    }

    // Zero info buffer
    if (bufInfo_.map(0, sizeof(PCGInfo)))
    {
        PCGInfo zeroInfo = {0, 0, 0.0f, 0.0f};
        bufInfo_.upload(&zeroInfo, sizeof(PCGInfo));
        bufInfo_.unmap();
    }

    // Setup push constants
    PCGPushConstants pc = {};
    pc.nCells        = nCells;
    pc.maxIterations = config_.maxIterations;
    pc.minIterations = config_.minIterations;
    pc.nWorkgroups   = pcgNWorkgroups_;
    pc.tolerance     = config_.tolerance;
    pc.relTolerance  = config_.relTolerance;
    pc.diagMin       = config_.diagMin;
    pc.normFactor    = normFactor;

    // Create command buffer, bind pipeline, dispatch, submit
    VkCommandBuffer cmd = ctx_.createCommandBuffer();

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pcgPipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            pcgLayout_, 0, 1, &pcgDescSet_, 0, nullptr);
    vkCmdPushConstants(cmd, pcgLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);

    // Memory barrier to ensure buffer uploads are visible
    VkMemoryBarrier mb = {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    vkCmdDispatch(cmd, pcgNWorkgroups_, 1, 1);

    // Barrier to ensure shader writes are visible for host readback
    VkMemoryBarrier mb2 = {};
    mb2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb2.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb2, 0, nullptr, 0, nullptr);

    ctx_.submitCommandBuffer(cmd);

    // Read back info
    PCGInfo info = {0, 0, 0.0f, 0.0f};
    if (bufInfo_.map(0, sizeof(PCGInfo)))
    {
        bufInfo_.download(&info, sizeof(PCGInfo));
        bufInfo_.unmap();
    }

    result.iterations    = info.iterations;
    result.converged     = (info.converged != 0);
    result.finalResidual = info.finalResidual;
    result.residualRatio = info.residualRatio;

    // Compute initial residual for reporting
    // (shader doesn't write it to info buffer; compute here)
    float initResid = result.finalResidual / (result.residualRatio + 1e-30f);
    result.initialResidual = initResid;

    if (config_.verbose)
    {
        std::cout << "  PCG [single-kernel]: " << result.iterations << " iters"
                  << ", residual = " << result.finalResidual
                  << (result.converged ? " [CONVERGED]" : " [NOT CONVERGED]")
                  << std::endl;
    }

    // Download final solution
    downloadFromBuffer(bufPsi_, psi, nCells);

    return result;
}


// * * * * * * * * * Multi-Dispatch Solve  * * * * * * * * * * * * * * * * //

VulkanPCG::Result VulkanPCG::solve
(
    float*       psi,
    const float* source,
    const float* diag,
    uint32_t     nCells
)
{
    // Auto-select mode:
    // - Single-kernel mode: only in serial (no MPI), and when pipeline is ready
    // - Multi-dispatch mode: always available, required for MPI parallel runs
    if (config_.useSingleKernel && singleKernelReady_ && !isParallel())
    {
        return solveSingleKernel(psi, source, diag, nCells);
    }

    // === Multi-dispatch fallback (Phase 1) ===
    Result result = {false, 0, 0.0f, 0.0f, 1.0f};

    if (!initialized_ || nCells != nCells_)
    {
        if (!initialize(nCells))
            return result;
    }

    uploadToBuffer(bufPsi_,    psi,    nCells);
    uploadToBuffer(bufSource_, source, nCells);
    uploadToBuffer(bufDiag_,   diag,   nCells);

    // Step 1: w = A * psi
    spmv_.uploadPsi(psi, nCells);
    spmv_.multiplyGpuDirect(nCells);
    blas_.copy(spmv_.getApsiBuf(), bufW_, nCells);

    // Step 2: r = source - w
    blas_.copy(bufSource_, bufR_, nCells);
    blas_.axpy(bufW_, bufR_, nCells, -1.0f);

    float normFactor = computeNormFactor(source, nCells);

    // --- Compute initial residual using GPU dot ---
    // Unified path: GPU dot → scalar MPI, regardless of callback type.
    // gSumProdFieldCb_ is not used here because the gSumProd function
    // is semantically sum(a*b) followed by gSum, which equals dot(a,b)
    // on the local partition — exactly what blas_.dot computes.
    float initResidDot = 0.0f;
    blas_.dot(bufR_, bufR_, nCells, initResidDot);
    float initResid = std::sqrt(globalDotProduct(initResidDot)) / normFactor;
    result.initialResidual = initResid;
    result.finalResidual  = initResid;

    if (config_.verbose)
    {
        std::cout << "  PCG [multi-dispatch]: Initial residual = " << initResid << std::endl;
    }

    if (initResid < config_.tolerance)
    {
        result.converged = true;
        result.iterations = 0;
        result.residualRatio = 1.0f;
        downloadFromBuffer(bufPsi_, psi, nCells);
        return result;
    }

    float wArA    = 0.0f;
    float wArAold = 1.0f;

    for (uint32_t iter = 0; iter < config_.maxIterations; iter++)
    {
        result.iterations = iter + 1;

        // (a) Precondition: w = M^-1 * r
        if (config_.precondType == PRECOND_ILU && precond_.isILUValid())
        {
            // Multi-color ILU(0): copy r → w, then ILU in-place on w
            blas_.copy(bufR_, bufW_, nCells);
            // Cross-platform: pass buffers directly (implicit conversion handles Windows wrapper)
            precond_.applyILU(bufW_, bufW_);
        }
        else if (config_.precondType == PRECOND_BLOCK_DIAG && precond_.isBlockDiagValid())
        {
            // Block-diagonal LU: w = M^{-1} r
            // applyBlockDiag(x_in, y_out) — bufR is read-only input, bufW is output
            // Cross-platform: pass buffers directly
            precond_.applyBlockDiag(bufR_, bufW_);
        }
        else
        {
            blas_.copy(bufR_, bufW_, nCells);
            precond_.applyDiag(bufDiag_, bufW_, nCells, config_.diagMin);
        }

        // (b) wArA = <w, r>  (GPU dot → scalar MPI)
        {
            float localDot = 0.0f;
            blas_.dot(bufW_, bufR_, nCells, localDot);
            wArA = globalDotProduct(localDot);
        }

        // (c) Update search direction p
        if (iter == 0)
            blas_.copy(bufW_, bufP_, nCells);
        else
        {
            float beta = wArA / wArAold;
            blas_.scale(bufP_, bufP_, nCells, beta);
            blas_.axpy(bufW_, bufP_, nCells, 1.0f);
        }
        wArAold = wArA;

        // (d) w = A * p
        blas_.copy(bufP_, spmv_.getPsiBuf(), nCells);
        spmv_.multiplyGpuDirect(nCells);
        blas_.copy(spmv_.getApsiBuf(), bufW_, nCells);

        // (e) wApA = <w, p>  (GPU dot → scalar MPI)
        {
            float localWApA = 0.0f;
            blas_.dot(bufW_, bufP_, nCells, localWApA);
            float wApA = globalDotProduct(localWApA);

            if (std::abs(wApA) < normFactor * 1e-15f) break;

            float alpha = wArA / wApA;
            blas_.axpy(bufP_, bufPsi_, nCells, alpha);
            blas_.axpy(bufW_, bufR_, nCells, -alpha);

            // Convergence check: ||r|| via GPU nrm2 (no vector download)
            float rNormSq = 0.0f;
            blas_.nrm2(bufR_, nCells, rNormSq);
            float finalResid = std::sqrt(globalDotProduct(rNormSq)) / normFactor;

            result.finalResidual = finalResid;
            result.residualRatio = finalResid / (initResid + 1e-30f);

            if (config_.verbose)
                std::cout << "  PCG iter " << iter + 1
                          << ": residual = " << finalResid << std::endl;

            if (finalResid < config_.tolerance ||
                (iter >= config_.minIterations &&
                 result.residualRatio < config_.relTolerance))
            {
                result.converged = true;
                break;
            }
        }
    }

    downloadFromBuffer(bufPsi_, psi, nCells);

    return result;
}


// * * * * * * * * * * * * * * * * Diagnostics  * * * * * * * * * * * * * * //

void VulkanPCG::printInfo() const
{
    std::cout << "VulkanPCG Status: " << (initialized_ ? "OK" : "NOT INITIALIZED") << std::endl;
    if (initialized_)
    {
        std::cout << "  nCells:     " << nCells_ << std::endl;
        std::cout << "  Max iter:   " << config_.maxIterations << std::endl;
        std::cout << "  Tolerance:  " << config_.tolerance << std::endl;
        std::cout << "  Diag min:   " << config_.diagMin << std::endl;
        std::cout << "  MPI comm:   " << mpiComm_ << std::endl;
        std::cout << "  MPI mode:   "
                  << (gSumProdScalarCb_ ? "Foam-callback(scalar)" :
                      VulkanMPI::isParallel() ? "VulkanMPI" : "serial")
                  << std::endl;
        std::cout << "  Solve mode: "
                  << (singleKernelReady_ && config_.useSingleKernel
                      ? "single-kernel (pcg_kernel.comp)"
                      : "multi-dispatch (fallback)")
                  << std::endl;
        std::cout << "  Workgroups: " << pcgNWorkgroups_ << std::endl;
    }
}


// * * * * * * * * * << * * * * * * * * * * * * * * * * * * * * * * * * * //
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
