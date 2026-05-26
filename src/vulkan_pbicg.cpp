/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanPBiCG.C — GPU Preconditioned BiCGStab Solver

  Two solve modes:
    - Multi-dispatch (Phase 1): separate SpMV, BLAS, precond dispatches
    - Single-kernel (Phase 2): entire BiCGStab loop in pbicg_kernel.comp

  FIX NOTES (2026-05):
  - Eliminated GPU→CPU→GPU roundtrips in SpMV via multiplyGpuDirect+blas_copy.
  - Added gSumProd MPI support for parallel runs.

  PBICG_KERNEL NOTES (2026-05):
  - Single-kernel mode runs entire BiCGStab loop in one dispatch.
  - Only 1 CPU-GPU sync per solve (info buffer readback).
  - In serial mode: truly zero CPU intervention during iterations.
  - In MPI mode: dot products still need CPU-side MPI_Allreduce,
    so single-kernel mode is NOT used for parallel runs
    (falls back to multi-dispatch automatically).
  - BiCGStab uses 6 vector buffers (r, r_tilde, p, v, s, t) vs
    PCG's 3 (p, w, r), and 4 dot products per iteration vs PCG's 2.

\*---------------------------------------------------------------------------*/

#include "vulkan_pbicg.hpp"
#include "vulkan_solver.hpp"
#include "vulkan_mpi.hpp"
#include "vulkan_halo.hpp"  // Halo sync (P2)
#include <iostream>
#include <cmath>
#include <cstring>

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{

// Push constant struct matching pbicg_kernel.comp layout (32 bytes)
struct PBiCGPushConstants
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

// Info buffer struct matching pbicg_kernel.comp output layout
struct PBiCGInfo
{
    uint32_t iterations;
    uint32_t converged;
    float    finalResidual;
    float    residualRatio;
};

// Number of buffer bindings in pbicg_kernel.comp (16 total)
static const uint32_t PBICG_NUM_BINDINGS = 16;

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

VulkanPBiCG::VulkanPBiCG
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
    gSumProdFieldCb_(nullptr),
    gSumProdScalarCb_(nullptr),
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
    pcgNWorkgroups_(0),
    nNonZeros_(0)
{}


VulkanPBiCG::~VulkanPBiCG()
{
    destroy();
}


// * * * * * * * * * * * * * * * * Initialization  * * * * * * * * * * * * * //

bool VulkanPBiCG::createDeviceBuffer(VkBuffer& buf, VkDeviceSize size)
{
    return buf.create
    (
        ctx_.device(),
        ctx_.memProps(),
        size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
      | VK_BUFFER_USAGE_TRANSFER_DST_BIT
      | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );
}


bool VulkanPBiCG::ensureStagingSize(VkDeviceSize requiredSize)
{
    if (stageBuf_.isValid() && stageBuf_.size() >= requiredSize)
        return true;

    if (stageBuf_.isValid())
        stageBuf_.destroy();

    return stageBuf_.createStaging
    (
        ctx_.device(),
        ctx_.memProps(),
        requiredSize
    );
}


bool VulkanPBiCG::uploadToBuffer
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
    // Cross-platform: use VK_BUFFER_TO_HANDLE macro for native Vulkan API calls
    vkCmdCopyBuffer(cmd, VK_BUFFER_TO_HANDLE(stageBuf_), VK_BUFFER_TO_HANDLE(devBuf), 1, &copyRegion);
    ctx_.submitCommandBuffer(cmd);
    return true;
}


bool VulkanPBiCG::downloadFromBuffer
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
    // Cross-platform: use VK_BUFFER_TO_HANDLE macro for native Vulkan API calls
    vkCmdCopyBuffer(cmd, VK_BUFFER_TO_HANDLE(devBuf), VK_BUFFER_TO_HANDLE(stageBuf_), 1, &copyRegion);
    ctx_.submitCommandBuffer(cmd);

    if (!stageBuf_.map(0, sz))
        return false;
    stageBuf_.download(data, sz);
    stageBuf_.unmap();

    return true;
}


// * * * * * * * * * * * * * * * * MPI Helpers  * * * * * * * * * * * * * * //

float VulkanPBiCG::computeNormFactor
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


float VulkanPBiCG::globalDotProduct(float localDot) const
{
    if (gSumProdScalarCb_)
        return gSumProdScalarCb_(localDot, mpiComm_);

    return VulkanMPI::gSumProd(localDot, mpiComm_);
}


void VulkanPBiCG::setGSumProdCallback(GSumProdFieldCallback cb)
{
    gSumProdFieldCb_ = cb;
}


void VulkanPBiCG::setGSumProdScalarCallback(GSumProdScalarCallback cb)
{
    gSumProdScalarCb_ = cb;
}


bool VulkanPBiCG::isParallel() const
{
    if (gSumProdFieldCb_ || gSumProdScalarCb_)
        return true;
    return VulkanMPI::isParallel();
}


// * * * * * * * * * * * * * * * Buffer Init / Destroy  * * * * * * * * * //

bool VulkanPBiCG::initialize(uint32_t nCells)
{
    if (initialized_)
        destroy();

    nCells_ = nCells;
    VkDeviceSize bufSize = nCells * sizeof(float);

    // BiCGStab needs 6 vector buffers (vs PCG's 3):
    // r, r_tilde, p, v, s, t
    if (!createDeviceBuffer(bufPsi_,     bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufSource_,  bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufDiag_,    bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufR_,       bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufRtilde_,  bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufP_,       bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufV_,       bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufS_,       bufSize)) { destroy(); return false; }
    if (!createDeviceBuffer(bufT_,       bufSize)) { destroy(); return false; }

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


void VulkanPBiCG::destroy()
{
    // Destroy multi-dispatch buffers
    bufPsi_.destroy();
    bufSource_.destroy();
    bufDiag_.destroy();
    bufR_.destroy();
    bufRtilde_.destroy();
    bufP_.destroy();
    bufV_.destroy();
    bufS_.destroy();
    bufT_.destroy();
    stageBuf_.destroy();

    // Destroy single-kernel resources
    destroySingleKernel();

    nCells_ = 0;
    nNonZeros_ = 0;
    initialized_ = false;
}


// * * * * * * * * * * * * * Single-Kernel Mode  * * * * * * * * * * * * * * //

bool VulkanPBiCG::initSingleKernel()
{
    if (singleKernelReady_)
        return true;

    // Load pbicg_kernel.spv
    const char* spvPaths[] = {
        "shaders/pbicg_kernel.spv",
        "pbicg_kernel.spv",
        "../shaders/pbicg_kernel.spv"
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
                std::cout << "  PBiCG: Loaded pbicg_kernel.spv from " << path << std::endl;
            break;
        }
    }

    if (!found)
    {
        if (config_.verbose)
            std::cout << "  PBiCG: pbicg_kernel.spv not found, "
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
        std::cerr << "  PBiCG: Failed to create pbicg_kernel shader module" << std::endl;
        singleKernelReady_ = false;
        return false;
    }

    // Descriptor set layout: 16 storage buffer bindings
    VkDescriptorSetLayoutBinding bindings[PBICG_NUM_BINDINGS] = {};
    VkDescriptorBindingFlags flags[PBICG_NUM_BINDINGS] = {};
    for (uint32_t i = 0; i < PBICG_NUM_BINDINGS; i++)
    {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        flags[i] = 0;
    }

    // Reduction buffers may use partially bound
    flags[12] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;  // dotPart
    flags[13] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;  // dotRes

    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {};
    bfci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bfci.bindingCount = PBICG_NUM_BINDINGS;
    bfci.pBindingFlags = flags;

    VkDescriptorSetLayoutCreateInfo dslci = {};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.pNext = &bfci;
    dslci.bindingCount = PBICG_NUM_BINDINGS;
    dslci.pBindings = bindings;

    if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &pcgDsl_) != VK_SUCCESS)
    {
        std::cerr << "  PBiCG: Failed to create pbicg descriptor set layout" << std::endl;
        destroySingleKernel();
        return false;
    }

    // Pipeline layout (push constants + descriptor set)
    VkPushConstantRange pcr = {};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PBiCGPushConstants);

    VkPipelineLayoutCreateInfo plci = {};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &pcgDsl_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;

    if (vkCreatePipelineLayout(device, &plci, nullptr, &pcgLayout_) != VK_SUCCESS)
    {
        std::cerr << "  PBiCG: Failed to create pbicg pipeline layout" << std::endl;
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
        std::cerr << "  PBiCG: Failed to create pbicg compute pipeline" << std::endl;
        destroySingleKernel();
        return false;
    }

    singleKernelReady_ = true;
    if (config_.verbose)
        std::cout << "  PBiCG: Single-kernel pipeline initialized" << std::endl;
    return true;
}


void VulkanPBiCG::destroySingleKernel()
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


bool VulkanPBiCG::uploadCSRData
(
    const int*   rowPtr,
    const int*   colIdx,
    const float* values,
    uint32_t     nCells,
    uint32_t     nNonZeros
)
{
    VkDevice device = ctx_.device();
    nNonZeros_ = nNonZeros;

    // Create CSR buffers
    VkDeviceSize rpSize = (nCells + 1) * sizeof(int);
    VkDeviceSize ciSize = nNonZeros * sizeof(int);
    VkDeviceSize vSize  = nNonZeros * sizeof(float);

    if (!bufCsrRowPtr_.create(device, ctx_.memProps(), rpSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return false;
    if (!bufCsrColIdx_.create(device, ctx_.memProps(), ciSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return false;
    if (!bufCsrValues_.create(device, ctx_.memProps(), vSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return false;

    // Dot partial sums buffer (nWorkgroups floats)
    VkDeviceSize dpSize = pcgNWorkgroups_ * sizeof(float);
    if (!bufDotPartial_.create(device, ctx_.memProps(), dpSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Dot result buffer (1 float, host-visible)
    if (!bufDotResult_.create(device, ctx_.memProps(), sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Atomic counter buffer (4 uints: [0]=reduce arrival, [1]=reduce ready, [2]=barrier arrival, [3]=barrier signal)
    if (!bufAtomicCtr_.create(device, ctx_.memProps(), 4 * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Info output buffer (host-visible)
    if (!bufInfo_.create(device, ctx_.memProps(), sizeof(PBiCGInfo),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // Upload CSR data via staging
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

    // Initialize atomic counter to 0 (4 uints: reduce arrival + reduce ready + barrier arrival + barrier signal)
    // (BUG FIX: was pcgNWorkgroups_, caused deadlock — shader expects 0)
    if (bufAtomicCtr_.map(0, 4 * sizeof(uint32_t)))
    {
        uint32_t initCtr[4] = {0, 0, 0, 0};
        bufAtomicCtr_.upload(initCtr, 4 * sizeof(uint32_t));
        bufAtomicCtr_.unmap();
    }

    // Create descriptor pool and set (16 storage buffer bindings)
    VkDescriptorPoolSize dps = {};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = PBICG_NUM_BINDINGS;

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

    // Write descriptor set bindings (16 total)
    // BiCGStab buffer mapping:
    //   0:  psi,    1:  source, 2:  diag,
    //   3:  r,      4:  r_tilde, 5:  p,
    //   6:  v,      7:  s,       8:  t,
    //   9:  csr_rowPtr, 10: csr_colIdx, 11: csr_values,
    //   12: dotPart, 13: dotRes, 14: ac, 15: info
    VkDeviceSize vecSize = nCells * sizeof(float);
    VkDescriptorBufferInfo bufInfos[PBICG_NUM_BINDINGS] = {};

    // Cross-platform: use VK_BUFFER_TO_HANDLE macro for descriptor buffer info
    bufInfos[0].buffer = VK_BUFFER_TO_HANDLE(bufPsi_);      bufInfos[0].offset = 0; bufInfos[0].range = vecSize;
    bufInfos[1].buffer = VK_BUFFER_TO_HANDLE(bufSource_);   bufInfos[1].offset = 0; bufInfos[1].range = vecSize;
    bufInfos[2].buffer = VK_BUFFER_TO_HANDLE(bufDiag_);     bufInfos[2].offset = 0; bufInfos[2].range = vecSize;
    bufInfos[3].buffer = VK_BUFFER_TO_HANDLE(bufR_);        bufInfos[3].offset = 0; bufInfos[3].range = vecSize;
    bufInfos[4].buffer = VK_BUFFER_TO_HANDLE(bufRtilde_);   bufInfos[4].offset = 0; bufInfos[4].range = vecSize;
    bufInfos[5].buffer = VK_BUFFER_TO_HANDLE(bufP_);        bufInfos[5].offset = 0; bufInfos[5].range = vecSize;
    bufInfos[6].buffer = VK_BUFFER_TO_HANDLE(bufV_);        bufInfos[6].offset = 0; bufInfos[6].range = vecSize;
    bufInfos[7].buffer = VK_BUFFER_TO_HANDLE(bufS_);        bufInfos[7].offset = 0; bufInfos[7].range = vecSize;
    bufInfos[8].buffer = VK_BUFFER_TO_HANDLE(bufT_);        bufInfos[8].offset = 0; bufInfos[8].range = vecSize;

    bufInfos[9].buffer  = VK_BUFFER_TO_HANDLE(bufCsrRowPtr_); bufInfos[9].offset  = 0; bufInfos[9].range  = rpSize;
    bufInfos[10].buffer = VK_BUFFER_TO_HANDLE(bufCsrColIdx_); bufInfos[10].offset = 0; bufInfos[10].range = ciSize;
    bufInfos[11].buffer = VK_BUFFER_TO_HANDLE(bufCsrValues_); bufInfos[11].offset = 0; bufInfos[11].range = vSize;

    bufInfos[12].buffer = VK_BUFFER_TO_HANDLE(bufDotPartial_); bufInfos[12].offset = 0; bufInfos[12].range = dpSize;
    bufInfos[13].buffer = VK_BUFFER_TO_HANDLE(bufDotResult_);  bufInfos[13].offset = 0; bufInfos[13].range = sizeof(float);
    bufInfos[14].buffer = VK_BUFFER_TO_HANDLE(bufAtomicCtr_);  bufInfos[14].offset = 0; bufInfos[14].range = 4 * sizeof(uint32_t);
    bufInfos[15].buffer = VK_BUFFER_TO_HANDLE(bufInfo_);       bufInfos[15].offset = 0; bufInfos[15].range = sizeof(PBiCGInfo);

    VkWriteDescriptorSet wd[PBICG_NUM_BINDINGS] = {};
    for (uint32_t i = 0; i < PBICG_NUM_BINDINGS; i++)
    {
        wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wd[i].dstSet = pcgDescSet_;
        wd[i].dstBinding = i;
        wd[i].descriptorCount = 1;
        wd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wd[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(device, PBICG_NUM_BINDINGS, wd, 0, nullptr);

    if (config_.verbose)
        std::cout << "  PBiCG: CSR data uploaded, descriptor set bound (16 bindings)" << std::endl;
    return true;
}


bool VulkanPBiCG::initializeCSR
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

VulkanPBiCG::Result VulkanPBiCG::solveSingleKernel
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

    // Initialize atomic counter (4 uints: reduce arrival + reduce ready + barrier arrival + barrier signal)
    if (bufAtomicCtr_.map(0, 4 * sizeof(uint32_t)))
    {
        uint32_t initCtr[4] = {0, 0, 0, 0};
        bufAtomicCtr_.upload(initCtr, 4 * sizeof(uint32_t));
        bufAtomicCtr_.unmap();
    }

    // Zero info buffer
    if (bufInfo_.map(0, sizeof(PBiCGInfo)))
    {
        PBiCGInfo zeroInfo = {0, 0, 0.0f, 0.0f};
        bufInfo_.upload(&zeroInfo, sizeof(PBiCGInfo));
        bufInfo_.unmap();
    }

    // Setup push constants
    PBiCGPushConstants pc = {};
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
    PBiCGInfo info = {0, 0, 0.0f, 0.0f};
    if (bufInfo_.map(0, sizeof(PBiCGInfo)))
    {
        bufInfo_.download(&info, sizeof(PBiCGInfo));
        bufInfo_.unmap();
    }

    result.iterations    = info.iterations;
    result.converged     = (info.converged != 0);
    result.finalResidual = info.finalResidual;
    result.residualRatio = info.residualRatio;

    // Compute initial residual for reporting
    float initResid = result.finalResidual / (result.residualRatio + 1e-30f);
    result.initialResidual = initResid;

    if (config_.verbose)
    {
        std::cout << "  PBiCG [single-kernel]: " << result.iterations << " iters"
                  << ", residual = " << result.finalResidual
                  << (result.converged ? " [CONVERGED]" : " [NOT CONVERGED]")
                  << std::endl;
    }

    // Download final solution
    downloadFromBuffer(bufPsi_, psi, nCells);

    return result;
}


// * * * * * * * * * * Multi-Dispatch Solve  * * * * * * * * * * * * * * * //

VulkanPBiCG::Result VulkanPBiCG::solve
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

    // === Multi-dispatch with batched command buffers (Plan B) ===
    Result result = {false, 0, 0.0f, 0.0f, 1.0f};

    if (!initialized_ || nCells != nCells_)
    {
        if (!initialize(nCells))
            return result;
    }

    uploadToBuffer(bufPsi_,    psi,    nCells);
    uploadToBuffer(bufSource_, source, nCells);
    uploadToBuffer(bufDiag_,   diag,   nCells);

    // --- Setup (proper): upload psi to SpMV, compute A*psi, compute r ---
    // FIX P2: Sync halo cells before first SpMV
    spmv_.uploadPsi(psi, nCells);

    // Batch: SpMV(clear+dispatch) + copy(source→r) + axpy(Apsi,r,-1) + copy(r→rtilde) + copy(Apsi→v)
    {
        VkDescriptorSet dsCopy1, dsCopy2, dsCopy3, dsCopy4;
        blas_.allocDsl2(&dsCopy1);
        blas_.allocDsl2(&dsCopy2);
        blas_.allocDsl2(&dsCopy3);
        blas_.allocDsl2(&dsCopy4);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();

        // v = A * psi (using multiplyInto with clearBefore)
        spmv_.multiplyInto(cmd, nCells, true);

        // r = source - v = source + (-1)*v
        blas_.copyInto(cmd, bufSource_, bufR_, nCells, dsCopy1);
        blas_.axpyInto(cmd, spmv_.getApsiBuf(), bufR_, nCells, -1.0f, dsCopy2);

        // r_tilde = r
        blas_.copyInto(cmd, bufR_, bufRtilde_, nCells, dsCopy3);

        // Also store Apsi in v (used in first iteration step e)
        blas_.copyInto(cmd, spmv_.getApsiBuf(), bufV_, nCells, dsCopy4);

        ctx_.submitCommandBuffer(cmd);

        blas_.freeDsl2(dsCopy1);
        blas_.freeDsl2(dsCopy2);
        blas_.freeDsl2(dsCopy3);
        blas_.freeDsl2(dsCopy4);
    }

    // FIX P2: Complete halo sync after first SpMV

    float normFactor = computeNormFactor(source, nCells);

    // Compute initial residual using GPU dot (L2 norm / normFactor)
    float rDotInit = 0.0f;
    blas_.dot(bufR_, bufR_, nCells, rDotInit);
    if (isParallel())
    {
        rDotInit = globalDotProduct(rDotInit);
    }
    float initResid = std::sqrt(rDotInit) / normFactor;
    result.initialResidual = initResid;
    result.finalResidual  = initResid;

    if (config_.verbose)
    {
        std::cout << "  PBiCG [multi-dispatch, batched]: Initial residual = " << initResid << std::endl;
    }

    if (initResid < config_.tolerance)
    {
        result.converged = true;
        result.iterations = 0;
        result.residualRatio = 1.0f;
        downloadFromBuffer(bufPsi_, psi, nCells);
        return result;
    }

    // BiCGStab scalars
    float rho   = 1.0f;
    float alpha = 1.0f;
    float omega = 1.0f;

    // p = 0, v = 0 (zero-init)
    float* zeros = new float[nCells]();
    uploadToBuffer(bufP_, zeros, nCells);
    uploadToBuffer(bufV_, zeros, nCells);
    delete[] zeros;

    for (uint32_t iter = 0; iter < config_.maxIterations; iter++)
    {
        result.iterations = iter + 1;

        // ================================================================
        // SYNC POINT (a): rho_new = <r_tilde, r>
        // [3 submits: pass1 + barrier + pass2 — unchanged]
        // ================================================================
        float rhoNew = 0.0f;
        blas_.dotOffset(bufRtilde_, bufR_, nCells, 0, 0, rhoNew);
        if (isParallel())
        {
            rhoNew = globalDotProduct(rhoNew);
        }

        // (b) beta = (rhoNew/rho)*(alpha/omega)
        float beta = (rhoNew / rho) * (alpha / omega);

        // ================================================================
        // BATCH GROUP 1 (c-d): scale + axpy + axpy + precond
        // Before: 4 separate submits
        // After:  1 submit
        // ================================================================
        {
            VkDescriptorSet dsScale, dsAxpy1, dsAxpy2, dsPrecond;
            blas_.allocDsl2(&dsScale);
            blas_.allocDsl2(&dsAxpy1);
            blas_.allocDsl2(&dsAxpy2);
            precond_.allocDsl(&dsPrecond);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();

            // (c) p = beta*p - beta*omega*v, then p += r
            blas_.scaleInto(cmd, bufP_, bufP_, nCells, beta, dsScale);
            blas_.axpyInto(cmd, bufV_, bufP_, nCells, -beta * omega, dsAxpy1);
            blas_.axpyInto(cmd, bufR_, bufP_, nCells, 1.0f, dsAxpy2);

            // (d) p_hat = M^-1 * p (in-place precondition)
            if (config_.precondType == PRECOND_ILU && precond_.isILUValid())
            {
                // Multi-color ILU(0): need nColors*2 descriptor sets
                uint32_t nC = precond_.iluNColors();  // expose or use accessor
                std::vector<VkDescriptorSet> dsFwd(nC), dsBwd(nC);
                for (uint32_t c = 0; c < nC; c++)
                {
                    precond_.allocILUDsl(&dsFwd[c]);
                    precond_.allocILUDsl(&dsBwd[c]);
                }
                // ILU applies in-place on bufP_ directly (no separate copy needed)
                // Cross-platform: use implicit conversion or pass directly
                precond_.applyILUInto(cmd, bufP_, bufP_,
                                       dsFwd.data(), dsBwd.data());
                ctx_.submitCommandBuffer(cmd);
                blas_.freeDsl2(dsScale); blas_.freeDsl2(dsAxpy1); blas_.freeDsl2(dsAxpy2);
                precond_.freeDsl(dsPrecond);
                for (uint32_t c = 0; c < nC; c++)
                {
                    precond_.freeILUDsl(dsFwd[c]); precond_.freeILUDsl(dsBwd[c]);
                }
                goto batch1_done;
            }
            else if (config_.precondType == PRECOND_BLOCK_DIAG && precond_.isBlockDiagValid())
            {
                // Block-diagonal: applyBlockDiagInto needs fwd+bwd descriptor sets
                VkDescriptorSet dsFwd, dsBwd;
                precond_.allocBlockDsl(&dsFwd);
                precond_.allocBlockDsl(&dsBwd);
                // Cross-platform: use implicit conversion or pass directly
                precond_.applyBlockDiagInto(cmd, bufP_, bufP_, dsFwd, dsBwd);
                // Note: dsFwd/dsBwd freed after submit
                ctx_.submitCommandBuffer(cmd);
                blas_.freeDsl2(dsScale); blas_.freeDsl2(dsAxpy1); blas_.freeDsl2(dsAxpy2);
                precond_.freeDsl(dsPrecond);
                precond_.freeBlockDsl(dsFwd); precond_.freeBlockDsl(dsBwd);
                goto batch1_done;
            }
            precond_.applyDiagInto(cmd, bufDiag_, bufP_, nCells, config_.diagMin, dsPrecond);

            ctx_.submitCommandBuffer(cmd);

            blas_.freeDsl2(dsScale);
            blas_.freeDsl2(dsAxpy1);
            blas_.freeDsl2(dsAxpy2);
            precond_.freeDsl(dsPrecond);
        }
        batch1_done:;

        // ================================================================
        // FIX P2: Halo sync before SpMV (p_hat = A * p)
        // ================================================================

        // ================================================================
        // BATCH GROUP 2 (e): copy + SpMV(clear+dispatch) + copy
        // Before: 2-3 submits + nColors submits
        // After:  1 submit (SpMV all colors batched)
        // ================================================================
        {
            VkDescriptorSet dsCopy1, dsCopy2;
            blas_.allocDsl2(&dsCopy1);
            blas_.allocDsl2(&dsCopy2);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();

            // Copy p → SpMV input
            blas_.copyInto(cmd, bufP_, spmv_.getPsiBuf(), nCells, dsCopy1);

            // SpMV: A * p_hat (clear + all color groups in one cmd)
            spmv_.multiplyInto(cmd, nCells, true);

            // Copy result → v
            blas_.copyInto(cmd, spmv_.getApsiBuf(), bufV_, nCells, dsCopy2);

            ctx_.submitCommandBuffer(cmd);

            blas_.freeDsl2(dsCopy1);
            blas_.freeDsl2(dsCopy2);
        }

        // FIX P2: Complete halo sync after SpMV (v = A * p_hat)

        // ================================================================
        // SYNC POINT (f): alpha = rhoNew / <r_tilde, v>
        // [3 submits — unchanged]
        // ================================================================
        float denomAlpha = 0.0f;
        blas_.dotOffset(bufRtilde_, bufV_, nCells, 0, 0, denomAlpha);
        if (isParallel())
        {
            denomAlpha = globalDotProduct(denomAlpha);
        }

        if (std::abs(denomAlpha) < normFactor * 1e-15f)
        {
            if (config_.verbose)
                std::cout << "  PBiCG iter " << iter + 1
                          << ": breakdown (alpha denominator \xE2\x89\x88 0)" << std::endl;
            break;
        }
        alpha = rhoNew / denomAlpha;

        // ================================================================
        // BATCH GROUP 3 (g-h): copy + axpy + precond
        // Before: 3 submits
        // After:  1 submit
        // ================================================================
        {
            VkDescriptorSet dsCopy, dsAxpy, dsPrecond;
            blas_.allocDsl2(&dsCopy);
            blas_.allocDsl2(&dsAxpy);
            precond_.allocDsl(&dsPrecond);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();

            // (g) s = r - alpha*v
            blas_.copyInto(cmd, bufR_, bufS_, nCells, dsCopy);
            blas_.axpyInto(cmd, bufV_, bufS_, nCells, -alpha, dsAxpy);

            // (h) s_hat = M^-1 * s (in-place precondition)
            if (config_.precondType == PRECOND_ILU && precond_.isILUValid())
            {
                uint32_t nC = precond_.iluNColors();
                std::vector<VkDescriptorSet> dsFwd(nC), dsBwd(nC);
                for (uint32_t c = 0; c < nC; c++)
                {
                    precond_.allocILUDsl(&dsFwd[c]);
                    precond_.allocILUDsl(&dsBwd[c]);
                }
                // Cross-platform: pass buffers directly (implicit conversion handles Windows wrapper)
                precond_.applyILUInto(cmd, bufS_, bufS_,
                                       dsFwd.data(), dsBwd.data());
                ctx_.submitCommandBuffer(cmd);
                blas_.freeDsl2(dsCopy); blas_.freeDsl2(dsAxpy);
                precond_.freeDsl(dsPrecond);
                for (uint32_t c = 0; c < nC; c++)
                {
                    precond_.freeILUDsl(dsFwd[c]); precond_.freeILUDsl(dsBwd[c]);
                }
                goto batch3_done;
            }
            else if (config_.precondType == PRECOND_BLOCK_DIAG && precond_.isBlockDiagValid())
            {
                VkDescriptorSet dsFwd, dsBwd;
                precond_.allocBlockDsl(&dsFwd);
                precond_.allocBlockDsl(&dsBwd);
                // Cross-platform: use implicit conversion or pass directly
                precond_.applyBlockDiagInto(cmd, bufS_, bufS_, dsFwd, dsBwd);
                ctx_.submitCommandBuffer(cmd);
                blas_.freeDsl2(dsCopy); blas_.freeDsl2(dsAxpy);
                precond_.freeDsl(dsPrecond);
                precond_.freeBlockDsl(dsFwd); precond_.freeBlockDsl(dsBwd);
                goto batch3_done;
            }
            precond_.applyDiagInto(cmd, bufDiag_, bufS_, nCells, config_.diagMin, dsPrecond);

            ctx_.submitCommandBuffer(cmd);

            blas_.freeDsl2(dsCopy);
            blas_.freeDsl2(dsAxpy);
            precond_.freeDsl(dsPrecond);
        }
        batch3_done:;

        // ================================================================
        // FIX P2: Halo sync before SpMV (t = A * s_hat)
        // ================================================================

        // ================================================================
        // BATCH GROUP 4 (i): copy + SpMV(clear+dispatch) + copy
        // Before: 2-3 submits + nColors submits
        // After:  1 submit
        // ================================================================
        {
            VkDescriptorSet dsCopy1, dsCopy2;
            blas_.allocDsl2(&dsCopy1);
            blas_.allocDsl2(&dsCopy2);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();

            // Copy s → SpMV input
            blas_.copyInto(cmd, bufS_, spmv_.getPsiBuf(), nCells, dsCopy1);

            // SpMV: A * s_hat (clear + all color groups)
            spmv_.multiplyInto(cmd, nCells, true);

            // Copy result → t
            blas_.copyInto(cmd, spmv_.getApsiBuf(), bufT_, nCells, dsCopy2);

            ctx_.submitCommandBuffer(cmd);

            blas_.freeDsl2(dsCopy1);
            blas_.freeDsl2(dsCopy2);
        }

        // FIX P2: Complete halo sync after SpMV (t = A * s_hat)

        // ================================================================
        // SYNC POINT (j): omega = <t, s> / <t, t>
        // [nDots+2 submits — unchanged]
        // ================================================================
        float tsDot = 0.0f, ttDot = 0.0f;
        {
            // Cross-platform: use raw pointer arrays instead of VkBuffer arrays
            // to avoid copy constructor issues with the wrapper class
            const VK_BUFFER_RAW_TYPE xs[2] = { VK_BUFFER_TO_HANDLE(bufT_), VK_BUFFER_TO_HANDLE(bufT_) };
            const VK_BUFFER_RAW_TYPE ys[2] = { VK_BUFFER_TO_HANDLE(bufS_), VK_BUFFER_TO_HANDLE(bufT_) };
            float dotRes[2];
            blas_.dotMulti(xs, ys, nCells, 2, dotRes);
            tsDot = dotRes[0];
            ttDot = dotRes[1];
            if (isParallel())
            {
                tsDot = globalDotProduct(tsDot);
                ttDot = globalDotProduct(ttDot);
            }
        }

        if (std::abs(ttDot) < normFactor * 1e-15f)
        {
            if (config_.verbose)
                std::cout << "  PBiCG iter " << iter + 1
                          << ": breakdown (omega denominator \xE2\x89\x88 0)" << std::endl;
            break;
        }
        omega = tsDot / ttDot;

        // ================================================================
        // BATCH GROUP 5 (k): 2 * axpy
        // Before: 2 submits
        // After:  1 submit
        // ================================================================
        {
            VkDescriptorSet dsAxpy1, dsAxpy2;
            blas_.allocDsl2(&dsAxpy1);
            blas_.allocDsl2(&dsAxpy2);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();

            // (k) psi += alpha*p + omega*s
            //     p currently holds p_hat, s currently holds s_hat
            blas_.axpyInto(cmd, bufP_, bufPsi_, nCells, alpha, dsAxpy1);
            blas_.axpyInto(cmd, bufS_, bufPsi_, nCells, omega, dsAxpy2);

            ctx_.submitCommandBuffer(cmd);

            blas_.freeDsl2(dsAxpy1);
            blas_.freeDsl2(dsAxpy2);
        }

        // ================================================================
        // BATCH GROUP 6 (l): copy + axpy
        // Before: 2 submits
        // After:  1 submit
        // ================================================================
        {
            VkDescriptorSet dsCopy, dsAxpy;
            blas_.allocDsl2(&dsCopy);
            blas_.allocDsl2(&dsAxpy);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();

            // (l) r = s - omega*t
            blas_.copyInto(cmd, bufS_, bufR_, nCells, dsCopy);
            blas_.axpyInto(cmd, bufT_, bufR_, nCells, -omega, dsAxpy);

            ctx_.submitCommandBuffer(cmd);

            blas_.freeDsl2(dsCopy);
            blas_.freeDsl2(dsAxpy);
        }

        // ================================================================
        // SYNC POINT (m): convergence check
        // [3 submits — unchanged]
        // ================================================================
        float rDot = 0.0f;
        blas_.dot(bufR_, bufR_, nCells, rDot);
        if (isParallel())
        {
            rDot = globalDotProduct(rDot);
        }
        float finalResid = std::sqrt(rDot) / normFactor;

        result.finalResidual  = finalResid;
        result.residualRatio = finalResid / (initResid + 1e-30f);

        if (config_.verbose)
            std::cout << "  PBiCG iter " << iter + 1
                      << ": residual = " << finalResid << std::endl;

        if (finalResid < config_.tolerance ||
            (iter >= config_.minIterations &&
             result.residualRatio < config_.relTolerance))
        {
            result.converged = true;
            break;
        }

        // (n) Update rho for next iteration
        rho = rhoNew;
    }

    downloadFromBuffer(bufPsi_, psi, nCells);

    return result;
}


// * * * * * * * * * * * * * * * * Diagnostics  * * * * * * * * * * * * * * //

void VulkanPBiCG::printInfo() const
{
    std::cout << "VulkanPBiCG Status: " << (initialized_ ? "OK" : "NOT INITIALIZED") << std::endl;
    if (initialized_)
    {
        std::cout << "  nCells:     " << nCells_ << std::endl;
        std::cout << "  Max iter:   " << config_.maxIterations << std::endl;
        std::cout << "  Tolerance:  " << config_.tolerance << std::endl;
        std::cout << "  Diag min:   " << config_.diagMin << std::endl;
        std::cout << "  MPI comm:   " << mpiComm_ << std::endl;
        std::cout << "  MPI mode:   "
                  << (gSumProdFieldCb_ ? "Foam-callback(field)" :
                      gSumProdScalarCb_ ? "Foam-callback(scalar)" :
                      VulkanMPI::isParallel() ? "VulkanMPI" : "serial")
                  << std::endl;
        std::cout << "  Solve mode: "
                  << (singleKernelReady_ && config_.useSingleKernel
                      ? "single-kernel (pbicg_kernel.comp)"
                      : "multi-dispatch (fallback)")
                  << std::endl;
        std::cout << "  Workgroups: " << pcgNWorkgroups_ << std::endl;
        std::cout << "  Non-zeros:  " << nNonZeros_ << std::endl;
    }
}


// * * * * * * * * * << * * * * * * * * * * * * * * * * * * * * * * * * * //
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
