/*---------------------------------------------------------------------------*\
  vulkanAssembler.C — Phase 5: Two-Pass GPU Matrix Assembly Implementation
\*---------------------------------------------------------------------------*/

#include "vulkan_assembler.hpp"
#include "vulkan_solver.hpp"
#include <cstring>
#include <fstream>
#include <vector>
#include <iostream>

namespace Foam
{

// * * * * * * * * * * * * * * * * Construction / Destruction * * * * * * * * * * * * * * * //

VulkanAssembler::VulkanAssembler(const VulkanComputeContext& ctx)
:
    ctx_(ctx),
    faceModule_(VK_NULL_HANDLE),
    cellModule_(VK_NULL_HANDLE),
    facePipeline_(VK_NULL_HANDLE),
    faceLayout_(VK_NULL_HANDLE),
    faceDsl_(VK_NULL_HANDLE),
    facePool_(VK_NULL_HANDLE),
    cellPipeline_(VK_NULL_HANDLE),
    cellLayout_(VK_NULL_HANDLE),
    cellDsl_(VK_NULL_HANDLE),
    cellPool_(VK_NULL_HANDLE),
    bufGamma_(VK_NULL_HANDLE),
    bufFaceCoeff_(VK_NULL_HANDLE),
    bufDiag_(VK_NULL_HANDLE),
    bufUpper_(VK_NULL_HANDLE),
    bufLower_(VK_NULL_HANDLE),
    bufRowPtr_(VK_NULL_HANDLE),
    bufFaces_(VK_NULL_HANDLE),
    bufCellMap_(VK_NULL_HANDLE),
    memGamma_(VK_NULL_HANDLE),
    memFaceCoeff_(VK_NULL_HANDLE),
    memDiag_(VK_NULL_HANDLE),
    memUpper_(VK_NULL_HANDLE),
    memLower_(VK_NULL_HANDLE),
    memRowPtr_(VK_NULL_HANDLE),
    memFaces_(VK_NULL_HANDLE),
    memCellMap_(VK_NULL_HANDLE),
    stageGamma_(VK_NULL_HANDLE),
    memStageGamma_(VK_NULL_HANDLE),
    initialized_(false),
    workgroupSize_(64),
    cachedNInternalFaces_(0),
    cachedNCells_(0)
{}


VulkanAssembler::~VulkanAssembler()
{
    destroy();
}


// * * * * * * * * * * * * * * * * Initialization * * * * * * * * * * * * * * * //

bool VulkanAssembler::init()
{
    if (initialized_) return true;

    VkDevice dev = ctx_.device();

    // Load SPIR-V shader modules
    if (!loadShaderModule("shaders/assemble_face.spv", faceModule_))
    {
        std::cerr << "VulkanAssembler::init: failed to load assemble_face.spv\n";
        return false;
    }
    if (!loadShaderModule("shaders/assemble_cell.spv", cellModule_))
    {
        std::cerr << "VulkanAssembler::init: failed to load assemble_cell.spv\n";
        vkDestroyShaderModule(dev, faceModule_, nullptr);
        faceModule_ = VK_NULL_HANDLE;
        return false;
    }

    // Create Pass 1 (face) pipeline
    if (!createFacePipeline())
    {
        std::cerr << "VulkanAssembler::init: failed to create face pipeline\n";
        vkDestroyShaderModule(dev, faceModule_, nullptr);
        vkDestroyShaderModule(dev, cellModule_, nullptr);
        faceModule_ = VK_NULL_HANDLE;
        cellModule_ = VK_NULL_HANDLE;
        return false;
    }

    // Create Pass 2 (cell) pipeline
    if (!createCellPipeline())
    {
        std::cerr << "VulkanAssembler::init: failed to create cell pipeline\n";
        vkDestroyShaderModule(dev, faceModule_, nullptr);
        vkDestroyShaderModule(dev, cellModule_, nullptr);
        faceModule_ = VK_NULL_HANDLE;
        cellModule_ = VK_NULL_HANDLE;
        return false;
    }

    initialized_ = true;
    return true;
}


bool VulkanAssembler::loadShaderModule(const char* spvPath, VkShaderModule& outModule)
{
    std::ifstream file(spvPath, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "VulkanAssembler: cannot open " << spvPath << "\n";
        return false;
    }

    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> code(fileSize);
    file.read(code.data(), fileSize);
    file.close();

    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkDevice dev = ctx_.device();
    return vkCreateShaderModule(dev, &ci, nullptr, &outModule) == VK_SUCCESS;
}


bool VulkanAssembler::createFacePipeline()
{
    VkDevice dev = ctx_.device();

    // Descriptor set layout: 4 bindings (gamma, upper, lower, faceCoeff)
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (int i = 0; i < 4; i++)
    {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 4;
    dslCi.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &faceDsl_) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to create face DSL\n";
        return false;
    }

    // Push constant: { uint nFaces }
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 4;

    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &faceDsl_;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &plCi, nullptr, &faceLayout_) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to create face pipeline layout\n";
        vkDestroyDescriptorSetLayout(dev, faceDsl_, nullptr);
        faceDsl_ = VK_NULL_HANDLE;
        return false;
    }

    // Pipeline
    VkPipelineShaderStageCreateInfo ss{};
    ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ss.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ss.module = faceModule_;
    ss.pName = "main";

    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage = ss;
    ci.layout = faceLayout_;

    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &facePipeline_) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to create face pipeline\n";
        vkDestroyPipelineLayout(dev, faceLayout_, nullptr);
        vkDestroyDescriptorSetLayout(dev, faceDsl_, nullptr);
        faceLayout_ = VK_NULL_HANDLE;
        faceDsl_ = VK_NULL_HANDLE;
        return false;
    }

    // Descriptor pool for face pipeline (1 set per dispatch)
    {
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = 4;
        VkDescriptorPoolCreateInfo poolCi{};
        poolCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolCi.maxSets = 4;
        poolCi.poolSizeCount = 1;
        poolCi.pPoolSizes = &ps;
        poolCi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if (vkCreateDescriptorPool(dev, &poolCi, nullptr, &facePool_) != VK_SUCCESS)
        {
            std::cerr << "VulkanAssembler: failed to create face descriptor pool\n";
            vkDestroyPipeline(dev, facePipeline_, nullptr);
            vkDestroyPipelineLayout(dev, faceLayout_, nullptr);
            vkDestroyDescriptorSetLayout(dev, faceDsl_, nullptr);
            facePipeline_ = VK_NULL_HANDLE;
            faceLayout_ = VK_NULL_HANDLE;
            faceDsl_ = VK_NULL_HANDLE;
            return false;
        }
    }

    return true;
}


bool VulkanAssembler::createCellPipeline()
{
    VkDevice dev = ctx_.device();

    // Descriptor set layout: 8 bindings (removed unused owner[])
    // 0: faceCoeff (RO), 1: Sf (RO), 2: diag (RW), 3: diagInit (RO),
    // 4: cellMap (RO), 5: rowPtr (RO), 6: faces (RO), 7: (unused)
    VkDescriptorSetLayoutBinding bindings[8]{};
    for (int i = 0; i < 8; i++)
    {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 8;  // 8 bindings (removed unused owner[] binding)
    dslCi.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &cellDsl_) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to create cell DSL\n";
        return false;
    }

    // Push constant: { uint colorStart, uint colorCount, uint n, uint pad } = 16 bytes
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 16;

    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &cellDsl_;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &plCi, nullptr, &cellLayout_) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to create cell pipeline layout\n";
        vkDestroyDescriptorSetLayout(dev, cellDsl_, nullptr);
        cellDsl_ = VK_NULL_HANDLE;
        return false;
    }

    // Pipeline
    VkPipelineShaderStageCreateInfo ss{};
    ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ss.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ss.module = cellModule_;
    ss.pName = "main";

    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage = ss;
    ci.layout = cellLayout_;

    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &cellPipeline_) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to create cell pipeline\n";
        vkDestroyPipelineLayout(dev, cellLayout_, nullptr);
        vkDestroyDescriptorSetLayout(dev, cellDsl_, nullptr);
        cellLayout_ = VK_NULL_HANDLE;
        cellDsl_ = VK_NULL_HANDLE;
        return false;
    }

    // Descriptor pool for cell pipeline (nColors sets)
    {
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = 8 * 16; // 8 bindings × max 16 colors
        VkDescriptorPoolCreateInfo poolCi{};
        poolCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolCi.maxSets = 16;
        poolCi.poolSizeCount = 1;
        poolCi.pPoolSizes = &ps;
        poolCi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if (vkCreateDescriptorPool(dev, &poolCi, nullptr, &cellPool_) != VK_SUCCESS)
        {
            std::cerr << "VulkanAssembler: failed to create cell descriptor pool\n";
            vkDestroyPipeline(dev, cellPipeline_, nullptr);
            vkDestroyPipelineLayout(dev, cellLayout_, nullptr);
            vkDestroyDescriptorSetLayout(dev, cellDsl_, nullptr);
            cellPipeline_ = VK_NULL_HANDLE;
            cellLayout_ = VK_NULL_HANDLE;
            cellDsl_ = VK_NULL_HANDLE;
            return false;
        }
    }

    return true;
}


// * * * * * * * * * * * * * * * * Buffer Management * * * * * * * * * * * * * * * //

bool VulkanAssembler::allocateBuffers(uint32_t nInternalFaces, uint32_t nCells)
{
    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    // Free existing buffers if dimensions changed
    if (nInternalFaces != cachedNInternalFaces_ || nCells != cachedNCells_)
    {
        freeBuffers();
    }

    // Find memory type for DEVICE_LOCAL buffers
    auto findMemType = [&](VkMemoryRequirements mr, VkMemoryPropertyFlags flags) -> uint32_t
    {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & flags) == flags)
            {
                return i;
            }
        }
        // Fallback: any suitable type
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
            if (mr.memoryTypeBits & (1u << i)) return i;
        return UINT32_MAX;
    };

    // Helper: create DEVICE_LOCAL buffer
    auto createDevBuf = [&](VkDeviceSize size, VkBufferUsageFlags usage,
                            VkBuffer& buf, VkDeviceMemory& mem) -> bool
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
            return false;
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        uint32_t mt = findMemType(mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) { vkDestroyBuffer(dev, buf, nullptr); return false; }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
            { vkDestroyBuffer(dev, buf, nullptr); return false; }
        vkBindBufferMemory(dev, buf, mem, 0);
        return true;
    };

    // Helper: create HOST_VISIBLE buffer with staging upload
    auto createHostBuf = [&](VkDeviceSize size, const void* initData,
                            VkBuffer& buf, VkBuffer& stage, VkDeviceMemory& mem, VkDeviceMemory& stageMem) -> bool
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
            return false;
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        uint32_t mt = findMemType(mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) { vkDestroyBuffer(dev, buf, nullptr); return false; }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
            { vkDestroyBuffer(dev, buf, nullptr); return false; }
        vkBindBufferMemory(dev, buf, mem, 0);

        // Staging buffer
        VkBufferCreateInfo stBi{};
        stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        stBi.size = size;
        stBi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        stBi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &stBi, nullptr, &stage) != VK_SUCCESS)
            { vkFreeMemory(dev, mem, nullptr); vkDestroyBuffer(dev, buf, nullptr); return false; }
        VkMemoryRequirements stMr;
        vkGetBufferMemoryRequirements(dev, stage, &stMr);
        uint32_t stMt = findMemType(stMr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (stMt == UINT32_MAX)
            stMt = findMemType(stMr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VkMemoryAllocateInfo stAi{};
        stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        stAi.allocationSize = stMr.size;
        stAi.memoryTypeIndex = stMt;
        if (vkAllocateMemory(dev, &stAi, nullptr, &stageMem) != VK_SUCCESS)
            { vkFreeMemory(dev, mem, nullptr); vkDestroyBuffer(dev, buf, nullptr); vkDestroyBuffer(dev, stage, nullptr); return false; }
        vkBindBufferMemory(dev, stage, stageMem, 0);

        // Upload initial data via staging
        if (initData && size > 0)
        {
            void* mapped;
            vkMapMemory(dev, stageMem, 0, size, 0, &mapped);
            memcpy(mapped, initData, static_cast<size_t>(size));
            vkUnmapMemory(dev, stageMem);
            // Copy to device buffer
            VkCommandBuffer cmd = ctx_.createCommandBuffer();
            VkBufferCopy copy{};
            copy.srcOffset = 0;
            copy.dstOffset = 0;
            copy.size = size;
            vkCmdCopyBuffer(cmd, stage, buf, 1, &copy);
            ctx_.submitCommandBuffer(cmd);
        }

        return true;
    };

    VkDeviceSize gammaSize = sizeof(float) * nInternalFaces;
    VkDeviceSize diagSize = sizeof(float) * nCells;
    VkDeviceSize rowPtrSize = sizeof(int32_t) * (nCells + 1);

    // Allocate gamma buffer with staging
    if (!createHostBuf(gammaSize, nullptr, bufGamma_, stageGamma_, memGamma_, memStageGamma_))
    {
        std::cerr << "VulkanAssembler: failed to allocate gamma buffer\n";
        return false;
    }

    // Allocate output buffers
    if (!createDevBuf(gammaSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            bufFaceCoeff_, memFaceCoeff_))
    {
        std::cerr << "VulkanAssembler: failed to allocate faceCoeff buffer\n";
        freeBuffers();
        return false;
    }
    if (!createDevBuf(gammaSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            bufUpper_, memUpper_))
    {
        std::cerr << "VulkanAssembler: failed to allocate upper buffer\n";
        freeBuffers();
        return false;
    }
    if (!createDevBuf(gammaSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            bufLower_, memLower_))
    {
        std::cerr << "VulkanAssembler: failed to allocate lower buffer\n";
        freeBuffers();
        return false;
    }
    if (!createDevBuf(diagSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            bufDiag_, memDiag_))
    {
        std::cerr << "VulkanAssembler: failed to allocate diag buffer\n";
        freeBuffers();
        return false;
    }

    // CSR buffers (for Pass 2)
    // rowPtrSize allocated, facesSize computed from nNonZeros
    if (!createDevBuf(rowPtrSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            bufRowPtr_, memRowPtr_))
    {
        std::cerr << "VulkanAssembler: failed to allocate rowPtr buffer\n";
        freeBuffers();
        return false;
    }

    cachedNInternalFaces_ = nInternalFaces;
    cachedNCells_ = nCells;

    return true;
}


void VulkanAssembler::freeBuffers()
{
    VkDevice dev = ctx_.device();

    auto freeOne = [&](VkBuffer& buf, VkDeviceMemory& mem)
    {
        if (buf) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
        if (mem) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
    };

    auto freePair = [&](VkBuffer& buf, VkBuffer& stage, VkDeviceMemory& mem, VkDeviceMemory& stageMem)
    {
        if (stage) { vkDestroyBuffer(dev, stage, nullptr); stage = VK_NULL_HANDLE; }
        if (stageMem) { vkFreeMemory(dev, stageMem, nullptr); stageMem = VK_NULL_HANDLE; }
        freeOne(buf, mem);
    };

    freeOne(bufDiag_, memDiag_);
    freeOne(bufUpper_, memUpper_);
    freeOne(bufLower_, memLower_);
    freeOne(bufFaceCoeff_, memFaceCoeff_);
    freeOne(bufRowPtr_, memRowPtr_);
    freeOne(bufFaces_, memFaces_);
    freeOne(bufCellMap_, memCellMap_);
    freePair(bufGamma_, stageGamma_, memGamma_, memStageGamma_);
}


// * * * * * * * * * * * * * * * * Descriptor Writes * * * * * * * * * * * * * * * //

void VulkanAssembler::writeFaceDescriptors(VkDescriptorSet ds, const VkBuffer& gammaBuf)
{
    VkDevice dev = ctx_.device();
    VkDescriptorBufferInfo info[4]{};
    info[0].buffer = gammaBuf;     info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = bufUpper_;   info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
    info[2].buffer = bufLower_;    info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;
    info[3].buffer = bufFaceCoeff_; info[3].offset = 0; info[3].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[4]{};
    for (int i = 0; i < 4; i++)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);
}


void VulkanAssembler::writeCellDescriptors
(
    VkDescriptorSet ds,
    const VkBuffer& faceCoeffBuf,
    const VkBuffer& diagBuf,
    const VkBuffer& cellMapBuf,
    const VkBuffer& rowPtrBuf,
    const VkBuffer& facesBuf
)
{
    VkDevice dev = ctx_.device();
    VkDescriptorBufferInfo info[8]{};
    info[0].buffer = faceCoeffBuf; info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = VK_NULL_HANDLE; info[1].offset = 0; info[1].range = VK_WHOLE_SIZE; // Sf (unused)
    info[2].buffer = diagBuf;     info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;
    info[3].buffer = VK_NULL_HANDLE; info[3].offset = 0; info[3].range = VK_WHOLE_SIZE; // diagInit (unused)
    info[4].buffer = cellMapBuf;  info[4].offset = 0; info[4].range = VK_WHOLE_SIZE;
    info[5].buffer = rowPtrBuf;   info[5].offset = 0; info[5].range = VK_WHOLE_SIZE;
    info[6].buffer = facesBuf;    info[6].offset = 0; info[6].range = VK_WHOLE_SIZE;
    // info[7] unused

    VkWriteDescriptorSet writes[8]{};
    for (int i = 0; i < 8; i++)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(dev, 8, writes, 0, nullptr);
}


// * * * * * * * * * * * * * * * * Two-Pass Dispatch * * * * * * * * * * * * * * * //

bool VulkanAssembler::uploadFaceData
(
    const float* gamma,
    uint32_t nInternalFaces
)
{
    VkDevice dev = ctx_.device();

    // Upload gamma via staging buffer
    if (gamma && nInternalFaces > 0)
    {
        VkDeviceSize gammaSize = sizeof(float) * nInternalFaces;
        void* mapped;
        vkMapMemory(dev, memStageGamma_, 0, gammaSize, 0, &mapped);
        memcpy(mapped, gamma, static_cast<size_t>(gammaSize));
        vkUnmapMemory(dev, memStageGamma_);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy copy{};
        copy.srcOffset = 0;
        copy.dstOffset = 0;
        copy.size = gammaSize;
        vkCmdCopyBuffer(cmd, stageGamma_, bufGamma_, 1, &copy);
        ctx_.submitCommandBuffer(cmd);
    }

    return true;
}


bool VulkanAssembler::dispatchFacePass(uint32_t nInternalFaces)
{
    VkDevice dev = ctx_.device();

    // Allocate descriptor set
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = facePool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &faceDsl_;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(dev, &ai, &ds) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to allocate face descriptor set\n";
        return false;
    }

    writeFaceDescriptors(ds, bufGamma_);

    // Dispatch
    uint32_t nWG = (nInternalFaces + workgroupSize_ - 1) / workgroupSize_;
    uint32_t nFacesPush = nInternalFaces;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, facePipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, faceLayout_, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, faceLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nFacesPush);
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    // Free descriptor set
    vkFreeDescriptorSets(dev, facePool_, 1, &ds);

    return true;
}


bool VulkanAssembler::dispatchCellPass
(
    const int32_t* rowPtr,
    const int32_t* faces,
    uint32_t nCells,
    uint32_t nColors,
    const List<List<label>>& colorGroups
)
{
    VkDevice dev = ctx_.device();

    // Upload rowPtr and faces CSR data
    VkDeviceSize rowPtrSize = sizeof(int32_t) * (nCells + 1);

    // Note: facesSize was removed (dead code) - actual size is computed below
    // as nNonZeros = rowPtr[nCells] to avoid heuristic sizing

    // For faces buffer: we need to know nNonZeros.
    // faces buffer should be sized at (rowPtr[nCells] * sizeof(int32_t)).
    // We'll pass facesSize = 0 here and upload separately. The caller should pre-upload
    // faces data. For now, assume faces are already in bufFaces_ (uploaded externally).

    // Actually, let's upload rowPtr here directly via a staging buffer.
    // For faces, we need to re-allocate bufFaces_ with correct size.
    // Simpler approach: allocate faces buffer lazily on first call.

    if (faces && rowPtr && nCells > 0)
    {
        VkDeviceSize nNonZeros = rowPtr[nCells];
        VkDeviceSize actualFacesSize = sizeof(int32_t) * static_cast<size_t>(nNonZeros);

        // Reallocate faces buffer if needed
        if (bufFaces_ == VK_NULL_HANDLE || actualFacesSize > 0)
        {
            if (bufFaces_) { vkDestroyBuffer(dev, bufFaces_, nullptr); bufFaces_ = VK_NULL_HANDLE; }
            if (memFaces_) { vkFreeMemory(dev, memFaces_, nullptr); memFaces_ = VK_NULL_HANDLE; }

            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = actualFacesSize;
            bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            vkCreateBuffer(dev, &bi, nullptr, &bufFaces_);

            VkMemoryRequirements mr;
            vkGetBufferMemoryRequirements(dev, bufFaces_, &mr);
            uint32_t mt = UINT32_MAX;
            for (uint32_t i = 0; i < ctx_.memProps().memoryTypeCount; i++)
                if ((mr.memoryTypeBits & (1u << i)) &&
                    (ctx_.memProps().memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                    { mt = i; break; }
            if (mt == UINT32_MAX) mt = 0;

            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = mt;
            vkAllocateMemory(dev, &ai, nullptr, &memFaces_);
            vkBindBufferMemory(dev, bufFaces_, memFaces_, 0);

            // Upload via staging: create temporary staging buffer
            VkBufferCreateInfo stBi{};
            stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            stBi.size = actualFacesSize;
            stBi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            VkBuffer stageFaces;
            VkDeviceMemory memStageFaces;
            vkCreateBuffer(dev, &stBi, nullptr, &stageFaces);
            VkMemoryRequirements stMr;
            vkGetBufferMemoryRequirements(dev, stageFaces, &stMr);
            uint32_t stMt = UINT32_MAX;
            for (uint32_t i = 0; i < ctx_.memProps().memoryTypeCount; i++)
                if ((mr.memoryTypeBits & (1u << i)) &&
                    (ctx_.memProps().memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    { stMt = i; break; }
            VkMemoryAllocateInfo stAi{};
            stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            stAi.allocationSize = stMr.size;
            stAi.memoryTypeIndex = stMt;
            vkAllocateMemory(dev, &stAi, nullptr, &memStageFaces);
            vkBindBufferMemory(dev, stageFaces, memStageFaces, 0);

            void* mapped;
            vkMapMemory(dev, memStageFaces, 0, actualFacesSize, 0, &mapped);
            memcpy(mapped, faces, static_cast<size_t>(actualFacesSize));
            vkUnmapMemory(dev, memStageFaces);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();
            VkBufferCopy copy{};
            copy.srcOffset = 0;
            copy.dstOffset = 0;
            copy.size = actualFacesSize;
            vkCmdCopyBuffer(cmd, stageFaces, bufFaces_, 1, &copy);
            ctx_.submitCommandBuffer(cmd);

            vkDestroyBuffer(dev, stageFaces, nullptr);
            vkFreeMemory(dev, memStageFaces, nullptr);
        }
    }

    // ================================================================
    // Build and upload cellMap[]: maps colorPos → actual cell index
    // ================================================================
    // Flatten colorGroups into a linear array:
    //   cellMap[0..color0Count-1] = colorGroups[0][0..]
    //   cellMap[color0Count..color0Count+color1Count-1] = colorGroups[1][0..]
    //   etc.
    // The shader uses: uint cell = cellMap[pc.colorStart + localIdx]
    {
        std::vector<int32_t> cellMapHost(nCells);
        uint32_t offset = 0;
        for (uint32_t c = 0; c < nColors; c++)
        {
            for (const auto& cellIdx : colorGroups[c])
            {
                if (offset < nCells)
                {
                    cellMapHost[offset++] = static_cast<int32_t>(cellIdx);
                }
            }
        }

        // (Re-)allocate cellMap GPU buffer
        VkDeviceSize cellMapSize = sizeof(int32_t) * nCells;
        if (bufCellMap_ != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(dev, bufCellMap_, nullptr);
            bufCellMap_ = VK_NULL_HANDLE;
        }
        if (memCellMap_ != VK_NULL_HANDLE)
        {
            vkFreeMemory(dev, memCellMap_, nullptr);
            memCellMap_ = VK_NULL_HANDLE;
        }

        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = cellMapSize;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(dev, &bi, nullptr, &bufCellMap_);

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, bufCellMap_, &mr);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < ctx_.memProps().memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (ctx_.memProps().memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                { mt = i; break; }
        if (mt == UINT32_MAX) mt = 0;

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mt;
        vkAllocateMemory(dev, &ai, nullptr, &memCellMap_);
        vkBindBufferMemory(dev, bufCellMap_, memCellMap_, 0);

        // Upload via staging
        VkBufferCreateInfo stBi{};
        stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        stBi.size = cellMapSize;
        stBi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        stBi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer stageCellMap;
        VkDeviceMemory memStageCellMap;
        vkCreateBuffer(dev, &stBi, nullptr, &stageCellMap);
        VkMemoryRequirements stMr;
        vkGetBufferMemoryRequirements(dev, stageCellMap, &stMr);
        uint32_t stMt = UINT32_MAX;
        for (uint32_t i = 0; i < ctx_.memProps().memoryTypeCount; i++)
            if ((stMr.memoryTypeBits & (1u << i)) &&
                (ctx_.memProps().memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { stMt = i; break; }
        VkMemoryAllocateInfo stAi{};
        stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        stAi.allocationSize = stMr.size;
        stAi.memoryTypeIndex = stMt;
        vkAllocateMemory(dev, &stAi, nullptr, &memStageCellMap);
        vkBindBufferMemory(dev, stageCellMap, memStageCellMap, 0);

        void* mapped;
        vkMapMemory(dev, memStageCellMap, 0, cellMapSize, 0, &mapped);
        memcpy(mapped, cellMapHost.data(), static_cast<size_t>(cellMapSize));
        vkUnmapMemory(dev, memStageCellMap);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy copy{};
        copy.srcOffset = 0;
        copy.dstOffset = 0;
        copy.size = cellMapSize;
        vkCmdCopyBuffer(cmd, stageCellMap, bufCellMap_, 1, &copy);
        ctx_.submitCommandBuffer(cmd);

        vkDestroyBuffer(dev, stageCellMap, nullptr);
        vkFreeMemory(dev, memStageCellMap, nullptr);
    }

    // Allocate descriptor sets for all colors
    std::vector<VkDescriptorSet> dsArr(nColors);
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = cellPool_;
    ai.descriptorSetCount = nColors;
    std::vector<VkDescriptorSetLayout> layouts(nColors, cellDsl_);
    ai.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(dev, &ai, dsArr.data()) != VK_SUCCESS)
    {
        std::cerr << "VulkanAssembler: failed to allocate cell descriptor sets\n";
        return false;
    }

    // Pre-allocate CSR data staging buffer if needed
    if (rowPtr && nCells > 0)
    {
        VkDeviceSize rowPtrSize = sizeof(int32_t) * (nCells + 1);
        VkBufferCreateInfo stBi{};
        stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        stBi.size = rowPtrSize;
        stBi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer stageRowPtr;
        VkDeviceMemory memStageRowPtr;
        vkCreateBuffer(dev, &stBi, nullptr, &stageRowPtr);
        VkMemoryRequirements stMr;
        vkGetBufferMemoryRequirements(dev, stageRowPtr, &stMr);
        uint32_t stMt = UINT32_MAX;
        for (uint32_t i = 0; i < ctx_.memProps().memoryTypeCount; i++)
            if ((stMr.memoryTypeBits & (1u << i)) &&
                (ctx_.memProps().memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { stMt = i; break; }
        VkMemoryAllocateInfo stAi{};
        stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        stAi.allocationSize = stMr.size;
        stAi.memoryTypeIndex = stMt;
        vkAllocateMemory(dev, &stAi, nullptr, &memStageRowPtr);
        vkBindBufferMemory(dev, stageRowPtr, memStageRowPtr, 0);

        void* mapped;
        vkMapMemory(dev, memStageRowPtr, 0, rowPtrSize, 0, &mapped);
        memcpy(mapped, rowPtr, static_cast<size_t>(rowPtrSize));
        vkUnmapMemory(dev, memStageRowPtr);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy copy{};
        copy.srcOffset = 0;
        copy.dstOffset = 0;
        copy.size = rowPtrSize;
        vkCmdCopyBuffer(cmd, stageRowPtr, bufRowPtr_, 1, &copy);
        ctx_.submitCommandBuffer(cmd);

        vkDestroyBuffer(dev, stageRowPtr, nullptr);
        vkFreeMemory(dev, memStageRowPtr, nullptr);
    }

    // Dispatch per color group
    for (uint32_t c = 0; c < nColors; c++)
    {
        uint32_t colorCount = static_cast<uint32_t>(colorGroups[c].size());
        if (colorCount == 0) continue;

        // Compute colorStart as cumulative sum of previous color counts
        uint32_t colorStart = 0;
        for (uint32_t k = 0; k < c; k++)
            colorStart += static_cast<uint32_t>(colorGroups[k].size());

        // Write descriptor set (now includes cellMap at binding 5)
        writeCellDescriptors(dsArr[c], bufFaceCoeff_, bufDiag_, bufCellMap_, bufRowPtr_, bufFaces_);

        // Push constants: { colorStart, colorCount, n, pad }
        struct { uint32_t colorStart; uint32_t colorCount; uint32_t n; uint32_t pad; } pc;
        pc.colorStart = colorStart;
        pc.colorCount = colorCount;
        pc.n = nCells;
        pc.pad = 0;

        uint32_t nWG = (colorCount + workgroupSize_ - 1) / workgroupSize_;
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cellPipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cellLayout_, 0, 1, &dsArr[c], 0, nullptr);
        vkCmdPushConstants(cmd, cellLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
        vkCmdDispatch(cmd, nWG, 1, 1);
        ctx_.submitCommandBuffer(cmd);

        // Inter-color barrier: current color's writes must be visible to next color
        if (c < nColors - 1)
        {
            VkCommandBuffer barrierCmd = ctx_.createCommandBuffer();
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                barrierCmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr
            );
            ctx_.submitCommandBuffer(barrierCmd);
        }
    }

    vkFreeDescriptorSets(dev, cellPool_, nColors, dsArr.data());
    return true;
}


// * * * * * * * * * * * * * * * * Public API * * * * * * * * * * * * * * * //

VulkanAssembler::Result VulkanAssembler::assemble
(
    const float* gamma,
    const int32_t* owner,
    const int32_t* rowPtr,
    const int32_t* faces,
    uint32_t nInternalFaces,
    uint32_t nCells,
    uint32_t nNonZeros,
    uint32_t nColors,
    const List<List<label>>& colorGroups
)
{
    (void)owner; // owner[] is dead data — kept for API compatibility
    Result result{};
    result.bufDiag = VK_NULL_HANDLE;
    result.bufUpper = VK_NULL_HANDLE;
    result.bufLower = VK_NULL_HANDLE;
    result.bufFaceCoeff = VK_NULL_HANDLE;

    if (!initialized_)
    {
        std::cerr << "VulkanAssembler::assemble: not initialized\n";
        return result;
    }

    // Allocate buffers (reuses existing if dimensions match)
    if (!allocateBuffers(nInternalFaces, nCells))
    {
        std::cerr << "VulkanAssembler::assemble: buffer allocation failed\n";
        return result;
    }

    // Upload face data (gamma only — owner[] is dead data, not read by any shader)
    if (!uploadFaceData(gamma, nInternalFaces))
    {
        std::cerr << "VulkanAssembler::assemble: upload failed\n";
        return result;
    }

    // --- Pass 1: Per-face assembly ---
    if (!dispatchFacePass(nInternalFaces))
    {
        std::cerr << "VulkanAssembler::assemble: Pass 1 failed\n";
        return result;
    }

    // Barrier: Pass 1 writes → Pass 2 reads
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Pass 2: Multi-color cell assembly ---
    if (!dispatchCellPass(rowPtr, faces, nCells, nColors, colorGroups))
    {
        std::cerr << "VulkanAssembler::assemble: Pass 2 failed\n";
        return result;
    }

    // Barrier: Pass 2 writes → PCG reads
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        ctx_.submitCommandBuffer(cmd);
    }

    result.bufDiag = bufDiag_;
    result.bufUpper = bufUpper_;
    result.bufLower = bufLower_;
    result.bufFaceCoeff = bufFaceCoeff_;

    return result;
}


bool VulkanAssembler::downloadResult
(
    float* diag,
    float* upper,
    float* lower,
    uint32_t nCells,
    uint32_t nInternalFaces
) const
{
    VkDevice dev = ctx_.device();

    // Download diag
    if (diag && nCells > 0)
    {
        VkDeviceSize diagSize = sizeof(float) * nCells;
        void* mapped;
        vkMapMemory(dev, memDiag_, 0, diagSize, 0, &mapped);
        memcpy(diag, mapped, static_cast<size_t>(diagSize));
        vkUnmapMemory(dev, memDiag_);
    }

    // Download upper/lower via staging
    if (upper && nInternalFaces > 0)
    {
        VkDeviceSize size = sizeof(float) * nInternalFaces;
        // Create temporary staging buffer for readback
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer stage;
        vkCreateBuffer(dev, &bi, nullptr, &stage);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, stage, &mr);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < ctx_.memProps().memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (ctx_.memProps().memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { mt = i; break; }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mt;
        VkDeviceMemory mem;
        vkAllocateMemory(dev, &ai, nullptr, &mem);
        vkBindBufferMemory(dev, stage, mem, 0);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy copy{};
        copy.srcOffset = 0;
        copy.dstOffset = 0;
        copy.size = size;
        vkCmdCopyBuffer(cmd, bufUpper_, stage, 1, &copy);
        ctx_.submitCommandBuffer(cmd);

        void* mapped;
        vkMapMemory(dev, mem, 0, size, 0, &mapped);
        memcpy(upper, mapped, static_cast<size_t>(size));
        vkUnmapMemory(dev, mem);

        vkDestroyBuffer(dev, stage, nullptr);
        vkFreeMemory(dev, mem, nullptr);
    }

    if (lower && nInternalFaces > 0)
    {
        VkDeviceSize size = sizeof(float) * nInternalFaces;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer stage;
        vkCreateBuffer(dev, &bi, nullptr, &stage);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, stage, &mr);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < ctx_.memProps().memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (ctx_.memProps().memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { mt = i; break; }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mt;
        VkDeviceMemory mem;
        vkAllocateMemory(dev, &ai, nullptr, &mem);
        vkBindBufferMemory(dev, stage, mem, 0);

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy copy{};
        copy.srcOffset = 0;
        copy.dstOffset = 0;
        copy.size = size;
        vkCmdCopyBuffer(cmd, bufLower_, stage, 1, &copy);
        ctx_.submitCommandBuffer(cmd);

        void* mapped;
        vkMapMemory(dev, mem, 0, size, 0, &mapped);
        memcpy(lower, mapped, static_cast<size_t>(size));
        vkUnmapMemory(dev, mem);

        vkDestroyBuffer(dev, stage, nullptr);
        vkFreeMemory(dev, mem, nullptr);
    }

    return true;
}


bool VulkanAssembler::downloadDiagOnly(float* diag, uint32_t nCells) const
{
    VkDevice dev = ctx_.device();
    if (!diag || nCells == 0) return false;

    VkDeviceSize diagSize = sizeof(float) * nCells;
    void* mapped;
    vkMapMemory(dev, memDiag_, 0, diagSize, 0, &mapped);
    memcpy(diag, mapped, static_cast<size_t>(diagSize));
    vkUnmapMemory(dev, memDiag_);
    return true;
}


// * * * * * * * * * * * * * * * * Cleanup * * * * * * * * * * * * * * * * //

void VulkanAssembler::destroy()
{
    VkDevice dev = ctx_.device();

    freeBuffers();

    if (facePipeline_) { vkDestroyPipeline(dev, facePipeline_, nullptr); facePipeline_ = VK_NULL_HANDLE; }
    if (faceLayout_) { vkDestroyPipelineLayout(dev, faceLayout_, nullptr); faceLayout_ = VK_NULL_HANDLE; }
    if (faceDsl_) { vkDestroyDescriptorSetLayout(dev, faceDsl_, nullptr); faceDsl_ = VK_NULL_HANDLE; }
    if (facePool_) { vkDestroyDescriptorPool(dev, facePool_, nullptr); facePool_ = VK_NULL_HANDLE; }
    if (cellPipeline_) { vkDestroyPipeline(dev, cellPipeline_, nullptr); cellPipeline_ = VK_NULL_HANDLE; }
    if (cellLayout_) { vkDestroyPipelineLayout(dev, cellLayout_, nullptr); cellLayout_ = VK_NULL_HANDLE; }
    if (cellDsl_) { vkDestroyDescriptorSetLayout(dev, cellDsl_, nullptr); cellDsl_ = VK_NULL_HANDLE; }
    if (cellPool_) { vkDestroyDescriptorPool(dev, cellPool_, nullptr); cellPool_ = VK_NULL_HANDLE; }
    if (faceModule_) { vkDestroyShaderModule(dev, faceModule_, nullptr); faceModule_ = VK_NULL_HANDLE; }
    if (cellModule_) { vkDestroyShaderModule(dev, cellModule_, nullptr); cellModule_ = VK_NULL_HANDLE; }

    initialized_ = false;
}


// * * * * * * * * * * * * * * * * Diagnostics * * * * * * * * * * * * * * * //

void VulkanAssembler::printInfo() const
{
    std::cout << "VulkanAssembler Status: " << (initialized_ ? "OK" : "NOT INITIALIZED") << "\n";
    std::cout << "  Workgroup size: " << workgroupSize_ << "\n";
    std::cout << "  Cached buffers: " << cachedNCells_ << " cells, "
              << cachedNInternalFaces_ << " internal faces\n";
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
