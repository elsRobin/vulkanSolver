/*---------------------------------------------------------------------------*\
  vulkanHalo.C — Phase 5: MPI Halo Synchronization Implementation
\*---------------------------------------------------------------------------*/

#include "vulkan_halo.hpp"
#include "vulkan_solver.hpp"
#include <cstring>
#include <fstream>
#include <vector>
#include <iostream>

namespace Foam
{

// * * * * * * * * * * * * * * * Construction / Destruction * * * * * * * * * * * * * * * //

VulkanHalo::VulkanHalo(const VulkanComputeContext& ctx)
:
    ctx_(ctx),
    packModule_(VK_NULL_HANDLE),
    packPipeline_(VK_NULL_HANDLE),
    packLayout_(VK_NULL_HANDLE),
    packDsl_(VK_NULL_HANDLE),
    unpackModule_(VK_NULL_HANDLE),
    unpackPipeline_(VK_NULL_HANDLE),
    unpackLayout_(VK_NULL_HANDLE),
    unpackDsl_(VK_NULL_HANDLE),
    unpackPool_(VK_NULL_HANDLE),
    initialized_(false),
    workgroupSize_(64)
{}


VulkanHalo::~VulkanHalo()
{
    destroy();
}


// * * * * * * * * * * * * * * * Initialization * * * * * * * * * * * * * * * //

bool VulkanHalo::initialize
(
    const std::vector<PatchDesc>& patches,
    uint32_t /*nCells*/,
    uint32_t /*nInteriorCells*/
)
{
    if (initialized_)
    {
        destroy();
    }

    patches_ = patches;
    patchBufs_.resize(patches.size());

    // Create pack and unpack shader pipelines
    if (!createPackPipeline())
    {
        std::cerr << "VulkanHalo::initialize: failed to create pack pipeline\n";
        return false;
    }
    if (!createUnpackPipeline())
    {
        std::cerr << "VulkanHalo::initialize: failed to create unpack pipeline\n";
        return false;
    }

    // Allocate per-patch buffers
    for (size_t i = 0; i < patches.size(); i++)
    {
        if (!allocatePatchBuffers(patches[i]))
        {
            std::cerr << "VulkanHalo::initialize: failed to allocate buffers for patch " << i << "\n";
            destroy();
            return false;
        }
    }

    initialized_ = true;
    return true;
}

bool VulkanHalo::createPackPipeline()
{
    VkDevice dev = ctx_.device();

    // Load SPIR-V shader
    std::ifstream file("shaders/pack_halo.spv", std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "VulkanHalo: cannot open shaders/pack_halo.spv\n";
        // Non-fatal: may not be needed for serial runs
        return true;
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

    if (vkCreateShaderModule(dev, &ci, nullptr, &packModule_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create pack shader module\n";
        return false;
    }

    // Descriptor set layout: 3 bindings
    // 0: fieldBuf (RO)
    // 1: sendBuf (WO)
    // 2: interiorCellIds (RO)
    VkDescriptorSetLayoutBinding bindings[3]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 3;
    dslCi.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &packDsl_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create pack DSL\n";
        vkDestroyShaderModule(dev, packModule_, nullptr);
        packModule_ = VK_NULL_HANDLE;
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
    plCi.pSetLayouts = &packDsl_;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &plCi, nullptr, &packLayout_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create pack pipeline layout\n";
        vkDestroyDescriptorSetLayout(dev, packDsl_, nullptr);
        vkDestroyShaderModule(dev, packModule_, nullptr);
        packDsl_ = VK_NULL_HANDLE;
        packModule_ = VK_NULL_HANDLE;
        return false;
    }

    // Compute pipeline
    VkPipelineShaderStageCreateInfo ss{};
    ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ss.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ss.module = packModule_;
    ss.pName = "main";

    VkComputePipelineCreateInfo pipeCi{};
    pipeCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeCi.stage = ss;
    pipeCi.layout = packLayout_;

    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipeCi, nullptr, &packPipeline_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create pack pipeline\n";
        vkDestroyPipelineLayout(dev, packLayout_, nullptr);
        vkDestroyDescriptorSetLayout(dev, packDsl_, nullptr);
        vkDestroyShaderModule(dev, packModule_, nullptr);
        packLayout_ = VK_NULL_HANDLE;
        packDsl_ = VK_NULL_HANDLE;
        packModule_ = VK_NULL_HANDLE;
        return false;
    }

    return true;
}


bool VulkanHalo::createUnpackPipeline()
{
    VkDevice dev = ctx_.device();

    // Load SPIR-V shader
    std::ifstream file("shaders/unpack_halo.spv", std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "VulkanHalo: cannot open shaders/unpack_halo.spv\n";
        // Non-fatal: unpack may not be needed for serial runs
        return true;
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

    if (vkCreateShaderModule(dev, &ci, nullptr, &unpackModule_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create unpack shader module\n";
        return false;
    }

    // Descriptor set layout: 3 bindings (FIX P4: added haloCellIds)
    // 0: recvBuf (RO, from MPI recv)
    // 1: fieldBuf (WO, halo cells in full field)
    // 2: haloCellIds (RO, ghost cell IDs for indirect scatter)
    VkDescriptorSetLayoutBinding bindings[3]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 3;
    dslCi.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &unpackDsl_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create unpack DSL\n";
        vkDestroyShaderModule(dev, unpackModule_, nullptr);
        unpackModule_ = VK_NULL_HANDLE;
        return false;
    }

    // Push constant: { uint nFaces, uint fieldOffset }
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 8;

    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &unpackDsl_;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &plCi, nullptr, &unpackLayout_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create unpack pipeline layout\n";
        vkDestroyDescriptorSetLayout(dev, unpackDsl_, nullptr);
        vkDestroyShaderModule(dev, unpackModule_, nullptr);
        unpackDsl_ = VK_NULL_HANDLE;
        unpackModule_ = VK_NULL_HANDLE;
        return false;
    }

    // Pipeline
    VkPipelineShaderStageCreateInfo ss{};
    ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ss.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ss.module = unpackModule_;
    ss.pName = "main";

    VkComputePipelineCreateInfo pipeCi{};
    pipeCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeCi.stage = ss;
    pipeCi.layout = unpackLayout_;

    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipeCi, nullptr, &unpackPipeline_) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo: failed to create unpack pipeline\n";
        vkDestroyPipelineLayout(dev, unpackLayout_, nullptr);
        vkDestroyDescriptorSetLayout(dev, unpackDsl_, nullptr);
        vkDestroyShaderModule(dev, unpackModule_, nullptr);
        unpackLayout_ = VK_NULL_HANDLE;
        unpackDsl_ = VK_NULL_HANDLE;
        unpackModule_ = VK_NULL_HANDLE;
        return false;
    }

    // Descriptor pool (FIX P4: now 3 bindings per set for unpack)
    {
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = 3 * static_cast<uint32_t>(patches_.size() + 4);
        VkDescriptorPoolCreateInfo poolCi{};
        poolCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolCi.maxSets = static_cast<uint32_t>(patches_.size() + 4);
        poolCi.poolSizeCount = 1;
        poolCi.pPoolSizes = &ps;
        poolCi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if (vkCreateDescriptorPool(dev, &poolCi, nullptr, &unpackPool_) != VK_SUCCESS)
        {
            std::cerr << "VulkanHalo: failed to create unpack descriptor pool\n";
            vkDestroyPipeline(dev, unpackPipeline_, nullptr);
            vkDestroyPipelineLayout(dev, unpackLayout_, nullptr);
            vkDestroyDescriptorSetLayout(dev, unpackDsl_, nullptr);
            vkDestroyShaderModule(dev, unpackModule_, nullptr);
            unpackPipeline_ = VK_NULL_HANDLE;
            unpackLayout_ = VK_NULL_HANDLE;
            unpackDsl_ = VK_NULL_HANDLE;
            unpackModule_ = VK_NULL_HANDLE;
            return false;
        }
    }

    return true;
}


bool VulkanHalo::allocatePatchBuffers(const PatchDesc& patch)
{
    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    PatchBuffers pbuf{};

    // Find HOST_CACHED memory type
    // Priority: HOST_VISIBLE | HOST_CACHED > HOST_VISIBLE | HOST_COHERENT > any HOST_VISIBLE
    auto findHostCachedMemType = [&](VkMemoryRequirements mr) -> uint32_t
    {
        // Try HOST_CACHED first
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags &
                 (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
            {
                return i;
            }
        }
        // Fallback: HOST_VISIBLE | HOST_COHERENT
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags &
                 (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            {
                return i;
            }
        }
        // Fallback: any HOST_VISIBLE
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            {
                return i;
            }
        }
        return UINT32_MAX;
    };

    uint32_t nFaces = patch.nFaces;
    VkDeviceSize bufSize = sizeof(float) * nFaces;

    // Helper: create HOST_CACHED buffer
    auto createHostBuf = [&](VkBuffer& buf, VkDeviceMemory& mem, float*& mapped) -> bool
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = bufSize;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
            return false;
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        uint32_t mt = findHostCachedMemType(mr);
        if (mt == UINT32_MAX)
        {
            vkDestroyBuffer(dev, buf, nullptr);
            return false;
        }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
        {
            vkDestroyBuffer(dev, buf, nullptr);
            return false;
        }
        vkBindBufferMemory(dev, buf, mem, 0);

        // Persistent map
        if (vkMapMemory(dev, mem, 0, bufSize, 0, (void**)&mapped) != VK_SUCCESS)
        {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyBuffer(dev, buf, nullptr);
            return false;
        }

        return true;
    };

    if (!createHostBuf(pbuf.sendBuf, pbuf.sendMem, pbuf.sendMapped))
    {
        std::cerr << "VulkanHalo: failed to allocate send buffer\n";
        return false;
    }

    if (!createHostBuf(pbuf.recvBuf, pbuf.recvMem, pbuf.recvMapped))
    {
        vkUnmapMemory(dev, pbuf.sendMem);
        vkFreeMemory(dev, pbuf.sendMem, nullptr);
        vkDestroyBuffer(dev, pbuf.sendBuf, nullptr);
        std::cerr << "VulkanHalo: failed to allocate recv buffer\n";
        return false;
    }

    // Allocate device-local index buffer for interiorCellIds (pack shader binding 2)
    // FIX P3/P4: Now uses two separate index buffers
    {
        VkDeviceSize idxSize = sizeof(uint32_t) * nFaces;

        // Helper to create and upload a device-local buffer
        auto createAndUploadIdxBuf = [&](VkBuffer& buf, VkDeviceMemory& mem,
                                         const std::vector<uint32_t>& data) -> bool
        {
            if (data.empty()) return true;

            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = idxSize;
            bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
                return false;

            VkMemoryRequirements mr;
            vkGetBufferMemoryRequirements(dev, buf, &mr);
            uint32_t mt = UINT32_MAX;
            for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
                if ((mr.memoryTypeBits & (1u << i)) &&
                    (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                    { mt = i; break; }
            if (mt == UINT32_MAX) mt = 0;
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = mt;
            if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
            {
                vkDestroyBuffer(dev, buf, nullptr);
                return false;
            }
            vkBindBufferMemory(dev, buf, mem, 0);

            // Upload via staging buffer
            VkBufferCreateInfo stBi{};
            stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            stBi.size = idxSize;
            stBi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            VkBuffer stage;
            vkCreateBuffer(dev, &stBi, nullptr, &stage);
            VkMemoryRequirements stMr;
            vkGetBufferMemoryRequirements(dev, stage, &stMr);
            uint32_t stMt = UINT32_MAX;
            for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
                if ((stMr.memoryTypeBits & (1u << i)) &&
                    (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    { stMt = i; break; }
            VkMemoryAllocateInfo stAi{};
            stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            stAi.allocationSize = stMr.size;
            stAi.memoryTypeIndex = stMt;
            VkDeviceMemory stMem;
            vkAllocateMemory(dev, &stAi, nullptr, &stMem);
            vkBindBufferMemory(dev, stage, stMem, 0);

            void* mapped;
            vkMapMemory(dev, stMem, 0, idxSize, 0, &mapped);
            memcpy(mapped, data.data(), static_cast<size_t>(idxSize));
            vkUnmapMemory(dev, stMem);

            VkCommandBuffer cmd = ctx_.createCommandBuffer();
            VkBufferCopy copy{};
            copy.srcOffset = 0; copy.dstOffset = 0; copy.size = idxSize;
            vkCmdCopyBuffer(cmd, stage, buf, 1, &copy);
            ctx_.submitCommandBuffer(cmd);

            vkDestroyBuffer(dev, stage, nullptr);
            vkFreeMemory(dev, stMem, nullptr);
            return true;
        };

        if (!createAndUploadIdxBuf(pbuf.interiorCellIdsBuf, pbuf.interiorCellIdsMem,
                                   patch.interiorCellIds))
        {
            vkUnmapMemory(dev, pbuf.sendMem);
            vkUnmapMemory(dev, pbuf.recvMem);
            vkFreeMemory(dev, pbuf.sendMem, nullptr);
            vkFreeMemory(dev, pbuf.recvMem, nullptr);
            vkDestroyBuffer(dev, pbuf.sendBuf, nullptr);
            vkDestroyBuffer(dev, pbuf.recvBuf, nullptr);
            std::cerr << "VulkanHalo: failed to allocate interiorCellIds buffer\n";
            return false;
        }

        if (!createAndUploadIdxBuf(pbuf.haloCellIdsBuf, pbuf.haloCellIdsMem,
                                   patch.haloCellIds))
        {
            vkUnmapMemory(dev, pbuf.sendMem);
            vkUnmapMemory(dev, pbuf.recvMem);
            vkFreeMemory(dev, pbuf.sendMem, nullptr);
            vkFreeMemory(dev, pbuf.recvMem, nullptr);
            vkDestroyBuffer(dev, pbuf.sendBuf, nullptr);
            vkDestroyBuffer(dev, pbuf.recvBuf, nullptr);
            vkDestroyBuffer(dev, pbuf.interiorCellIdsBuf, nullptr);
            vkFreeMemory(dev, pbuf.interiorCellIdsMem, nullptr);
            std::cerr << "VulkanHalo: failed to allocate haloCellIds buffer\n";
            return false;
        }
    }

    pbuf.sendPosted = false;
    pbuf.recvPosted = false;
    patchBufs_.push_back(pbuf);

    return true;
}


// * * * * * * * * * * * * * * * * Pack/Unpack * * * * * * * * * * * * * * * * //

bool VulkanHalo::packHalo
(
    const VkBuffer& fieldBuf,
    const PatchDesc& patch,
    const PatchBuffers& pbuf
)
{
    // Pack halo values: fieldBuf[interiorCellIds[i]] → sendBuf[i] → MPI_Isend
    //
    // FIX P3: Use pack_halo.comp GPU shader for proper gather operation.
    // The shader reads from fieldBuf using indirect indexing (interiorCellIds)
    // and writes directly to sendBuf (HOST_CACHED).
    // GPU writes are then flushed to CPU cache before MPI_Isend.

    VkDevice dev = ctx_.device();
    uint32_t nFaces = patch.nFaces;

    if (nFaces == 0) return true;
    if (!packPipeline_ || packPipeline_ == VK_NULL_HANDLE)
    {
        std::cerr << "VulkanHalo::packHalo: pack pipeline not initialized\n";
        return false;
    }

    // Allocate descriptor set for pack pipeline (3 bindings)
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = unpackPool_;  // Reuse unpack pool (same max sets)
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &packDsl_;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(dev, &ai, &ds) != VK_SUCCESS)
    {
        std::cerr << "VulkanHalo::packHalo: failed to allocate pack descriptor set\n";
        return false;
    }

    // Write descriptors: binding 0=fieldBuf, 1=sendBuf, 2=interiorCellIds
    VkDescriptorBufferInfo info[3]{};
    info[0].buffer = fieldBuf;                         info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = pbuf.sendBuf;                    info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
    info[2].buffer = pbuf.interiorCellIdsBuf;         info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; i++)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(dev, 3, writes, 0, nullptr);

    // Dispatch pack shader: send[i] = field[interiorCellIds[i]]
    uint32_t nWG = (nFaces + workgroupSize_ - 1) / workgroupSize_;
    uint32_t nFacesPush = nFaces;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, packPipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, packLayout_, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, packLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nFacesPush);
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    vkFreeDescriptorSets(dev, unpackPool_, 1, &ds);

    // Flush sendBuf GPU cache → CPU cache before MPI_Isend
    VkDeviceSize flushSize = sizeof(float) * nFaces;
    VkMappedMemoryRange flushRange{};
    flushRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    flushRange.memory = pbuf.sendMem;
    flushRange.offset = 0;
    flushRange.size = flushSize;
    vkFlushMappedMemoryRanges(dev, 1, &flushRange);

    return true;
}


bool VulkanHalo::unpackHalo
(
    const VkBuffer& fieldBuf,
    const PatchDesc& patch,
    const PatchBuffers& pbuf
)
{
    // FIX P4: unpackHalo now uses 3 bindings:
    //   binding 0: recvBuf (RO, halo values from MPI)
    //   binding 1: fieldBuf (WO, ghost cells in full field)
    //   binding 2: haloCellIdsBuf (RO, indirect cell IDs for scatter)
    VkDevice dev = ctx_.device();
    uint32_t nFaces = patch.nFaces;

    if (nFaces == 0) return true;

    // Allocate descriptor set
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = unpackPool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &unpackDsl_;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(dev, &ai, &ds) != VK_SUCCESS)
        return false;

    // Write descriptors (FIX P4: now 3 bindings including haloCellIds)
    VkDescriptorBufferInfo info[3]{};
    info[0].buffer = pbuf.recvBuf;         info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = fieldBuf;            info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
    info[2].buffer = pbuf.haloCellIdsBuf; info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; i++)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(dev, 3, writes, 0, nullptr);

    // Dispatch: field[haloCellIds[i]] = recv[i]
    uint32_t nWG = (nFaces + workgroupSize_ - 1) / workgroupSize_;
    uint32_t nFacesPush = nFaces;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unpackPipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unpackLayout_, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, unpackLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nFacesPush);
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    vkFreeDescriptorSets(dev, unpackPool_, 1, &ds);

    return true;
}


// * * * * * * * * * * * * * * * Halo Sync * * * * * * * * * * * * * * * //

bool VulkanHalo::syncBoundary
(
    const VkBuffer& fieldBuf,
    VkCommandBuffer /*interiorCmd*/,
    MPI_Comm mpiComm
)
{
    if (!initialized_)
    {
        std::cerr << "VulkanHalo::syncBoundary: not initialized\n";
        return false;
    }

    // For serial runs (no MPI), this is a no-op
    if (!VulkanMPI::isParallel())
    {
        return true;
    }

#if 0 // MPI disabled in standalone
    // Blocking implementation: pack → MPI → unpack (all in one call)
    // This is equivalent to calling beginBoundary() then endBoundary()
    //
    // For overlap with interior GPU computation, use the async API:
    //   beginBoundary(fieldBuf, mpiComm);  // starts pack + MPI comm
    //   // ... interior GPU computation ...
    //   endBoundary(fieldBuf);          // waits + unpacks

    // --- Phase 1: GPU pack + MPI_Isend + MPI_Irecv ---
    if (!beginBoundary(fieldBuf, mpiComm))
    {
        std::cerr << "VulkanHalo::syncBoundary: beginBoundary failed\n";
        return false;
    }

    // --- Phase 2: Wait + unpack ---
    // (In a real scenario, interior GPU computation would happen here)
    if (!endBoundary(fieldBuf))
    {
        std::cerr << "VulkanHalo::syncBoundary: endBoundary failed\n";
        return false;
    }
#endif

    return true;
}


bool VulkanHalo::beginBoundary
(
    const VkBuffer& fieldBuf,
    MPI_Comm mpiComm
)
{
    if (!initialized_) return false;
    if (!VulkanMPI::isParallel()) return true;

#if 0 // MPI disabled in standalone
    // Phase 1: GPU packs halo values to send buffer
    // Phase 2: MPI_Isend + MPI_Irecv (overlap with interior GPU computation)

    for (size_t i = 0; i < patchBufs_.size(); i++)
    {
        PatchBuffers& pbuf = patchBufs_[i];
        PatchDesc& patch = patches_[i];

        if (patch.neighborRank < 0) continue; // local boundary - skip

        uint32_t nFaces = patch.nFaces;
        if (nFaces == 0) continue;

        // --- Phase 1: GPU pack halo values to HOST_CACHED send buffer ---
        // The GPU kernel reads fieldBuf[interiorCellIds] and writes to sendBuf
        if (!packHalo(fieldBuf, patch, pbuf))
        {
            std::cerr << "VulkanHalo::beginBoundary: packHalo failed for patch " << i << "\n";
            return false;
        }

        // --- Phase 2: Post MPI_Isend ---
        MPI_Isend(pbuf.sendMapped, static_cast<int>(nFaces), MPI_FLOAT,
                  patch.neighborRank, 0, mpiComm, &pbuf.sendReq);
        pbuf.sendPosted = true;

        // --- Phase 3: Post MPI_Irecv ---
        MPI_Irecv(pbuf.recvMapped, static_cast<int>(nFaces), MPI_FLOAT,
                  patch.neighborRank, 0, mpiComm, &pbuf.recvReq);
        pbuf.recvPosted = true;
    }
#endif

    return true;
}


bool VulkanHalo::endBoundary
(
    const VkBuffer& fieldBuf
)
{
    if (!initialized_) return false;
    if (!VulkanMPI::isParallel()) return true;

#if 0 // MPI disabled in standalone
    // --- Phase 1: Wait for all MPI sends and receives to complete ---
    std::vector<MPI_Request> reqs;
    for (size_t i = 0; i < patchBufs_.size(); i++)
    {
        if (patches_[i].neighborRank < 0) continue;
        if (patchBufs_[i].sendPosted) reqs.push_back(patchBufs_[i].sendReq);
        if (patchBufs_[i].recvPosted) reqs.push_back(patchBufs_[i].recvReq);
    }

    if (!reqs.empty())
    {
        MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
    }

    // Reset posted flags
    for (size_t i = 0; i < patchBufs_.size(); i++)
    {
        patchBufs_[i].sendPosted = false;
        patchBufs_[i].recvPosted = false;
    }

    // --- Phase 2: Invalidate HOST_CACHED recv buffers (CPU cache → coherent) ---
    // Required for HOST_CACHED memory: CPU wrote via MPI, GPU must see coherent data
    for (size_t i = 0; i < patchBufs_.size(); i++)
    {
        PatchBuffers& pbuf = patchBufs_[i];
        PatchDesc& patch = patches_[i];

        if (patch.neighborRank < 0) continue;
        if (patch.nFaces == 0) continue;

        VkDeviceSize size = sizeof(float) * patch.nFaces;
        VkMappedMemoryRange memRange{};
        memRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        memRange.memory = pbuf.recvMem;
        memRange.offset = 0;
        memRange.size = size;
        vkInvalidateMappedMemoryRanges(ctx_.device(), 1, &memRange);
    }

    // --- Phase 3: GPU unpack received data into field buffer ---
    for (size_t i = 0; i < patchBufs_.size(); i++)
    {
        if (patches_[i].neighborRank < 0) continue;
        if (patches_[i].nFaces == 0) continue;

        if (!unpackHalo(fieldBuf, patches_[i], patchBufs_[i]))
        {
            std::cerr << "VulkanHalo::endBoundary: unpackHalo failed for patch " << i << "\n";
            return false;
        }
    }
#endif

    return true;
}


// * * * * * * * * * * * * * * * Cleanup * * * * * * * * * * * * * * * //

void VulkanHalo::destroy()
{
    VkDevice dev = ctx_.device();

    for (auto& pbuf : patchBufs_)
    {
        if (pbuf.sendMapped)
        {
            vkUnmapMemory(dev, pbuf.sendMem);
            pbuf.sendMapped = nullptr;
        }
        if (pbuf.recvMapped)
        {
            vkUnmapMemory(dev, pbuf.recvMem);
            pbuf.recvMapped = nullptr;
        }
        // FIX P3/P4: Now using interiorCellIdsBuf and haloCellIdsBuf
        if (pbuf.interiorCellIdsBuf) { vkDestroyBuffer(dev, pbuf.interiorCellIdsBuf, nullptr); pbuf.interiorCellIdsBuf = VK_NULL_HANDLE; }
        if (pbuf.interiorCellIdsMem) { vkFreeMemory(dev, pbuf.interiorCellIdsMem, nullptr); pbuf.interiorCellIdsMem = VK_NULL_HANDLE; }
        if (pbuf.haloCellIdsBuf) { vkDestroyBuffer(dev, pbuf.haloCellIdsBuf, nullptr); pbuf.haloCellIdsBuf = VK_NULL_HANDLE; }
        if (pbuf.haloCellIdsMem) { vkFreeMemory(dev, pbuf.haloCellIdsMem, nullptr); pbuf.haloCellIdsMem = VK_NULL_HANDLE; }
        if (pbuf.sendBuf) { vkDestroyBuffer(dev, pbuf.sendBuf, nullptr); pbuf.sendBuf = VK_NULL_HANDLE; }
        if (pbuf.sendMem) { vkFreeMemory(dev, pbuf.sendMem, nullptr); pbuf.sendMem = VK_NULL_HANDLE; }
        if (pbuf.recvBuf) { vkDestroyBuffer(dev, pbuf.recvBuf, nullptr); pbuf.recvBuf = VK_NULL_HANDLE; }
        if (pbuf.recvMem) { vkFreeMemory(dev, pbuf.recvMem, nullptr); pbuf.recvMem = VK_NULL_HANDLE; }
    }

    patchBufs_.clear();
    patches_.clear();

    // FIX P3: Clean up pack pipeline resources
    if (packPipeline_) { vkDestroyPipeline(dev, packPipeline_, nullptr); packPipeline_ = VK_NULL_HANDLE; }
    if (packLayout_) { vkDestroyPipelineLayout(dev, packLayout_, nullptr); packLayout_ = VK_NULL_HANDLE; }
    if (packDsl_) { vkDestroyDescriptorSetLayout(dev, packDsl_, nullptr); packDsl_ = VK_NULL_HANDLE; }
    if (packModule_) { vkDestroyShaderModule(dev, packModule_, nullptr); packModule_ = VK_NULL_HANDLE; }

    if (unpackPipeline_) { vkDestroyPipeline(dev, unpackPipeline_, nullptr); unpackPipeline_ = VK_NULL_HANDLE; }
    if (unpackLayout_) { vkDestroyPipelineLayout(dev, unpackLayout_, nullptr); unpackLayout_ = VK_NULL_HANDLE; }
    if (unpackDsl_) { vkDestroyDescriptorSetLayout(dev, unpackDsl_, nullptr); unpackDsl_ = VK_NULL_HANDLE; }
    if (unpackPool_) { vkDestroyDescriptorPool(dev, unpackPool_, nullptr); unpackPool_ = VK_NULL_HANDLE; }
    if (unpackModule_) { vkDestroyShaderModule(dev, unpackModule_, nullptr); unpackModule_ = VK_NULL_HANDLE; }

    initialized_ = false;
}


// * * * * * * * * * * * * * * * Diagnostics * * * * * * * * * * * * * * * //

void VulkanHalo::printInfo() const
{
    std::cout << "VulkanHalo Status: " << (initialized_ ? "OK" : "NOT INITIALIZED") << "\n";
    std::cout << "  Patches: " << patches_.size() << "\n";
    for (size_t i = 0; i < patches_.size(); i++)
    {
        const auto& p = patches_[i];
        std::cout << "    Patch " << i << ": rank=" << p.neighborRank
                  << ", faces=" << p.nFaces << "\n";
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
