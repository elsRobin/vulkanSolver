// vkUtils.H — Reusable Vulkan Compute Utilities (header-only)
//
// Extracted from testSolver_mini.C for reuse by miniFoam, benchmarkGPU,
// and any standalone Vulkan compute application.
//
// Provides:
//   VkCtx          — Vulkan instance/device/queue/command-pool lifecycle
//   GpuBuf         — Buffer allocation + host upload/download
//   loadSpv()      — SPIR-V binary loader
//   PipelineBundle — Pipeline + layout + DSL + shader module + descriptor pool/set
//   createPipeline()  — One-call compute pipeline factory
//   writeDescriptorSet() — Bulk descriptor set writer from GpuBuf[]
//
// Usage:
//   #include "vkUtils.H"
//   VkCtx ctx; ctx.init();
//   auto spv = loadSpv("shader.comp.spv");
//   auto pipe = createPipeline(ctx, "shader.comp.spv", numBindings, pushSize);
//   GpuBuf buf; buf.create(ctx, size, usage, memProps);
//   buf.upload(ctx, data, size);
//   ...
//   ctx.cleanup();
//
// Dependencies: vulkan.h (Vulkan SDK), <vector>, <iostream>, <fstream>,
//               <cstring>, <cstdint>

#pragma once

#define NOMINMAX
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <cstring>
#include <cstdint>

// ============================================================================
// VkCtx — Vulkan Context
// ============================================================================
// Manages instance → physical device → device → queue → command pool.
// All standalone tests use this identical pattern.
struct VkCtx {
    VkInstance                      inst    = VK_NULL_HANDLE;
    VkPhysicalDevice                gpu     = VK_NULL_HANDLE;
    VkDevice                        dev     = VK_NULL_HANDLE;
    VkQueue                         q       = VK_NULL_HANDLE;
    VkCommandPool                   cp      = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};

    /// Initialize Vulkan stack. Returns false on failure.
    bool init(const char* appName = "vkUtilsApp") {
        VkApplicationInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName   = appName;
        ai.apiVersion        = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
            std::cerr << "[VkCtx] vkCreateInstance failed\n";
            return false;
        }

        uint32_t ngpu = 0;
        vkEnumeratePhysicalDevices(inst, &ngpu, nullptr);
        if (ngpu == 0) {
            std::cerr << "[VkCtx] No Vulkan GPU found\n";
            return false;
        }
        std::vector<VkPhysicalDevice> gpus(ngpu);
        vkEnumeratePhysicalDevices(inst, &ngpu, gpus.data());
        gpu  = gpus[0];
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);

        float qp = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount       = 1;
        qci.pQueuePriorities = &qp;

        VkDeviceCreateInfo dci{};
        dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount    = 1;
        dci.pQueueCreateInfos       = &qci;
        if (vkCreateDevice(gpu, &dci, nullptr, &dev) != VK_SUCCESS) {
            std::cerr << "[VkCtx] vkCreateDevice failed\n";
            return false;
        }
        vkGetDeviceQueue(dev, 0, 0, &q);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        vkCreateCommandPool(dev, &cpci, nullptr, &cp);

        return true;
    }

    /// Allocate a one-time-use primary command buffer (already begun).
    VkCommandBuffer allocCmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool        = cp;
        ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        vkAllocateCommandBuffers(dev, &ai, &cb);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        return cb;
    }

    /// End + submit + wait + free a command buffer. Returns false on error.
    bool submit(VkCommandBuffer cb) {
        if (vkEndCommandBuffer(cb) != VK_SUCCESS) {
            std::cerr << "[VkCtx] vkEndCommandBuffer failed\n";
        }
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cb;

        VkResult r2 = vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        if (r2 != VK_SUCCESS) {
            std::cerr << "[VkCtx] vkQueueSubmit FAILED: " << r2
                      << (r2 == VK_ERROR_DEVICE_LOST ? " (DEVICE_LOST)" : "") << "\n";
            vkFreeCommandBuffers(dev, cp, 1, &cb);
            return false;
        }
        vkQueueWaitIdle(q);
        vkFreeCommandBuffers(dev, cp, 1, &cb);
        return true;
    }

    void cleanup() {
        if (cp)   vkDestroyCommandPool(dev, cp, nullptr);
        if (dev)  vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
        inst = VK_NULL_HANDLE;
        dev  = VK_NULL_HANDLE;
        cp   = VK_NULL_HANDLE;
    }
};

// ============================================================================
// GpuBuf — GPU Buffer Helper
// ============================================================================
// Wraps VkBuffer + VkDeviceMemory with HOST_VISIBLE map/unmap I/O.
// Suitable for moderate-size buffers (< 100 MB) where simplicity > bandwidth.
struct GpuBuf {
    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize   sz  = 0;

    bool create(VkCtx& ctx, VkDeviceSize size,
                VkBufferUsageFlags usage,
                VkMemoryPropertyFlags props)
    {
        sz = size;
        VkBufferCreateInfo bi{};
        bi.sType        = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size         = size;
        bi.usage        = usage;
        bi.sharingMode  = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(ctx.dev, &bi, nullptr, &buf) != VK_SUCCESS) {
            std::cerr << "[GpuBuf] vkCreateBuffer failed (size=" << size << ")\n";
            return false;
        }

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);

        uint32_t mi = ~0u;
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (ctx.mp.memoryTypes[i].propertyFlags & props) == props)
            { mi = i; break; }
        }
        if (mi == ~0u) {
            std::cerr << "[GpuBuf] No suitable memory type found\n";
            return false;
        }

        VkMemoryAllocateInfo ai{};
        ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize  = mr.size;
        ai.memoryTypeIndex = mi;
        if (vkAllocateMemory(ctx.dev, &ai, nullptr, &mem) != VK_SUCCESS) {
            std::cerr << "[GpuBuf] vkAllocateMemory failed\n";
            return false;
        }
        vkBindBufferMemory(ctx.dev, buf, mem, 0);
        return true;
    }

    void upload(VkCtx& ctx, const void* data, VkDeviceSize size) {
        void* mapped = nullptr;
        VkResult r = vkMapMemory(ctx.dev, mem, 0, size, 0, &mapped);
        if (r != VK_SUCCESS || !mapped) {
            std::cerr << "[GpuBuf] upload: vkMapMemory failed (err=" << r << ")\n";
            return;
        }
        std::memcpy(mapped, data, (size_t)size);
        vkUnmapMemory(ctx.dev, mem);
    }

    void download(VkCtx& ctx, void* dst, VkDeviceSize size) {
        void* mapped = nullptr;
        VkResult r = vkMapMemory(ctx.dev, mem, 0, size, 0, &mapped);
        if (r != VK_SUCCESS || !mapped) {
            std::cerr << "[GpuBuf] download: vkMapMemory failed (err=" << r << ")\n";
            return;
        }
        std::memcpy(dst, mapped, (size_t)size);
        vkUnmapMemory(ctx.dev, mem);
    }

    void destroy(VkCtx& ctx) {
        if (buf) { vkDestroyBuffer(ctx.dev, buf, nullptr);  buf = VK_NULL_HANDLE; }
        if (mem) { vkFreeMemory(ctx.dev, mem, nullptr);  mem = VK_NULL_HANDLE; }
        sz = 0;
    }
};

// ============================================================================
// loadSpv() — SPIR-V Binary Loader
// ============================================================================
/// Reads a .spv file into a vector of uint32_t words.
inline std::vector<uint32_t> loadSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "[loadSpv] Cannot open " << path << "\n";
        return {};
    }
    size_t sz = f.tellg();
    f.seekg(0);
    std::vector<uint32_t> code(sz / 4);  // SPIR-V is always word-aligned
    f.read((char*)code.data(), sz);
    return code;
}

// ============================================================================
// PipelineBundle — Compute Pipeline Resource Holder
// ============================================================================
// Groups all Vulkan objects that comprise one compute pipeline so they can
// be created / destroyed together.  Used by createPipeline() below.
struct PipelineBundle {
    VkPipeline            pipe = VK_NULL_HANDLE;
    VkPipelineLayout      play = VK_NULL_HANDLE;
    VkShaderModule        mod  = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl  = VK_NULL_HANDLE;
    VkDescriptorPool      dp   = VK_NULL_HANDLE;
    VkDescriptorSet       ds   = VK_NULL_HANDLE;

    void destroy(VkDevice dev) {
        if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
        if (play) vkDestroyPipelineLayout(dev, play, nullptr);
        if (dsl)  vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (mod)  vkDestroyShaderModule(dev, mod, nullptr);
        if (dp)   vkDestroyDescriptorPool(dev, dp, nullptr);
        pipe = VK_NULL_HANDLE;
        play = VK_NULL_HANDLE;
        mod  = VK_NULL_HANDLE;
        dsl  = VK_NULL_HANDLE;
        dp   = VK_NULL_HANDLE;
        ds   = VK_NULL_HANDLE;
    }
};

// ============================================================================
// createPipeline() — Compute Pipeline Factory
// ============================================================================
/// Creates a complete compute pipeline bundle from a .spv file path.
///
/// \param ctx          Vulkan context (provides device)
/// \param spvPath      Path to compiled .spv file (also used for loadSpv)
/// \param numBindings  Number of storage buffer bindings (all STORAGE_BUFFER)
/// \param pushSize     Push constant range size in bytes (0 if none)
/// \return             PipelineBundle with all resources allocated
///
/// Typical usage:
///   auto pipe = createPipeline(ctx, "shaders/pbicg_steps.spv", 9, 32);
///   // pipe.pipe, pipe.play, pipe.ds are ready for dispatch
inline PipelineBundle createPipeline(VkCtx& ctx, const char* spvPath,
                                     uint32_t numBindings, uint32_t pushSize)
{
    PipelineBundle b;

    // --- Shader module ---
    auto spv = loadSpv(spvPath);
    if (spv.empty()) {
        std::cerr << "[createPipeline] Cannot load " << spvPath << "\n";
        return b;
    }

    VkShaderModuleCreateInfo sci{};
    sci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sci.codeSize = spv.size() * 4;
    sci.pCode    = spv.data();
    vkCreateShaderModule(ctx.dev, &sci, nullptr, &b.mod);

    // --- Descriptor set layout (uniform binding pattern) ---
    VkDescriptorSetLayoutBinding* bindings =
        new VkDescriptorSetLayoutBinding[numBindings];
    for (uint32_t i = 0; i < numBindings; i++) {
        bindings[i].binding         = i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType                  = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount           = numBindings;
    dslCi.pBindings              = bindings;
    vkCreateDescriptorSetLayout(ctx.dev, &dslCi, nullptr, &b.dsl);
    delete[] bindings;

    // --- Pipeline layout ---
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset     = 0;
    pcr.size       = pushSize;

    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount         = 1;
    plCi.pSetLayouts            = &b.dsl;
    plCi.pushConstantRangeCount = (pushSize > 0) ? 1u : 0u;
    plCi.pPushConstantRanges    = (pushSize > 0) ? &pcr : nullptr;
    vkCreatePipelineLayout(ctx.dev, &plCi, nullptr, &b.play);

    // --- Compute pipeline ---
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = b.mod;
    stage.pName  = "main";

    VkComputePipelineCreateInfo piCi{};
    piCi.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    piCi.stage  = stage;
    piCi.layout = b.play;

    VkResult pipeRes = vkCreateComputePipelines(
        ctx.dev, VK_NULL_HANDLE, 1, &piCi, nullptr, &b.pipe);
    if (pipeRes != VK_SUCCESS) {
        std::cerr << "[createPipeline] vkCreateComputePipelines FAILED: "
                  << pipeRes << " for " << spvPath << "\n";
    }

    // --- Descriptor pool + allocate set ---
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, numBindings};
    VkDescriptorPoolCreateInfo dpCi{};
    dpCi.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCi.maxSets       = 1;
    dpCi.poolSizeCount = 1;
    dpCi.pPoolSizes    = &dps;
    vkCreateDescriptorPool(ctx.dev, &dpCi, nullptr, &b.dp);

    VkDescriptorSetAllocateInfo dsAi{};
    dsAi.sType           = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAi.descriptorPool  = b.dp;
    dsAi.descriptorSetCount = 1;
    dsAi.pSetLayouts      = &b.dsl;
    vkAllocateDescriptorSets(ctx.dev, &dsAi, &b.ds);

    return b;
}

// ============================================================================
// writeDescriptorSet() — Bulk Descriptor Set Writer
// ============================================================================
/// Writes `count` storage buffer descriptors from a GpuBuf[] array into a
/// descriptor set.  Binding index = array index (0-based).
///
/// \param dev   Vulkan device
/// \param ds    Target descriptor set
/// \param count Number of buffers (= number of bindings)
/// \param bufs  Array of GpuBuf instances (must have >= count elements)
inline void writeDescriptorSet(VkDevice dev, VkDescriptorSet ds,
                               uint32_t count, GpuBuf bufs[])
{
    VkDescriptorBufferInfo* bi = new VkDescriptorBufferInfo[count];
    VkWriteDescriptorSet*   ws = new VkWriteDescriptorSet[count];
    for (uint32_t i = 0; i < count; i++) {
        bi[i]               = {bufs[i].buf, 0, VK_WHOLE_SIZE};
        ws[i].sType         = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].pNext         = nullptr;
        ws[i].dstSet        = ds;
        ws[i].dstBinding    = i;
        ws[i].dstArrayElement = 0;
        ws[i].descriptorCount = 1;
        ws[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pImageInfo      = nullptr;
        ws[i].pBufferInfo     = &bi[i];
        ws[i].pTexelBufferView = nullptr;
    }
    vkUpdateDescriptorSets(dev, count, ws, 0, nullptr);
    delete[] bi;
    delete[] ws;
}
