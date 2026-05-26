// testDotOnly.C — Minimal dot product test for pbicg_kernel reduction logic
//
// Tests: Does the GPU compute dot = sum(p[i] * r[i]) = 256 correctly?
//
// Build: cmake --build . --config Release --target testDotOnly
// Run:   ./testDotOnly.exe

#define NOMINMAX
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdint>

// ============================================================
// Minimal Vulkan context
// ============================================================
struct VulkanCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};

    bool init() {
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "testDotOnly";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS)
            { std::cerr << "vkCreateInstance failed\n"; return false; }
        uint32_t ngpu = 0;
        vkEnumeratePhysicalDevices(inst, &ngpu, nullptr);
        if (ngpu == 0) { std::cerr << "No Vulkan GPU!\n"; return false; }
        std::vector<VkPhysicalDevice> gpus(ngpu);
        vkEnumeratePhysicalDevices(inst, &ngpu, gpus.data());
        gpu = gpus[0];
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
        float qp = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &qp;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(gpu, &dci, nullptr, &dev) != VK_SUCCESS)
            { std::cerr << "vkCreateDevice failed\n"; return false; }
        vkGetDeviceQueue(dev, 0, 0, &q);
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        vkCreateCommandPool(dev, &cpci, nullptr, &cp);
        return true;
    }

    VkCommandBuffer allocCmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cp; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        vkAllocateCommandBuffers(dev, &ai, &cb);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        return cb;
    }

    bool submit(VkCommandBuffer cb) {
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q);
        vkFreeCommandBuffers(dev, cp, 1, &cb);
        return true;
    }

    void cleanup() {
        if (cp) vkDestroyCommandPool(dev, cp, nullptr);
        if (dev) vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
    }
};

// ============================================================
// GpuBuf helper
// ============================================================
struct GpuBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize sz = 0;

    bool create(VulkanCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
        sz = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(ctx.dev, &bi, nullptr, &buf);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);
        uint32_t mi = ~0u;
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) && (ctx.mp.memoryTypes[i].propertyFlags & props))
                { mi = i; break; }
        }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size; ai.memoryTypeIndex = mi;
        VkResult res = vkAllocateMemory(ctx.dev, &ai, nullptr, &mem);
        if (res != VK_SUCCESS) { std::cerr << "vkAllocateMemory failed: " << res << "\n"; return false; }
        vkBindBufferMemory(ctx.dev, buf, mem, 0);
        return true;
    }

    bool upload(VulkanCtx& ctx, const void* data, VkDeviceSize size) {
        VkBuffer staging;
        VkDeviceMemory stagingMem;
        VkBufferCreateInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        sbi.size = size; sbi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(ctx.dev, &sbi, nullptr, &staging);
        VkMemoryRequirements smr;
        vkGetBufferMemoryRequirements(ctx.dev, staging, &smr);
        uint32_t smi = ~0u;
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            if ((smr.memoryTypeBits & (1u<<i)) &&
                (ctx.mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { smi = i; break; }
        }
        VkMemoryAllocateInfo sai{};
        sai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        sai.allocationSize = smr.size; sai.memoryTypeIndex = smi;
        vkAllocateMemory(ctx.dev, &sai, nullptr, &stagingMem);
        vkBindBufferMemory(ctx.dev, staging, stagingMem, 0);
        void* mapped;
        vkMapMemory(ctx.dev, stagingMem, 0, size, 0, &mapped);
        std::memcpy(mapped, data, (size_t)size);
        vkUnmapMemory(ctx.dev, stagingMem);
        VkCommandBuffer cb = ctx.allocCmd();
        VkBufferCopy cr{}; cr.srcOffset = 0; cr.dstOffset = 0; cr.size = size;
        vkCmdCopyBuffer(cb, staging, buf, 1, &cr);
        ctx.submit(cb);
        vkDestroyBuffer(ctx.dev, staging, nullptr);
        vkFreeMemory(ctx.dev, stagingMem, nullptr);
        return true;
    }

    bool download(VulkanCtx& ctx, void* dst, VkDeviceSize size) {
        // Try direct map first (for host-visible memory)
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);
        uint32_t mi = ~0u;
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) &&
                (ctx.mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { mi = i; break; }
        }
        if (mi != ~0u) {
            void* mapped;
            vkMapMemory(ctx.dev, mem, 0, size, 0, &mapped);
            std::memcpy(dst, mapped, (size_t)size);
            vkUnmapMemory(ctx.dev, mem);
        } else {
            std::cerr << "Buffer not host-visible!\n";
            return false;
        }
        return true;
    }

    void destroy(VkDevice dev) {
        if (buf) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
        if (mem) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
    }
};

// ============================================================
// Load SPIR-V
// ============================================================
std::vector<uint32_t> loadSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) { std::cerr << "Cannot open " << path << "\n"; return {}; }
    size_t sz = f.tellg(); f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read((char*)code.data(), sz);
    return code;
}

// ============================================================
// Main
// ============================================================
int main() {
    std::cout << "========================================\n";
    std::cout << "  testDotOnly — Minimal dot product test\n";
    std::cout << "========================================\n";

    uint32_t N = 256;
    uint32_t nWg = (N + 255) / 256;
    std::cout << "N=" << N << " nWg=" << nWg << "\n";

    // Build p[0..255]=1, r[0..255]=1  =>  dot = 256
    // Build p[0..255]=1, r[0..255]=2  =>  dot = 512
    std::vector<float> p(N, 1.0f);
    std::vector<float> r(N, 1.0f);
    float expectedDot = N * 1.0f * 1.0f;  // = 256
    std::cout << "Expected dot = " << expectedDot << " (p=1, r=1)\n";

    VulkanCtx ctx;
    if (!ctx.init()) { std::cerr << "Vulkan init failed\n"; return 1; }

    auto spv = loadSpv("shaders/test_dot.spv");
    if (spv.empty()) {
        std::cerr << "Failed to load test_dot.spv\n";
        ctx.cleanup(); return 1;
    }
    std::cout << "Loaded test_dot.spv: " << spv.size() * 4 << " bytes\n";

    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sci.codeSize = spv.size() * 4;
    sci.pCode = spv.data();
    VkResult res = vkCreateShaderModule(ctx.dev, &sci, nullptr, &mod);
    if (res != VK_SUCCESS) { std::cerr << "vkCreateShaderModule failed: " << res << "\n"; ctx.cleanup(); return 1; }

    // Descriptor set: bindings 3=p, 5=r, 12=dotPart, 13=dotRes, 14=ac, 15=info
    VkDescriptorSetLayoutBinding bindings[16]{};
    for (int i = 0; i < 16; i++) {
        bindings[i].binding = (uint32_t)i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 16;
    dslCi.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(ctx.dev, &dslCi, nullptr, &dsl);

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0; pcr.size = 32;
    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1; plCi.pSetLayouts = &dsl;
    plCi.pushConstantRangeCount = 1; plCi.pPushConstantRanges = &pcr;
    VkPipelineLayout play = VK_NULL_HANDLE;
    vkCreatePipelineLayout(ctx.dev, &plCi, nullptr, &play);

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = "main";
    VkComputePipelineCreateInfo piCi{};
    piCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    piCi.stage = stage;
    piCi.layout = play;
    VkPipeline pipe = VK_NULL_HANDLE;
    vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &piCi, nullptr, &pipe);
    std::cout << "Pipeline created\n";

    // Create buffers
    GpuBuf bufP, bufR, bufDotPart, bufDotRes, bufAc, bufInfo;
    auto devOnly = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    auto hostVis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    bufP.create(ctx, N * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufR.create(ctx, N * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufDotPart.create(ctx, nWg * sizeof(float), hostVis, hostVis);
    bufDotRes.create(ctx, sizeof(float), hostVis, hostVis);
    bufAc.create(ctx, sizeof(uint32_t), hostVis, hostVis);
    bufInfo.create(ctx, 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis);

    // Initialize ac = 0
    uint32_t acInit = 0;
    bufAc.upload(ctx, &acInit, sizeof(uint32_t));

    // Upload p and r
    bufP.upload(ctx, p.data(), N * sizeof(float));
    bufR.upload(ctx, r.data(), N * sizeof(float));

    // Descriptor set
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16};
    VkDescriptorPoolCreateInfo dpCi{};
    dpCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCi.maxSets = 1; dpCi.poolSizeCount = 1; dpCi.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(ctx.dev, &dpCi, nullptr, &dp);

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    vkAllocateDescriptorSets(ctx.dev, &ai, &ds);

    VkDescriptorBufferInfo bi[16]{};
    bi[3].buffer = bufP.buf;   bi[3].range = VK_WHOLE_SIZE;       // binding 3: p[]
    bi[5].buffer = bufR.buf;   bi[5].range = VK_WHOLE_SIZE;       // binding 5: r[]
    bi[12].buffer = bufDotPart.buf; bi[12].range = VK_WHOLE_SIZE; // binding 12: dotPart[]
    bi[13].buffer = bufDotRes.buf;  bi[13].range = VK_WHOLE_SIZE; // binding 13: dotRes[]
    bi[14].buffer = bufAc.buf;   bi[14].range = VK_WHOLE_SIZE;    // binding 14: ac[]
    bi[15].buffer = bufInfo.buf; bi[15].range = VK_WHOLE_SIZE;    // binding 15: info[]

    VkWriteDescriptorSet ws[16]{};
    for (int i = 0; i < 16; i++) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = ds; ws[i].dstBinding = (uint32_t)i;
        ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx.dev, 16, ws, 0, nullptr);

    // Push constant
    struct PC { uint32_t nCells, maxIter, minIter, nWg; float tol, relTol, diagMin, normFactor; } pc;
    pc.nCells = N; pc.maxIter = 1; pc.minIter = 0; pc.nWg = nWg;
    pc.tol = 1e-7f; pc.relTol = 1e-7f; pc.diagMin = 1e-12f; pc.normFactor = 1.0f;

    // Dispatch
    VkCommandBuffer cb = ctx.allocCmd();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, play, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc);
    vkCmdDispatch(cb, nWg, 1, 1);
    ctx.submit(cb);

    std::cout << "GPU dispatch done\n";

    // Read dotRes[0]
    float dotResVal = 0.0f;
    bufDotRes.download(ctx, &dotResVal, sizeof(float));
    std::cout << "GPU dotRes[0] = " << dotResVal << "\n";

    // Read info buffer
    float infoData[4] = {0,0,0,0};
    bufInfo.download(ctx, infoData, 4 * sizeof(float));
    std::cout << "GPU info: iter=" << (uint32_t)infoData[0]
              << " conv=" << (uint32_t)infoData[1]
              << " resid=" << infoData[2]
              << " ratio=" << infoData[3] << "\n";

    // Read ac[0]
    uint32_t acVal = 999;
    bufAc.download(ctx, &acVal, sizeof(uint32_t));
    std::cout << "GPU ac[0] = " << acVal << "\n";

    std::cout << "========================================\n";
    if (std::abs(dotResVal - expectedDot) < 1e-3f) {
        std::cout << "RESULT: PASS (dotRes=" << dotResVal << " ≈ " << expectedDot << ")\n";
        return 0;
    } else {
        std::cout << "RESULT: FAIL (dotRes=" << dotResVal << " vs expected=" << expectedDot << ")\n";
        return 1;
    }
}
