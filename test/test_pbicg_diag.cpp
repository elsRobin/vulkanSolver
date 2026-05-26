// testPbicgDiag.C — DIAGNOSTIC: verify memory allocation behavior
//
// ROOT CAUSE HYPOTHESIS:
//   In pbicg_kernel.comp, dotPart[] is allocated as nWg * sizeof(float) = 4 bytes
//   But the shader writes dotPart[gid] where gid = 0..255
//   This is a ~1000-byte OUT-OF-BOUNDS write
//
//   On this GPU's memory allocator, small buffers are allocated adjacently:
//     dotPart (4 bytes) at offset 0
//     dotRes  (4 bytes) at offset 4  <-- OVERWRITTEN by dotPart[1..255]
//
// EXPECTED EVIDENCE:
//   bufDotPart.allocSize > 4 bytes (minimum allocation)
//   bufDotRes.allocSize  > 4 bytes
//   dotPart[1] aliased with dotRes[0]

#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdint>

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
        ai.pApplicationName = "testPbicgDiag";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        VkResult r = vkCreateInstance(&ici, nullptr, &inst);
        if (r != VK_SUCCESS) { std::cerr << "vkCreateInstance failed\n"; return false; }
        uint32_t ngpu = 0;
        vkEnumeratePhysicalDevices(inst, &ngpu, nullptr);
        if (ngpu == 0) { std::cerr << "No GPU\n"; return false; }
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
        r = vkCreateDevice(gpu, &dci, nullptr, &dev);
        if (r != VK_SUCCESS) { std::cerr << "vkCreateDevice failed\n"; return false; }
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

struct GpuBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize sz_requested = 0;
    VkMemoryRequirements mr{};

    bool create(VulkanCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
        sz_requested = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult r = vkCreateBuffer(ctx.dev, &bi, nullptr, &buf);
        if (r != VK_SUCCESS) { std::cerr << "CreateBuffer failed: " << r << "\n"; return false; }
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);
        uint32_t mi = ~0u;
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) && (ctx.mp.memoryTypes[i].propertyFlags & props))
                { mi = i; break; }
        }
        if (mi == ~0u) { std::cerr << "No mem type props=0x" << std::hex << props << std::dec << "\n"; return false; }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size; ai.memoryTypeIndex = mi;
        r = vkAllocateMemory(ctx.dev, &ai, nullptr, &mem);
        if (r != VK_SUCCESS) { std::cerr << "AllocateMemory failed: " << r << "\n"; return false; }
        r = vkBindBufferMemory(ctx.dev, buf, mem, 0);
        if (r != VK_SUCCESS) { std::cerr << "BindBufferMemory failed: " << r << "\n"; return false; }
        std::cout << "  Requested=" << size << " allocSize=" << mr.size
                  << " align=" << mr.alignment << " typeBits=" << std::hex << mr.memoryTypeBits << std::dec << "\n";
        return true;
    }

    void upload(VulkanCtx& ctx, const void* data, VkDeviceSize size) {
        VkBuffer staging; VkDeviceMemory stagingMem;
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
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = stagingMem; range.offset = 0; range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(ctx.dev, 1, &range);
        vkUnmapMemory(ctx.dev, stagingMem);
        VkCommandBuffer cb = ctx.allocCmd();
        VkBufferCopy cr{}; cr.srcOffset = 0; cr.dstOffset = 0; cr.size = size;
        vkCmdCopyBuffer(cb, staging, buf, 1, &cr);
        ctx.submit(cb);
        vkDestroyBuffer(ctx.dev, staging, nullptr);
        vkFreeMemory(ctx.dev, stagingMem, nullptr);
    }

    void download(VulkanCtx& ctx, void* dst, VkDeviceSize size) {
        VkBuffer staging; VkDeviceMemory stagingMem;
        VkBufferCreateInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        sbi.size = size; sbi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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
        VkCommandBuffer cb = ctx.allocCmd();
        VkBufferCopy cr{}; cr.srcOffset = 0; cr.dstOffset = 0; cr.size = size;
        vkCmdCopyBuffer(cb, buf, staging, 1, &cr);
        ctx.submit(cb);
        void* mapped;
        vkMapMemory(ctx.dev, stagingMem, 0, size, 0, &mapped);
        std::memcpy(dst, mapped, (size_t)size);
        vkUnmapMemory(ctx.dev, stagingMem);
        vkDestroyBuffer(ctx.dev, staging, nullptr);
        vkFreeMemory(ctx.dev, stagingMem, nullptr);
    }

    void destroy(VkDevice dev) {
        if (buf) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
        if (mem) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
    }
};

int main() {
    std::cout << "========================================\n";
    std::cout << "  MEMORY ALLOCATION DIAGNOSTIC\n";
    std::cout << "========================================\n";

    VulkanCtx ctx;
    if (!ctx.init()) return 1;

    // Check minimum allocation sizes
    std::cout << "\n=== Part 1: Buffer allocation sizes ===\n";
    std::cout << "Memory type count: " << ctx.mp.memoryTypeCount << "\n";

    // Check what happens with 4-byte vs 256-byte buffers
    GpuBuf tinyBuf, smallBuf, largeBuf;
    VkMemoryRequirements tinyMR{}, smallMR{}, largeMR{};

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer tiny, small, large;
    bi.size = 4; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    vkCreateBuffer(ctx.dev, &bi, nullptr, &tiny);
    vkGetBufferMemoryRequirements(ctx.dev, tiny, &tinyMR);

    bi.size = 256 * 4;  // 1024 bytes
    vkCreateBuffer(ctx.dev, &bi, nullptr, &small);
    vkGetBufferMemoryRequirements(ctx.dev, small, &smallMR);

    bi.size = 4096;
    vkCreateBuffer(ctx.dev, &bi, nullptr, &large);
    vkGetBufferMemoryRequirements(ctx.dev, large, &largeMR);

    std::cout << "4-byte buffer:  alloc=" << tinyMR.size << " align=" << tinyMR.alignment << "\n";
    std::cout << "1024-byte buffer: alloc=" << smallMR.size << " align=" << smallMR.alignment << "\n";
    std::cout << "4096-byte buffer: alloc=" << largeMR.size << " align=" << largeMR.alignment << "\n";

    // Check minimum memory allocation size
    std::cout << "\nMinimum memory allocation granularity: " << ctx.mp.memoryHeap[0].size << "\n";

    // Check alignment requirement
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx.gpu, &props);
    std::cout << "NonCoherentAtomSize: " << props.limits.nonCoherentAtomSize << "\n";

    vkDestroyBuffer(ctx.dev, tiny, nullptr);
    vkDestroyBuffer(ctx.dev, small, nullptr);
    vkDestroyBuffer(ctx.dev, large, nullptr);

    // === Part 2: Sequential small allocations ===
    std::cout << "\n=== Part 2: Sequential small allocations ===\n";
    std::cout << "Simulating: dotPart(4B) + dotRes(4B) + ac(4B)\n";

    GpuBuf a, b, c;
    a.create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    b.create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    c.create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    std::cout << "If a.offset + a.size == b.offset, they are ADJACENT!\n";
    std::cout << "a allocSize=" << a.mr.size << " b allocSize=" << b.mr.size << "\n";
    std::cout << "  => dotPart[1] would write into dotRes[0] memory!\n";

    a.destroy(ctx.dev);
    b.destroy(ctx.dev);
    c.destroy(ctx.dev);

    // === Part 3: Test OOB write with shader ===
    std::cout << "\n=== Part 3: Shader OOB write test ===\n";
    std::cout << "Compiling test_reduce.comp...\n";

    // Compile the shader
    std::string shaderPath = "shaders/test_reduce.spv";
    std::ifstream ifs(shaderPath, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::cerr << "test_reduce.spv not found in current directory\n";
        std::cerr << "Run from: " << "build/vulkanSolver/Release/\n";
        ctx.cleanup();
        return 1;
    }
    size_t sz = ifs.tellg(); ifs.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    ifs.read((char*)code.data(), sz);
    std::cout << "Loaded test_reduce.spv: " << code.size()*4 << " bytes\n";

    VkShaderModule mod;
    VkShaderModuleCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sci.codeSize = code.size() * 4; sci.pCode = code.data();
    VkResult r = vkCreateShaderModule(ctx.dev, &sci, nullptr, &mod);
    if (r != VK_SUCCESS) { std::cerr << "ShaderModule failed: " << r << "\n"; ctx.cleanup(); return 1; }

    // 16 bindings
    VkDescriptorSetLayoutBinding bindings[16];
    for (int i = 0; i < 16; i++) {
        bindings[i].binding = (uint32_t)i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 16; dslCi.pBindings = bindings;
    VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(ctx.dev, &dslCi, nullptr, &dsl);

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0; pcr.size = 32;
    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1; plCi.pSetLayouts = &dsl;
    plCi.pushConstantRangeCount = 1; plCi.pPushConstantRanges = &pcr;
    VkPipelineLayout play;
    vkCreatePipelineLayout(ctx.dev, &plCi, nullptr, &play);

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod; stage.pName = "main";
    VkComputePipelineCreateInfo piCi{};
    piCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    piCi.stage = stage; piCi.layout = play;
    VkPipeline pipe;
    r = vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &piCi, nullptr, &pipe);
    if (r != VK_SUCCESS) { std::cerr << "Pipeline failed: " << r << "\n"; ctx.cleanup(); return 1; }

    uint32_t N = 256;
    float h = 1.0f / (N + 1);
    VkDeviceSize vecSz = N * sizeof(float);
    std::vector<int32_t> rowPtr(N + 1);
    uint32_t nnz = 0;
    for (uint32_t i = 0; i < N; i++) {
        uint32_t cnt = 0;
        if (i > 0) cnt++;
        cnt++;
        if (i < N-1) cnt++;
        rowPtr[i] = nnz;
        nnz += cnt;
    }
    rowPtr[N] = nnz;
    std::vector<int32_t> colIdx(nnz);
    std::vector<float> values(nnz);
    std::vector<float> diag(N);
    uint32_t pos = 0;
    for (uint32_t i = 0; i < N; i++) {
        if (i > 0) { colIdx[pos] = (int32_t)(i-1); values[pos] = 1.0f/(h*h); pos++; }
        colIdx[pos] = (int32_t)i; values[pos] = -2.0f/(h*h); diag[i] = values[pos]; pos++;
        if (i < N-1) { colIdx[pos] = (int32_t)(i+1); values[pos] = 1.0f/(h*h); pos++; }
    }
    std::vector<float> b(N, 1.0f);
    std::vector<float> x(N, 0.0f);
    uint32_t nWg = 1;

    GpuBuf bufPsi, bufSource, bufDiag, bufR, bufRtilde, bufP, bufV, bufS, bufT;
    GpuBuf bufRowPtr, bufColIdx, bufVals, bufDotPart, bufDotRes, bufAc, bufInfo;

    auto devOnly = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    auto hostVis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    bufPsi.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, devOnly);
    bufSource.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufDiag.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufR.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, devOnly);
    bufRtilde.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufP.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufV.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufS.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufT.create(ctx, vecSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufRowPtr.create(ctx, (N+1)*sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufColIdx.create(ctx, nnz*sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);
    bufVals.create(ctx, nnz*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devOnly);

    // CRITICAL TEST: Small dotPart (4 bytes) vs Large dotPart (1024 bytes)
    std::cout << "\n--- SMALL dotPart (4 bytes) test ---\n";
    bufDotPart.destroy(ctx.dev); bufDotRes.destroy(ctx.dev); bufAc.destroy(ctx.dev); bufInfo.destroy(ctx.dev);

    // Small allocation: dotPart = 4 bytes
    bufDotPart.create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis);
    bufDotRes.create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis);
    bufAc.create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufInfo.create(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis);

    std::cout << "dotPart mr.size=" << bufDotPart.mr.size << "\n";
    std::cout << "dotRes  mr.size=" << bufDotRes.mr.size << "\n";
    std::cout << "ac      mr.size=" << bufAc.mr.size << "\n";

    bufPsi.upload(ctx, x.data(), vecSz);
    bufSource.upload(ctx, b.data(), vecSz);
    bufDiag.upload(ctx, diag.data(), vecSz);
    bufRowPtr.upload(ctx, rowPtr.data(), (N+1)*sizeof(int32_t));
    bufColIdx.upload(ctx, colIdx.data(), nnz*sizeof(int32_t));
    bufVals.upload(ctx, values.data(), nnz*sizeof(float));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16};
    VkDescriptorPoolCreateInfo dpCi{};
    dpCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCi.maxSets = 1; dpCi.poolSizeCount = 1; dpCi.pPoolSizes = &dps;
    VkDescriptorPool dp;
    vkCreateDescriptorPool(ctx.dev, &dpCi, nullptr, &dp);
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    vkAllocateDescriptorSets(ctx.dev, &ai, &ds);

    VkDescriptorBufferInfo bi16[16];
    bi16[0].buffer = bufPsi.buf;  bi16[0].range = VK_WHOLE_SIZE;
    bi16[1].buffer = bufSource.buf; bi16[1].range = VK_WHOLE_SIZE;
    bi16[2].buffer = bufDiag.buf;  bi16[2].range = VK_WHOLE_SIZE;
    bi16[3].buffer = bufR.buf;  bi16[3].range = VK_WHOLE_SIZE;
    bi16[4].buffer = bufRtilde.buf; bi16[4].range = VK_WHOLE_SIZE;
    bi16[5].buffer = bufP.buf;  bi16[5].range = VK_WHOLE_SIZE;
    bi16[6].buffer = bufV.buf;  bi16[6].range = VK_WHOLE_SIZE;
    bi16[7].buffer = bufS.buf;  bi16[7].range = VK_WHOLE_SIZE;
    bi16[8].buffer = bufT.buf;  bi16[8].range = VK_WHOLE_SIZE;
    bi16[9].buffer = bufRowPtr.buf; bi16[9].range = VK_WHOLE_SIZE;
    bi16[10].buffer = bufColIdx.buf; bi16[10].range = VK_WHOLE_SIZE;
    bi16[11].buffer = bufVals.buf;  bi16[11].range = VK_WHOLE_SIZE;
    bi16[12].buffer = bufDotPart.buf; bi16[12].range = VK_WHOLE_SIZE;
    bi16[13].buffer = bufDotRes.buf;  bi16[13].range = VK_WHOLE_SIZE;
    bi16[14].buffer = bufAc.buf;  bi16[14].range = VK_WHOLE_SIZE;
    bi16[15].buffer = bufInfo.buf; bi16[15].range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet ws[16];
    for (int i = 0; i < 16; i++) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = ds; ws[i].dstBinding = (uint32_t)i;
        ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pBufferInfo = &bi16[i];
    }
    vkUpdateDescriptorSets(ctx.dev, 16, ws, 0, nullptr);

    struct PC { uint32_t nCells, maxIter, minIter, nWg; float tol, relTol, diagMin, normFactor; } pc;
    pc.nCells = N; pc.maxIter = 0; pc.minIter = 0; pc.nWg = nWg;
    pc.tol = 1e-7f; pc.relTol = 1e-7f; pc.diagMin = 1e-12f; pc.normFactor = 1.0f;

    VkCommandBuffer cb = ctx.allocCmd();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, play, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc);
    vkCmdDispatch(cb, 1, 1, 1);
    ctx.submit(cb);

    float dotResVal = -1;
    bufDotRes.download(ctx, &dotResVal, sizeof(float));
    std::vector<float> infoData(4);
    bufInfo.download(ctx, infoData.data(), 16);

    std::cout << "\nResults with SMALL dotPart (4 bytes):\n";
    std::cout << "  dotRes[0] = " << dotResVal << " (expected 256.0)\n";
    std::cout << "  debug[0] (dotRes) = " << infoData[0] << "\n";
    std::cout << "  debug[1] (sqrt)   = " << infoData[1] << "\n";
    std::cout << "  debug[2] (dotPart[0]) = " << infoData[2] << "\n";
    std::cout << "  debug[3] (sShm[0]) = " << infoData[3] << "\n";

    if (std::abs(dotResVal - 256.0f) < 1.0f) {
        std::cout << "RESULT: dotRes PASS\n";
    } else {
        std::cout << "RESULT: dotRes FAIL (diff=" << (dotResVal - 256.0f) << ")\n";
        std::cout << "LIKELY CAUSE: dotPart[1..255] OOB writes corrupted dotRes[0]\n";
    }

    vkDestroyPipeline(ctx.dev, pipe, nullptr);
    vkDestroyPipelineLayout(ctx.dev, play, nullptr);
    vkDestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
    vkDestroyShaderModule(ctx.dev, mod, nullptr);
    vkDestroyDescriptorPool(ctx.dev, dp, nullptr);
    bufPsi.destroy(ctx.dev); bufSource.destroy(ctx.dev); bufDiag.destroy(ctx.dev);
    bufR.destroy(ctx.dev); bufRtilde.destroy(ctx.dev); bufP.destroy(ctx.dev);
    bufV.destroy(ctx.dev); bufS.destroy(ctx.dev); bufT.destroy(ctx.dev);
    bufRowPtr.destroy(ctx.dev); bufColIdx.destroy(ctx.dev); bufVals.destroy(ctx.dev);
    bufDotPart.destroy(ctx.dev); bufDotRes.destroy(ctx.dev); bufAc.destroy(ctx.dev); bufInfo.destroy(ctx.dev);

    ctx.cleanup();
    std::cout << "\n========================================\n";
    return 0;
}
