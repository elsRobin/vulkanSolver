// testCgDiag1iter.C — Diagnostic CG with per-iteration tracking
// Build: g++ -O2 -DNDEBUG -DVULKAN_STANDALONE -IE:/VulkanSDK/1.4.341.1/include \
//          -o testCgDiag1iter.exe testCgDiag1iter.C \
//          -LE:/VulkanSDK/1.4.341.1/Lib -lvulkan-1
// Run:   ./testCgDiag1iter.exe
//
// Shader: shaders/cg_diag1iter.spv

#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include <vector>
#include <iostream>
#include <fstream>
#include <iomanip>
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
        ai.pApplicationName = "testCgDiag1iter"; ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { std::cerr << "vkCreateInstance failed\n"; return false; }
        uint32_t ngpu = 0; vkEnumeratePhysicalDevices(inst, &ngpu, nullptr);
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
        if (vkCreateDevice(gpu, &dci, nullptr, &dev) != VK_SUCCESS) { std::cerr << "vkCreateDevice failed\n"; return false; }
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
    VkDeviceSize sz = 0;
    uint32_t memTypeIndex_ = ~0u;
    bool create(VulkanCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
        sz = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult res = vkCreateBuffer(ctx.dev, &bi, nullptr, &buf);
        if (res != VK_SUCCESS) { std::cerr << "vkCreateBuffer failed: " << res << "\n"; return false; }
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);
        uint32_t mi = ~0u;
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) && (ctx.mp.memoryTypes[i].propertyFlags & props)) { mi = i; break; }
        }
        if (mi == ~0u) { std::cerr << "No suitable memory type\n"; vkDestroyBuffer(ctx.dev, buf, nullptr); return false; }
        memTypeIndex_ = mi;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size; ai.memoryTypeIndex = mi;
        res = vkAllocateMemory(ctx.dev, &ai, nullptr, &mem);
        if (res != VK_SUCCESS) { std::cerr << "vkAllocateMemory failed: " << res << "\n"; vkDestroyBuffer(ctx.dev, buf, nullptr); return false; }
        vkBindBufferMemory(ctx.dev, buf, mem, 0);
        return true;
    }
    bool upload(VulkanCtx& ctx, const void* data, VkDeviceSize size) {
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);
        void* mapped;
        VkResult r = vkMapMemory(ctx.dev, mem, 0, sz, 0, &mapped);
        if (r != VK_SUCCESS) { std::cerr << "upload: vkMapMemory failed: " << r << "\n"; return false; }
        std::memcpy(mapped, data, (size_t)size);
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = mem; range.offset = 0; range.size = sz;
        vkFlushMappedMemoryRanges(ctx.dev, 1, &range);
        vkUnmapMemory(ctx.dev, mem);
        return true;
    }
    bool download(VulkanCtx& ctx, void* dst, VkDeviceSize maxSize) {
        if (memTypeIndex_ == ~0u) return false;
        if (!(ctx.mp.memoryTypes[memTypeIndex_].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) return false;
        void* mapped;
        VkDeviceSize copySize = (sz < maxSize) ? sz : maxSize;
        VkResult r = vkMapMemory(ctx.dev, mem, 0, copySize, 0, &mapped);
        if (r != VK_SUCCESS) return false;
        std::memcpy(dst, mapped, (size_t)copySize);
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = mem; range.offset = 0; range.size = copySize;
        vkInvalidateMappedMemoryRanges(ctx.dev, 1, &range);
        vkUnmapMemory(ctx.dev, mem);
        return true;
    }
    void destroy(VkDevice dev) {
        if (buf) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
        if (mem) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
    }
};

std::vector<uint32_t> loadSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) { std::cerr << "Cannot open " << path << "\n"; return {}; }
    size_t sz = f.tellg(); f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read((char*)code.data(), sz);
    return code;
}

struct CsrPoisson1D {
    uint32_t n = 0;
    uint32_t nTotal = 0;
    std::vector<int32_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float> values;
    std::vector<float> diag;
    std::vector<float> rhs;
    void build(uint32_t N, float h) {
        nTotal = N; n = N - 2;
        rowPtr.resize(n + 1);
        uint32_t nnz = 0;
        rowPtr[0] = 0;
        for (uint32_t i = 0; i < n; i++) {
            int cnt = 0;
            if (i > 0) cnt++;
            cnt++;
            if (i < n-1) cnt++;
            nnz += cnt;
            rowPtr[i+1] = nnz;
        }
        colIdx.resize(nnz);
        values.resize(nnz);
        diag.resize(n);
        rhs.resize(n);
        uint32_t pos = 0;
        float invH2 = 1.0f / (h * h);
        for (uint32_t i = 0; i < n; i++) {
            diag[i] = 2.0f * invH2;
            colIdx[pos] = (int32_t)i; values[pos] = diag[i]; pos++;
            if (i > 0) { colIdx[pos] = (int32_t)(i-1); values[pos] = -1.0f * invH2; pos++; }
            if (i < n-1) { colIdx[pos] = (int32_t)(i+1); values[pos] = -1.0f * invH2; pos++; }
            rhs[i] = 1.0f;
        }
    }
};

int main() {
    std::cout << "================================================\n";
    std::cout << "  testCgDiag1iter — CG with per-iter diagnostic\n";
    std::cout << "================================================\n";

    uint32_t N_total = 256;
    uint32_t N = N_total - 2;
    float h = 1.0f / (N_total - 1);
    CsrPoisson1D A;
    A.build(N_total, h);
    std::vector<float> b(A.n, 1.0f);
    std::vector<float> x(A.n, 0.0f);

    // CPU reference CG (simple, to compare)
    std::vector<float> x_cpu = x;
    std::vector<float> r_cpu(A.n), p_cpu(A.n), Ap_cpu(A.n);
    for (uint32_t i = 0; i < A.n; i++) {
        float Ax = 0.0f;
        for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i+1]; j++)
            Ax += A.values[j] * x_cpu[A.colIdx[j]];
        r_cpu[i] = b[i] - Ax;
        p_cpu[i] = r_cpu[i];
    }
    float rs_cpu = 0.0f;
    for (uint32_t i = 0; i < A.n; i++) rs_cpu += r_cpu[i] * r_cpu[i];
    std::cout << "CPU ref: n=" << A.n << " rs_init=" << rs_cpu << "\n";
    std::cout << "CPU ref: diag[0]=" << A.diag[0] << " diag[n-1]=" << A.diag[A.n-1] << "\n";

    VulkanCtx ctx;
    if (!ctx.init()) { std::cerr << "Vulkan init failed\n"; return 1; }

    auto spv = loadSpv("shaders/cg_diag1iter.spv");
    if (spv.empty()) { std::cerr << "Failed to load cg_diag1iter.spv\n"; ctx.cleanup(); return 1; }
    std::cout << "Loaded cg_diag1iter.spv: " << spv.size() * 4 << " bytes\n";

    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sci.codeSize = spv.size() * 4; sci.pCode = spv.data();
    vkCreateShaderModule(ctx.dev, &sci, nullptr, &mod);

    VkDescriptorSetLayoutBinding bindings[16]{};
    for (int i = 0; i < 16; i++) {
        bindings[i].binding = (uint32_t)i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 16; dslCi.pBindings = bindings;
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
    stage.module = mod; stage.pName = "main";
    VkComputePipelineCreateInfo piCi{};
    piCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    piCi.stage = stage; piCi.layout = play;
    VkPipeline pipe = VK_NULL_HANDLE;
    vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &piCi, nullptr, &pipe);
    std::cout << "Pipeline created\n";

    GpuBuf bufPsi, bufSource, bufDiag, bufR, bufRtilde, bufP, bufV, bufS, bufT;
    GpuBuf bufRowPtr, bufColIdx, bufVals, bufDotPart, bufDotRes, bufAc, bufDebug;

    uint32_t nWg = (A.n + 255) / 256;
    uint32_t maxIter = 1000;  // diagnostic: track first 1000 iters
    auto hostVis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    bufPsi.create(ctx, A.n*sizeof(float),      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufSource.create(ctx, A.n*sizeof(float),  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufDiag.create(ctx, A.n*sizeof(float),    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufR.create(ctx, A.n*sizeof(float),       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufRtilde.create(ctx, A.n*sizeof(float),  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufP.create(ctx, A.n*sizeof(float),       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufV.create(ctx, A.n*sizeof(float),       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufS.create(ctx, A.n*sizeof(float),       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufT.create(ctx, A.n*sizeof(float),       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufRowPtr.create(ctx, A.rowPtr.size()*sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufColIdx.create(ctx, (int32_t)A.colIdx.size()*sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    bufVals.create(ctx, (int32_t)A.values.size()*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
    auto dotBufUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufDotPart.create(ctx, nWg*sizeof(float), dotBufUsage, hostVis);
    bufDotRes.create(ctx, sizeof(float), dotBufUsage, hostVis);
    bufAc.create(ctx, sizeof(uint32_t), dotBufUsage, hostVis);
    // Diagnostic buffer: maxIter * 8 floats
    bufDebug.create(ctx, maxIter * 8 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis);

    uint32_t acInit = 0;
    bufAc.upload(ctx, &acInit, sizeof(uint32_t));

    bufPsi.upload(ctx, x.data(), A.n*sizeof(float));
    bufSource.upload(ctx, b.data(), A.n*sizeof(float));
    bufDiag.upload(ctx, A.diag.data(), A.n*sizeof(float));
    bufRowPtr.upload(ctx, A.rowPtr.data(), A.rowPtr.size()*sizeof(int32_t));
    bufColIdx.upload(ctx, A.colIdx.data(), (int32_t)A.colIdx.size()*sizeof(int32_t));
    bufVals.upload(ctx, A.values.data(), (int32_t)A.values.size()*sizeof(float));

    std::vector<float> zeroBuf(A.n, 0.0f);
    bufR.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufRtilde.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufP.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufV.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufS.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufT.upload(ctx, zeroBuf.data(), A.n*sizeof(float));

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
    bi[0].buffer = bufPsi.buf; bi[0].range = VK_WHOLE_SIZE;
    bi[1].buffer = bufSource.buf; bi[1].range = VK_WHOLE_SIZE;
    bi[2].buffer = bufDiag.buf; bi[2].range = VK_WHOLE_SIZE;
    bi[3].buffer = bufR.buf; bi[3].range = VK_WHOLE_SIZE;
    bi[4].buffer = bufRtilde.buf; bi[4].range = VK_WHOLE_SIZE;
    bi[5].buffer = bufP.buf; bi[5].range = VK_WHOLE_SIZE;
    bi[6].buffer = bufV.buf; bi[6].range = VK_WHOLE_SIZE;
    bi[7].buffer = bufS.buf; bi[7].range = VK_WHOLE_SIZE;
    bi[8].buffer = bufT.buf; bi[8].range = VK_WHOLE_SIZE;
    bi[9].buffer = bufRowPtr.buf; bi[9].range = VK_WHOLE_SIZE;
    bi[10].buffer = bufColIdx.buf; bi[10].range = VK_WHOLE_SIZE;
    bi[11].buffer = bufVals.buf; bi[11].range = VK_WHOLE_SIZE;
    bi[12].buffer = bufDotPart.buf; bi[12].range = VK_WHOLE_SIZE;
    bi[13].buffer = bufDotRes.buf; bi[13].range = VK_WHOLE_SIZE;
    bi[14].buffer = bufAc.buf; bi[14].range = VK_WHOLE_SIZE;
    bi[15].buffer = bufDebug.buf; bi[15].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet ws[16]{};
    for (int i = 0; i < 16; i++) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = ds; ws[i].dstBinding = (uint32_t)i;
        ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx.dev, 16, ws, 0, nullptr);

    struct PC { uint32_t nCells, maxIter, minIter, nWg; float tol, relTol, diagMin, normFactor; } pc;
    pc.nCells = A.n; pc.maxIter = maxIter; pc.minIter = 0; pc.nWg = nWg;
    pc.tol = 1e-7f; pc.relTol = 1e-7f; pc.diagMin = 1e-12f; pc.normFactor = 1.0f;

    VkCommandBuffer cb = ctx.allocCmd();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, play, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc);
    vkCmdDispatch(cb, nWg, 1, 1);
    ctx.submit(cb);
    std::cout << "GPU dispatch done\n";

    // Download diagnostic data
    std::vector<float> diagData(maxIter * 8, 0.0f);
    bufDebug.download(ctx, diagData.data(), maxIter * 8 * sizeof(float));

    std::cout << "\n--- GPU CG Per-Iteration Diagnostic (first 20 iters) ---\n";
    std::cout << std::setw(6) << "iter"
              << std::setw(14) << "alpha"
              << std::setw(16) << "pAp"
              << std::setw(14) << "rs"
              << std::setw(14) << "rs_new"
              << std::setw(14) << "p[0]"
              << std::setw(14) << "r[0]"
              << std::setw(14) << "psi[0]"
              << "\n";
    uint32_t printedIters = std::min(20u, maxIter);
    for (uint32_t k = 0; k < printedIters; k++) {
        uint32_t base = k * 8;
        std::cout << std::setw(6) << (uint32_t)diagData[base+0u]
                  << std::setw(14) << diagData[base+1u]
                  << std::setw(16) << diagData[base+2u]
                  << std::setw(14) << diagData[base+3u]
                  << std::setw(14) << diagData[base+4u]
                  << std::setw(14) << diagData[base+5u]
                  << std::setw(14) << diagData[base+6u]
                  << std::setw(14) << diagData[base+7u]
                  << "\n";
    }

    // Check final state
    std::cout << "\n--- Final GPU State (debugInfo[0..7]) ---\n";
    for (int i = 0; i < 8; i++)
        std::cout << "  debugInfo[" << i << "] = " << diagData[i] << "\n";

    // Download full psi
    std::vector<float> psi_gpu(A.n);
    bufPsi.download(ctx, psi_gpu.data(), A.n*sizeof(float));
    float maxErrPsi = 0.0f;
    for (uint32_t i = 0; i < A.n; i++) {
        float xi = (float)(i + 1) * h;
        float exact = xi * (1.0f - xi) * 0.5f;
        float err = std::abs(psi_gpu[i] - exact);
        if (err > maxErrPsi) maxErrPsi = err;
    }
    std::cout << "\n--- GPU psi final ---\n";
    std::cout << "  Max error: " << maxErrPsi << "\n";
    std::cout << "  Interior profile:\n";
    for (uint32_t i = 0; i < A.n; i++) {
        float xi = (float)(i + 1) * h;
        float exact = xi * (1.0f - xi) * 0.5f;
        if (i == 0 || i == 1 || i == A.n/4 || i == A.n/2 || i == 3*A.n/4 || i == A.n-1) {
            std::cout << "    psi[" << (i+1) << "] (x=" << xi << ") = " << psi_gpu[i]
                      << " (exact=" << exact << " err=" << std::abs(psi_gpu[i]-exact) << ")\n";
        }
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
    bufDotPart.destroy(ctx.dev); bufDotRes.destroy(ctx.dev); bufAc.destroy(ctx.dev); bufDebug.destroy(ctx.dev);
    ctx.cleanup();
    return 0;
}
