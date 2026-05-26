// testPbicgDebug.C — Debug BiCGStab shader, reads intermediate values
//
// Build: g++ -O2 -DNDEBUG -DVULKAN_STANDALONE -IE:/VulkanSDK/1.4.341.1/include \
//          -o testPbicgDebug.exe testPbicgDebug.C \
//          -LE:/VulkanSDK/1.4.341.1/Lib -lvulkan-1
// Run:   ./testPbicgDebug.exe
//
// Shader: shaders/pbicg_debug.spv (compile: glslangValidator -V -o spv shaders/pbicg_debug.comp)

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
        ai.pApplicationName = "testPbicgDebug";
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

struct GpuBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize sz = 0;
    uint32_t memTypeIndex_ = ~0u;  //记住分配时选择的内存类型，避免download时重新搜索找到不同的类型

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
            if ((mr.memoryTypeBits & (1u<<i)) && (ctx.mp.memoryTypes[i].propertyFlags & props))
                { mi = i; break; }
        }
        if (mi == ~0u) { std::cerr << "No suitable memory type\n"; vkDestroyBuffer(ctx.dev, buf, nullptr); return false; }
        memTypeIndex_ = mi;  // <-- 保存下来，download时必须用同一个类型
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size; ai.memoryTypeIndex = mi;
        res = vkAllocateMemory(ctx.dev, &ai, nullptr, &mem);
        if (res != VK_SUCCESS) { std::cerr << "vkAllocateMemory failed: " << res << "\n"; vkDestroyBuffer(ctx.dev, buf, nullptr); return false; }
        vkBindBufferMemory(ctx.dev, buf, mem, 0);
        return true;
    }

    bool upload(VulkanCtx& ctx, const void* data, VkDeviceSize size) {
        // Use the buffer's actual allocation size (sz), not vkGetBufferMemoryRequirements
        // which may return a larger alignment-rounded value causing out-of-bounds map.
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);
        uint32_t mi = ~0u;
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) &&
                (ctx.mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { mi = i; break; }
        }
        if (mi == ~0u) { std::cerr << "upload: no host-visible mem!\n"; return false; }
        void* mapped;
        vkMapMemory(ctx.dev, mem, 0, sz, 0, &mapped);  // sz = actual allocation size
        std::memcpy(mapped, data, (size_t)size);
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = mem; range.offset = 0; range.size = sz;
        vkFlushMappedMemoryRanges(ctx.dev, 1, &range);
        vkUnmapMemory(ctx.dev, mem);
        return true;
    }

    // download: 使用 create() 时保存的 memTypeIndex_，确保映射到完全相同的物理内存
    // 关键修复：之前 download() 独立搜索 HOST_VISIBLE 类型，可能找到与 create() 分配时不同的 type index
    bool download(VulkanCtx& ctx, void* dst, VkDeviceSize maxSize) {
        if (memTypeIndex_ == ~0u) { std::cerr << "download: buffer not created or memTypeIndex_ unknown\n"; return false; }
        if (!(ctx.mp.memoryTypes[memTypeIndex_].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            std::cerr << "download: allocated memory type is NOT host-visible!\n"; return false; }
        void* mapped;
        // 直接用分配时的 memTypeIndex_，不重新搜索！
        VkDeviceSize copySize = (sz < maxSize) ? sz : maxSize;
        VkResult r = vkMapMemory(ctx.dev, mem, 0, copySize, 0, &mapped);
        if (r != VK_SUCCESS) { std::cerr << "download: vkMapMemory failed: " << r << "\n"; return false; }
        std::memcpy(dst, mapped, (size_t)copySize);
        // 对 copySize 字节做 invalidate，确保 CPU 读到此 buffer 的最新 GPU 写入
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

// Build 1D Poisson CSR — POSITIVE definite Laplacian, INTERIOR POINTS ONLY
// Dirichlet boundaries: u(0)=u(1)=0, solve for N-2 interior points at x_i = i*h, i=1..N-1, h=1/(N-1)
// Matrix: (N-2)×(N-2) tridiagonal with diag=2/h², offdiag=-1/h²
// RHS: b[i] = 1 + (1/h²)*psi_boundary at each end
struct CsrPoisson1D {
    uint32_t n = 0;           // number of interior points (N-2)
    uint32_t nTotal = 0;      // original N including boundaries
    std::vector<int32_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float> values;
    std::vector<float> diag;
    std::vector<float> rhs;   // RHS for interior points

    void build(uint32_t N, float h) {
        nTotal = N;
        n = N - 2;  // exclude both Dirichlet boundaries
        rowPtr.resize(n + 1);
        uint32_t nnz = 0;
        rowPtr[0] = 0;
        for (uint32_t i = 0; i < n; i++) {
            int cnt = 0;
            if (i > 0) cnt++;
            cnt++;  // diagonal
            if (i < n-1) cnt++;
            nnz += cnt;
            rowPtr[i+1] = nnz;
        }
        colIdx.resize(nnz);
        values.resize(nnz);
        diag.resize(n);
        rhs.resize(n);
        uint32_t pos = 0;
        float invH2 = 1.0f / (h * h);  // 1/h²

        for (uint32_t i = 0; i < n; i++) {
            diag[i] = 2.0f * invH2;
            colIdx[pos] = (int32_t)i; values[pos] = diag[i]; pos++;
            // The matrix only covers interior points [1..N-2].
            // colIdx[i] = i means interior point at global index (i+1) in the N-point grid.
            if (i > 0) { colIdx[pos] = (int32_t)(i-1); values[pos] = -1.0f * invH2; pos++; }
            if (i < n-1) { colIdx[pos] = (int32_t)(i+1); values[pos] = -1.0f * invH2; pos++; }
            // RHS: source term + boundary contributions
            // For interior point i (global index = i+1):
            // - Left neighbor: global index i (boundary if i=0, value=0) → contributes 0
            // - Right neighbor: global index i+2 (boundary if i=n-1, value=0) → contributes 0
            rhs[i] = 1.0f;  // source term
        }
    }
};

int main() {
    std::cout << "========================================\n";
    std::cout << "  testPbicgDebug — BiCGStab debug test\n";
    std::cout << "========================================\n";

    // N=256 total grid points including Dirichlet boundaries at x=0,1
    // Solve for N-2=254 interior points
    uint32_t N_total = 256;
    uint32_t N = N_total - 2;  // interior points only
    float h = 1.0f / (N_total - 1);  // h = 1/255 for Dirichlet
    CsrPoisson1D A;
    A.build(N_total, h);
    std::vector<float> b(A.n, 1.0f);  // interior RHS (source term = 1)
    std::vector<float> x(A.n, 0.0f);  // initial guess = 0 (interior points)

    // Compute initial residual on CPU for reference
    std::vector<float> r_cpu(A.n);
    for (uint32_t i = 0; i < A.n; i++) {
        float Ax = 0.0f;
        for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i+1]; j++) {
            Ax += A.values[j] * x[A.colIdx[j]];
        }
        r_cpu[i] = b[i] - Ax;
    }
    float initResidCpu = 0.0f;
    for (uint32_t i = 0; i < A.n; i++) initResidCpu += std::abs(r_cpu[i]);
    std::cout << "CPU: interiorPoints=" << A.n << " h=" << h << " diag[0]=" << A.diag[0]
              << " initResidCpu=" << initResidCpu << "\n";

    VulkanCtx ctx;
    if (!ctx.init()) { std::cerr << "Vulkan init failed\n"; return 1; }

    auto spv = loadSpv("shaders/pbicg_debug.spv");
    if (spv.empty()) { std::cerr << "Failed to load pbicg_debug.spv\n"; ctx.cleanup(); return 1; }
    std::cout << "Loaded pbicg_debug.spv: " << spv.size() * 4 << " bytes\n";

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
    auto hostVis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    bufPsi.create(ctx, A.n*sizeof(float),     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis);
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
    bufDebug.create(ctx, 8*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis);

    uint32_t acInit = 0;
    bufAc.upload(ctx, &acInit, sizeof(uint32_t));

    bufPsi.upload(ctx, x.data(), A.n*sizeof(float));
    bufSource.upload(ctx, b.data(), A.n*sizeof(float));
    bufDiag.upload(ctx, A.diag.data(), A.n*sizeof(float));
    bufRowPtr.upload(ctx, A.rowPtr.data(), A.rowPtr.size()*sizeof(int32_t));
    bufColIdx.upload(ctx, A.colIdx.data(), (int32_t)A.colIdx.size()*sizeof(int32_t));
    bufVals.upload(ctx, A.values.data(), (int32_t)A.values.size()*sizeof(float));

    // Initialize working buffers to zero
    std::vector<float> zeroBuf(A.n, 0.0f);
    bufR.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufRtilde.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufP.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufV.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufS.upload(ctx, zeroBuf.data(), A.n*sizeof(float));
    bufT.upload(ctx, zeroBuf.data(), A.n*sizeof(float));

    // === Diagnostic: verify key buffer uploads ===
    {
        float checkValsF[3] = {0,0,0};
        bufVals.download(ctx, checkValsF, 3*sizeof(float));
        // diag=130050, offdiag=-65025
        std::cout << "[DIAG] bufVals[0]=" << checkValsF[0] << " bufVals[1]=" << checkValsF[1]
                  << " bufVals[2]=" << checkValsF[2] << " (expect diag=130050, offdiag=-65025, diag2=130050)\n";
        float checkR[2] = {0,0};
        bufR.download(ctx, checkR, 2*sizeof(float));
        std::cout << "[DIAG] bufR[0]=" << checkR[0] << " bufSource[0]=" << b[0] << " (expect 0, 1)\n";
    }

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
    pc.nCells = A.n; pc.maxIter = 1; pc.minIter = 0; pc.nWg = nWg;
    pc.tol = 1e-4f; pc.relTol = 1e-4f; pc.diagMin = 1e-12f; pc.normFactor = 1.0f;

    VkCommandBuffer cb = ctx.allocCmd();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    // === Pre-dispatch sanity check: debug buffer should be all zeros (never uploaded) ===
    {
        float preDebug[8] = {99,99,99,99,99,99,99,99};
        bufDebug.download(ctx, preDebug, 8*sizeof(float));
        std::cout << "[PRE-DISPATCH] debug buffer (expect all 0): ";
        for (int i = 0; i < 8; i++) std::cout << preDebug[i] << " ";
        std::cout << "\n";
    }

    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, play, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc);
    vkCmdDispatch(cb, nWg, 1, 1);
    ctx.submit(cb);

    std::cout << "GPU dispatch done\n";

    // === Critical: vkQueueWaitIdle之后，debug buffer可能仍在GPU写合并缓存中 ===
    // GpuBuf::download() 内部已调用 vkInvalidateMappedMemoryRanges，确保读到最新数据
    float debugData[8] = {0,0,0,0,0,0,0,0};
    bool ok = bufDebug.download(ctx, debugData, 8*sizeof(float));
    // CG main loop debug layout:
    //   On CONVERGENCE:  [0]=resid, [1]=iterCount, [2]=rs, [3]=alpha, [4]=pAp, [5]=initResid, [6]=diag[0], [7]=diag[n-1]
    //   On MAX ITER:     [0]=finalResid, [1]=maxIter, [2]=rs, [3]=0.0f, [4]=initResid, [5]=diag[0], [6]=diag[n-1], [7]=p[0]
    float initResid = debugData[5];
    float finalResid = debugData[0];
    uint32_t itersRun = (uint32_t)debugData[1];
    float rs = debugData[2];
    float alpha = debugData[3];
    float pAp = debugData[4];
    std::cout << "--- GPU CG Diagnostic ---\n";
    std::cout << "  [0] finalResid =" << finalResid << "\n";
    std::cout << "  [1] iters      =" << itersRun << " (maxIter=" << pc.maxIter << ")\n";
    std::cout << "  [2] rs         =" << rs << " (<r,r>, expect ~0 on convergence)\n";
    std::cout << "  [3] alpha      =" << alpha << "\n";
    std::cout << "  [4] pAp        =" << pAp << " (<p, A*p>)\n";
    std::cout << "  [5] initResid  =" << initResid << " (expect 15.9375)\n";
    std::cout << "  [6] diag[0]    =" << debugData[6] << " (expect 130050)\n";
    std::cout << "  [7] diag[n-1]  =" << debugData[7] << " (expect 130050)\n";
    bool hitMaxIter = (itersRun == pc.maxIter);

    // === Download full psi from GPU ===
    std::vector<float> psi_gpu(A.n);
    bufPsi.download(ctx, psi_gpu.data(), A.n*sizeof(float));
    std::cout << "\n--- GPU psi (" << A.n << " interior points) ---\n";
    float maxErrPsi = 0.0f;
    for (uint32_t i = 0; i < A.n; i++) {
        // Interior point at global grid index (i+1): x = (i+1)*h
        float xi = (float)(i + 1) * h;
        float exact = xi * (1.0f - xi) * 0.5f;  // u_exact(x) = x*(1-x)/2
        float err = std::abs(psi_gpu[i] - exact);
        if (err > maxErrPsi) maxErrPsi = err;
    }
    std::cout << "  Max error vs exact solution: " << maxErrPsi << "\n";
    std::cout << "  Interior point profile (global indices 1.." << (A.nTotal-1) << "):\n";
    for (uint32_t i = 0; i < A.n; i++) {
        float xi = (float)(i + 1) * h;
        float exact = xi * (1.0f - xi) * 0.5f;
        if (i == 0 || i == 1 || i == A.n/4 || i == A.n/2 || i == 3*A.n/4 || i == A.n-1) {
            std::cout << "    psi[" << (i+1) << "] (x=" << xi << ") = " << psi_gpu[i]
                      << " (exact=" << exact << " err=" << std::abs(psi_gpu[i]-exact) << ")\n";
        }
    }

    bool converged = (itersRun < pc.maxIter);
    bool accurate = (maxErrPsi < 1e-4f);
    std::cout << "\n=== GPU CG Result: " << (converged ? "CONVERGED" : "MAX ITERATIONS") << " in " << itersRun << " iters ===\n";
    std::cout << "=== Solution accuracy: " << (accurate ? "PASS" : "FAIL") << " (maxErr=" << maxErrPsi << ") ===\n";
    std::cout << "========================================\n";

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
