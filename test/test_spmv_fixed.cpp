/*---------------------------------------------------------------------------*\
  Standalone Vulkan SpMV Test - Fixed face-interleaved data format
\*---------------------------------------------------------------------------*/

#include <vulkan/vulkan.h>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <fstream>
#include <random>
#include <chrono>
#include <algorithm>
#include <cstdint>

#ifdef _WIN32
    #define VK_USE_PLATFORM_WIN32_KHR
    #include <windows.h>
#endif

// ============================================================================
// Data Structures
// ============================================================================
struct FaceMatrix {
    int nCells;
    int nFaces;
    std::vector<int> owner;    // size = nFaces
    std::vector<int> neighbor; // size = nFaces
    std::vector<float> lower;  // size = nFaces: coefficient for owner += lower * psi[neighbor]
    std::vector<float> upper;  // size = nFaces: coefficient for neighbor += upper * psi[owner]
    std::vector<float> diag;   // size = nCells
};

// ============================================================================
// Vulkan Context
// ============================================================================
struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    bool valid = false;

    ~VkCtx() { destroy(); }

    bool init() {
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo instInfo{};
        instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        instInfo.pApplicationInfo = &appInfo;

        if (vkCreateInstance(&instInfo, nullptr, &instance) != VK_SUCCESS) return false;

        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        if (count == 0) return false;

        std::vector<VkPhysicalDevice> devs(count);
        vkEnumeratePhysicalDevices(instance, &count, devs.data());

        for (auto& d : devs) {
            VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
            std::cout << "  Found: " << p.deviceName << std::endl;
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) gpu = d;
            if (!gpu) gpu = d;
        }

        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qfps(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, qfps.data());
        for (uint32_t i = 0; i < qcount; i++)
            if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }

        float pri = 1.0f;
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = qfi; qi.queueCount = 1; qi.pQueuePriorities = &pri;

        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;

        if (vkCreateDevice(gpu, &di, nullptr, &device) != VK_SUCCESS) return false;
        vkGetDeviceQueue(device, qfi, 0, &queue);

        VkCommandPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        ci.queueFamilyIndex = qfi;
        vkCreateCommandPool(device, &ci, nullptr, &cmdPool);

        valid = true; return true;
    }

    void destroy() {
        if (device) { vkDeviceWaitIdle(device); vkDestroyDevice(device, nullptr); }
        if (instance) vkDestroyInstance(instance, nullptr);
        valid = false;
    }

    VkCommandBuffer cmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmdPool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VkCommandBuffer c; vkAllocateCommandBuffers(device, &ai, &c);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(c, &bi); return c;
    }

    void submit(VkCommandBuffer c) {
        vkEndCommandBuffer(c);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &c;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkFreeCommandBuffers(device, cmdPool, 1, &c);
    }
};

// ============================================================================
// GPU Buffer
// ============================================================================
struct GpuBuffer {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize sz = 0;
    void* mapped = nullptr;

    bool create(VkCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags) {
        sz = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage;
        vkCreateBuffer(ctx.device, &bi, nullptr, &buf);

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.device, buf, &mr);

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = findType(ctx, mr.memoryTypeBits, flags);

        vkAllocateMemory(ctx.device, &ai, nullptr, &mem);
        vkBindBufferMemory(ctx.device, buf, mem, 0);

        if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            vkMapMemory(ctx.device, mem, 0, size, 0, &mapped);
        return true;
    }

    void upload(VkCtx& ctx, const void* data, VkDeviceSize size) {
        if (mapped) { memcpy(mapped, data, size); return; }
        GpuBuffer tmp; tmp.create(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        memcpy(tmp.mapped, data, size);
        VkCommandBuffer c = ctx.cmd();
        VkBufferCopy cc{};
        cc.srcOffset = 0; cc.dstOffset = 0; cc.size = size;
        vkCmdCopyBuffer(c, tmp.buf, buf, 1, &cc);
        ctx.submit(c);
        tmp.destroy(ctx);
    }

    void destroy(VkCtx& ctx) {
        if (mapped) vkUnmapMemory(ctx.device, mem);
        if (mem) vkFreeMemory(ctx.device, mem, nullptr);
        if (buf) vkDestroyBuffer(ctx.device, buf, nullptr);
    }

private:
    int findType(VkCtx& ctx, uint32_t bits, VkMemoryPropertyFlags flags) {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx.gpu, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1 << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
                return i;
        return -1;
    }
};

// ============================================================================
// Build Face Matrix (3D Laplacian)
// ============================================================================
FaceMatrix buildFaceMatrix(int nx, int ny, int nz) {
    int nCells = nx * ny * nz;
    auto cid = [&](int i,int j,int k){ return i + j*nx + k*nx*ny; };

    FaceMatrix fm;
    fm.nCells = nCells;

    // X-faces
    for (int k=0;k<nz;k++) for (int j=0;j<ny;j++) for (int i=0;i<nx-1;i++) {
        fm.owner.push_back(cid(i,j,k));
        fm.neighbor.push_back(cid(i+1,j,k));
        fm.lower.push_back(-1.0f);
        fm.upper.push_back(-1.0f);
    }
    // Y-faces
    for (int k=0;k<nz;k++) for (int j=0;j<ny-1;j++) for (int i=0;i<nx;i++) {
        fm.owner.push_back(cid(i,j,k));
        fm.neighbor.push_back(cid(i,j+1,k));
        fm.lower.push_back(-1.0f);
        fm.upper.push_back(-1.0f);
    }
    // Z-faces
    for (int k=0;k<nz-1;k++) for (int j=0;j<ny;j++) for (int i=0;i<nx;i++) {
        fm.owner.push_back(cid(i,j,k));
        fm.neighbor.push_back(cid(i,j,k+1));
        fm.lower.push_back(-1.0f);
        fm.upper.push_back(-1.0f);
    }

    fm.nFaces = (int)fm.owner.size();

    // Diagonal
    fm.diag.assign(nCells, 0.0f);
    for (int f=0;f<fm.nFaces;f++) {
        fm.diag[fm.owner[f]] += std::abs(fm.lower[f]);
        fm.diag[fm.neighbor[f]] += std::abs(fm.upper[f]);
    }
    for (int i=0;i<nCells;i++) fm.diag[i] += 6.0f;

    return fm;
}

// ============================================================================
// CPU SpMV (Face-based, like GPU version)
// ============================================================================
void cpuSpmv(const FaceMatrix& fm, const float* x, float* y) {
    for (int i=0;i<fm.nCells;i++) y[i] = fm.diag[i] * x[i];
    for (int f=0;f<fm.nFaces;f++) {
        int o = fm.owner[f];
        int n = fm.neighbor[f];
        y[o] += fm.lower[f] * x[n];
        y[n] += fm.upper[f] * x[o];
    }
}

// ============================================================================
// GPU SpMV
// ============================================================================
bool gpuSpmv(VkCtx& ctx, const FaceMatrix& fm, const float* x, float* y) {
    // Load SPIR-V
    std::ifstream spv("spmv_simple.spv", std::ios::binary);
    if (!spv) {
        std::cerr << "ERROR: spmv_simple.spv not found" << std::endl;
        return false;
    }
    std::vector<char> code((std::istreambuf_iterator<char>(spv)), {});
    spv.close();

    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = code.size();
    smi.pCode = (uint32_t*)code.data();
    VkShaderModule mod;
    vkCreateShaderModule(ctx.device, &smi, nullptr, &mod);

    // Descriptor set layout
    VkDescriptorSetLayoutBinding bindings[6];
    for (int i=0;i<6;i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayout dsl;
    VkDescriptorSetLayoutCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dci.bindingCount = 6;
    dci.pBindings = bindings;
    vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &dsl);

    // Pipeline layout with push constants
    VkPushConstantRange pcr[1];
    pcr[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr[0].offset = 0;
    pcr[0].size = sizeof(int);  // nFaces

    VkPipelineLayout pl;
    VkPipelineLayoutCreateInfo plc{};
    plc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &dsl;
    plc.pushConstantRangeCount = 1;
    plc.pPushConstantRanges = pcr;
    vkCreatePipelineLayout(ctx.device, &plc, nullptr, &pl);

    // Pipeline
    VkPipelineShaderStageCreateInfo ssci{};
    ssci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ssci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ssci.module = mod;
    ssci.pName = "main";

    VkComputePipelineCreateInfo cp{};
    cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp.stage = ssci;
    cp.layout = pl;

    VkPipeline pipeline;
    vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline);

    // Descriptor pool
    VkDescriptorPoolSize poolSizes[1];
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[0].descriptorCount = 6;

    VkDescriptorPool dp;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = poolSizes;
    vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dp);

    // Allocate descriptor set
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    vkAllocateDescriptorSets(ctx.device, &dsai, &ds);

    // Create face-interleaved values array [lower0, upper0, lower1, upper1, ...]
    std::vector<float> faceValues(2 * fm.nFaces);
    for (int f=0;f<fm.nFaces;f++) {
        faceValues[2*f] = fm.lower[f];
        faceValues[2*f+1] = fm.upper[f];
    }

    // Create and upload buffers
    GpuBuffer bVals, bPsi, bApsi, bOwn, bNei;

    VkDeviceSize valsSize = (VkDeviceSize)faceValues.size() * sizeof(float);
    VkDeviceSize psiSize = (VkDeviceSize)fm.nCells * sizeof(float);
    VkDeviceSize addrSize = (VkDeviceSize)fm.nFaces * sizeof(int);

    bVals.create(ctx, valsSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bPsi.create(ctx, psiSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bApsi.create(ctx, psiSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bOwn.create(ctx, addrSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bNei.create(ctx, addrSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    bVals.upload(ctx, faceValues.data(), valsSize);
    bPsi.upload(ctx, x, psiSize);
    bOwn.upload(ctx, fm.owner.data(), addrSize);
    bNei.upload(ctx, fm.neighbor.data(), addrSize);

    // Zero Apsi
    std::vector<float> zeroApsi(fm.nCells, 0.0f);
    GpuBuffer bApsiInit;
    bApsiInit.create(ctx, psiSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    bApsiInit.upload(ctx, zeroApsi.data(), psiSize);
    VkCommandBuffer cZero = ctx.cmd();
    VkBufferCopy cc{};
    cc.srcOffset = 0; cc.dstOffset = 0; cc.size = psiSize;
    vkCmdCopyBuffer(cZero, bApsiInit.buf, bApsi.buf, 1, &cc);
    ctx.submit(cZero);
    bApsiInit.destroy(ctx);

    // Update descriptor set
    VkDescriptorBufferInfo dbi[6];
    dbi[0].buffer = bVals.buf; dbi[0].offset = 0; dbi[0].range = VK_WHOLE_SIZE;
    dbi[1].buffer = bPsi.buf; dbi[1].offset = 0; dbi[1].range = VK_WHOLE_SIZE;
    dbi[2].buffer = bApsi.buf; dbi[2].offset = 0; dbi[2].range = VK_WHOLE_SIZE;
    dbi[3].buffer = bOwn.buf; dbi[3].offset = 0; dbi[3].range = VK_WHOLE_SIZE;
    dbi[4].buffer = bNei.buf; dbi[4].offset = 0; dbi[4].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[5];
    for (int i=0;i<5;i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(ctx.device, 5, writes, 0, nullptr);

    // Dispatch
    VkCommandBuffer cmd = ctx.cmd();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);

    int nFaces = fm.nFaces;
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &nFaces);

    vkCmdDispatch(cmd, (fm.nFaces + 255)/256, 1, 1);
    ctx.submit(cmd);

    // Read back
    GpuBuffer tmp;
    tmp.create(ctx, psiSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandBuffer c2 = ctx.cmd();
    VkBufferCopy cc2{};
    cc2.srcOffset = 0; cc2.dstOffset = 0; cc2.size = psiSize;
    vkCmdCopyBuffer(c2, bApsi.buf, tmp.buf, 1, &cc2);
    ctx.submit(c2);
    memcpy(y, tmp.mapped, (size_t)fm.nCells * sizeof(float));

    // Cleanup
    bVals.destroy(ctx); bPsi.destroy(ctx); bApsi.destroy(ctx); bOwn.destroy(ctx); bNei.destroy(ctx); tmp.destroy(ctx);
    vkDestroyShaderModule(ctx.device, mod, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    vkDestroyDescriptorPool(ctx.device, dp, nullptr);

    return true;
}

// ============================================================================
// Main
// ============================================================================
int main(int argc, char** argv) {
    int nx=(argc>1)?atoi(argv[1]):32, ny=(argc>2)?atoi(argv[2]):32, nz=(argc>3)?atoi(argv[3]):32;

    std::cout<<"========================================\n  Vulkan SpMV Standalone Test\n========================================\n";
    std::cout<<"Grid: "<<nx<<"x"<<ny<<"x"<<nz<<"\n";

    std::cout<<"\n[1] Building face matrix...\n";
    FaceMatrix fm = buildFaceMatrix(nx, ny, nz);
    std::cout<<"  Cells:"<<fm.nCells<<" Faces:"<<fm.nFaces<<"\n";

    std::cout<<"\n[2] Test vector...\n";
    std::mt19937 rng(42);
    std::vector<float> x(fm.nCells), y_cpu(fm.nCells), y_gpu(fm.nCells);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1,1)(rng);

    std::cout<<"\n[3] CPU SpMV (warm-up)...\n";
    cpuSpmv(fm, x.data(), y_cpu.data());
    std::cout<<"  Warm-up done\n";

    std::cout<<"\n[4] CPU SpMV (timed)...\n";
    const int CPU_RUNS = 100;
    auto t0=std::chrono::high_resolution_clock::now();
    for (int r=0; r<CPU_RUNS; r++) cpuSpmv(fm, x.data(), y_cpu.data());
    auto t1=std::chrono::high_resolution_clock::now();
    double ct=std::chrono::duration<double>(t1-t0).count() / CPU_RUNS;
    std::cout<<"  Time:"<<ct*1e6<<" us (avg over "<<CPU_RUNS<<" runs)\n";

    std::cout<<"\n[5] Vulkan init...\n";
    VkCtx ctx;
    if (!ctx.init()) { std::cerr<<"Vulkan init failed\n"; return 1; }
    std::cout<<"  OK\n";

    std::cout<<"\n[6] GPU SpMV...\n";
    t0=std::chrono::high_resolution_clock::now();
    bool ok = gpuSpmv(ctx, fm, x.data(), y_gpu.data());
    t1=std::chrono::high_resolution_clock::now();
    double gt=std::chrono::duration<double>(t1-t0).count();

    if (ok) {
        std::cout<<"  Time:"<<gt*1000<<" ms\n  Speedup:"<<ct/gt<<"x\n";
        std::cout<<"\n[7] Verify...\n";
        int diff=0; float maxErr=0;
        for (int i=0;i<fm.nCells;i++) {
            float e=std::abs(y_cpu[i]-y_gpu[i]);
            if (e>1e-4f) diff++;
            maxErr=std::max(maxErr,e);
        }
        std::cout<<"  Diff:"<<diff<<" MaxErr:"<<maxErr<<"\n";
        std::cout<<(diff==0?"  [PASS]":"  [WARN]")<<"\n";
        std::cout<<"  First 8 GPU:"; for (int i=0;i<8;i++) std::cout<<" "<<y_gpu[i]; std::cout<<"\n";
        std::cout<<"  First 8 CPU:"; for (int i=0;i<8;i++) std::cout<<" "<<y_cpu[i]; std::cout<<"\n";
    } else {
        std::cout<<"  GPU failed\n";
    }

    std::cout<<"\n========================================\n";
    return 0;
}
