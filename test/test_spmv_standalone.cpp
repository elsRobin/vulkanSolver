/*---------------------------------------------------------------------------*\
  Standalone Vulkan SpMV Test - No external dependency
  Usage: ./testVulkanSpMV [nx] [ny] [nz]
\*---------------------------------------------------------------------------*/

#define NOMINMAX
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
struct CsrMatrix { int nCells, nNonZeros; std::vector<float> values, diag; std::vector<int> colIdx, rowPtr; };
struct MeshData { CsrMatrix csr; std::vector<int> own, neigh; int nf; };
struct FaceColoring { int nColors; std::vector<int> faceColor; std::vector<std::vector<int>> colorGroups; };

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
        std::cout << "  Creating instance..." << std::endl;

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo instInfo{};
        instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        instInfo.pApplicationInfo = &appInfo;

        VkResult res = vkCreateInstance(&instInfo, nullptr, &instance);
        if (res != VK_SUCCESS) {
            std::cerr << "  Failed to create instance: " << res << std::endl;
            return false;
        }

        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        if (count == 0) {
            std::cerr << "  No Vulkan devices found" << std::endl;
            return false;
        }

        std::vector<VkPhysicalDevice> devs(count);
        vkEnumeratePhysicalDevices(instance, &count, devs.data());

        std::cout << "  Found " << count << " device(s)" << std::endl;

        for (auto& d : devs) {
            VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
            std::cout << "    " << p.deviceName << " (type " << p.deviceType << ")" << std::endl;
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) gpu = d;
            if (!gpu) gpu = d;
        }

        // Check compute support
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qfps(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, qfps.data());

        bool hasCompute = false;
        for (uint32_t i = 0; i < qcount; i++) {
            if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfi = i;
                hasCompute = true;
                std::cout << "    Queue family " << i << " supports compute" << std::endl;
                break;
            }
        }

        if (!hasCompute) {
            std::cerr << "  ERROR: Device does not support compute" << std::endl;
            return false;
        }

        float pri = 1.0f;
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = qfi;
        qi.queueCount = 1;
        qi.pQueuePriorities = &pri;

        VkPhysicalDeviceFeatures features{};
        vkGetPhysicalDeviceFeatures(gpu, &features);

        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.pEnabledFeatures = &features;

        std::cout << "  Creating device..." << std::endl;
        res = vkCreateDevice(gpu, &di, nullptr, &device);
        if (res != VK_SUCCESS) {
            std::cerr << "  Failed to create device: " << res << std::endl;
            return false;
        }

        vkGetDeviceQueue(device, qfi, 0, &queue);

        VkCommandPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        ci.queueFamilyIndex = qfi;
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

        std::cout << "  Creating command pool..." << std::endl;
        res = vkCreateCommandPool(device, &ci, nullptr, &cmdPool);
        if (res != VK_SUCCESS) {
            std::cerr << "  Failed to create command pool: " << res << std::endl;
            return false;
        }

        valid = true;
        std::cout << "  Vulkan initialized successfully" << std::endl;
        return true;
    }

    void destroy() {
        if (device) { vkDeviceWaitIdle(device); vkDestroyDevice(device, nullptr); }
        if (instance) vkDestroyInstance(instance, nullptr);
        valid = false;
    }

    VkCommandBuffer cmd() {
        VkCommandBuffer cmdBuf;

        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmdPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &ai, &cmdBuf);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmdBuf, &bi);

        return cmdBuf;
    }

    bool submit(VkCommandBuffer cmdBuf) {
        std::cout << "        submit: calling vkEndCommandBuffer..." << std::endl;
        VkResult res = vkEndCommandBuffer(cmdBuf);
        if (res != VK_SUCCESS) {
            std::cerr << "        ERROR: vkEndCommandBuffer failed: " << res << std::endl;
            return false;
        }
        std::cout << "        submit: vkEndCommandBuffer OK, calling vkQueueSubmit..." << std::endl;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmdBuf;
        res = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        if (res != VK_SUCCESS) {
            std::cerr << "        ERROR: vkQueueSubmit failed: " << res << std::endl;
            return false;
        }
        std::cout << "        submit: vkQueueSubmit OK, calling vkDeviceWaitIdle..." << std::endl;
        res = vkDeviceWaitIdle(device);
        if (res != VK_SUCCESS) {
            std::cerr << "        ERROR: vkDeviceWaitIdle failed: " << res << std::endl;
        }
        std::cout << "        submit: freeing command buffer..." << std::endl;
        vkFreeCommandBuffers(device, cmdPool, 1, &cmdBuf);
        return true;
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
        VkResult res = vkCreateBuffer(ctx.device, &bi, nullptr, &buf);
        if (res != VK_SUCCESS) {
            std::cerr << "        ERROR: vkCreateBuffer failed: " << res << std::endl;
            return false;
        }

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.device, buf, &mr);

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = (uint32_t)findType(ctx, mr.memoryTypeBits, flags);
        if (ai.memoryTypeIndex == UINT32_MAX) {
            std::cerr << "        ERROR: findType returned -1, cannot allocate memory" << std::endl;
            vkDestroyBuffer(ctx.device, buf, nullptr);
            return false;
        }

        res = vkAllocateMemory(ctx.device, &ai, nullptr, &mem);
        if (res != VK_SUCCESS) {
            std::cerr << "        ERROR: vkAllocateMemory failed: " << res << std::endl;
            vkDestroyBuffer(ctx.device, buf, nullptr);
            return false;
        }
        vkBindBufferMemory(ctx.device, buf, mem, 0);

        if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            res = vkMapMemory(ctx.device, mem, 0, size, 0, &mapped);
            if (res != VK_SUCCESS) {
                std::cerr << "        ERROR: vkMapMemory failed: " << res << std::endl;
                vkFreeMemory(ctx.device, mem, nullptr);
                vkDestroyBuffer(ctx.device, buf, nullptr);
                return false;
            }
        }
        return true;
    }

    bool upload(VkCtx& ctx, const void* data, VkDeviceSize size) {
        std::cout << "        upload: mapped=" << (mapped ? "yes" : "no") << std::endl;
        if (mapped) { memcpy(mapped, data, size); return true; }
        std::cout << "        upload: creating staging buffer..." << std::endl;
        GpuBuffer tmp;
        if (!tmp.create(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            std::cerr << "        upload: FAILED to create staging buffer" << std::endl;
            return false;
        }
        std::cout << "        upload: staging mapped=" << (tmp.mapped ? "yes" : "no") << std::endl;
        if (!tmp.mapped) {
            std::cerr << "        upload: ERROR - staging buffer not mapped!" << std::endl;
            tmp.destroy(ctx);
            return false;
        }
        memcpy(tmp.mapped, data, size);
        std::cout << "        upload: data copied, creating cmd buffer..." << std::endl;
        VkCommandBuffer c = ctx.cmd();
        std::cout << "        upload: copying buffer..." << std::endl;
        VkBufferCopy cc{};
        cc.srcOffset = 0; cc.dstOffset = 0; cc.size = size;
        vkCmdCopyBuffer(c, tmp.buf, buf, 1, &cc);
        std::cout << "        upload: submitting..." << std::endl;
        if (!ctx.submit(c)) {
            std::cerr << "        upload: submit failed!" << std::endl;
            tmp.destroy(ctx);
            return false;
        }
        std::cout << "        upload: done" << std::endl;
        tmp.destroy(ctx);
        return true;
    }

    bool download(VkCtx& ctx, void* data, VkDeviceSize size) {
        if (mapped) {
            memcpy(data, mapped, (size_t)size);
            return true;
        }
        // Fallback: use staging buffer
        GpuBuffer staging;
        if (!staging.create(ctx, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            std::cerr << "        download: FAILED to create staging buffer" << std::endl;
            return false;
        }
        VkCommandBuffer c = ctx.cmd();
        VkBufferCopy cc{};
        cc.srcOffset = 0; cc.dstOffset = 0; cc.size = size;
        vkCmdCopyBuffer(c, buf, staging.buf, 1, &cc);
        if (!ctx.submit(c)) {
            std::cerr << "        download: submit failed!" << std::endl;
            staging.destroy(ctx);
            return false;
        }
        memcpy(data, staging.mapped, (size_t)size);
        staging.destroy(ctx);
        return true;
    }

    bool clear(VkCtx& ctx, uint32_t value = 0) {
        // Since this buffer is HOST_VISIBLE, we can directly memset
        if (mapped) {
            memset(mapped, (int)value, (size_t)sz);
            return true;
        }
        
        // Fallback: use staging buffer
        std::cout << "        clear: mapped=null, using staging buffer..." << std::endl;
        
        GpuBuffer staging;
        if (!staging.create(ctx, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            std::cerr << "        clear: FAILED to create staging buffer" << std::endl;
            return false;
        }
        
        if (!staging.mapped) {
            std::cerr << "        clear: ERROR - staging buffer not mapped!" << std::endl;
            staging.destroy(ctx);
            return false;
        }
        
        memset(staging.mapped, (int)value, (size_t)sz);
        
        VkCommandBuffer c = ctx.cmd();
        VkBufferCopy cc{};
        cc.srcOffset = 0; cc.dstOffset = 0; cc.size = sz;
        vkCmdCopyBuffer(c, staging.buf, buf, 1, &cc);
        
        std::cout << "        clear: submitting..." << std::endl;
        bool ok = ctx.submit(c);
        staging.destroy(ctx);
        return ok;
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
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
                return (int)i;
        std::cerr << "        ERROR: findType failed, bits=" << bits << " flags=" << flags << std::endl;
        return -1;
    }
};

// ============================================================================
// Build CSR Matrix + Mesh Faces (3D Laplacian)
// Returns both the CSR matrix (for CPU SpMV) and the mesh face data (own/neigh)
// ============================================================================
MeshData buildMesh(int nx, int ny, int nz) {
    int nCells = nx * ny * nz;
    auto cid = [&](int i,int j,int k){ return i + j*nx + k*nx*ny; };

    std::vector<int> own, neigh;
    int nf = (nx-1)*ny*nz + nx*(ny-1)*nz + nx*ny*(nz-1);
    own.reserve(nf); neigh.reserve(nf);

    // X-direction internal faces: (i,j,k) -- (i+1,j,k)
    for (int k=0;k<nz;k++) for (int j=0;j<ny;j++) for (int i=0;i<nx-1;i++) {
        own.push_back(cid(i,j,k)); neigh.push_back(cid(i+1,j,k));
    }
    // Y-direction internal faces: (i,j,k) -- (i,j+1,k)
    for (int k=0;k<nz;k++) for (int j=0;j<ny-1;j++) for (int i=0;i<nx;i++) {
        own.push_back(cid(i,j,k)); neigh.push_back(cid(i,j+1,k));
    }
    // Z-direction internal faces: (i,j,k) -- (i,j,k+1)
    for (int k=0;k<nz-1;k++) for (int j=0;j<ny;j++) for (int i=0;i<nx;i++) {
        own.push_back(cid(i,j,k)); neigh.push_back(cid(i,j,k+1));
    }

    MeshData md;
    md.nf = nf;
    md.own = std::move(own);
    md.neigh = std::move(neigh);

    // Build CSR matrix from the face data
    md.csr.nCells = nCells; md.csr.nNonZeros = 2*nf;
    md.csr.values.resize(md.csr.nNonZeros);
    md.csr.colIdx.resize(md.csr.nNonZeros);
    md.csr.rowPtr.assign(nCells+1, 0);

    for (int f=0;f<nf;f++) { md.csr.rowPtr[md.own[f]]++; md.csr.rowPtr[md.neigh[f]]++; }
    int run=0; for (int c=0;c<nCells;c++) { int old=md.csr.rowPtr[c]; md.csr.rowPtr[c]=run; run+=old; }
    md.csr.rowPtr[nCells]=run;

    std::vector<int> nxt(nCells); for (int c=0;c<nCells;c++) nxt[c]=md.csr.rowPtr[c];
    for (int f=0;f<nf;f++) {
        md.csr.values[nxt[md.own[f]]]=-1.0f; md.csr.colIdx[nxt[md.own[f]]++]=md.neigh[f];
        md.csr.values[nxt[md.neigh[f]]]=-1.0f; md.csr.colIdx[nxt[md.neigh[f]]++]=md.own[f];
    }
    // Diagonal: degree of each cell = rowPtr[i+1] - rowPtr[i]
    md.csr.diag.resize(nCells);
    for (int i=0; i<nCells; i++)
        md.csr.diag[i] = (float)(md.csr.rowPtr[i+1] - md.csr.rowPtr[i]);

    return md;
}

// ============================================================================
// CPU SpMV (full: off-diagonal + diagonal)
// ============================================================================
void cpuSpmv(const CsrMatrix& m, const float* x, float* y) {
    for (int i=0;i<m.nCells;i++) {
        float sum = m.diag[i] * x[i];  // Diagonal first
        for (int j=m.rowPtr[i];j<m.rowPtr[i+1];j++) {
            sum += m.values[j]*x[m.colIdx[j]];
        }
        y[i] = sum;
    }
}

// ============================================================================
// Face Coloring (Simple Greedy)
// ============================================================================
FaceColoring colorFaces(const std::vector<int>& own, const std::vector<int>& neigh, int nf, int nc) {
    std::vector<std::vector<int>> cf(nc);
    for (int f=0;f<nf;f++) {
        if (own[f] < 0 || own[f] >= nc || neigh[f] < 0 || neigh[f] >= nc) {
            std::cerr << "[ERROR] Invalid cell index at face " << f << ": own=" << own[f] << ", neigh=" << neigh[f] << std::endl;
        }
        cf[own[f]].push_back(f); cf[neigh[f]].push_back(f);
    }

    FaceColoring r; r.faceColor.assign(nf,-1);
    std::vector<int> used(nc*64, 0); // optimistic upper bound

    for (int f=0;f<nf;f++) {
        // Mark used colors
        for (int g : cf[own[f]]) {
            if (r.faceColor[g]>=0) {
                int colorIdx = r.faceColor[g];
                if (colorIdx >= (int)used.size()) {
                    std::cerr << "[ERROR] colorIdx=" << colorIdx << " >= used.size()=" << used.size() << " at f=" << f << std::endl;
                }
                used[colorIdx]=f+1;
            }
        }
        for (int g : cf[neigh[f]]) {
            if (r.faceColor[g]>=0) {
                int colorIdx = r.faceColor[g];
                if (colorIdx >= (int)used.size()) {
                    std::cerr << "[ERROR] colorIdx=" << colorIdx << " >= used.size()=" << used.size() << " at f=" << f << std::endl;
                }
                used[colorIdx]=f+1;
            }
        }
        int c=0; while (c<(int)r.colorGroups.size() && used[c]==f+1) c++;
        r.faceColor[f]=c;
        if (c>=(int)r.colorGroups.size()) r.colorGroups.push_back({});
        r.colorGroups[c].push_back(f);
    }
    r.nColors=(int)r.colorGroups.size();
    return r;
}

// ============================================================================
// GPU SpMV (CSR-based, NO race conditions)
// ============================================================================
bool gpuSpmvCsr(VkCtx& ctx, const CsrMatrix& m, const float* x, float* y) {
    std::cout << "    Loading CSR SPIR-V shader (spmv_csr.spv)..." << std::endl;
    
    std::ifstream spv("spmv_csr.spv", std::ios::binary);
    if (!spv) {
        std::cerr << "    ERROR: spmv_csr.spv not found" << std::endl;
        return false;
    }
    std::vector<char> code((std::istreambuf_iterator<char>(spv)), {});
    spv.close();
    std::cout << "    SPIR-V size: " << code.size() << " bytes" << std::endl;

    // Create shader module
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = code.size();
    smi.pCode = (uint32_t*)code.data();
    VkShaderModule mod;
    VkResult res = vkCreateShaderModule(ctx.device, &smi, nullptr, &mod);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create shader module: " << res << std::endl;
        return false;
    }
    std::cout << "    Shader module created" << std::endl;

    // Descriptor set layout - 6 bindings (CSR format)
    VkDescriptorSetLayoutBinding bindings[6];
    for (int i=0; i<6; i++) {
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
    res = vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &dsl);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create descriptor set layout: " << res << std::endl;
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }

    // Pipeline layout (push constant: nCells)
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(int);
    
    VkPipelineLayout pl;
    VkPipelineLayoutCreateInfo plc{};
    plc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &dsl;
    plc.pushConstantRangeCount = 1;
    plc.pPushConstantRanges = &pcr;
    res = vkCreatePipelineLayout(ctx.device, &plc, nullptr, &pl);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create pipeline layout: " << res << std::endl;
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }

    // Compute pipeline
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
    res = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create compute pipeline: " << res << std::endl;
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }
    std::cout << "    Compute pipeline created" << std::endl;

    // Descriptor pool
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 6;
    
    VkDescriptorPool dp;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    res = vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dp);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create descriptor pool: " << res << std::endl;
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }

    // Allocate descriptor set
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    res = vkAllocateDescriptorSets(ctx.device, &dsai, &ds);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to allocate descriptor set: " << res << std::endl;
        vkDestroyDescriptorPool(ctx.device, dp, nullptr);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }

    // Create buffers (CSR format)
    GpuBuffer bRowPtr, bColIdx, bValues, bPsi, bDiag, bApsi;
    
    VkDeviceSize rowPtrSize = (VkDeviceSize)(m.nCells+1) * sizeof(int);
    VkDeviceSize colIdxSize = (VkDeviceSize)m.nNonZeros * sizeof(int);
    VkDeviceSize valuesSize = (VkDeviceSize)m.nNonZeros * sizeof(float);
    VkDeviceSize vecSize = (VkDeviceSize)m.nCells * sizeof(float);
    
    std::cout << "    Creating rowPtr buffer..." << std::endl;
    if (!bRowPtr.create(ctx, rowPtrSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create rowPtr buffer" << std::endl; return false;
    }
    std::cout << "    Creating colIdx buffer..." << std::endl;
    if (!bColIdx.create(ctx, colIdxSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create colIdx buffer" << std::endl; return false;
    }
    std::cout << "    Creating values buffer..." << std::endl;
    if (!bValues.create(ctx, valuesSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create values buffer" << std::endl; return false;
    }
    std::cout << "    Creating psi buffer..." << std::endl;
    if (!bPsi.create(ctx, vecSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create psi buffer" << std::endl; return false;
    }
    std::cout << "    Creating diag buffer..." << std::endl;
    if (!bDiag.create(ctx, vecSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create diag buffer" << std::endl; return false;
    }
    std::cout << "    Creating Apsi buffer..." << std::endl;
    if (!bApsi.create(ctx, vecSize, 
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        std::cerr << "    Failed to create Apsi buffer" << std::endl; return false;
    }

    // Upload data
    std::cout << "    Uploading data..." << std::endl;
    bRowPtr.upload(ctx, m.rowPtr.data(), rowPtrSize);
    bColIdx.upload(ctx, m.colIdx.data(), colIdxSize);
    bValues.upload(ctx, m.values.data(), valuesSize);
    bPsi.upload(ctx, x, vecSize);
    bDiag.upload(ctx, m.diag.data(), vecSize);
    
    // Clear Apsi
    std::cout << "    Clearing Apsi..." << std::endl;
    if (!bApsi.clear(ctx)) {
        std::cerr << "    ERROR: bApsi.clear() failed!" << std::endl;
        return false;
    }

    // Write descriptor set
    VkDescriptorBufferInfo dbi[6] = {};
    dbi[0].buffer = bRowPtr.buf; dbi[0].offset = 0; dbi[0].range = VK_WHOLE_SIZE;
    dbi[1].buffer = bColIdx.buf; dbi[1].offset = 0; dbi[1].range = VK_WHOLE_SIZE;
    dbi[2].buffer = bValues.buf; dbi[2].offset = 0; dbi[2].range = VK_WHOLE_SIZE;
    dbi[3].buffer = bPsi.buf; dbi[3].offset = 0; dbi[3].range = VK_WHOLE_SIZE;
    dbi[4].buffer = bDiag.buf; dbi[4].offset = 0; dbi[4].range = VK_WHOLE_SIZE;
    dbi[5].buffer = bApsi.buf; dbi[5].offset = 0; dbi[5].range = VK_WHOLE_SIZE;
    
    VkWriteDescriptorSet writes[6] = {};
    for (int i = 0; i < 6; i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(ctx.device, 6, writes, 0, nullptr);

    // Dispatch: one thread per cell
    int cellDispatch = (m.nCells + 255) / 256;
    std::cout << "    Dispatching CSR kernel: " << cellDispatch << " workgroups for " << m.nCells << " cells..." << std::endl;
    
    VkCommandBuffer cmd = ctx.cmd();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    
    int pushCells = m.nCells;
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &pushCells);
    vkCmdDispatch(cmd, cellDispatch, 1, 1);
    
    // Submit and read back
    std::cout << "    Submitting..." << std::endl;
    if (!ctx.submit(cmd)) {
        std::cerr << "    Submit failed" << std::endl;
        return false;
    }
    
    std::cout << "    Reading back Apsi..." << std::endl;
    bApsi.download(ctx, y, vecSize);
    
    // Print first few results
    std::cout << "    GPU result (first 16): ";
    for (int i=0; i<16 && i<m.nCells; i++) std::cout << y[i] << " ";
    std::cout << std::endl;
    
    // Cleanup (simplified - in real code should use RAII)
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    vkDestroyDescriptorPool(ctx.device, dp, nullptr);
    vkDestroyShaderModule(ctx.device, mod, nullptr);
    
    return true;
}

// Original GPU SpMV (face-based, has race condition)
// ============================================================================
bool gpuSpmv(VkCtx& ctx, const CsrMatrix& m, const std::vector<int>& own,
             const std::vector<int>& neigh, const FaceColoring& col,
             const std::vector<float>& faceValues, const float* x, float* y, const float* y_cpu) {
    std::cout << "    Loading SPIR-V shader..." << std::endl;

    // Load SPIR-V (use simple version without face coloring)
    std::ifstream spv("spmv_simple.spv", std::ios::binary);
    if (!spv) {
        std::cerr << "    ERROR: spmv_simple.spv not found, trying spmv_planB.spv" << std::endl;
        spv.open("spmv_planB.spv", std::ios::binary);
        if (!spv) {
            std::cerr << "    ERROR: Neither shader found" << std::endl;
            return false;
        }
    }
    std::vector<char> code((std::istreambuf_iterator<char>(spv)), {});
    spv.close();
    std::cout << "    SPIR-V size: " << code.size() << " bytes" << std::endl;

    std::cout << "    Creating shader module..." << std::endl;

    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = code.size();
    smi.pCode = (uint32_t*)code.data();
    VkShaderModule mod;
    VkResult res = vkCreateShaderModule(ctx.device, &smi, nullptr, &mod);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create shader module: " << res << std::endl;
        return false;
    }
    std::cout << "    Shader module created: " << mod << std::endl;

    // Descriptor set layout - 6 bindings (0-5): values, psi, apsi, own, neigh, diag
    std::cout << "    Creating descriptor set layout..." << std::endl;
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
    dci.bindingCount = 6;  // 6 bindings (0-5)
    dci.pBindings = bindings;
    res = vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &dsl);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create descriptor set layout: " << res << std::endl;
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }
    std::cout << "    Descriptor set layout created" << std::endl;

    // Pipeline layout - push constant matches spmv_simple.comp (1 int: nFaces)
    std::cout << "    Creating pipeline layout..." << std::endl;
    VkPushConstantRange pcr[1];
    pcr[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr[0].offset = 0;
    pcr[0].size = sizeof(int);  // nFaces only (matches spmv_simple.comp)

    VkPipelineLayout pl;
    VkPipelineLayoutCreateInfo plc{};
    plc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &dsl;
    plc.pushConstantRangeCount = 1;
    plc.pPushConstantRanges = pcr;
    res = vkCreatePipelineLayout(ctx.device, &plc, nullptr, &pl);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create pipeline layout: " << res << std::endl;
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        return false;
    }
    std::cout << "    Pipeline layout created" << std::endl;

    // Pipeline
    std::cout << "    Creating compute pipeline..." << std::endl;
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
    std::cout << "    Calling vkCreateComputePipelines..." << std::endl;
    std::cout.flush();
    std::cerr.flush();
    
    // Try with disabled optimization to鎺掗櫎shader缂栬瘧闂
    VkComputePipelineCreateInfo cpWithFlags{};
    cpWithFlags.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpWithFlags.stage = ssci;
    cpWithFlags.layout = pl;
    cpWithFlags.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    
    res = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpWithFlags, nullptr, &pipeline);
    std::cout << "    vkCreateComputePipelines returned: " << res << std::endl;
    std::cout.flush();
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create compute pipeline: " << res << std::endl;
        std::cerr.flush();
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        return false;
    }
    std::cout << "    Compute pipeline created" << std::endl;

    // Descriptor pool - 6 descriptors for bindings 0-5
    std::cout << "    Creating descriptor pool..." << std::endl;
    VkDescriptorPoolSize poolSizes[1];
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[0].descriptorCount = 6;

    VkDescriptorPool dp;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = poolSizes;
    res = vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dp);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to create descriptor pool: " << res << std::endl;
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }
    std::cout << "    Descriptor pool created" << std::endl;

    // Allocate descriptor set
    std::cout << "    Allocating descriptor set..." << std::endl;
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    res = vkAllocateDescriptorSets(ctx.device, &dsai, &ds);
    if (res != VK_SUCCESS) {
        std::cerr << "    Failed to allocate descriptor set: " << res << std::endl;
        vkDestroyDescriptorPool(ctx.device, dp, nullptr);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        return false;
    }
    std::cout << "    Descriptor set allocated" << std::endl;

    // Create buffers
    std::cout << "    Creating buffers..." << std::endl;
    GpuBuffer bVals, bPsi, bApsi, bOwn, bNei, bDiag;

    int nf = (int)own.size();  // face count
    VkDeviceSize valsSize = (VkDeviceSize)(2*nf) * sizeof(float);  // face-interleaved: 2 values per face
    VkDeviceSize psiSize = (VkDeviceSize)m.nCells * sizeof(float);
    VkDeviceSize addrSize = (VkDeviceSize)own.size() * sizeof(int);
    VkDeviceSize diagSize = (VkDeviceSize)m.nCells * sizeof(float);

    std::cout << "    - values (face-interleaved): " << (2*nf) << " x 4 = " << valsSize << " bytes" << std::endl;
    std::cout << "    - psi: " << m.nCells << " x 4 = " << psiSize << " bytes" << std::endl;
    std::cout << "    - diag: " << m.nCells << " x 4 = " << diagSize << " bytes" << std::endl;

    std::cout << "    Creating values buffer..." << std::endl;
    if (!bVals.create(ctx, valsSize, 
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create values buffer" << std::endl; return false;
    }
    std::cout << "    Creating psi buffer..." << std::endl;
    if (!bPsi.create(ctx, psiSize, 
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create psi buffer" << std::endl; return false;
    }
    std::cout << "    Creating Apsi buffer..." << std::endl;
    if (!bApsi.create(ctx, psiSize, 
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        std::cerr << "    Failed to create Apsi buffer" << std::endl; return false;
    }
    std::cout << "    Creating owner buffer..." << std::endl;
    if (!bOwn.create(ctx, addrSize, 
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create owner buffer" << std::endl; return false;
    }
    std::cout << "    Creating neighbor buffer..." << std::endl;
    if (!bNei.create(ctx, addrSize,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        std::cerr << "    Failed to create neighbor buffer" << std::endl; return false;
    }
    std::cout << "    Creating diag buffer (HOST_VISIBLE for direct upload)..." << std::endl;
    if (!bDiag.create(ctx, diagSize,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        std::cerr << "    Failed to create diag buffer" << std::endl; return false;
    }

    std::cout << "    Uploading data..." << std::endl;
    bVals.upload(ctx, faceValues.data(), valsSize);
    bPsi.upload(ctx, x, psiSize);
    bOwn.upload(ctx, own.data(), addrSize);
    bNei.upload(ctx, neigh.data(), addrSize);
    bDiag.upload(ctx, m.diag.data(), diagSize);

    // Zero Apsi buffer before dispatch (shader uses +=)
    if (!bApsi.clear(ctx)) {
        std::cerr << "    ERROR: bApsi.clear() failed!" << std::endl;
        return false;
    }

    // Descriptor buffer infos - 6 bindings (0-5): values, psi, apsi, own, neigh, diag
    // MUST zero-init to avoid garbage in pNext, dstArrayElement, etc.
    VkDescriptorBufferInfo dbi[6] = {};

    dbi[0].buffer = bVals.buf; dbi[0].offset = 0; dbi[0].range = VK_WHOLE_SIZE;
    dbi[1].buffer = bPsi.buf; dbi[1].offset = 0; dbi[1].range = VK_WHOLE_SIZE;
    dbi[2].buffer = bApsi.buf; dbi[2].offset = 0; dbi[2].range = VK_WHOLE_SIZE;
    dbi[3].buffer = bOwn.buf; dbi[3].offset = 0; dbi[3].range = VK_WHOLE_SIZE;
    dbi[4].buffer = bNei.buf; dbi[4].offset = 0; dbi[4].range = VK_WHOLE_SIZE;
    dbi[5].buffer = bDiag.buf; dbi[5].offset = 0; dbi[5].range = VK_WHOLE_SIZE;

    // MUST zero-init VkWriteDescriptorSet - uninitialized pNext/pImageInfo/etc causes crash
    VkWriteDescriptorSet writes[6] = {};
    for (int i = 0; i < 6; i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(ctx.device, 6, writes, 0, nullptr);

    // =========================================================================
    // Dispatch 1: face contributions (spmv_simple.comp)
    // =========================================================================
    int faceDispatch = (nf + 255) / 256;
    std::cout << "    Dispatching face kernel: " << faceDispatch << " workgroups for " << nf << " faces..." << std::endl;

    VkCommandBuffer cmd = ctx.cmd();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);

    int pushFaces = nf;
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &pushFaces);
    vkCmdDispatch(cmd, faceDispatch, 1, 1);

    // Barrier: ensure face kernel finishes before diag kernel starts
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);

    // =========================================================================
    // Dispatch 2: diagonal contribution (spmv_diag.comp)
    // =========================================================================
    std::cout << "    Loading spmv_diag.spv..." << std::endl;
    std::ifstream diagSpv("spmv_diag.spv", std::ios::binary);
    if (!diagSpv) {
        std::cerr << "    ERROR: spmv_diag.spv not found" << std::endl;
        ctx.submit(cmd);
        return false;
    }
    std::vector<char> diagCode((std::istreambuf_iterator<char>(diagSpv)), {});
    diagSpv.close();

    VkShaderModuleCreateInfo dsmi{};
    dsmi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    dsmi.codeSize = diagCode.size();
    dsmi.pCode = (uint32_t*)diagCode.data();
    VkShaderModule diagMod;
    VkResult res2 = vkCreateShaderModule(ctx.device, &dsmi, nullptr, &diagMod);
    if (res2 != VK_SUCCESS) {
        std::cerr << "    Failed to create diag shader module: " << res2 << std::endl;
        ctx.submit(cmd);
        return false;
    }

    VkPipelineShaderStageCreateInfo diagSsci{};
    diagSsci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    diagSsci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    diagSsci.module = diagMod;
    diagSsci.pName = "main";

    VkComputePipelineCreateInfo diagCp{};
    diagCp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    diagCp.stage = diagSsci;
    diagCp.layout = pl;
    diagCp.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;

    VkPipeline diagPipeline;
    res2 = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &diagCp, nullptr, &diagPipeline);
    if (res2 != VK_SUCCESS) {
        std::cerr << "    Failed to create diag pipeline: " << res2 << std::endl;
        vkDestroyShaderModule(ctx.device, diagMod, nullptr);
        ctx.submit(cmd);
        return false;
    }

    int cellDispatch = (m.nCells + 255) / 256;
    std::cout << "    Dispatching diag kernel: " << cellDispatch << " workgroups for " << m.nCells << " cells..." << std::endl;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, diagPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    int pushCells = m.nCells;
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &pushCells);
    vkCmdDispatch(cmd, cellDispatch, 1, 1);

    std::cout << "    Submitting..." << std::endl;
    ctx.submit(cmd);

    vkDestroyShaderModule(ctx.device, diagMod, nullptr);
    vkDestroyPipeline(ctx.device, diagPipeline, nullptr);

    // Read back via tmp buffer
    std::cout << "    Reading back Apsi..." << std::endl;
    GpuBuffer tmp;
    if (!tmp.create(ctx, (VkDeviceSize)m.nCells * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        std::cerr << "    Failed to create tmp buffer for readback" << std::endl;
    } else {
        VkCommandBuffer c2 = ctx.cmd();
        VkBufferCopy cc{};
        cc.srcOffset = 0; cc.dstOffset = 0; cc.size = (VkDeviceSize)m.nCells * sizeof(float);
        vkCmdCopyBuffer(c2, bApsi.buf, tmp.buf, 1, &cc);
        ctx.submit(c2);

        std::cout << "    GPU result (first 16): ";
        float* result = (float*)tmp.mapped;
        for (int i=0; i<16 && i<m.nCells; i++) {
            std::cout << result[i] << " ";
        }
        std::cout << std::endl;

        memcpy(y, tmp.mapped, (size_t)m.nCells * sizeof(float));
        tmp.destroy(ctx);
    }

    std::cout << "    CPU result (first 16): ";
    for (int i=0; i<16 && i<m.nCells; i++) {
        std::cout << y_cpu[i] << " ";
    }
    std::cout << std::endl;

    std::cout << "    Face 0: owner=" << own[0] << " neighbor=" << neigh[0] << std::endl;
    std::cout << "    Cell 0: diag=" << m.diag[0] << " (degree=" << (m.rowPtr[1]-m.rowPtr[0]) << ")" << std::endl;

    // Cleanup
    bVals.destroy(ctx); bPsi.destroy(ctx); bApsi.destroy(ctx);
    bOwn.destroy(ctx); bNei.destroy(ctx); bDiag.destroy(ctx);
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

    std::cout<<"\n[1] Building CSR matrix...\n";
    MeshData md = buildMesh(nx, ny, nz);
    std::cout<<"  Cells:"<<md.csr.nCells<<" Non-zeros:"<<md.csr.nNonZeros<<"\n";

    std::cout<<"\n[2] Face coloring...\n";
    // own/neigh come DIRECTLY from buildMesh (mesh topology), NOT from CSR reconstruction
    int nf = md.nf;

    // Quick verification: check first few faces match mesh topology
    // X-faces: f = i + (nx-1)*j + (nx-1)*ny*k, owner=cid(i,j,k), neigh=cid(i+1,j,k)
    // Y-faces: f = (nx-1)*ny*nz + i + nx*j + nx*ny*k, owner=cid(i,j,k), neigh=cid(i,j+1,k)
    // Z-faces: f = (nx-1)*ny*nz + nx*(ny-1)*nz + i + nx*j + nx*ny*k, owner=cid(i,j,k), neigh=cid(i,j,k+1)

    auto col = colorFaces(md.own, md.neigh, nf, md.csr.nCells);
    std::cout<<"  Colors:"<<col.nColors<<"\n";

    // Create faceIdx array grouped by color (for color-aware dispatch)
    std::vector<int> faceIdx(nf);
    std::vector<int> colorCount(col.nColors, 0);
    std::vector<int> colorOffset(col.nColors+1, 0);
    
    // First pass: count faces per color
    for (int f=0; f<nf; f++) {
        colorCount[col.faceColor[f]]++;
    }
    // Second pass: compute offsets
    int offset = 0;
    for (int c=0; c<col.nColors; c++) {
        colorOffset[c] = offset;
        offset += colorCount[c];
    }
    colorOffset[col.nColors] = offset; // = nf
    
    // Third pass: fill faceIdx grouped by color
    std::vector<int> colorPos = colorOffset; // running position per color
    for (int f=0; f<nf; f++) {
        int c = col.faceColor[f];
        faceIdx[colorPos[c]++] = f;
    }
    

    std::cout<<"\n[3] Test vector...\n";
    std::mt19937 rng(42);
    std::vector<float> x(md.csr.nCells), y_cpu(md.csr.nCells), y_gpu(md.csr.nCells);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1,1)(rng);

    // Build face-interleaved values array for shader
    // Face f: lower = CSR[owner][colIdx=neighbor], upper = CSR[neighbor][colIdx=owner]
    std::cout<<"\n[3b] Building face-interleaved values...\n";
    std::vector<float> faceValues(2*nf);  // [lower0, upper0, lower1, upper1, ...]
    for (int f=0; f<nf; f++) {
        int owner = md.own[f], neighbor = md.neigh[f];
        // Find values in CSR matrix
        float valLower = 0.0f, valUpper = 0.0f;
        for (int j=md.csr.rowPtr[owner]; j<md.csr.rowPtr[owner+1]; j++) {
            if (md.csr.colIdx[j] == neighbor) { valLower = md.csr.values[j]; break; }
        }
        for (int j=md.csr.rowPtr[neighbor]; j<md.csr.rowPtr[neighbor+1]; j++) {
            if (md.csr.colIdx[j] == owner) { valUpper = md.csr.values[j]; break; }
        }
        faceValues[2*f] = valLower;
        faceValues[2*f+1] = valUpper;
    }
    std::cout<<"  Built "<<(2*nf)<<" face-interleaved values\n";

    // Debug: print first few face values
    for (int i=0; i<12; i++) std::cout << faceValues[i] << " ";

    // Also verify faceValues[0..5] should all be -1
    bool faceOk = true;
    for (int f=0; f<nf && f<100; f++) {
        if (faceValues[2*f] != -1.0f || faceValues[2*f+1] != -1.0f) {
            std::cout << "  [ERROR] faceValues[" << f << "] = " << faceValues[2*f] << ", " << faceValues[2*f+1] << " (expected -1, -1)\n";
            faceOk = false;
        }
    }

    std::cout<<"\n[4] CPU SpMV (warm-up)...\n";
    // Debug: print CSR rowPtr for first 5 cells
    for (int i=0; i<6; i++) std::cout << md.csr.rowPtr[i] << " ";
    for (int i=32766; i<=32768; i++) std::cout << md.csr.rowPtr[i] << " ";
    for (int j=md.csr.rowPtr[0]; j<md.csr.rowPtr[1]; j++) {
        std::cout << "col=" << md.csr.colIdx[j] << " val=" << md.csr.values[j] << " ";
    }
    std::cout << "\n";
    cpuSpmv(md.csr, x.data(), y_cpu.data()); // warm-up
    std::cout<<"  Warm-up done\n";

    std::cout<<"\n[4] CPU SpMV (timed)...\n";
    const int CPU_RUNS = 100;
    auto t0=std::chrono::high_resolution_clock::now();
    for (int r=0; r<CPU_RUNS; r++) {
        cpuSpmv(md.csr, x.data(), y_cpu.data());
    }
    auto t1=std::chrono::high_resolution_clock::now();
    double ct=std::chrono::duration<double>(t1-t0).count() / CPU_RUNS;
    std::cout<<"  Time:"<<ct*1e6<<" us (avg over "<<CPU_RUNS<<" runs)\n";

    // Debug: verify CPU result manually for cell 0
    float manual = 0.0f;
    for (int j=md.csr.rowPtr[0]; j<md.csr.rowPtr[1]; j++) {
        std::cout << "    values[" << j << "]=" << md.csr.values[j] << " * x[" << md.csr.colIdx[j] << "]=" << x[md.csr.colIdx[j]] << " = " << md.csr.values[j]*x[md.csr.colIdx[j]] << "\n";
        manual += md.csr.values[j] * x[md.csr.colIdx[j]];
    }
    std::cout << "    diag[0]=" << md.csr.diag[0] << " * x[0]=" << x[0] << " = " << md.csr.diag[0]*x[0] << "\n";
    manual += md.csr.diag[0] * x[0];
    std::cout << "    Sum = " << manual << ", CPU result = " << y_cpu[0] << "\n";
    for (int i=0; i<8; i++) std::cout << y_cpu[i] << " ";
    std::cout << "\n";

    // Debug: check cell 66
    int debugCell = 66;
    float manual66 = 0.0f;
    for (int j=md.csr.rowPtr[debugCell]; j<md.csr.rowPtr[debugCell+1]; j++) {
        std::cout << "    col=" << md.csr.colIdx[j] << " val=" << md.csr.values[j] << " psi=" << x[md.csr.colIdx[j]] << " contrib=" << md.csr.values[j]*x[md.csr.colIdx[j]] << "\n";
        manual66 += md.csr.values[j] * x[md.csr.colIdx[j]];
    }
    std::cout << "    diag=" << md.csr.diag[debugCell] << " * psi=" << x[debugCell] << " = " << md.csr.diag[debugCell]*x[debugCell] << "\n";
    manual66 += md.csr.diag[debugCell] * x[debugCell];
    std::cout << "    Sum = " << manual66 << ", CPU result = " << y_cpu[debugCell] << "\n";

    std::cout<<"\n[5] Vulkan init...\n";
    VkCtx ctx;
    if (!ctx.init()) { std::cerr<<"Vulkan init failed\n"; return 1; }
    std::cout<<"  OK\n";

    std::cout<<"\n[6] GPU SpMV (CSR-based, no race)...\n";
    t0=std::chrono::high_resolution_clock::now();
    bool ok = gpuSpmvCsr(ctx, md.csr, x.data(), y_gpu.data());
    t1=std::chrono::high_resolution_clock::now();
    double gt=std::chrono::duration<double>(t1-t0).count();

    if (ok) {
        std::cout<<"  Time:"<<gt*1000<<"ms\n  Speedup:"<<ct/gt<<"x\n";
        std::cout<<"\n[7] Verify...\n";
        int diff=0; float maxErr=0;
        for (int i=0;i<md.csr.nCells;i++) {
            float e=std::abs(y_cpu[i]-y_gpu[i]);
            if (e>1e-4f) diff++;
            maxErr=std::max(maxErr,e);
        }
        std::cout<<"  Diff:"<<diff<<" MaxErr:"<<maxErr<<"\n";
        // Debug: find first few mismatched cells
        int debugCount = 0;
        for (int i=0;i<md.csr.nCells && debugCount<5;i++) {
            float e=std::abs(y_cpu[i]-y_gpu[i]);
            if (e>1e-4f) {
                std::cout << "  [MISMATCH] cell " << i << ": CPU=" << y_cpu[i] << " GPU=" << y_gpu[i] << " diff=" << e;
                std::cout << " diag=" << md.csr.diag[i] << std::endl;
                debugCount++;
            }
        }
        std::cout<<(diff==0?"  [PASS]":"  [WARN]")<<"\n";
    } else {
        std::cout<<"  GPU failed\n";
    }

    std::cout<<"\n========================================\n";
    return 0;
}
