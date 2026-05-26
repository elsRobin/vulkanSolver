// testVulkanSpMV_csr.C - Simplified CSR-based SpMV test (NO race conditions)
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <cstring>
#include <cmath>
#include <random>
#include <chrono>

// ============================================================================
// Minimal Vulkan Context
// ============================================================================
struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    
    bool init() {
        // Instance
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "SpMV_CSR_Test";
        ai.apiVersion = VK_API_VERSION_1_2;
        
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        vkCreateInstance(&ici, nullptr, &instance);
        
        // Device
        uint32_t nGPU = 0;
        vkEnumeratePhysicalDevices(instance, &nGPU, nullptr);
        std::vector<VkPhysicalDevice> gpus(nGPU);
        vkEnumeratePhysicalDevices(instance, &nGPU, gpus.data());
        gpu = gpus[0];
        
        float qp = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &qp;
        
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        vkCreateDevice(gpu, &dci, nullptr, &device);
        vkGetDeviceQueue(device, 0, 0, &queue);
        
        // Command pool
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        vkCreateCommandPool(device, &cpci, nullptr, &cmdPool);
        return true;
    }
    
    VkCommandBuffer cmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmdPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        vkAllocateCommandBuffers(device, &ai, &cmd);
        
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        return cmd;
    }
    
    bool submit(VkCommandBuffer cmd) {
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
        return true;
    }
};

// ============================================================================
// GPU Buffer
// ============================================================================
struct GpuBuffer {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    
    bool create(VkCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags) {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage;
        vkCreateBuffer(ctx.device, &bi, nullptr, &buf);
        
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.device, buf, &mr);
        
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx.gpu, &mp);
        
        uint32_t memType = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) {
                memType = i; break;
            }
        }
        
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType;
        vkAllocateMemory(ctx.device, &ai, nullptr, &mem);
        vkBindBufferMemory(ctx.device, buf, mem, 0);
        return true;
    }
    
    void upload(VkCtx& ctx, const void* data, VkDeviceSize size) {
        // Create staging buffer
        VkBuffer stagingBuf;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(ctx.device, &bi, nullptr, &stagingBuf);
        
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.device, stagingBuf, &mr);
        
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx.gpu, &mp);
        
        uint32_t memType = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                memType = i; break;
            }
        }
        
        VkDeviceMemory stagingMem;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType;
        vkAllocateMemory(ctx.device, &ai, nullptr, &stagingMem);
        vkBindBufferMemory(ctx.device, stagingBuf, stagingMem, 0);
        
        // Map and copy
        void* mapped;
        vkMapMemory(ctx.device, stagingMem, 0, size, 0, &mapped);
        std::memcpy(mapped, data, (size_t)size);
        vkUnmapMemory(ctx.device, stagingMem);
        
        // Copy to device buffer
        VkCommandBuffer cmd = ctx.cmd();
        VkBufferCopy cc{};
        cc.srcOffset = 0; cc.dstOffset = 0; cc.size = size;
        vkCmdCopyBuffer(cmd, stagingBuf, buf, 1, &cc);
        ctx.submit(cmd);
        
        // Cleanup staging
        vkDestroyBuffer(ctx.device, stagingBuf, nullptr);
        vkFreeMemory(ctx.device, stagingMem, nullptr);
    }
    
    void download(VkCtx& ctx, void* data, VkDeviceSize size) {
        // Create staging buffer
        VkBuffer stagingBuf;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(ctx.device, &bi, nullptr, &stagingBuf);
        
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.device, stagingBuf, &mr);
        
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx.gpu, &mp);
        
        uint32_t memType = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                memType = i; break;
            }
        }
        
        VkDeviceMemory stagingMem;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType;
        vkAllocateMemory(ctx.device, &ai, nullptr, &stagingMem);
        vkBindBufferMemory(ctx.device, stagingBuf, stagingMem, 0);
        
        // Copy to staging
        VkCommandBuffer cmd = ctx.cmd();
        VkBufferCopy cc{};
        cc.srcOffset = 0; cc.dstOffset = 0; cc.size = size;
        vkCmdCopyBuffer(cmd, buf, stagingBuf, 1, &cc);
        ctx.submit(cmd);
        
        // Map and read
        void* mapped;
        vkMapMemory(ctx.device, stagingMem, 0, size, 0, &mapped);
        std::memcpy(data, mapped, (size_t)size);
        vkUnmapMemory(ctx.device, stagingMem);
        
        // Cleanup staging
        vkDestroyBuffer(ctx.device, stagingBuf, nullptr);
        vkFreeMemory(ctx.device, stagingMem, nullptr);
    }
};

// ============================================================================
// CSR Matrix
// ============================================================================
struct CsrMatrix {
    int nCells = 0;
    int nNonZeros = 0;
    std::vector<int> rowPtr;
    std::vector<int> colIdx;
    std::vector<float> values;
    std::vector<float> diag;
};

// Build Laplacian CSR for 3D grid
CsrMatrix buildLaplacianCsr(int nx, int ny, int nz) {
    int nCells = nx * ny * nz;
    auto cid = [&](int i, int j, int k) { return i + j*nx + k*nx*ny; };
    
    CsrMatrix m;
    m.nCells = nCells;
    
    // Count non-zeros per cell
    std::vector<int> nnz(nCells, 0);
    for (int k=0; k<nz; k++) {
        for (int j=0; j<ny; j++) {
            for (int i=0; i<nx; i++) {
                int c = cid(i,j,k);
                if (i > 0) nnz[c]++;      // X-
                if (i < nx-1) nnz[c]++;  // X+
                if (j > 0) nnz[c]++;      // Y-
                if (j < ny-1) nnz[c]++;  // Y+
                if (k > 0) nnz[c]++;      // Z-
                if (k < nz-1) nnz[c]++;  // Z+
            }
        }
    }
    
    // Build CSR
    m.rowPtr.resize(nCells+1);
    m.rowPtr[0] = 0;
    for (int c=0; c<nCells; c++) {
        m.rowPtr[c+1] = m.rowPtr[c] + nnz[c];
    }
    m.nNonZeros = m.rowPtr[nCells];
    m.colIdx.resize(m.nNonZeros);
    m.values.resize(m.nNonZeros, -1.0f);  // Laplacian off-diagonal = -1
    m.diag.resize(nCells);
    
    std::vector<int> pos(nCells, 0);
    for (int c=0; c<nCells; c++) pos[c] = m.rowPtr[c];
    
    for (int k=0; k<nz; k++) {
        for (int j=0; j<ny; j++) {
            for (int i=0; i<nx; i++) {
                int c = cid(i,j,k);
                if (i > 0) { m.colIdx[pos[c]] = cid(i-1,j,k); pos[c]++; }
                if (i < nx-1) { m.colIdx[pos[c]] = cid(i+1,j,k); pos[c]++; }
                if (j > 0) { m.colIdx[pos[c]] = cid(i,j-1,k); pos[c]++; }
                if (j < ny-1) { m.colIdx[pos[c]] = cid(i,j+1,k); pos[c]++; }
                if (k > 0) { m.colIdx[pos[c]] = cid(i,j,k-1); pos[c]++; }
                if (k < nz-1) { m.colIdx[pos[c]] = cid(i,j,k+1); pos[c]++; }
            }
        }
    }
    
    // Diagonal = degree of each cell
    for (int c=0; c<nCells; c++) {
        m.diag[c] = (float)nnz[c];
    }
    
    return m;
}

// CPU SpMV (reference)
void cpuSpmv(const CsrMatrix& m, const float* x, float* y) {
    for (int i=0; i<m.nCells; i++) {
        float sum = m.diag[i] * x[i];
        for (int j=m.rowPtr[i]; j<m.rowPtr[i+1]; j++) {
            sum += m.values[j] * x[m.colIdx[j]];
        }
        y[i] = sum;
    }
}

int main() {
    const int nx=32, ny=32, nz=32;
    std::cout << "Building Laplacian CSR for " << nx << "x" << ny << "x" << nz << "...\n";
    
    CsrMatrix csr = buildLaplacianCsr(nx, ny, nz);
    std::cout << "Cells: " << csr.nCells << " Non-zeros: " << csr.nNonZeros << "\n";
    
    // Random test vector
    std::mt19937 rng(42);
    std::vector<float> x(csr.nCells), y_cpu(csr.nCells), y_gpu(csr.nCells);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1,1)(rng);
    
    // CPU SpMV
    cpuSpmv(csr, x.data(), y_cpu.data());
    std::cout << "CPU result[0] = " << y_cpu[0] << "\n";
    
    // Vulkan init
    VkCtx ctx;
    ctx.init();
    std::cout << "Vulkan init OK\n";
    
    // Load CSR shader
    std::ifstream spv("spmv_csr.spv", std::ios::binary);
    if (!spv) { std::cerr << "spmv_csr.spv not found\n"; return 1; }
    std::vector<char> code((std::istreambuf_iterator<char>(spv)), {});
    spv.close();
    
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = code.size();
    smi.pCode = (uint32_t*)code.data();
    VkShaderModule mod;
    vkCreateShaderModule(ctx.device, &smi, nullptr, &mod);
    
    // Descriptor set layout (6 bindings: rowPtr, colIdx, values, psi, diag, Apsi)
    VkDescriptorSetLayoutBinding bindings[6]{};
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
    vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &dsl);
    
    // Pipeline layout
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
    std::cout << "Pipeline created\n";
    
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
    vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dp);
    
    // Allocate descriptor set
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    vkAllocateDescriptorSets(ctx.device, &dsai, &ds);
    
    // Create GPU buffers
    GpuBuffer bRowPtr, bColIdx, bValues, bPsi, bDiag, bApsi;
    
    VkDeviceSize rowPtrSize = (csr.nCells+1) * sizeof(int);
    VkDeviceSize colIdxSize = csr.nNonZeros * sizeof(int);
    VkDeviceSize valSize = csr.nNonZeros * sizeof(float);
    VkDeviceSize vecSize = csr.nCells * sizeof(float);
    
    bRowPtr.create(ctx, rowPtrSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bColIdx.create(ctx, colIdxSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bValues.create(ctx, valSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bPsi.create(ctx, vecSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bDiag.create(ctx, vecSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bApsi.create(ctx, vecSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    
    // Upload data
    bRowPtr.upload(ctx, csr.rowPtr.data(), rowPtrSize);
    bColIdx.upload(ctx, csr.colIdx.data(), colIdxSize);
    bValues.upload(ctx, csr.values.data(), valSize);
    bPsi.upload(ctx, x.data(), vecSize);
    bDiag.upload(ctx, csr.diag.data(), vecSize);
    
    // Clear Apsi
    std::cout << "Clearing Apsi...\n";
    // (skipped for brevity - use staging buffer to clear)
    
    // Write descriptor set
    VkDescriptorBufferInfo dbi[6]{};
    dbi[0].buffer = bRowPtr.buf; dbi[0].range = VK_WHOLE_SIZE;
    dbi[1].buffer = bColIdx.buf; dbi[1].range = VK_WHOLE_SIZE;
    dbi[2].buffer = bValues.buf; dbi[2].range = VK_WHOLE_SIZE;
    dbi[3].buffer = bPsi.buf; dbi[3].range = VK_WHOLE_SIZE;
    dbi[4].buffer = bDiag.buf; dbi[4].range = VK_WHOLE_SIZE;
    dbi[5].buffer = bApsi.buf; dbi[5].range = VK_WHOLE_SIZE;
    
    VkWriteDescriptorSet writes[6]{};
    for (int i=0; i<6; i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(ctx.device, 6, writes, 0, nullptr);
    
    // Dispatch: one thread per cell
    int dispatchSize = (csr.nCells + 255) / 256;
    std::cout << "Dispatching " << dispatchSize << " workgroups for " << csr.nCells << " cells...\n";
    
    VkCommandBuffer cmd = ctx.cmd();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    int pushCells = csr.nCells;
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &pushCells);
    vkCmdDispatch(cmd, dispatchSize, 1, 1);
    
    ctx.submit(cmd);
    std::cout << "Dispatch complete\n";
    
    // Read back
    bApsi.download(ctx, y_gpu.data(), vecSize);
    std::cout << "GPU result[0] = " << y_gpu[0] << "\n";
    
    // Verify
    int diff = 0;
    float maxErr = 0;
    for (int i=0; i<csr.nCells; i++) {
        float e = std::abs(y_cpu[i] - y_gpu[i]);
        if (e > 1e-4f) diff++;
        maxErr = std::max(maxErr, e);
    }
    std::cout << "Diff: " << diff << "/" << csr.nCells << " MaxErr: " << maxErr << "\n";
    std::cout << (diff == 0 ? "[PASS]\n" : "[FAIL]\n");
    
    return 0;
}
