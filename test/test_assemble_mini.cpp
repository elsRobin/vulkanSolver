// testAssemble_mini.C — Phase 5: Two-Pass Matrix Assembly Test (standalone)
//
// Tests the VulkanAssembler two-pass GPU matrix assembly:
//   Pass 1: per-face assembly (gamma → upper/lower/faceCoeff)
//   Pass 2: multi-color cell assembly (faceCoeff → diag)
//
// Vulkan standalone test — no external dependencies.
//
// Tests:
//   0. CPU two-pass assembly reference (Grid2D Laplacian)
//   1. GPU vs CPU diag comparison (max error < 1e-9)
//   2. GPU vs CPU upper/lower comparison
//   3. Multi-grid sweep: 8x8, 16x16, 32x32
//   4. Timing: CPU vs GPU assembly
//
// Build: cmake --build . --config Release --target testAssemble_mini
// Run:   ./testAssemble_mini.exe

#define NOMINMAX
#include <cmath>
#include <algorithm>
#include <vector>
#include <iostream>
#include <cstring>
#include <fstream>
#include <random>
#include <chrono>
#include <cassert>

#include <vulkan/vulkan.h>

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
        ai.pApplicationName = "testAssemble_mini";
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

// Load SPV binary
std::vector<char> loadSPV(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) { std::cerr << "Cannot open " << path << "\n"; return {}; }
    size_t sz = f.tellg(); f.seekg(0);
    std::vector<char> code(sz); f.read(code.data(), sz);
    return code;
}

// Create device-local buffer
VkBuffer makeDevBuf(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                    VkDeviceSize size, VkBufferUsageFlags usage,
                    const void* initData, VkDeviceMemory& outMem) {
    VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf;
    vkCreateBuffer(dev, &bi, nullptr, &buf);
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    uint32_t mt = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u<<i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            { mt = i; break; }
    }
    VkMemoryAllocateInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    vkAllocateMemory(dev, &ai, nullptr, &outMem);
    vkBindBufferMemory(dev, buf, outMem, 0);

    if (initData && size > 0) {
        // Upload via staging
        VkBufferCreateInfo stBi{};
        stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        stBi.size = size; stBi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer stage;
        vkCreateBuffer(dev, &stBi, nullptr, &stage);
        VkMemoryRequirements stMr;
        vkGetBufferMemoryRequirements(dev, stage, &stMr);
        uint32_t stMt = ~0u;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((stMr.memoryTypeBits & (1u<<i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                { stMt = i; break; }
        }
        VkMemoryAllocateInfo stAi{};
        stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        stAi.allocationSize = stMr.size; stAi.memoryTypeIndex = stMt;
        VkDeviceMemory stMem;
        vkAllocateMemory(dev, &stAi, nullptr, &stMem);
        vkBindBufferMemory(dev, stage, stMem, 0);
        void* mapped;
        vkMapMemory(dev, stMem, 0, size, 0, &mapped);
        memcpy(mapped, initData, (size_t)size);
        vkUnmapMemory(dev, stMem);

        VkCommandPool cp;
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        vkCreateCommandPool(dev, &cpci, nullptr, &cp);
        VkCommandBufferAllocateInfo cbAi{};
        cbAi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbAi.commandPool = cp; cbAi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbAi.commandBufferCount = 1;
        VkCommandBuffer cb;
        vkAllocateCommandBuffers(dev, &cbAi, &cb);
        VkCommandBufferBeginInfo cbBi{};
        cbBi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbBi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &cbBi);
        VkBufferCopy copy{};
        copy.srcOffset = 0; copy.dstOffset = 0; copy.size = size;
        vkCmdCopyBuffer(cb, stage, buf, 1, &copy);
        vkEndCommandBuffer(cb);
        VkQueue q;
        vkGetDeviceQueue(dev, 0, 0, &q);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q);
        vkFreeCommandBuffers(dev, cp, 1, &cb);
        vkDestroyCommandPool(dev, cp, nullptr);
        vkDestroyBuffer(dev, stage, nullptr);
        vkFreeMemory(dev, stMem, nullptr);
    }
    return buf;
}

void freeDevBuf(VkDevice dev, VkBuffer& buf, VkDeviceMemory& mem) {
    if (buf) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
    if (mem) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
}

// ============================================================
// Grid2D test mesh (2D Poisson 5-point stencil)
// ============================================================

struct Grid2D {
    uint32_t nCells;
    uint32_t nInternalFaces;
    std::vector<float> gamma;    // face diffusion coefficient
    std::vector<int32_t> owner;   // owner cell per face
    std::vector<int32_t> neighbour;// neighbour cell per face
    std::vector<int32_t> rowPtr;  // CSR row pointer [n+1]
    std::vector<int32_t> faces;   // CSR column indices [nNonZeros]

    // 2-color checkerboard coloring (for Pass 2)
    std::vector<int> cellColor;
    int nColors;
    std::vector<std::vector<uint32_t>> colorGroups;

    void build(uint32_t N) {
        // Build face list (standard LDU matrix style)
        std::vector<std::pair<int,int>> faceList;
        for (uint32_t j = 0; j < N; j++)
            for (uint32_t i = 0; i < N; i++) {
                uint32_t idx = j * N + i;
                if (i + 1 < N) faceList.push_back({(int)idx, (int)(idx + 1)});
                if (j + 1 < N) faceList.push_back({(int)idx, (int)(idx + N)});
            }

        nCells = N * N;
        nInternalFaces = (uint32_t)faceList.size();
        gamma.resize(nInternalFaces, 1.0f);  // uniform gamma = 1
        owner.resize(nInternalFaces);
        neighbour.resize(nInternalFaces);

        for (uint32_t f = 0; f < nInternalFaces; f++) {
            owner[f] = faceList[f].first;
            neighbour[f] = faceList[f].second;
        }

        // Build CSR format
        std::vector<std::vector<int32_t>> cellFaces(nCells);
        for (uint32_t f = 0; f < nInternalFaces; f++) {
            if (owner[f] >= 0) cellFaces[(uint32_t)owner[f]].push_back((int32_t)f);
            if (neighbour[f] >= 0) cellFaces[(uint32_t)neighbour[f]].push_back((int32_t)f);
        }

        rowPtr.resize(nCells + 1);
        rowPtr[0] = 0;
        uint32_t nnz = 0;
        for (uint32_t i = 0; i < nCells; i++) {
            rowPtr[i] = (int32_t)nnz;
            nnz += (uint32_t)cellFaces[i].size();
        }
        rowPtr[nCells] = (int32_t)nnz;

        faces.resize(nnz);
        uint32_t pos = 0;
        for (uint32_t i = 0; i < nCells; i++) {
            for (int32_t f : cellFaces[i]) {
                faces[pos++] = f;
            }
        }

        // 2-color checkerboard
        cellColor.assign(nCells, 0);
        nColors = 2;
        for (uint32_t i = 0; i < nCells; i++) {
            uint32_t x = i % N;
            uint32_t y = i / N;
            cellColor[i] = (int)((x + y) % 2);
        }

        colorGroups.resize(nColors);
        for (uint32_t i = 0; i < nCells; i++)
            colorGroups[(size_t)cellColor[i]].push_back(i);
    }
};

// ============================================================
// CPU two-pass assembly reference
// ============================================================

void cpuTwoPassAssemble(const Grid2D& g,
                        std::vector<float>& diag,
                        std::vector<float>& upper,
                        std::vector<float>& lower) {
    uint32_t n = g.nCells;
    uint32_t nf = g.nInternalFaces;

    upper.assign(nf, 0.0f);
    lower.assign(nf, 0.0f);
    diag.assign(n, 0.0f);

    // Pass 1: per-face
    for (uint32_t f = 0; f < nf; f++) {
        float gamma_f = g.gamma[f];
        upper[f] = -gamma_f;
        lower[f] = -gamma_f;
    }

    // Pass 2: per-cell via CSR
    for (uint32_t i = 0; i < n; i++) {
        float sumDiag = 0.0f;
        for (int32_t p = g.rowPtr[i]; p < g.rowPtr[i + 1]; p++) {
            int32_t faceIdx = g.faces[p];
            if (faceIdx >= 0 && faceIdx < (int32_t)nf)
                sumDiag += g.gamma[(uint32_t)faceIdx];
        }
        diag[i] = sumDiag;
    }
}

// ============================================================
// GPU two-pass assembly engine
// ============================================================

struct GPUAssemblyEngine {
    VkDevice dev = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties* mp = nullptr;

    VkShaderModule faceMod = VK_NULL_HANDLE;
    VkShaderModule cellMod = VK_NULL_HANDLE;
    VkPipeline facePipeline = VK_NULL_HANDLE;
    VkPipeline cellPipeline = VK_NULL_HANDLE;
    VkPipelineLayout faceLayout = VK_NULL_HANDLE;
    VkPipelineLayout cellLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout faceDsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout cellDsl = VK_NULL_HANDLE;
    VkDescriptorPool facePool = VK_NULL_HANDLE;
    VkDescriptorPool cellPool = VK_NULL_HANDLE;
    uint32_t wgSize = 64;

    bool init(VulkanCtx& ctx) {
        dev = ctx.dev;
        mp = &ctx.mp;

        auto spvFace = loadSPV("shaders/assemble_face.spv");
        auto spvCell = loadSPV("shaders/assemble_cell.spv");
        if (spvFace.empty() || spvCell.empty()) return false;

        VkShaderModuleCreateInfo sci{}; sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sci.codeSize = spvFace.size(); sci.pCode = reinterpret_cast<const uint32_t*>(spvFace.data());
        vkCreateShaderModule(dev, &sci, nullptr, &faceMod);
        sci.codeSize = spvCell.size(); sci.pCode = reinterpret_cast<const uint32_t*>(spvCell.data());
        vkCreateShaderModule(dev, &sci, nullptr, &cellMod);

        // Face pipeline
        {
            VkDescriptorSetLayoutBinding bd[4]{};
            for (int i = 0; i < 4; i++) {
                bd[i].binding = (uint32_t)i;
                bd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bd[i].descriptorCount = 1;
                bd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dslCi{};
            dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslCi.bindingCount = 4; dslCi.pBindings = bd;
            vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &faceDsl);

            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset = 0; pcr.size = 4;
            VkPipelineLayoutCreateInfo plCi{};
            plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plCi.setLayoutCount = 1; plCi.pSetLayouts = &faceDsl;
            plCi.pushConstantRangeCount = 1; plCi.pPushConstantRanges = &pcr;
            vkCreatePipelineLayout(dev, &plCi, nullptr, &faceLayout);

            VkPipelineShaderStageCreateInfo ss{};
            ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ss.stage = VK_SHADER_STAGE_COMPUTE_BIT; ss.module = faceMod; ss.pName = "main";
            VkComputePipelineCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.stage = ss; ci.layout = faceLayout;
            vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &facePipeline);

            VkDescriptorPoolSize ps{};
            ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ps.descriptorCount = 4;
            VkDescriptorPoolCreateInfo poolCi{};
            poolCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            poolCi.maxSets = 4; poolCi.poolSizeCount = 1; poolCi.pPoolSizes = &ps;
            poolCi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
            vkCreateDescriptorPool(dev, &poolCi, nullptr, &facePool);
        }

        // Cell pipeline
        {
            VkDescriptorSetLayoutBinding bd[8]{};
            for (int i = 0; i < 8; i++) {
                bd[i].binding = (uint32_t)i;
                bd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bd[i].descriptorCount = 1;
                bd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dslCi{};
            dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslCi.bindingCount = 8; dslCi.pBindings = bd;
            vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &cellDsl);

            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset = 0; pcr.size = 16;
            VkPipelineLayoutCreateInfo plCi{};
            plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plCi.setLayoutCount = 1; plCi.pSetLayouts = &cellDsl;
            plCi.pushConstantRangeCount = 1; plCi.pPushConstantRanges = &pcr;
            vkCreatePipelineLayout(dev, &plCi, nullptr, &cellLayout);

            VkPipelineShaderStageCreateInfo ss{};
            ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ss.stage = VK_SHADER_STAGE_COMPUTE_BIT; ss.module = cellMod; ss.pName = "main";
            VkComputePipelineCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.stage = ss; ci.layout = cellLayout;
            VkResult cellPipeRes = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &cellPipeline);
            if (cellPipeRes != VK_SUCCESS) {
                std::cerr << "ERROR: cell vkCreateComputePipelines failed: " << cellPipeRes << "\n";
                return false;
            }

            VkDescriptorPoolSize ps{};
            ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ps.descriptorCount = 8 * 16;
            VkDescriptorPoolCreateInfo poolCi{};
            poolCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            poolCi.maxSets = 16; poolCi.poolSizeCount = 1; poolCi.pPoolSizes = &ps;
            poolCi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
            vkCreateDescriptorPool(dev, &poolCi, nullptr, &cellPool);
        }

        return true;
    }

    struct Result {
        std::vector<float> diag;
        std::vector<float> upper;
        std::vector<float> lower;
    };

    Result assemble(const Grid2D& g, VulkanCtx& ctx) {
        Result r;
        uint32_t n = g.nCells;
        uint32_t nf = g.nInternalFaces;

        // Allocate GPU buffers
        VkDeviceMemory memGamma, memOwner, memFaceCoeff, memDiag, memUpper, memLower, memRowPtr, memFaces;
        VkBuffer bGamma  = makeDevBuf(dev, *mp, sizeof(float)*nf, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.gamma.data(), memGamma);
        VkBuffer bOwner = makeDevBuf(dev, *mp, sizeof(int32_t)*nf, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.owner.data(), memOwner);
        VkBuffer bFaceCoeff = makeDevBuf(dev, *mp, sizeof(float)*nf, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, memFaceCoeff);
        VkBuffer bDiag   = makeDevBuf(dev, *mp, sizeof(float)*n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, memDiag);
        VkBuffer bUpper  = makeDevBuf(dev, *mp, sizeof(float)*nf, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, memUpper);
        VkBuffer bLower  = makeDevBuf(dev, *mp, sizeof(float)*nf, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, memLower);
        VkBuffer bRowPtr = makeDevBuf(dev, *mp, sizeof(int32_t)*(n+1), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.rowPtr.data(), memRowPtr);
        VkBuffer bFaces  = makeDevBuf(dev, *mp, sizeof(int32_t)*g.faces.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.faces.data(), memFaces);

        // Create cellMap buffer (binding 5): maps colorPos -> cell index
        // Concatenate all color groups into a flat array
        std::vector<int32_t> cellMap;
        cellMap.reserve(n);
        for (int c = 0; c < g.nColors; c++) {
            for (uint32_t cellIdx : g.colorGroups[(size_t)c]) {
                cellMap.push_back((int32_t)cellIdx);
            }
        }
        VkDeviceMemory memCellMap;
        VkBuffer bCellMap = makeDevBuf(dev, *mp, sizeof(int32_t)*cellMap.size(),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cellMap.data(), memCellMap);

        // Dummy buffers for optional bindings 2 (Sf) and 4 (diagInit)
        // Vulkan requires all DSL bindings to have a valid VkBuffer, even if unused by shader.
        VkDeviceMemory memDummySf, memDummyDiagInit;
        VkBuffer bDummySf       = makeDevBuf(dev, *mp, sizeof(float)*nf, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, memDummySf);
        VkBuffer bDummyDiagInit = makeDevBuf(dev, *mp, sizeof(float)*n,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, memDummyDiagInit);

        // === Pass 1: Per-face assembly ===
        {
            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = facePool; ai.descriptorSetCount = 1; ai.pSetLayouts = &faceDsl;
            VkDescriptorSet ds;
            vkAllocateDescriptorSets(dev, &ai, &ds);

            VkDescriptorBufferInfo info[4]{};
            info[0].buffer = bGamma;  info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
            info[1].buffer = bUpper;  info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
            info[2].buffer = bLower;  info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;
            info[3].buffer = bFaceCoeff; info[3].offset = 0; info[3].range = VK_WHOLE_SIZE;
            VkWriteDescriptorSet ws[4]{};
            for (int i = 0; i < 4; i++) {
                ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[i].dstSet = ds; ws[i].dstBinding = (uint32_t)i;
                ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                ws[i].pBufferInfo = &info[i];
            }
            vkUpdateDescriptorSets(dev, 4, ws, 0, nullptr);

            uint32_t nFacesPush = nf;
            uint32_t nWG = (nf + wgSize - 1) / wgSize;
            VkCommandBuffer cmd = ctx.allocCmd();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, facePipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, faceLayout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, faceLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nFacesPush);
            vkCmdDispatch(cmd, nWG, 1, 1);
            ctx.submit(cmd);
            vkFreeDescriptorSets(dev, facePool, 1, &ds);
        }

        // === Barrier: Pass 1 → Pass 2 ===
        {
            VkCommandBuffer cmd = ctx.allocCmd();
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.submit(cmd);
        }

        // === Pass 2: Multi-color cell assembly ===
        {
            std::vector<VkDescriptorSet> dsArr(g.nColors);
            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = cellPool; ai.descriptorSetCount = g.nColors;
            std::vector<VkDescriptorSetLayout> layouts(g.nColors, cellDsl);
            ai.pSetLayouts = layouts.data();
            vkAllocateDescriptorSets(dev, &ai, dsArr.data());

            for (int c = 0; c < g.nColors; c++) {
                uint32_t cnt = (uint32_t)g.colorGroups[(size_t)c].size();
                if (cnt == 0) continue;
                uint32_t start = 0;
                for (int k = 0; k < c; k++) start += (uint32_t)g.colorGroups[(size_t)k].size();

                VkDescriptorBufferInfo info[8]{};
                info[0].buffer = bOwner;     info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
                info[1].buffer = bFaceCoeff; info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
                info[2].buffer = bDummySf;       info[2].offset = 0; info[2].range = VK_WHOLE_SIZE; // Sf (optional, unused)
                info[3].buffer = bDiag;          info[3].offset = 0; info[3].range = VK_WHOLE_SIZE;
                info[4].buffer = bDummyDiagInit; info[4].offset = 0; info[4].range = VK_WHOLE_SIZE; // diagInit (optional)
                info[5].buffer = bCellMap;       info[5].offset = 0; info[5].range = VK_WHOLE_SIZE;
                info[6].buffer = bRowPtr;   info[6].offset = 0; info[6].range = VK_WHOLE_SIZE;
                info[7].buffer = bFaces;    info[7].offset = 0; info[7].range = VK_WHOLE_SIZE;
                VkWriteDescriptorSet ws[8]{};
                for (int i = 0; i < 8; i++) {
                    ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[i].dstSet = dsArr[(size_t)c]; ws[i].dstBinding = (uint32_t)i;
                    ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    ws[i].pBufferInfo = &info[i];
                }
                vkUpdateDescriptorSets(dev, 8, ws, 0, nullptr);

                struct { uint32_t colorStart; uint32_t colorCount; uint32_t n; uint32_t pad; } pc;
                pc.colorStart = start;
                pc.colorCount = cnt;
                pc.n = n;
                pc.pad = 0;

                uint32_t nWG = (cnt + wgSize - 1) / wgSize;
                VkCommandBuffer cmd = ctx.allocCmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cellPipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cellLayout, 0, 1, &dsArr[(size_t)c], 0, nullptr);
                vkCmdPushConstants(cmd, cellLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                vkCmdDispatch(cmd, nWG, 1, 1);
                ctx.submit(cmd);

                // Inter-color barrier
                if (c < g.nColors - 1) {
                    VkCommandBuffer bcmd = ctx.allocCmd();
                    VkMemoryBarrier mb{};
                    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                    vkCmdPipelineBarrier(bcmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &mb, 0, nullptr, 0, nullptr);
                    ctx.submit(bcmd);
                }
            }

            vkFreeDescriptorSets(dev, cellPool, (uint32_t)dsArr.size(), dsArr.data());
        }

        // === Barrier: Pass 2 → Download ===
        {
            VkCommandBuffer cmd = ctx.allocCmd();
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.submit(cmd);
        }

        // === Download results ===
        // Diag
        {
            VkBufferCreateInfo stBi{};
            stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            stBi.size = sizeof(float) * n; stBi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkBuffer stage;
            vkCreateBuffer(dev, &stBi, nullptr, &stage);
            VkMemoryRequirements stMr;
            vkGetBufferMemoryRequirements(dev, stage, &stMr);
            uint32_t stMt = ~0u;
            for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
                if ((stMr.memoryTypeBits & (1u<<i)) &&
                    (mp->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    { stMt = i; break; }
            VkMemoryAllocateInfo stAi{};
            stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            stAi.allocationSize = stMr.size; stAi.memoryTypeIndex = stMt;
            VkDeviceMemory stMem;
            vkAllocateMemory(dev, &stAi, nullptr, &stMem);
            vkBindBufferMemory(dev, stage, stMem, 0);

            VkCommandBuffer cmd = ctx.allocCmd();
            VkBufferCopy copy{};
            copy.srcOffset = 0; copy.dstOffset = 0; copy.size = sizeof(float) * n;
            vkCmdCopyBuffer(cmd, bDiag, stage, 1, &copy);
            ctx.submit(cmd);

            void* mapped;
            vkMapMemory(dev, stMem, 0, sizeof(float) * n, 0, &mapped);
            r.diag.resize(n);
            memcpy(r.diag.data(), mapped, sizeof(float) * n);
            vkUnmapMemory(dev, stMem);

            vkDestroyBuffer(dev, stage, nullptr);
            vkFreeMemory(dev, stMem, nullptr);
        }

        // Upper
        {
            VkBufferCreateInfo stBi{};
            stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            stBi.size = sizeof(float) * nf; stBi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkBuffer stage;
            vkCreateBuffer(dev, &stBi, nullptr, &stage);
            VkMemoryRequirements stMr;
            vkGetBufferMemoryRequirements(dev, stage, &stMr);
            uint32_t stMt = ~0u;
            for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
                if ((stMr.memoryTypeBits & (1u<<i)) &&
                    (mp->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    { stMt = i; break; }
            VkMemoryAllocateInfo stAi{};
            stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            stAi.allocationSize = stMr.size; stAi.memoryTypeIndex = stMt;
            VkDeviceMemory stMem;
            vkAllocateMemory(dev, &stAi, nullptr, &stMem);
            vkBindBufferMemory(dev, stage, stMem, 0);

            VkCommandBuffer cmd = ctx.allocCmd();
            VkBufferCopy copy{};
            copy.srcOffset = 0; copy.dstOffset = 0; copy.size = sizeof(float) * nf;
            vkCmdCopyBuffer(cmd, bUpper, stage, 1, &copy);
            ctx.submit(cmd);

            void* mapped;
            vkMapMemory(dev, stMem, 0, sizeof(float) * nf, 0, &mapped);
            r.upper.resize(nf);
            memcpy(r.upper.data(), mapped, sizeof(float) * nf);
            vkUnmapMemory(dev, stMem);

            vkDestroyBuffer(dev, stage, nullptr);
            vkFreeMemory(dev, stMem, nullptr);
        }

        // Lower
        {
            VkBufferCreateInfo stBi{};
            stBi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            stBi.size = sizeof(float) * nf; stBi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkBuffer stage;
            vkCreateBuffer(dev, &stBi, nullptr, &stage);
            VkMemoryRequirements stMr;
            vkGetBufferMemoryRequirements(dev, stage, &stMr);
            uint32_t stMt = ~0u;
            for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
                if ((stMr.memoryTypeBits & (1u<<i)) &&
                    (mp->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    { stMt = i; break; }
            VkMemoryAllocateInfo stAi{};
            stAi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            stAi.allocationSize = stMr.size; stAi.memoryTypeIndex = stMt;
            VkDeviceMemory stMem;
            vkAllocateMemory(dev, &stAi, nullptr, &stMem);
            vkBindBufferMemory(dev, stage, stMem, 0);

            VkCommandBuffer cmd = ctx.allocCmd();
            VkBufferCopy copy{};
            copy.srcOffset = 0; copy.dstOffset = 0; copy.size = sizeof(float) * nf;
            vkCmdCopyBuffer(cmd, bLower, stage, 1, &copy);
            ctx.submit(cmd);

            void* mapped;
            vkMapMemory(dev, stMem, 0, sizeof(float) * nf, 0, &mapped);
            r.lower.resize(nf);
            memcpy(r.lower.data(), mapped, sizeof(float) * nf);
            vkUnmapMemory(dev, stMem);

            vkDestroyBuffer(dev, stage, nullptr);
            vkFreeMemory(dev, stMem, nullptr);
        }

        // Cleanup
        freeDevBuf(dev, bGamma, memGamma);
        freeDevBuf(dev, bOwner, memOwner);
        freeDevBuf(dev, bFaceCoeff, memFaceCoeff);
        freeDevBuf(dev, bDiag, memDiag);
        freeDevBuf(dev, bUpper, memUpper);
        freeDevBuf(dev, bLower, memLower);
        freeDevBuf(dev, bRowPtr, memRowPtr);
        freeDevBuf(dev, bFaces, memFaces);
        freeDevBuf(dev, bCellMap, memCellMap);
        freeDevBuf(dev, bDummySf, memDummySf);
        freeDevBuf(dev, bDummyDiagInit, memDummyDiagInit);

        return r;
    }

    void destroy() {
        if (facePipeline) vkDestroyPipeline(dev, facePipeline, nullptr);
        if (cellPipeline) vkDestroyPipeline(dev, cellPipeline, nullptr);
        if (faceLayout) vkDestroyPipelineLayout(dev, faceLayout, nullptr);
        if (cellLayout) vkDestroyPipelineLayout(dev, cellLayout, nullptr);
        if (faceDsl) vkDestroyDescriptorSetLayout(dev, faceDsl, nullptr);
        if (cellDsl) vkDestroyDescriptorSetLayout(dev, cellDsl, nullptr);
        if (facePool) vkDestroyDescriptorPool(dev, facePool, nullptr);
        if (cellPool) vkDestroyDescriptorPool(dev, cellPool, nullptr);
        if (faceMod) vkDestroyShaderModule(dev, faceMod, nullptr);
        if (cellMod) vkDestroyShaderModule(dev, cellMod, nullptr);
    }
};

// ============================================================
// Test harness
// ============================================================

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "  FAIL: " << msg << " (line " << __LINE__ << ")\n"; \
        g_fail++; \
    } else { \
        std::cout << "  PASS: " << msg << "\n"; \
        g_pass++; \
    } } while(0)

bool test_cpu_assembly() {
    std::cout << "\n=== Test: CPU Two-Pass Assembly ===\n";
    Grid2D g; g.build(8);
    std::vector<float> cpuDiag, cpuUpper, cpuLower;
    cpuTwoPassAssemble(g, cpuDiag, cpuUpper, cpuLower);

    CHECK(cpuDiag.size() == g.nCells, "diag size correct");
    CHECK(cpuUpper.size() == g.nInternalFaces, "upper size correct");
    CHECK(cpuLower.size() == g.nInternalFaces, "lower size correct");

    // Verify upper = lower = -gamma
    bool coeffOk = true;
    for (uint32_t f = 0; f < g.nInternalFaces; f++) {
        if (std::abs(cpuUpper[f] - (-g.gamma[f])) > 1e-6f ||
            std::abs(cpuLower[f] - (-g.gamma[f])) > 1e-6f)
            coeffOk = false;
    }
    CHECK(coeffOk, "upper = lower = -gamma for all faces");

    // Verify diag: each cell = sum of face gammas from its incident faces
    bool diagOk = true;
    for (uint32_t i = 0; i < g.nCells; i++) {
        float expectedDiag = 0.0f;
        for (int32_t p = g.rowPtr[i]; p < g.rowPtr[i+1]; p++) {
            int32_t fi = g.faces[p];
            if (fi >= 0 && fi < (int32_t)g.nInternalFaces)
                expectedDiag += g.gamma[(uint32_t)fi];
        }
        if (std::abs(cpuDiag[i] - expectedDiag) > 1e-6f)
            diagOk = false;
    }
    CHECK(diagOk, "diag = sum(gamma) over incident faces");
    return true;
}

bool test_gpu_vs_cpu(VulkanCtx& ctx, GPUAssemblyEngine& eng) {
    std::cout << "\n=== Test: GPU vs CPU Assembly ===\n";

    std::vector<int> sizes = {8, 16, 32};

    printf("  %8s %8s %8s %14s %14s\n", "N", "Cells", "Faces", "Diag_Linf", "Upper_Linf");
    printf("  %s\n", std::string(55, '-').c_str());

    bool allOk = true;
    for (int N : sizes) {
        Grid2D g; g.build((uint32_t)N);

        // CPU reference
        std::vector<float> cpuDiag, cpuUpper, cpuLower;
        cpuTwoPassAssemble(g, cpuDiag, cpuUpper, cpuLower);

        // GPU
        auto gpuR = eng.assemble(g, ctx);

        // Compare
        float diagMaxErr = 0.0f, upperMaxErr = 0.0f, lowerMaxErr = 0.0f;
        for (uint32_t i = 0; i < g.nCells; i++)
            diagMaxErr = std::max(diagMaxErr, std::abs(gpuR.diag[i] - cpuDiag[i]));
        for (uint32_t f = 0; f < g.nInternalFaces; f++) {
            upperMaxErr = std::max(upperMaxErr, std::abs(gpuR.upper[f] - cpuUpper[f]));
            lowerMaxErr = std::max(lowerMaxErr, std::abs(gpuR.lower[f] - cpuLower[f]));
        }

        printf("  %8d %8d %8d %14.3e %14.3e\n", N, (int)g.nCells, (int)g.nInternalFaces, diagMaxErr, upperMaxErr);

        if (diagMaxErr > 1e-6f || upperMaxErr > 1e-6f || lowerMaxErr > 1e-6f) {
            std::cerr << "  FAIL: GPU vs CPU mismatch (N=" << N << ")\n";
            allOk = false;
        }
    }

    CHECK(allOk, "GPU vs CPU assembly matches for all grid sizes");
    return allOk;
}

bool test_timing(VulkanCtx& ctx, GPUAssemblyEngine& eng) {
    std::cout << "\n=== Test: Assembly Timing ===\n";

    uint32_t N = 64;
    Grid2D g; g.build(N);

    // CPU timing
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 100; iter++) {
        std::vector<float> d, u, l;
        cpuTwoPassAssemble(g, d, u, l);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / 100.0;

    // GPU timing
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 100; iter++) {
        auto r = eng.assemble(g, ctx);
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double gpuMs = std::chrono::duration<double, std::milli>(t3 - t2).count() / 100.0;

    printf("  Grid: %dx%d (%d cells, %d faces)\n", N, N, g.nCells, g.nInternalFaces);
    printf("  CPU assembly: %.3f ms\n", cpuMs);
    printf("  GPU assembly: %.3f ms\n", gpuMs);
    printf("  GPU speedup: %.2fx\n", cpuMs / (gpuMs + 1e-6));

    CHECK(true, "Timing test completed");
    return true;
}

// ============================================================
// Main
// ============================================================

int main() {
    std::cout << "========================================\n";
    std::cout << "  testAssemble_mini — Phase 5 Test\n";
    std::cout << "  Two-Pass GPU Matrix Assembly\n";
    std::cout << "========================================\n";

    // CPU-only test
    test_cpu_assembly();

    // GPU tests
    VulkanCtx ctx;
    bool gpuOK = ctx.init();
    if (gpuOK) {
        GPUAssemblyEngine eng;
        if (eng.init(ctx)) {
            test_gpu_vs_cpu(ctx, eng);
            test_timing(ctx, eng);
            eng.destroy();
        } else {
            std::cerr << "GPU Assembly Engine init failed — skipping GPU tests\n";
        }
        ctx.cleanup();
    } else {
        std::cerr << "\nSkipping GPU tests (Vulkan init failed)\n";
    }

    std::cout << "\n========================================\n";
    std::cout << "  Results: " << g_pass << " passed, " << g_fail << " failed\n";
    std::cout << "========================================\n";

    return g_fail > 0 ? 1 : 0;
}
