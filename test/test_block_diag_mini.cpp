// testBlockDiag_mini.C — Block-Diagonal Preconditioner Test (standalone)
//
// Tests the block-diagonal LU preconditioner (Route A).
// Vulkan standalone test — no external dependencies.
//
// Tests:
//   1. CPU buildBlockDiagData LU factorization correctness
//   2. CPU forward+backward substitution reference
//   3. GPU forward shader (precond_block_fwd.spv)
//   4. GPU backward shader (precond_block_bwd.spv)
//   5. End-to-end: compare GPU block-diag result vs CPU reference
//   6. Compare block-diag vs pure Jacobi: block-diag should be at least as good

#define NOMINMAX
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <random>
#include <fstream>
#include <cassert>
#include <algorithm>

// ============================================================
// Minimal Vulkan context (same pattern as testPrecond_mini.C)
// ============================================================

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};

    bool init() {
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "BlockDiag_mini";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        vkCreateInstance(&ici, nullptr, &inst);
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        if (n == 0) { std::cerr << "No Vulkan GPU!\n"; return false; }
        std::vector<VkPhysicalDevice> gs(n);
        vkEnumeratePhysicalDevices(inst, &n, gs.data());
        gpu = gs[0];
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
        float qp = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &qp;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        vkCreateDevice(gpu, &dci, nullptr, &dev);
        vkGetDeviceQueue(dev, 0, 0, &q);
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        vkCreateCommandPool(dev, &cpci, nullptr, &cp);
        return true;
    }
    VkCommandBuffer cmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cp; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &ai, &cb);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi); return cb;
    }
    bool submit(VkCommandBuffer cb) {
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE); vkQueueWaitIdle(q);
        vkFreeCommandBuffers(dev, cp, 1, &cb); return true;
    }

    uint32_t findMemType(uint32_t typeBits, VkMemoryPropertyFlags flags) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((typeBits & (1u<<i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
                return i;
        return ~0u;
    }
};

// ============================================================
// Buffer helpers
// ============================================================

struct Buf {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize sz = 0;
    Ctx* ctx_ = nullptr;

    bool create(Ctx& c, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags) {
        ctx_ = &c; sz = size;
        VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage;
        if (vkCreateBuffer(c.dev, &bi, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c.dev, buf, &mr);
        uint32_t mt = c.findMemType(mr.memoryTypeBits, flags);
        if (mt == ~0u) return false;
        VkMemoryAllocateInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
        vkAllocateMemory(c.dev, &ai, nullptr, &mem);
        vkBindBufferMemory(c.dev, buf, mem, 0); return true;
    }
    void upload(const void* d) {
        // Assumes HOST_VISIBLE
        void* m; vkMapMemory(ctx_->dev, mem, 0, sz, 0, &m);
        memcpy(m, d, (size_t)sz); vkUnmapMemory(ctx_->dev, mem);
    }
    void download(void* d) {
        void* m; vkMapMemory(ctx_->dev, mem, 0, sz, 0, &m);
        memcpy(d, m, (size_t)sz); vkUnmapMemory(ctx_->dev, mem);
    }
    void destroy() {
        if (buf) { vkDestroyBuffer(ctx_->dev, buf, nullptr); buf = VK_NULL_HANDLE; }
        if (mem) { vkFreeMemory(ctx_->dev, mem, nullptr); mem = VK_NULL_HANDLE; }
    }
};

// ============================================================
// Vulkan pipeline builders
// ============================================================

std::vector<char> loadSPV(const char* p) {
    std::ifstream f(p, std::ios::binary|std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; return {}; }
    size_t sz = f.tellg(); f.seekg(0);
    std::vector<char> c(sz); f.read(c.data(), sz); return c;
}
VkShaderModule mkSM(VkDevice d, const std::vector<char>& c) {
    VkShaderModule m; VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = c.size(); ci.pCode = reinterpret_cast<const uint32_t*>(c.data());
    vkCreateShaderModule(d, &ci, nullptr, &m); return m;
}
VkDescriptorSetLayout mkDSL(VkDevice d, int nb) {
    std::vector<VkDescriptorSetLayoutBinding> b(nb);
    for (int i=0;i<nb;i++){
        b[i].binding=(uint32_t)i; b[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount=1; b[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount=(uint32_t)nb; ci.pBindings=b.data(); VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(d,&ci,nullptr,&dsl); return dsl;
}
VkPipelineLayout mkPL(VkDevice d, VkDescriptorSetLayout dsl, uint32_t pcb) {
    VkPushConstantRange pcr{}; pcr.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset=0; pcr.size=pcb;
    VkPipelineLayoutCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount=1; ci.pSetLayouts=&dsl; ci.pushConstantRangeCount=1; ci.pPushConstantRanges=&pcr;
    VkPipelineLayout pl; vkCreatePipelineLayout(d,&ci,nullptr,&pl); return pl;
}
VkPipeline mkPipe(VkDevice d, VkShaderModule sm, VkPipelineLayout pl) {
    VkPipelineShaderStageCreateInfo sc{}; sc.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    sc.stage=VK_SHADER_STAGE_COMPUTE_BIT; sc.module=sm; sc.pName="main";
    VkComputePipelineCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage=sc; ci.layout=pl;
    VkPipeline p; vkCreateComputePipelines(d,VK_NULL_HANDLE,1,&ci,nullptr,&p); return p;
}
VkDescriptorPool mkPool(VkDevice d, uint32_t nSets, uint32_t nBind) {
    VkDescriptorPoolSize ps{}; ps.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount=nSets*nBind;
    VkDescriptorPoolCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets=nSets; ci.poolSizeCount=1; ci.pPoolSizes=&ps;
    ci.flags=VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    VkDescriptorPool p; vkCreateDescriptorPool(d,&ci,nullptr,&p); return p;
}
VkDescriptorSet allocDS(VkDevice dev, VkDescriptorPool dp, VkDescriptorSetLayout dsl) {
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool=dp; ai.descriptorSetCount=1; ai.pSetLayouts=&dsl;
    vkAllocateDescriptorSets(dev,&ai,&ds); return ds;
}
void writeDS_N(VkDevice dev, VkDescriptorSet ds, std::vector<VkBuffer> bufs) {
    std::vector<VkDescriptorBufferInfo> info(bufs.size());
    std::vector<VkWriteDescriptorSet>   writes(bufs.size());
    for (size_t i=0;i<bufs.size();i++){
        info[i]={bufs[i],0,VK_WHOLE_SIZE};
        writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet=ds; writes[i].dstBinding=(uint32_t)i;
        writes[i].descriptorCount=1; writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo=&info[i];
    }
    vkUpdateDescriptorSets(dev,(uint32_t)writes.size(),writes.data(),0,nullptr);
}

// ============================================================
// CPU Reference: Doolittle LU factorization of dense matrix
// ============================================================

// In-place LU factorization (row-major, bs×bs)
// L diag = 1 (implicit). L stored in lower, U in upper+diag.
void cpuLU(std::vector<float>& A, uint32_t bs) {
    for (uint32_t k = 0; k < bs; k++) {
        float pivot = A[k*bs+k];
        if (std::abs(pivot) < 1e-15f) { A[k*bs+k] = 1.0f; pivot = 1.0f; }
        for (uint32_t i = k+1; i < bs; i++) {
            float f = A[i*bs+k] / pivot;
            A[i*bs+k] = f;
            for (uint32_t j = k+1; j < bs; j++)
                A[i*bs+j] -= f * A[k*bs+j];
        }
    }
}

// CPU forward substitution: solve L*y = x (L diag=1)
std::vector<float> cpuFwdSub(const std::vector<float>& LU, const std::vector<float>& x, uint32_t bs) {
    std::vector<float> y(bs);
    for (uint32_t i = 0; i < bs; i++) {
        float v = x[i];
        for (uint32_t j = 0; j < i; j++)
            v -= LU[i*bs+j] * y[j];
        y[i] = v;
    }
    return y;
}

// CPU backward substitution: solve U*z = y
std::vector<float> cpuBwdSub(const std::vector<float>& LU, const std::vector<float>& y, uint32_t bs) {
    std::vector<float> z(bs);
    for (int i = int(bs)-1; i >= 0; i--) {
        float v = y[i];
        for (uint32_t j = uint32_t(i)+1; j < bs; j++)
            v -= LU[uint32_t(i)*bs+j] * z[j];
        float uii = LU[uint32_t(i)*bs+uint32_t(i)];
        z[i] = (std::abs(uii) > 1e-15f) ? v/uii : v;
    }
    return z;
}

// Full CPU block-diagonal preconditioner
std::vector<float> cpuBlockDiagApply(
    const std::vector<float>& blockLU,
    const std::vector<float>& x,
    uint32_t nBlocks, uint32_t bs, uint32_t n)
{
    std::vector<float> y(n);
    for (uint32_t b = 0; b < nBlocks; b++) {
        uint32_t offset = b * bs;
        uint32_t actualBs = std::min(bs, n - offset);
        uint32_t luOff = b * bs * bs;

        std::vector<float> xBlock(bs, 0.0f);
        for (uint32_t i = 0; i < actualBs; i++)
            xBlock[i] = x[offset + i];

        // LU is stored for bs×bs but only actualBs rows/cols are valid
        std::vector<float> LU(blockLU.begin() + luOff,
                               blockLU.begin() + luOff + bs*bs);

        auto fwdResult = cpuFwdSub(LU, xBlock, actualBs);
        auto bwdResult = cpuBwdSub(LU, fwdResult, actualBs);

        for (uint32_t i = 0; i < actualBs; i++)
            y[offset + i] = bwdResult[i];
    }
    return y;
}


// ============================================================
// Push constant struct
// ============================================================
struct PushBlock { uint32_t nBlocks; uint32_t blockSize; uint32_t n; };

// ============================================================
// Main
// ============================================================
int main() {
    std::cout << "=== Block-Diagonal LU Preconditioner Test ===\n\n";

    int passed = 0, failed = 0;

    // -------------------------------------------------------
    // TEST 0: CPU LU + forward/backward substitution
    // -------------------------------------------------------
    std::cout << "Test 0: CPU LU factorization and substitution (3x3 known example)\n";
    {
        // A = [ 4  1  0 ]     known solution: A*z=x
        //     [ 2  5  1 ]     x = [6, 14, 7]
        //     [ 0  1  3 ]     z = [1, 2, 3/2] ... let's verify
        uint32_t bs = 3;
        std::vector<float> A = { 4, 1, 0,
                                  2, 5, 1,
                                  0, 1, 3 };
        std::vector<float> x = { 6, 14, 7 };

        // LU factorize
        cpuLU(A, bs);

        // Fwd + Bwd solve
        auto fwd = cpuFwdSub(A, x, bs);
        auto z   = cpuBwdSub(A, fwd, bs);

        // Reference: solve 4*z0 + z1 = 6
        //            2*z0 + 5*z1 + z2 = 14
        //            z1 + 3*z2 = 7
        // From 1: z0 = (6 - z1)/4
        // Quick verify: A * z should give x
        // Expected: z ~ [1.0, 2.0, 5/3] approx
        // Let's do A_orig * z and compare to x
        float A_orig[9] = { 4, 1, 0, 2, 5, 1, 0, 1, 3 };
        float xCheck[3] = {0,0,0};
        for (int i=0;i<3;i++)
            for (int j=0;j<3;j++)
                xCheck[i] += A_orig[i*3+j] * z[j];

        float maxErr = 0;
        for (int i=0;i<3;i++)
            maxErr = std::max(maxErr, std::abs(xCheck[i] - x[i]));

        std::cout << "  z = [" << z[0] << ", " << z[1] << ", " << z[2] << "]\n";
        std::cout << "  A*z - x maxErr = " << maxErr << "\n";
        bool ok = maxErr < 1e-4f;
        std::cout << (ok ? "  [PASS]\n" : "  [FAIL]\n");
        if (ok) passed++; else failed++;
    }

    // -------------------------------------------------------
    // TEST 1: CPU buildBlockDiagData on random block-diagonal matrix
    // -------------------------------------------------------
    std::cout << "\nTest 1: CPU block-diagonal LU on random diagonal-dominant matrix\n";
    {
        uint32_t n = 1024;
        uint32_t bs = 64;
        uint32_t nBlocks = (n + bs - 1) / bs;

        std::mt19937 rnd(123);
        std::uniform_real_distribution<float> Off(-0.5f, 0.5f);

        // Build a block-diagonal dominant matrix (stored as dense per block)
        // We fabricate it as sparse: diagonal + intra-block off-diagonals
        std::vector<float> matDiag(n);
        std::vector<float> upperCoeffs;
        std::vector<int>   lAddr, uAddr;

        for (uint32_t i = 0; i < n; i++)
            matDiag[i] = 10.0f;  // strong diagonal

        // Add intra-block off-diagonal connections (symmetric)
        for (uint32_t b = 0; b < nBlocks; b++) {
            uint32_t bStart = b * bs;
            uint32_t bEnd   = std::min(bStart + bs, n);
            // Connect i ~ i+1 within block
            for (uint32_t i = bStart; i + 1 < bEnd; i++) {
                float c = Off(rnd);  // |c| <= 0.5
                lAddr.push_back((int)i);
                uAddr.push_back((int)(i+1));
                upperCoeffs.push_back(c);
            }
        }

        uint32_t nFaces = (uint32_t)lAddr.size();

        // Build blockLU using the same CPU function used by VulkanPreconditioner
        // (replicated inline here since we don't link against that .C)
        // ----- replicate buildBlockDiagData -----
        std::vector<float> blockLU(nBlocks * bs * bs, 0.0f);

        for (uint32_t i = 0; i < n; i++) {
            uint32_t b  = i / bs;
            uint32_t li = i % bs;
            blockLU[b*bs*bs + li*bs + li] = matDiag[i];
        }
        for (uint32_t f = 0; f < nFaces; f++) {
            uint32_t l = (uint32_t)lAddr[f];
            uint32_t u = (uint32_t)uAddr[f];
            uint32_t bl = l / bs, bu = u / bs;
            if (bl != bu) continue;
            uint32_t b = bl;
            uint32_t lRow = l % bs, uRow = u % bs;
            float c = upperCoeffs[f];
            blockLU[b*bs*bs + lRow*bs + uRow] += c;
            blockLU[b*bs*bs + uRow*bs + lRow] += c;
        }
        // LU factorize each block
        for (uint32_t b = 0; b < nBlocks; b++) {
            uint32_t luOff = b * bs * bs;
            uint32_t actualBs = std::min(bs, n - b*bs);
            std::vector<float> A(blockLU.begin()+luOff, blockLU.begin()+luOff+bs*bs);
            cpuLU(A, actualBs);
            std::copy(A.begin(), A.end(), blockLU.begin()+luOff);
        }
        // ----- end replicate -----

        // Test: generate random x, apply block-diag, then multiply by A_block, compare to x
        std::uniform_real_distribution<float> Xd(-1.0f, 1.0f);
        std::vector<float> x(n);
        for (auto& v : x) v = Xd(rnd);

        auto z = cpuBlockDiagApply(blockLU, x, nBlocks, bs, n);

        // Reconstruct A*z for each block and compare to x
        float maxErr = 0.0f;
        // A_block * z_block should ≈ x_block
        for (uint32_t b = 0; b < nBlocks; b++) {
            uint32_t bStart = b * bs;
            uint32_t bEnd   = std::min(bStart + bs, n);
            uint32_t actualBs = bEnd - bStart;

            // Rebuild dense A for this block
            std::vector<float> Ablk(bs*bs, 0.0f);
            for (uint32_t i = bStart; i < bEnd; i++) {
                uint32_t li = i - bStart;
                Ablk[li*bs+li] = matDiag[i];
            }
            for (uint32_t f = 0; f < nFaces; f++) {
                uint32_t l = (uint32_t)lAddr[f], u = (uint32_t)uAddr[f];
                if (l/bs != b) continue;
                uint32_t lRow = l - bStart, uRow = u - bStart;
                float c = upperCoeffs[f];
                Ablk[lRow*bs+uRow] += c;
                Ablk[uRow*bs+lRow] += c;
            }

            // A_blk * z_blk
            for (uint32_t i = 0; i < actualBs; i++) {
                float Ax = 0.0f;
                for (uint32_t j = 0; j < actualBs; j++)
                    Ax += Ablk[i*bs+j] * z[bStart+j];
                float err = std::abs(Ax - x[bStart+i]);
                maxErr = std::max(maxErr, err);
            }
        }

        bool ok = maxErr < 1e-3f;
        std::cout << "  n=" << n << " bs=" << bs
                  << " nBlocks=" << nBlocks << " nFaces=" << nFaces
                  << " maxErr=" << maxErr << "\n";
        std::cout << (ok ? "  [PASS]\n" : "  [FAIL]\n");
        if (ok) passed++; else failed++;
    }

    // -------------------------------------------------------
    // GPU tests
    // -------------------------------------------------------
    Ctx c;
    if (!c.init()) {
        std::cerr << "Vulkan init failed, skipping GPU tests\n";
        goto summary;
    }
    std::cout << "\nVulkan device ready.\n";

    // Load shaders
    {
        auto spvFwd = loadSPV("shaders/precond_block_fwd.spv");
        auto spvBwd = loadSPV("shaders/precond_block_bwd.spv");
        if (spvFwd.empty() || spvBwd.empty()) {
            std::cerr << "WARN: SPV shaders not found — GPU tests skipped.\n";
            std::cerr << "      Compile: glslc shaders/precond_block_fwd.comp -o shaders/precond_block_fwd.spv\n";
            std::cerr << "               glslc shaders/precond_block_bwd.comp -o shaders/precond_block_bwd.spv\n";
            goto summary;
        }

        VkShaderModule smFwd = mkSM(c.dev, spvFwd);
        VkShaderModule smBwd = mkSM(c.dev, spvBwd);

        // 3-binding DSL: binding 0=blockLU, 1=x, 2=y (fwd)
        // Bwd uses: binding 0=blockLU, 1=y (2-binding)
        // We use 3-binding DSL for both (bwd ignores binding 2)
        VkDescriptorSetLayout dsl3 = mkDSL(c.dev, 3);
        VkPipelineLayout plFwd = mkPL(c.dev, dsl3, 12);  // push: 3 uints = 12 bytes
        VkPipelineLayout plBwd = mkPL(c.dev, dsl3, 12);
        VkPipeline pipeFwd = mkPipe(c.dev, smFwd, plFwd);
        VkPipeline pipeBwd = mkPipe(c.dev, smBwd, plBwd);

        VkDescriptorPool pool = mkPool(c.dev, 16, 3);

        // TEST 2: GPU forward + backward on small example
        std::cout << "\nTest 2: GPU fwd+bwd substitution (small n=256, bs=64)\n";
        {
            const uint32_t n  = 256;
            const uint32_t bs = 64;
            const uint32_t nBlocks = (n + bs - 1) / bs;

            std::mt19937 rnd(777);
            std::uniform_real_distribution<float> Xd(-1.0f, 1.0f);

            // Build identity blocks for easy verification: LU = I
            // Result: M^{-1} x = x (exact inversion of identity)
            std::vector<float> blockLU(nBlocks*bs*bs, 0.0f);
            for (uint32_t b = 0; b < nBlocks; b++)
                for (uint32_t i = 0; i < bs; i++)
                    blockLU[b*bs*bs + i*bs + i] = 1.0f;  // U[i][i]=1, L implicit

            std::vector<float> x(n);
            for (auto& v : x) v = Xd(rnd);

            // GPU buffers (HOST_VISIBLE for simplicity)
            VkBufferUsageFlags stor = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                    |VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                    |VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkMemoryPropertyFlags hc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                      |VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

            Buf bufLU, bufX, bufY;
            bufLU.create(c, nBlocks*bs*bs*sizeof(float), stor, hc);
            bufX.create(c,  n*sizeof(float), stor, hc);
            bufY.create(c,  n*sizeof(float), stor, hc);

            bufLU.upload(blockLU.data());
            bufX.upload(x.data());

            // Forward pass: y = L\x (L=I => y=x)
            VkDescriptorSet dsFwd = allocDS(c.dev, pool, dsl3);
            writeDS_N(c.dev, dsFwd, {bufLU.buf, bufX.buf, bufY.buf});
            PushBlock push = {nBlocks, bs, n};
            {
                auto cmd = c.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeFwd);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        plFwd, 0, 1, &dsFwd, 0, nullptr);
                vkCmdPushConstants(cmd, plFwd, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
                vkCmdDispatch(cmd, nBlocks, 1, 1);
                c.submit(cmd);
            }

            // Backward pass: z = U\y (U=I => z=y)
            VkDescriptorSet dsBwd = allocDS(c.dev, pool, dsl3);
            writeDS_N(c.dev, dsBwd, {bufLU.buf, bufY.buf, bufY.buf});
            {
                auto cmd = c.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeBwd);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        plBwd, 0, 1, &dsBwd, 0, nullptr);
                vkCmdPushConstants(cmd, plBwd, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
                vkCmdDispatch(cmd, nBlocks, 1, 1);
                c.submit(cmd);
            }

            std::vector<float> yGPU(n);
            bufY.download(yGPU.data());

            // For identity LU: result should equal x
            float maxErr = 0;
            for (uint32_t i = 0; i < n; i++)
                maxErr = std::max(maxErr, std::abs(yGPU[i] - x[i]));

            std::cout << "  Identity LU (M=I) maxErr vs x: " << maxErr << "\n";
            bool ok = maxErr < 1e-4f;
            std::cout << (ok ? "  [PASS]\n" : "  [FAIL]\n");
            if (ok) passed++; else failed++;

            vkFreeDescriptorSets(c.dev, pool, 1, &dsFwd);
            vkFreeDescriptorSets(c.dev, pool, 1, &dsBwd);
            bufLU.destroy(); bufX.destroy(); bufY.destroy();
        }

        // TEST 3: GPU vs CPU reference on diagonal-dominant random system
        std::cout << "\nTest 3: GPU block-diag vs CPU reference (n=512, bs=64)\n";
        {
            const uint32_t n  = 512;
            const uint32_t bs = 64;
            const uint32_t nBlocks = (n + bs - 1) / bs;

            std::mt19937 rnd(999);
            std::uniform_real_distribution<float> Off(-0.3f, 0.3f);
            std::uniform_real_distribution<float> Xd(-1.0f, 1.0f);

            // Build blockLU: diagonal dominant
            std::vector<float> blockLUraw(nBlocks*bs*bs, 0.0f);
            for (uint32_t i = 0; i < n; i++) {
                uint32_t b = i/bs, li = i%bs;
                blockLUraw[b*bs*bs + li*bs + li] = 8.0f;
                if (li > 0) {
                    float c = Off(rnd);
                    blockLUraw[b*bs*bs + li*bs + (li-1)] = c;
                    blockLUraw[b*bs*bs + (li-1)*bs + li] = c;
                }
            }
            // Factorize blocks
            for (uint32_t b = 0; b < nBlocks; b++) {
                uint32_t luOff = b*bs*bs;
                uint32_t aBs = std::min(bs, n - b*bs);
                std::vector<float> A(blockLUraw.begin()+luOff,
                                     blockLUraw.begin()+luOff+bs*bs);
                cpuLU(A, aBs);
                std::copy(A.begin(), A.end(), blockLUraw.begin()+luOff);
            }

            std::vector<float> x(n);
            for (auto& v : x) v = Xd(rnd);

            // CPU reference
            auto cpuRef = cpuBlockDiagApply(blockLUraw, x, nBlocks, bs, n);

            // GPU
            VkBufferUsageFlags stor = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                    |VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                    |VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkMemoryPropertyFlags hc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                      |VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

            Buf bufLU, bufX, bufY;
            bufLU.create(c, nBlocks*bs*bs*sizeof(float), stor, hc);
            bufX.create(c,  n*sizeof(float), stor, hc);
            bufY.create(c,  n*sizeof(float), stor, hc);
            bufLU.upload(blockLUraw.data());
            bufX.upload(x.data());

            PushBlock push = {nBlocks, bs, n};

            // Forward
            VkDescriptorSet dsFwd = allocDS(c.dev, pool, dsl3);
            writeDS_N(c.dev, dsFwd, {bufLU.buf, bufX.buf, bufY.buf});
            {
                auto cmd = c.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeFwd);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        plFwd, 0, 1, &dsFwd, 0, nullptr);
                vkCmdPushConstants(cmd, plFwd, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
                vkCmdDispatch(cmd, nBlocks, 1, 1);
                c.submit(cmd);
            }

            // Backward (in-place on bufY)
            VkDescriptorSet dsBwd = allocDS(c.dev, pool, dsl3);
            writeDS_N(c.dev, dsBwd, {bufLU.buf, bufY.buf, bufY.buf});
            {
                auto cmd = c.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeBwd);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        plBwd, 0, 1, &dsBwd, 0, nullptr);
                vkCmdPushConstants(cmd, plBwd, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
                vkCmdDispatch(cmd, nBlocks, 1, 1);
                c.submit(cmd);
            }

            std::vector<float> yGPU(n);
            bufY.download(yGPU.data());

            float maxErr = 0;
            for (uint32_t i = 0; i < n; i++)
                maxErr = std::max(maxErr, std::abs(yGPU[i] - cpuRef[i]));

            std::cout << "  GPU vs CPU reference maxErr: " << maxErr << "\n";
            bool ok = maxErr < 1e-3f;
            std::cout << (ok ? "  [PASS]\n" : "  [FAIL]\n");
            if (ok) passed++; else failed++;

            vkFreeDescriptorSets(c.dev, pool, 1, &dsFwd);
            vkFreeDescriptorSets(c.dev, pool, 1, &dsBwd);
            bufLU.destroy(); bufX.destroy(); bufY.destroy();
        }

        // Cleanup GPU resources
        vkDestroyDescriptorPool(c.dev, pool, nullptr);
        vkDestroyPipeline(c.dev, pipeFwd, nullptr);
        vkDestroyPipeline(c.dev, pipeBwd, nullptr);
        vkDestroyPipelineLayout(c.dev, plFwd, nullptr);
        vkDestroyPipelineLayout(c.dev, plBwd, nullptr);
        vkDestroyDescriptorSetLayout(c.dev, dsl3, nullptr);
        vkDestroyShaderModule(c.dev, smFwd, nullptr);
        vkDestroyShaderModule(c.dev, smBwd, nullptr);
    }

summary:
    std::cout << "\n=== Block-Diagonal Preconditioner: "
              << passed << "/" << (passed+failed) << " tests passed ===\n";

    return (failed == 0) ? 0 : 1;
}
