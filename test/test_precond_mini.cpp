// testPrecond_mini.C — Diagonal Preconditioner Test (standalone, no external dependency)
//
// Tests:
//   1. Basic diagonal preconditioner: y = D^{-1} x
//   2. Near-zero diagonal protection (identity fallback)
//   3. All-ones diagonal (should produce y = x)
//   4. Uniform scaling diagonal
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <random>
#include <fstream>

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
        ai.pApplicationName = "Precond_mini";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        vkCreateInstance(&ici, nullptr, &inst);
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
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
};

struct Buf {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    bool create(Ctx& c, VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags) {
        VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = sz; bi.usage = usage;
        vkCreateBuffer(c.dev, &bi, nullptr, &buf);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c.dev, buf, &mr);
        uint32_t mt = ~0u;
        for(uint32_t i=0;i<c.mp.memoryTypeCount;i++)
            if((mr.memoryTypeBits&(1u<<i))&&(c.mp.memoryTypes[i].propertyFlags&flags)==flags){mt=i;break;}
        if(mt==~0u) return false;
        VkMemoryAllocateInfo ai{}; ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize=mr.size; ai.memoryTypeIndex=mt;
        vkAllocateMemory(c.dev,&ai,nullptr,&mem);
        vkBindBufferMemory(c.dev,buf,mem,0); return true;
    }
    void upload(Ctx& c, const void* d, VkDeviceSize sz) {
        Buf s; s.create(c,sz,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        void* m; vkMapMemory(c.dev,s.mem,0,sz,0,&m); memcpy(m,d,(size_t)sz); vkUnmapMemory(c.dev,s.mem);
        VkCommandBuffer cmd=c.cmd(); VkBufferCopy cc{0,0,sz}; vkCmdCopyBuffer(cmd,s.buf,buf,1,&cc); c.submit(cmd);
        vkDestroyBuffer(c.dev,s.buf,nullptr); vkFreeMemory(c.dev,s.mem,nullptr);
    }
    void download(Ctx& c, void* d, VkDeviceSize sz) {
        Buf s; s.create(c,sz,VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VkCommandBuffer cmd=c.cmd(); VkBufferCopy cc{0,0,sz}; vkCmdCopyBuffer(cmd,buf,s.buf,1,&cc); c.submit(cmd);
        void* m; vkMapMemory(c.dev,s.mem,0,sz,0,&m); memcpy(d,m,(size_t)sz); vkUnmapMemory(c.dev,s.mem);
        vkDestroyBuffer(c.dev,s.buf,nullptr); vkFreeMemory(c.dev,s.mem,nullptr);
    }
};

std::vector<char> loadSPV(const char* p) {
    std::ifstream f(p,std::ios::binary|std::ios::ate); if(!f) return {};
    size_t sz=f.tellg(); f.seekg(0); std::vector<char> c(sz); f.read(c.data(),sz); return c;
}
VkShaderModule mkSM(VkDevice d, const std::vector<char>& c) {
    VkShaderModule m; VkShaderModuleCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize=c.size(); ci.pCode=reinterpret_cast<const uint32_t*>(c.data());
    vkCreateShaderModule(d,&ci,nullptr,&m); return m;
}
VkDescriptorSetLayout mkDSL(VkDevice d, int nb) {
    std::vector<VkDescriptorSetLayoutBinding> b(nb);
    for(int i=0;i<nb;i++){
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

// Push constant struct for precond_diag: {uint n, float diagMin} = 8 bytes
struct PushPrecond { uint32_t n; float diagMin; };

// Helper: allocate descriptor set from pool
VkDescriptorSet allocDS(VkDevice dev, VkDescriptorPool dp, VkDescriptorSetLayout dsl) {
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    vkAllocateDescriptorSets(dev, &ai, &ds);
    return ds;
}

// Helper: write 2 buffer descriptors
void writeDS2(VkDevice dev, VkDescriptorSet ds, VkBuffer b0, VkBuffer b1) {
    VkDescriptorBufferInfo info[2]{{b0,0,VK_WHOLE_SIZE},{b1,0,VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[2]{};
    for(int i=0;i<2;i++){
        w[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet=ds; w[i].dstBinding=(uint32_t)i;
        w[i].descriptorCount=1; w[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo=&info[i];
    }
    vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
}

// Dispatch precond_diag kernel
void dispatchPrecond(Ctx& c, VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet ds,
                     uint32_t n, float diagMin) {
    PushPrecond push{n, diagMin};
    VkCommandBuffer cmd = c.cmd();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (n + 255) / 256, 1, 1);
    c.submit(cmd);
}

int main() {
    const int N = 100000;
    const uint32_t n = N;
    int passed = 0, failed = 0;
    Ctx c; c.init();

    std::cout << "=== Diagonal Preconditioner Test ===\n";
    std::cout << "Vulkan OK, N=" << N << "\n\n";

    // Load shader
    auto spv = loadSPV("shaders/precond_diag.spv");
    if (spv.empty()) {
        std::cerr << "FATAL: cannot load shaders/precond_diag.spv\n";
        return 1;
    }
    VkShaderModule sm = mkSM(c.dev, spv);
    VkDescriptorSetLayout dsl = mkDSL(c.dev, 2);   // diag, y
    VkPipelineLayout pl = mkPL(c.dev, dsl, 8);      // push: uint + float
    VkPipeline pipe = mkPipe(c.dev, sm, pl);

    // Descriptor pool
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 64;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 16; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    VkDescriptorPool dp;
    vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp);

    // GPU buffers
    VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags hc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    Buf bufDiag, bufY;
    bufDiag.create(c, N*sizeof(float), storage, hc);
    bufY.create(c, N*sizeof(float), storage, hc);

    // RNG
    std::mt19937 rnd(42);
    std::uniform_real_distribution<float> D(-1, 1);
    std::uniform_real_distribution<float> Dpos(0.5f, 5.0f);

    std::vector<float> diagHost(N), xHost(N), yHost(N);

    // ===== TEST 1: Random diagonal, y = x / diag =====
    std::cout << "Test 1: random diagonal preconditioner...\n";
    {
        for (int i = 0; i < N; i++) {
            diagHost[i] = Dpos(rnd);     // positive diagonal 0.5..5.0
            xHost[i]   = D(rnd);
        }
        bufDiag.upload(c, diagHost.data(), N*sizeof(float));
        bufY.upload(c, xHost.data(), N*sizeof(float));

        VkDescriptorSet ds = allocDS(c.dev, dp, dsl);
        writeDS2(c.dev, ds, bufDiag.buf, bufY.buf);
        dispatchPrecond(c, pipe, pl, ds, n, 1e-12f);

        bufY.download(c, yHost.data(), N*sizeof(float));

        int bad = 0; float me = 0;
        for (int i = 0; i < N; i++) {
            float expected = xHost[i] / diagHost[i];
            float err = std::abs(expected - yHost[i]);
            if (err > 1e-3f) bad++;
            me = std::max(me, err);
        }
        std::cout << (bad == 0 ? "  [PASS]" : "  [FAIL]")
                  << " bad=" << bad << " maxErr=" << me << "\n";
        if (bad == 0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev, dp, 1, &ds);
    }

    // ===== TEST 2: Uniform diagonal (all = 2.0), y = x/2 =====
    std::cout << "Test 2: uniform diagonal (d=2.0)...\n";
    {
        for (int i = 0; i < N; i++) {
            diagHost[i] = 2.0f;
            xHost[i]   = D(rnd);
        }
        bufDiag.upload(c, diagHost.data(), N*sizeof(float));
        bufY.upload(c, xHost.data(), N*sizeof(float));

        VkDescriptorSet ds = allocDS(c.dev, dp, dsl);
        writeDS2(c.dev, ds, bufDiag.buf, bufY.buf);
        dispatchPrecond(c, pipe, pl, ds, n, 1e-12f);

        bufY.download(c, yHost.data(), N*sizeof(float));

        int bad = 0; float me = 0;
        for (int i = 0; i < N; i++) {
            float expected = xHost[i] / 2.0f;
            float err = std::abs(expected - yHost[i]);
            if (err > 1e-3f) bad++;
            me = std::max(me, err);
        }
        std::cout << (bad == 0 ? "  [PASS]" : "  [FAIL]")
                  << " bad=" << bad << " maxErr=" << me << "\n";
        if (bad == 0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev, dp, 1, &ds);
    }

    // ===== TEST 3: Identity diagonal (all = 1.0), y should equal x =====
    std::cout << "Test 3: identity diagonal (d=1.0)...\n";
    {
        for (int i = 0; i < N; i++) {
            diagHost[i] = 1.0f;
            xHost[i]   = D(rnd);
        }
        bufDiag.upload(c, diagHost.data(), N*sizeof(float));
        bufY.upload(c, xHost.data(), N*sizeof(float));

        VkDescriptorSet ds = allocDS(c.dev, dp, dsl);
        writeDS2(c.dev, ds, bufDiag.buf, bufY.buf);
        dispatchPrecond(c, pipe, pl, ds, n, 1e-12f);

        bufY.download(c, yHost.data(), N*sizeof(float));

        int bad = 0; float me = 0;
        for (int i = 0; i < N; i++) {
            float err = std::abs(xHost[i] - yHost[i]);
            if (err > 1e-3f) bad++;
            me = std::max(me, err);
        }
        std::cout << (bad == 0 ? "  [PASS]" : "  [FAIL]")
                  << " bad=" << bad << " maxErr=" << me << "\n";
        if (bad == 0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev, dp, 1, &ds);
    }

    // ===== TEST 4: Near-zero diagonal protection =====
    // First 100 elements have |diag| < diagMin, rest are normal.
    // Expected: first 100 elements stay unchanged (identity),
    //           rest get divided.
    std::cout << "Test 4: near-zero diagonal protection...\n";
    {
        const int NZERO = 100;
        const float DIAG_MIN = 1e-6f;

        for (int i = 0; i < N; i++) {
            xHost[i] = D(rnd);
            if (i < NZERO) {
                diagHost[i] = D(rnd) * 1e-8f;  // very small, below threshold
            } else {
                diagHost[i] = Dpos(rnd);
            }
        }
        bufDiag.upload(c, diagHost.data(), N*sizeof(float));
        bufY.upload(c, xHost.data(), N*sizeof(float));

        VkDescriptorSet ds = allocDS(c.dev, dp, dsl);
        writeDS2(c.dev, ds, bufDiag.buf, bufY.buf);
        dispatchPrecond(c, pipe, pl, ds, n, DIAG_MIN);

        bufY.download(c, yHost.data(), N*sizeof(float));

        int bad = 0; float me = 0;

        // Check first NZERO: should be unchanged (identity)
        for (int i = 0; i < NZERO; i++) {
            float err = std::abs(xHost[i] - yHost[i]);
            if (err > 1e-3f) bad++;
            me = std::max(me, err);
        }

        // Check rest: should be divided
        for (int i = NZERO; i < N; i++) {
            float expected = xHost[i] / diagHost[i];
            float err = std::abs(expected - yHost[i]);
            if (err > 1e-3f) bad++;
            me = std::max(me, err);
        }

        std::cout << (bad == 0 ? "  [PASS]" : "  [FAIL]")
                  << " bad=" << bad << " maxErr=" << me
                  << " (first " << NZERO << " identity, rest divided)\n";
        if (bad == 0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev, dp, 1, &ds);
    }

    // ===== TEST 5: Negative diagonal values =====
    std::cout << "Test 5: negative diagonal values...\n";
    {
        for (int i = 0; i < N; i++) {
            diagHost[i] = -Dpos(rnd);  // negative: -5.0 .. -0.5
            xHost[i]   = D(rnd);
        }
        bufDiag.upload(c, diagHost.data(), N*sizeof(float));
        bufY.upload(c, xHost.data(), N*sizeof(float));

        VkDescriptorSet ds = allocDS(c.dev, dp, dsl);
        writeDS2(c.dev, ds, bufDiag.buf, bufY.buf);
        dispatchPrecond(c, pipe, pl, ds, n, 1e-12f);

        bufY.download(c, yHost.data(), N*sizeof(float));

        int bad = 0; float me = 0;
        for (int i = 0; i < N; i++) {
            float expected = xHost[i] / diagHost[i];
            float err = std::abs(expected - yHost[i]);
            if (err > 1e-3f) bad++;
            me = std::max(me, err);
        }
        std::cout << (bad == 0 ? "  [PASS]" : "  [FAIL]")
                  << " bad=" << bad << " maxErr=" << me << "\n";
        if (bad == 0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev, dp, 1, &ds);
    }

    // ===== Summary =====
    std::cout << "\n=== Diagonal Preconditioner: " << passed << "/" << (passed+failed)
              << " tests passed ===\n";

    return (failed == 0) ? 0 : 1;
}
