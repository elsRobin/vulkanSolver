// benchmarkGPU.C — VulkanPCG GPU 性能基准测试
//
// 目标: 独立 Windows 生产环境 — 纯Vulkan standalone
// 编译: 见文件末尾 BUILD INSTRUCTIONS
//
// 测量项目:
//   1. GPU设备信息 (名称, VRAM, compute units)
//   2. 内存带宽 (BLAS copy/axpy/scale) — GB/s
//   3. 向量点积 (dot product) — GFLOPS
//   4. SpMV性能 (spmv_csr) — GFLOPS, GB/s
//   5. PBiCG完整求解器 (pbicg_steps + spmv + reduce_dot)
//   6. CPU vs GPU 求解时间对比
//   7. 输出 benchmark_results.json

#define NOMINMAX
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <functional>
#include <string>
#include <map>
#include <tuple>

// ============================================================================
// 计时工具
// ============================================================================
using Clock = std::chrono::high_resolution_clock;
using Ms = std::chrono::duration<double, std::milli>;

inline double nowMs() {
    return std::chrono::duration_cast<Ms>(Clock::now().time_since_epoch()).count();
}

// ============================================================================
// 颜色输出 (Windows cmd支持ANSI)
// ============================================================================
#define CLR_RESET  "\033[0m"
#define CLR_GREEN  "\033[32m"
#define CLR_RED    "\033[31m"
#define CLR_YELLOW "\033[33m"
#define CLR_CYAN   "\033[36m"
#define CLR_BOLD   "\033[1m"

// ============================================================================
// Vulkan上下文
// ============================================================================
struct VkCtx {
    VkInstance                           inst    = VK_NULL_HANDLE;
    VkPhysicalDevice                     gpu     = VK_NULL_HANDLE;
    VkDevice                             dev     = VK_NULL_HANDLE;
    VkQueue                              q       = VK_NULL_HANDLE;
    VkCommandPool                        cp      = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties     mp{};
    VkPhysicalDeviceProperties           props{};
    VkPhysicalDeviceMemoryProperties2    mp2{};

    struct DeviceInfo {
        std::string name;
        uint32_t    vendorID;
        uint32_t    deviceType;   // 1=IntegratedGPU, 2=DiscreteGPU
        uint64_t    vramBytes;    // deviceLocalHeap
        uint32_t    maxComputeWorkGroupInvocations;
        uint32_t    maxComputeWorkGroupSizeX;
        uint32_t    subgroupSize;
        float       timestampPeriod; // ns per tick
    } info;

    bool init() {
        // Create instance
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "benchmarkGPU";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
            std::cerr << "vkCreateInstance failed\n";
            return false;
        }

        // Pick GPU
        uint32_t ngpu = 0;
        vkEnumeratePhysicalDevices(inst, &ngpu, nullptr);
        if (ngpu == 0) { std::cerr << "No Vulkan GPU!\n"; return false; }
        std::vector<VkPhysicalDevice> gpus(ngpu);
        vkEnumeratePhysicalDevices(inst, &ngpu, gpus.data());

        // Prefer discrete GPU
        gpu = gpus[0];
        for (auto& g : gpus) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(g, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                gpu = g;
                break;
            }
        }

        vkGetPhysicalDeviceProperties(gpu, &props);
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);

        // Fill device info
        info.name = props.deviceName;
        info.vendorID = props.vendorID;
        info.deviceType = (uint32_t)props.deviceType;
        info.maxComputeWorkGroupInvocations = props.limits.maxComputeWorkGroupInvocations;
        info.maxComputeWorkGroupSizeX = props.limits.maxComputeWorkGroupSize[0];
        info.timestampPeriod = props.limits.timestampPeriod;

        // VRAM = largest DEVICE_LOCAL heap
        info.vramBytes = 0;
        for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
            if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                info.vramBytes = std::max(info.vramBytes, mp.memoryHeaps[i].size);
            }
        }

        // Subgroup size (Vulkan 1.1+)
        info.subgroupSize = 32; // default (safe fallback)
        // Only query subgroup props if Vulkan API >= 1.1
        if (props.apiVersion >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceSubgroupProperties subgroupProps{};
            subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &subgroupProps;
            // Use PFN lookup to avoid crash if function pointer is null
            auto fn = (PFN_vkGetPhysicalDeviceProperties2)
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2");
            if (fn) {
                fn(gpu, &props2);
                info.subgroupSize = subgroupProps.subgroupSize;
            }
        }

        // Find compute queue family
        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfps(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nqf, qfps.data());
        uint32_t qfIdx = 0;
        for (uint32_t i = 0; i < nqf; i++) {
            if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfIdx = i; break; }
        }

        // Create device
        float qp = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfIdx;
        qci.queueCount = 1;
        qci.pQueuePriorities = &qp;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(gpu, &dci, nullptr, &dev) != VK_SUCCESS) {
            std::cerr << "vkCreateDevice failed\n";
            return false;
        }
        vkGetDeviceQueue(dev, qfIdx, 0, &q);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = qfIdx;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(dev, &cpci, nullptr, &cp);
        return true;
    }

    VkCommandBuffer beginCmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cp;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        vkAllocateCommandBuffers(dev, &ai, &cb);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        return cb;
    }

    double submitAndTime(VkCommandBuffer cb) {
        vkEndCommandBuffer(cb);
        auto t0 = Clock::now();
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q);
        auto t1 = Clock::now();
        vkFreeCommandBuffers(dev, cp, 1, &cb);
        return std::chrono::duration_cast<Ms>(t1 - t0).count();
    }

    // Find memory type index
    uint32_t findMemType(uint32_t typeBits, VkMemoryPropertyFlags flags) const {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((typeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & flags) == flags)
                return i;
        }
        return ~0u;
    }

    void cleanup() {
        if (cp)   vkDestroyCommandPool(dev, cp, nullptr);
        if (dev)  vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
    }
};

// ============================================================================
// GPU Buffer
// ============================================================================
struct GpuBuf {
    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize   sz  = 0;

    bool create(VkCtx& ctx, VkDeviceSize size,
                VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
        sz = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(ctx.dev, &bi, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.dev, buf, &mr);
        uint32_t mi = ctx.findMemType(mr.memoryTypeBits, props);
        if (mi == ~0u) return false;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size; ai.memoryTypeIndex = mi;
        vkAllocateMemory(ctx.dev, &ai, nullptr, &mem);
        vkBindBufferMemory(ctx.dev, buf, mem, 0);
        return true;
    }

    void upload(VkCtx& ctx, const void* data, VkDeviceSize size) {
        void* mapped = nullptr;
        vkMapMemory(ctx.dev, mem, 0, size, 0, &mapped);
        std::memcpy(mapped, data, (size_t)size);
        vkUnmapMemory(ctx.dev, mem);
    }

    void download(VkCtx& ctx, void* dst, VkDeviceSize size) {
        void* mapped = nullptr;
        vkMapMemory(ctx.dev, mem, 0, size, 0, &mapped);
        std::memcpy(dst, mapped, (size_t)size);
        vkUnmapMemory(ctx.dev, mem);
    }

    void destroy(VkCtx& ctx) {
        if (buf) { vkDestroyBuffer(ctx.dev, buf, nullptr); buf = VK_NULL_HANDLE; }
        if (mem) { vkFreeMemory(ctx.dev, mem, nullptr); mem = VK_NULL_HANDLE; }
    }
};

// ============================================================================
// Pipeline helper
// ============================================================================
struct Pipeline {
    VkPipeline            pipe = VK_NULL_HANDLE;
    VkPipelineLayout      play = VK_NULL_HANDLE;
    VkShaderModule        mod  = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl  = VK_NULL_HANDLE;
    VkDescriptorPool      dp   = VK_NULL_HANDLE;

    static std::vector<uint32_t> loadSpv(const char* path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f.is_open()) return {};
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::vector<uint32_t> code(sz / 4);
        f.read((char*)code.data(), sz);
        return code;
    }

    bool create(VkCtx& ctx, const char* spvPath,
                uint32_t numBindings, uint32_t pushSize) {
        auto spv = loadSpv(spvPath);
        if (spv.empty()) {
            std::cerr << "Cannot load shader: " << spvPath << "\n";
            return false;
        }
        VkShaderModuleCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sci.codeSize = spv.size() * 4; sci.pCode = spv.data();
        vkCreateShaderModule(ctx.dev, &sci, nullptr, &mod);

        std::vector<VkDescriptorSetLayoutBinding> binds(numBindings);
        for (uint32_t i = 0; i < numBindings; i++) {
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.bindingCount = numBindings; dci.pBindings = binds.data();
        vkCreateDescriptorSetLayout(ctx.dev, &dci, nullptr, &dsl);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
        if (pushSize > 0) { pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr; }
        vkCreatePipelineLayout(ctx.dev, &pli, nullptr, &play);

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod; stage.pName = "main";
        VkComputePipelineCreateInfo piCi{};
        piCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        piCi.stage = stage; piCi.layout = play;
        if (vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &piCi, nullptr, &pipe) != VK_SUCCESS) {
            std::cerr << "Pipeline creation failed for: " << spvPath << "\n";
            return false;
        }

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, numBindings * 4};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 4; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
        vkCreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp);
        return pipe != VK_NULL_HANDLE;
    }

    VkDescriptorSet allocDS(VkCtx& ctx) {
        VkDescriptorSet ds;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
        vkAllocateDescriptorSets(ctx.dev, &ai, &ds);
        return ds;
    }

    void bindBuffers(VkCtx& ctx, VkDescriptorSet ds,
                     const std::vector<GpuBuf*>& bufs) {
        std::vector<VkDescriptorBufferInfo> bi(bufs.size());
        std::vector<VkWriteDescriptorSet>   ws(bufs.size());
        for (size_t i = 0; i < bufs.size(); i++) {
            bi[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
            ws[i] = {};
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds; ws[i].dstBinding = (uint32_t)i;
            ws[i].descriptorCount = 1;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(ctx.dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
    }

    void destroy(VkCtx& ctx) {
        if (pipe) vkDestroyPipeline(ctx.dev, pipe, nullptr);
        if (play) vkDestroyPipelineLayout(ctx.dev, play, nullptr);
        if (dsl)  vkDestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (mod)  vkDestroyShaderModule(ctx.dev, mod, nullptr);
        if (dp)   vkDestroyDescriptorPool(ctx.dev, dp, nullptr);
    }
};

// 全局 pipeline barrier helper
static void barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

// ============================================================================
// 1D Poisson CSR构建器
// ============================================================================
struct CsrMatrix {
    uint32_t             n;
    std::vector<int32_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float>   vals;
    std::vector<float>   diag;

    void buildPoisson1D(uint32_t N, float h = -1.0f) {
        n = N;
        if (h < 0) h = 1.0f / (N + 1);
        rowPtr.resize(N + 1);
        uint32_t nnz = 0;
        rowPtr[0] = 0;
        for (uint32_t i = 0; i < N; i++) {
            int cnt = 1;
            if (i > 0) cnt++;
            if (i < N - 1) cnt++;
            nnz += cnt;
            rowPtr[i + 1] = nnz;
        }
        colIdx.resize(nnz); vals.resize(nnz); diag.resize(N);
        uint32_t pos = 0;
        for (uint32_t i = 0; i < N; i++) {
            if (i > 0) { colIdx[pos] = (int32_t)(i-1); vals[pos] = -1.0f/(h*h); pos++; }
            colIdx[pos] = (int32_t)i; vals[pos] = 2.0f/(h*h); diag[i] = vals[pos]; pos++;
            if (i < N-1) { colIdx[pos] = (int32_t)(i+1); vals[pos] = -1.0f/(h*h); pos++; }
        }
    }

    uint32_t nnz() const { return (uint32_t)vals.size(); }
};

// ============================================================================
// 基准测试结果
// ============================================================================
struct BenchResult {
    std::string name;
    double      timeMs;
    double      throughput;    // GB/s or GFLOPS
    std::string unit;          // "GB/s" or "GFLOPS"
    int         N;
    int         repeats;
    double      minMs, maxMs;
    bool        ok;
    std::string note;
};

static void printHeader(const std::string& title) {
    std::cout << "\n" << CLR_BOLD << CLR_CYAN
              << "================================================================\n"
              << "  " << title << "\n"
              << "================================================================" << CLR_RESET << "\n";
}

static void printBench(const BenchResult& r) {
    const char* clr = r.ok ? CLR_GREEN : CLR_YELLOW;
    std::cout << std::left << std::setw(36) << r.name
              << " | " << clr << std::right << std::fixed
              << std::setprecision(3) << std::setw(9) << r.timeMs << " ms"
              << " | " << std::setw(8) << std::setprecision(2) << r.throughput
              << " " << std::left << std::setw(6) << r.unit << CLR_RESET;
    if (!r.note.empty()) std::cout << "  " << CLR_YELLOW << r.note << CLR_RESET;
    std::cout << "\n";
}

// ============================================================================
// 基准 1: BLAS Copy (带宽测试)
// ============================================================================
BenchResult benchBlasCopy(VkCtx& ctx, int N, int repeats) {
    BenchResult res;
    res.name = "BLAS copy (N=" + std::to_string(N/1000) + "k)";
    res.N = N; res.repeats = repeats; res.unit = "GB/s";

    Pipeline p;
    if (!p.create(ctx, "shaders/blas_copy.spv", 2, 4)) {
        res.ok = false; res.note = "shader load failed"; return res;
    }
    VkDeviceSize sz = (VkDeviceSize)N * sizeof(float);
    auto flags = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto usage = VkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    GpuBuf src, dst;
    src.create(ctx, sz, usage, flags);
    dst.create(ctx, sz, usage, flags);

    std::vector<float> data(N, 1.0f);
    src.upload(ctx, data.data(), sz);

    VkDescriptorSet ds = p.allocDS(ctx);
    p.bindBuffers(ctx, ds, {&src, &dst});

    uint32_t pushN = (uint32_t)N;
    std::vector<double> times;
    for (int r = 0; r < repeats + 3; r++) {
        VkCommandBuffer cb = ctx.beginCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.play, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, p.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pushN);
        vkCmdDispatch(cb, (pushN + 255) / 256, 1, 1);
        double ms = ctx.submitAndTime(cb);
        if (r >= 3) times.push_back(ms);
    }
    res.timeMs = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    res.minMs  = *std::min_element(times.begin(), times.end());
    res.maxMs  = *std::max_element(times.begin(), times.end());
    // read + write = 2 * N * 4 bytes
    res.throughput = (res.timeMs > 0.0001) ? (2.0 * sz) / (res.timeMs * 1e6) : 0.0;  // GB/s
    res.ok = true;

    src.destroy(ctx); dst.destroy(ctx);
    p.destroy(ctx);
    return res;
}

// ============================================================================
// 基准 2: BLAS axpy (y += alpha * x)
// ============================================================================
BenchResult benchBlasAxpy(VkCtx& ctx, int N, int repeats) {
    BenchResult res;
    res.name = "BLAS axpy (N=" + std::to_string(N/1000) + "k)";
    res.N = N; res.repeats = repeats; res.unit = "GB/s";

    Pipeline p;
    if (!p.create(ctx, "shaders/blas_axpy.spv", 2, 8)) {
        res.ok = false; res.note = "shader load failed"; return res;
    }
    VkDeviceSize sz = (VkDeviceSize)N * sizeof(float);
    auto flags = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto usage = VkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    GpuBuf bx, by;
    bx.create(ctx, sz, usage, flags);
    by.create(ctx, sz, usage, flags);

    std::vector<float> datX(N, 1.0f), datY(N, 2.0f);
    bx.upload(ctx, datX.data(), sz);
    by.upload(ctx, datY.data(), sz);

    VkDescriptorSet ds = p.allocDS(ctx);
    p.bindBuffers(ctx, ds, {&bx, &by});

    struct Push { uint32_t n; float alpha; };
    Push push{(uint32_t)N, 3.0f};

    std::vector<double> times;
    for (int r = 0; r < repeats + 3; r++) {
        VkCommandBuffer cb = ctx.beginCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.play, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, p.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &push);
        vkCmdDispatch(cb, ((uint32_t)N + 255) / 256, 1, 1);
        double ms = ctx.submitAndTime(cb);
        if (r >= 3) times.push_back(ms);
    }
    res.timeMs = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    res.minMs  = *std::min_element(times.begin(), times.end());
    res.maxMs  = *std::max_element(times.begin(), times.end());
    // 2 read + 1 write = 3 * N * 4 bytes
    res.throughput = (res.timeMs > 0.0001) ? (3.0 * sz) / (res.timeMs * 1e6) : 0.0;
    res.ok = true;

    bx.destroy(ctx); by.destroy(ctx);
    p.destroy(ctx);
    return res;
}

// ============================================================================
// 基准 3: Dot Product (GFLOPS)
// ============================================================================
BenchResult benchDot(VkCtx& ctx, int N, int repeats) {
    BenchResult res;
    res.name = "Dot product (N=" + std::to_string(N/1000) + "k)";
    res.N = N; res.repeats = repeats; res.unit = "GFLOPS";

    Pipeline p1, p2;
    if (!p1.create(ctx, "shaders/blas_dot_pass1.spv", 3, 4)) {
        res.ok = false; res.note = "shader load failed"; return res;
    }
    if (!p2.create(ctx, "shaders/blas_dot_pass2.spv", 2, 4)) {
        res.ok = false; res.note = "shader p2 load failed"; return res;
    }

    uint32_t nWg = ((uint32_t)N + 255) / 256;
    VkDeviceSize sz  = (VkDeviceSize)N * sizeof(float);
    VkDeviceSize pSz = (VkDeviceSize)nWg * sizeof(float);
    auto hvFlags = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto storUse = VkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    GpuBuf bx, by, bPart, bRes;
    bx.create(ctx, sz, storUse, hvFlags);
    by.create(ctx, sz, storUse, hvFlags);
    bPart.create(ctx, pSz, storUse, hvFlags);
    bRes.create(ctx, sizeof(float), storUse, hvFlags);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> datX(N), datY(N);
    for (auto& v : datX) v = dist(rng);
    for (auto& v : datY) v = dist(rng);
    bx.upload(ctx, datX.data(), sz);
    by.upload(ctx, datY.data(), sz);

    VkDescriptorSet ds1 = p1.allocDS(ctx);
    VkDescriptorSet ds2 = p2.allocDS(ctx);
    p1.bindBuffers(ctx, ds1, {&bx, &by, &bPart});
    p2.bindBuffers(ctx, ds2, {&bPart, &bRes});

    uint32_t pushN  = (uint32_t)N;
    uint32_t pushWg = nWg;

    std::vector<double> times;
    for (int r = 0; r < repeats + 3; r++) {
        VkCommandBuffer cb = ctx.beginCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.play, 0, 1, &ds1, 0, nullptr);
        vkCmdPushConstants(cb, p1.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pushN);
        vkCmdDispatch(cb, nWg, 1, 1);
        barrier(cb);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2.play, 0, 1, &ds2, 0, nullptr);
        vkCmdPushConstants(cb, p2.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pushWg);
        vkCmdDispatch(cb, 1, 1, 1);
        double ms = ctx.submitAndTime(cb);
        if (r >= 3) times.push_back(ms);
    }
    res.timeMs = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    res.minMs  = *std::min_element(times.begin(), times.end());
    res.maxMs  = *std::max_element(times.begin(), times.end());
    // 2N flops (N mul + N add)
    res.throughput = (res.timeMs > 0.0001) ? (2.0 * N) / (res.timeMs * 1e6) : 0.0;
    res.ok = true;

    bx.destroy(ctx); by.destroy(ctx); bPart.destroy(ctx); bRes.destroy(ctx);
    p1.destroy(ctx); p2.destroy(ctx);
    return res;
}

// ============================================================================
// 基准 4: SpMV CSR (GFLOPS)
// ============================================================================
BenchResult benchSpMV(VkCtx& ctx, int N, int repeats) {
    BenchResult res;
    res.name = "SpMV CSR (N=" + std::to_string(N/1000) + "k)";
    res.N = N; res.repeats = repeats; res.unit = "GFLOPS";

    // Build 1D Poisson matrix
    CsrMatrix A;
    A.buildPoisson1D((uint32_t)N);

    // spmv_csr.spv bindings (6 total):
    //   0: rowPtr, 1: colIdx, 2: values, 3: psi(x), 4: diag, 5: Apsi(y)
    // push constants: uint nCells
    Pipeline p;
    if (!p.create(ctx, "shaders/spmv_csr.spv", 6, 4)) {
        res.ok = false; res.note = "shader load failed"; return res;
    }

    auto hvFlags = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto storUse = VkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    // spmv_csr.spv binding layout: [0:rowPtr, 1:colIdx, 2:values, 3:psi, 4:diag, 5:Apsi_out]
    GpuBuf bRp, bCi, bVals, bX, bDiag, bY;
    bRp.create(ctx, (VkDeviceSize)(N+1)*sizeof(int32_t), storUse, hvFlags);
    bCi.create(ctx, (VkDeviceSize)A.nnz()*sizeof(int32_t), storUse, hvFlags);
    bVals.create(ctx, (VkDeviceSize)A.nnz()*sizeof(float), storUse, hvFlags);
    bX.create(ctx, (VkDeviceSize)N*sizeof(float), storUse, hvFlags);
    bDiag.create(ctx, (VkDeviceSize)N*sizeof(float), storUse, hvFlags);
    bY.create(ctx, (VkDeviceSize)N*sizeof(float), storUse, hvFlags);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xData(N);
    for (auto& v : xData) v = dist(rng);
    bRp.upload(ctx, A.rowPtr.data(), (VkDeviceSize)(N+1)*sizeof(int32_t));
    bCi.upload(ctx, A.colIdx.data(), (VkDeviceSize)A.nnz()*sizeof(int32_t));
    bVals.upload(ctx, A.vals.data(), (VkDeviceSize)A.nnz()*sizeof(float));
    bX.upload(ctx, xData.data(), (VkDeviceSize)N*sizeof(float));
    bDiag.upload(ctx, A.diag.data(), (VkDeviceSize)N*sizeof(float));

    VkDescriptorSet ds = p.allocDS(ctx);
    // binding order: 0:rowPtr, 1:colIdx, 2:values, 3:psi, 4:diag, 5:Apsi_out
    p.bindBuffers(ctx, ds, {&bRp, &bCi, &bVals, &bX, &bDiag, &bY});

    uint32_t pushN = (uint32_t)N;

    std::vector<double> times;
    for (int r = 0; r < repeats + 3; r++) {
        VkCommandBuffer cb = ctx.beginCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.play, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, p.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pushN);
        vkCmdDispatch(cb, ((uint32_t)N + 255) / 256, 1, 1);
        double ms = ctx.submitAndTime(cb);
        if (r >= 3) times.push_back(ms);
    }
    res.timeMs = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    res.minMs  = *std::min_element(times.begin(), times.end());
    res.maxMs  = *std::max_element(times.begin(), times.end());
    // 2 * nnz flops
    res.throughput = (res.timeMs > 0.0001) ? (2.0 * A.nnz()) / (res.timeMs * 1e6) : 0.0;
    res.ok = true;

    bRp.destroy(ctx); bCi.destroy(ctx); bVals.destroy(ctx);
    bX.destroy(ctx); bDiag.destroy(ctx); bY.destroy(ctx);
    p.destroy(ctx);
    return res;
}

// ============================================================================
// 基准 5: CPU BiCGStab 参考实现
// ============================================================================
struct CpuResult {
    bool     converged;
    uint32_t iters;
    float    resid;
    double   timeMs;
};

CpuResult cpuBicgstab(const CsrMatrix& A, const std::vector<float>& b,
                       float tol, uint32_t maxIter) {
    uint32_t n = A.n;
    std::vector<float> x(n, 0.0f), r(n), rt(n), p(n, 0.0f), v(n, 0.0f);
    std::vector<float> ph(n), s(n), sh(n), t(n);

    // 先运行一次取迭代数和残差，再重复计时求稳定时间
    // (对小N用循环重复以获得合理的ms级精度)
    auto t0 = Clock::now();
    constexpr int TIMING_REPS = 20;

    // r = b - A*x (x=0 -> r=b)
    bool conv = false;
    uint32_t it = 0;
    float res2_final = 0.0f;

    for (int rep = 0; rep < TIMING_REPS; rep++) {
    // reset state
    std::fill(x.begin(), x.end(), 0.0f);
    std::fill(p.begin(), p.end(), 0.0f);
    std::fill(v.begin(), v.end(), 0.0f);
    for (uint32_t i = 0; i < n; i++) r[i] = b[i];
    for (uint32_t i = 0; i < n; i++) rt[i] = r[i];
    float rho = 1.0f, alpha = 1.0f, omega = 1.0f;
    conv = false; it = 0;

    for (uint32_t iter = 0; iter < maxIter; iter++) {
        it++;
        float rho_new = 0.0f;
        for (uint32_t i = 0; i < n; i++) rho_new += rt[i] * r[i];
        float beta = (rho_new / rho) * (alpha / omega);
        for (uint32_t i = 0; i < n; i++) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        for (uint32_t i = 0; i < n; i++) ph[i] = (std::abs(A.diag[i]) > 1e-12f) ? p[i] / A.diag[i] : p[i];
        for (uint32_t i = 0; i < n; i++) {
            float sum = 0.0f;
            for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i+1]; j++)
                sum += A.vals[j] * ph[A.colIdx[j]];
            v[i] = sum;
        }
        float denom = 0.0f;
        for (uint32_t i = 0; i < n; i++) denom += rt[i] * v[i];
        if (std::abs(denom) < 1e-15f) break;
        alpha = rho_new / denom;
        for (uint32_t i = 0; i < n; i++) s[i] = r[i] - alpha * v[i];
        for (uint32_t i = 0; i < n; i++) sh[i] = (std::abs(A.diag[i]) > 1e-12f) ? s[i] / A.diag[i] : s[i];
        for (uint32_t i = 0; i < n; i++) {
            float sum = 0.0f;
            for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i+1]; j++)
                sum += A.vals[j] * sh[A.colIdx[j]];
            t[i] = sum;
        }
        float tdotS = 0.0f, tdotT = 0.0f;
        for (uint32_t i = 0; i < n; i++) { tdotS += t[i] * s[i]; tdotT += t[i] * t[i]; }
        if (std::abs(tdotT) < 1e-15f) break;
        omega = tdotS / tdotT;
        for (uint32_t i = 0; i < n; i++) x[i] += alpha * ph[i] + omega * sh[i];
        for (uint32_t i = 0; i < n; i++) r[i] = s[i] - omega * t[i];
        float res2 = 0.0f;
        for (uint32_t i = 0; i < n; i++) res2 += r[i] * r[i];
        if (std::sqrt(res2) < tol) { conv = true; break; }
        rho = rho_new;
    }
    // 最后一次rep保存残差
    res2_final = 0.0f;
    for (uint32_t i = 0; i < n; i++) res2_final += r[i] * r[i];
    } // end TIMING_REPS loop

    double tMs = std::chrono::duration_cast<Ms>(Clock::now() - t0).count() / TIMING_REPS;
    return {conv, it, std::sqrt(res2_final), tMs};
}

// ============================================================================
// 基准 6: GPU PBiCG Multi-dispatch 求解器
// ============================================================================
struct GpuSolveResult {
    bool     converged;
    uint32_t iters;
    float    resid;
    double   timeMs;
};

GpuSolveResult gpuBicgstab(VkCtx& ctx, const CsrMatrix& A,
                             const std::vector<float>& b,
                             float tol, uint32_t maxIter) {
    uint32_t N = A.n;
    uint32_t nWg = (N + 255) / 256;

    // Load pipelines with correct binding counts
    Pipeline pipeSteps, pipeSpmv, pipeReduce, pipeDot2;
    // pbicg_steps.spv: 9 bindings, 32 bytes push constant
    if (!pipeSteps.create(ctx,  "shaders/pbicg_steps.spv",     9, 32)) return {false, 0, 0.0f, 0.0};
    // pbicg_spmv.spv: 8 bindings, 20 bytes push constant
    if (!pipeSpmv.create(ctx,   "shaders/pbicg_spmv.spv",      8, 20)) return {false, 0, 0.0f, 0.0};
    // pbicg_reduce_dot.spv: 7 bindings, 8 bytes push constant
    if (!pipeReduce.create(ctx, "shaders/pbicg_reduce_dot.spv", 7, 8))  return {false, 0, 0.0f, 0.0};
    // blas_dot_pass2.spv: 2 bindings, 4 bytes push constant
    if (!pipeDot2.create(ctx,   "shaders/blas_dot_pass2.spv",   2, 4))  return {false, 0, 0.0f, 0.0};

    // Allocate buffers
    VkDeviceSize vecSz  = (VkDeviceSize)N * sizeof(float);
    VkDeviceSize rpSz   = (VkDeviceSize)(N + 1) * sizeof(int32_t);
    VkDeviceSize ciSz   = (VkDeviceSize)A.nnz() * sizeof(int32_t);
    VkDeviceSize valSz  = (VkDeviceSize)A.nnz() * sizeof(float);
    VkDeviceSize partSz = (VkDeviceSize)nWg * sizeof(float);
    auto hv = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto su = VkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    GpuBuf bufPsi, bufSrc, bufDiag, bufR, bufRt, bufP, bufV, bufS, bufT;
    GpuBuf bufRp, bufCi, bufVals, bufPart, bufDot;

    bufPsi.create(ctx, vecSz, su, hv);   bufSrc.create(ctx, vecSz, su, hv);
    bufDiag.create(ctx, vecSz, su, hv);  bufR.create(ctx, vecSz, su, hv);
    bufRt.create(ctx, vecSz, su, hv);    bufP.create(ctx, vecSz, su, hv);
    bufV.create(ctx, vecSz, su, hv);     bufS.create(ctx, vecSz, su, hv);
    bufT.create(ctx, vecSz, su, hv);
    bufRp.create(ctx, rpSz, su, hv);     bufCi.create(ctx, ciSz, su, hv);
    bufVals.create(ctx, valSz, su, hv);
    bufPart.create(ctx, partSz, su, hv);
    bufDot.create(ctx, sizeof(float), su, hv);

    // Initialize buffers
    std::vector<float> zero(N, 0.0f);
    bufPsi.upload(ctx, zero.data(), vecSz);
    bufSrc.upload(ctx, b.data(), vecSz);
    bufDiag.upload(ctx, A.diag.data(), vecSz);
    bufR.upload(ctx, zero.data(), vecSz);
    bufRt.upload(ctx, zero.data(), vecSz);
    bufP.upload(ctx, zero.data(), vecSz);
    bufV.upload(ctx, zero.data(), vecSz);
    bufS.upload(ctx, zero.data(), vecSz);
    bufT.upload(ctx, zero.data(), vecSz);
    bufRp.upload(ctx, A.rowPtr.data(), rpSz);
    bufCi.upload(ctx, A.colIdx.data(), ciSz);
    bufVals.upload(ctx, A.vals.data(), valSz);

    // Descriptor sets — binding order must match shader exactly
    // pbicg_steps: 0:psi, 1:source, 2:diag, 3:r, 4:r_tilde, 5:p, 6:v, 7:s, 8:t
    VkDescriptorSet dsSteps = pipeSteps.allocDS(ctx);
    pipeSteps.bindBuffers(ctx, dsSteps, {
        &bufPsi, &bufSrc, &bufDiag, &bufR, &bufRt, &bufP, &bufV, &bufS, &bufT
    });

    // pbicg_spmv: 0:p, 1:s, 2:v, 3:t, 4:rowPtr, 5:colIdx, 6:csrVals, 7:diag
    VkDescriptorSet dsSpmv = pipeSpmv.allocDS(ctx);
    pipeSpmv.bindBuffers(ctx, dsSpmv, {
        &bufP, &bufS, &bufV, &bufT, &bufRp, &bufCi, &bufVals, &bufDiag
    });

    // pbicg_reduce_dot: 0:r, 1:r_tilde, 2:v, 3:s, 4:t, 5:diag, 6:dotPart
    VkDescriptorSet dsReduce = pipeReduce.allocDS(ctx);
    pipeReduce.bindBuffers(ctx, dsReduce, {
        &bufR, &bufRt, &bufV, &bufS, &bufT, &bufDiag, &bufPart
    });

    // blas_dot_pass2: 0:partial, 1:result
    VkDescriptorSet dsDot2 = pipeDot2.allocDS(ctx);
    pipeDot2.bindBuffers(ctx, dsDot2, {&bufPart, &bufDot});

    // Push constant structs (matching actual shader layout)
    // pbicg_steps: {phase, initRtilde, n, _pad, alpha, omega, beta, diagMin}
    struct StepsPush {
        uint32_t phase;
        uint32_t initRtilde;
        uint32_t n;
        uint32_t _pad;
        float    alpha;
        float    omega;
        float    beta;
        float    diagMin;
    };
    // pbicg_spmv: {n, inputFlag, outputFlag, precondFlag, diagMin}
    struct SpmvPush {
        uint32_t n;
        uint32_t inputFlag;   // 0=p, 1=s
        uint32_t outputFlag;  // 0=v, 1=t
        uint32_t precondFlag; // 1=apply diag preconditioner
        float    diagMin;
    };
    // pbicg_reduce_dot: {n, mode}
    // modes: 0=<rt,r>, 1=<rt,v>, 2=<t,s>, 3=<t,t>, 4=sum|r|, 5=sum(r^2), 6=<t,s_orig>
    struct ReducePush { uint32_t n, mode; };

    // Helper: dispatch dot product (pass1 + barrier + pass2)
    auto dotDispatch = [&](uint32_t mode) -> float {
        uint32_t np = nWg;
        ReducePush rp{N, mode};
        VkCommandBuffer cb = ctx.beginCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeReduce.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeReduce.play, 0, 1, &dsReduce, 0, nullptr);
        vkCmdPushConstants(cb, pipeReduce.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
        vkCmdDispatch(cb, nWg, 1, 1);
        barrier(cb);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDot2.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDot2.play, 0, 1, &dsDot2, 0, nullptr);
        vkCmdPushConstants(cb, pipeDot2.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &np);
        vkCmdDispatch(cb, 1, 1, 1);
        ctx.submitAndTime(cb);
        float val = 0.0f;
        bufDot.download(ctx, &val, sizeof(float));
        return val;
    };

    // Helper: dispatch pbicg_steps
    auto stepsDispatch = [&](uint32_t phase, uint32_t initRtilde,
                              float alpha, float omega, float beta) {
        StepsPush pp{phase, initRtilde, N, 0u, alpha, omega, beta, 1e-12f};
        VkCommandBuffer cb = ctx.beginCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSteps.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSteps.play, 0, 1, &dsSteps, 0, nullptr);
        vkCmdPushConstants(cb, pipeSteps.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
        vkCmdDispatch(cb, nWg, 1, 1);
        ctx.submitAndTime(cb);
    };

    // Helper: dispatch pbicg_spmv
    auto spmvDispatch = [&](uint32_t inputFlag, uint32_t outputFlag, uint32_t precondFlag) {
        SpmvPush sp{N, inputFlag, outputFlag, precondFlag, 1e-12f};
        VkCommandBuffer cb = ctx.beginCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSpmv.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSpmv.play, 0, 1, &dsSpmv, 0, nullptr);
        vkCmdPushConstants(cb, pipeSpmv.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
        vkCmdDispatch(cb, nWg, 1, 1);
        ctx.submitAndTime(cb);
    };

    auto t0 = Clock::now();
    bool     converged = false;
    uint32_t iters     = 0;
    float    finalResid = 1.0f;
    float    rho = 1.0f, alpha_v = 1.0f, omega_v = 1.0f;

    // ===== INIT: r = source - A*psi (psi=0 so r=source) =====
    // Phase 6: copy psi(=0) → p  (so SpMV reads p as proxy for psi)
    stepsDispatch(6, 0, 0.0f, 0.0f, 0.0f);
    // SpMV: v = A*p (= A*psi = 0)
    spmvDispatch(0, 0, 0);  // inputFlag=0(p), outputFlag=0(v), precondFlag=0
    // Phase 0: r = source - v (=source);  initRtilde=1 → r_tilde = r
    stepsDispatch(0, 1, 0.0f, 0.0f, 0.0f);

    // Check initial residual
    {
        float rs2 = dotDispatch(5);  // sum(r^2)
        finalResid = std::sqrt(std::abs(rs2));
        if (finalResid < tol) { converged = true; }
    }

    for (uint32_t it = 0; it < maxIter && !converged; it++) {
        // (a) rho_new = <r_tilde, r>  [mode 0]
        float rho_new = dotDispatch(0);
        if (std::abs(rho_new) < 1e-15f) break;

        // (b) beta = (rho_new/rho) * (alpha/omega)
        float beta_v = (rho_new / rho) * (alpha_v / omega_v);

        // (c) Phase 1: p = r + beta*(p - omega*v)
        stepsDispatch(1, 0, alpha_v, omega_v, beta_v);

        // (d) Phase 2: p /= diag  (in-place diagonal preconditioner)
        stepsDispatch(2, 0, 0.0f, 0.0f, 0.0f);

        // (e) SpMV: v = A*p_hat  (p holds p_hat after phase 2)
        spmvDispatch(0, 0, 0);  // input=p, output=v, precond=0

        // (f) alpha = rho_new / <r_tilde, v>  [mode 1]
        float rtv = dotDispatch(1);
        if (std::abs(rtv) < 1e-15f) break;
        alpha_v = rho_new / rtv;

        // (g) Phase 3: s = r - alpha*v
        stepsDispatch(3, 0, alpha_v, 0.0f, 0.0f);

        // (h) SpMV: t = A*(s/diag) — inline preconditioner on s (s NOT modified)
        spmvDispatch(1, 1, 1);  // input=s, output=t, precond=1 (inline s/diag)

        // (i) omega = <t, s> / <t, t>  [mode 2 / mode 3]
        //     s is the ORIGINAL s (not modified by SpMV)
        float tdotS = dotDispatch(2);  // <t, s>  (s = original s = r - alpha*v)
        float tdotT = dotDispatch(3);  // <t, t>
        if (std::abs(tdotT) < 1e-15f) break;
        omega_v = tdotS / tdotT;

        // (j) Phase 5: psi += alpha*p_hat + omega*(s/diag);  r = s - omega*t
        //     p holds p_hat, s holds original s; phase 5 does s_hat=s/diag inline
        stepsDispatch(5, 0, alpha_v, omega_v, 0.0f);

        // (k) Phase 7: restore p from in-place precond (p *= diag)
        //     Needed so next iteration's phase 1 uses unpreconditioned p
        stepsDispatch(7, 0, 0.0f, 0.0f, 0.0f);

        // (l) Residual norm: mode 5 = sum(r^2)
        float rs2 = dotDispatch(5);
        finalResid = std::sqrt(std::abs(rs2));
        iters = it + 1;
        if (finalResid < tol) { converged = true; break; }

        rho = rho_new;
    }

    double tMs = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

    // Cleanup
    bufPsi.destroy(ctx); bufSrc.destroy(ctx);  bufDiag.destroy(ctx);
    bufR.destroy(ctx);   bufRt.destroy(ctx);   bufP.destroy(ctx);
    bufV.destroy(ctx);   bufS.destroy(ctx);    bufT.destroy(ctx);
    bufRp.destroy(ctx);  bufCi.destroy(ctx);   bufVals.destroy(ctx);
    bufPart.destroy(ctx); bufDot.destroy(ctx);
    pipeSteps.destroy(ctx); pipeSpmv.destroy(ctx);
    pipeReduce.destroy(ctx); pipeDot2.destroy(ctx);

    return {converged, iters, finalResid, tMs};
}

// ============================================================================
// JSON报告输出
// ============================================================================
static void writeJson(const std::string& path, const VkCtx& ctx,
                      const std::vector<BenchResult>& blas,
                      const std::vector<std::tuple<int,CpuResult,GpuSolveResult>>& solver) {
    std::ofstream f(path);
    auto ts = [](){
        auto now = std::chrono::system_clock::now();
        auto tt  = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << std::put_time(std::localtime(&tt), "%Y-%m-%d %H:%M:%S");
        return ss.str();
    };

    f << "{\n"
      << "  \"timestamp\": \"" << ts() << "\",\n"
      << "  \"device\": {\n"
      << "    \"name\": \"" << ctx.info.name << "\",\n"
      << "    \"vram_mb\": " << ctx.info.vramBytes / (1024*1024) << ",\n"
      << "    \"subgroup_size\": " << ctx.info.subgroupSize << ",\n"
      << "    \"max_wg_invocations\": " << ctx.info.maxComputeWorkGroupInvocations << "\n"
      << "  },\n"
      << "  \"blas_benchmarks\": [\n";

    for (size_t i = 0; i < blas.size(); i++) {
        const auto& r = blas[i];
        f << "    {\"name\": \"" << r.name << "\","
          << " \"time_ms\": " << std::fixed << std::setprecision(4) << r.timeMs << ","
          << " \"throughput\": " << std::setprecision(2) << r.throughput << ","
          << " \"unit\": \"" << r.unit << "\","
          << " \"N\": " << r.N << "}";
        if (i + 1 < blas.size()) f << ",";
        f << "\n";
    }
    f << "  ],\n"
      << "  \"solver_benchmarks\": [\n";

    for (size_t i = 0; i < solver.size(); i++) {
        const auto& [N, cpu, gpu] = solver[i];
        f << "    {"
          << "\"N\": " << N << ","
          << " \"cpu_iters\": " << cpu.iters << ","
          << " \"cpu_resid\": " << cpu.resid << ","
          << " \"cpu_time_ms\": " << std::setprecision(3) << cpu.timeMs << ","
          << " \"gpu_iters\": " << gpu.iters << ","
          << " \"gpu_resid\": " << gpu.resid << ","
          << " \"gpu_time_ms\": " << gpu.timeMs << ","
          << " \"speedup\": " << (gpu.timeMs > 0 ? cpu.timeMs / gpu.timeMs : 0.0) << "}";
        if (i + 1 < solver.size()) f << ",";
        f << "\n";
    }
    f << "  ]\n}\n";
}

// ============================================================================
// MAIN
// ============================================================================
int main(int argc, char** argv) {
    // 解析命令行
    bool quickMode = false;
    bool jsonReport = true;
    for (int i = 1; i < argc; i++) {
        std::string arg(argv[i]);
        if (arg == "--quick")      quickMode = true;
        if (arg == "--no-report")  jsonReport = false;
    }

    // 初始化Vulkan
    VkCtx ctx;
    if (!ctx.init()) {
        std::cerr << "Vulkan initialization failed!\n";
        return 1;
    }

    // ===== 打印设备信息 =====
    printHeader("VulkanPCG GPU Performance Benchmark");

    const char* devType = "Unknown";
    switch (ctx.props.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   devType = "Discrete GPU";   break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: devType = "Integrated GPU"; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    devType = "Virtual GPU";    break;
        default: break;
    }

    std::cout << "\n" << CLR_BOLD << "Device Info:" << CLR_RESET << "\n";
    std::cout << "  Name        : " << CLR_GREEN << ctx.info.name << CLR_RESET << "\n";
    std::cout << "  Type        : " << devType << "\n";
    std::cout << "  VRAM        : " << (ctx.info.vramBytes / (1024*1024)) << " MB\n";
    std::cout << "  Subgroup sz : " << ctx.info.subgroupSize << "\n";
    std::cout << "  Max WG Inv  : " << ctx.info.maxComputeWorkGroupInvocations << "\n";
    std::cout << "  API         : Vulkan 1.2\n";

    // ===== BLAS基准测试 =====
    printHeader("Section 1: BLAS Kernel Performance");
    std::cout << std::left << std::setw(36) << "Benchmark"
              << " | " << std::setw(14) << "Avg Time"
              << " | " << std::setw(14) << "Throughput" << "\n";
    std::cout << std::string(72, '-') << "\n";

    std::vector<BenchResult> blasResults;
    int warmup = quickMode ? 1 : 3;
    int reps   = quickMode ? 3 : 8;

    // Copy 测试: 多规模
    for (int N : {128*1024, 512*1024, 2*1024*1024}) {
        auto r = benchBlasCopy(ctx, N, reps);
        blasResults.push_back(r);
        printBench(r);
    }
    // Axpy 测试
    for (int N : {512*1024, 2*1024*1024}) {
        auto r = benchBlasAxpy(ctx, N, reps);
        blasResults.push_back(r);
        printBench(r);
    }
    // Dot 测试
    for (int N : {256*1024, 1024*1024}) {
        auto r = benchDot(ctx, N, reps);
        blasResults.push_back(r);
        printBench(r);
    }
    // SpMV 测试
    for (int N : {10000, 50000, 100000}) {
        auto r = benchSpMV(ctx, N, reps);
        blasResults.push_back(r);
        printBench(r);
    }

    // ===== 求解器基准测试 =====
    printHeader("Section 2: Solver Performance (CPU vs GPU BiCGStab)");
    std::cout << std::left
              << std::setw(6)  << "N"
              << " | " << std::setw(8)  << "CPU_iter"
              << " | " << std::setw(10) << "CPU_time"
              << " | " << std::setw(8)  << "GPU_iter"
              << " | " << std::setw(10) << "GPU_time"
              << " | " << std::setw(8)  << "Speedup"
              << " | " << "Status\n";
    std::cout << std::string(72, '-') << "\n";

    std::vector<std::tuple<int,CpuResult,GpuSolveResult>> solverResults;
    float tol = 1e-4f;
    uint32_t maxIter = 2000;

    std::vector<int> solverSizes = quickMode
        ? std::vector<int>{64, 128, 256}
        : std::vector<int>{64, 128, 256, 512, 1024};

    for (int N : solverSizes) {
        CsrMatrix A;
        A.buildPoisson1D((uint32_t)N);
        std::vector<float> b((size_t)N, 1.0f);

        auto cpu = cpuBicgstab(A, b, tol, maxIter);
        auto gpu = gpuBicgstab(ctx, A, b, tol, maxIter);

        double speedup = (gpu.timeMs > 0) ? cpu.timeMs / gpu.timeMs : 0.0;
        const char* statusClr = (gpu.converged) ? CLR_GREEN : CLR_RED;
        const char* statusStr = gpu.converged ? "PASS" : "FAIL";

        std::cout << std::left
                  << std::setw(6)  << N
                  << " | " << std::setw(8)  << cpu.iters
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(7) << cpu.timeMs << " ms"
                  << " | " << std::left << std::setw(8) << gpu.iters
                  << " | " << std::right << std::setw(7) << gpu.timeMs << " ms"
                  << " | " << std::setw(6) << std::setprecision(2) << speedup << "x"
                  << " | " << statusClr << statusStr << CLR_RESET << "\n";

        solverResults.emplace_back(N, cpu, gpu);
    }

    // ===== 汇总 =====
    printHeader("Summary");
    {
        // Peak BLAS bandwidth
        double peakBW = 0.0;
        for (auto& r : blasResults) {
            if (r.unit == "GB/s") peakBW = std::max(peakBW, r.throughput);
        }
        // Peak GFLOPS
        double peakFlops = 0.0;
        for (auto& r : blasResults) {
            if (r.unit == "GFLOPS") peakFlops = std::max(peakFlops, r.throughput);
        }
        std::cout << "  Peak Memory Bandwidth : " << CLR_GREEN << std::fixed
                  << std::setprecision(1) << peakBW << " GB/s" << CLR_RESET << "\n";
        std::cout << "  Peak Compute Perf     : " << CLR_GREEN
                  << peakFlops << " GFLOPS" << CLR_RESET << "\n";

        int gpuPass = 0, gpuFail = 0;
        for (auto& [N, cpu, gpu] : solverResults) {
            if (gpu.converged) gpuPass++; else gpuFail++;
        }
        std::cout << "  Solver Tests          : "
                  << CLR_GREEN << gpuPass << " PASS" << CLR_RESET
                  << " / "
                  << (gpuFail > 0 ? CLR_RED : "") << gpuFail << " FAIL"
                  << (gpuFail > 0 ? CLR_RESET : "") << "\n";
    }

    // 写JSON报告
    if (jsonReport) {
        writeJson("benchmark_results.json", ctx, blasResults, solverResults);
        std::cout << "\n  " << CLR_CYAN << "Report: benchmark_results.json" << CLR_RESET << "\n";
    }

    ctx.cleanup();
    return 0;
}

// ============================================================================
// BUILD INSTRUCTIONS (run from build_standalone/ directory)
// ============================================================================
//
// Option A: CMake (recommended)
//   In CMakeLists.txt, add target:
//     add_executable(benchmarkGPU ../benchmarkGPU.C)
//     target_link_libraries(benchmarkGPU ${Vulkan_LIBRARIES})
//
// Option B: Manual MinGW (from build_standalone/):
//   c++ -O2 -DNDEBUG -DWIN32 -std=c++17 \
//       -I"E:/VulkanSDK/1.4.341.1/include" \
//       -c ../benchmarkGPU.C -o benchmarkGPU.C.obj
//   c++ -O2 -o benchmarkGPU.exe benchmarkGPU.C.obj \
//       -L"E:/VulkanSDK/1.4.341.1/Lib" -lvulkan-1
//
// Run (from build_standalone/):
//   ./benchmarkGPU.exe             # full benchmark
//   ./benchmarkGPU.exe --quick     # quick mode (fewer repeats, smaller sizes)
//   ./benchmarkGPU.exe --no-report # skip JSON output
