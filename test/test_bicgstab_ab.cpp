/*---------------------------------------------------------------------------*\
  Standalone BiCGStab A/B Test — No external dependency
  Numerical Consistency: CPU BiCGStab vs GPU (pbicg_kernel.comp)

  This test:
  1. Generates CSR sparse matrices (1D Poisson, random sparse)
  2. Runs a standalone CPU BiCGStab (mirrors standard PBiCGStab exactly)
  3. Runs a GPU BiCGStab via raw Vulkan (loads pbicg_kernel.spv)
  4. Compares: convergence, iterations, residuals, solution vector L2 diff

  Build: add to CMakeLists.txt as standalone test target
  Run:   ./testBiCGStab_AB [options]
    -n <N>         Number of cells (default: 1000)
    -tol <T>       Tolerance (default: 1e-7)
    -maxIter <M>   Max iterations (default: 1000)
    -v             Verbose

\*---------------------------------------------------------------------------*/

#define NOMINMAX
#include <vulkan/vulkan.h>

#ifdef _WIN32
    #define VK_USE_PLATFORM_WIN32_KHR
    #include <windows.h>
#endif

#include <vector>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <random>
#include <chrono>
#include <algorithm>
#include <cstdint>

// ============================================================================
// Raw Vulkan Context (minimal, no external dependency)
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

        if (vkCreateInstance(&instInfo, nullptr, &instance) != VK_SUCCESS)
            return false;

        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        if (count == 0) return false;

        std::vector<VkPhysicalDevice> devs(count);
        vkEnumeratePhysicalDevices(instance, &count, devs.data());

        for (auto& d : devs) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) gpu = d;
            if (!gpu) gpu = d;
        }

        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qfps(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, qfps.data());

        for (uint32_t i = 0; i < qcount; i++) {
            if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfi = i; break;
            }
        }

        float pri = 1.0f;
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = qfi;
        qi.queueCount = 1;
        qi.pQueuePriorities = &pri;

        VkPhysicalDeviceFeatures features{};

        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.pEnabledFeatures = &features;

        if (vkCreateDevice(gpu, &di, nullptr, &device) != VK_SUCCESS)
            return false;

        vkGetDeviceQueue(device, qfi, 0, &queue);

        VkCommandPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        ci.queueFamilyIndex = qfi;
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

        if (vkCreateCommandPool(device, &ci, nullptr, &cmdPool) != VK_SUCCESS)
            return false;

        valid = true;

        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(gpu, &p);
        std::cout << "  GPU: " << p.deviceName << "\n";

        return true;
    }

    void destroy() {
        if (device) { vkDeviceWaitIdle(device); vkDestroyDevice(device, nullptr); }
        if (instance) vkDestroyInstance(instance, nullptr);
        valid = false;
    }

    static int findType(VkPhysicalDevice gpu, uint32_t bits, VkMemoryPropertyFlags flags) {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
                return (int)i;
        }
        return -1;
    }

    VkCommandBuffer cmd() {
        VkCommandBuffer cb;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmdPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &ai, &cb);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        return cb;
    }

    bool submit(VkCommandBuffer cb) {
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkDeviceWaitIdle(device);
        vkFreeCommandBuffers(device, cmdPool, 1, &cb);
        return true;
    }
};

// ============================================================================
// GPU Buffer
// ============================================================================
struct GpuBuf {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize sz = 0;
    void* mapped = nullptr;

    bool create(VkCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags) {
        sz = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size; bi.usage = usage;
        if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx.device, buf, &mr);

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = (uint32_t)ctx.findType(ctx.gpu, mr.memoryTypeBits, flags);

        if (vkAllocateMemory(ctx.device, &ai, nullptr, &mem) != VK_SUCCESS) {
            vkDestroyBuffer(ctx.device, buf, nullptr); return false;
        }
        vkBindBufferMemory(ctx.device, buf, mem, 0);

        if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            vkMapMemory(ctx.device, mem, 0, size, 0, &mapped);
        }
        return true;
    }

    void upload(const void* data, VkDeviceSize size) {
        if (mapped) { memcpy(mapped, data, size); return; }
    }

    void download(void* data, VkDeviceSize size) {
        if (mapped) { memcpy(data, mapped, size); return; }
    }

    void destroy(VkDevice dev) {
        if (mapped) vkUnmapMemory(dev, mem);
        if (mem) vkFreeMemory(dev, mem, nullptr);
        if (buf) vkDestroyBuffer(dev, buf, nullptr);
        mem = VK_NULL_HANDLE; buf = VK_NULL_HANDLE; mapped = nullptr; sz = 0;
    }
};

// ============================================================================
// CSR Matrix Generators
// ============================================================================
struct CsrMatrix {
    uint32_t n;
    uint32_t nnz;
    std::vector<int> rowPtr;
    std::vector<int> colIdx;
    std::vector<float> values;
    std::vector<float> diag;
    std::vector<float> source;
};

// 1D Poisson-like (non-symmetric via asymmetric perturbation)
CsrMatrix makePoisson1D(uint32_t n) {
    CsrMatrix m;
    m.n = n;
    m.rowPtr.resize(n + 1);
    m.diag.resize(n);
    m.source.resize(n);

    // First pass: count nnz
    uint32_t nnz = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (i > 0) nnz++;
        nnz++; // diagonal
        if (i < n - 1) nnz++;
    }
    m.nnz = nnz;
    m.colIdx.resize(nnz);
    m.values.resize(nnz);

    uint32_t idx = 0;
    for (uint32_t i = 0; i < n; i++) {
        m.rowPtr[i] = idx;
        m.diag[i] = 2.0f;

        if (i > 0) {
            m.colIdx[idx] = i - 1;
            m.values[idx] = -0.9f; // asymmetric: lower = -0.9
            idx++;
            m.diag[i] += 0.1f;    // compensate
        }
        m.colIdx[idx] = i;
        m.values[idx] = m.diag[i];
        idx++;
        if (i < n - 1) {
            m.colIdx[idx] = i + 1;
            m.values[idx] = -1.0f; // upper = -1.0
            idx++;
        }

        float x = (float)i / (float)(n - 1);
        m.source[i] = std::sin(2.0f * 3.14159265358979f * x);
    }
    m.rowPtr[n] = idx;
    return m;
}

// Random sparse non-symmetric
CsrMatrix makeRandomSparse(uint32_t n, uint32_t avgNnz, uint32_t seed = 42) {
    CsrMatrix m;
    m.n = n;
    m.diag.resize(n);
    m.source.resize(n);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> colDist(0, (int)(n - 1));
    std::uniform_real_distribution<float> valDist(-1.0f, 1.0f);

    // Build rows
    std::vector<std::vector<std::pair<int, float>>> rows(n);
    for (uint32_t i = 0; i < n; i++) {
        rows[i].emplace_back((int)i, 0.0f); // diagonal placeholder
        for (uint32_t j = 0; j < avgNnz - 1; j++) {
            int c = colDist(rng);
            bool dup = false;
            for (auto& p : rows[i]) if (p.first == c) { dup = true; break; }
            if (!dup) rows[i].emplace_back(c, valDist(rng));
        }
        std::sort(rows[i].begin(), rows[i].end());
    }

    // Count nnz
    uint32_t nnz = 0;
    for (auto& r : rows) nnz += r.size();
    m.nnz = nnz;
    m.rowPtr.resize(n + 1);
    m.colIdx.resize(nnz);
    m.values.resize(nnz);

    uint32_t idx = 0;
    for (uint32_t i = 0; i < n; i++) {
        m.rowPtr[i] = idx;
        float offDiagSum = 0.0f;
        for (auto& [c, v] : rows[i]) {
            m.colIdx[idx] = c;
            if (c == (int)i) {
                for (auto& [c2, v2] : rows[i])
                    if (c2 != (int)i) offDiagSum += std::abs(v2);
                float d = offDiagSum * 1.5f + 1.0f;
                m.values[idx] = d;
                m.diag[i] = d;
            } else {
                m.values[idx] = v;
            }
            idx++;
        }
    }
    m.rowPtr[n] = idx;

    for (uint32_t i = 0; i < n; i++)
        m.source[i] = valDist(rng) * 2.0f;

    return m;
}

// ============================================================================
// CPU BiCGStab (mirrors standard PBiCGStab::scalarSolve exactly)
// ============================================================================
struct CpuResult {
    bool     converged;
    uint32_t iterations;
    float    initialResidual;
    float    finalResidual;
};

void cpu_spmv(const CsrMatrix& A, const float* x, float* y) {
    for (uint32_t i = 0; i < A.n; i++) {
        float s = 0.0f;
        for (int j = A.rowPtr[i]; j < A.rowPtr[i + 1]; j++)
            s += A.values[j] * x[A.colIdx[j]];
        y[i] = s;
    }
}

void cpu_precond(const CsrMatrix& A, float* x, float diagMin) {
    for (uint32_t i = 0; i < A.n; i++) {
        float d = A.diag[i];
        if (std::abs(d) < diagMin)
            d = diagMin * (d >= 0.0f ? 1.0f : -1.0f);
        x[i] /= d;
    }
}

float cpu_normFactor(const float* src, uint32_t n) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < n; i++) mx = std::max(mx, std::abs(src[i]));
    return (mx < 1e-15f) ? 1.0f : mx;
}

float cpu_gSumMag(const float* r, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; i++) s += std::abs(r[i]);
    return s;
}

float cpu_dot(const float* a, const float* b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

CpuResult cpu_bicgstab(const CsrMatrix& A, float* psi, float tol, uint32_t maxIter, float diagMin) {
    CpuResult res = {false, 0, 0.0f, 0.0f};
    uint32_t n = A.n;

    std::vector<float> yA(n), rA(n), AyA(n), sA(n), zA(n), tA(n);

    // r = source - A*psi
    cpu_spmv(A, psi, yA.data());
    for (uint32_t i = 0; i < n; i++) rA[i] = A.source[i] - yA[i];

    float normFactor = cpu_normFactor(A.source.data(), n);
    res.initialResidual = cpu_gSumMag(rA.data(), n) / normFactor;
    res.finalResidual = res.initialResidual;

    if (res.finalResidual >= tol) {
        std::vector<float> rA0(rA.begin(), rA.end()); // r_tilde = r (fixed)
        float rA0rA = 0.0f, alpha = 0.0f, omega = 0.0f;

        uint32_t iter = 0;
        do {
            float rA0rAold = rA0rA;
            rA0rA = cpu_dot(rA0.data(), rA.data(), n);

            if (std::abs(rA0rA) / normFactor < 1e-30f) break;

            // p = r + beta*(p - omega*AyA)
            // Note: first iter, AyA=0 so p = r
            if (iter == 0) {
                for (uint32_t i = 0; i < n; i++) yA[i] = rA[i];
            } else {
                if (std::abs(omega) / normFactor < 1e-30f) break;
                float beta = (rA0rA / rA0rAold) * (alpha / omega);
                for (uint32_t i = 0; i < n; i++)
                    yA[i] = rA[i] + beta * (yA[i] - omega * AyA[i]);
            }

            // p_hat = M^-1 * p
            cpu_precond(A, yA.data(), diagMin);

            // AyA = A * p_hat
            cpu_spmv(A, yA.data(), AyA.data());

            float rA0AyA = cpu_dot(rA0.data(), AyA.data(), n);
            alpha = rA0rA / rA0AyA;

            // s = r - alpha*AyA
            for (uint32_t i = 0; i < n; i++) sA[i] = rA[i] - alpha * AyA[i];

            // Check s for convergence
            float sRes = cpu_gSumMag(sA.data(), n) / normFactor;
            if (sRes < tol) {
                for (uint32_t i = 0; i < n; i++) psi[i] += alpha * yA[i];
                res.finalResidual = sRes;
                res.iterations = iter + 1;
                res.converged = true;
                break;
            }

            // s_hat = M^-1 * s
            cpu_precond(A, sA.data(), diagMin);

            // t = A * s_hat
            cpu_spmv(A, sA.data(), tA.data());

            float tAtA = cpu_dot(tA.data(), tA.data(), n);
            omega = cpu_dot(tA.data(), sA.data(), n) / tAtA;

            // Update psi and r
            for (uint32_t i = 0; i < n; i++) {
                psi[i] += alpha * yA[i] + omega * sA[i];
                rA[i] = sA[i] - omega * tA[i];
            }

            res.finalResidual = cpu_gSumMag(rA.data(), n) / normFactor;
            res.iterations = iter + 1;

            if (res.finalResidual < tol) { res.converged = true; break; }

        } while (++iter < maxIter);
    } else {
        res.converged = true;
    }

    return res;
}

// ============================================================================
// GPU BiCGStab — Multi-Dispatch CPU-controlled loop
//
// Architecture:
//   - pbicg_spmv.comp      : CSR SpMV (p→v or s→t)
//   - pbicg_steps.comp     : vector updates (init r/r_tilde, p-update, precond,
//                            s-update, psi+r update, copy psi→p)
//   - pbicg_reduce_dot.comp: partial dot product (Pass 1, nWg partial sums)
//   - blas_dot_pass2.comp  : final reduce partial sums → scalar (Pass 2, 1 WG)
//
// Cross-WG synchronization is handled entirely by Vulkan pipeline barriers
// between dispatches — no spin-wait loops inside shaders.
// ============================================================================

struct GpuResult {
    bool     converged;
    uint32_t iterations;
    float    initialResidual;
    float    finalResidual;
};

// -------------------------------------------------------
// Helper: load SPIR-V from file
// -------------------------------------------------------
static std::vector<uint32_t> loadSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = f.tellg();
    f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read(reinterpret_cast<char*>(code.data()), sz);
    return code;
}

// -------------------------------------------------------
// Helper: create compute pipeline from SPIR-V code
// -------------------------------------------------------
struct Pipeline {
    VkShaderModule      mod     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl   = VK_NULL_HANDLE;
    VkPipelineLayout    layout  = VK_NULL_HANDLE;
    VkPipeline          pipe    = VK_NULL_HANDLE;

    bool create(VkDevice dev, const std::vector<uint32_t>& code,
                uint32_t nBindings, uint32_t pcBytes)
    {
        VkShaderModuleCreateInfo smi{};
        smi.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = code.size() * 4;
        smi.pCode    = code.data();
        if (vkCreateShaderModule(dev, &smi, nullptr, &mod) != VK_SUCCESS) return false;

        std::vector<VkDescriptorSetLayoutBinding> binds(nBindings);
        for (uint32_t i = 0; i < nBindings; i++) {
            binds[i].binding         = i;
            binds[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = nBindings;
        dslci.pBindings    = binds.data();
        if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.size       = pcBytes;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &dsl;
        plci.pushConstantRangeCount = (pcBytes > 0) ? 1 : 0;
        plci.pPushConstantRanges    = (pcBytes > 0) ? &pcr : nullptr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &layout) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType              = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType        = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage        = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module       = mod;
        cpci.stage.pName        = "main";
        cpci.layout             = layout;
        return vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS;
    }

    void destroy(VkDevice dev) {
        if (pipe)   vkDestroyPipeline(dev, pipe, nullptr);
        if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
        if (dsl)    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (mod)    vkDestroyShaderModule(dev, mod, nullptr);
        pipe = VK_NULL_HANDLE; layout = VK_NULL_HANDLE;
        dsl  = VK_NULL_HANDLE; mod    = VK_NULL_HANDLE;
    }
};

// -------------------------------------------------------
// Helper: allocate descriptor set for a Pipeline
// -------------------------------------------------------
static VkDescriptorSet allocDs(VkDevice dev, VkDescriptorPool pool, VkDescriptorSetLayout dsl)
{
    VkDescriptorSetAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool     = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts        = &dsl;
    VkDescriptorSet ds;
    vkAllocateDescriptorSets(dev, &ai, &ds);
    return ds;
}

// -------------------------------------------------------
// Helper: write N storage buffer bindings to a descriptor set
// -------------------------------------------------------
static void writeDs(VkDevice dev, VkDescriptorSet ds,
                    const std::vector<VkDescriptorBufferInfo>& infos)
{
    uint32_t n = (uint32_t)infos.size();
    std::vector<VkWriteDescriptorSet> wd(n);
    for (uint32_t i = 0; i < n; i++) {
        wd[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wd[i].dstSet          = ds;
        wd[i].dstBinding      = i;
        wd[i].descriptorCount = 1;
        wd[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wd[i].pBufferInfo     = &infos[i];
    }
    vkUpdateDescriptorSets(dev, n, wd.data(), 0, nullptr);
}

// -------------------------------------------------------
// Compute → Compute pipeline barrier (reused many times)
// -------------------------------------------------------
static void barrierCompute(VkCommandBuffer cb)
{
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

// -------------------------------------------------------
// Transfer → Compute pipeline barrier
// -------------------------------------------------------
static void barrierTransferToCompute(VkCommandBuffer cb)
{
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

// -------------------------------------------------------
// Push constants for each shader
// -------------------------------------------------------
// pbicg_reduce_dot.comp: {n, mode}  (8 bytes)
struct PcReduceDot { uint32_t n; uint32_t mode; };

// pbicg_steps.comp: {phase, initRtilde, n, _pad, alpha, omega, beta, diagMin}  (32 bytes)
struct PcSteps {
    uint32_t phase;
    uint32_t initRtilde;
    uint32_t n;
    uint32_t _pad;
    float    alpha;
    float    omega;
    float    beta;
    float    diagMin;
};

// pbicg_spmv.comp: {n, inputFlag, outputFlag, _pad}  (16 bytes)
struct PcSpmv { uint32_t n; uint32_t inputFlag; uint32_t outputFlag; uint32_t _pad; };

// blas_dot_pass2.comp: {nPartial}  (4 bytes)
struct PcPass2 { uint32_t nPartial; };

// -------------------------------------------------------
// Main GPU BiCGStab implementation
// -------------------------------------------------------
GpuResult gpu_bicgstab(
    VkCtx& ctx, const CsrMatrix& A, float* psi,
    float tol, uint32_t maxIter, float diagMin, bool verbose)
{
    GpuResult res = {false, 0, 0.0f, 0.0f};
    uint32_t n   = A.n;
    uint32_t nnz = A.nnz;
    uint32_t nWg = (n + 255u) / 256u;

    // ---- Load SPIR-V ----
    auto codeSteps    = loadSpv("shaders/pbicg_steps.spv");
    auto codeSpmv     = loadSpv("shaders/pbicg_spmv.spv");
    auto codeRedDot   = loadSpv("shaders/pbicg_reduce_dot.spv");
    auto codePass2    = loadSpv("shaders/blas_dot_pass2.spv");

    if (codeSteps.empty() || codeSpmv.empty() || codeRedDot.empty() || codePass2.empty()) {
        std::cerr << "    ERROR: one or more SPIR-V files not found\n";
        return res;
    }
    if (verbose) {
        std::cout << "    SPIR-V sizes: steps=" << codeSteps.size()*4
                  << " spmv=" << codeSpmv.size()*4
                  << " redDot=" << codeRedDot.size()*4
                  << " pass2=" << codePass2.size()*4 << " bytes\n";
    }

    // ---- Create Pipelines ----
    // pbicg_steps: 9 bindings, 32-byte PC
    // pbicg_spmv:  7 bindings, 16-byte PC
    // pbicg_reduce_dot: 6 bindings, 8-byte PC
    // blas_dot_pass2:   2 bindings, 4-byte PC
    Pipeline pipSteps, pipSpmv, pipRedDot, pipPass2;
    if (!pipSteps.create(ctx.device,  codeSteps,  9, sizeof(PcSteps))) {
        std::cerr << "    ERROR: pipSteps creation failed\n";  return res;
    }
    if (!pipSpmv.create(ctx.device,   codeSpmv,   7, sizeof(PcSpmv))) {
        std::cerr << "    ERROR: pipSpmv creation failed\n";   goto cleanup;
    }
    if (!pipRedDot.create(ctx.device, codeRedDot,  6, sizeof(PcReduceDot))) {
        std::cerr << "    ERROR: pipRedDot creation failed\n"; goto cleanup;
    }
    if (!pipPass2.create(ctx.device,  codePass2,   2, sizeof(PcPass2))) {
        std::cerr << "    ERROR: pipPass2 creation failed\n";  goto cleanup;
    }

    {
        // ---- Create GPU Buffers ----
        VkDeviceSize vecSz = n * sizeof(float);
        VkDeviceSize rpSz  = (n + 1) * sizeof(int);
        VkDeviceSize ciSz  = nnz * sizeof(int);
        VkDeviceSize valSz = nnz * sizeof(float);
        VkDeviceSize dpSz  = nWg * sizeof(float);

        auto usageDev = VkBufferUsageFlags(
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT   |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        auto usageHv  = VkBufferUsageFlags(
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        auto devOnly  = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto hostVis  = VkMemoryPropertyFlags(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        GpuBuf bufPsi, bufSource, bufDiag;
        GpuBuf bufR, bufRtilde, bufP, bufV, bufS, bufT;
        GpuBuf bufRowPtr, bufColIdx, bufValues;
        GpuBuf bufDotPart, bufDotRes;

        VkDescriptorPool pool = VK_NULL_HANDLE;

        bool ok = true;
        ok &= bufPsi.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufSource.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufDiag.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufR.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufRtilde.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufP.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufV.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufS.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufT.create(ctx, vecSz, usageDev, devOnly);
        ok &= bufRowPtr.create(ctx, rpSz,  usageDev, devOnly);
        ok &= bufColIdx.create(ctx, ciSz,  usageDev, devOnly);
        ok &= bufValues.create(ctx, valSz, usageDev, devOnly);
        ok &= bufDotPart.create(ctx, dpSz,         usageHv, hostVis);
        ok &= bufDotRes.create(ctx, sizeof(float), usageHv, hostVis);

        if (!ok) { std::cerr << "    ERROR: buffer allocation failed\n"; goto cleanup; }

        // ---- Upload static data ----
        {
            GpuBuf stage;
            VkDeviceSize maxSz = std::max({vecSz, rpSz, ciSz, valSz});
            if (!stage.create(ctx, maxSz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis))
                goto cleanup;

            auto up = [&](GpuBuf& dst, const void* data, VkDeviceSize sz) {
                stage.upload(data, sz);
                VkCommandBuffer cb = ctx.cmd();
                VkBufferCopy cr{0, 0, sz};
                vkCmdCopyBuffer(cb, stage.buf, dst.buf, 1, &cr);
                ctx.submit(cb);
            };
            up(bufPsi,    psi,               vecSz);
            up(bufSource, A.source.data(),   vecSz);
            up(bufDiag,   A.diag.data(),     vecSz);
            up(bufRowPtr, A.rowPtr.data(),   rpSz);
            up(bufColIdx, A.colIdx.data(),   ciSz);
            up(bufValues, A.values.data(),   valSz);
            stage.destroy(ctx.device);
        }

        // ---- Descriptor Pool (enough slots for all 4 descriptor sets) ----
        {
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 + 7 + 6 + 2};
            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpci.maxSets       = 4;
            dpci.poolSizeCount = 1;
            dpci.pPoolSizes    = &dps;
            if (vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &pool) != VK_SUCCESS)
                goto cleanup;
        }

        // ---- Create + Write Descriptor Sets ----
        // DS for pbicg_steps (binding 0..8):
        //  0:psi 1:source 2:diag 3:r 4:r_tilde 5:p 6:v 7:s 8:t
        VkDescriptorSet dsSteps = allocDs(ctx.device, pool, pipSteps.dsl);
        writeDs(ctx.device, dsSteps, {
            {bufPsi.buf,    0, vecSz},
            {bufSource.buf, 0, vecSz},
            {bufDiag.buf,   0, vecSz},
            {bufR.buf,      0, vecSz},
            {bufRtilde.buf, 0, vecSz},
            {bufP.buf,      0, vecSz},
            {bufV.buf,      0, vecSz},
            {bufS.buf,      0, vecSz},
            {bufT.buf,      0, vecSz},
        });

        // DS for pbicg_spmv (binding 0..6):
        //  0:p 1:s 2:v 3:t 4:rowPtr 5:colIdx 6:csrVals
        VkDescriptorSet dsSpmv = allocDs(ctx.device, pool, pipSpmv.dsl);
        writeDs(ctx.device, dsSpmv, {
            {bufP.buf,      0, vecSz},
            {bufS.buf,      0, vecSz},
            {bufV.buf,      0, vecSz},
            {bufT.buf,      0, vecSz},
            {bufRowPtr.buf, 0, rpSz},
            {bufColIdx.buf, 0, ciSz},
            {bufValues.buf, 0, valSz},
        });

        // DS for pbicg_reduce_dot (binding 0..5):
        //  0:r 1:r_tilde 2:v 3:s 4:t 5:dotPart
        VkDescriptorSet dsRedDot = allocDs(ctx.device, pool, pipRedDot.dsl);
        writeDs(ctx.device, dsRedDot, {
            {bufR.buf,       0, vecSz},
            {bufRtilde.buf,  0, vecSz},
            {bufV.buf,       0, vecSz},
            {bufS.buf,       0, vecSz},
            {bufT.buf,       0, vecSz},
            {bufDotPart.buf, 0, dpSz},
        });

        // DS for blas_dot_pass2 (binding 0..1):
        //  0:dotPart  1:dotRes
        VkDescriptorSet dsPass2 = allocDs(ctx.device, pool, pipPass2.dsl);
        writeDs(ctx.device, dsPass2, {
            {bufDotPart.buf, 0, dpSz},
            {bufDotRes.buf,  0, sizeof(float)},
        });

        // ---- Helper lambdas to dispatch each kernel ----
        float normFactor = cpu_normFactor(A.source.data(), n);

        // Execute compute passes inside a single long command buffer per submit.
        // We batch the whole BiCGStab iteration sequence into one CB to minimize
        // submit overhead while keeping correct pipeline barriers.

        // Lambda: perform a two-pass dot product (mode 0..4) and read back result.
        // Called synchronously (CB submitted + waited).
        auto gpuDot = [&](VkCommandBuffer cb, uint32_t mode) {
            // Pass1: partial sums
            {
                PcReduceDot pc{n, mode};
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipRedDot.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        pipRedDot.layout, 0, 1, &dsRedDot, 0, nullptr);
                vkCmdPushConstants(cb, pipRedDot.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
                vkCmdDispatch(cb, nWg, 1, 1);
            }
            barrierCompute(cb);
            // Pass2: final sum
            {
                PcPass2 pc{nWg};
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipPass2.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        pipPass2.layout, 0, 1, &dsPass2, 0, nullptr);
                vkCmdPushConstants(cb, pipPass2.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
                vkCmdDispatch(cb, 1, 1, 1);
            }
            barrierCompute(cb);
        };

        // Lambda: SpMV dispatch
        auto gpuSpmv = [&](VkCommandBuffer cb, uint32_t inputFlag, uint32_t outputFlag) {
            PcSpmv pc{n, inputFlag, outputFlag, 0};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipSpmv.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipSpmv.layout, 0, 1, &dsSpmv, 0, nullptr);
            vkCmdPushConstants(cb, pipSpmv.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
            vkCmdDispatch(cb, nWg, 1, 1);
        };

        // Lambda: steps dispatch
        auto gpuStep = [&](VkCommandBuffer cb, const PcSteps& pc_) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipSteps.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipSteps.layout, 0, 1, &dsSteps, 0, nullptr);
            vkCmdPushConstants(cb, pipSteps.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc_), &pc_);
            vkCmdDispatch(cb, nWg, 1, 1);
        };

        // Lambda: submit a CB and read back dotRes (HOST_COHERENT, no invalidate needed)
        auto submitAndReadDot = [&](VkCommandBuffer cb) -> float {
            // Barrier: compute → host read
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.submit(cb);
            float result = 0.0f;
            bufDotRes.download(&result, sizeof(float));
            return result;
        };

        // ================================================================
        // Step 0: Compute initial residual
        //   p = psi (copy), v = A*psi (SpMV), r = source - v, r_tilde = r
        // ================================================================
        {
            VkCommandBuffer cb = ctx.cmd();
            // Ensure uploads visible
            barrierTransferToCompute(cb);
            // phase 6: copy psi → p
            {
                PcSteps pc_{6, 0, n, 0, 0.0f, 0.0f, 0.0f, diagMin};
                gpuStep(cb, pc_);
            }
            barrierCompute(cb);
            // SpMV: v = A*p  (inputFlag=0→p, outputFlag=0→v)
            gpuSpmv(cb, 0u, 0u);
            barrierCompute(cb);
            // phase 0: r = source - v, r_tilde = r
            {
                PcSteps pc_{0, 1, n, 0, 0.0f, 0.0f, 0.0f, diagMin};
                gpuStep(cb, pc_);
            }
            barrierCompute(cb);
            // Compute initial L1 residual (mode 4 = sum|r|)
            gpuDot(cb, 4u);
            float initResidRaw = submitAndReadDot(cb);
            res.initialResidual = initResidRaw / normFactor;
            if (verbose)
                std::cout << "    GPU initResid=" << std::scientific << res.initialResidual << "\n";

            if (res.initialResidual < tol) {
                res.converged = true;
                goto download_solution;
            }
        }

        // ================================================================
        // BiCGStab main loop
        // ================================================================
        {
            float rho   = 1.0f;
            float alpha = 1.0f;
            float omega = 1.0f;
            bool  firstIter = true;

            for (uint32_t iter = 0; iter < maxIter; iter++) {

                VkCommandBuffer cb = ctx.cmd();

                // (a) rho_new = <r_tilde, r>  (mode 0)
                gpuDot(cb, 0u);
                float rhoNew = submitAndReadDot(cb);

                if (std::abs(rhoNew) / normFactor < 1e-30f) {
                    if (verbose) std::cout << "    GPU breakdown: rhoNew~0\n";
                    break;
                }

                // (b) beta = (rhoNew/rho)*(alpha/omega)
                float beta = firstIter ? 0.0f : (rhoNew / rho) * (alpha / omega);
                firstIter = false;

                // (c) p = r + beta*(p - omega*v)
                // (d) p = p / diag  (preconditioner)
                cb = ctx.cmd();
                {
                    PcSteps pc_{1, 0, n, 0, alpha, omega, beta, diagMin};
                    gpuStep(cb, pc_);
                }
                barrierCompute(cb);
                {
                    PcSteps pc_{2, 0, n, 0, 0.0f, 0.0f, 0.0f, diagMin};
                    gpuStep(cb, pc_);
                }
                barrierCompute(cb);

                // (e) v = A * p_hat  (inputFlag=0→p, outputFlag=0→v)
                gpuSpmv(cb, 0u, 0u);
                barrierCompute(cb);

                // (f) alpha = rhoNew / <r_tilde, v>  (mode 1)
                gpuDot(cb, 1u);
                float denomAlpha = submitAndReadDot(cb);

                if (std::abs(denomAlpha) < normFactor * 1.0e-15f) {
                    if (verbose) std::cout << "    GPU breakdown: denomAlpha~0\n";
                    break;
                }
                alpha = rhoNew / denomAlpha;

                // (g) s = r - alpha*v
                // (h) s = s / diag  (preconditioner)
                cb = ctx.cmd();
                {
                    PcSteps pc_{3, 0, n, 0, alpha, omega, 0.0f, diagMin};
                    gpuStep(cb, pc_);
                }
                barrierCompute(cb);
                {
                    PcSteps pc_{4, 0, n, 0, 0.0f, 0.0f, 0.0f, diagMin};
                    gpuStep(cb, pc_);
                }
                barrierCompute(cb);

                // (i) t = A * s_hat  (inputFlag=1→s, outputFlag=1→t)
                gpuSpmv(cb, 1u, 1u);
                barrierCompute(cb);

                // (j1) omega = <t,s>/<t,t> — two separate dot products
                gpuDot(cb, 2u);  // <t,s>
                float numOmega = submitAndReadDot(cb);

                cb = ctx.cmd();
                gpuDot(cb, 3u);  // <t,t>
                float denomOmega = submitAndReadDot(cb);

                if (std::abs(denomOmega) < normFactor * 1.0e-15f) {
                    if (verbose) std::cout << "    GPU breakdown: denomOmega~0\n";
                    break;
                }
                omega = numOmega / denomOmega;

                // (k) psi += alpha*p_hat + omega*s_hat
                // (l) r = s - omega*t
                cb = ctx.cmd();
                {
                    PcSteps pc_{5, 0, n, 0, alpha, omega, 0.0f, diagMin};
                    gpuStep(cb, pc_);
                }
                barrierCompute(cb);

                // (m) Convergence check: compute L1 residual (mode 4)
                gpuDot(cb, 4u);
                float finalResidRaw = submitAndReadDot(cb);
                float finalResid = finalResidRaw / normFactor;

                res.iterations   = iter + 1;
                res.finalResidual = finalResid;

                if (verbose && (iter % 50 == 0 || iter < 5)) {
                    std::cout << "    GPU iter=" << iter + 1
                              << " resid=" << std::scientific << finalResid << "\n";
                }

                if (finalResid < tol) {
                    res.converged = true;
                    break;
                }

                // (n) update rho
                rho = rhoNew;
            }
        }

download_solution:
        if (verbose) {
            std::cout << "    GPU final: iter=" << res.iterations
                      << " conv=" << res.converged
                      << " resid=" << std::scientific << res.finalResidual << "\n";
        }

        // Download solution psi
        {
            GpuBuf stage;
            if (stage.create(ctx, n * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis)) {
                VkCommandBuffer cb = ctx.cmd();
                VkBufferCopy cr{0, 0, n * sizeof(float)};
                vkCmdCopyBuffer(cb, bufPsi.buf, stage.buf, 1, &cr);
                ctx.submit(cb);
                stage.download(psi, n * sizeof(float));
                stage.destroy(ctx.device);
            }
        }

        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        bufPsi.destroy(ctx.device);
        bufSource.destroy(ctx.device);
        bufDiag.destroy(ctx.device);
        bufR.destroy(ctx.device);
        bufRtilde.destroy(ctx.device);
        bufP.destroy(ctx.device);
        bufV.destroy(ctx.device);
        bufS.destroy(ctx.device);
        bufT.destroy(ctx.device);
        bufRowPtr.destroy(ctx.device);
        bufColIdx.destroy(ctx.device);
        bufValues.destroy(ctx.device);
        bufDotPart.destroy(ctx.device);
        bufDotRes.destroy(ctx.device);
    }

cleanup:
    pipPass2.destroy(ctx.device);
    pipRedDot.destroy(ctx.device);
    pipSpmv.destroy(ctx.device);
    pipSteps.destroy(ctx.device);

    return res;
}

// ============================================================================
// Test Runner
// ============================================================================
void runABTest(
    const char* name,
    const CsrMatrix& A,
    VkCtx& ctx,
    float tol, uint32_t maxIter, float diagMin, bool verbose)
{
    std::cout << "\n"
              << "============================================================\n"
              << "  " << name << "\n"
              << "  n=" << A.n << "  nnz=" << A.nnz
              << "  nnz/row=" << std::fixed << std::setprecision(1)
              << (float)A.nnz / A.n << "\n"
              << "  tol=" << std::scientific << tol
              << "  maxIter=" << maxIter << "\n"
              << "============================================================\n";

    // --- CPU Solve ---
    std::vector<float> psi_cpu(A.n, 0.0f);

    auto t0 = std::chrono::high_resolution_clock::now();
    CpuResult cpu = cpu_bicgstab(A, psi_cpu.data(), tol, maxIter, diagMin);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "  CPU BiCGStab:\n"
              << "    converged=" << (cpu.converged ? "YES" : "NO")
              << "  iters=" << cpu.iterations
              << "  initRes=" << std::scientific << cpu.initialResidual
              << "  finalRes=" << cpu.finalResidual
              << "  time=" << std::fixed << cpuMs << " ms\n";

    // --- GPU Solve ---
    std::vector<float> psi_gpu(A.n, 0.0f); // same initial guess

    auto t2 = std::chrono::high_resolution_clock::now();
    GpuResult gpu = gpu_bicgstab(ctx, A, psi_gpu.data(), tol, maxIter, diagMin, verbose);
    auto t3 = std::chrono::high_resolution_clock::now();
    double gpuMs = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << "  GPU BiCGStab:\n"
              << "    converged=" << (gpu.converged ? "YES" : "NO")
              << "  iters=" << gpu.iterations
              << "  initRes=" << std::scientific << gpu.initialResidual
              << "  finalRes=" << gpu.finalResidual
              << "  time=" << std::fixed << gpuMs << " ms\n";

    // --- Comparison ---
    float diff2 = 0.0f, norm2 = 0.0f, maxAbs = 0.0f;
    for (uint32_t i = 0; i < A.n; i++) {
        float d = psi_cpu[i] - psi_gpu[i];
        diff2 += d * d;
        norm2 += psi_cpu[i] * psi_cpu[i];
        maxAbs = std::max(maxAbs, std::abs(d));
    }
    float relL2 = (norm2 > 1e-30f) ? std::sqrt(diff2 / norm2) : 0.0f;

    int iterDiff = std::abs((int)cpu.iterations - (int)gpu.iterations);
    bool convMatch = (cpu.converged == gpu.converged);
    bool pass = convMatch && relL2 < 1e-3f;

    std::cout << "\n"
              << "  ---------------------------------------------------------\n"
              << "  COMPARISON:\n"
              << "    Convergence:    " << (convMatch ? "PASS" : "FAIL") << "\n"
              << "    Iteration diff: " << iterDiff
              << "  (" << (iterDiff <= 2 ? "PASS" : "WARN") << ")\n"
              << "    InitRes diff:   " << std::scientific
              << std::abs(cpu.initialResidual - gpu.initialResidual) << "\n"
              << "    FinalRes diff:  " << std::abs(cpu.finalResidual - gpu.finalResidual) << "\n"
              << "    Soln rel L2:    " << relL2
              << "  (" << (relL2 < 1e-3f ? "PASS" : "FAIL") << ")\n"
              << "    Max abs diff:   " << maxAbs << "\n"
              << "    Speedup:        " << std::fixed
              << (gpuMs > 0 ? cpuMs / gpuMs : 0.0) << "x\n"
              << "  ---------------------------------------------------------\n"
              << "  VERDICT: " << (pass ? ">>> PASS <<<" : ">>> FAIL <<<") << "\n"
              << "============================================================\n";
}

// ============================================================================
// Main
// ============================================================================
int main(int argc, char* argv[]) {
    uint32_t n = 1000;
    float tol = 1e-7f;
    uint32_t maxIter = 1000;
    float diagMin = 1e-12f;
    bool verbose = false;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-tol") == 0 && i + 1 < argc) tol = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "-maxIter") == 0 && i + 1 < argc) maxIter = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-v") == 0) verbose = true;
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: testBiCGStab_AB [options]\n"
                      << "  -n <N>       Cells (default: 1000)\n"
                      << "  -tol <T>     Tolerance (default: 1e-7)\n"
                      << "  -maxIter <M> Max iterations (default: 1000)\n"
                      << "  -v           Verbose GPU output\n";
            return 0;
        }
    }

    std::cout << "============================================================\n"
              << "  BiCGStab Numerical Consistency A/B Test\n"
              << "  CPU Reference  vs  GPU (pbicg_kernel.comp)\n"
              << "============================================================\n"
              << "  n=" << n << "  tol=" << std::scientific << tol
              << "  maxIter=" << maxIter << "\n\n";

    VkCtx ctx;
    if (!ctx.init()) {
        std::cerr << "ERROR: Vulkan init failed\n";
        return 1;
    }

    // Test 1: 1D Poisson (non-symmetric)
    {
        CsrMatrix A = makePoisson1D(n);
        runABTest("1D Poisson (non-symmetric)", A, ctx, tol, maxIter, diagMin, verbose);
    }

    // Test 2: Random sparse 7 nnz/row
    {
        CsrMatrix A = makeRandomSparse(n, 7, 42);
        runABTest("Random sparse (7 nnz/row, seed=42)", A, ctx, tol, maxIter, diagMin, verbose);
    }

    // Test 3: Random sparse 15 nnz/row
    {
        CsrMatrix A = makeRandomSparse(n, 15, 123);
        runABTest("Random sparse (15 nnz/row, seed=123)", A, ctx, tol, maxIter, diagMin, verbose);
    }

    // Test 4: Small system for detailed check
    {
        uint32_t sn = std::min(n, (uint32_t)100);
        CsrMatrix A = makeRandomSparse(sn, 5, 7);
        runABTest("Small system (5 nnz/row, detailed)", A, ctx, tol, maxIter, diagMin, verbose);
    }

    std::cout << "\n  All tests completed.\n";
    return 0;
}
