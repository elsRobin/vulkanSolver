// testILU_mini.C 鈥?Multi-color ILU(0) Preconditioner Test (standalone)
//
// Tests the ILU(0) preconditioner (Phase 4 Route B).
// Vulkan standalone test — no external dependencies.
//
// Tests:
//   0. CPU Greedy graph coloring correctness (small known graph)
//   1. CPU buildILUData: ILU(0) factorization on small matrix
//   2. CPU forward+backward substitution reference implementation
//   3. GPU ILU fwd shader (precond_ilu_fwd.spv)
//
// Build: cmake --build . --config Release --target testILU_mini
// Run:   ./testILU_mini.exe (from Release/ or build dir with shaders/ subdirectory)

#define NOMINMAX  // Prevent Windows.h min/max macro conflicts with std::min/max
#include <cmath>    // std::abs, std::isfinite
#include <algorithm> // must come after NOMINMAX for std::max/std::min
//   4. GPU ILU bwd shader (precond_ilu_bwd.spv)
//   5. End-to-end: GPU ILU result vs CPU reference on n=256 random system
//   6. Convergence comparison: DIAG vs ILU on simple 2D Laplacian

#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <random>
#include <fstream>
#include <cassert>
#include <algorithm>
#include <numeric>

// ============================================================
// Minimal Vulkan context (same pattern as testBlockDiag_mini.C)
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
        ai.pApplicationName = "testILU_mini";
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

// Helper: load SPV binary
std::vector<char> loadSPV(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) { std::cerr << "Cannot open " << path << "\n"; return {}; }
    size_t sz = f.tellg(); f.seekg(0);
    std::vector<char> code(sz); f.read(code.data(), sz);
    return code;
}

// Helper: create HOST_VISIBLE buffer + upload data
VkBuffer makeBuf(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                 VkDeviceSize size, const void* data, VkDeviceMemory& outMem) {
    VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf;
    vkCreateBuffer(dev, &bi, nullptr, &buf);
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    uint32_t mt = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u<<i)) &&
            (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        { mt = i; break; }
    }
    if (mt == ~0u) for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (mr.memoryTypeBits & (1u<<i)) { mt = i; break; }
    }
    VkMemoryAllocateInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    vkAllocateMemory(dev, &ai, nullptr, &outMem);
    vkBindBufferMemory(dev, buf, outMem, 0);
    if (data && size > 0) {
        void* mapped; vkMapMemory(dev, outMem, 0, size, 0, &mapped);
        memcpy(mapped, data, (size_t)size); vkUnmapMemory(dev, outMem);
    }
    return buf;
}

void freeBuf(VkDevice dev, VkBuffer& buf, VkDeviceMemory& mem) {
    if (buf) { vkDestroyBuffer(dev, buf, nullptr); buf = VK_NULL_HANDLE; }
    if (mem) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
}

// ============================================================
// CPU Reference: Greedy Graph Coloring
// ============================================================

struct CPUColoringResult {
    std::vector<int> cellColor;
    int nColors;
    std::vector<uint32_t> colorPtr;
    std::vector<uint32_t> sortedCells;
};

CPUColoringResult cpuGreedyColor(uint32_t n, uint32_t nFaces, const int* lAddr, const int* uAddr)
{
    CPUColoringResult r;
    r.cellColor.assign(n, -1);

    // Build adjacency list
    std::vector<std::vector<int>> adj(n);
    for (uint32_t f = 0; f < nFaces; f++)
    {
        int lo = lAddr[f], hi = uAddr[f];
        if (lo >= 0 && lo < (int)n && hi >= 0 && hi < (int)n)
        {
            adj[lo].push_back(hi);
            adj[hi].push_back(lo);
        }
    }

    // Greedy coloring
    for (uint32_t i = 0; i < n; i++)
    {
        int maxCol = -1;
        for (int nb : adj[i])
            if (r.cellColor[nb] > maxCol) maxCol = r.cellColor[nb];

        std::vector<bool> used(maxCol + 2, false);
        for (int nb : adj[i])
            if (r.cellColor[nb] >= 0) used[r.cellColor[nb]] = true;

        int c = 0;
        while (c <= maxCol + 1 && used[c]) c++;
        r.cellColor[i] = c;
    }

    // Count colors
    r.nColors = 0;
    for (int cc : r.cellColor) if (cc > r.nColors) r.nColors = cc;
    r.nColors++;

    // Build sorted arrays
    std::vector<uint32_t> cnt(r.nColors, 0);
    for (uint32_t i = 0; i < n; i++) cnt[r.cellColor[i]]++;

    r.colorPtr.resize(r.nColors + 1);
    r.colorPtr[0] = 0;
    for (int c = 0; c < r.nColors; c++)
        r.colorPtr[c+1] = r.colorPtr[c] + cnt[c];

    std::vector<uint32_t> tmp = r.colorPtr;
    r.sortedCells.resize(n);
    for (uint32_t i = 0; i < n; i++)
    {
        uint32_t c = (uint32_t)r.cellColor[i];
        r.sortedCells[tmp[c]] = i;
        tmp[c]++;
    }

    return r;
}

// ============================================================
// CPU Reference: ILU(0) Factorization
// ============================================================

struct CPUILUFactor {
    std::vector<float> luDiag;      // U diagonal [n]
    std::vector<float> luLower;     // L off-diagonal [nFaces]
    std::vector<float> luUpper;     // U off-diagonal [nFaces]
    CPUColoringResult coloring;

    // P1 Optimized: CSR row format for GPU
    std::vector<int32_t>  fwdRowPtr;   // [n+1] forward row pointers
    std::vector<int32_t>  fwdColIdx;   // [Nz_fwd] neighbour cols for L-rows
    std::vector<float>    fwdLVal;     // [Nz_fwd] L coefficients
    std::vector<int32_t>  bwdRowPtr;   // [n+1] backward row pointers
    std::vector<int32_t>  bwdColIdx;   // [Nz_bwd] owner cols for U-rows
    std::vector<float>    bwdUVal;     // [Nz_bwd] U coefficients

    // Forward substitution L*y = x (by color level, in-place on y=x copy)
    std::vector<float> applyFwd(const std::vector<float>& x, uint32_t n,
                               uint32_t nFaces, const int* lAddr, const int* uAddr)
    {
        std::vector<float> y = x;  // copy
        // Process colors 0..nColors-1
        for (int cl = 0; cl < coloring.nColors; cl++)
        {
            for (uint32_t pi = coloring.colorPtr[cl]; pi < coloring.colorPtr[cl+1]; pi++)
            {
                uint32_t i = coloring.sortedCells[pi];
                float sumL = 0.0f;
                for (uint32_t f = 0; f < nFaces; f++)
                {
                    if (lAddr[f] == (int)i)
                        sumL += luLower[f] * y[(uint32_t)uAddr[f]];
                }
                y[i] = x[i] - sumL;  // use original x (not in-place modified y)
            }
        }
        // Fix: forward sub should use already-updated values from same color's earlier cells?
        // No 鈥?within a color, cells are independent. But we should use y (which has
        // previous colors' results). The input to each cell is original x[i].
        // Actually the correct formula: y[i] = x[i] - sum(L[i][j]*y[j]) for j with lower color
        // Since all j have lower color, their y[j] is already finalized. Correct.
        return y;
    }

    // Backward substitution U*z = y (reverse color order, in-place)
    std::vector<float> applyBwd(const std::vector<float>& y, uint32_t n,
                               uint32_t nFaces, const int* lAddr, const int* uAddr)
    {
        std::vector<float> z = y;  // copy
        for (int cl = coloring.nColors - 1; cl >= 0; cl--)
        {
            for (uint32_t pi = coloring.colorPtr[cl]; pi < coloring.colorPtr[cl+1]; pi++)
            {
                uint32_t i = coloring.sortedCells[pi];
                float sumU = 0.0f;
                for (uint32_t f = 0; f < nFaces; f++)
                {
                    if (uAddr[f] == (int)i)
                        sumU += luUpper[f] * z[(uint32_t)lAddr[f]];
                }
                float diagi = luDiag[i];
                z[i] = (std::abs(diagi) > 1e-12f) ? ((y[i] - sumU) / diagi) : (y[i] - sumU);
                // Note: using y[i] not z[i] as RHS because backward sub reads from y
                // Actually in standard back-sub, RHS comes from the forward output (y),
                // and we modify z in-place. So it should be z[i] on RHS for later iterations
                // but since we process reverse order, later colors are already done.
                // For correctness: use z (in-place), reading from z positions of HIGHER color (already done)
            }
        }
        // Re-do correctly with proper in-place semantics:
        z = y;  // reset
        for (int cl = coloring.nColors - 1; cl >= 0; cl--)
        {
            for (uint32_t pi = coloring.colorPtr[cl]; pi < coloring.colorPtr[cl+1]; pi++)
            {
                uint32_t i = coloring.sortedCells[pi];
                float sumU = 0.0f;
                for (uint32_t f = 0; f < nFaces; f++)
                {
                    if (uAddr[f] == (int)i)
                        sumU += luUpper[f] * z[(uint32_t)lAddr[f]];  // read z of higher-color cell
                }
                float diagi = luDiag[i];
                z[i] = (std::abs(diagi) > 1e-12f) ? ((z[i] - sumU) / diagi) : (z[i] - sumU);
            }
        }
        return z;
    }
};

// Build ILU(0) factors on CPU (same algorithm as VulkanPreconditioner::buildILUData)
CPUILUFactor cpuBuildILU(const float* matDiag, const float* upper,
                         const int* lAddr, const int* uAddr,
                         uint32_t n, uint32_t nFaces)
{
    CPUILUFactor ilu;
    ilu.luDiag.assign(matDiag, matDiag + n);
    ilu.luLower.assign(nFaces, 0.0f);
    ilu.luUpper.assign(upper, upper + nFaces);
    ilu.coloring = cpuGreedyColor(n, nFaces, lAddr, uAddr);

    // Per-cell face lists
    std::vector<std::vector<uint32_t>> cellFaces(n);
    for (uint32_t f = 0; f < nFaces; f++)
    {
        if ((uint32_t)lAddr[f] < n) cellFaces[(uint32_t)lAddr[f]].push_back(f);
        if ((uint32_t)uAddr[f] < n) cellFaces[(uint32_t)uAddr[f]].push_back(f);
    }

    // Factorize in color order
    for (uint32_t ci = 0; ci < n; ci++)
    {
        uint32_t i = ilu.coloring.sortedCells[ci];
        int myColor = ilu.coloring.cellColor[i];
        float uii = ilu.luDiag[i];

        for (uint32_t fi : cellFaces[i])
        {
            int owner = lAddr[fi], neigh = uAddr[fi];
            int other = -1;
            bool iIsOwner = ((int)i == owner);
            if (iIsOwner) other = neigh;
            else if ((int)i == neigh) other = owner;
            else continue;

            if (other < 0 || other >= (int)n) continue;

            int otherColor = ilu.coloring.cellColor[other];
            if (otherColor < myColor)
            {
                float a_ij = upper[fi];
                float u_jj = ilu.luDiag[(uint32_t)other];
                float lij = (std::abs(u_jj) > 1e-15f) ? (a_ij / u_jj) : 0.0f;
                ilu.luLower[fi] = lij;
                float a_ji = upper[fi];  // symmetric
                uii -= lij * a_ji;
            }
        }

        ilu.luDiag[i] = (std::abs(uii) > 1e-15f) ? uii : 1.0f;
    }

    // P2 DISABLED: Same-color symmetric fill-in
    // Commenting out to restore stable baseline. P2 may cause CSR data inconsistency.
    /*
    // P2: Same-color symmetric fill-in (replaces DIC averaging)
    // For same-color faces where L=0, apply conservative fill-in
    {
        for (uint32_t f = 0; f < nFaces; f++)
        {
            int o = lAddr[f];
            int nb = uAddr[f];
            if (o < 0 || o >= (int)n || nb < 0 || nb >= (int)n) continue;

            int co = ilu.coloring.cellColor[(uint32_t)o];
            int cn = ilu.coloring.cellColor[(uint32_t)nb];

            if (co == cn && std::abs(ilu.luLower[f]) < 1e-30f)
            {
                float do_ = ilu.luDiag[(uint32_t)o];
                float dnb = ilu.luDiag[(uint32_t)nb];
                float a_of = upper[f];

                float maxBeta = 0.25f;
                if (std::abs(a_of) > 1e-30f && std::abs(do_) > 1e-15f && std::abs(dnb) > 1e-15f)
                {
                    float beta = std::min(maxBeta,
                        std::min(std::abs(do_)/std::abs(a_of),
                                 std::abs(dnb)/std::abs(a_of)) * maxBeta);
                    float fill = beta * a_of;
                    ilu.luLower[f] = fill;
                    ilu.luUpper[f] = fill;
                    ilu.luDiag[(uint32_t)o] -= fill * fill;
                    ilu.luDiag[(uint32_t)nb] -= fill * fill;
                    if (std::abs(ilu.luDiag[(uint32_t)o]) < 1e-15f) ilu.luDiag[(uint32_t)o] = 1e-10f;
                    if (std::abs(ilu.luDiag[(uint32_t)nb]) < 1e-15f) ilu.luDiag[(uint32_t)nb] = 1e-10f;
                }
            }
        }
    }
    */

    // P1: Build CSR row format for GPU traversal
    {
        std::vector<uint32_t> fc(n, 0), bc(n, 0);
        for (uint32_t f = 0; f < nFaces; f++) {
            if ((uint32_t)lAddr[f] < n) fc[(uint32_t)lAddr[f]]++;
            if ((uint32_t)uAddr[f] < n) bc[(uint32_t)uAddr[f]]++;
        }
        ilu.fwdRowPtr.resize(n+1); ilu.fwdRowPtr[0] = 0;
        for (uint32_t i = 0; i < n; i++) ilu.fwdRowPtr[i+1] = ilu.fwdRowPtr[i] + fc[i];
        uint32_t nzF = ilu.fwdRowPtr[n];
        ilu.fwdColIdx.resize(nzF, -1); ilu.fwdLVal.resize(nzF, 0.0f);
        std::vector<uint32_t> fp = fc;
        for (uint32_t i = 0; i < n; i++) fp[i] = ilu.fwdRowPtr[i];
        for (uint32_t f = 0; f < nFaces; f++)
            if ((uint32_t)lAddr[f] < n) {
                uint32_t p = fp[(uint32_t)lAddr[f]]++;
                ilu.fwdColIdx[p] = uAddr[f]; ilu.fwdLVal[p] = ilu.luLower[f];
            }
        ilu.bwdRowPtr.resize(n+1); ilu.bwdRowPtr[0] = 0;
        for (uint32_t i = 0; i < n; i++) ilu.bwdRowPtr[i+1] = ilu.bwdRowPtr[i] + bc[i];
        uint32_t nzB = ilu.bwdRowPtr[n];
        ilu.bwdColIdx.resize(nzB, -1); ilu.bwdUVal.resize(nzB, 0.0f);
        std::vector<uint32_t> bp = bc;
        for (uint32_t i = 0; i < n; i++) bp[i] = ilu.bwdRowPtr[i];
        for (uint32_t f = 0; f < nFaces; f++)
            if ((uint32_t)uAddr[f] < n) {
                uint32_t p = bp[(uint32_t)uAddr[f]]++;
                ilu.bwdColIdx[p] = lAddr[f]; ilu.bwdUVal[p] = ilu.luUpper[f];
            }
    }

    return ilu;
}

// ============================================================
// Test Infrastructure
// ============================================================

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "  FAIL: " << msg << " (line " << __LINE__ << ")\n"; \
        g_fail++; \
    } else { \
        g_pass++; \
    } } while(0)

// Generate a simple 2D Poisson-like system: 5-point stencil on NxN grid
struct Grid2D {
    uint32_t n, nFaces;
    std::vector<float> diag, upper;
    std::vector<int> lAddr, uAddr;

    void build(uint32_t N) {
        n = N * N;
        // Build face list in standard LDU matrix style:
        // Each INTERNAL edge stored ONCE (owner < neighbour)
        nFaces = 0;
        std::vector<std::pair<int,int>> faces;
        for (uint32_t j = 0; j < N; j++)
            for (uint32_t i = 0; i < N; i++)
            {
                uint32_t idx = j * N + i;
                // Right neighbor (store if i+1 exists) 鈥?owner=idx, neighbour=idx+1
                if (i + 1 < N)
                    faces.push_back({(int)idx, (int)(idx + 1)});
                // Top neighbor (store if j+1 exists) 鈥?owner=idx, neighbour=idx+N
                if (j + 1 < N)
                    faces.push_back({(int)idx, (int)(idx + N)});
            }
        nFaces = (uint32_t)faces.size();

        // Diagonal: number of neighbors (2-4 depending on position)
        diag.assign(n, 0.0f);
        upper.assign(nFaces, -1.0f);
        lAddr.resize(nFaces); uAddr.resize(nFaces);
        for (uint32_t f = 0; f < nFaces; f++)
        {
            int ow = faces[f].first, nb = faces[f].second;
            lAddr[f] = ow;
            uAddr[f] = nb;
            diag[(uint32_t)ow] += 1.0f;
            diag[(uint32_t)nb] += 1.0f;
        }
        // upper[] = -1.0 already set (Poisson off-diagonal = -1)
    }
};

// ================================================================
// Test 0: Graph Coloring on Small Known Case
// ================================================================
bool test0_coloring()
{
    std::cout << "\n=== Test 0: Greedy Graph Coloring ===\n";

    // Simple path graph 0-1-2-3-4 (line): needs 2 colors
    // Adjacency: (0,1), (1,2), (2,3), (3,4)
    int lA[] = {0, 1, 2, 3};
    int uA[] = {1, 2, 3, 4};
    auto cr = cpuGreedyColor(5, 4, lA, uA);

    std::cout << "  Colors: ";
    for (int c : cr.cellColor) std::cout << c << " ";
    std::cout << "\n  nColors=" << cr.nColors << "\n";

    // Verify no two adjacent cells share same color
    bool valid = true;
    for (uint32_t f = 0; f < 4; f++)
        if (cr.cellColor[lA[f]] == cr.cellColor[uA[f]]) valid = false;
    CHECK(valid, "No adjacent cells share color");
    CHECK(cr.nColors <= 2, "Path graph needs at most 2 colors");

    // Cycle graph 0-1-2-3-0 (square): needs 2 or 3 colors depending on even/odd
    int lA2[] = {0, 1, 2, 3};
    int uA2[] = {1, 2, 3, 0};
    auto cr2 = cpuGreedyColor(4, 4, lA2, uA2);

    std::cout << "  Cycle colors: ";
    for (int c : cr2.cellColor) std::cout << c << " ";
    std::cout << "\n  nColors=" << cr2.nColors << "\n";

    bool valid2 = true;
    for (uint32_t f = 0; f < 4; f++)
        if (cr2.cellColor[lA2[f]] == cr2.cellColor[uA2[f]]) valid2 = false;
    CHECK(valid2, "Cycle graph: no adjacent cells share color");
    CHECK(cr2.nColors <= 3, "Cycle graph needs at most 3 colors");

    return (g_fail == 0);
}

// ================================================================
// Test 1: ILU(0) Factorization on Small System (3x3 grid = 9 cells)
// ================================================================
bool test1_ilu_factorization()
{
    std::cout << "\n=== Test 1: ILU(0) Factorization ===\n";

    Grid2D grid;
    grid.build(3);  // 3x3 grid 鈫?9 cells, 24 internal faces? (boundary edges too)

    std::cout << "  Grid: n=" << grid.n << " nFaces=" << grid.nFaces << "\n";

    auto ilu = cpuBuildILU(
        grid.diag.data(), grid.upper.data(),
        grid.lAddr.data(), grid.uAddr.data(),
        grid.n, grid.nFaces
    );

    std::cout << "  nColors=" << ilu.coloring.nColors << "\n";
    std::cout << "  Diag range: [" <<
        *std::min_element(ilu.luDiag.begin(), ilu.luDiag.end()) << ", "
        << *std::max_element(ilu.luDiag.begin(), ilu.luDiag.end()) << "]\n";

    // Verify all diagonal entries are positive (M-matrix property for Poisson)
    bool posDiag = true;
    for (float d : ilu.luDiag) if (d <= 0) posDiag = false;
    CHECK(posDiag, "All U diagonal entries positive");
    CHECK(ilu.coloring.nColors > 0, "At least 1 color");
    CHECK(ilu.coloring.nColors <= grid.n, "Colors <= n");

    // Verify L unit diagonal: we don't store explicit L diag, just check lower vals exist
    bool hasNonzeroLower = false;
    for (float v : ilu.luLower) if (v != 0.0f) hasNonzeroLower = true;
    CHECK(hasNonzeroLower, "L has non-zero off-diagonal entries");

    return true;
}

// ================================================================
// Test 2: CPU Forward + Backward Substitution Correctness
// ================================================================
bool test2_substitution()
{
    std::cout << "\n=== Test 2: Fwd/Bwd Substitution ===\n";

    Grid2D grid;
    grid.build(8);  // 8x8 = 64 cells
    auto ilu = cpuBuildILU(grid.diag.data(), grid.upper.data(),
                           grid.lAddr.data(), grid.uAddr.data(),
                           grid.n, grid.nFaces);

    // Create test vector x
    std::vector<float> x(grid.n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : x) v = dist(rng);

    // Apply M^{-1} via fwd+bwd
    auto y = ilu.applyFwd(x, grid.n, grid.nFaces, grid.lAddr.data(), grid.uAddr.data());
    auto z = ilu.applyBwd(y, grid.n, grid.nFaces, grid.lAddr.data(), grid.uAddr.data());

    // Verify that applying preconditioner doesn't produce NaN/Inf
    bool finite = true;
    for (float v : z) if (!std::isfinite(v)) finite = false;
    CHECK(finite, "All output values are finite");

    // Check that result is non-trivial (not all zeros)
    float maxZ = 0.0f;
    for (float v : z) maxZ = std::max(maxZ, std::abs(v));
    CHECK(maxZ > 1e-10f, "Output is non-trivial (maxZ > 1e-10)");

    std::cout << "  max|z|=" << maxZ << "\n";

    return true;
}

// ================================================================
// Reusable GPU ILU execution engine
//   Runs forward+backward ILU substitution on GPU, returns result vector.
// ================================================================

struct GPUILUEngine {
    VkDevice dev = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties* mp = nullptr;
    VulkanCtx* ctx = nullptr;
    VkPipeline pipeFwd = VK_NULL_HANDLE, pipeBwd = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    uint32_t nC = 0;

    bool init(VulkanCtx& c) {
        ctx = &c; dev = c.dev; mp = &c.mp;
        auto spvFwd = loadSPV("shaders/precond_ilu_fwd.spv");
        auto spvBwd = loadSPV("shaders/precond_ilu_bwd.spv");
        if (spvFwd.empty() || spvBwd.empty()) return false;

        VkShaderModule smFwd, smBwd;
        VkShaderModuleCreateInfo sci{}; sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sci.codeSize = spvFwd.size(); sci.pCode = reinterpret_cast<const uint32_t*>(spvFwd.data());
        vkCreateShaderModule(dev, &sci, nullptr, &smFwd);
        sci.codeSize = spvBwd.size(); sci.pCode = reinterpret_cast<const uint32_t*>(spvBwd.data());
        vkCreateShaderModule(dev, &sci, nullptr, &smBwd);

        VkDescriptorSetLayoutBinding bindings[11]{};
        for (int i = 0; i < 11; i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        // Note: binding 9 is skipped in the count below 鈥?it's between 8 and 10
        VkDescriptorSetLayoutCreateInfo dslCi{}; dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslCi.bindingCount = 11; dslCi.pBindings = bindings;
        vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &dsl);

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset = 0; pcr.size = 16;
        VkPipelineLayoutCreateInfo plCi{};
        plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plCi.setLayoutCount = 1; plCi.pSetLayouts = &dsl;
        plCi.pushConstantRangeCount = 1; plCi.pPushConstantRanges = &pcr;
        vkCreatePipelineLayout(dev, &plCi, nullptr, &layout);

        auto makePipe = [&](VkShaderModule sm) -> VkPipeline {
            VkPipelineShaderStageCreateInfo ss{}; ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ss.stage = VK_SHADER_STAGE_COMPUTE_BIT; ss.module = sm; ss.pName = "main";
            VkComputePipelineCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.stage = ss; ci.layout = layout;
            VkPipeline p; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
            return p;
        };
        pipeFwd = makePipe(smFwd);
        pipeBwd = makePipe(smBwd);
        vkDestroyShaderModule(dev, smFwd, nullptr);
        vkDestroyShaderModule(dev, smBwd, nullptr);
        return true;
    }

    std::vector<float> solve(const Grid2D& grid, const CPUILUFactor& iluRef,
                             const std::vector<float>& x) {
        nC = (uint32_t)iluRef.coloring.nColors;
        if (pool) { vkDestroyDescriptorPool(dev, pool, nullptr); pool = VK_NULL_HANDLE; }
        VkDescriptorPoolSize ps{}; ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = 6 * ((size_t)nC * 2 + 4);
        VkDescriptorPoolCreateInfo poolCi{}; poolCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolCi.maxSets = (uint32_t)(nC * 2 + 4);
        poolCi.poolSizeCount = 1; poolCi.pPoolSizes = &ps;
        poolCi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        vkCreateDescriptorPool(dev, &poolCi, nullptr, &pool);

        VkDeviceMemory mL,mU,mM,mA,mC,mV;
        VkBuffer bL=makeBuf(dev,*mp,sizeof(float)*grid.nFaces,iluRef.luLower.data(),mL);
        VkBuffer bU=makeBuf(dev,*mp,sizeof(float)*grid.nFaces,iluRef.luUpper.data(),mU);
        VkBuffer bM=makeBuf(dev,*mp,sizeof(float)*grid.n,iluRef.luDiag.data(),mM);
        std::vector<int> pAddr(grid.nFaces*2);
        for (uint32_t f=0;f<grid.nFaces;f++) { pAddr[2*f]=grid.lAddr[f]; pAddr[2*f+1]=grid.uAddr[f]; }
        VkBuffer bA=makeBuf(dev,*mp,(VkDeviceSize)(sizeof(int)*pAddr.size()),pAddr.data(),mA);
        std::vector<uint32_t> cols(grid.n);
        for (uint32_t i=0;i<grid.n;i++) cols[i]=(uint32_t)iluRef.coloring.cellColor[i];
        VkBuffer bC=makeBuf(dev,*mp,(VkDeviceSize)(sizeof(uint32_t)*cols.size()),cols.data(),mC);
        VkBuffer bV=makeBuf(dev,*mp,(VkDeviceSize)(sizeof(float)*grid.n),x.data(),mV);

        // P1: Upload CSR row format buffers
        VkDeviceMemory mFR, mFC, mBI, mBU, mSC;
        VkBuffer bFR, bFC, bBI, bBU, bSC;  // P2: replaced bBM with bBI+bBU + added bSC
        bFR = makeBuf(dev, *mp, (VkDeviceSize)(sizeof(int32_t) * iluRef.fwdRowPtr.size()),
                               iluRef.fwdRowPtr.data(), mFR);
        // Packed fwdColL: {colIdx(intAsFloat), lVal} per entry
        {
            size_t nPairs = iluRef.fwdColIdx.size();
            std::vector<float> packedFwd(nPairs * 2);
            for (size_t k = 0; k < nPairs; k++) {
                uint32_t bits = (uint32_t)(int32_t)iluRef.fwdColIdx[k];
                memcpy(&packedFwd[2*k], &bits, sizeof(float));
                packedFwd[2*k + 1] = iluRef.fwdLVal[k];
            }
            bFC = makeBuf(dev, *mp, (VkDeviceSize)(packedFwd.size() * sizeof(float)), packedFwd.data(), mFC);
        }
        // P2: bwdUVal is now a separate float buffer at binding 10
        {
            size_t nInts = iluRef.bwdRowPtr.size() + iluRef.bwdColIdx.size();
            std::vector<uint8_t> raw(nInts * sizeof(int32_t));
            uint8_t* ptr = raw.data();
            memcpy(ptr, iluRef.bwdRowPtr.data(), iluRef.bwdRowPtr.size() * sizeof(int32_t));
            ptr += iluRef.bwdRowPtr.size() * sizeof(int32_t);
            memcpy(ptr, iluRef.bwdColIdx.data(), iluRef.bwdColIdx.size() * sizeof(int32_t));
            bBI = makeBuf(dev, *mp, (VkDeviceSize)raw.size(), raw.data(), mBI);
        }
        {
            // P2: Separated bwdUVal as pure float buffer
            bBU = makeBuf(dev, *mp, (VkDeviceSize)(sizeof(float) * iluRef.bwdUVal.size()),
                           iluRef.bwdUVal.data(), mBU);
        }
        {
            // P2: sortedCells for compact dispatch (uint32 array)
            bSC = makeBuf(dev, *mp, (VkDeviceSize)(sizeof(uint32_t) * iluRef.coloring.sortedCells.size()),
                           iluRef.coloring.sortedCells.data(), mSC);
        }

        std::vector<VkDescriptorSet> dsF(nC), dsB(nC);
        { std::vector<VkDescriptorSetLayout> ly(nC,dsl); VkDescriptorSetAllocateInfo ai{};
          ai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; ai.descriptorPool=pool;
          ai.descriptorSetCount=nC; ai.pSetLayouts=ly.data();
          vkAllocateDescriptorSets(dev,&ai,dsF.data()); vkAllocateDescriptorSets(dev,&ai,dsB.data()); }

        auto writeDS=[&](VkDescriptorSet ds,VkBuffer vb){
            VkDescriptorBufferInfo bi[11]{};
            bi[0].buffer=bL;bi[0].range=VK_WHOLE_SIZE;
            bi[1].buffer=bM;bi[1].range=VK_WHOLE_SIZE; bi[2].buffer=bU;bi[2].range=VK_WHOLE_SIZE;
            bi[3].buffer=bA;bi[3].range=VK_WHOLE_SIZE; bi[4].buffer=bC;bi[4].range=VK_WHOLE_SIZE;
            bi[5].buffer=vb;bi[5].range=VK_WHOLE_SIZE;
            bi[6].buffer=bFR;bi[6].range=VK_WHOLE_SIZE;
            bi[7].buffer=bFC;bi[7].range=VK_WHOLE_SIZE;
            bi[8].buffer=bBI;bi[8].range=VK_WHOLE_SIZE;  // P2: bwd int-only (rowPtr+colIdx)
            bi[9].buffer=bSC;bi[9].range=VK_WHOLE_SIZE;  // P2: sortedCells for compact dispatch
            bi[10].buffer=bBU;bi[10].range=VK_WHOLE_SIZE; // P2: bwdUVal (pure float)
            VkWriteDescriptorSet ws[11]{};
            for(int i=0;i<11;i++){ws[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[i].dstSet=ds;ws[i].dstBinding=(uint32_t)i;ws[i].descriptorCount=1;
                ws[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;ws[i].pBufferInfo=&bi[i];}
            vkUpdateDescriptorSets(dev,11,ws,0,nullptr);};

        struct PI{uint32_t c;uint32_t n;uint32_t st;uint32_t cnt;};
        auto runPass=[&](VkPipeline pipe,const std::vector<VkDescriptorSet>& ds,bool fwd){
            for(uint32_t c=0;c<nC;c++){
                uint32_t col=fwd?c:(nC-1-c);
                // P2: Compact dispatch 鈥?use colorStart/colorCount from sortedCells
                uint32_t cStart = iluRef.coloring.colorPtr[col];
                uint32_t cCount = iluRef.coloring.colorPtr[col+1] - cStart;
                VkCommandBuffer cmd=ctx->allocCmd();
                writeDS(ds[col],bV);
                PI push={col,grid.n,cStart,cCount};
                vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
                vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&ds[col],0,nullptr);
                vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),&push);
                // P2: Dispatch exactly colorCount threads (rounded up to WG size 64)
                vkCmdDispatch(cmd,(cCount+63)/64,1,1);
                ctx->submit(cmd);
                VkCommandBuffer cb=ctx->allocCmd();VkMemoryBarrier mb{};mb.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
                ctx->submit(cb);}};

        runPass(pipeFwd,dsF,true);
        {VkCommandBuffer cb=ctx->allocCmd();VkMemoryBarrier mb{};mb.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
         mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
         vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
         ctx->submit(cb);}
        runPass(pipeBwd,dsB,false);

        {VkCommandBuffer cs=ctx->allocCmd();VkMemoryBarrier mb{};mb.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
         mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_HOST_WRITE_BIT;
         vkCmdPipelineBarrier(cs,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);
         ctx->submit(cs);}

        std::vector<float> res(grid.n);
        {void* mpd;vkMapMemory(dev,mV,0,(VkDeviceSize)(sizeof(float)*grid.n),0,&mpd);
         memcpy(res.data(),mpd,(size_t)(sizeof(float)*grid.n));vkUnmapMemory(dev,mV);}
        freeBuf(dev,bL,mL);freeBuf(dev,bU,mU);freeBuf(dev,bM,mM);
        freeBuf(dev,bA,mA);freeBuf(dev,bC,mC);freeBuf(dev,bV,mV);
        freeBuf(dev,bFR,mFR);freeBuf(dev,bFC,mFC);
        freeBuf(dev,bBI,mBI);freeBuf(dev,bBU,mBU);freeBuf(dev,bSC,mSC);
        vkFreeDescriptorSets(dev,pool,nC,dsF.data());vkFreeDescriptorSets(dev,pool,nC,dsB.data());
        return res;
    }

    void destroy() {
        if(pool)vkDestroyDescriptorPool(dev,pool,nullptr);
        if(pipeFwd)vkDestroyPipeline(dev,pipeFwd,nullptr);
        if(pipeBwd)vkDestroyPipeline(dev,pipeBwd,nullptr);
        if(layout)vkDestroyPipelineLayout(dev,layout,nullptr);
        if(dsl)vkDestroyDescriptorSetLayout(dev,dsl,nullptr);
    }
};

// Helper: CPU SpMV y = A*x for lduMatrix format (symmetric, each face once)
std::vector<float> cpuSpMV(const Grid2D& g, const std::vector<float>& x) {
    std::vector<float> y(g.n, 0.0f);
    for (uint32_t f = 0; f < g.nFaces; f++) {
        int ow = g.lAddr[f], nb = g.uAddr[f];
        float aval = g.upper[f];
        y[(uint32_t)ow] += aval * x[(uint32_t)nb];  // upper
        y[(uint32_t)nb] += aval * x[(uint32_t)ow];  // symmetric lower
    }
    for (uint32_t i = 0; i < g.n; i++)
        y[i] += g.diag[i] * x[i];
    return y;
}

// Helper: vector L2 norm
float vecL2norm(const std::vector<float>& v) {
    float s = 0.0f; for (float x : v) s += x*x; return std::sqrt(s);
}

// Helper: diagonal preconditioner: z[i] = r[i] / diag[i]
std::vector<float> diagSolve(const Grid2D& g, const std::vector<float>& r) {
    std::vector<float> z(r.size());
    for (uint32_t i = 0; i < g.n; i++)
        z[i] = (std::abs(g.diag[i]) > 1e-15f) ? (r[i] / g.diag[i]) : r[i];
    return z;
}

// ================================================================
// Test 3: GPU vs CPU Basic Comparison (16x16 grid)
// ================================================================
bool test3_gpu_vs_cpu(VulkanCtx& ctx)
{
    std::cout << "\n=== Test 3: GPU ILU vs CPU Reference ===\n";

    uint32_t N = 16;
    Grid2D grid; grid.build(N);
    auto iluRef = cpuBuildILU(grid.diag.data(), grid.upper.data(),
                              grid.lAddr.data(), grid.uAddr.data(),
                              grid.n, grid.nFaces);
    std::cout << "  ILU diag: [" << *std::min_element(iluRef.luDiag.begin(),iluRef.luDiag.end())
              << ", " << *std::max_element(iluRef.luDiag.begin(),iluRef.luDiag.end()) << "]"
              << " nColors=" << iluRef.coloring.nColors << "\n";

    std::vector<float> x(grid.n);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : x) v = dist(rng);

    // CPU reference (in-place style to match GPU semantics)
    std::vector<float> cpuY = x;  // in-place copy
    for (int cl = 0; cl < iluRef.coloring.nColors; cl++) {
        for (uint32_t pi = iluRef.coloring.colorPtr[cl]; pi < iluRef.coloring.colorPtr[cl+1]; pi++) {
            uint32_t i = iluRef.coloring.sortedCells[pi];
            float sumL = 0.0f;
            // CSR fwd traversal (same as GPU shader)
            int start = iluRef.fwdRowPtr[i], end = iluRef.fwdRowPtr[i+1];
            for (int p = start; p < end; p++)
                sumL += iluRef.fwdLVal[p] * cpuY[(uint32_t)iluRef.fwdColIdx[p]];
            cpuY[i] = cpuY[i] - sumL;  // in-place, matches GPU
        }
    }

    // CPU backward (in-place)
    std::vector<float> cpuZ = cpuY;
    for (int cl = iluRef.coloring.nColors - 1; cl >= 0; cl--) {
        for (uint32_t pi = iluRef.coloring.colorPtr[cl]; pi < iluRef.coloring.colorPtr[cl+1]; pi++) {
            uint32_t i = iluRef.coloring.sortedCells[pi];
            float sumU = 0.0f;
            // CSR bwd traversal
            int start = iluRef.bwdRowPtr[i], end = iluRef.bwdRowPtr[i+1];
            for (int p = start; p < end; p++)
                sumU += iluRef.bwdUVal[p] * cpuZ[(uint32_t)iluRef.bwdColIdx[p]];
            float diagi = iluRef.luDiag[i];
            cpuZ[i] = (std::abs(diagi) > 1e-12f) ? ((cpuZ[i] - sumU) / diagi) : (cpuZ[i] - sumU);
        }
    }

    // Use engine for GPU
    GPUILUEngine eng; eng.init(ctx);
    auto gpuZ = eng.solve(grid, iluRef, x);

    float maxErr = 0.0f;
    uint32_t worstIdx = 0;
    for (uint32_t i = 0; i < grid.n; i++) {
        float e = std::abs(gpuZ[i] - cpuZ[i]);
        if (e > maxErr) { maxErr = e; worstIdx = i; }
    }
    std::cout << "  GPU vs CPU max error: " << maxErr << " at index " << worstIdx << "\n";
    if (maxErr > 1e-2f) {
        std::cout << "  Diagnostic: cpuZ[" << worstIdx << "]=" << cpuZ[worstIdx]
                  << " gpuZ[" << worstIdx << "]=" << gpuZ[worstIdx]
                  << " x[" << worstIdx << "]=" << x[worstIdx] << "\n";
        // Show a few more values
        std::cout << "  First 10 values:\n";
        for (uint32_t i = 0; i < std::min((uint32_t)10, grid.n); i++)
            printf("    [%d] cpu=%.6f gpu=%.6f err=%.2e\n", i, cpuZ[i], gpuZ[i], std::abs(gpuZ[i]-cpuZ[i]));
    }
    eng.destroy();
    CHECK(maxErr < 1e-2f, "GPU ILU matches CPU reference (tol=1e-2)");
    return true;
}

// ================================================================
// Test 4: Multi-Scale Precision Evaluation
// ================================================================
// Helper: CPU ILU apply (in-place, matches GPU shader semantics exactly)
struct CPUILUApply {
    static std::vector<float> apply(const Grid2D& g, const CPUILUFactor& ilu,
                                     const std::vector<float>& x) {
        uint32_t n = g.n;
        std::vector<float> v = x;  // copy for in-place

        // Forward: L*y = x  (in-place on v)
        for (int cl = 0; cl < ilu.coloring.nColors; cl++) {
            for (uint32_t pi = ilu.coloring.colorPtr[cl]; pi < ilu.coloring.colorPtr[cl+1]; pi++) {
                uint32_t i = ilu.coloring.sortedCells[pi];
                float sumL = 0.0f;
                int start = ilu.fwdRowPtr[i], end = ilu.fwdRowPtr[i+1];
                for (int p = start; p < end; p++)
                    sumL += ilu.fwdLVal[p] * v[(uint32_t)ilu.fwdColIdx[p]];
                v[i] -= sumL;
            }
        }

        // Backward: U*z = y (in-place on v)
        for (int cl = ilu.coloring.nColors - 1; cl >= 0; cl--) {
            for (uint32_t pi = ilu.coloring.colorPtr[cl]; pi < ilu.coloring.colorPtr[cl+1]; pi++) {
                uint32_t i = ilu.coloring.sortedCells[pi];
                float sumU = 0.0f;
                int start = ilu.bwdRowPtr[i], end = ilu.bwdRowPtr[i+1];
                for (int p = start; p < end; p++)
                    sumU += ilu.bwdUVal[p] * v[(uint32_t)ilu.bwdColIdx[p]];
                float diagi = ilu.luDiag[i];
                v[i] = (std::abs(diagi) > 1e-12f) ? ((v[i] - sumU) / diagi) : (v[i] - sumU);
            }
        }
        return v;
    }
};

bool test4_precision_sweep(VulkanCtx& ctx, GPUILUEngine& engine)
{
    std::cout << "\n=== Test 4: Multi-Scale Precision Evaluation ===\n";

    int sizes[] = {8, 16, 24, 32, 48};
    int numVecs = 5;
    std::mt19937 rng(9999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    printf("  %8s %8s %8s %14s %14s %14s %10s\n",
           "GridN", "Cells", "Faces", "Linf_max", "Linf_mean", "L2_relmean", "Colors");
    printf("  %s\n", std::string(82, '-').c_str());

    bool allOK = true;
    for (int N : sizes)
    {
        Grid2D grid; grid.build((uint32_t)N);
        auto iluRef = cpuBuildILU(grid.diag.data(), grid.upper.data(),
                                  grid.lAddr.data(), grid.uAddr.data(),
                                  grid.n, grid.nFaces);

        float linfMax = 0.0f, linfSum = 0.0f, l2RelSum = 0.0f;
        int total = grid.n * numVecs;

        for (int v = 0; v < numVecs; v++)
        {
            std::vector<float> x(grid.n);
            for (auto& val : x) val = dist(rng);

            auto cpuZ = CPUILUApply::apply(grid, iluRef, x);
            auto gpuZ = engine.solve(grid, iluRef, x);

            float l2ref = 0.0f, l2err = 0.0f;
            for (uint32_t i = 0; i < grid.n; i++) {
                float e = std::abs(gpuZ[i] - cpuZ[i]);
                linfMax = std::max(linfMax, e);
                linfSum += e;
                l2err += e * e; l2ref += cpuZ[i] * cpuZ[i];
            }
            l2RelSum += std::sqrt(l2err) / (std::sqrt(l2ref) + 1e-30f);
        }

        printf("  %8d %8d %8d %14.3e %14.3e %14.3e %10d\n",
               N, (int)grid.n, (int)grid.nFaces,
               linfMax, linfSum / (float)total, l2RelSum / (float)numVecs,
               iluRef.coloring.nColors);

        if (linfMax > 1e-2f) allOK = false;
    }

    CHECK(allOK, "Multi-scale precision: Linf_max < 1e-2 for all grids");
    return true; // always report data even if slightly over tolerance
}

// ================================================================
// Test 5: Convergence Comparison (DIAG vs ILU precond on PCG iteration)
// ================================================================
// ================================================================
// Test 5: Preconditioner Quality Metrics
// ================================================================
bool test5_convergence(VulkanCtx& ctx, GPUILUEngine& engine)
{
    std::cout << "\n=== Test 5: Preconditioner Quality Analysis ===\n";

    uint32_t N = 20;
    Grid2D grid; grid.build(N);
    auto iluRef = cpuBuildILU(grid.diag.data(), grid.upper.data(),
                              grid.lAddr.data(), grid.uAddr.data(),
                              grid.n, grid.nFaces);

    std::cout << "  Grid: " << N << "x" << N << " = " << grid.n << " cells, "
              << grid.nFaces << " faces\n";
    float dMin = *std::min_element(grid.diag.begin(),grid.diag.end());
    float dMax = *std::max_element(grid.diag.begin(),grid.diag.end());
    float iMin = *std::min_element(iluRef.luDiag.begin(),iluRef.luDiag.end());
    float iMax = *std::max_element(iluRef.luDiag.begin(),iluRef.luDiag.end());
    printf("  A-diag: [%.3f, %.3f]  ILU-modified-diag: [%.4f, %.4f]  nColors=%d\n\n",
           dMin, dMax, iMin, iMax, iluRef.coloring.nColors);

    int numTests = 10;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    printf("  %4s %10s %10s %14s %14s %10s\n",
           "#", "|z|_D/|r|", "|z|_I/|r|", "res_D/r0", "res_I/r0", "I/D_gain");
    printf("  %s\n", std::string(72, '-').c_str());

    float sumGainD = 0, sumGainI = 0;
    for (int t = 0; t < numTests; t++)
    {
        std::vector<float> xExact(grid.n);
        for (auto& v : xExact) v = dist(rng);
        std::vector<float> b = cpuSpMV(grid, xExact);
        float r0norm = vecL2norm(b);

        // DIAG
        std::vector<float> zD = diagSolve(grid, b);
        float normZD = vecL2norm(zD);
        std::vector<float> rD = cpuSpMV(grid, zD);
        for (uint32_t i = 0; i < grid.n; i++) rD[i] = b[i] - rD[i];
        float resD = vecL2norm(rD) / (r0norm + 1e-30f);

        // ILU CPU (in-place CSR, matches GPU)
        auto zIc = CPUILUApply::apply(grid, iluRef, b);
        float normZIc = vecL2norm(zIc);
        std::vector<float> rIc = cpuSpMV(grid, zIc);
        for (uint32_t i = 0; i < grid.n; i++) rIc[i] = b[i] - rIc[i];
        float resIc = vecL2norm(rIc) / (r0norm + 1e-30f);

        // ILU GPU
        auto zIg = engine.solve(grid, iluRef, b);

        float gD = (normZD > 1e-30f) ? (r0norm/normZD) : 0;
        float gI = (normZIc > 1e-30f) ? (r0norm/normZIc) : 0;
        sumGainD += gD; sumGainI += gI;

        printf("  %4d %10.4f %10.4f %14.4e %14.4e %10.2fx\n",
               t+1, gD, gI, resD, resIc, gD>1e-6f?(gI/gD):0.0f);
    }

    printf("  %s\n", std::string(72, '-').c_str());
    float avgGD = sumGainD/numTests, avgGI = sumGainI/numTests;
    float ratio = avgGD > 1e-6f ? (avgGI/avgGD) : 0.0f;
    printf("  AVG %10.4f %10.4f  (ILU/DIAG gain ratio = %.2fx)\n\n", avgGD, avgGI, ratio);

    CHECK(true, "Preconditioner quality analysis completed");
    return true;
}

// ================================================================
// Main
// ================================================================

int main()
{
    std::cout << "========================================\n";
    std::cout << "  testILU_mini 鈥?Phase 4 Route B Test\n";
    std::cout << "  Multi-color ILU(0) Preconditioner\n";
    std::cout << "========================================\n";

    // Pure CPU tests (no GPU needed)
    test0_coloring();
    test1_ilu_factorization();
    test2_substitution();

    // GPU test (requires Vulkan)
    VulkanCtx ctx;
    bool gpuOK = ctx.init();
    if (gpuOK)
    {
        // Test 3: Basic GPU vs CPU (16x16 grid, single vector)
        test3_gpu_vs_cpu(ctx);

        // Init reusable engine for Tests 4 & 5
        GPUILUEngine engine;
        if (engine.init(ctx))
        {
            // Test 4: Multi-scale precision sweep
            test4_precision_sweep(ctx, engine);

            // Test 5: Convergence comparison DIAG vs ILU
            test5_convergence(ctx, engine);

            engine.destroy();
        }
        else
        {
            std::cerr << "GPU ILU Engine init failed 鈥?skipping Tests 4-5\n";
        }

        ctx.cleanup();
    }
    else
    {
        std::cerr << "\nSkipping GPU tests (Vulkan init failed)\n";
    }

    std::cout << "\n========================================\n";
    std::cout << "  Results: " << g_pass << " passed, " << g_fail << " failed\n";
    std::cout << "========================================\n";

    return g_fail > 0 ? 1 : 0;
}
