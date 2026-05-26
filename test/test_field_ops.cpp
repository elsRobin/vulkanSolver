/*---------------------------------------------------------------------------*\
  testFieldOps.C — Standalone test for VulkanFieldOps

  Generates a synthetic hex mesh, uploads to VulkanMeshTopology,
  then tests each field operation against CPU reference results.

  No external dependency — uses raw Vulkan + minimal stubs.
\*---------------------------------------------------------------------------*/

#define NOMINMAX
// Standalone mode: skip standard library headers in vulkanMeshTopology.H

#include "vulkan_standalone.hpp"
#include "vulkan_mesh_topology.hpp"
#include "vulkan_field_ops.hpp"

#include <cstring>
#include <cmath>
#include <cstdio>
#include <vector>

// ============================================================================
// VulkanComputeContext implementation
// In VULKAN_STANDALONE mode: provided by vulkanSolver.C in the linked library.
// In non-VULKAN_STANDALONE mode: provided here (for standalone builds).
// ============================================================================

void Foam::VulkanComputeContext::printInfo() const
{
    VkPhysicalDeviceProperties dp;
    vkGetPhysicalDeviceProperties(physicalDevice_, &dp);
    printf("GPU: %s\n", dp.deviceName);
    printf("Vulkan API: %d.%d.%d\n",
           VK_VERSION_MAJOR(dp.apiVersion),
           VK_VERSION_MINOR(dp.apiVersion),
           VK_VERSION_PATCH(dp.apiVersion));
}

// ============================================================================
// TestBuffer — RAII wrapper for VkBuffer
// ============================================================================
struct TestBuffer
{
    VkBuffer     buf;
    VkDeviceMemory  mem;
    VkDevice     device;
    void*        mapped;
    VkDeviceSize size;

    TestBuffer()
        : buf(VK_NULL_HANDLE), mem(VK_NULL_HANDLE),
          device(VK_NULL_HANDLE), mapped(nullptr), size(0) {}

    ~TestBuffer() { destroy(); }

    bool createStaging(VkPhysicalDeviceMemoryProperties memProps,
                        VkDevice dev, VkDeviceSize sz)
    {
        device = dev;
        size   = sz;

        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size  = sz;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
            return false;

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, buf, &mr);

        uint32_t mt = ~0u;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags &
                 (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)))
            {
                mt = i;
                break;
            }
        }
        if (mt == ~0u) return false;

        VkMemoryAllocateInfo ai{};
        ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize  = mr.size;
        ai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
        {
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            return false;
        }

        vkBindBufferMemory(dev, buf, mem, 0);
        vkMapMemory(dev, mem, 0, sz, 0, &mapped);
        return true;
    }

    bool createDeviceLocal(VkPhysicalDeviceMemoryProperties memProps,
                           VkDevice dev, VkDeviceSize sz,
                           VkBufferUsageFlags extraUsage = 0)
    {
        device = dev;
        size   = sz;

        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size  = sz;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT | extraUsage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
            return false;

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, buf, &mr);

        uint32_t mt = ~0u;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags &
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                mt = i;
                break;
            }
        }
        if (mt == ~0u) return false;

        VkMemoryAllocateInfo ai{};
        ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize  = mr.size;
        ai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
        {
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            return false;
        }

        vkBindBufferMemory(dev, buf, mem, 0);
        return true;
    }

    void upload(const void* src, VkDeviceSize sz)
    {
        if (mapped && sz <= size)
            std::memcpy(mapped, src, sz);
    }

    void download(void* dst, VkDeviceSize sz)
    {
        if (mapped && sz <= size)
            std::memcpy(dst, mapped, sz);
    }

    void destroy()
    {
        if (device != VK_NULL_HANDLE)
        {
            if (mapped) { vkUnmapMemory(device, mem); mapped = nullptr; }
            if (buf != VK_NULL_HANDLE) { vkDestroyBuffer(device, buf, nullptr); buf = VK_NULL_HANDLE; }
            if (mem != VK_NULL_HANDLE) { vkFreeMemory(device, mem, nullptr); mem = VK_NULL_HANDLE; }
            device = VK_NULL_HANDLE;
        }
    }
};

// ============================================================================
// Upload helper: staging -> device-local
// ============================================================================
static bool uploadToDevice
(
    Foam::VulkanComputeContext& ctx,
    TestBuffer& staging,
    TestBuffer& devBuf,
    VkDeviceSize sz
)
{
    VkCommandBuffer cmd = ctx.createCommandBuffer();
    if (cmd == VK_NULL_HANDLE) return false;

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = sz;
    vkCmdCopyBuffer(cmd, staging.buf, devBuf.buf, 1, &region);

    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = devBuf.buf;
    barrier.offset = 0;
    barrier.size   = sz;
    vkCmdPipelineBarrier
    (
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 1, &barrier, 0, nullptr
    );

    ctx.submitCommandBuffer(cmd);
    return true;
}

// ============================================================================
// Download helper: device-local -> staging
// ============================================================================
static bool downloadToHost
(
    Foam::VulkanComputeContext& ctx,
    VkBuffer     devBuf,
    TestBuffer& staging,
    VkDeviceSize sz
)
{
    VkCommandBuffer cmd = ctx.createCommandBuffer();
    if (cmd == VK_NULL_HANDLE) return false;

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = sz;
    vkCmdCopyBuffer(cmd, devBuf, staging.buf, 1, &region);

    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask    = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask    = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = staging.buf;
    barrier.offset = 0;
    barrier.size   = sz;
    vkCmdPipelineBarrier
    (
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0, 0, nullptr, 1, &barrier, 0, nullptr
    );

    ctx.submitCommandBuffer(cmd);
    return true;
}

// ============================================================================
// Check helper
// ============================================================================
static bool checkResult
(
    const char* name,
    const float* gpu,
    const float* cpu,
    int          n,
    float        tol = 1e-3f
)
{
    float maxErr = 0.0f;
    int   nErr   = 0;
    for (int i = 0; i < n; i++)
    {
        float err    = std::abs(gpu[i] - cpu[i]);
        float denom  = std::max(std::abs(cpu[i]), 1e-10f);
        float relErr = err / denom;
        if (relErr > maxErr) maxErr = relErr;
        if (relErr > tol)    nErr++;
    }

    bool pass = (nErr == 0);
    printf("  [%s] %-20s — max rel err: %.2e, failures: %d/%d\n",
           pass ? "PASS" : "FAIL", name, maxErr, nErr, n);
    return pass;
}

static bool checkResultVec3
(
    const char* name,
    const float* gpu,
    const float* cpu,
    int n,               // number of vec3 elements
    float tol = 1e-3f
)
{
    float maxErr = 0.0f;
    int nErr = 0;
    for (int i = 0; i < n * 3; i++)
    {
        float err = std::abs(gpu[i] - cpu[i]);
        float denom = std::max(std::abs(cpu[i]), 1e-10f);
        float relErr = err / denom;
        if (relErr > maxErr) maxErr = relErr;
        if (relErr > tol) nErr++;
    }

    bool pass = (nErr == 0);
    printf("  [%s] %-20s — max rel err: %.2e, failures: %d/%d (vec3)\n",
           pass ? "PASS" : "FAIL", name, maxErr, nErr, n * 3);
    return pass;
}

static bool checkResultTensor
(
    const char* name,
    const float* gpu,
    const float* cpu,
    int n,               // number of cells (each has 9 floats)
    float tol = 1e-3f
)
{
    float maxErr = 0.0f;
    int nErr = 0;
    for (int i = 0; i < n * 9; i++)
    {
        float err = std::abs(gpu[i] - cpu[i]);
        float denom = std::max(std::abs(cpu[i]), 1e-10f);
        float relErr = err / denom;
        if (relErr > maxErr) maxErr = relErr;
        if (relErr > tol) nErr++;
    }

    bool pass = (nErr == 0);
    printf("  [%s] %-20s — max rel err: %.2e, failures: %d/%d (tensor 9/cell)\n",
           pass ? "PASS" : "FAIL", name, maxErr, nErr, n * 9);
    return pass;
}

// ============================================================================
// Synthetic hex mesh (standalone, no external dependency)
// ============================================================================
struct SyntheticMesh
{
    int nx, ny, nz;
    int nCells;
    int nInternalFaces;
    int nBoundaryFaces;
    int nTotalFaces;

    std::vector<int32_t> owner;
    std::vector<int32_t> neighbour;
    std::vector<float>   Sf;
    std::vector<float>   SfVec;      // vec3 per face (nTotalFaces*3)
    std::vector<float>   V;
    std::vector<float>   interpW;

    // Color groups
    std::vector<std::vector<int32_t>> colorGroups;
    int nColors;

    void generate(int _nx, int _ny, int _nz)
    {
        nx = _nx; ny = _ny; nz = _nz;
        nCells = nx * ny * nz;
        owner.clear();
        neighbour.clear();

        // Internal faces (x, y, z directions)
        // x-faces
        for (int iz = 0; iz < nz; iz++)
            for (int iy = 0; iy < ny; iy++)
                for (int ix = 0; ix < nx-1; ix++)
                {
                    int own = ix + iy*nx + iz*nx*ny;
                    int nei = (ix+1) + iy*nx + iz*nx*ny;
                    owner.push_back(own);
                    neighbour.push_back(nei);
                }

        // y-faces
        for (int iz = 0; iz < nz; iz++)
            for (int iy = 0; iy < ny-1; iy++)
                for (int ix = 0; ix < nx; ix++)
                {
                    int own = ix + iy*nx + iz*nx*ny;
                    int nei = ix + (iy+1)*nx + iz*nx*ny;
                    owner.push_back(own);
                    neighbour.push_back(nei);
                }

        // z-faces
        for (int iz = 0; iz < nz-1; iz++)
            for (int iy = 0; iy < ny; iy++)
                for (int ix = 0; ix < nx; ix++)
                {
                    int own = ix + iy*nx + iz*nx*ny;
                    int nei = ix + iy*nx + (iz+1)*nx*ny;
                    owner.push_back(own);
                    neighbour.push_back(nei);
                }

        nInternalFaces = (int)owner.size();

        // Boundary faces (simple: pad with extra faces)
        nBoundaryFaces = 2*(nx*ny + nx*nz + ny*nz);
        nTotalFaces = nInternalFaces + nBoundaryFaces;

        // Sf: face area magnitude = 1.0 for unit cubes
        Sf.assign(nTotalFaces, 1.0f);

        // SfVec: face area vectors (vec3 per face)
        // For unit cube mesh: x-faces=(1,0,0), y-faces=(0,1,0), z-faces=(0,0,1)
        // Boundary faces: same direction, magnitude 1.0
        SfVec.resize(nTotalFaces * 3, 0.0f);
        {
            // x-faces: normal = (1,0,0), count = ny*nz*(nx-1)
            int nxFaces = ny * nz * (nx - 1);
            for (int i = 0; i < nxFaces; i++) { SfVec[i*3] = 1.0f; }
            int offset = nxFaces;
            // y-faces: normal = (0,1,0), count = nz*nx*(ny-1)
            int nyFaces = nz * nx * (ny - 1);
            for (int i = 0; i < nyFaces; i++) { SfVec[(offset+i)*3 + 1] = 1.0f; }
            offset += nyFaces;
            // z-faces: normal = (0,0,1), count = nx*ny*(nz-1)
            int nzFaces = nx * ny * (nz - 1);
            for (int i = 0; i < nzFaces; i++) { SfVec[(offset+i)*3 + 2] = 1.0f; }
            offset += nzFaces;
            // Boundary faces: simplified, use (1,0,0) for all
            for (int i = offset; i < nTotalFaces; i++) { SfVec[i*3] = 1.0f; }
        }

        // V: cell volume = 1.0
        V.assign(nCells, 1.0f);
        // interpW: 0.5 for uniform mesh
        interpW.assign(nTotalFaces, 0.5f);

        // Simple coloring: color by (own % 4)
        colorGroups.clear();
        std::vector<int> faceColor(nInternalFaces, -1);
        nColors = 0;
        for (int f = 0; f < nInternalFaces; f++)
        {
            int c = owner[f] % 4;
            if (c >= (int)colorGroups.size())
                colorGroups.resize(c + 1);
            colorGroups[c].push_back(f);
            faceColor[f] = c;
        }
        nColors = (int)colorGroups.size();

        printf("Mesh: %dx%dx%d = %d cells, %d internal, %d total faces, %d colors\n",
               nx, ny, nz, nCells, nInternalFaces, nTotalFaces, nColors);
    }

    // Get raw pointers for initializeRaw()
    void getColorGroupData
    (
        const int32_t**& groupArrs,
        int32_t*&  groupSizes
    )
    {
        groupArrs  = new const int32_t*[nColors];
        groupSizes = new int32_t[nColors];
        for (int c = 0; c < nColors; c++)
        {
            groupSizes[c]  = (int32_t)colorGroups[c].size();
            groupArrs[c]  = colorGroups[c].data();
        }
    }
};

// ============================================================================
// Main test
// ============================================================================
int main()
{
    printf("=== VulkanFieldOps Standalone Test ===\n\n");

    // Init Vulkan
    Foam::VulkanComputeContext ctx;
    if (!ctx.init())
    {
        fprintf(stderr, "FATAL: VulkanComputeContext::init() failed\n");
        return 1;
    }
    ctx.printInfo();

    VkPhysicalDeviceMemoryProperties memProps = ctx.memProps();
    VkDevice dev = ctx.device();

    // Generate synthetic mesh
    SyntheticMesh mesh;
    mesh.generate(4, 4, 4);  // 64 cells

    // Get color group data
    const int32_t** colorGroupArrs = nullptr;
    int32_t*  colorGroupSizes = nullptr;
    mesh.getColorGroupData(colorGroupArrs, colorGroupSizes);

    // Create VulkanMeshTopology via initializeRaw()
    Foam::VulkanMeshTopology meshTopo(ctx);
    if (!meshTopo.initializeRaw
        (
            mesh.owner.data(),
            mesh.neighbour.data(),
            mesh.nInternalFaces,
            mesh.Sf.data(),
            mesh.SfVec.data(),       // vec3 per face
            mesh.nTotalFaces,
            mesh.V.data(),
            mesh.nCells,
            mesh.interpW.data(),
            mesh.nColors,
            colorGroupArrs,
            colorGroupSizes
        ))
    {
        fprintf(stderr, "FATAL: VulkanMeshTopology::initializeRaw() failed\n");
        return 1;
    }
    meshTopo.printInfo();

    // Create VulkanFieldOps
    Foam::VulkanFieldOps::Config cfg;
    cfg.localSizeX = 256;
    cfg.verbose    = true;

    Foam::VulkanFieldOps fieldOps(ctx, meshTopo, cfg);
    if (!fieldOps.init())
    {
        fprintf(stderr, "FATAL: VulkanFieldOps::init() failed\n");
        return 1;
    }
    fieldOps.printInfo();

    int nPass = 0, nFail = 0;
    int nCells        = mesh.nCells;
    (void)mesh.nInternalFaces;
    (void)mesh.nTotalFaces;

    // ---- Test 1: computeRAU ----
    printf("\n--- Test 1: computeRAU ---\n");
    {
        std::vector<float> A(nCells);
        std::vector<float> cpuRAU(nCells);
        for (int i = 0; i < nCells; i++)
        {
            A[i]     = 0.1f + (float)(i % 7) * 0.3f + 1e-6f; // avoid zero
            cpuRAU[i] = 1.0f / A[i];
        }

        TestBuffer sA, devA, devRAU;
        sA.createStaging(memProps, dev, nCells * sizeof(float));
        devA.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        devRAU.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        sA.upload(A.data(), nCells * sizeof(float));
        uploadToDevice(ctx, sA, devA, nCells * sizeof(float));

        fieldOps.computeRAU(devA.buf, devRAU.buf, nCells);

        TestBuffer sResult;
        sResult.createStaging(memProps, dev, nCells * sizeof(float));
        downloadToHost(ctx, devRAU.buf, sResult, nCells * sizeof(float));
        std::vector<float> gpuRAU(nCells);
        sResult.download(gpuRAU.data(), nCells * sizeof(float));

        if (checkResult("computeRAU", gpuRAU.data(), cpuRAU.data(), nCells))
            nPass++; else nFail++;
    }

    // ---- Test 2: interpolate ----
    printf("\n--- Test 2: interpolate ---\n");
    {
        std::vector<float> phiCell(nCells);
        for (int i = 0; i < nCells; i++)
            phiCell[i] = 1.0f + (float)i * 0.1f;

        // CPU reference (internal faces only)
        std::vector<float> cpuPhiFace(mesh.nInternalFaces);
        for (int f = 0; f < mesh.nInternalFaces; f++)
        {
            float w = mesh.interpW[f];
            cpuPhiFace[f] = w * phiCell[mesh.owner[f]]
                          + (1.0f - w) * phiCell[mesh.neighbour[f]];
        }

        TestBuffer sCell, devCell, devFace;
        sCell.createStaging(memProps, dev, nCells * sizeof(float));
        devCell.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        devFace.createDeviceLocal(memProps, dev, mesh.nInternalFaces * sizeof(float));
        sCell.upload(phiCell.data(), nCells * sizeof(float));
        uploadToDevice(ctx, sCell, devCell, nCells * sizeof(float));

        fieldOps.interpolate
            (devCell.buf, devFace.buf, mesh.nInternalFaces, mesh.nInternalFaces);

        TestBuffer sResult;
        sResult.createStaging(memProps, dev, mesh.nInternalFaces * sizeof(float));
        downloadToHost(ctx, devFace.buf, sResult, mesh.nInternalFaces * sizeof(float));
        std::vector<float> gpuPhiFace(mesh.nInternalFaces);
        sResult.download(gpuPhiFace.data(), mesh.nInternalFaces * sizeof(float));

        if (checkResult("interpolate", gpuPhiFace.data(), cpuPhiFace.data(), mesh.nInternalFaces))
            nPass++; else nFail++;
    }

    // ---- Test 3: updateU ----
    printf("\n--- Test 3: updateU ---\n");
    {
        std::vector<float> HbyA(nCells), rAU(nCells), gradP(nCells);
        for (int i = 0; i < nCells; i++)
        {
            HbyA[i] = (float)i * 0.5f;
            rAU[i]  = 1.0f / (0.1f + (float)i * 0.1f);
            gradP[i] = (float)(i % 5) * 0.2f;
        }

        std::vector<float> cpuU(nCells);
        for (int i = 0; i < nCells; i++)
            cpuU[i] = HbyA[i] - rAU[i] * gradP[i];

        TestBuffer s1, s2, s3, devHbyA, devRAU, devGP, devU;
        s1.createStaging(memProps, dev, nCells * sizeof(float));
        s2.createStaging(memProps, dev, nCells * sizeof(float));
        s3.createStaging(memProps, dev, nCells * sizeof(float));
        devHbyA.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        devRAU.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        devGP.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        devU.createDeviceLocal(memProps, dev, nCells * sizeof(float));

        s1.upload(HbyA.data(), nCells * sizeof(float));
        s2.upload(rAU.data(),   nCells * sizeof(float));
        s3.upload(gradP.data(), nCells * sizeof(float));
        uploadToDevice(ctx, s1, devHbyA, nCells * sizeof(float));
        uploadToDevice(ctx, s2, devRAU,   nCells * sizeof(float));
        uploadToDevice(ctx, s3, devGP,    nCells * sizeof(float));

        fieldOps.updateU(devHbyA.buf, devRAU.buf, devGP.buf, devU.buf, nCells);

        TestBuffer sResult;
        sResult.createStaging(memProps, dev, nCells * sizeof(float));
        downloadToHost(ctx, devU.buf, sResult, nCells * sizeof(float));
        std::vector<float> gpuU(nCells);
        sResult.download(gpuU.data(), nCells * sizeof(float));

        if (checkResult("updateU", gpuU.data(), cpuU.data(), nCells))
            nPass++; else nFail++;
    }

    // ---- Test 4: computeGrad ----
    printf("\n--- Test 4: computeGrad ---\n");
    {
        // Use phiCell from above
        std::vector<float> phiCell(nCells);
        for (int i = 0; i < nCells; i++)
            phiCell[i] = 1.0f + (float)i * 0.1f;

        // Interpolate to faces (CPU)
        std::vector<float> phiFace(mesh.nInternalFaces);
        for (int f = 0; f < mesh.nInternalFaces; f++)
        {
            float w = mesh.interpW[f];
            phiFace[f] = w * phiCell[mesh.owner[f]]
                          + (1.0f - w) * phiCell[mesh.neighbour[f]];
        }

        // CPU Gauss gradient (internal faces only)
        std::vector<float> cpuGrad(nCells, 0.0f);
        for (int f = 0; f < mesh.nInternalFaces; f++)
        {
            float sfx = mesh.Sf[f];
            float pf  = phiFace[f];
            cpuGrad[mesh.owner[f]]    += sfx * pf;
            cpuGrad[mesh.neighbour[f]] -= sfx * pf;
        }
        for (int i = 0; i < nCells; i++)
            cpuGrad[i] /= mesh.V[i];

        // Upload phiFace to GPU
        TestBuffer sFace, devGrad;
        sFace.createStaging(memProps, dev, mesh.nInternalFaces * sizeof(float));
        devGrad.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        sFace.upload(phiFace.data(), mesh.nInternalFaces * sizeof(float));

        TestBuffer sFaceDev;
        sFaceDev.createDeviceLocal(memProps, dev, mesh.nInternalFaces * sizeof(float));
        uploadToDevice(ctx, sFace, sFaceDev, mesh.nInternalFaces * sizeof(float));

        fieldOps.computeGrad(sFaceDev.buf, devGrad.buf, nCells);

        TestBuffer sResult;
        sResult.createStaging(memProps, dev, nCells * sizeof(float));
        downloadToHost(ctx, devGrad.buf, sResult, nCells * sizeof(float));
        std::vector<float> gpuGrad(nCells);
        sResult.download(gpuGrad.data(), nCells * sizeof(float));

        if (checkResult("computeGrad", gpuGrad.data(), cpuGrad.data(), nCells, 1e-3f))
            nPass++; else nFail++;
    }

    // ---- Test 5: interpolateVec3 ----
    printf("\n--- Test 5: interpolateVec3 ---\n");
    {
        std::vector<float> phiCell(nCells * 3);
        for (int i = 0; i < nCells; i++)
        {
            phiCell[i*3]   = 1.0f + (float)i * 0.1f;     // x-component
            phiCell[i*3+1] = 2.0f + (float)i * 0.2f;     // y-component
            phiCell[i*3+2] = 3.0f + (float)i * 0.3f;     // z-component
        }

        // CPU reference (internal faces only)
        std::vector<float> cpuPhiFace(mesh.nInternalFaces * 3);
        for (int f = 0; f < mesh.nInternalFaces; f++)
        {
            float w = mesh.interpW[f];
            int o = mesh.owner[f];
            int n = mesh.neighbour[f];
            for (int c = 0; c < 3; c++)
            {
                cpuPhiFace[f*3+c] = w * phiCell[o*3+c] + (1.0f-w) * phiCell[n*3+c];
            }
        }

        TestBuffer sCell, devCell, devFace;
        sCell.createStaging(memProps, dev, nCells * 3 * sizeof(float));
        devCell.createDeviceLocal(memProps, dev, nCells * 3 * sizeof(float));
        devFace.createDeviceLocal(memProps, dev, mesh.nInternalFaces * 3 * sizeof(float));
        sCell.upload(phiCell.data(), nCells * 3 * sizeof(float));
        uploadToDevice(ctx, sCell, devCell, nCells * 3 * sizeof(float));

        fieldOps.interpolateVec3
            (devCell.buf, devFace.buf, mesh.nInternalFaces, mesh.nInternalFaces);

        TestBuffer sResult;
        sResult.createStaging(memProps, dev, mesh.nInternalFaces * 3 * sizeof(float));
        downloadToHost(ctx, devFace.buf, sResult, mesh.nInternalFaces * 3 * sizeof(float));
        std::vector<float> gpuPhiFace(mesh.nInternalFaces * 3);
        sResult.download(gpuPhiFace.data(), mesh.nInternalFaces * 3 * sizeof(float));

        if (checkResultVec3("interpolateVec3", gpuPhiFace.data(), cpuPhiFace.data(), mesh.nInternalFaces))
            nPass++; else nFail++;
    }

    // ---- Test 6: computeGradVec3 ----
    printf("\n--- Test 6: computeGradVec3 ---\n");
    {
        // Use same phiCell as Test 5
        std::vector<float> phiCell(nCells * 3);
        for (int i = 0; i < nCells; i++)
        {
            phiCell[i*3]   = 1.0f + (float)i * 0.1f;
            phiCell[i*3+1] = 2.0f + (float)i * 0.2f;
            phiCell[i*3+2] = 3.0f + (float)i * 0.3f;
        }

        // Interpolate to faces (CPU)
        std::vector<float> phiFace(mesh.nInternalFaces * 3);
        for (int f = 0; f < mesh.nInternalFaces; f++)
        {
            float w = mesh.interpW[f];
            int o = mesh.owner[f];
            int n = mesh.neighbour[f];
            for (int c = 0; c < 3; c++)
            {
                phiFace[f*3+c] = w * phiCell[o*3+c] + (1.0f-w) * phiCell[n*3+c];
            }
        }

        // CPU Gauss gradient with outer product
        // grad[cell] = (1/V) * sum_f(outerProduct(SfVec[f], phiFace[f]))
        std::vector<float> cpuGrad(nCells * 9, 0.0f);
        for (int f = 0; f < mesh.nInternalFaces; f++)
        {
            float sx = mesh.SfVec[f*3];
            float sy = mesh.SfVec[f*3+1];
            float sz = mesh.SfVec[f*3+2];
            float px = phiFace[f*3];
            float py = phiFace[f*3+1];
            float pz = phiFace[f*3+2];

            // Outer product: T = Sf * phi (row-major: xx,xy,xz, yx,yy,yz, zx,zy,zz)
            float t[9] = {
                sx*px, sx*py, sx*pz,
                sy*px, sy*py, sy*pz,
                sz*px, sz*py, sz*pz
            };

            int o = mesh.owner[f];
            int n = mesh.neighbour[f];
            for (int c = 0; c < 9; c++)
            {
                cpuGrad[o*9+c] += t[c];
                cpuGrad[n*9+c] -= t[c];
            }
        }
        // Divide by volume
        for (int i = 0; i < nCells; i++)
        {
            float v = mesh.V[i];
            if (v > 0.0f)
            {
                for (int c = 0; c < 9; c++)
                    cpuGrad[i*9+c] /= v;
            }
        }

        // Upload phiFace to GPU
        TestBuffer sFace, devGrad;
        sFace.createStaging(memProps, dev, mesh.nInternalFaces * 3 * sizeof(float));
        devGrad.createDeviceLocal(memProps, dev, nCells * 9 * sizeof(float));
        sFace.upload(phiFace.data(), mesh.nInternalFaces * 3 * sizeof(float));

        TestBuffer sFaceDev;
        sFaceDev.createDeviceLocal(memProps, dev, mesh.nInternalFaces * 3 * sizeof(float));
        uploadToDevice(ctx, sFace, sFaceDev, mesh.nInternalFaces * 3 * sizeof(float));

        fieldOps.computeGradVec3(sFaceDev.buf, devGrad.buf, nCells);

        TestBuffer sResult;
        sResult.createStaging(memProps, dev, nCells * 9 * sizeof(float));
        downloadToHost(ctx, devGrad.buf, sResult, nCells * 9 * sizeof(float));
        std::vector<float> gpuGrad(nCells * 9);
        sResult.download(gpuGrad.data(), nCells * 9 * sizeof(float));

        if (checkResultTensor("computeGradVec3", gpuGrad.data(), cpuGrad.data(), nCells, 1e-3f))
            nPass++; else nFail++;
    }

    // ---- Test 7: updateUVec3 ----
    printf("\n--- Test 7: updateUVec3 ---\n");
    {
        std::vector<float> HbyA(nCells * 3);
        std::vector<float> rAU(nCells);
        std::vector<float> gradP(nCells * 3);
        for (int i = 0; i < nCells; i++)
        {
            HbyA[i*3]   = (float)i * 0.5f;
            HbyA[i*3+1] = (float)i * 0.6f;
            HbyA[i*3+2] = (float)i * 0.7f;
            rAU[i] = 1.0f / (0.1f + (float)i * 0.1f);
            gradP[i*3]   = (float)(i % 5) * 0.2f;
            gradP[i*3+1] = (float)(i % 3) * 0.3f;
            gradP[i*3+2] = (float)(i % 7) * 0.1f;
        }

        std::vector<float> cpuU(nCells * 3);
        for (int i = 0; i < nCells; i++)
            for (int c = 0; c < 3; c++)
                cpuU[i*3+c] = HbyA[i*3+c] - rAU[i] * gradP[i*3+c];

        TestBuffer s1, s2, s3, devHbyA, devRAU, devGP, devU;
        s1.createStaging(memProps, dev, nCells * 3 * sizeof(float));
        s2.createStaging(memProps, dev, nCells * sizeof(float));
        s3.createStaging(memProps, dev, nCells * 3 * sizeof(float));
        devHbyA.createDeviceLocal(memProps, dev, nCells * 3 * sizeof(float));
        devRAU.createDeviceLocal(memProps, dev, nCells * sizeof(float));
        devGP.createDeviceLocal(memProps, dev, nCells * 3 * sizeof(float));
        devU.createDeviceLocal(memProps, dev, nCells * 3 * sizeof(float));

        s1.upload(HbyA.data(), nCells * 3 * sizeof(float));
        s2.upload(rAU.data(),   nCells * sizeof(float));
        s3.upload(gradP.data(), nCells * 3 * sizeof(float));
        uploadToDevice(ctx, s1, devHbyA, nCells * 3 * sizeof(float));
        uploadToDevice(ctx, s2, devRAU,   nCells * sizeof(float));
        uploadToDevice(ctx, s3, devGP,    nCells * 3 * sizeof(float));

        fieldOps.updateUVec3(devHbyA.buf, devRAU.buf, devGP.buf, devU.buf, nCells);

        TestBuffer sResult;
        sResult.createStaging(memProps, dev, nCells * 3 * sizeof(float));
        downloadToHost(ctx, devU.buf, sResult, nCells * 3 * sizeof(float));
        std::vector<float> gpuU(nCells * 3);
        sResult.download(gpuU.data(), nCells * 3 * sizeof(float));

        if (checkResultVec3("updateUVec3", gpuU.data(), cpuU.data(), nCells))
            nPass++; else nFail++;
    }

    // ---- Summary ----
    printf("\n=== Results: %d/%d passed ===\n", nPass, nPass + nFail);

    // Cleanup
    fieldOps.destroy();
    meshTopo.destroy();
    ctx.destroy();

    delete[] const_cast<const int32_t**>(colorGroupArrs);
    delete[] colorGroupSizes;

    return (nFail == 0) ? 0 : 1;
}
