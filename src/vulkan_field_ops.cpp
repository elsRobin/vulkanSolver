/*---------------------------------------------------------------------------*\
  VulkanFieldOps Implementation — GPU Field Operations
\*---------------------------------------------------------------------------*/

#include "vulkan_field_ops.hpp"
#include <cstring>
#include <fstream>
#include <vector>
#include <iostream>

namespace Foam
{

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                        Construction / Destruction
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VulkanFieldOps::VulkanFieldOps
(
    const VulkanComputeContext& ctx,
    const VulkanMeshTopology& meshTopo,
    const Config& cfg
)
:
    ctx_(ctx),
    meshTopo_(meshTopo),
    config_(cfg),
    modules_{},
    pipelines_{},
    layouts_{},
    dslElem2_(VK_NULL_HANDLE),
    dslElem5_(VK_NULL_HANDLE),
    dslFace_(VK_NULL_HANDLE),
    dslUpdateU_(VK_NULL_HANDLE),
    descPool_(VK_NULL_HANDLE),
    initialized_(false)
{
    for (int i = 0; i < N_KERNELS; i++)
    {
        modules_[i] = VK_NULL_HANDLE;
        pipelines_[i] = VK_NULL_HANDLE;
        layouts_[i] = VK_NULL_HANDLE;
    }
}


Foam::VulkanFieldOps::~VulkanFieldOps()
{
    destroy();
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Initialization
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanFieldOps::init()
{
    if (initialized_) return true;

    VkDevice dev = ctx_.device();

    // --- Load SPIR-V modules ---
    const char* spvNames[N_KERNELS] =
    {
        "shaders/fieldops_rau.spv",
        "shaders/fieldops_interpolate.spv",
        "shaders/fieldops_grad_scatter.spv",
        "shaders/fieldops_grad_divide.spv",
        "shaders/fieldops_update_u.spv",
        "shaders/fieldops_interpolate_vec3.spv",
        "shaders/fieldops_grad_scatter_vec3.spv",
        "shaders/fieldops_grad_divide_tensor.spv",
        "shaders/fieldops_update_u_vec3.spv"
    };

    for (int i = 0; i < N_KERNELS; i++)
    {
        if (!loadModule(static_cast<Kernel>(i), spvNames[i]))
        {
            std::cerr << "VulkanFieldOps::init: failed to load " << spvNames[i] << "\n";
            return false;
        }
    }

    // --- Create descriptor set layouts ---

    // DSL Elementwise-2: b0=readonly, b1=readwrite (for rau, grad_divide)
    {
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 2;
        ci.pBindings = bindings;
        vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslElem2_);
    }

    // DSL Elementwise-5: b0-b3=readonly, b4=readwrite (for interpolate)
    {
        VkDescriptorSetLayoutBinding bindings[5]{};
        for (int i = 0; i < 5; i++)
        {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 5;
        ci.pBindings = bindings;
        vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslElem5_);
    }

    // DSL Face Scatter: b0-b2=storage, b3-b5=readonly storage, b6=uniform
    {
        VkDescriptorSetLayoutBinding bindings[7]{};
        for (int i = 0; i < 6; i++)
        {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        // binding 6: uniform buffer
        bindings[6].binding = 6;
        bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[6].descriptorCount = 1;
        bindings[6].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 7;
        ci.pBindings = bindings;
        vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslFace_);
    }

    // DSL UpdateU: b0-b2=readonly, b3=writeonly (4 buffers)
    {
        VkDescriptorSetLayoutBinding bindings[4]{};
        for (int i = 0; i < 4; i++)
        {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 4;
        ci.pBindings = bindings;
        vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslUpdateU_);
    }

    // --- Create pipelines ---

    // COMPUTE_RAU: push = {uint n; float eps} = 8 bytes, layout = dslElem2
    if (!createPipeline(COMPUTE_RAU, dslElem2_, 8)) return false;

    // INTERPOLATE: push = {uint nFaces; uint nInternalFaces} = 8 bytes, layout = dslElem5
    if (!createPipeline(INTERPOLATE, dslElem5_, 8)) return false;

    // GRAD_SCATTER: no push constants (uses UBO binding 6), layout = dslFace
    if (!createPipeline(GRAD_SCATTER, dslFace_, 0)) return false;

    // GRAD_DIVIDE: push = {uint n} = 4 bytes, layout = dslElem2
    if (!createPipeline(GRAD_DIVIDE, dslElem2_, 4)) return false;

    // UPDATE_U: push = {uint n} = 4 bytes, layout = dslUpdateU
    if (!createPipeline(UPDATE_U, dslUpdateU_, 4)) return false;

    // INTERPOLATE_VEC3: push = {uint nFaces; uint nInternalFaces} = 8 bytes, layout = dslElem5
    if (!createPipeline(INTERPOLATE_VEC3, dslElem5_, 8)) return false;

    // GRAD_SCATTER_VEC3: no push constants (uses UBO binding 6), layout = dslFace
    if (!createPipeline(GRAD_SCATTER_VEC3, dslFace_, 0)) return false;

    // GRAD_DIVIDE_TENSOR: push = {uint n} = 4 bytes, layout = dslElem2
    if (!createPipeline(GRAD_DIVIDE_TENSOR, dslElem2_, 4)) return false;

    // UPDATE_U_VEC3: push = {uint n} = 4 bytes, layout = dslUpdateU
    if (!createPipeline(UPDATE_U_VEC3, dslUpdateU_, 4)) return false;

    // --- Create descriptor pool ---
    {
        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[0].descriptorCount = 256;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[1].descriptorCount = 32;

        VkDescriptorPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        ci.maxSets = 64;
        ci.poolSizeCount = 2;
        ci.pPoolSizes = poolSizes;
        ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;

        if (vkCreateDescriptorPool(dev, &ci, nullptr, &descPool_) != VK_SUCCESS)
        {
            std::cerr << "VulkanFieldOps::init: failed to create descriptor pool\n";
            return false;
        }
    }

    initialized_ = true;
    return true;
}


void Foam::VulkanFieldOps::destroy()
{
    VkDevice dev = ctx_.device();

    for (int i = 0; i < N_KERNELS; i++)
    {
        if (pipelines_[i])
            vkDestroyPipeline(dev, pipelines_[i], nullptr);
        if (modules_[i])
            vkDestroyShaderModule(dev, modules_[i], nullptr);
    }

    if (descPool_)
        vkDestroyDescriptorPool(dev, descPool_, nullptr);

    if (dslElem2_)
        vkDestroyDescriptorSetLayout(dev, dslElem2_, nullptr);
    if (dslElem5_)
        vkDestroyDescriptorSetLayout(dev, dslElem5_, nullptr);
    if (dslFace_)
        vkDestroyDescriptorSetLayout(dev, dslFace_, nullptr);
    if (dslUpdateU_)
        vkDestroyDescriptorSetLayout(dev, dslUpdateU_, nullptr);

    initialized_ = false;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                      Field Operations (Blocking API)
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanFieldOps::computeRAU
(
    VkBuffer bufADiag,
    VkBuffer bufRAU,
    uint32_t nCells,
    float eps
)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dslElem2_, 1, &ds)) return false;

    const VkBuffer_T* bufs[2];
    bufs[0] = bufADiag;
    bufs[1] = bufRAU;
    VkDeviceSize offsets[2] = {0, 0};
    VkDeviceSize ranges[2] = {VK_WHOLE_SIZE, VK_WHOLE_SIZE};
    VkDescriptorType types[2] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    writeDescriptors(ds, 2, bufs, offsets, ranges, types);

    uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;

    struct { uint32_t n; float eps; } push = {nCells, eps};

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[COMPUTE_RAU]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[COMPUTE_RAU], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[COMPUTE_RAU],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    return true;
}


bool Foam::VulkanFieldOps::interpolate
(
    VkBuffer bufPhiCell,
    VkBuffer bufPhiFace,
    uint32_t nFaces,
    uint32_t nInternalFaces
)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dslElem5_, 1, &ds)) return false;

    const VkBuffer_T* bufs[5];
    bufs[0] = bufPhiCell;
    bufs[1] = meshTopo_.ownerBuf();
    bufs[2] = meshTopo_.neighbourBuf();
    bufs[3] = meshTopo_.interpWBuf();
    bufs[4] = bufPhiFace;
    VkDeviceSize offsets[5] = {};
    VkDeviceSize ranges[5] = {};
    VkDescriptorType types[5] = {};
    for (int i = 0; i < 5; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 5, bufs, offsets, ranges, types);

    uint32_t nWG = (nFaces + config_.localSizeX - 1) / config_.localSizeX;

    struct { uint32_t nFaces; uint32_t nInt; } push = {nFaces, nInternalFaces};

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[INTERPOLATE]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[INTERPOLATE], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[INTERPOLATE],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    return true;
}


bool Foam::VulkanFieldOps::computeGrad
(
    VkBuffer bufPhiFace,
    VkBuffer bufGrad,
    uint32_t nCells
)
{
    // --- Phase 1: Scatter (face coloring) ---

    // Create UBO for nFacesThisColor
    VkBuffer uboBuf;
    VkDeviceMemory uboMem = VK_NULL_HANDLE;
    void* uboMapped = nullptr;
    if (!createUBO(uboBuf, uboMem, uboMapped)) return false;

    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dslFace_, 1, &ds)) return false;

    // Zero the output grad buffer
    {
        VkCommandBuffer cmdZero = ctx_.createCommandBuffer();
        vkCmdFillBuffer(cmdZero, bufGrad, 0, nCells * sizeof(float), 0);

        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = bufGrad;
        barrier.size = nCells * sizeof(float);
        vkCmdPipelineBarrier
        (
            cmdZero,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 1, &barrier, 0, nullptr
        );

        ctx_.submitCommandBuffer(cmdZero);
    }

    // Dispatch per color group
    const List<List<label>>& cg = meshTopo_.colorGroups();
    for (label c = 0; c < meshTopo_.nColors(); c++)
    {
        label nFacesColor = cg[c].size();
        if (nFacesColor == 0) continue;

        // Upload face indices for this color
        if (!meshTopo_.uploadFaceIndices(c)) continue;

        // Update UBO
        writeUBO(uboMapped, static_cast<int32_t>(nFacesColor));

        // Write descriptor set (bindings change each color for faceIdx)
        const VkBuffer_T* bufs[7];
        bufs[0] = meshTopo_.sfBuf();          // b0: Sf
        bufs[1] = bufPhiFace;                 // b1: phiFace
        bufs[2] = bufGrad;                    // b2: grad (accumulated)
        bufs[3] = meshTopo_.ownerBuf();       // b3: owner
        bufs[4] = meshTopo_.neighbourBuf();   // b4: neighbour
        bufs[5] = meshTopo_.faceIdxBuf();     // b5: faceIdx
        bufs[6] = uboBuf;                     // b6: UBO
        VkDeviceSize offsets[7] = {};
        VkDeviceSize ranges[7] = {};
        VkDescriptorType types[7] = {};
        for (int i = 0; i < 6; i++)
        {
            offsets[i] = 0;
            ranges[i] = VK_WHOLE_SIZE;
            types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        offsets[6] = 0;
        ranges[6] = 8;  // 2 * int32
        types[6] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writeDescriptors(ds, 7, bufs, offsets, ranges, types);

        uint32_t nWG = (static_cast<uint32_t>(nFacesColor) + config_.localSizeX - 1)
                       / config_.localSizeX;

        VkCommandBuffer cmd = ctx_.createCommandBuffer();

        // Barrier: ensure previous color's writes are visible
        if (c > 0)
        {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier
            (
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr
            );
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[GRAD_SCATTER]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[GRAD_SCATTER], 0, 1, &ds, 0, nullptr
        );
        vkCmdDispatch(cmd, nWG, 1, 1);
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Phase 2: Divide by volume ---
    {
        VkDescriptorSet dsDiv;
        if (!allocateDescriptorSets(dslElem2_, 1, &dsDiv)) {
            destroyUBO(uboBuf, uboMem);
            vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
            return false;
        }

        // GRAD_DIVIDE reads from bufGrad (b0), writes to bufGrad (b0) — same buffer both bindings
        // Wait, the shader has: b0=grad(rw), b1=V(r). So b0 and b1 are different.
        const VkBuffer_T* bufsDiv[2];
        bufsDiv[0] = bufGrad;
        bufsDiv[1] = meshTopo_.vBuf();
        VkDeviceSize offDiv[2] = {};
        VkDeviceSize rngDiv[2] = {};
        VkDescriptorType typDiv[2] = {};
        for (int i = 0; i < 2; i++)
        {
            offDiv[i] = 0;
            rngDiv[i] = VK_WHOLE_SIZE;
            typDiv[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        writeDescriptors(dsDiv, 2, bufsDiv, offDiv, rngDiv, typDiv);

        uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;
        struct { uint32_t n; } pushDiv = {nCells};

        VkCommandBuffer cmdDiv = ctx_.createCommandBuffer();

        // Barrier: ensure scatter writes are visible
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier
        (
            cmdDiv,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );

        vkCmdBindPipeline(cmdDiv, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[GRAD_DIVIDE]);
        vkCmdBindDescriptorSets
        (
            cmdDiv, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[GRAD_DIVIDE], 0, 1, &dsDiv, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmdDiv, layouts_[GRAD_DIVIDE],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pushDiv), &pushDiv
        );
        vkCmdDispatch(cmdDiv, nWG, 1, 1);
        ctx_.submitCommandBuffer(cmdDiv);

        vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &dsDiv);
    }

    // Cleanup
    vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    destroyUBO(uboBuf, uboMem);

    return true;
}


bool Foam::VulkanFieldOps::updateU
(
    VkBuffer bufHbyA,
    VkBuffer bufRAU,
    VkBuffer bufGradP,
    VkBuffer bufU,
    uint32_t nCells
)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dslUpdateU_, 1, &ds)) return false;

    const VkBuffer_T* bufs[4];
    bufs[0] = bufHbyA;
    bufs[1] = bufRAU;
    bufs[2] = bufGradP;
    bufs[3] = bufU;
    VkDeviceSize offsets[4] = {};
    VkDeviceSize ranges[4] = {};
    VkDescriptorType types[4] = {};
    for (int i = 0; i < 4; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 4, bufs, offsets, ranges, types);

    uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;
    struct { uint32_t n; } push = {nCells};

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[UPDATE_U]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[UPDATE_U], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[UPDATE_U],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                Vector Field Operations (vec3)
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanFieldOps::interpolateVec3
(
    VkBuffer bufPhiCell,
    VkBuffer bufPhiFace,
    uint32_t nFaces,
    uint32_t nInternalFaces
)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dslElem5_, 1, &ds)) return false;

    const VkBuffer_T* bufs[5];
    bufs[0] = bufPhiCell;
    bufs[1] = meshTopo_.ownerBuf();
    bufs[2] = meshTopo_.neighbourBuf();
    bufs[3] = meshTopo_.interpWBuf();
    bufs[4] = bufPhiFace;
    VkDeviceSize offsets[5] = {};
    VkDeviceSize ranges[5] = {};
    VkDescriptorType types[5] = {};
    for (int i = 0; i < 5; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 5, bufs, offsets, ranges, types);

    uint32_t nWG = (nFaces + config_.localSizeX - 1) / config_.localSizeX;

    struct { uint32_t nFaces; uint32_t nInt; } push = {nFaces, nInternalFaces};

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[INTERPOLATE_VEC3]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[INTERPOLATE_VEC3], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[INTERPOLATE_VEC3],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    return true;
}


bool Foam::VulkanFieldOps::computeGradVec3
(
    VkBuffer bufPhiFace,
    VkBuffer bufGrad,
    uint32_t nCells
)
{
    // --- Phase 1: Scatter (face coloring, outer product) ---

    VkBuffer uboBuf;
    VkDeviceMemory uboMem = VK_NULL_HANDLE;
    void* uboMapped = nullptr;
    if (!createUBO(uboBuf, uboMem, uboMapped)) return false;

    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dslFace_, 1, &ds)) return false;

    // Zero the output grad buffer (nCells*9 floats)
    {
        VkCommandBuffer cmdZero = ctx_.createCommandBuffer();
        vkCmdFillBuffer(cmdZero, bufGrad, 0, nCells * 9 * sizeof(float), 0);

        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = bufGrad;
        barrier.size = nCells * 9 * sizeof(float);
        vkCmdPipelineBarrier
        (
            cmdZero,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 1, &barrier, 0, nullptr
        );

        ctx_.submitCommandBuffer(cmdZero);
    }

    // Dispatch per color group
    const List<List<label>>& cg = meshTopo_.colorGroups();
    for (label c = 0; c < meshTopo_.nColors(); c++)
    {
        label nFacesColor = cg[c].size();
        if (nFacesColor == 0) continue;

        if (!meshTopo_.uploadFaceIndices(c)) continue;

        writeUBO(uboMapped, static_cast<int32_t>(nFacesColor));

        const VkBuffer_T* bufs[7];
        bufs[0] = meshTopo_.sfVecBuf();      // b0: SfVec (vec3 per face)
        bufs[1] = bufPhiFace;                 // b1: phiFace (vec3 per face)
        bufs[2] = bufGrad;                    // b2: grad tensor (accumulated)
        bufs[3] = meshTopo_.ownerBuf();       // b3: owner
        bufs[4] = meshTopo_.neighbourBuf();   // b4: neighbour
        bufs[5] = meshTopo_.faceIdxBuf();     // b5: faceIdx
        bufs[6] = uboBuf;                     // b6: UBO
        VkDeviceSize offsets[7] = {};
        VkDeviceSize ranges[7] = {};
        VkDescriptorType types[7] = {};
        for (int i = 0; i < 6; i++)
        {
            offsets[i] = 0;
            ranges[i] = VK_WHOLE_SIZE;
            types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        offsets[6] = 0;
        ranges[6] = 8;
        types[6] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writeDescriptors(ds, 7, bufs, offsets, ranges, types);

        uint32_t nWG = (static_cast<uint32_t>(nFacesColor) + config_.localSizeX - 1)
                       / config_.localSizeX;

        VkCommandBuffer cmd = ctx_.createCommandBuffer();

        if (c > 0)
        {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier
            (
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr
            );
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[GRAD_SCATTER_VEC3]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[GRAD_SCATTER_VEC3], 0, 1, &ds, 0, nullptr
        );
        vkCmdDispatch(cmd, nWG, 1, 1);
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Phase 2: Divide by volume (tensor) ---
    {
        VkDescriptorSet dsDiv;
        if (!allocateDescriptorSets(dslElem2_, 1, &dsDiv)) {
            destroyUBO(uboBuf, uboMem);
            vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
            return false;
        }

        const VkBuffer_T* bufsDiv[2];
        bufsDiv[0] = bufGrad;
        bufsDiv[1] = meshTopo_.vBuf();
        VkDeviceSize offDiv[2] = {};
        VkDeviceSize rngDiv[2] = {};
        VkDescriptorType typDiv[2] = {};
        for (int i = 0; i < 2; i++)
        {
            offDiv[i] = 0;
            rngDiv[i] = VK_WHOLE_SIZE;
            typDiv[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        writeDescriptors(dsDiv, 2, bufsDiv, offDiv, rngDiv, typDiv);

        uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;
        struct { uint32_t n; } pushDiv = {nCells};

        VkCommandBuffer cmdDiv = ctx_.createCommandBuffer();

        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier
        (
            cmdDiv,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );

        vkCmdBindPipeline(cmdDiv, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[GRAD_DIVIDE_TENSOR]);
        vkCmdBindDescriptorSets
        (
            cmdDiv, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[GRAD_DIVIDE_TENSOR], 0, 1, &dsDiv, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmdDiv, layouts_[GRAD_DIVIDE_TENSOR],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pushDiv), &pushDiv
        );
        vkCmdDispatch(cmdDiv, nWG, 1, 1);
        ctx_.submitCommandBuffer(cmdDiv);

        vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &dsDiv);
    }

    // Cleanup
    vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    destroyUBO(uboBuf, uboMem);

    return true;
}


bool Foam::VulkanFieldOps::updateUVec3
(
    VkBuffer bufHbyA,
    VkBuffer bufRAU,
    VkBuffer bufGradP,
    VkBuffer bufU,
    uint32_t nCells
)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dslUpdateU_, 1, &ds)) return false;

    const VkBuffer_T* bufs[4];
    bufs[0] = bufHbyA;
    bufs[1] = bufRAU;
    bufs[2] = bufGradP;
    bufs[3] = bufU;
    VkDeviceSize offsets[4] = {};
    VkDeviceSize ranges[4] = {};
    VkDescriptorType types[4] = {};
    for (int i = 0; i < 4; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 4, bufs, offsets, ranges, types);

    uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;
    struct { uint32_t n; } push = {nCells};

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[UPDATE_U_VEC3]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[UPDATE_U_VEC3], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[UPDATE_U_VEC3],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    ctx_.submitCommandBuffer(cmd);

    vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                      Into Variants
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanFieldOps::computeRAUInto
(
    VkCommandBuffer cmd,
    VkBuffer bufADiag,
    VkBuffer bufRAU,
    uint32_t nCells,
    float eps,
    VkDescriptorSet ds
)
{
    if (ds == VK_NULL_HANDLE) return false;

    const VkBuffer_T* bufs[2];
    bufs[0] = bufADiag;
    bufs[1] = bufRAU;
    VkDeviceSize offsets[2] = {};
    VkDeviceSize ranges[2] = {};
    VkDescriptorType types[2] = {};
    for (int i = 0; i < 2; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 2, bufs, offsets, ranges, types);

    struct { uint32_t n; float eps; } push = {nCells, eps};
    uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[COMPUTE_RAU]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[COMPUTE_RAU], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[COMPUTE_RAU],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


bool Foam::VulkanFieldOps::interpolateInto
(
    VkCommandBuffer cmd,
    VkBuffer bufPhiCell,
    VkBuffer bufPhiFace,
    uint32_t nFaces,
    uint32_t nInternalFaces,
    VkDescriptorSet ds
)
{
    if (ds == VK_NULL_HANDLE) return false;

    const VkBuffer_T* bufs[5];
    bufs[0] = bufPhiCell;
    bufs[1] = meshTopo_.ownerBuf();
    bufs[2] = meshTopo_.neighbourBuf();
    bufs[3] = meshTopo_.interpWBuf();
    bufs[4] = bufPhiFace;
    VkDeviceSize offsets[5] = {};
    VkDeviceSize ranges[5] = {};
    VkDescriptorType types[5] = {};
    for (int i = 0; i < 5; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 5, bufs, offsets, ranges, types);

    struct { uint32_t nFaces; uint32_t nInt; } push = {nFaces, nInternalFaces};
    uint32_t nWG = (nFaces + config_.localSizeX - 1) / config_.localSizeX;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[INTERPOLATE]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[INTERPOLATE], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[INTERPOLATE],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


bool Foam::VulkanFieldOps::computeGradScatterInto
(
    VkCommandBuffer cmd,
    VkBuffer bufPhiFace,
    VkBuffer bufGrad,
    uint32_t nCells,
    VkDescriptorSet ds,
    VkBuffer uboBuf
)
{
    if (ds == VK_NULL_HANDLE || uboBuf == VK_NULL_HANDLE) return false;

    const List<List<label>>& cg = meshTopo_.colorGroups();

    for (label c = 0; c < meshTopo_.nColors(); c++)
    {
        label nFacesColor = cg[c].size();
        if (nFacesColor == 0) continue;

        // Upload face indices for this color
        meshTopo_.uploadFaceIndices(c);

        // Update UBO
        // Note: Into variant does not manage UBO; caller must ensure it's updated
        // For now, use vkCmdUpdateBuffer approach in the caller's command buffer
        int32_t uboData[2] = {static_cast<int32_t>(nFacesColor), 0};
        vkCmdUpdateBuffer(cmd, uboBuf, 0, 8, uboData);
        VkBufferMemoryBarrier uboBarrier{};
        uboBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        uboBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        uboBarrier.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
        uboBarrier.buffer = uboBuf;
        uboBarrier.size = 8;
        vkCmdPipelineBarrier
        (
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 1, &uboBarrier, 0, nullptr
        );

        // Write descriptors
        const VkBuffer_T* bufs[7];
        bufs[0] = meshTopo_.sfBuf();
        bufs[1] = bufPhiFace;
        bufs[2] = bufGrad;
        bufs[3] = meshTopo_.ownerBuf();
        bufs[4] = meshTopo_.neighbourBuf();
        bufs[5] = meshTopo_.faceIdxBuf();
        bufs[6] = uboBuf;
        VkDeviceSize offsets[7] = {};
        VkDeviceSize ranges[7] = {};
        VkDescriptorType types[7] = {};
        for (int i = 0; i < 6; i++)
        {
            offsets[i] = 0;
            ranges[i] = VK_WHOLE_SIZE;
            types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        offsets[6] = 0;
        ranges[6] = 8;
        types[6] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writeDescriptors(ds, 7, bufs, offsets, ranges, types);

        uint32_t nWG = (static_cast<uint32_t>(nFacesColor) + config_.localSizeX - 1)
                       / config_.localSizeX;

        // Barrier between colors
        if (c > 0)
        {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier
            (
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr
            );
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[GRAD_SCATTER]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[GRAD_SCATTER], 0, 1, &ds, 0, nullptr
        );
        vkCmdDispatch(cmd, nWG, 1, 1);
    }

    return true;
}


bool Foam::VulkanFieldOps::computeGradDivideInto
(
    VkCommandBuffer cmd,
    VkBuffer bufGrad,
    VkBuffer bufV,
    uint32_t nCells,
    VkDescriptorSet ds
)
{
    if (ds == VK_NULL_HANDLE) return false;

    const VkBuffer_T* bufs[2];
    bufs[0] = bufGrad;
    bufs[1] = bufV;
    VkDeviceSize offsets[2] = {};
    VkDeviceSize ranges[2] = {};
    VkDescriptorType types[2] = {};
    for (int i = 0; i < 2; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 2, bufs, offsets, ranges, types);

    uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;
    struct { uint32_t n; } push = {nCells};

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[GRAD_DIVIDE]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[GRAD_DIVIDE], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[GRAD_DIVIDE],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


bool Foam::VulkanFieldOps::updateUInto
(
    VkCommandBuffer cmd,
    VkBuffer bufHbyA,
    VkBuffer bufRAU,
    VkBuffer bufGradP,
    VkBuffer bufU,
    uint32_t nCells,
    VkDescriptorSet ds
)
{
    if (ds == VK_NULL_HANDLE) return false;

    const VkBuffer_T* bufs[4];
    bufs[0] = bufHbyA;
    bufs[1] = bufRAU;
    bufs[2] = bufGradP;
    bufs[3] = bufU;
    VkDeviceSize offsets[4] = {};
    VkDeviceSize ranges[4] = {};
    VkDescriptorType types[4] = {};
    for (int i = 0; i < 4; i++)
    {
        offsets[i] = 0;
        ranges[i] = VK_WHOLE_SIZE;
        types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writeDescriptors(ds, 4, bufs, offsets, ranges, types);

    uint32_t nWG = (nCells + config_.localSizeX - 1) / config_.localSizeX;
    struct { uint32_t n; } push = {nCells};

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[UPDATE_U]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[UPDATE_U], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[UPDATE_U],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                   Descriptor Set Allocation Helpers
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanFieldOps::allocElem2DS(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(dslElem2_, 1, ds);
}

bool Foam::VulkanFieldOps::allocElem5DS(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(dslElem5_, 1, ds);
}

bool Foam::VulkanFieldOps::allocFaceDS(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(dslFace_, 1, ds);
}

bool Foam::VulkanFieldOps::allocUpdateUDS(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(dslUpdateU_, 1, ds);
}

void Foam::VulkanFieldOps::freeDS(VkDescriptorSet ds)
{
    if (ds != VK_NULL_HANDLE)
    {
        vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Diagnostics
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void Foam::VulkanFieldOps::printInfo() const
{
    std::cout << "VulkanFieldOps Status: "
              << (initialized_ ? "OK" : "NOT INITIALIZED") << "\n";
    std::cout << "  Workgroup size: " << config_.localSizeX << "\n";
    std::cout << "  Kernels: " << N_KERNELS << "\n";
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                          Internal Helpers
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanFieldOps::loadModule(Kernel kid, const char* spvPath)
{
    std::ifstream file(spvPath, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "VulkanFieldOps: cannot open " << spvPath << "\n";
        return false;
    }

    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> code(fileSize);
    file.read(code.data(), fileSize);
    file.close();

    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());

    return vkCreateShaderModule(ctx_.device(), &ci, nullptr, &modules_[kid]) == VK_SUCCESS;
}


bool Foam::VulkanFieldOps::createPipeline
(
    Kernel kid,
    VkDescriptorSetLayout dsl,
    uint32_t pushSize
)
{
    VkPipelineLayoutCreateInfo lc{};
    lc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &dsl;

    VkPushConstantRange pcr{};
    if (pushSize > 0)
    {
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = pushSize;
        lc.pushConstantRangeCount = 1;
        lc.pPushConstantRanges = &pcr;
    }

    if (vkCreatePipelineLayout(ctx_.device(), &lc, nullptr, &layouts_[kid]) != VK_SUCCESS)
    {
        std::cerr << "VulkanFieldOps: failed to create pipeline layout for kernel " << kid << "\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo sc{};
    sc.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    sc.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    sc.module = modules_[kid];
    sc.pName = "main";

    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage = sc;
    ci.layout = layouts_[kid];

    return vkCreateComputePipelines
    (
        ctx_.device(), VK_NULL_HANDLE, 1, &ci, nullptr, &pipelines_[kid]
    ) == VK_SUCCESS;
}


bool Foam::VulkanFieldOps::allocateDescriptorSets
(
    VkDescriptorSetLayout dsl,
    uint32_t nSets,
    VkDescriptorSet* outSets
)
{
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = descPool_;
    ai.descriptorSetCount = nSets;
    ai.pSetLayouts = &dsl;

    return vkAllocateDescriptorSets(ctx_.device(), &ai, outSets) == VK_SUCCESS;
}


void Foam::VulkanFieldOps::writeDescriptors
(
    VkDescriptorSet ds,
    uint32_t nBindings,
    const VkBuffer_T* const* bufs,
    const VkDeviceSize* offsets,
    const VkDeviceSize* ranges,
    const VkDescriptorType* types
)
{
    std::vector<VkDescriptorBufferInfo> bufInfo(nBindings);
    std::vector<VkWriteDescriptorSet> writes(nBindings);

    for (uint32_t i = 0; i < nBindings; i++)
    {
        bufInfo[i].buffer = const_cast<VkBuffer_T*>(bufs[i]);
        bufInfo[i].offset = offsets[i];
        bufInfo[i].range = ranges[i];

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = types[i];
        writes[i].pBufferInfo = &bufInfo[i];
    }

    vkUpdateDescriptorSets(ctx_.device(), nBindings, writes.data(), 0, nullptr);
}


bool Foam::VulkanFieldOps::createUBO
(
    VkBuffer& uboBuf,
    VkDeviceMemory& uboMem,
    void*& mappedPtr
)
{
    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = 8;  // int32[2]
    bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(dev, &bi, nullptr, &uboBuf) != VK_SUCCESS) return false;

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, uboBuf, &mr);

    VkMemoryPropertyFlags hostFlags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    uint32_t memType = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
    {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & hostFlags))
        {
            memType = i;
            break;
        }
    }

    if (memType == UINT32_MAX)
    {
        vkDestroyBuffer(dev, uboBuf, nullptr);
        uboBuf = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = memType;

    if (vkAllocateMemory(dev, &ai, nullptr, &uboMem) != VK_SUCCESS)
    {
        vkDestroyBuffer(dev, uboBuf, nullptr);
        uboBuf = VK_NULL_HANDLE;
        return false;
    }

    vkBindBufferMemory(dev, uboBuf, uboMem, 0);

    // Persistent map for zero-copy updates
    if (vkMapMemory(dev, uboMem, 0, 8, 0, &mappedPtr) != VK_SUCCESS)
    {
        vkFreeMemory(dev, uboMem, nullptr);
        vkDestroyBuffer(dev, uboBuf, nullptr);
        uboBuf = VK_NULL_HANDLE;
        uboMem = VK_NULL_HANDLE;
        mappedPtr = nullptr;
        return false;
    }

    return true;
}


void Foam::VulkanFieldOps::writeUBO(void* mappedPtr, int32_t nFacesThisColor)
{
    int32_t* data = static_cast<int32_t*>(mappedPtr);
    data[0] = nFacesThisColor;
    data[1] = 0;  // pad
    // Host-coherent: write is immediately visible to GPU
}


void Foam::VulkanFieldOps::destroyUBO(VkBuffer& uboBuf, VkDeviceMemory& uboMem)
{
    VkDevice dev = ctx_.device();
    if (uboMem != VK_NULL_HANDLE)
    {
        vkUnmapMemory(dev, uboMem);
    }
    if (uboBuf != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(dev, uboBuf, nullptr);
        uboBuf = VK_NULL_HANDLE;
    }
    if (uboMem != VK_NULL_HANDLE)
    {
        vkFreeMemory(dev, uboMem, nullptr);
        uboMem = VK_NULL_HANDLE;
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
