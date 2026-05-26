/*---------------------------------------------------------------------------*\
  VulkanBLAS Implementation — GPU BLAS Level 1 Operations
\*---------------------------------------------------------------------------*/

#include "vulkan_blas.hpp"
#include <cstring>
#include <fstream>
#include <vector>
#include <iostream>

namespace Foam
{

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                        Construction / Destruction
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VulkanBLAS::VulkanBLAS(const VulkanComputeContext& ctx)
:
    ctx_(ctx),
    modules_{},
    pipelines_{},
    layouts_{},
    dsl2_(VK_NULL_HANDLE),
    dsl3_(VK_NULL_HANDLE),
    dslDot2_(VK_NULL_HANDLE),
    descPool_(VK_NULL_HANDLE),
    dotPartialBuf_{},
    dotPartialMem_(VK_NULL_HANDLE),
    dotPartialSize_(0),
    dotResultBuf_{},
    dotResultMem_(VK_NULL_HANDLE),
    dotResultMapped_(nullptr),
    dotResultsBuf_{},
    dotResultsMem_(VK_NULL_HANDLE),
    dotResultsMapped_(nullptr),
    initialized_(false),
    workgroupSize_(256)
{
    for (int i = 0; i < N_KERNELS; i++)
    {
        modules_[i] = VK_NULL_HANDLE;
        pipelines_[i] = VK_NULL_HANDLE;
        layouts_[i] = VK_NULL_HANDLE;
    }
}


Foam::VulkanBLAS::~VulkanBLAS()
{
    destroy();
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Initialization
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanBLAS::init(uint32_t maxVecSize)
{
    if (initialized_) return true;

    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    // --- Load SPIR-V modules ---
    const char* spvNames[N_KERNELS] =
    {
        "shaders/blas_copy.spv",
        "shaders/blas_scale.spv",
        "shaders/blas_axpy.spv",
        "shaders/blas_add.spv",
        "shaders/blas_dot_pass1.spv",
        "shaders/blas_dot_pass2.spv",
        "shaders/blas_elementwise_mul.spv",
        "shaders/blas_dot_pass1_offset.spv",
        "shaders/blas_dot_pass2_multi.spv"
    };

    for (int i = 0; i < N_KERNELS; i++)
    {
        if (!loadModule(static_cast<Kernel>(i), spvNames[i]))
        {
            std::cerr << "VulkanBLAS::init: failed to load " << spvNames[i] << "\n";
            return false;
        }
    }

    // --- Create descriptor set layouts ---

    // 2-buffer layout (copy, scale, axpy, add)
    {
        VkDescriptorSetLayoutBinding bindings[2]{};
        for (int i = 0; i < 2; i++)
        {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 2;
        ci.pBindings = bindings;
        vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dsl2_);
    }

    // 3-buffer layout (dot_pass1, elementwise_mul)
    {
        VkDescriptorSetLayoutBinding bindings[3]{};
        for (int i = 0; i < 3; i++)
        {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 3;
        ci.pBindings = bindings;
        vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dsl3_);
    }

    // dot_pass2 layout (inPartial[0], outSum[1])
    // Same as 2-buffer but we keep a separate reference for clarity
    dslDot2_ = dsl2_;

    // --- Create pipelines ---

    // COPY: push = { uint n }, layout created from dsl2
    if (!createPipeline(COPY, dsl2_, 4)) return false;

    // SCALE: push = { uint n, float alpha }, layout created from dsl2
    if (!createPipeline(SCALE, dsl2_, 8)) return false;

    // AXPY: push = { uint n, float alpha }, layout created from dsl2
    if (!createPipeline(AXPY, dsl2_, 8)) return false;

    // ADD: push = { uint n, float alpha, float beta }, layout created from dsl2
    if (!createPipeline(ADD, dsl2_, 12)) return false;

    // DOT_PASS1: push = { uint n }, layout created from dsl3
    if (!createPipeline(DOT_PASS1, dsl3_, 4)) return false;

    // DOT_PASS2: push = { uint nPartial }, layout created from dslDot2
    if (!createPipeline(DOT_PASS2, dslDot2_, 4)) return false;

    // ELEMENTWISE_MUL: push = { uint n }, layout created from dsl3
    if (!createPipeline(ELEMENTWISE_MUL, dsl3_, 4)) return false;

    // DOT_PASS1_OFFSET: push = { uint n; uint nWg; uint offset } = 12 bytes, layout created from dsl3
    if (!createPipeline(DOT_PASS1_OFFSET, dsl3_, 12)) return false;

    // DOT_PASS2_MULTI: push = { uint nPartial } = 4 bytes, layout created from dslDot2
    if (!createPipeline(DOT_PASS2_MULTI, dslDot2_, 4)) return false;

    // --- Create descriptor pool ---
    // Max possible descriptor sets needed per call:
    //   dot: pass1 (1 set, 3 desc) + pass2 (1 set, 2 desc)
    //   others: 1 set each
    // Pre-allocate generously
    {
        VkDescriptorPoolSize poolSizes[1]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[0].descriptorCount = 128;  // generous (dotMulti needs up to 4+1 sets)

        VkDescriptorPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        ci.maxSets = 32;
        ci.poolSizeCount = 1;
        ci.pPoolSizes = poolSizes;
        ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;

        if (vkCreateDescriptorPool(dev, &ci, nullptr, &descPool_) != VK_SUCCESS)
        {
            std::cerr << "VulkanBLAS::init: failed to create descriptor pool\n";
            return false;
        }
    }

    // --- Allocate dot product scratch buffers ---
    if (!allocateDotBuffers(maxVecSize)) return false;

    initialized_ = true;
    return true;
}


bool Foam::VulkanBLAS::allocateDotBuffers(uint32_t maxElements)
{
    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    uint32_t maxWorkgroups = (maxElements + workgroupSize_ - 1) / workgroupSize_;
    dotPartialSize_ = maxWorkgroups * sizeof(float);

    // Partial sums buffer (device-local, for GPU intermediate results)
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = dotPartialSize_;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(dev, &bi, nullptr, &dotPartialBuf_);

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, dotPartialBuf_, &mr);

        uint32_t memType = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags &
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                memType = i;
                break;
            }
        }

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType;
        vkAllocateMemory(dev, &ai, nullptr, &dotPartialMem_);
        vkBindBufferMemory(dev, dotPartialBuf_, dotPartialMem_, 0);
    }

    // Result buffer (host-visible, for CPU readback)
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = sizeof(float);
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(dev, &bi, nullptr, &dotResultBuf_);

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, dotResultBuf_, &mr);

        uint32_t memType = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags &
                 (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)))
            {
                memType = i;
                break;
            }
        }

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType;
        vkAllocateMemory(dev, &ai, nullptr, &dotResultMem_);
        vkBindBufferMemory(dev, dotResultBuf_, dotResultMem_, 0);
        vkMapMemory(dev, dotResultMem_, 0, sizeof(float), 0, &dotResultMapped_);
    }

    // Multi-dot results buffer (host-visible, MAX_MULTI_DOT floats)
    {
        VkDeviceSize resSize = MAX_MULTI_DOT * sizeof(float);
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = resSize;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(dev, &bi, nullptr, &dotResultsBuf_);

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, dotResultsBuf_, &mr);

        uint32_t memType = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags &
                 (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)))
            {
                memType = i;
                break;
            }
        }

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; // reuse same pattern
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType;
        vkAllocateMemory(dev, &ai, nullptr, &dotResultsMem_);
        vkBindBufferMemory(dev, dotResultsBuf_, dotResultsMem_, 0);
        vkMapMemory(dev, dotResultsMem_, 0, resSize, 0, &dotResultsMapped_);
    }

    return true;
}


void Foam::VulkanBLAS::destroy()
{
    VkDevice dev = ctx_.device();

    if (dotResultMapped_)
    {
        vkUnmapMemory(dev, dotResultMem_);
        dotResultMapped_ = nullptr;
    }
    if (dotResultBuf_)
    {
        vkDestroyBuffer(dev, dotResultBuf_, nullptr);
        vkFreeMemory(dev, dotResultMem_, nullptr);
        dotResultBuf_ = VK_NULL_HANDLE;
    }
    if (dotResultsMapped_)
    {
        vkUnmapMemory(dev, dotResultsMem_);
        dotResultsMapped_ = nullptr;
    }
    if (dotResultsBuf_)
    {
        vkDestroyBuffer(dev, dotResultsBuf_, nullptr);
        vkFreeMemory(dev, dotResultsMem_, nullptr);
        dotResultsBuf_ = VK_NULL_HANDLE;
    }
    if (dotPartialBuf_)
    {
        vkDestroyBuffer(dev, dotPartialBuf_, nullptr);
        vkFreeMemory(dev, dotPartialMem_, nullptr);
        dotPartialBuf_ = VK_NULL_HANDLE;
    }

    for (int i = 0; i < N_KERNELS; i++)
    {
        if (pipelines_[i])
            vkDestroyPipeline(dev, pipelines_[i], nullptr);
        if (layouts_[i])
            vkDestroyPipelineLayout(dev, layouts_[i], nullptr);
    }

    if (descPool_)
        vkDestroyDescriptorPool(dev, descPool_, nullptr);

    if (dsl3_)
        vkDestroyDescriptorSetLayout(dev, dsl3_, nullptr);
    if (dsl2_)
        vkDestroyDescriptorSetLayout(dev, dsl2_, nullptr);
    // dslDot2_ aliases dsl2_, don't destroy twice

    for (int i = 0; i < N_KERNELS; i++)
    {
        if (modules_[i])
            vkDestroyShaderModule(dev, modules_[i], nullptr);
    }

    initialized_ = false;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                          BLAS Operations
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanBLAS::copy(VK_BUFFER_RAW_TYPE bufX, VK_BUFFER_RAW_TYPE bufY, uint32_t n)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dsl2_, 1, &ds)) return false;
    writeDescriptors2(ds, bufX, bufY);

    uint32_t pushN = n;
    return dispatchPush8(COPY, dsl2_, ds, n, &pushN);
}


bool Foam::VulkanBLAS::scale(VK_BUFFER_RAW_TYPE bufX, VK_BUFFER_RAW_TYPE bufY, uint32_t n, float alpha)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dsl2_, 1, &ds)) return false;
    writeDescriptors2(ds, bufX, bufY);

    struct { uint32_t n; float alpha; } push = { n, alpha };
    return dispatchPush8(SCALE, dsl2_, ds, n, &push);
}


bool Foam::VulkanBLAS::axpy(VK_BUFFER_RAW_TYPE bufX, VK_BUFFER_RAW_TYPE bufY, uint32_t n, float alpha)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dsl2_, 1, &ds)) return false;
    writeDescriptors2(ds, bufX, bufY);

    struct { uint32_t n; float alpha; } push = { n, alpha };
    return dispatchPush8(AXPY, dsl2_, ds, n, &push);
}


bool Foam::VulkanBLAS::add(VK_BUFFER_RAW_TYPE bufX, VK_BUFFER_RAW_TYPE bufY, uint32_t n, float alpha, float beta)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dsl2_, 1, &ds)) return false;
    writeDescriptors2(ds, bufX, bufY);

    struct { uint32_t n; float alpha; float beta; } push = { n, alpha, beta };
    return dispatchPush12(ADD, dsl2_, ds, n, &push);
}


bool Foam::VulkanBLAS::dot(VK_BUFFER_RAW_TYPE bufX, VK_BUFFER_RAW_TYPE bufY, uint32_t n, float& result)
{
    VkDevice dev = ctx_.device();

    // --- Pass 1: partial sums ---
    uint32_t nWorkgroups = (n + workgroupSize_ - 1) / workgroupSize_;

    VkDescriptorSet ds1;
    if (!allocateDescriptorSets(dsl3_, 1, &ds1)) return false;
    writeDescriptors3(ds1, bufX, bufY, dotPartialBuf_);

    struct { uint32_t n; } push1 = { n };
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[DOT_PASS1]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[DOT_PASS1], 0, 1, &ds1, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, layouts_[DOT_PASS1],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push1), &push1
        );
        vkCmdDispatch(cmd, nWorkgroups, 1, 1);
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Memory barrier between pass1 and pass2 ---
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier
        (
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Pass 2: sum partial results ---
    VkDescriptorSet ds2;
    if (!allocateDescriptorSets(dslDot2_, 1, &ds2)) return false;
    writeDescriptors2(ds2, dotPartialBuf_, dotResultBuf_);

    struct { uint32_t nPartial; } push2 = { nWorkgroups };
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[DOT_PASS2]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[DOT_PASS2], 0, 1, &ds2, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, layouts_[DOT_PASS2],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push2), &push2
        );
        vkCmdDispatch(cmd, 1, 1, 1);
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Read back result ---
    // Host-coherent buffer, read directly
    result = *static_cast<const float*>(dotResultMapped_);

    // Free descriptor sets
    vkFreeDescriptorSets(dev, descPool_, 1, &ds1);
    vkFreeDescriptorSets(dev, descPool_, 1, &ds2);

    return true;
}


bool Foam::VulkanBLAS::nrm2(VK_BUFFER_RAW_TYPE bufX, uint32_t n, float& result)
{
    return dot(bufX, bufX, n, result);
}


bool Foam::VulkanBLAS::mul(VK_BUFFER_RAW_TYPE bufX, VK_BUFFER_RAW_TYPE bufY, VK_BUFFER_RAW_TYPE bufZ, uint32_t n)
{
    VkDescriptorSet ds;
    if (!allocateDescriptorSets(dsl3_, 1, &ds)) return false;
    writeDescriptors3(ds, bufX, bufY, bufZ);

    uint32_t pushN = n;
    return dispatchPush8(ELEMENTWISE_MUL, dsl3_, ds, n, &pushN);
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                     Multi-Dot Operations (BiCGStab)
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanBLAS::dotOffset
(
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY,
    uint32_t n,
    uint32_t offset,
    uint32_t dotIdx,
    float& result
)
{
    if (dotIdx >= MAX_MULTI_DOT) return false;

    VkDevice dev = ctx_.device();
    uint32_t nWorkgroups = (n + workgroupSize_ - 1) / workgroupSize_;

    // --- Pass 1: partial sums at offset ---
    {
        VkDescriptorSet ds;
        if (!allocateDescriptorSets(dsl3_, 1, &ds)) return false;
        writeDescriptors3(ds, bufX, bufY, dotPartialBuf_);

        // Push: { uint n; uint nWg; uint offset } = 12 bytes
        struct { uint32_t n; uint32_t nWg; uint32_t offset; } push1 = { n, nWorkgroups, offset };

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[DOT_PASS1_OFFSET]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[DOT_PASS1_OFFSET], 0, 1, &ds, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, layouts_[DOT_PASS1_OFFSET],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push1), &push1
        );
        vkCmdDispatch(cmd, nWorkgroups, 1, 1);
        ctx_.submitCommandBuffer(cmd);

        vkFreeDescriptorSets(dev, descPool_, 1, &ds);
    }

    // --- Memory barrier ---
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier
        (
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Pass 2: reduce partials to scalar ---
    // We use the standard DOT_PASS2 but read from dotPartBuf[offset],
    // and write to dotResultsBuf[dotIdx] via a temporary descriptor offset.
    // For simplicity: use DOT_PASS2 with dotResultsBuf as output,
    // then readback from dotResultsMapped_[dotIdx].
    // However DOT_PASS2 writes to binding 1 at offset 0.
    // We need it to write to dotResultsBuf at byte offset dotIdx*sizeof(float).
    // Solution: use a separate descriptor set with offset.
    {
        VkDescriptorSet ds;
        if (!allocateDescriptorSets(dslDot2_, 1, &ds)) return false;

        // Write descriptors: binding 0 = dotPartBuf at offset, binding 1 = dotResultsBuf at dotIdx offset
        VkDescriptorBufferInfo info[2]{};
        info[0].buffer = dotPartialBuf_;
        info[0].offset = offset * sizeof(float);
        info[0].range = nWorkgroups * sizeof(float);
        info[1].buffer = dotResultsBuf_;
        info[1].offset = dotIdx * sizeof(float);
        info[1].range = sizeof(float);

        VkWriteDescriptorSet writes[2]{};
        for (int i = 0; i < 2; i++)
        {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

        struct { uint32_t nPartial; } push2 = { nWorkgroups };

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[DOT_PASS2]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[DOT_PASS2], 0, 1, &ds, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, layouts_[DOT_PASS2],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push2), &push2
        );
        vkCmdDispatch(cmd, 1, 1, 1);
        ctx_.submitCommandBuffer(cmd);

        vkFreeDescriptorSets(dev, descPool_, 1, &ds);
    }

    // --- Read back result ---
    // Host-coherent, read directly from mapped pointer
    result = static_cast<const float*>(dotResultsMapped_)[dotIdx];

    return true;
}


bool Foam::VulkanBLAS::dotMulti
(
    const VK_BUFFER_RAW_TYPE* xBufs,
    const VK_BUFFER_RAW_TYPE* yBufs,
    uint32_t n,
    uint32_t nDots,
    float* results
)
{
    if (nDots == 0 || nDots > MAX_MULTI_DOT) return false;

    VkDevice dev = ctx_.device();
    uint32_t nWorkgroups = (n + workgroupSize_ - 1) / workgroupSize_;

    // --- Pass 1: nDots separate dispatches, each writes at its own offset ---
    for (uint32_t d = 0; d < nDots; d++)
    {
        VkDescriptorSet ds;
        if (!allocateDescriptorSets(dsl3_, 1, &ds)) return false;
        writeDescriptors3(ds, xBufs[d], yBufs[d], dotPartialBuf_);

        struct { uint32_t n; uint32_t nWg; uint32_t offset; } push1 = { n, nWorkgroups, d * nWorkgroups };

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[DOT_PASS1_OFFSET]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[DOT_PASS1_OFFSET], 0, 1, &ds, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, layouts_[DOT_PASS1_OFFSET],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push1), &push1
        );
        vkCmdDispatch(cmd, nWorkgroups, 1, 1);
        ctx_.submitCommandBuffer(cmd);

        vkFreeDescriptorSets(dev, descPool_, 1, &ds);
    }

    // --- Memory barrier ---
    {
        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier
        (
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        ctx_.submitCommandBuffer(cmd);
    }

    // --- Pass 2: nDots WGs in parallel via DOT_PASS2_MULTI ---
    {
        VkDescriptorSet ds;
        if (!allocateDescriptorSets(dslDot2_, 1, &ds)) return false;

        // binding 0 = dotPartBuf (all partials, layout: [dot0_parts | dot1_parts | ...])
        // binding 1 = dotResultsBuf (nDots output slots)
        VkDescriptorBufferInfo info[2]{};
        info[0].buffer = dotPartialBuf_;
        info[0].offset = 0;
        info[0].range = VK_WHOLE_SIZE;
        info[1].buffer = dotResultsBuf_;
        info[1].offset = 0;
        info[1].range = nDots * sizeof(float);

        VkWriteDescriptorSet writes[2]{};
        for (int i = 0; i < 2; i++)
        {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

        struct { uint32_t nPartial; } push2 = { nWorkgroups };

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[DOT_PASS2_MULTI]);
        vkCmdBindDescriptorSets
        (
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            layouts_[DOT_PASS2_MULTI], 0, 1, &ds, 0, nullptr
        );
        vkCmdPushConstants
        (
            cmd, layouts_[DOT_PASS2_MULTI],
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push2), &push2
        );
        vkCmdDispatch(cmd, nDots, 1, 1);  // nDots WGs, each handles one dot
        ctx_.submitCommandBuffer(cmd);

        vkFreeDescriptorSets(dev, descPool_, 1, &ds);
    }

    // --- Read back results ---
    const float* mapped = static_cast<const float*>(dotResultsMapped_);
    for (uint32_t d = 0; d < nDots; d++)
    {
        results[d] = mapped[d];
    }

    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//              Into Variants — Record Into External Command Buffer
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanBLAS::copyInto
(
    VkCommandBuffer cmd,
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY,
    uint32_t n,
    VkDescriptorSet ds
)
{
    writeDescriptors2(ds, bufX, bufY);
    uint32_t pushN = n;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[COPY]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[COPY], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[COPY],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pushN), &pushN
    );
    uint32_t nWG = (n + workgroupSize_ - 1) / workgroupSize_;
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


bool Foam::VulkanBLAS::scaleInto
(
    VkCommandBuffer cmd,
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY,
    uint32_t n,
    float alpha,
    VkDescriptorSet ds
)
{
    writeDescriptors2(ds, bufX, bufY);
    struct { uint32_t n; float alpha; } push = { n, alpha };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[SCALE]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[SCALE], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[SCALE],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    uint32_t nWG = (n + workgroupSize_ - 1) / workgroupSize_;
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


bool Foam::VulkanBLAS::axpyInto
(
    VkCommandBuffer cmd,
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY,
    uint32_t n,
    float alpha,
    VkDescriptorSet ds
)
{
    writeDescriptors2(ds, bufX, bufY);
    struct { uint32_t n; float alpha; } push = { n, alpha };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[AXPY]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[AXPY], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[AXPY],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    uint32_t nWG = (n + workgroupSize_ - 1) / workgroupSize_;
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


bool Foam::VulkanBLAS::addInto
(
    VkCommandBuffer cmd,
    VK_BUFFER_RAW_TYPE bufX,
    VK_BUFFER_RAW_TYPE bufY,
    uint32_t n,
    float alpha,
    float beta,
    VkDescriptorSet ds
)
{
    writeDescriptors2(ds, bufX, bufY);
    struct { uint32_t n; float alpha; float beta; } push = { n, alpha, beta };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[ADD]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts_[ADD], 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, layouts_[ADD],
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push
    );
    uint32_t nWG = (n + workgroupSize_ - 1) / workgroupSize_;
    vkCmdDispatch(cmd, nWG, 1, 1);
    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//              Descriptor Set Allocation Helpers
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanBLAS::allocDsl2(VkDescriptorSet* ds)
{
    return allocateDescriptorSets(dsl2_, 1, ds);
}


void Foam::VulkanBLAS::freeDsl2(VkDescriptorSet ds)
{
    if (ds != VK_NULL_HANDLE)
    {
        vkFreeDescriptorSets(ctx_.device(), descPool_, 1, &ds);
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Diagnostics
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void Foam::VulkanBLAS::printInfo() const
{
    std::cout << "VulkanBLAS Status: " << (initialized_ ? "OK" : "NOT INITIALIZED") << "\n";
    std::cout << "  Workgroup size: " << workgroupSize_ << "\n";
    std::cout << "  Dot scratch buffer: " << dotPartialSize_ << " bytes\n";
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                          Internal Helpers
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanBLAS::loadModule(Kernel kid, const char* spvPath)
{
    std::ifstream file(spvPath, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "VulkanBLAS: cannot open " << spvPath << "\n";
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


bool Foam::VulkanBLAS::createPipeline
(
    Kernel kid,
    VkDescriptorSetLayout dsl,
    uint32_t pushSize
)
{
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = pushSize;

    VkPipelineLayoutCreateInfo lc{};
    lc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &dsl;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges = &pcr;

    if (vkCreatePipelineLayout(ctx_.device(), &lc, nullptr, &layouts_[kid]) != VK_SUCCESS)
    {
        std::cerr << "VulkanBLAS: failed to create pipeline layout for kernel " << kid << "\n";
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


bool Foam::VulkanBLAS::allocateDescriptorSets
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


bool Foam::VulkanBLAS::dispatchKernel
(
    Kernel kid,
    VkDescriptorSetLayout dsl,
    VkDescriptorSet ds,
    uint32_t nElements
)
{
    uint32_t nWG = (nElements + workgroupSize_ - 1) / workgroupSize_;

    // Create temporary pipeline layout from dsl (layout owns nothing — just rebind)
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 0; // No push constants
    VkPipelineLayoutCreateInfo lc{};
    lc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &dsl;
    lc.pushConstantRangeCount = 0;
    lc.pPushConstantRanges = nullptr;
    VkPipelineLayout tmpLayout;
    if (vkCreatePipelineLayout(ctx_.device(), &lc, nullptr, &tmpLayout) != VK_SUCCESS)
        return false;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[kid]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        tmpLayout, 0, 1, &ds, 0, nullptr
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    vkDestroyPipelineLayout(ctx_.device(), tmpLayout, nullptr);
    ctx_.submitCommandBuffer(cmd);
    return true;
}


bool Foam::VulkanBLAS::dispatchPush8
(
    Kernel kid,
    VkDescriptorSetLayout dsl,
    VkDescriptorSet ds,
    uint32_t nElements,
    const void* pushData
)
{
    uint32_t nWG = (nElements + workgroupSize_ - 1) / workgroupSize_;

    // Create temporary pipeline layout from dsl for dispatch
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 8;
    VkPipelineLayoutCreateInfo lc{};
    lc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &dsl;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges = &pcr;
    VkPipelineLayout tmpLayout;
    if (vkCreatePipelineLayout(ctx_.device(), &lc, nullptr, &tmpLayout) != VK_SUCCESS)
        return false;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[kid]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        tmpLayout, 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, tmpLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pushData
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    vkDestroyPipelineLayout(ctx_.device(), tmpLayout, nullptr);
    ctx_.submitCommandBuffer(cmd);
    return true;
}


bool Foam::VulkanBLAS::dispatchPush12
(
    Kernel kid,
    VkDescriptorSetLayout dsl,
    VkDescriptorSet ds,
    uint32_t nElements,
    const void* pushData
)
{
    uint32_t nWG = (nElements + workgroupSize_ - 1) / workgroupSize_;

    // Create temporary pipeline layout from dsl for dispatch
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 12;
    VkPipelineLayoutCreateInfo lc{};
    lc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &dsl;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges = &pcr;
    VkPipelineLayout tmpLayout;
    if (vkCreatePipelineLayout(ctx_.device(), &lc, nullptr, &tmpLayout) != VK_SUCCESS)
        return false;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[kid]);
    vkCmdBindDescriptorSets
    (
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        tmpLayout, 0, 1, &ds, 0, nullptr
    );
    vkCmdPushConstants
    (
        cmd, tmpLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pushData
    );
    vkCmdDispatch(cmd, nWG, 1, 1);
    vkDestroyPipelineLayout(ctx_.device(), tmpLayout, nullptr);
    ctx_.submitCommandBuffer(cmd);
    return true;
}


void Foam::VulkanBLAS::writeDescriptors2
(
    VkDescriptorSet ds,
    const VK_BUFFER_RAW_TYPE buf0,
    const VK_BUFFER_RAW_TYPE buf1
)
{
    VkDescriptorBufferInfo info[2]{};
    info[0].buffer = const_cast<VK_BUFFER_RAW_TYPE>(buf0); info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = const_cast<VK_BUFFER_RAW_TYPE>(buf1); info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[2]{};
    for (int i = 0; i < 2; i++)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(ctx_.device(), 2, writes, 0, nullptr);
}


void Foam::VulkanBLAS::writeDescriptors3
(
    VkDescriptorSet ds,
    const VK_BUFFER_RAW_TYPE buf0,
    const VK_BUFFER_RAW_TYPE buf1,
    const VK_BUFFER_RAW_TYPE buf2
)
{
    VkDescriptorBufferInfo info[3]{};
    info[0].buffer = const_cast<VK_BUFFER_RAW_TYPE>(buf0); info[0].offset = 0; info[0].range = VK_WHOLE_SIZE;
    info[1].buffer = const_cast<VK_BUFFER_RAW_TYPE>(buf1); info[1].offset = 0; info[1].range = VK_WHOLE_SIZE;
    info[2].buffer = const_cast<VK_BUFFER_RAW_TYPE>(buf2); info[2].offset = 0; info[2].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; i++)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(ctx_.device(), 3, writes, 0, nullptr);
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
