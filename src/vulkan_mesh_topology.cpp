/*---------------------------------------------------------------------------*\
  VulkanMeshTopology Implementation — GPU Mesh Topology Manager
\*---------------------------------------------------------------------------*/

#include "vulkan_mesh_topology.hpp"
#include <cstring>
#include <iostream>

namespace Foam
{

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                        Construction / Destruction
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VulkanMeshTopology::VulkanMeshTopology(const VulkanComputeContext& ctx)
:
    ctx_(ctx),
    initialized_(false),
    nCells_(0),
    nInternalFaces_(0),
    nFaces_(0),
    nColors_(0),
    maxColorGroupSize_(0)
{}


Foam::VulkanMeshTopology::~VulkanMeshTopology()
{
    destroy();
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Initialization
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanMeshTopology::initialize
(
    const labelList& owner,
    const labelList& neighbour,
    const scalarField& Sf,
    const scalarField& SfVec,
    const scalarField& V,
    const scalarField& interpW,
    const List<List<label>>& colorGroups
)
{
    if (initialized_) return true;

    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    // Store mesh dimensions
    nInternalFaces_ = owner.size();
    nCells_ = V.size();
    nFaces_ = Sf.size();
    colorGroups_ = colorGroups;
    nColors_ = colorGroups_.size();

    // Find max color group size (for faceIdx buffer)
    maxColorGroupSize_ = 0;
    for (label c = 0; c < nColors_; c++)
    {
        if (colorGroups_[c].size() > maxColorGroupSize_)
        {
            maxColorGroupSize_ = colorGroups_[c].size();
        }
    }

    std::cout << "VulkanMeshTopology::initialize: "
              << nCells_ << " cells, " << nInternalFaces_ << " internal faces, "
              << nFaces_ << " total faces, " << nColors_ << " colors, "
              << "max group size " << maxColorGroupSize_ << "\n";

    // --- Create device-local buffers ---

    // Owner (int32, nInternalFaces)
    VkBufferUsageFlags storageBit = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!createDeviceBuffer(nInternalFaces_ * sizeof(int32_t), storageBit,
                            bufOwner_, memOwner_)) return false;

    // Neighbour (int32, nInternalFaces)
    if (!createDeviceBuffer(nInternalFaces_ * sizeof(int32_t), storageBit,
                            bufNeighbour_, memNeighbour_)) return false;

    // Sf (float, nFaces)
    if (!createDeviceBuffer(nFaces_ * sizeof(float), storageBit,
                            bufSf_, memSf_)) return false;

    // V (float, nCells)
    if (!createDeviceBuffer(nCells_ * sizeof(float), storageBit,
                            bufV_, memV_)) return false;

    // Interpolation weights (float, nFaces)
    if (!createDeviceBuffer(nFaces_ * sizeof(float), storageBit,
                            bufInterpW_, memInterpW_)) return false;

    // Face index buffer for color-group dispatch (int32, maxColorGroupSize)
    VkBufferUsageFlags faceIdxUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!createDeviceBuffer(maxColorGroupSize_ * sizeof(int32_t), faceIdxUsage,
                            bufFaceIdx_, memFaceIdx_)) return false;

    // Staging buffer for face index uploads (host-visible)
    if (!createHostBuffer(maxColorGroupSize_ * sizeof(int32_t),
                         stageFaceIdx_, memStageFaceIdx_)) return false;

    // --- Upload data to GPU ---

    // Owner
    if (!uploadToDevice(bufOwner_, memOwner_, owner.begin(),
                        nInternalFaces_ * sizeof(int32_t))) return false;

    // Neighbour
    if (!uploadToDevice(bufNeighbour_, memNeighbour_, neighbour.begin(),
                        nInternalFaces_ * sizeof(int32_t))) return false;

    // Sf
    if (!uploadToDevice(bufSf_, memSf_, Sf.begin(),
                        nFaces_ * sizeof(float))) return false;

    // SfVec (face area vectors, optional)
    bufSfVec_ = VK_NULL_HANDLE;
    memSfVec_ = VK_NULL_HANDLE;
    if (SfVec.size() > 0)
    {
        if (!createDeviceBuffer(nFaces_ * 3 * sizeof(float), storageBit,
                                bufSfVec_, memSfVec_)) return false;
        if (!uploadToDevice(bufSfVec_, memSfVec_, SfVec.begin(),
                            nFaces_ * 3 * sizeof(float))) return false;
    }

    // V
    if (!uploadToDevice(bufV_, memV_, V.begin(),
                        nCells_ * sizeof(float))) return false;

    // Interpolation weights
    if (!uploadToDevice(bufInterpW_, memInterpW_, interpW.begin(),
                        nFaces_ * sizeof(float))) return false;

    initialized_ = true;
    return true;
}


bool Foam::VulkanMeshTopology::initializeRaw
(
    const int32_t* owner,
    const int32_t* neighbour,
    int32_t nInternalFaces,
    const float* Sf,
    const float* SfVec,
    int32_t nFaces,
    const float* V,
    int32_t nCells,
    const float* interpW,
    int32_t nColors,
    const int32_t** colorGroupArrays,
    const int32_t* colorGroupSizes
)
{
    if (initialized_) return true;

    // Store dimensions
    nInternalFaces_ = nInternalFaces;
    nCells_ = nCells;
    nFaces_ = nFaces;
    nColors_ = nColors;

    // Copy color groups
    colorGroups_.resize(nColors);
    maxColorGroupSize_ = 0;
    for (int32_t c = 0; c < nColors; c++)
    {
        int32_t sz = colorGroupSizes[c];
        colorGroups_[c].resize(sz);
        for (int32_t i = 0; i < sz; i++)
            colorGroups_[c][i] = colorGroupArrays[c][i];
        if (sz > maxColorGroupSize_) maxColorGroupSize_ = sz;
    }

    std::cout << "VulkanMeshTopology::initializeRaw: "
              << nCells_ << " cells, " << nInternalFaces_ << " internal faces, "
              << nFaces_ << " total faces, " << nColors_ << " colors\n";

    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();
    VkBufferUsageFlags storageBit = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    if (!createDeviceBuffer(nInternalFaces_ * sizeof(int32_t), storageBit,
                            bufOwner_, memOwner_)) return false;
    if (!createDeviceBuffer(nInternalFaces_ * sizeof(int32_t), storageBit,
                            bufNeighbour_, memNeighbour_)) return false;
    if (!createDeviceBuffer(nFaces_ * sizeof(float), storageBit,
                            bufSf_, memSf_)) return false;
    if (!createDeviceBuffer(nCells_ * sizeof(float), storageBit,
                            bufV_, memV_)) return false;
    if (!createDeviceBuffer(nFaces_ * sizeof(float), storageBit,
                            bufInterpW_, memInterpW_)) return false;

    VkBufferUsageFlags faceIdxUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!createDeviceBuffer(maxColorGroupSize_ * sizeof(int32_t), faceIdxUsage,
                            bufFaceIdx_, memFaceIdx_)) return false;
    if (!createHostBuffer(maxColorGroupSize_ * sizeof(int32_t),
                         stageFaceIdx_, memStageFaceIdx_)) return false;

    if (!uploadToDevice(bufOwner_, memOwner_, owner,
                        nInternalFaces_ * sizeof(int32_t))) return false;
    if (!uploadToDevice(bufNeighbour_, memNeighbour_, neighbour,
                        nInternalFaces_ * sizeof(int32_t))) return false;
    if (!uploadToDevice(bufSf_, memSf_, Sf,
                        nFaces_ * sizeof(float))) return false;

    // Upload SfVec (face area vectors) if provided
    bufSfVec_ = VK_NULL_HANDLE;
    memSfVec_ = VK_NULL_HANDLE;
    if (SfVec != nullptr)
    {
        if (!createDeviceBuffer(nFaces_ * 3 * sizeof(float), storageBit,
                                bufSfVec_, memSfVec_)) return false;
        if (!uploadToDevice(bufSfVec_, memSfVec_, SfVec,
                            nFaces_ * 3 * sizeof(float))) return false;
    }

    if (!uploadToDevice(bufV_, memV_, V,
                        nCells_ * sizeof(float))) return false;
    if (!uploadToDevice(bufInterpW_, memInterpW_, interpW,
                        nFaces_ * sizeof(float))) return false;

    initialized_ = true;
    return true;
}


void Foam::VulkanMeshTopology::destroy()
{
    VkDevice dev = ctx_.device();

    destroyBuffer(bufOwner_, memOwner_);
    destroyBuffer(bufNeighbour_, memNeighbour_);
    destroyBuffer(bufSf_, memSf_);
    destroyBuffer(bufSfVec_, memSfVec_);
    destroyBuffer(bufV_, memV_);
    destroyBuffer(bufInterpW_, memInterpW_);
    destroyBuffer(bufFaceIdx_, memFaceIdx_);
    destroyBuffer(stageFaceIdx_, memStageFaceIdx_);

    initialized_ = false;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                     Face Index Upload (for color-group dispatch)
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanMeshTopology::uploadFaceIndices(label colorGroup) const
{
    if (colorGroup < 0 || colorGroup >= nColors_) return false;

    VkDevice dev = ctx_.device();
    const List<label>& faces = colorGroups_[colorGroup];
    label nFaces = faces.size();

    if (nFaces == 0) return true;

    // Map staging buffer and copy face indices
    void* mapped = nullptr;
    if (vkMapMemory(dev, memStageFaceIdx_, 0, nFaces * sizeof(int32_t), 0, &mapped)
        != VK_SUCCESS)
    {
        std::cerr << "VulkanMeshTopology::uploadFaceIndices: failed to map staging buffer\n";
        return false;
    }

    // Convert label (likely 64-bit) to int32_t for GPU
    int32_t* dst = static_cast<int32_t*>(mapped);
    for (label i = 0; i < nFaces; i++)
    {
        dst[i] = static_cast<int32_t>(faces[i]);
    }

    vkUnmapMemory(dev, memStageFaceIdx_);

    // Copy from staging to device-local faceIdx buffer
    VkCommandBuffer cmd = ctx_.createCommandBuffer();

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size = nFaces * sizeof(int32_t);
    vkCmdCopyBuffer(cmd, stageFaceIdx_, bufFaceIdx_, 1, &copyRegion);

    // Barrier: transfer → compute shader read
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = bufFaceIdx_;
    barrier.size = nFaces * sizeof(int32_t);

    vkCmdPipelineBarrier
    (
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 1, &barrier, 0, nullptr
    );

    ctx_.submitCommandBuffer(cmd);
    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                           Diagnostics
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void Foam::VulkanMeshTopology::printInfo() const
{
    std::cout << "VulkanMeshTopology Status: "
              << (initialized_ ? "INITIALIZED" : "NOT INITIALIZED") << "\n";
    if (initialized_)
    {
        std::cout << "  Cells:           " << nCells_ << "\n";
        std::cout << "  Internal faces:  " << nInternalFaces_ << "\n";
        std::cout << "  Total faces:     " << nFaces_ << "\n";
        std::cout << "  Colors:          " << nColors_ << "\n";
        std::cout << "  Max group size:  " << maxColorGroupSize_ << "\n";
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                          Internal Helpers
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

bool Foam::VulkanMeshTopology::createDeviceBuffer
(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer& buf,
    VkDeviceMemory& mem,
    VkMemoryPropertyFlags memFlags
)
{
    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
    {
        std::cerr << "VulkanMeshTopology: failed to create device buffer\n";
        return false;
    }

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);

    uint32_t memType = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
    {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & memFlags))
        {
            memType = i;
            break;
        }
    }

    if (memType == UINT32_MAX)
    {
        std::cerr << "VulkanMeshTopology: failed to find memory type\n";
        return false;
    }

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = memType;

    if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
    {
        std::cerr << "VulkanMeshTopology: failed to allocate memory\n";
        return false;
    }

    vkBindBufferMemory(dev, buf, mem, 0);
    return true;
}


bool Foam::VulkanMeshTopology::createHostBuffer
(
    VkDeviceSize size,
    VkBuffer& buf,
    VkDeviceMemory& mem
)
{
    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
    {
        std::cerr << "VulkanMeshTopology: failed to create host buffer\n";
        return false;
    }

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);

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
        std::cerr << "VulkanMeshTopology: failed to find host-visible memory type\n";
        return false;
    }

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = memType;

    if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS)
    {
        std::cerr << "VulkanMeshTopology: failed to allocate host memory\n";
        return false;
    }

    vkBindBufferMemory(dev, buf, mem, 0);
    return true;
}


bool Foam::VulkanMeshTopology::uploadToDevice
(
    const VkBuffer& dstBuf,
    VkDeviceMemory dstMem,
    const void* data,
    VkDeviceSize size
)
{
    VkDevice dev = ctx_.device();
    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();

    // Create staging buffer
    VkBuffer staging;
    VkDeviceMemory stagingMem = VK_NULL_HANDLE;

    if (!createHostBuffer(size, staging, stagingMem))
    {
        return false;
    }

    // Map and copy data to staging
    void* mapped = nullptr;
    if (vkMapMemory(dev, stagingMem, 0, size, 0, &mapped) != VK_SUCCESS)
    {
        std::cerr << "VulkanMeshTopology::uploadToDevice: failed to map staging\n";
        vkDestroyBuffer(dev, staging, nullptr);
        vkFreeMemory(dev, stagingMem, nullptr);
        return false;
    }

    std::memcpy(mapped, data, size);
    vkUnmapMemory(dev, stagingMem);

    // Copy staging -> device-local
    VkCommandBuffer cmd = ctx_.createCommandBuffer();

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size = size;
    vkCmdCopyBuffer(cmd, staging, dstBuf, 1, &copyRegion);

    // Barrier: transfer → compute shader read
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = dstBuf;
    barrier.size = size;

    vkCmdPipelineBarrier
    (
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 1, &barrier, 0, nullptr
    );

    ctx_.submitCommandBuffer(cmd);

    // Cleanup staging
    vkDestroyBuffer(dev, staging, nullptr);
    vkFreeMemory(dev, stagingMem, nullptr);

    return true;
}


void Foam::VulkanMeshTopology::destroyBuffer(VkBuffer& buf, VkDeviceMemory& mem)
{
    VkDevice dev = ctx_.device();
    if (buf != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(dev, buf, nullptr);
        buf = VK_NULL_HANDLE;
    }
    if (mem != VK_NULL_HANDLE)
    {
        vkFreeMemory(dev, mem, nullptr);
        mem = VK_NULL_HANDLE;
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
