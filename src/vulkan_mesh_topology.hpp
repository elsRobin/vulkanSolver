/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanMeshTopology — GPU Mesh Topology Manager

  Uploads mesh geometry and connectivity data to GPU once per simulation.
  Provides shared buffers for VulkanFieldOps and VulkanSpMV.

  Provides:
    - owner/neighbour cell indices (for face-colored scatter operations)
    - Face area vectors (Sf), cell volumes (V)
    - Interpolation weights (linear scheme, pre-computed)
    - Face coloring data (colorGroups for scatter dispatch)

  Dependencies:
    - VulkanComputeContext (from vulkanSolver.H)

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanMeshTopology_H
#define Foam_VulkanMeshTopology_H

// In standalone test mode (VULKAN_STANDALONE defined), skip standard library headers
// and use minimal type stubs + VulkanComputeContext
#include "vulkan_standalone.hpp"
#include "vulkan_compute_context.hpp"

#include <vulkan/vulkan.h>
#include <cstdint>

namespace Foam
{

// Forward declaration
class VulkanComputeContext;

/*---------------------------------------------------------------------------*\
                Class VulkanMeshTopology Declaration
\*---------------------------------------------------------------------------*/

class VulkanMeshTopology
{
private:

    // Vulkan context reference (NOT owned)
    const VulkanComputeContext& ctx_;

    bool initialized_;

    // Mesh dimensions
    label nCells_;
    label nInternalFaces_;
    label nFaces_;              // total faces (internal + boundary)
    label nColors_;
    label maxColorGroupSize_;

    // Device-local storage buffers (uploaded once, read-only by kernels)
    VkBuffer bufOwner_;         // int32[], nInternalFaces
    VkBuffer bufNeighbour_;     // int32[], nInternalFaces
    VkBuffer bufSf_;            // float[], nFaces (face area magnitude, scalar)
    VkBuffer bufSfVec_;         // float[], nFaces*3 (face area vectors, vec3)
    VkBuffer bufV_;             // float[], nCells
    VkBuffer bufInterpW_;       // float[], nFaces (interpolation weights)

    // Device memory handles
    VkDeviceMemory memOwner_;
    VkDeviceMemory memNeighbour_;
    VkDeviceMemory memSf_;
    VkDeviceMemory memSfVec_;
    VkDeviceMemory memV_;
    VkDeviceMemory memInterpW_;

    // Face index buffer for color-group dispatch (reused per color)
    VkBuffer bufFaceIdx_;       // int32[], maxColorGroupSize
    VkDeviceMemory memFaceIdx_;

    // Staging buffers for upload (host-visible)
    VkBuffer stageFaceIdx_;
    VkDeviceMemory memStageFaceIdx_;

    // Color groups for scatter operations
    List<List<label>> colorGroups_;

public:

    // Constructor / Destructor
    explicit VulkanMeshTopology(const VulkanComputeContext& ctx);
    ~VulkanMeshTopology();

    // No copy
    VulkanMeshTopology(const VulkanMeshTopology&) = delete;
    VulkanMeshTopology& operator=(const VulkanMeshTopology&) = delete;

    // Initialize from raw mesh data (no external dependency at header level)
    // owner/neighbour: size nInternalFaces (int32_t arrays)
    // Sf: size nFaces (face area magnitude for scalar fields)
    // SfVec: size nFaces*3 (face area vectors, vec3, optional)
    // V: size nCells (cell volumes)
    // interpW: size nFaces (interpolation weights)
    // colorGroups: face coloring result
    bool initialize
    (
        const labelList& owner,
        const labelList& neighbour,
        const scalarField& Sf,
        const scalarField& SfVec,        // vec3 per face (nFaces*3), optional
        const scalarField& V,
        const scalarField& interpW,
        const List<List<label>>& colorGroups
    );

    // Initialize from raw C arrays (for standalone usage)
    bool initializeRaw
    (
        const int32_t* owner,
        const int32_t* neighbour,
        int32_t nInternalFaces,
        const float* Sf,
        const float* SfVec,               // vec3 per face (nFaces*3), can be nullptr
        int32_t nFaces,
        const float* V,
        int32_t nCells,
        const float* interpW,
        int32_t nColors,
        const int32_t** colorGroupArrays,  // array of nColors pointers
        const int32_t* colorGroupSizes      // size of each group
    );

    // Cleanup all GPU resources
    void destroy();

    bool isValid() const { return initialized_; }

    // ================================================================
    //  Buffer Accessors (for VulkanFieldOps descriptor sets)
    // ================================================================

    const VkBuffer& ownerBuf()     const { return bufOwner_; }
    const VkBuffer& neighbourBuf() const { return bufNeighbour_; }
    const VkBuffer& sfBuf()        const { return bufSf_; }
    const VkBuffer& sfVecBuf()     const { return bufSfVec_; }
    const VkBuffer& vBuf()         const { return bufV_; }
    const VkBuffer& interpWBuf()   const { return bufInterpW_; }
    const VkBuffer& faceIdxBuf()   const { return bufFaceIdx_; }

    // ================================================================
    //  Dimension Accessors
    // ================================================================

    label nCells()          const { return nCells_; }
    label nInternalFaces()  const { return nInternalFaces_; }
    label nFaces()          const { return nFaces_; }
    label nColors()         const { return nColors_; }
    label maxColorGroupSize() const { return maxColorGroupSize_; }

    // Color groups for scatter dispatch
    const List<List<label>>& colorGroups() const { return colorGroups_; }

    // ================================================================
    //  Face Index Upload (for color-group dispatch)
    //  Copies face indices of color group c into bufFaceIdx_ via staging
    // ================================================================

    bool uploadFaceIndices(label colorGroup) const;

    void printInfo() const;

private:

    // Create device-local and staging buffers
    bool createDeviceBuffer
    (
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkBuffer& buf,
        VkDeviceMemory& mem,
        VkMemoryPropertyFlags memFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );

    bool createHostBuffer
    (
        VkDeviceSize size,
        VkBuffer& buf,
        VkDeviceMemory& mem
    );

    // Upload data via staging buffer + command buffer copy
    bool uploadToDevice
    (
        const VkBuffer& dstBuf,
        VkDeviceMemory dstMem,
        const void* data,
        VkDeviceSize size
    );

    void destroyBuffer(VkBuffer& buf, VkDeviceMemory& mem);
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
