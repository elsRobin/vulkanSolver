/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  vulkanHalo.H — Phase 5: MPI Boundary (Halo) Synchronization

  Manages GPU ↔ CPU ↔ MPI data exchange for boundary patch cells.

  Design: Route 4 (HOST_CACHED buffer) + Route 2 (async interior/halo overlap)
    - halo cells use dedicated HOST_VISIBLE | HOST_CACHED buffer
    - GPU writes halo values directly → CPU reads with cached access (zero PCIe copy)
    - flush: vkFlushMappedMemoryRanges (before MPI_Isend)
    - invalidate: vkInvalidateMappedMemoryRanges (after MPI_Irecv)
    - interior cells continue GPU computation while halo data is in transit

  MPI Communication Pattern:
    - Each rank sends halo face values to neighbor ranks
    - Receives halo values from neighbor ranks
    - Uses MPI_Isend / MPI_Irecv for non-blocking overlap
    - MPI_Waitall to synchronize

  Integration with vulkanSolver:
    Interior cells (GPU): GPU computes continuously
    Halo cells (CPU):     CPU packs → MPI_Isend / Irecv → GPU unpacks

  Dependencies:
    - VulkanComputeContext (from vulkanSolver.H)
    - vulkanMPI.H (for MPI communication)
    - SPIR-V binaries: unpack_halo.spv

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanHalo_H
#define Foam_VulkanHalo_H

#include "vulkan_solver.hpp"
#include "vulkan_mpi.hpp"
#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>

// Forward declaration for MPI_Comm (always define it)
#if 0 // MPI disabled in standalone
#include <mpi.h>
#else
typedef int MPI_Comm;
#endif

namespace Foam
{

// Forward declaration
class VulkanComputeContext;

/*---------------------------------------------------------------------------*\
                Class VulkanHalo Declaration
\*---------------------------------------------------------------------------*/

class VulkanHalo
{
public:

    // Description of a boundary patch / neighbor rank
    struct PatchDesc
    {
        int         neighborRank;   // MPI rank of neighbor process (-1 for boundary)
        uint32_t    nFaces;          // number of faces in this patch
        uint32_t    nInteriorCells; // number of interior (owned) cells for this patch
        std::vector<uint32_t> faceIndices;      // indices of boundary faces
        std::vector<uint32_t> interiorCellIds;   // owner cell IDs for each face (gather source)
        std::vector<uint32_t> haloCellIds;       // ghost/halo cell IDs for each face (scatter target)
    };

    // Per-patch persistent buffers (HOST_CACHED for zero-copy GPU→CPU access)
    struct PatchBuffers
    {
        // Send buffer: GPU writes halo values → CPU reads → MPI_Isend
        VkBuffer    sendBuf;
        VkDeviceMemory sendMem;
        float*      sendMapped;   // persistently mapped

        // Recv buffer: MPI_Irecv → CPU writes → GPU reads (via vkInvalidate)
        VkBuffer    recvBuf;
        VkDeviceMemory recvMem;
        float*      recvMapped;  // persistently mapped

        // GPU-side face index buffers (device-local)
        VkBuffer    interiorCellIdsBuf;   // interior cell IDs for pack shader (binding 2)
        VkDeviceMemory interiorCellIdsMem;
        VkBuffer    haloCellIdsBuf;       // halo cell IDs for unpack shader (binding 2)
        VkDeviceMemory haloCellIdsMem;

        // MPI request handles (non-blocking)
#if 0 // MPI disabled in standalone
        MPI_Request sendReq;
        MPI_Request recvReq;
#endif
        bool        sendPosted;
        bool        recvPosted;
    };

private:

    // Vulkan context reference (NOT owned)
    const VulkanComputeContext& ctx_;

    // Boundary patches (one per neighbor rank + local boundaries)
    std::vector<PatchDesc>       patches_;
    std::vector<PatchBuffers>   patchBufs_;

    // Unpack shader (GPU reads recv buffer → writes to field buffer)
    VkShaderModule               packModule_;
    VkPipeline                   packPipeline_;
    VkPipelineLayout             packLayout_;
    VkDescriptorSetLayout        packDsl_;

    VkShaderModule               unpackModule_;
    VkPipeline                   unpackPipeline_;
    VkPipelineLayout             unpackLayout_;
    VkDescriptorSetLayout        unpackDsl_;
    VkDescriptorPool             unpackPool_;

    bool initialized_;
    uint32_t workgroupSize_;

    // --- Internal helpers ---

    bool createPackPipeline();
    bool createUnpackPipeline();
    bool allocatePatchBuffers(const PatchDesc& patch);

    // Pack halo data: read from field buffer → write to send buffer
    bool packHalo
    (
        const VkBuffer& fieldBuf,
        const PatchDesc& patch,
        const PatchBuffers& pbuf
    );

    // Unpack halo data: read from recv buffer → write to field buffer
    bool unpackHalo
    (
        const VkBuffer& fieldBuf,
        const PatchDesc& patch,
        const PatchBuffers& pbuf
    );

public:

    // Constructor / Destructor
    explicit VulkanHalo(const VulkanComputeContext& ctx);
    ~VulkanHalo();

    // No copy
    VulkanHalo(const VulkanHalo&) = delete;
    VulkanHalo& operator=(const VulkanHalo&) = delete;

    // Initialize from patch descriptions
    // patches: boundary patches extracted from input mesh
    // nCells: total number of cells (for field buffer sizing)
    // nInteriorCells: number of interior (non-halo) cells
    bool initialize
    (
        const std::vector<PatchDesc>& patches,
        uint32_t nCells,
        uint32_t nInteriorCells
    );

    // Cleanup
    void destroy();

    bool isValid() const { return initialized_; }
    uint32_t nPatches() const { return static_cast<uint32_t>(patches_.size()); }

    // ================================================================
    //  Halo Synchronization API
    // ================================================================

    // Synchronize boundary: pack → MPI_Isend/Irecv → unpack
    //
    // This is the blocking variant — waits for MPI to complete.
    // The async variant (syncBoundaryAsync) is below.
    //
    // fieldBuf: GPU buffer containing the full solution vector (interior + halo cells)
    // interiorCmd: optional command buffer for interior computation overlap
    // mpiComm: MPI communicator (renamed from 'comm' to avoid macro conflict)
    //
    // Returns true on success.
    bool syncBoundary
    (
        const VkBuffer& fieldBuf,
        VkCommandBuffer interiorCmd,
        MPI_Comm mpiComm
    );

    // Async variant: starts MPI communication without waiting
    // Caller should call waitBoundary() to synchronize later.
    bool beginBoundary
    (
        const VkBuffer& fieldBuf,
        MPI_Comm mpiComm
    );

    // Wait for async boundary exchange to complete and unpack
    bool endBoundary
    (
        const VkBuffer& fieldBuf
    );

    // Full async: beginBoundary + endBoundary (same as syncBoundary but split)
    // Usage:
    //   1. beginBoundary(fieldBuf, comm) — starts pack + MPI_Isend/Irecv
    //   2. Interior GPU computation continues...
    //   3. endBoundary(fieldBuf)          — waits + unpacks

    // Diagnostics
    void printInfo() const;
};


/*---------------------------------------------------------------------------*\
                    CPU Utility: Build Patch Descriptions
\*---------------------------------------------------------------------------*/

// Build patch descriptions from input mesh boundary information.
// This runs on CPU and extracts neighbor rank + face indices for each patch.
//
// Input:
//   boundaryPatches: input polyPatch list (boundary mesh patches)
//   lduAddr: lduAddressing with owner/neighbour
//   nInternalFaces: number of internal faces
//
// Output:
//   vector of PatchDesc, one per processor boundary patch (skips local boundaries)

inline std::vector<VulkanHalo::PatchDesc> buildPatchDescs
(
    const labelList& owner,      // owner cell per face [nInternalFaces]
    const labelList& neighbour, // neighbour cell per face [nInternalFaces]
    uint32_t nInternalFaces
)
{
    std::vector<VulkanHalo::PatchDesc> patches;

    // Build face → (owner, neighbour) mapping
    for (uint32_t f = 0; f < nInternalFaces; f++)
    {
        label own = owner[f];
        label neigh = neighbour[f];
        // If neighbour >= 0, it's an internal face
        // If neighbour < 0, it's a boundary face
        // For parallel: boundary faces with different neighbor ranks become patches
        if (neigh < 0)
        {
            // Boundary face
            VulkanHalo::PatchDesc patch;
            patch.neighborRank = -1; // local boundary
            patch.nFaces = 1;
            patch.faceIndices.push_back(f);
            patch.interiorCellIds.push_back(static_cast<uint32_t>(own));
            patches.push_back(patch);
        }
    }

    return patches;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
