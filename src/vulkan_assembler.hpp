/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  vulkanAssembler.H — Phase 5: GPU Matrix Assembly (Two-Pass Method)

  Implements GPU-accelerated matrix assembly for finite-volume discretizations.
  Avoids atomic write conflicts via two-pass algorithm:

  Pass 1 (per-face): Each workgroup thread processes one face, writes to
    upper[], lower[], faceCoeff[] — no conflicts (unique indices per face).

  Pass 2 (per-cell, multi-color): Cells are colored so no two adjacent cells
    share the same color. Each color is dispatched separately. Within a color,
    cells are independent — no atomic operations needed.

  Barrier sequence:
    dispatch assemble_face.comp (Pass 1)
    ── SHADER_WRITE → SHADER_READ ──
    dispatch assemble_cell.comp (Pass 2, per color group)
    ── SHADER_WRITE → SHADER_READ ── (ready for PCG SpMV)

  Design goals:
    1. Zero atomic operations in both passes
    2. Deterministic results (same input → same output)
    3. Reuses VulkanMeshTopology::colorGroups_ for cell coloring
    4. Minimal CPU-side data movement (only gamma per-face upload)

  Dependencies:
    - VulkanComputeContext (from vulkanSolver.H)
    - SPIR-V binaries: assemble_face.spv, assemble_cell.spv
    - External: VulkanMeshTopology::colorGroups_ (for Pass 2 dispatch)

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanAssembler_H
#define Foam_VulkanAssembler_H

#include "vulkan_solver.hpp"
#include <vulkan/vulkan.h>
#include <cstdint>

namespace Foam
{

// Forward declaration
class VulkanComputeContext;

/*---------------------------------------------------------------------------*\
                Class VulkanAssembler Declaration
\*---------------------------------------------------------------------------*/

class VulkanAssembler
{
public:

    // Result of assemble(): GPU buffers ready for PCG solver
    struct Result
    {
        VkBuffer bufDiag;       // float[nCells], cell diagonal entries
        VkBuffer bufUpper;      // float[nInternalFaces], upper coefficients
        VkBuffer bufLower;     // float[nInternalFaces], lower coefficients
        VkBuffer bufFaceCoeff; // float[nInternalFaces], intermediate (Pass1 output)
    };

private:

    // Vulkan context reference (NOT owned)
    const VulkanComputeContext& ctx_;

    // SPIR-V shader modules
    VkShaderModule faceModule_;
    VkShaderModule cellModule_;

    // Pass 1 (face) pipeline
    VkPipeline facePipeline_;
    VkPipelineLayout faceLayout_;
    VkDescriptorSetLayout faceDsl_;
    VkDescriptorPool facePool_;

    // Pass 2 (cell) pipeline
    VkPipeline cellPipeline_;
    VkPipelineLayout cellLayout_;
    VkDescriptorSetLayout cellDsl_;
    VkDescriptorPool cellPool_;

    // Per-solve buffers (owned by this class, allocated on each assemble() call)
    VkBuffer bufGamma_;        // input: face diffusion coefficients
    VkBuffer bufFaceCoeff_;    // intermediate: faceCoeff from Pass 1
    VkBuffer bufDiag_;         // output: cell diagonal
    VkBuffer bufUpper_;        // output: upper coefficients
    VkBuffer bufLower_;        // output: lower coefficients
    VkBuffer bufRowPtr_;       // CSR row pointers (from CSR matrix data)
    VkBuffer bufFaces_;        // CSR column indices (from CSR matrix data)
    VkBuffer bufCellMap_;      // cellMap: colorPos → actual cell index [nCells]

    VkDeviceMemory memGamma_;
    VkDeviceMemory memFaceCoeff_;
    VkDeviceMemory memDiag_;
    VkDeviceMemory memUpper_;
    VkDeviceMemory memLower_;
    VkDeviceMemory memRowPtr_;
    VkDeviceMemory memFaces_;
    VkDeviceMemory memCellMap_;

    // Staging buffers (host-visible, for data upload)
    VkBuffer stageGamma_;
    VkDeviceMemory memStageGamma_;

    bool initialized_;
    uint32_t workgroupSize_;

    // Cached dimensions from last assemble() call
    uint32_t cachedNInternalFaces_;
    uint32_t cachedNCells_;

    // --- Internal helpers ---

    bool loadShaderModule(const char* spvPath, VkShaderModule& outModule);
    bool createFacePipeline();
    bool createCellPipeline();
    bool allocateBuffers(uint32_t nInternalFaces, uint32_t nCells);
    void freeBuffers();

    bool uploadFaceData
    (
        const float* gamma,
        uint32_t nInternalFaces
    );

    bool dispatchFacePass(uint32_t nInternalFaces);
    bool dispatchCellPass
    (
        const int32_t* rowPtr,
        const int32_t* faces,
        uint32_t nCells,
        uint32_t nColors,
        const List<List<label>>& colorGroups
    );

    void writeFaceDescriptors(VkDescriptorSet ds, const VkBuffer& gammaBuf);
    void writeCellDescriptors
    (
        VkDescriptorSet ds,
        const VkBuffer& faceCoeffBuf,
        const VkBuffer& diagBuf,
        const VkBuffer& cellMapBuf,
        const VkBuffer& rowPtrBuf,
        const VkBuffer& facesBuf
    );

public:

    // Constructor / Destructor
    explicit VulkanAssembler(const VulkanComputeContext& ctx);
    ~VulkanAssembler();

    // No copy
    VulkanAssembler(const VulkanAssembler&) = delete;
    VulkanAssembler& operator=(const VulkanAssembler&) = delete;

    // Initialize shader modules and pipelines
    bool init();

    // Cleanup
    void destroy();

    bool isValid() const { return initialized_; }

    // ================================================================
    //  Two-Pass GPU Assembly
    // ================================================================

    // Run two-pass assembly:
    //   Pass 1: gamma[] per face → upper[], lower[], faceCoeff[]
    //   Pass 2: faceCoeff[] per color group → diag[]
    //
    // Inputs:
    //   gamma:     diffusion coefficient per face [nInternalFaces]
    //   owner:     owner cell index per face [nInternalFaces]
    //   rowPtr:    CSR row pointers [nCells + 1]
    //   faces:     CSR column indices [nNonZeros]
    //   colorGroups: cell coloring from FaceColoring::color() [nColors]
    //
    // Outputs (in Result):
    //   bufDiag:   accumulated diagonal per cell [nCells]
    //   bufUpper:  upper coefficients [nInternalFaces]
    //   bufLower:  lower coefficients [nInternalFaces]
    //   bufFaceCoeff: intermediate face coefficients [nInternalFaces]
    //
    // Returns Result with valid VkBuffer handles.
    // Caller takes ownership of buffers and must NOT call assemble() again
    // until downloadResult() or downloadDiagOnly() is called.
    // Note: owner[] parameter is kept for API compatibility but is dead data
    //       (not read by any shader — Pass 1 uses gamma[] for binding 0).
    Result assemble
    (
        const float* gamma,
        const int32_t* /*owner*/,
        const int32_t* rowPtr,
        const int32_t* faces,
        uint32_t nInternalFaces,
        uint32_t nCells,
        uint32_t nNonZeros,
        uint32_t nColors,
        const List<List<label>>& colorGroups
    );

    // Download assembled matrix data to host memory
    // Must be called after assemble() and before the next assemble() call.
    bool downloadResult(float* diag, float* upper, float* lower, uint32_t nCells, uint32_t nInternalFaces) const;

    // Download only diagonal (cheaper for PCG which needs diag for preconditioner)
    bool downloadDiagOnly(float* diag, uint32_t nCells) const;

    // Diagnostics
    void printInfo() const;
};


/*---------------------------------------------------------------------------*\
                    CPU Helper: Compute Gamma from mesh
\*---------------------------------------------------------------------------*/

// Utility: compute face diffusion coefficients from input mesh and gamma field.
// This is the CPU-side lightweight computation that remains on CPU.
// It runs in O(nFaces) and produces gamma[] for assemble().
inline void computeGammaCPU
(
    const scalarField& gammaField,    // gamma value per face (from fvSchemes)
    const labelList& owner,           // owner cell per face [nInternalFaces]
    float* gammaOut                    // output: gamma per face [nInternalFaces]
)
{
    const label nInternalFaces = owner.size();
    const scalar* gammaPtr = gammaField.cbegin();
    const label* ownerPtr = owner.cbegin();

    for (label face = 0; face < nInternalFaces; face++)
    {
        // In standard FV laplacian: gamma_f = linearInterpolate(gamma) at face
        // For simple uniform gamma: gammaOut[face] = gammaField[face]
        // More complex: face interpolation of cell-centered gamma values
        gammaOut[face] = static_cast<float>(gammaPtr[face]);
    }
}


/*---------------------------------------------------------------------------*\
                    CPU Helper: CPU Reference Assembly
\*---------------------------------------------------------------------------*/

// CPU reference implementation of two-pass assembly (for validation)
struct CpuAssembler
{
    // Run CPU two-pass assembly
    // Note: marked inline to avoid ODR violations when header is included by multiple TU
    inline static void assemble
    (
        const float* gamma,
        const int32_t* owner,
        const int32_t* rowPtr,
        const int32_t* faces,
        uint32_t nInternalFaces,
        uint32_t nCells,
        uint32_t nNonZeros,
        float* diagOut,
        float* upperOut,
        float* lowerOut
    )
    {
        // Pass 1: Compute upper/lower/faceCoeff per face
        for (uint32_t f = 0; f < nInternalFaces; f++)
        {
            float g = gamma[f];
            upperOut[f] = -g;
            lowerOut[f] = -g;
        }

        // Pass 2: Accumulate diag per cell via CSR format
        for (uint32_t i = 0; i < nCells; i++)
            diagOut[i] = 0.0f;

        for (uint32_t i = 0; i < nCells; i++)
        {
            float sumDiag = 0.0f;
            for (int32_t p = rowPtr[i]; p < rowPtr[i + 1]; p++)
            {
                int32_t faceIdx = faces[p];
                if (faceIdx >= 0 && faceIdx < (int32_t)nInternalFaces)
                    sumDiag += gamma[faceIdx];
            }
            diagOut[i] = sumDiag;
        }
    }
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
