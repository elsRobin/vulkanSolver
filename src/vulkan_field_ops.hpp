/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanFieldOps — GPU Field Operations

  Provides elementwise and face-colored GPU compute kernels for CFD
  field operations: rAU, interpolate, grad, and U update.

  Dependencies:
    - VulkanComputeContext (from vulkanSolver.H)
    - VulkanMeshTopology (from vulkanMeshTopology.H)
    - SPIR-V binaries: fieldops_*.spv

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanFieldOps_H
#define Foam_VulkanFieldOps_H

#include "vulkan_mesh_topology.hpp"
#include <vulkan/vulkan.h>
#include <cstdint>

namespace Foam
{

// Forward declaration
class VulkanComputeContext;
class VulkanMeshTopology;

/*---------------------------------------------------------------------------*\
                      Class VulkanFieldOps Declaration
\*---------------------------------------------------------------------------*/

class VulkanFieldOps
{
public:

    // Enum for kernel identification
    enum Kernel
    {
        COMPUTE_RAU = 0,       // rAU[i] = 1.0 / A[i]
        INTERPOLATE,            // phi_face[f] = w*phi_own + (1-w)*phi_nei
        GRAD_SCATTER,          // grad += Sf*phi_f  (face coloring, scalar)
        GRAD_DIVIDE,           // grad /= V (scalar)
        UPDATE_U,              // U = HbyA - rAU*gradP (scalar)
        INTERPOLATE_VEC3,      // vec3 face interpolation
        GRAD_SCATTER_VEC3,     // grad += Sf_vec3*phiFace_vec3  (outer product → tensor)
        GRAD_DIVIDE_TENSOR,    // tensor /= V (9 components per cell)
        UPDATE_U_VEC3,         // vec3 velocity update
        N_KERNELS
    };

    struct Config
    {
        uint32_t localSizeX;   // Workgroup size (default 256)
        bool     verbose;
    };

private:

    // Vulkan context reference (NOT owned)
    const VulkanComputeContext& ctx_;

    // Mesh topology reference (NOT owned)
    const VulkanMeshTopology& meshTopo_;

    Config config_;

    // SPIR-V shader modules
    VkShaderModule modules_[N_KERNELS];

    // Pipelines and pipeline layouts (one per kernel)
    VkPipeline       pipelines_[N_KERNELS];
    VkPipelineLayout layouts_[N_KERNELS];

    // Descriptor set layouts (grouped by binding signature)
    VkDescriptorSetLayout dslElem2_;     // 2-buffer: rau, grad_divide
    VkDescriptorSetLayout dslElem5_;     // 5-buffer: interpolate
    VkDescriptorSetLayout dslFace_;      // 7-binding: grad_scatter
    VkDescriptorSetLayout dslUpdateU_;   // 4-buffer: update_u

    // Descriptor pool
    VkDescriptorPool descPool_;

    bool initialized_;

    // --- Internal helpers ---

    bool loadModule(Kernel kid, const char* spvPath);
    bool createPipeline(Kernel kid, VkDescriptorSetLayout dsl, uint32_t pushSize);

    bool allocateDescriptorSets
    (
        VkDescriptorSetLayout dsl,
        uint32_t nSets,
        VkDescriptorSet* outSets
    );

    // Write N buffer descriptors
    void writeDescriptors
    (
        VkDescriptorSet ds,
        uint32_t nBindings,
        const VkBuffer_T* const* bufs,
        const VkDeviceSize* offsets,
        const VkDeviceSize* ranges,
        const VkDescriptorType* types
    );

    // Dispatch face-coloring kernel over all color groups
    // Returns true on success
    bool dispatchFaceColored
    (
        Kernel kid,
        VkBuffer faceDataBuf,     // binding 0: Sf or values
        VkBuffer phiFaceBuf,      // binding 1: phi face values
        VkBuffer outputBuf,       // binding 2: grad/HbyA output
        VkBuffer uboBuf,          // binding 6: uniform {nFacesThisColor, pad}
        uint32_t nCells
    );

public:

    // Constructor / Destructor
    VulkanFieldOps
    (
        const VulkanComputeContext& ctx,
        const VulkanMeshTopology& meshTopo,
        const Config& cfg = Config{256, false}
    );

    ~VulkanFieldOps();

    // No copy
    VulkanFieldOps(const VulkanFieldOps&) = delete;
    VulkanFieldOps& operator=(const VulkanFieldOps&) = delete;

    // Initialize all kernels
    bool init();

    // Cleanup
    void destroy();

    bool isValid() const { return initialized_; }

    // ================================================================
    //  Field Operations (blocking API)
    // ================================================================

    // rAU[i] = 1.0 / max(|A[i]|, eps)
    bool computeRAU
    (
        VkBuffer bufADiag,
        VkBuffer bufRAU,
        uint32_t nCells,
        float eps = 1e-12f
    );

    // phi_face[f] = w[f] * phi[owner[f]] + (1-w[f]) * phi[neighbour[f]]
    bool interpolate
    (
        VkBuffer bufPhiCell,
        VkBuffer bufPhiFace,
        uint32_t nFaces,
        uint32_t nInternalFaces
    );

    // Gauss gradient: scatter + divide by volume
    // grad[cell] = (1/V) * sum_f(Sf[f] * phiFace[f])  per face
    bool computeGrad
    (
        VkBuffer bufPhiFace,
        VkBuffer bufGrad,
        uint32_t nCells
    );

    // U[i] = HbyA[i] - rAU[i] * gradP[i]
    bool updateU
    (
        VkBuffer bufHbyA,
        VkBuffer bufRAU,
        VkBuffer bufGradP,
        VkBuffer bufU,
        uint32_t nCells
    );

    // ================================================================
    //  Vector Field Operations (vec3 per cell/face)
    // ================================================================

    // phiFace_vec3[f] = w[f]*phiCell[owner[f]] + (1-w[f])*phiCell[neighbour[f]]
    bool interpolateVec3
    (
        VkBuffer bufPhiCell,      // float[], nCells*3
        VkBuffer bufPhiFace,      // float[], nFaces*3
        uint32_t nFaces,
        uint32_t nInternalFaces
    );

    // Gauss gradient for vector field: scatter (outer product) + divide by volume
    // grad[cell] = (1/V) * sum_f(outerProduct(SfVec[f], phiFaceVec3[f]))
    // Result: tensor per cell (9 floats/cell, row-major xx,xy,xz,...,zz)
    bool computeGradVec3
    (
        VkBuffer bufPhiFace,      // float[], nFaces*3
        VkBuffer bufGrad,         // float[], nCells*9 (output)
        uint32_t nCells
    );

    // U_vec3[i] = HbyA_vec3[i] - rAU_scalar[i] * gradP_vec3[i]
    bool updateUVec3
    (
        VkBuffer bufHbyA,         // float[], nCells*3
        VkBuffer bufRAU,          // float[], nCells (scalar!)
        VkBuffer bufGradP,        // float[], nCells*3
        VkBuffer bufU,            // float[], nCells*3
        uint32_t nCells
    );

    // ================================================================
    //  Into Variants — Record Into External Command Buffer
    // ================================================================

    bool computeRAUInto
    (
        VkCommandBuffer cmd,
        VkBuffer bufADiag,
        VkBuffer bufRAU,
        uint32_t nCells,
        float eps,
        VkDescriptorSet ds
    );

    bool interpolateInto
    (
        VkCommandBuffer cmd,
        VkBuffer bufPhiCell,
        VkBuffer bufPhiFace,
        uint32_t nFaces,
        uint32_t nInternalFaces,
        VkDescriptorSet ds
    );

    bool computeGradScatterInto
    (
        VkCommandBuffer cmd,
        VkBuffer bufPhiFace,
        VkBuffer bufGrad,
        uint32_t nCells,
        VkDescriptorSet ds,
        VkBuffer uboBuf
    );

    bool computeGradDivideInto
    (
        VkCommandBuffer cmd,
        VkBuffer bufGrad,
        VkBuffer bufV,
        uint32_t nCells,
        VkDescriptorSet ds
    );

    bool updateUInto
    (
        VkCommandBuffer cmd,
        VkBuffer bufHbyA,
        VkBuffer bufRAU,
        VkBuffer bufGradP,
        VkBuffer bufU,
        uint32_t nCells,
        VkDescriptorSet ds
    );

    // ================================================================
    //  Descriptor Set Allocation Helpers
    // ================================================================

    bool allocElem2DS(VkDescriptorSet* ds);
    bool allocElem5DS(VkDescriptorSet* ds);
    bool allocFaceDS(VkDescriptorSet* ds);
    bool allocUpdateUDS(VkDescriptorSet* ds);

    void freeDS(VkDescriptorSet ds);

    // Layout accessors
    VkDescriptorSetLayout elem2Layout() const { return dslElem2_; }
    VkDescriptorSetLayout elem5Layout() const { return dslElem5_; }
    VkDescriptorSetLayout faceLayout()  const { return dslFace_; }
    VkDescriptorSetLayout updateULayout() const { return dslUpdateU_; }

    VkPipeline       pipeline(Kernel k) const { return pipelines_[k]; }
    VkPipelineLayout layout(Kernel k)    const { return layouts_[k]; }
    uint32_t workgroupSize()            const { return config_.localSizeX; }

    void printInfo() const;

private:

    // Allocate a small uniform buffer (int32[2]) for UBO bindings
    bool createUBO(VkBuffer& uboBuf, VkDeviceMemory& uboMem, void*& mappedPtr);
    void destroyUBO(VkBuffer& uboBuf, VkDeviceMemory& uboMem);

    // Update UBO with nFacesThisColor value (writes to host-mapped memory)
    void writeUBO(void* mappedPtr, int32_t nFacesThisColor);
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
