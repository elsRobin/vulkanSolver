/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanPCG — GPU Preconditioned Conjugate Gradient Solver

  Implements the PCG iteration on GPU using:
    - VulkanSpMV    for matrix-vector multiply (A * p)
    - VulkanBLAS    for vector operations (dot, axpy, copy, scale, nrm2)
    - VulkanPreconditioner for diagonal (Jacobi) preconditioning
    - VulkanMPI     for parallel global reductions (gSumProd, gSum)

  Two solve paths:

  1) Single-kernel mode (Phase 2):
     Uses pcg_kernel.comp — entire PCG loop in ONE dispatch.
     All SpMV, BLAS, preconditioner operations are inlined in the shader.
     Only ONE CPU-GPU sync per solve (vs. 3-5 per iteration in Phase 1).
     Requires: pcg_kernel.spv + CSR buffers accessible by the shader.

  2) Multi-dispatch mode (Phase 1 fallback):
     Uses separate VulkanSpMV, VulkanBLAS, VulkanPreconditioner dispatches.
     3-5 CPU-GPU syncs per iteration (dot readbacks + convergence check).
     Used when pcg_kernel.spv is not available or for MPI parallel runs.

  Algorithm (based on standard PCG.C):
    1. w = A * psi
    2. r = b - w
    3. Loop:
       a. w = M^-1 * r          (precondition)
       b. wArA = gSumProd(w, r)    [GPU dot + MPI Allreduce]
       c. if iter==0: p = w
          else:      p = w + beta * p   (beta = wArA / wArAold)
       d. w = A * p            (SpMV)
       e. wApA = gSumProd(w, p)    [GPU dot + MPI Allreduce]
       f. alpha = wArA / wApA
       g. psi += alpha * p
       h. r  -= alpha * w
       i. check convergence

  MPI Support:
    In single-kernel mode, dot products are computed on GPU (local).
    MPI Allreduce is done by the CPU after each batch of iterations.
    In multi-dispatch mode, dot readbacks happen per iteration.

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanPCG_H
#define Foam_VulkanPCG_H

#include "vulkan_solver.hpp"     // VkBuffer class, VulkanComputeContext, VulkanSpMV
#include "vulkan_blas.hpp"
#include "vulkan_preconditioner.hpp"
#include "vulkan_mpi.hpp"         // MPI reduction wrapper
#include <vulkan/vulkan.h>

// CRITICAL: Ensure Foam::VkBuffer is always defined (see vulkanPreconditioner.H for explanation)
namespace Foam {
    typedef VK_BUFFER_CLASS_NAME VkBuffer;
}

#include <cstdint>
#include <cmath>
#include <functional>

namespace Foam
{

// Forward declaration — VulkanSpMV is defined in vulkanSolver.H (Foam namespace).
// This ensures VulkanSpMV is resolvable even if MSVC has trouble with the
// multi-block namespace structure from vulkanStandalone.H / vulkanSolver.H.
class VulkanSpMV;

/*---------------------------------------------------------------------------*\
                      Class VulkanPCG Declaration
\*---------------------------------------------------------------------------*/

class VulkanPCG
{
public:

    // Preconditioner type
    enum PrecondType
    {
        PRECOND_DIAG       = 0,  // Diagonal (Jacobi): fast, low accuracy
        PRECOND_BLOCK_DIAG = 1,  // Block-diagonal LU: better convergence
        PRECOND_ILU        = 2,  // Multi-color ILU(0): best accuracy (Phase 4 Route B)
    };

    // Solver configuration
    struct Config
    {
        uint32_t    maxIterations;   // Maximum PCG iterations (default: 1000)
        float       tolerance;       // Convergence tolerance (default: 1e-7)
        float       relTolerance;    // Relative tolerance (default: 0.0)
        uint32_t    minIterations;   // Minimum iterations before convergence (default: 0)
        float       diagMin;         // Diagonal preconditioner threshold (default: 1e-12)
        bool        verbose;         // Print iteration log (default: false)
        bool        useSingleKernel; // Use pcg_kernel.comp single-dispatch mode (default: false)
        PrecondType precondType;     // Preconditioner to use (default: PRECOND_DIAG)
        uint32_t    blockSize;       // Block size for PRECOND_BLOCK_DIAG (default: 64)
    };

    // Solver result
    struct Result
    {
        bool     converged;       // Did the solver converge?
        uint32_t iterations;      // Number of iterations performed
        float    initialResidual; // ||r0|| / normFactor
        float    finalResidual;   // ||rk|| / normFactor
        float    residualRatio;   // finalResidual / initialResidual
    };

    // ================================================================
    //  MPI Callback Types
    // ================================================================

    // Scalar-only gSumProd callback (lightweight mode).
    typedef float (*GSumProdScalarCallback)(float localValue, int comm);

private:

    // Vulkan context reference (NOT owned)
    const VulkanComputeContext& ctx_;

    // Sub-components (NOT owned, references to external objects)
    VulkanSpMV&           spmv_;
    VulkanBLAS&           blas_;
    VulkanPreconditioner& precond_;

    // Configuration
    Config config_;

    // Problem dimensions
    uint32_t nCells_;

    // GPU buffers (device-local, owned by VulkanPCG via VkBuffer RAII)
    VkBuffer bufPsi_;      // Solution vector psi (readwrite)
    VkBuffer bufSource_;   // RHS vector b (readonly after upload)
    VkBuffer bufDiag_;     // Diagonal of A (readonly, for preconditioner)
    VkBuffer bufP_;        // Search direction p
    VkBuffer bufW_;        // Preconditioned residual / SpMV output
    VkBuffer bufR_;        // Residual r

    // Staging buffer (host-visible, reusable for all uploads/downloads)
    VkBuffer stageBuf_;

    bool initialized_;

    // --- MPI state ---
    int mpiComm_;
    GSumProdScalarCallback gSumProdScalarCb_;

    // --- Halo synchronization (P2) ---
    class VulkanHalo;  // Forward declaration
    VulkanHalo* halo_;  // NOT owned, external reference (set via setHalo())

    // ================================================================
    //  Single-Kernel Mode State
    // ================================================================

    // Pipeline for pcg_kernel.comp
    VkShaderModule    pcgModule_;
    VkPipeline        pcgPipeline_;
    VkPipelineLayout  pcgLayout_;
    VkDescriptorSetLayout pcgDsl_;
    VkDescriptorPool     pcgDescPool_;
    VkDescriptorSet      pcgDescSet_;

    // CSR buffers for single-kernel mode (raw GPU buffers)
    VkBuffer bufCsrRowPtr_;  // rowPtr (nCells+1 ints)
    VkBuffer bufCsrColIdx_;  // colIdx (nNonZeros ints)
    VkBuffer bufCsrValues_;  // values (nNonZeros floats)

    // Reduction buffers (shared across workgroups)
    VkBuffer bufDotPartial_; // partial sums (nWg floats)
    VkBuffer bufDotResult_;  // final dot result (1 float, host-visible)
    VkBuffer bufAtomicCtr_;  // atomic counter (1 uint)

    // Output info buffer (host-visible)
    VkBuffer bufInfo_;       // {iterations, converged, resid, ratio}

    bool singleKernelReady_; // is pcg_kernel pipeline initialized?

    // Number of workgroups for dispatch
    uint32_t pcgNWorkgroups_;

    // --- Internal helpers ---

    bool createDeviceBuffer(VkBuffer& buf, VkDeviceSize size);
    bool ensureStagingSize(VkDeviceSize requiredSize);
    bool uploadToBuffer(VkBuffer& devBuf, const float* data, uint32_t n);
    bool downloadFromBuffer(VkBuffer& devBuf, float* data, uint32_t n);
    float computeNormFactor(const float* source, uint32_t n) const;
    float globalDotProduct(float localDot) const;

    // --- Single-kernel helpers ---
    bool initSingleKernel();
    void destroySingleKernel();
    bool uploadCSRData
    (
        const int*   rowPtr,
        const int*   colIdx,
        const float* values,
        uint32_t     nCells,
        uint32_t     nNonZeros
    );
    Result solveSingleKernel(float* psi, const float* source, const float* diag, uint32_t nCells);

public:

    // Constructor / Destructor
    VulkanPCG
    (
        const VulkanComputeContext& ctx,
        VulkanSpMV& spmv,
        VulkanBLAS& blas,
        VulkanPreconditioner& precond,
        const Config& cfg = Config{1000, 1e-7f, 0.0f, 0, 1e-12f, false, false,
                                    PRECOND_DIAG, 64}
    );

    ~VulkanPCG();

    // No copy
    VulkanPCG(const VulkanPCG&) = delete;
    VulkanPCG& operator=(const VulkanPCG&) = delete;

    // Initialize solver (allocate GPU buffers for nCells)
    bool initialize(uint32_t nCells);

    // Initialize CSR matrix data for single-kernel mode.
    // Call this after initialize() and before solveSingleKernel().
    // rowPtr: size nCells+1, colIdx: size nNonZeros, values: size nNonZeros.
    bool initializeCSR
    (
        const int*   rowPtr,
        const int*   colIdx,
        const float* values,
        uint32_t     nCells,
        uint32_t     nNonZeros
    );

    // Cleanup
    void destroy();

    bool isValid() const { return initialized_; }

    // ================================================================
    //  MPI Configuration
    // ================================================================

    void setMPIComm(int comm) { mpiComm_ = comm; }
    int  getMPIComm() const { return mpiComm_; }
    void setGSumProdScalarCallback(GSumProdScalarCallback cb);
    void setHalo(void* halo) { halo_ = static_cast<class VulkanHalo*>(halo); }
    bool isParallel() const;

    // ================================================================
    //  Solve
    // ================================================================

    // Solve A * x = b on GPU
    // Automatically selects single-kernel or multi-dispatch mode
    // based on config_.useSingleKernel and availability.
    Result solve
    (
        float*       psi,
        const float* source,
        const float* diag,
        uint32_t     nCells
    );

    // Diagnostics
    void printInfo() const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
