/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanPBiCG — GPU Preconditioned BiCGStab Solver (for non-symmetric systems)

  Implements the BiCGStab iteration on GPU using:
    - VulkanSpMV    for matrix-vector multiply (A * p_hat, A * s_hat)
    - VulkanBLAS    for vector operations (dot, axpy, copy, scale)
    - VulkanPreconditioner for diagonal (Jacobi) preconditioning
    - VulkanMPI     for parallel global reductions (gSumProd, gSum)

  Two solve paths:

  1) Single-kernel mode (Phase 2):
     Uses pbicg_kernel.comp — entire BiCGStab loop in ONE dispatch.
     All SpMV, BLAS, preconditioner operations are inlined in the shader.
     Only ONE CPU-GPU sync per solve.
     Requires: pbicg_kernel.spv + CSR buffers accessible by the shader.

  2) Multi-dispatch mode (Phase 1 fallback):
     Uses separate VulkanSpMV, VulkanBLAS, VulkanPreconditioner dispatches.
     Multiple CPU-GPU syncs per iteration (dot readbacks + convergence check).
     Used when pbicg_kernel.spv is not available or for MPI parallel runs.

  Algorithm (BiCGStab — based on standard PBiCG.C):
    1. r = b - A*x
    2. r_tilde = r           (fixed shadow residual)
    3. Loop:
       a. rho_new = <r_tilde, r>
       b. beta = (rho_new/rho)*(alpha/omega)
       c. p = r + beta*(p - omega*v)
       d. p_hat = M^-1 * p
       e. v = A * p_hat
       f. alpha = rho_new / <r_tilde, v>
       g. s = r - alpha*v
       h. s_hat = M^-1 * s
       i. t = A * s_hat
       j. omega = <t, s> / <t, t>
       k. x = x + alpha*p_hat + omega*s_hat
       l. r = s - omega*t
       m. check convergence
       n. rho = rho_new

  MPI Support:
    In single-kernel mode, dot products are computed on GPU (local).
    MPI parallel mode forces fallback to multi-dispatch (dot products need
    CPU-side MPI_Allreduce between iterations).

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanPBiCG_H
#define Foam_VulkanPBiCG_H

#include "vulkan_solver.hpp"     // VkBuffer class, VulkanComputeContext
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

/*---------------------------------------------------------------------------*\
                      Class VulkanPBiCG Declaration
\*---------------------------------------------------------------------------*/

class VulkanPBiCG
{
public:

    // Preconditioner type (mirrors VulkanPCG::PrecondType)
    enum PrecondType
    {
        PRECOND_DIAG       = 0,
        PRECOND_BLOCK_DIAG = 1,
        PRECOND_ILU        = 2,  // Multi-color ILU(0) — Phase 4 Route B
    };

    // Solver configuration
    struct Config
    {
        uint32_t    maxIterations;   // Maximum BiCGStab iterations (default: 1000)
        float       tolerance;       // Convergence tolerance (default: 1e-7)
        float       relTolerance;    // Relative tolerance (default: 0.0)
        uint32_t    minIterations;   // Minimum iterations before convergence (default: 0)
        float       diagMin;         // Diagonal preconditioner threshold (default: 1e-12)
        bool        verbose;         // Print iteration log (default: false)
        bool        useSingleKernel; // Use pbicg_kernel.comp single-dispatch mode (default: false)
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

    // Type 1: Full-field gSumProd callback (native mode).
    typedef float (*GSumProdFieldCallback)
    (
        const float* f1,
        const float* f2,
        uint32_t     n,
        int          comm
    );

    // Type 2: Scalar-only gSumProd callback (lightweight mode).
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

    // GPU buffers (device-local, owned by VulkanPBiCG via VkBuffer RAII)
    VkBuffer bufPsi_;      // Solution vector psi (readwrite)
    VkBuffer bufSource_;   // RHS vector b (readonly after upload)
    VkBuffer bufDiag_;     // Diagonal of A (readonly, for preconditioner)
    VkBuffer bufR_;        // Residual r
    VkBuffer bufRtilde_;   // Shadow residual r_tilde (fixed, set once)
    VkBuffer bufP_;        // Search direction p
    VkBuffer bufV_;        // v = A * p_hat
    VkBuffer bufS_;        // s = r - alpha*v
    VkBuffer bufT_;        // t = A * s_hat

    // Staging buffer (host-visible, reusable for all uploads/downloads)
    VkBuffer stageBuf_;

    bool initialized_;

    // --- MPI state ---
    int mpiComm_;
    GSumProdFieldCallback gSumProdFieldCb_;
    GSumProdScalarCallback gSumProdScalarCb_;

    // --- Halo synchronization (P2) ---

    // ================================================================
    //  Single-Kernel Mode State
    // ================================================================

    // Pipeline for pbicg_kernel.comp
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

    bool singleKernelReady_; // is pbicg_kernel pipeline initialized?

    // Number of workgroups for dispatch
    uint32_t pcgNWorkgroups_;

    // Number of non-zeros in CSR (for buffer sizing)
    uint32_t nNonZeros_;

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
    VulkanPBiCG
    (
        const VulkanComputeContext& ctx,
        VulkanSpMV& spmv,
        VulkanBLAS& blas,
        VulkanPreconditioner& precond,
        const Config& cfg = Config{1000, 1e-7f, 0.0f, 0, 1e-12f, false, false}
    );

    ~VulkanPBiCG();

    // No copy
    VulkanPBiCG(const VulkanPBiCG&) = delete;
    VulkanPBiCG& operator=(const VulkanPBiCG&) = delete;

    // Initialize solver (allocate GPU buffers for nCells)
    bool initialize(uint32_t nCells);

    // Initialize CSR matrix data for single-kernel mode.
    // Call this after initialize() and before solve().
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
    void setGSumProdCallback(GSumProdFieldCallback cb);
    void setGSumProdScalarCallback(GSumProdScalarCallback cb);
    void setHalo(void* halo)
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
