// GpuSolver.H — GPU PBiCGStab Solver (header-only, Vulkan Compute)
//
// Part of VulkanSolver project.
//
// Provides:
//   GpuSolverConfig   — solver parameters (tol, maxIter, shaderDir, verbose)
//   gpuBiCGStab()     — multi-dispatch GPU PBiCGStab with diagonal preconditioner
//
// Architecture: CPU-driven multi-dispatch BiCGStab.
//   Each algorithmic step is a separate vkCmdDispatch + vkCmdPipelineBarrier.
//   This avoids the single-dispatch cross-WG barrier() bug (barrier() in GLSL
//   only synchronizes within one workgroup).
//
// Required shaders (in cfg.shaderDir):
//   pbicg_steps.spv       — 9-binding vector update shader (phases 0-7)
//   pbicg_spmv.spv        — 8-binding CSR SpMV with routing flags
//   pbicg_reduce_dot.spv  — 7-binding dot product pass 1 (modes 0-5)
//   blas_dot_pass2.spv    — 2-binding dot product pass 2 (final reduction)
//
// Usage:
//   #include "vkUtils.H"
//   #include "CsrMatrix.H"
//   #include "GpuSolver.H"
//
//   VkCtx ctx; ctx.init();
//   auto A = buildPoisson1D(256, 1.0f/257.0f);
//   std::vector<float> b(256, 1.0f), x(256, 0.0f);
//
//   GpuSolverConfig cfg;
//   cfg.shaderDir = "shaders/";
//   SolverResult res = gpuBiCGStab(ctx, A, b, x, cfg);
//   res.print("GPU-BiCGStab");
//
// Dependencies: vkUtils.H, CsrMatrix.H, vulkan.h

#ifndef GpuSolver_H
#define GpuSolver_H

#include "vk_utils.hpp"   // VkCtx, GpuBuf, PipelineBundle, createPipeline, writeDescriptorSet
#include "csr_matrix.hpp" // CsrMatrix, SolverResult

#include <string>
#include <cmath>
#include <iostream>
#include <vector>

// ============================================================================
// GpuSolverConfig — solver configuration
// ============================================================================
struct GpuSolverConfig {
    float       tol       = 1e-4f;       ///< Absolute residual tolerance
    uint32_t    maxIter   = 1000;        ///< Maximum BiCGStab iterations
    float       diagMin   = 1e-12f;      ///< Minimum diagonal for preconditioner
    std::string shaderDir = "shaders/";  ///< Path to compiled .spv shaders (trailing slash)
    bool        verbose   = false;       ///< Print per-iteration residuals

    /// Helper: full path to a shader file
    std::string spv(const char* name) const {
        return shaderDir + name;
    }
};

// ============================================================================
// Internal: push-constant layouts (must match shader source)
// ============================================================================
namespace detail {

/// pbicg_steps.comp push constants (32 bytes)
struct StepsPC {
    uint32_t phase;       ///< Algorithm phase (0-7)
    uint32_t initRtilde;  ///< If 1, copy r→r_tilde in phase 0
    uint32_t n;           ///< Number of cells
    uint32_t _pad;
    float    alpha;
    float    omega;
    float    beta;
    float    diagMin;
};

/// pbicg_spmv.comp push constants (20 bytes)
struct SpmvPC {
    uint32_t n;
    uint32_t inputFlag;   ///< 0=p, 1=s
    uint32_t outputFlag;  ///< 0=v, 1=t
    uint32_t precondFlag; ///< 1=apply diagonal preconditioner inline
    float    diagMin;
};

/// pbicg_reduce_dot.comp push constants (8 bytes)
struct ReducePC {
    uint32_t n;
    uint32_t mode; ///< 0=<r̃,r>  1=<r̃,v>  2=<t,s>  3=<t,t>  4=<r̃,s>  5=<r,r>
};

/// blas_dot_pass2.comp push constants (4 bytes)
struct Dot2PC {
    uint32_t nPartial;
};

} // namespace detail

// ============================================================================
// GpuBiCGStabSolver — internal state for one solve
// ============================================================================
// This struct is not for external use; gpuBiCGStab() creates and destroys it.
// Exposed here so advanced users can re-use pre-allocated buffers across calls.
struct GpuBiCGStabSolver {

    // --- Vulkan resources ---
    PipelineBundle pipeSteps;
    PipelineBundle pipeSpmv;
    PipelineBundle pipeReduce;
    PipelineBundle pipeDot2;

    // --- Vector buffers ---
    GpuBuf bufPsi;       ///< Solution vector x
    GpuBuf bufSource;    ///< RHS b
    GpuBuf bufDiag;      ///< Diagonal entries (for preconditioner)
    GpuBuf bufR;         ///< Residual r
    GpuBuf bufRtilde;    ///< Shadow residual r_tilde
    GpuBuf bufP;         ///< Search direction p
    GpuBuf bufV;         ///< A*p_hat
    GpuBuf bufS;         ///< s = r - alpha*v
    GpuBuf bufT;         ///< A*s_hat

    // --- CSR buffers ---
    GpuBuf bufRowPtr;
    GpuBuf bufColIdx;
    GpuBuf bufVals;

    // --- Reduction buffers ---
    GpuBuf bufDotPart;   ///< Per-workgroup partial sums
    GpuBuf bufDotRes;    ///< Final dot product result (1 float)

    uint32_t n       = 0;
    uint32_t nWg     = 0;
    float    diagMin = 1e-12f;

    bool valid() const {
        return pipeSteps.pipe && pipeSpmv.pipe &&
               pipeReduce.pipe && pipeDot2.pipe &&
               bufPsi.buf;
    }

    // -----------------------------------------------------------------------
    // init(): allocate all pipelines and buffers
    // -----------------------------------------------------------------------
    bool init(VkCtx& ctx, const CsrMatrix& A, const GpuSolverConfig& cfg) {
        n       = A.n;
        nWg     = (n + 255) / 256;
        diagMin = cfg.diagMin;

        // --- Load pipelines ---
        pipeSteps  = createPipeline(ctx, cfg.spv("pbicg_steps.spv").c_str(),      9, 32);
        pipeSpmv   = createPipeline(ctx, cfg.spv("pbicg_spmv.spv").c_str(),       8, 20);
        pipeReduce = createPipeline(ctx, cfg.spv("pbicg_reduce_dot.spv").c_str(), 7, 8);
        pipeDot2   = createPipeline(ctx, cfg.spv("blas_dot_pass2.spv").c_str(),   2, 4);

        if (!pipeSteps.pipe || !pipeSpmv.pipe ||
            !pipeReduce.pipe || !pipeDot2.pipe) {
            std::cerr << "[GpuBiCGStabSolver] Pipeline creation failed — check shaderDir: "
                      << cfg.shaderDir << "\n";
            return false;
        }

        // --- Allocate buffers ---
        VkDeviceSize vecSz = (VkDeviceSize)n * sizeof(float);
        auto hostVis = VkMemoryPropertyFlags(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        auto storUse = VkBufferUsageFlags(
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT  |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        bool ok = true;
        ok &= bufPsi.create(ctx,    vecSz, storUse, hostVis);
        ok &= bufSource.create(ctx, vecSz, storUse, hostVis);
        ok &= bufDiag.create(ctx,   vecSz, storUse, hostVis);
        ok &= bufR.create(ctx,      vecSz, storUse, hostVis);
        ok &= bufRtilde.create(ctx, vecSz, storUse, hostVis);
        ok &= bufP.create(ctx,      vecSz, storUse, hostVis);
        ok &= bufV.create(ctx,      vecSz, storUse, hostVis);
        ok &= bufS.create(ctx,      vecSz, storUse, hostVis);
        ok &= bufT.create(ctx,      vecSz, storUse, hostVis);

        ok &= bufRowPtr.create(ctx,
            (VkDeviceSize)(n + 1) * sizeof(int32_t), storUse, hostVis);
        ok &= bufColIdx.create(ctx,
            (VkDeviceSize)A.colIdx.size() * sizeof(int32_t), storUse, hostVis);
        ok &= bufVals.create(ctx,
            (VkDeviceSize)A.values.size() * sizeof(float), storUse, hostVis);

        ok &= bufDotPart.create(ctx,
            (VkDeviceSize)nWg * sizeof(float), storUse, hostVis);
        ok &= bufDotRes.create(ctx, sizeof(float), storUse, hostVis);

        if (!ok) {
            std::cerr << "[GpuBiCGStabSolver] Buffer allocation failed\n";
            return false;
        }

        // --- Write descriptor sets (binding topology) ---
        // pipeSteps: psi(0),source(1),diag(2),r(3),rtilde(4),p(5),v(6),s(7),t(8)
        {
            GpuBuf bufs[9] = {bufPsi, bufSource, bufDiag, bufR, bufRtilde,
                              bufP, bufV, bufS, bufT};
            writeDescriptorSet(ctx.dev, pipeSteps.ds, 9, bufs);
        }
        // pipeSpmv: p(0),s(1),v(2),t(3),rowPtr(4),colIdx(5),csrVals(6),diag(7)
        {
            GpuBuf bufs[8] = {bufP, bufS, bufV, bufT,
                              bufRowPtr, bufColIdx, bufVals, bufDiag};
            writeDescriptorSet(ctx.dev, pipeSpmv.ds, 8, bufs);
        }
        // pipeReduce: r(0),rtilde(1),v(2),s(3),t(4),diag(5),dotPart(6)
        {
            GpuBuf bufs[7] = {bufR, bufRtilde, bufV, bufS, bufT,
                              bufDiag, bufDotPart};
            writeDescriptorSet(ctx.dev, pipeReduce.ds, 7, bufs);
        }
        // pipeDot2: dotPart(0), dotRes(1)
        {
            GpuBuf bufs[2] = {bufDotPart, bufDotRes};
            writeDescriptorSet(ctx.dev, pipeDot2.ds, 2, bufs);
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // uploadData(): copy matrix and initial guess to GPU
    // -----------------------------------------------------------------------
    void uploadData(VkCtx& ctx,
                    const CsrMatrix& A,
                    const std::vector<float>& b,
                    const std::vector<float>& xInit)
    {
        VkDeviceSize vecSz = (VkDeviceSize)n * sizeof(float);
        std::vector<float> zero(n, 0.0f);
        float z = 0.0f;

        bufPsi.upload(ctx, xInit.data(), vecSz);
        bufSource.upload(ctx, b.data(), vecSz);
        bufDiag.upload(ctx, A.diag.data(), vecSz);
        bufR.upload(ctx, zero.data(), vecSz);
        bufRtilde.upload(ctx, zero.data(), vecSz);
        bufP.upload(ctx, zero.data(), vecSz);
        bufV.upload(ctx, zero.data(), vecSz);
        bufS.upload(ctx, zero.data(), vecSz);
        bufT.upload(ctx, zero.data(), vecSz);

        bufRowPtr.upload(ctx, A.rowPtr.data(),
            (VkDeviceSize)(n + 1) * sizeof(int32_t));
        bufColIdx.upload(ctx, A.colIdx.data(),
            (VkDeviceSize)A.colIdx.size() * sizeof(int32_t));
        bufVals.upload(ctx, A.values.data(),
            (VkDeviceSize)A.values.size() * sizeof(float));

        bufDotPart.upload(ctx, zero.data(), (VkDeviceSize)nWg * sizeof(float));
        bufDotRes.upload(ctx, &z, sizeof(float));
    }

    // -----------------------------------------------------------------------
    // downloadSolution(): read x back from GPU
    // -----------------------------------------------------------------------
    void downloadSolution(VkCtx& ctx, std::vector<float>& x) {
        x.resize(n);
        bufPsi.download(ctx, x.data(), (VkDeviceSize)n * sizeof(float));
    }

    // -----------------------------------------------------------------------
    // dispatchSteps(): dispatch pbicg_steps with given phase parameters
    // -----------------------------------------------------------------------
    void dispatchSteps(VkCtx& ctx, uint32_t phase, uint32_t initRtilde,
                       float alpha, float omega, float beta)
    {
        detail::StepsPC pc{phase, initRtilde, n, 0u, alpha, omega, beta, diagMin};
        VkCommandBuffer cb = ctx.allocCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSteps.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeSteps.play, 0, 1, &pipeSteps.ds, 0, nullptr);
        vkCmdPushConstants(cb, pipeSteps.play,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc);
        _barrierShaderShader(cb);
        vkCmdDispatch(cb, nWg, 1, 1);
        _barrierShaderShader(cb);
        ctx.submit(cb);
    }

    // -----------------------------------------------------------------------
    // dispatchSpmv(): dispatch pbicg_spmv with routing flags
    // -----------------------------------------------------------------------
    void dispatchSpmv(VkCtx& ctx, uint32_t inputFlag,
                      uint32_t outputFlag, uint32_t precondFlag = 0)
    {
        detail::SpmvPC pc{n, inputFlag, outputFlag, precondFlag, diagMin};
        VkCommandBuffer cb = ctx.allocCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSpmv.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeSpmv.play, 0, 1, &pipeSpmv.ds, 0, nullptr);
        vkCmdPushConstants(cb, pipeSpmv.play,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, &pc);
        _barrierShaderShader(cb);
        vkCmdDispatch(cb, nWg, 1, 1);
        _barrierShaderShader(cb);
        ctx.submit(cb);
    }

    // -----------------------------------------------------------------------
    // doDot(): compute dot product or sum-of-squares; returns scalar result.
    //
    // mode: 0=<r_tilde,r>  1=<r_tilde,v>  2=<t,s>  3=<t,t>
    //       4=<r_tilde,s>  5=||r||^2
    // -----------------------------------------------------------------------
    float doDot(VkCtx& ctx, uint32_t mode)
    {
        // Pass 1: partial sums (nWg workgroups → bufDotPart)
        {
            detail::ReducePC pc{n, mode};
            VkCommandBuffer cb = ctx.allocCmd();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeReduce.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeReduce.play, 0, 1, &pipeReduce.ds, 0, nullptr);
            vkCmdPushConstants(cb, pipeReduce.play,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &pc);
            // host/shader writes → shader reads
            {
                VkMemoryBarrier mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT  | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            vkCmdDispatch(cb, nWg, 1, 1);
            _barrierShaderShader(cb);
            ctx.submit(cb);
        }
        // Pass 2: final reduction → bufDotRes (1 float)
        {
            detail::Dot2PC pc{nWg};
            VkCommandBuffer cb = ctx.allocCmd();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDot2.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeDot2.play, 0, 1, &pipeDot2.ds, 0, nullptr);
            vkCmdPushConstants(cb, pipeDot2.play,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pc);
            _barrierShaderShader(cb);
            vkCmdDispatch(cb, 1, 1, 1);
            // shader write → host read
            {
                VkMemoryBarrier mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            ctx.submit(cb);
        }
        float result = 0.0f;
        bufDotRes.download(ctx, &result, sizeof(float));
        return result;
    }

    // -----------------------------------------------------------------------
    // destroy(): free all GPU resources
    // -----------------------------------------------------------------------
    void destroy(VkCtx& ctx) {
        bufPsi.destroy(ctx);     bufSource.destroy(ctx);  bufDiag.destroy(ctx);
        bufR.destroy(ctx);       bufRtilde.destroy(ctx);  bufP.destroy(ctx);
        bufV.destroy(ctx);       bufS.destroy(ctx);       bufT.destroy(ctx);
        bufRowPtr.destroy(ctx);  bufColIdx.destroy(ctx);  bufVals.destroy(ctx);
        bufDotPart.destroy(ctx); bufDotRes.destroy(ctx);

        pipeSteps.destroy(ctx.dev);
        pipeSpmv.destroy(ctx.dev);
        pipeReduce.destroy(ctx.dev);
        pipeDot2.destroy(ctx.dev);
        n = 0; nWg = 0;
    }

private:
    /// Record shader->shader memory barrier into an open (begun) command buffer.
    static void _barrierShaderShader(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
};

// ============================================================================
// gpuBiCGStab() — top-level GPU PBiCGStab solve
// ============================================================================
//
// Solves A*x = b using preconditioned BiCGStab on the GPU.
// Uses diagonal (Jacobi) preconditioner from A.diag[].
//
// On entry:  x holds the initial guess (typically all zeros).
// On return: x holds the converged solution (if SolverResult.converged == true).
//
// All GPU resources are allocated internally and freed before return.
//
// \param ctx   Initialized Vulkan context (from VkCtx::init())
// \param A     CSR matrix (must have .diag populated)
// \param b     RHS vector (size A.n)
// \param x     Initial guess on entry; solution on return (size A.n)
// \param cfg   Solver configuration (default: tol=1e-4, maxIter=1000)
// \return      SolverResult {converged, iterations, finalResid}
//
inline SolverResult gpuBiCGStab(VkCtx& ctx,
                                 const CsrMatrix& A,
                                 const std::vector<float>& b,
                                 std::vector<float>& x,
                                 const GpuSolverConfig& cfg = GpuSolverConfig{})
{
    SolverResult result;

    // ---- Setup ----
    GpuBiCGStabSolver slv;
    if (!slv.init(ctx, A, cfg)) {
        std::cerr << "[gpuBiCGStab] Initialization failed\n";
        return result;
    }
    slv.uploadData(ctx, A, b, x);

    const uint32_t N   = slv.n;

    // ---- Initialization: r = b - A*x, r_tilde = r ----
    // Phase 6: copy psi → p (to feed into SpMV as initial A*x)
    slv.dispatchSteps(ctx, 6, 0, 0.0f, 0.0f, 0.0f);
    // SpMV: v = A*p (= A*x_init)
    slv.dispatchSpmv(ctx, 0, 0);
    // Phase 0: r = source - v, r_tilde = r (initRtilde=1)
    slv.dispatchSteps(ctx, 0, 1, 0.0f, 0.0f, 0.0f);

    // ---- Initial residual ----
    float initResid = std::sqrt(slv.doDot(ctx, 5));  // mode 5 = ||r||^2

    if (cfg.verbose) {
        std::cout << "[gpuBiCGStab] N=" << N
                  << " nWg=" << slv.nWg
                  << " initResid=" << initResid << "\n";
    }

    if (initResid < cfg.tol) {
        result.converged  = true;
        result.iterations = 0;
        result.finalResid = initResid;
        slv.downloadSolution(ctx, x);
        slv.destroy(ctx);
        return result;
    }

    // ---- BiCGStab iteration ----
    float    rho      = 1.0f;
    float    alpha    = 1.0f;
    float    omega    = 1.0f;
    uint32_t iter     = 0;
    bool     converged = false;

    for (uint32_t it = 0; it < cfg.maxIter; it++) {
        iter = it + 1;

        // (a) rho_new = <r_tilde, r>
        float rhoNew = slv.doDot(ctx, 0);
        if (std::isnan(rhoNew) || std::isinf(rhoNew)) {
            std::cerr << "[gpuBiCGStab] NaN/Inf in rhoNew at iter " << iter << "\n";
            break;
        }

        // (b) beta = (rhoNew/rho) * (alpha/omega)
        float beta = (rhoNew / rho) * (alpha / omega);

        // (c) p = r + beta*(p - omega*v)  [phase=1]
        slv.dispatchSteps(ctx, 1, 0, 0.0f, omega, beta);

        // (d) p /= diag  (diagonal preconditioner in-place)  [phase=2]
        slv.dispatchSteps(ctx, 2, 0, 0.0f, 0.0f, 0.0f);

        // (e) v = A*p_hat  [input=p(0), output=v(0)]
        slv.dispatchSpmv(ctx, 0, 0);

        // (f) alpha = rhoNew / <r_tilde, v>
        float denomAlpha = slv.doDot(ctx, 1);
        if (std::abs(denomAlpha) < 1e-15f) {
            std::cerr << "[gpuBiCGStab] Breakdown: |<r_tilde,v>|="
                      << denomAlpha << " at iter " << iter << "\n";
            break;
        }
        alpha = rhoNew / denomAlpha;

        // (g) s = r - alpha*v  [phase=3]
        slv.dispatchSteps(ctx, 3, 0, alpha, 0.0f, 0.0f);

        // (h) t = A*(s/diag)  (inline diagonal precond on s, output→t)
        //        input=s(1), output=t(1), precondFlag=1
        slv.dispatchSpmv(ctx, 1, 1, 1);

        // (i) omega = <t, s> / <t, t>
        float numOmega   = slv.doDot(ctx, 2);  // <t, s>
        float denomOmega = slv.doDot(ctx, 3);  // <t, t>
        if (std::abs(denomOmega) < 1e-15f) {
            std::cerr << "[gpuBiCGStab] Breakdown: |<t,t>|="
                      << denomOmega << " at iter " << iter << "\n";
            break;
        }
        omega = numOmega / denomOmega;

        // (j) psi += alpha*p_hat + omega*s_hat;  r = s - omega*t  [phase=5]
        slv.dispatchSteps(ctx, 5, 0, alpha, omega, 0.0f);

        // (k) Restore p from in-place preconditioner: p *= diag  [phase=7]
        slv.dispatchSteps(ctx, 7, 0, 0.0f, 0.0f, 0.0f);

        // (l) Convergence check: residual L2 norm
        float resid = std::sqrt(slv.doDot(ctx, 5));

        if (cfg.verbose && (it < 5 || it % 50 == 0 || resid < cfg.tol)) {
            std::cout << "  iter " << iter << ": resid=" << resid
                      << " rho=" << rhoNew << " alpha=" << alpha
                      << " omega=" << omega << "\n";
        }

        if (resid < cfg.tol) {
            converged = true;
            result.finalResid = resid;
            break;
        }

        rho = rhoNew;
    }

    // ---- Download solution ----
    slv.downloadSolution(ctx, x);

    // ---- Compute true residual if not converged ----
    if (!converged) {
        float trueRes2 = 0.0f;
        for (uint32_t i = 0; i < N; i++) {
            float Ax = 0.0f;
            for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i + 1]; j++)
                Ax += A.values[j] * x[A.colIdx[j]];
            float ri = b[i] - Ax;
            trueRes2 += ri * ri;
        }
        result.finalResid = std::sqrt(trueRes2);
    }

    result.converged  = converged;
    result.iterations = iter;

    slv.destroy(ctx);
    return result;
}

#endif // GpuSolver_H
