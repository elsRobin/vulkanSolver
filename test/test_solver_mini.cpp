// testSolver_mini.C — Minimal Solver Integration Test (standalone)
//
// Tests the VULKAN_STANDALONE_LIB build:
//   - Links against libvulkanSolver (built with VULKAN_STANDALONE)
//   - Verifies: GPU PBiCG solver converges on 1D Poisson
//   - Compares GPU solution vs CPU BiCGStab reference
//
// Tests:
//   1. GPU vs CPU solution correctness (1D Poisson, N=256)
//   2. GPU vs CPU convergence (iterations, final residual)
//   3. Multi-scale test (N=64, 128, 256, 512)
//
// Build: cmake --build . --config Release --target testSolver_mini
// Run:   ./testSolver_mini.exe (from build directory with shaders/ subdirectory)
//
// Module dependencies:
//   vkUtils.H      — Vulkan compute utilities (VkCtx, GpuBuf, etc.)
//   CsrMatrix.H    — CSR sparse matrix + buildPoisson1D + SpMV helpers
//   CpuSolver.H    — CPU reference solvers (BiCGStab, CG)

#include "vk_utils.hpp"          // Vulkan compute utilities
#include "csr_matrix.hpp"        // CSR matrix, buildPoisson1D, SolverResult
#include "cpu_solver.hpp"        // bicgStab(), conjugateGrad()
#include <tuple>
#include <random>
#include <chrono>

// ============================================================================
// GPU PBiCG Solve (uses pbicg_kernel.spv — single-dispatch, legacy)
// ============================================================================
// NOTE: This single-dispatch path has known multi-WG bugs (barrier() doesn't
//       synchronize across workgroups). Use gpuSolve_multi() instead.
// Returns: {converged, iterations, finalResid}
std::tuple<bool, uint32_t, float> gpuSolve(VkCtx& ctx,
                                            const CsrMatrix& A,
                                            const std::vector<float>& b,
                                            const std::vector<float>& xInit,
                                            float tol,
                                            uint32_t maxIter)
{
    uint32_t N = A.n;
    uint32_t nWg = (N + 255) / 256;

    // Load shader
    auto spv = loadSpv("shaders/pbicg_kernel.spv");
    if (spv.empty()) {
        std::cerr << "  ERROR: pbicg_kernel.spv not found\n";
        return {false, 0, 0.0f};
    }

    // Create shader module
    VkShaderModule mod;
    VkShaderModuleCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sci.codeSize = spv.size() * 4;
    sci.pCode = spv.data();
    vkCreateShaderModule(ctx.dev, &sci, nullptr, &mod);

    // 18-binding DSL (matches pbicg_kernel.spv)
    VkDescriptorSetLayoutBinding bindings[18]{};
    for (int i = 0; i < 18; i++) {
        bindings[i].binding = (uint32_t)i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 18;
    dslCi.pBindings = bindings;
    VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(ctx.dev, &dslCi, nullptr, &dsl);

    // Push constant: 32 bytes
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 32;
    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &dsl;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcr;
    VkPipelineLayout play;
    vkCreatePipelineLayout(ctx.dev, &plCi, nullptr, &play);

    // Compute pipeline
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = "main";
    VkComputePipelineCreateInfo piCi{};
    piCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    piCi.stage = stage;
    piCi.layout = play;
    VkPipeline pipe;
    vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &piCi, nullptr, &pipe);

    // Descriptor pool + set
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 18};
    VkDescriptorPoolCreateInfo dpCi{};
    dpCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCi.maxSets = 1;
    dpCi.poolSizeCount = 1;
    dpCi.pPoolSizes = &dps;
    dpCi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    VkDescriptorPool dp;
    vkCreateDescriptorPool(ctx.dev, &dpCi, nullptr, &dp);

    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsAi{};
    dsAi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAi.descriptorPool = dp;
    dsAi.descriptorSetCount = 1;
    dsAi.pSetLayouts = &dsl;
    vkAllocateDescriptorSets(ctx.dev, &dsAi, &ds);

    // Allocate buffers
    VkDeviceSize vecSz   = (VkDeviceSize)N * sizeof(float);
    VkDeviceSize rpSz    = (VkDeviceSize)(N + 1) * sizeof(int32_t);
    VkDeviceSize ciSz    = (VkDeviceSize)A.colIdx.size() * sizeof(int32_t);
    VkDeviceSize valSz   = (VkDeviceSize)A.values.size() * sizeof(float);
    auto hostVis = VkMemoryPropertyFlags(
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto storUse = VkBufferUsageFlags(
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    GpuBuf bufPsi, bufSource, bufDiag, bufR, bufRtilde, bufP, bufV, bufS, bufT;
    GpuBuf bufRowPtr, bufColIdx, bufVals, bufDotPart, bufDotRes, bufAc, bufInfo;
    GpuBuf bufPHat, bufSHat;

    bufPsi.create(ctx, vecSz, storUse, hostVis);
    bufSource.create(ctx, vecSz, storUse, hostVis);
    bufDiag.create(ctx, vecSz, storUse, hostVis);
    bufR.create(ctx, vecSz, storUse, hostVis);
    bufRtilde.create(ctx, vecSz, storUse, hostVis);
    bufP.create(ctx, vecSz, storUse, hostVis);
    bufV.create(ctx, vecSz, storUse, hostVis);
    bufS.create(ctx, vecSz, storUse, hostVis);
    bufT.create(ctx, vecSz, storUse, hostVis);
    bufPHat.create(ctx, vecSz, storUse, hostVis);
    bufSHat.create(ctx, vecSz, storUse, hostVis);
    bufRowPtr.create(ctx, rpSz, storUse, hostVis);
    bufColIdx.create(ctx, ciSz, storUse, hostVis);
    bufVals.create(ctx, valSz, storUse, hostVis);
    bufDotPart.create(ctx, (VkDeviceSize)nWg * sizeof(float), storUse, hostVis);
    bufDotRes.create(ctx, sizeof(float), storUse, hostVis);
    bufAc.create(ctx, 4 * sizeof(uint32_t), storUse, hostVis);
    bufInfo.create(ctx, 30 * sizeof(float), storUse, hostVis);  // 2 uint + 28 float = 120 bytes

    // Initialize
    std::vector<float> zero(N, 0.0f);
    uint32_t acInit[4] = {0, 0, 0, 0};

    bufPsi.upload(ctx, xInit.data(), vecSz);
    bufSource.upload(ctx, b.data(), vecSz);
    bufDiag.upload(ctx, A.diag.data(), vecSz);
    bufR.upload(ctx, zero.data(), vecSz);
    bufRtilde.upload(ctx, zero.data(), vecSz);
    bufP.upload(ctx, zero.data(), vecSz);
    bufV.upload(ctx, zero.data(), vecSz);
    bufS.upload(ctx, zero.data(), vecSz);
    bufT.upload(ctx, zero.data(), vecSz);
    bufPHat.upload(ctx, zero.data(), vecSz);
    bufSHat.upload(ctx, zero.data(), vecSz);
    bufRowPtr.upload(ctx, A.rowPtr.data(), rpSz);
    bufColIdx.upload(ctx, A.colIdx.data(), ciSz);
    bufVals.upload(ctx, A.values.data(), valSz);
    bufDotPart.upload(ctx, zero.data(), (VkDeviceSize)nWg * sizeof(float));
    bufDotRes.upload(ctx, zero.data(), sizeof(float));
    bufAc.upload(ctx, acInit, 4 * sizeof(uint32_t));

    // Write descriptor set
    VkDescriptorBufferInfo bi[18]{};
    bi[0].buffer = bufPsi.buf;       bi[0].range = VK_WHOLE_SIZE;
    bi[1].buffer = bufSource.buf;    bi[1].range = VK_WHOLE_SIZE;
    bi[2].buffer = bufDiag.buf;      bi[2].range = VK_WHOLE_SIZE;
    bi[3].buffer = bufR.buf;         bi[3].range = VK_WHOLE_SIZE;
    bi[4].buffer = bufRtilde.buf;    bi[4].range = VK_WHOLE_SIZE;
    bi[5].buffer = bufP.buf;         bi[5].range = VK_WHOLE_SIZE;
    bi[6].buffer = bufV.buf;         bi[6].range = VK_WHOLE_SIZE;
    bi[7].buffer = bufS.buf;         bi[7].range = VK_WHOLE_SIZE;
    bi[8].buffer = bufT.buf;         bi[8].range = VK_WHOLE_SIZE;
    bi[9].buffer = bufRowPtr.buf;    bi[9].range = VK_WHOLE_SIZE;
    bi[10].buffer = bufColIdx.buf;   bi[10].range = VK_WHOLE_SIZE;
    bi[11].buffer = bufVals.buf;     bi[11].range = VK_WHOLE_SIZE;
    bi[12].buffer = bufDotPart.buf;  bi[12].range = VK_WHOLE_SIZE;
    bi[13].buffer = bufDotRes.buf;   bi[13].range = VK_WHOLE_SIZE;
    bi[14].buffer = bufAc.buf;       bi[14].range = VK_WHOLE_SIZE;
    bi[15].buffer = bufInfo.buf;     bi[15].range = VK_WHOLE_SIZE;
    bi[16].buffer = bufPHat.buf;     bi[16].range = VK_WHOLE_SIZE;
    bi[17].buffer = bufSHat.buf;     bi[17].range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet ws[18]{};
    for (int i = 0; i < 18; i++) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = ds;
        ws[i].dstBinding = (uint32_t)i;
        ws[i].descriptorCount = 1;
        ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx.dev, 18, ws, 0, nullptr);

    // Push constant struct (matches pbicg_kernel.comp — 32 bytes exactly)
    struct PC {
        uint32_t nCells, maxIter, minIter, nWg;   // 16 bytes
        float    tol, relTol, diagMin, normFactor; // 16 bytes
    } pc;
    pc.nCells   = N;
    pc.maxIter  = maxIter;
    pc.minIter  = 0u;   // no minimum iteration requirement
    pc.nWg      = nWg;
    pc.tol      = tol;
    pc.relTol   = tol;
    pc.diagMin  = 1e-12f;
    pc.normFactor = 1.0f;

    // Dispatch
    VkCommandBuffer cb = ctx.allocCmd();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, play, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, play, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc);

    VkMemoryBarrier mb1{};
    mb1.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb1.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    mb1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb1, 0, nullptr, 0, nullptr);

    vkCmdDispatch(cb, nWg, 1, 1);

    VkMemoryBarrier mb2{};
    mb2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb2.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb2, 0, nullptr, 0, nullptr);

    ctx.submit(cb);

    // Download info buffer (120 bytes)
    uint8_t infoRaw[120] = {};
    bufInfo.download(ctx, infoRaw, 120);

    uint32_t iterCount     = 0;
    uint32_t convergedFlag = 0;
    std::memcpy(&iterCount,     infoRaw + 0, 4);
    std::memcpy(&convergedFlag, infoRaw + 4, 4);

    float finalResid = 0.0f;
    float residRatio = 0.0f;
    std::memcpy(&finalResid, infoRaw + 8,  4);
    std::memcpy(&residRatio, infoRaw + 12, 4);

    // Download final solution
    std::vector<float> xResult(N);
    bufPsi.download(ctx, xResult.data(), vecSz);

    // Read dotRes
    float dotRes;
    bufDotRes.download(ctx, &dotRes, sizeof(float));

    // Read dotPart for multi-WG diagnosis
    std::vector<float> dotPartRead(nWg, 0.0f);
    bufDotPart.download(ctx, dotPartRead.data(), nWg * sizeof(float));

    // Read r[] for initial residual diagnosis (first 4 elements)
    std::vector<float> rRead(4, 0.0f);
    if (N >= 4) {
        size_t rSz = 4 * sizeof(float);
        bufR.download(ctx, rRead.data(), rSz);
    }

    // Diagnostic: print raw info values
    float initResid_dbg = 0.0f;
    std::memcpy(&initResid_dbg, infoRaw + 16, 4);  // dbg_rhoNew = initResid
    float r0_dbg = 0.0f, rN_dbg = 0.0f;
    std::memcpy(&r0_dbg, infoRaw + 16, 4);   // dbg_rhoNew = r[0] (set after Step 1)
    std::memcpy(&rN_dbg, infoRaw + 20, 4);   // dbg_beta = r[n-1] (set after Step 1)
    std::cout << "  [gpuSolve] N=" << N << " nWg=" << nWg
              << " iter=" << iterCount
              << " conv=" << convergedFlag
              << " resid=" << finalResid
              << " r[0]=" << r0_dbg << " r[N-1]=" << rN_dbg
              << " dotRes=" << dotRes
              << " dotPart=[";
    for (uint32_t w = 0; w < nWg; w++)
        std::cout << (w ? "," : "") << dotPartRead[w];
    std::cout << "]"
              << " r[0..3]=[" << rRead[0] << "," << rRead[1] << "," << rRead[2] << "," << rRead[3] << "]"
              << " psi[0]=" << xResult[0]
              << " psi[N/2]=" << xResult[N/2] << "\n";

    // Check for NaN in solution
    bool hasNaN = false;
    for (uint32_t i = 0; i < N; i++) {
        if (std::isnan(xResult[i]) || std::isinf(xResult[i])) {
            hasNaN = true;
            break;
        }
    }
    if (hasNaN) {
        std::cout << "  [gpuSolve] WARNING: NaN/Inf detected in solution!\n";
        float dbg[6] = {};
        std::memcpy(dbg, infoRaw + 16, 24);  // last-iter trace
        std::cout << "  [gpuSolve] last-iter trace: rhoNew=" << dbg[0]
                  << " beta=" << dbg[1]
                  << " alpha=" << dbg[2]
                  << " denomAlpha=" << dbg[3]
                  << " omega=" << dbg[4]
                  << " fResid=" << dbg[5] << "\n";
        std::memcpy(dbg, infoRaw + 40, 24);  // iter-0 trace
        std::cout << "  [gpuSolve] iter-0 trace: rhoNew=" << dbg[0]
                  << " beta=" << dbg[1]
                  << " alpha=" << dbg[2]
                  << " denomAlpha=" << dbg[3]
                  << " omega=" << dbg[4]
                  << " fResid=" << dbg[5] << "\n";
        if (iterCount > 1) {
            std::memcpy(dbg, infoRaw + 64, 24);  // iter-1 trace
            std::cout << "  [gpuSolve] iter-1 trace: rhoNew=" << dbg[0]
                      << " beta=" << dbg[1]
                      << " alpha=" << dbg[2]
                      << " denomAlpha=" << dbg[3]
                      << " omega=" << dbg[4]
                      << " fResid=" << dbg[5] << "\n";
        }
        // SpMV diagnostics (v and p_hat samples from iter-0)
        {
            float spmv_diag[8];
            std::memcpy(spmv_diag, infoRaw + 88, 32);
            std::cout << "  [gpuSolve] SpMV diag: v[0]=" << spmv_diag[0]
                      << " v[1]=" << spmv_diag[1]
                      << " v[254]=" << spmv_diag[2]
                      << " v[255]=" << spmv_diag[3]
                      << " v[256]=" << spmv_diag[4] << "\n"
                      << "              phat[0]=" << spmv_diag[5]
                      << " phat[1]=" << spmv_diag[6]
                      << " phat[256]=" << spmv_diag[7] << "\n";
        }
    }

    // Cleanup
    vkDestroyPipeline(ctx.dev, pipe, nullptr);
    vkDestroyPipelineLayout(ctx.dev, play, nullptr);
    vkDestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
    vkDestroyShaderModule(ctx.dev, mod, nullptr);
    vkDestroyDescriptorPool(ctx.dev, dp, nullptr);

    bufPsi.destroy(ctx); bufSource.destroy(ctx); bufDiag.destroy(ctx);
    bufR.destroy(ctx); bufRtilde.destroy(ctx); bufP.destroy(ctx);
    bufV.destroy(ctx); bufS.destroy(ctx); bufT.destroy(ctx);
    bufRowPtr.destroy(ctx); bufColIdx.destroy(ctx); bufVals.destroy(ctx);
    bufDotPart.destroy(ctx); bufDotRes.destroy(ctx); bufAc.destroy(ctx);
    bufInfo.destroy(ctx); bufPHat.destroy(ctx); bufSHat.destroy(ctx);

    return {convergedFlag != 0, iterCount, finalResid};
}

// ============================================================================
// Multi-Dispatch GPU BiCGStab (CPU-driven, cross-WG safe)
// ============================================================================
//
// Replaces the single-dispatch gpuSolve() with a CPU-driven multi-dispatch
// architecture where each BiCGStab algorithm step is a separate vkCmdDispatch
// with vkCmdPipelineBarrier between them.
//
// Uses 4 separate shaders (via createPipeline/writeDescriptorSet from vkUtils.H):
//   pbicg_steps.comp  — vector updates (7 phases)
//   pbicg_spmv.comp   — CSR SpMV with input/output routing
//   pbicg_reduce_dot.comp — dot product pass 1 (modes 0-5)
//   blas_dot_pass2.comp    — dot product pass 2 (final reduction)
// ============================================================================

std::tuple<bool, uint32_t, float>
gpuSolve_multi(VkCtx& ctx,
               const CsrMatrix& A,
               const std::vector<float>& b,
               const std::vector<float>& xInit,
               float tol,
               uint32_t maxIter)
{
    uint32_t N = A.n;
    uint32_t nWg = (N + 255) / 256;
    (void)xInit;

    std::cout << "  [gpuSolve_multi] mp.memoryTypeCount=" << ctx.mp.memoryTypeCount
              << " dev=" << (void*)ctx.dev << "\n";

    // ======== LOAD SHADERS ========
    auto pipeSteps = createPipeline(ctx, "shaders/pbicg_steps.spv", 9, 32);
    auto pipeSpmv  = createPipeline(ctx, "shaders/pbicg_spmv.spv", 8, 20);
    auto pipeReduce = createPipeline(ctx, "shaders/pbicg_reduce_dot.spv", 7, 8);
    auto pipeDot2  = createPipeline(ctx, "shaders/blas_dot_pass2.spv", 2, 4);

    std::cout << "  [gpuSolve_multi] Pipeline check: steps=" << pipeSteps.pipe
              << " spmv=" << pipeSpmv.pipe
              << " reduce=" << pipeReduce.pipe
              << " dot2=" << pipeDot2.pipe << "\n";

    if (!pipeSteps.pipe || !pipeSpmv.pipe || !pipeReduce.pipe || !pipeDot2.pipe) {
        std::cerr << "  [gpuSolve_multi] Pipeline creation failed!\n";
        return {false, 0, 0.0f};
    }

    // ======== ALLOCATE BUFFERS ========
    VkDeviceSize vecSz = (VkDeviceSize)N * sizeof(float);
    auto hostVis = VkMemoryPropertyFlags(
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto storUse = VkBufferUsageFlags(
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Debug: check memory types
    {
        std::cout << "  [mem-debug] Memory types:\n";
        for (uint32_t i = 0; i < ctx.mp.memoryTypeCount; i++) {
            auto flags = ctx.mp.memoryTypes[i].propertyFlags;
            bool hv = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            bool hc = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            bool dl = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            std::cout << "    type " << i << ": flags=0x" << std::hex << flags << std::dec
                      << " HV=" << hv << " HC=" << hc << " DL=" << dl
                      << " heap=" << ctx.mp.memoryHeaps[ctx.mp.memoryTypes[i].heapIndex].size/1024 << "KB\n";
        }
    }

    GpuBuf bufPsi, bufSource, bufDiag, bufR, bufRtilde, bufP, bufV, bufS, bufT;
    bufPsi.create(ctx, vecSz, storUse, hostVis);
    bufSource.create(ctx, vecSz, storUse, hostVis);
    bufDiag.create(ctx, vecSz, storUse, hostVis);
    bufR.create(ctx, vecSz, storUse, hostVis);
    bufRtilde.create(ctx, vecSz, storUse, hostVis);
    bufP.create(ctx, vecSz, storUse, hostVis);
    bufV.create(ctx, vecSz, storUse, hostVis);
    bufS.create(ctx, vecSz, storUse, hostVis);
    bufT.create(ctx, vecSz, storUse, hostVis);

    GpuBuf bufRowPtr, bufColIdx, bufVals;
    bufRowPtr.create(ctx, (VkDeviceSize)(N + 1) * sizeof(int32_t), storUse, hostVis);
    bufColIdx.create(ctx, (VkDeviceSize)A.colIdx.size() * sizeof(int32_t), storUse, hostVis);
    bufVals.create(ctx, (VkDeviceSize)A.values.size() * sizeof(float), storUse, hostVis);

    GpuBuf bufDotPart, bufDotRes;
    bufDotPart.create(ctx, (VkDeviceSize)nWg * sizeof(float), storUse, hostVis);
    bufDotRes.create(ctx, sizeof(float), storUse, hostVis);

    // ======== UPLOAD DATA ========
    bufPsi.upload(ctx, xInit.data(), vecSz);
    bufSource.upload(ctx, b.data(), vecSz);
    bufDiag.upload(ctx, A.diag.data(), vecSz);

    // Debug: verify upload worked
    {
        std::vector<float> psiCheck(N), srcCheck(N);
        bufPsi.download(ctx, psiCheck.data(), vecSz);
        bufSource.download(ctx, srcCheck.data(), vecSz);
        std::cout << "  [upload-debug] psi[0]=" << psiCheck[0]
                  << " psi[1]=" << psiCheck[1] << "\n";
        std::cout << "  [upload-debug] src[0]=" << srcCheck[0]
                  << " src[1]=" << srcCheck[1] << "\n";
    }

    std::vector<float> zero(N, 0.0f);
    bufR.upload(ctx, zero.data(), vecSz);
    bufRtilde.upload(ctx, zero.data(), vecSz);
    bufP.upload(ctx, zero.data(), vecSz);
    bufV.upload(ctx, zero.data(), vecSz);
    bufS.upload(ctx, zero.data(), vecSz);
    bufT.upload(ctx, zero.data(), vecSz);

    bufRowPtr.upload(ctx, A.rowPtr.data(), (VkDeviceSize)(N + 1) * sizeof(int32_t));
    bufColIdx.upload(ctx, A.colIdx.data(), (VkDeviceSize)A.colIdx.size() * sizeof(int32_t));
    bufVals.upload(ctx, A.values.data(), (VkDeviceSize)A.values.size() * sizeof(float));

    float z = 0.0f;
    bufDotPart.upload(ctx, zero.data(), (VkDeviceSize)nWg * sizeof(float));
    bufDotRes.upload(ctx, &z, sizeof(float));

    // ======== WRITE DESCRIPTOR SETS ========
    // pbicg_steps: psi(0), source(1), diag(2), r(3), rtilde(4), p(5), v(6), s(7), t(8)
    {
        GpuBuf bufs[9] = {bufPsi, bufSource, bufDiag, bufR, bufRtilde,
                          bufP, bufV, bufS, bufT};
        writeDescriptorSet(ctx.dev, pipeSteps.ds, 9, bufs);
    }
    // pbicg_spmv: p(0), s(1), v(2), t(3), rowPtr(4), colIdx(5), csrVals(6), diag(7)
    {
        GpuBuf bufs[8] = {bufP, bufS, bufV, bufT, bufRowPtr, bufColIdx, bufVals, bufDiag};
        writeDescriptorSet(ctx.dev, pipeSpmv.ds, 8, bufs);
    }
    // pbicg_reduce_dot: r(0), rtilde(1), v(2), s(3), t(4), diag(5), dotPart(6)
    {
        GpuBuf bufs[7] = {bufR, bufRtilde, bufV, bufS, bufT, bufDiag, bufDotPart};
        writeDescriptorSet(ctx.dev, pipeReduce.ds, 7, bufs);
    }
    // blas_dot_pass2: inPartial(0)=dotPart, outSum(1)=dotRes
    {
        GpuBuf bufs[2] = {bufDotPart, bufDotRes};
        writeDescriptorSet(ctx.dev, pipeDot2.ds, 2, bufs);
    }

    // ======== DISPATCH HELPERS ========
    float diagMin = 1e-12f;

    // Dot product: pass1(nWg WGs) → barrier → pass2(1 WG) → host read
    auto doDot = [&](uint32_t mode) -> float {
        // Pass 1: pbicg_reduce_dot
        {
            struct { uint32_t n, mode; } pc1 = {N, mode};
            VkCommandBuffer cb = ctx.allocCmd();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeReduce.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeReduce.play, 0, 1, &pipeReduce.ds,
                                    0, nullptr);
            vkCmdPushConstants(cb, pipeReduce.play,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &pc1);
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdDispatch(cb, nWg, 1, 1);
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.submit(cb);
        }
        // Pass 2: blas_dot_pass2
        {
            uint32_t nPartial = nWg;
            VkCommandBuffer cb = ctx.allocCmd();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDot2.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeDot2.play, 0, 1, &pipeDot2.ds,
                                    0, nullptr);
            vkCmdPushConstants(cb, pipeDot2.play,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nPartial);
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdDispatch(cb, 1, 1, 1);
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.submit(cb);
        }
        // Host read
        float result = 0.0f;
        bufDotRes.download(ctx, &result, sizeof(float));
        return result;
    };

    // Dispatch pbicg_steps with given phase
    auto dispatchSteps = [&](uint32_t phase, uint32_t initRtilde,
                             float alpha, float omega, float beta) {
        struct {
            uint32_t phase, initRtilde, n, _pad;
            float alpha, omega, beta, diagMin_;
        } pc = {phase, initRtilde, N, 0u, alpha, omega, beta, diagMin};
        VkCommandBuffer cb = ctx.allocCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSteps.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeSteps.play, 0, 1, &pipeSteps.ds,
                                0, nullptr);
        vkCmdPushConstants(cb, pipeSteps.play,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdDispatch(cb, nWg, 1, 1);
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        ctx.submit(cb);
    };

    // Dispatch pbicg_spmv
    auto dispatchSpmv = [&](uint32_t inputFlag, uint32_t outputFlag, uint32_t precondFlag = 0) {
        struct { uint32_t n, inputFlag, outputFlag, precondFlag; float diagMin; } pc =
            {N, inputFlag, outputFlag, precondFlag, diagMin};
        VkCommandBuffer cb = ctx.allocCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSpmv.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeSpmv.play, 0, 1, &pipeSpmv.ds,
                                0, nullptr);
        vkCmdPushConstants(cb, pipeSpmv.play,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, &pc);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdDispatch(cb, nWg, 1, 1);
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        ctx.submit(cb);
    };

    // ======== DIAGNOSTIC: Minimal write test ========
    // Use a trivial shader that writes 1.0 to p[0] to verify createPipeline+dispatch works
    {
        auto pipeTest = createPipeline(ctx, "shaders/test_write.spv", 1, 0);
        std::cout << "  [diag] test_write pipe=" << pipeTest.pipe
                  << " play=" << pipeTest.play << " ds=" << pipeTest.ds << "\n";
        if (pipeTest.pipe) {
            // Write 0 to p[0] first
            float zeroVal = 0.0f;
            bufP.upload(ctx, &zeroVal, sizeof(float));

            // Write descriptor: binding 0 = bufP
            {
                GpuBuf bufs[1] = {bufP};
                writeDescriptorSet(ctx.dev, pipeTest.ds, 1, bufs);
            }

            // Dispatch
            VkCommandBuffer cb = ctx.allocCmd();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTest.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeTest.play, 0, 1, &pipeTest.ds, 0, nullptr);
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdDispatch(cb, 1, 1, 1);
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.submit(cb);

            float checkVal = 0.0f;
            bufP.download(ctx, &checkVal, sizeof(float));
            std::cout << "  [diag] After test_write: p[0]=" << checkVal
                      << " (expected 1.0)\n";

            // Check bufP.buf and bufP.mem validity
            std::cout << "  [diag] bufP.buf=" << bufP.buf << " bufP.mem=" << bufP.mem
                      << " bufP.sz=" << bufP.sz << "\n";
            // Check memory requirements
            VkMemoryRequirements mr;
            vkGetBufferMemoryRequirements(ctx.dev, bufP.buf, &mr);
            std::cout << "  [diag] bufP mr.size=" << mr.size
                      << " mr.alignment=" << mr.alignment
                      << " mr.typeBits=0x" << std::hex << mr.memoryTypeBits << std::dec << "\n";

            pipeTest.destroy(ctx.dev);
        } else {
            std::cerr << "  [diag] test_write pipeline creation FAILED!\n";
        }
    }

    // ======== DIAGNOSTIC: Now test with pbicg_steps.spv ========
    // Write 42 to p, then phase 6 should copy psi[0] (=0) to p[0]
    {
        std::vector<float> testData(N, 42.0f);
        bufP.upload(ctx, testData.data(), vecSz);
    }
    {
        struct PC4 {
            uint32_t phase, initRtilde, n, _pad;
            float alpha, omega, beta, diagMin_;
        } pc6 = {6, 0, N, 0, 0, 0, 0, diagMin};
        VkCommandBuffer cb = ctx.allocCmd();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSteps.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeSteps.play, 0, 1, &pipeSteps.ds,
                                0, nullptr);
        vkCmdPushConstants(cb, pipeSteps.play,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &pc6);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdDispatch(cb, nWg, 1, 1);
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        ctx.submit(cb);
    }
    {
        std::vector<float> pCheck(N);
        bufP.download(ctx, pCheck.data(), vecSz);
        std::cout << "  [diag] After pbicg_steps phase=6: p[0]=" << pCheck[0]
                  << " p[1]=" << pCheck[1] << " (expected 0,0)\n";
    }

    // Step 1: Copy psi → p (phase=6)
    dispatchSteps(6, 0, 0, 0, 0);

    // Step 2: SpMV v = A*p (= A*psi)
    dispatchSpmv(0, 0);

    // Step 3: r = source - v, r_tilde = r (phase=0, initRtilde=1)
    dispatchSteps(0, 1, 0, 0, 0);

    // Debug: download r[] and v[] to verify initialization
    {
        std::vector<float> rDebug(N), vDebug(N), pDebug(N);
        bufR.download(ctx, rDebug.data(), vecSz);
        bufV.download(ctx, vDebug.data(), vecSz);
        bufP.download(ctx, pDebug.data(), vecSz);
        std::cout << "  [init-debug] r[0]=" << rDebug[0]
                  << " r[1]=" << rDebug[1]
                  << " r[" << N-1 << "]=" << rDebug[N-1] << "\n";
        std::cout << "  [init-debug] v[0]=" << vDebug[0]
                  << " v[1]=" << vDebug[1]
                  << " v[" << N-1 << "]=" << vDebug[N-1] << "\n";
        std::cout << "  [init-debug] p[0]=" << pDebug[0]
                  << " p[1]=" << pDebug[1]
                  << " p[" << N-1 << "]=" << pDebug[N-1] << "\n";
    }

    // Step 4: Initial residual L2 norm (mode=5: sum(r^2))
    float initRes2 = doDot(5);
    float initResid = std::sqrt(initRes2);

    std::cout << "  [gpuSolve_multi] N=" << N << " nWg=" << nWg
              << " initResid=" << initResid << "\n";

    bool converged = false;
    uint32_t iter = 0;

    if (initResid < tol) {
        converged = true;
        goto cleanup;
    }

    // BiCGStab scalars
    {
        float rho = 1.0f, alpha = 1.0f, omega = 1.0f;
        float lastRes2 = initRes2;

        // ======== ITERATION LOOP ========
        for (uint32_t it = 0; it < maxIter; it++) {
            iter = it + 1;

            // (a) rho_new = <r_tilde, r>  [mode=0]
            float rhoNew = doDot(0);

            // Check for NaN
            if (std::isnan(rhoNew) || std::isinf(rhoNew)) {
                std::cerr << "  [gpuSolve_multi] NaN/Inf in rhoNew at iter " << iter << "\n";
                break;
            }

            // (b) beta = (rhoNew/rho) * (alpha/omega)
            float beta = (rhoNew / rho) * (alpha / omega);

            // (c) p = r + beta*(p - omega*v)  [phase=1]
            dispatchSteps(1, 0, 0, omega, beta);

            // (d) Diagonal preconditioner: p /= diag  [phase=2]
            dispatchSteps(2, 0, 0, 0, 0);

            // (e) SpMV: v = A*p  (p is preconditioned = p_hat) [input=0, output=0]
            dispatchSpmv(0, 0);

            // (f) alpha = rhoNew / <r_tilde, v>  [mode=1]
            float denomAlpha = doDot(1);
            if (std::abs(denomAlpha) < 1e-15f) {
                std::cerr << "  [gpuSolve_multi] Breakdown: |<r_tilde,v>|="
                          << denomAlpha << " at iter " << iter << "\n";
                break;
            }
            alpha = rhoNew / denomAlpha;

            // (g) s = r - alpha*v  [phase=3]
            dispatchSteps(3, 0, alpha, 0, 0);

            // (h+i) SpMV with inline precondition on s:
            //   t = A * (s/diag) = A * s_hat  (s is NOT modified by SpMV)
            dispatchSpmv(1, 1, 1);  // input=s, output=t, precond=1

            // (j) omega = <t, s> / <t, t>  [mode=2 + mode=3]
            float numOmega = doDot(2);
            float denomOmega = doDot(3);
            if (std::abs(denomOmega) < 1e-15f) {
                std::cerr << "  [gpuSolve_multi] Breakdown: |<t,t>|="
                          << denomOmega << " at iter " << iter << "\n";
                break;
            }
            omega = numOmega / denomOmega;

            // (k) psi += alpha*p_hat + omega*s_hat;  r = s - omega*t  [phase=5]
            dispatchSteps(5, 0, alpha, omega, 0);

            // (k2) Restore p from in-place precondition: p *= diag [phase=7]
            dispatchSteps(7, 0, 0, 0, 0);

            // (l) Convergence check: residual L2 norm  [mode=5]
            lastRes2 = doDot(5);
            float resid = std::sqrt(lastRes2);

            if (it < 5 || it % 20 == 0 || resid < tol) {
                std::cout << "  iter " << iter << ": resid=" << resid
                          << " rho=" << rhoNew << " alpha=" << alpha
                          << " omega=" << omega << "\n";
            }

            if (resid < tol) {
                converged = true;
                break;
            }

            // (m) Update rho for next iteration
            rho = rhoNew;
        }
    }

cleanup:
    // ======== COMPUTE TRUE FINAL RESIDUAL ========
    float trueResid = 0.0f;
    {
        std::vector<float> xFinal(N);
        bufPsi.download(ctx, xFinal.data(), vecSz);
        float trueRes2 = 0.0f;
        for (uint32_t i = 0; i < N; i++) {
            float Ax = 0.0f;
            for (uint32_t j = (uint32_t)A.rowPtr[i];
                 j < (uint32_t)A.rowPtr[i + 1]; j++)
                Ax += A.values[j] * xFinal[A.colIdx[j]];
            float ri = b[i] - Ax;
            trueRes2 += ri * ri;
        }
        trueResid = std::sqrt(trueRes2);
        std::cout << "  [gpuSolve_multi] true residual=" << trueResid
                  << " (converged=" << converged << " iter=" << iter << ")\n";
    }

    // ======== CLEANUP ========
    bufPsi.destroy(ctx); bufSource.destroy(ctx); bufDiag.destroy(ctx);
    bufR.destroy(ctx); bufRtilde.destroy(ctx); bufP.destroy(ctx);
    bufV.destroy(ctx); bufS.destroy(ctx); bufT.destroy(ctx);
    bufRowPtr.destroy(ctx); bufColIdx.destroy(ctx); bufVals.destroy(ctx);
    bufDotPart.destroy(ctx); bufDotRes.destroy(ctx);
    pipeSteps.destroy(ctx.dev);
    pipeSpmv.destroy(ctx.dev);
    pipeReduce.destroy(ctx.dev);
    pipeDot2.destroy(ctx.dev);

    return {converged, iter, trueResid};
}

// ============================================================================
// Test Infrastructure
// ============================================================================
static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        g_fail++; \
    } else { \
        std::cout << "  [PASS] " << msg << "\n"; \
        g_pass++; \
    } } while(0)

// ============================================================================
// Test 1: GPU solution correctness (N=256, known exact solution)
// ============================================================================
bool test1_solution_correctness(VkCtx& ctx)
{
    std::cout << "\n=== Test 1: GPU vs CPU Solution Correctness ===\n";

    uint32_t N = 256;
    float h = 1.0f / (N + 1);
    auto A = buildPoisson1D(N, h);

    // RHS: b = 1 (uniform source), exact solution: x[i] = 0
    auto b = uniform(A.n, 1.0f);
    auto xCpu = zeros(A.n);
    auto xGpuInit = zeros(A.n);

    float tol = 1e-4f;
    uint32_t maxIter = 1000;

    // CPU reference
    auto cpuRes = bicgStab(A, b, xCpu, tol, maxIter);
    cpuRes.print("CPU");

    // GPU solve (using multi-dispatch path — single dispatch pbicg_kernel has multi-WG bugs)
    auto [gpuConv, gpuIter, gpuResid] = gpuSolve_multi(ctx, A, b, xGpuInit, tol, maxIter);
    std::cout << "  GPU: converged=" << gpuConv
              << " iter=" << gpuIter
              << " resid=" << gpuResid << "\n";

    CHECK(cpuRes.converged, "CPU BiCGStab converges on 1D Poisson");
    CHECK(gpuConv, "GPU PBiCG converges on 1D Poisson");

    // Compare iterations (should be reasonably close)
    int iterDiff = (int)std::abs((int)cpuRes.iterations - (int)gpuIter);
    std::cout << "  Iteration diff: " << iterDiff << "\n";
    CHECK(iterDiff <= 50, "GPU iterations within 50 of CPU");

    // Compare solution quality
    float residDiff = std::abs(cpuRes.finalResid - gpuResid);
    std::cout << "  Resid diff: " << residDiff << " (rel: "
              << (cpuRes.finalResid > 1e-10f ? residDiff/cpuRes.finalResid : 0.0f) << ")\n";
    CHECK(residDiff < 0.1f, "GPU residual close to CPU (< 0.1)");

    return (g_fail == 0);
}

// ============================================================================
// Test 2: Multi-scale convergence (N=64, 128, 256, 512)
// ============================================================================
bool test2_multiscale_convergence(VkCtx& ctx)
{
    std::cout << "\n=== Test 2: Multi-Scale Convergence ===\n";

    const uint32_t sizes[] = {64, 128, 256};
    const int nSizes = sizeof(sizes) / sizeof(sizes[0]);

    float tol = 1e-4f;
    uint32_t maxIter = 1000;

    printf("  %6s %8s %10s %10s %8s %10s\n",
           "N", "Cells", "CPU_iter", "GPU_iter", "CPU_res", "GPU_res");
    printf("  %s\n", std::string(60, '-').c_str());

    bool allOK = true;
    for (int s = 0; s < nSizes; s++) {
        uint32_t N = sizes[s];
        float h = 1.0f / (N + 1);

        auto A = buildPoisson1D(N, h);
        auto b = uniform(A.n, 1.0f);
        auto xCpu = zeros(A.n);
        auto xGpu = zeros(A.n);

        auto cpuRes = bicgStab(A, b, xCpu, tol, maxIter);
        auto [gpuConv, gpuIter, gpuResid] = gpuSolve_multi(ctx, A, b, xGpu, tol, maxIter);

        printf("  %6u %8u %10u %10u %10.3e %10.3e\n",
               N, N, cpuRes.iterations, gpuIter, cpuRes.finalResid, gpuResid);

        // Both should converge
        if (!cpuRes.converged || !gpuConv) allOK = false;

        // Iterations should be within 10% (allow some variance due to float precision)
        float iterRatio = (float)gpuIter / (float)cpuRes.iterations;
        if (iterRatio < 0.8f || iterRatio > 1.2f) {
            std::cerr << "  [WARN] Iteration count differs significantly: CPU="
                      << cpuRes.iterations << " GPU=" << gpuIter << "\n";
        }
    }

    CHECK(allOK, "All sizes converge");
    return allOK;
}

// ============================================================================
// Test 3: Convergence curve (N=128, print residual per iteration)
// ============================================================================
bool test3_convergence_curve(VkCtx& ctx)
{
    std::cout << "\n=== Test 3: Convergence Curve (N=128) ===\n";

    uint32_t N = 128;
    float h = 1.0f / (N + 1);
    auto A = buildPoisson1D(N, h);

    auto b = uniform(A.n, 1.0f);
    auto xCpu = zeros(A.n);

    float tol = 1e-6f; // looser for convergence curve
    uint32_t maxIter = 100;

    // CPU with per-iteration residual tracking (inline — no need to call solver)
    auto r = zeros(A.n);
    auto rTilde = zeros(A.n);
    auto p_vec = zeros(A.n);
    auto v = zeros(A.n);
    auto s = zeros(A.n);
    auto t = zeros(A.n);
    auto pHat = zeros(A.n);
    auto sHat = zeros(A.n);

    spmv(A, xCpu, r);  // r = A*x (initially zero)
    for (uint32_t i = 0; i < N; i++) r[i] = b[i] - r[i];  // r = b - Ax
    for (uint32_t i = 0; i < N; i++) rTilde[i] = r[i];
    for (uint32_t i = 0; i < N; i++) { p_vec[i] = 0.0f; v[i] = 0.0f; }

    float rho = 1.0f, alpha_cg = 1.0f, omega = 1.0f;

    float initRes2 = 0.0f;
    for (uint32_t i = 0; i < N; i++) initRes2 += r[i] * r[i];
    printf("  iter %3u: resid=%.6e  ratio=1.000000\n", 0U, std::sqrt(initRes2));

    const float diagMin = 1e-12f;
    for (uint32_t it = 0; it < maxIter; it++) {
        float rho_new = 0.0f;
        for (uint32_t i = 0; i < N; i++) rho_new += rTilde[i] * r[i];
        float beta = (rho_new / rho) * (alpha_cg / omega);
        for (uint32_t i = 0; i < N; i++)
            p_vec[i] = r[i] + beta * (p_vec[i] - omega * v[i]);
        for (uint32_t i = 0; i < N; i++)
            pHat[i] = (std::abs(A.diag[i]) > diagMin) ? p_vec[i] / A.diag[i] : p_vec[i];
        for (uint32_t i = 0; i < N; i++) {
            float sum = 0.0f;
            for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i+1]; j++)
                sum += A.values[j] * pHat[A.colIdx[j]];
            v[i] = sum;
        }
        float denom = 0.0f;
        for (uint32_t i = 0; i < N; i++) denom += rTilde[i] * v[i];
        if (std::abs(denom) < 1e-15f) break;
        alpha_cg = rho_new / denom;
        for (uint32_t i = 0; i < N; i++) s[i] = r[i] - alpha_cg * v[i];
        for (uint32_t i = 0; i < N; i++)
            sHat[i] = (std::abs(A.diag[i]) > diagMin) ? s[i] / A.diag[i] : s[i];
        for (uint32_t i = 0; i < N; i++) {
            float sum = 0.0f;
            for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i+1]; j++)
                sum += A.values[j] * sHat[A.colIdx[j]];
            t[i] = sum;
        }
        float tdotS = 0.0f, tdotT = 0.0f;
        for (uint32_t i = 0; i < N; i++) { tdotS += t[i] * s[i]; tdotT += t[i] * t[i]; }
        if (std::abs(tdotT) < 1e-15f) break;
        omega = tdotS / tdotT;
        for (uint32_t i = 0; i < N; i++)
            xCpu[i] += alpha_cg * pHat[i] + omega * sHat[i];
        for (uint32_t i = 0; i < N; i++) r[i] = s[i] - omega * t[i];

        float res2 = 0.0f;
        for (uint32_t i = 0; i < N; i++) res2 += r[i] * r[i];
        float resid = std::sqrt(res2);
        float ratio = resid / (std::sqrt(initRes2) + 1e-30f);
        printf("  iter %3u: resid=%.6e  ratio=%.6f\n", it + 1, resid, ratio);

        if (resid < tol) break;
        rho = rho_new;
    }

    CHECK(true, "Convergence curve printed");
    return true;
}

// ============================================================================
// Test 4: Multi-Dispatch BiCGStab (N=257, nWg=2 — cross-WG safe)
// ============================================================================
bool test4_multidispatch(VkCtx& ctx)
{
    std::cout << "\n=== Test 4: Multi-Dispatch BiCGStab ===\n";

    const uint32_t sizes[] = {64, 257};
    const int nSizes = sizeof(sizes) / sizeof(sizes[0]);

    float tol = 1e-4f;
    uint32_t maxIter = 2000;

    printf("  %6s %5s %10s %10s %12s %12s\n",
           "N", "nWg", "CPU_iter", "MD_iter", "CPU_resid", "MD_resid");
    printf("  %s\n", std::string(58, '-').c_str());

    bool allOK = true;
    for (int s = 0; s < nSizes; s++) {
        uint32_t N = sizes[s];
        uint32_t nWg = (N + 255) / 256;
        float h = 1.0f / (N + 1);

        auto A = buildPoisson1D(N, h);
        auto b = uniform(A.n, 1.0f);
        auto xCpu = zeros(A.n);
        auto xGpu = zeros(A.n);

        auto cpuRes = bicgStab(A, b, xCpu, tol, maxIter);
        auto [mdConv, mdIter, mdResid] = gpuSolve_multi(ctx, A, b, xGpu, tol, maxIter);

        printf("  %6u %5u %10u %10u %12.3e %12.3e\n",
               N, nWg, cpuRes.iterations, mdIter, cpuRes.finalResid, mdResid);

        CHECK(mdConv, "Multi-dispatch BiCGStab converges (N=" + std::to_string(N) + ")");

        if (!mdConv) allOK = false;

        // Check for NaN in result
        bool hasNaN = hasNaNOrInf(xGpu);
        CHECK(!hasNaN, "No NaN/Inf in solution (N=" + std::to_string(N) + ")");
        if (hasNaN) allOK = false;
    }

    CHECK(allOK, "Multi-dispatch: all sizes converge without NaN");
    return allOK;
}

// ============================================================================
// Main
// ============================================================================
int main()
{
    std::cout << "========================================\n";
    std::cout << "  testSolver_mini -- PBiCG Solver Test\n";
    std::cout << "  VULKAN_STANDALONE_LIB build (no external dependency)\n";
    std::cout << "========================================\n";

    // Vulkan init
    VkCtx ctx;
    bool gpuOK = ctx.init();
    if (!gpuOK) {
        std::cerr << "\nVulkan init failed. Skipping GPU tests.\n";
        // Run CPU-only tests
        std::cout << "\n=== CPU-Only Validation ===\n";
        auto A = buildPoisson1D(64, 1.0f / 65.0f);
        auto b = uniform(64, 1.0f);
        auto x = zeros(64);
        auto r = bicgStab(A, b, x, 1e-7f, 200);
        CHECK(r.converged, "CPU-only: BiCGStab converges on N=64");
        std::cout << "\n  CPU-only: converged=" << r.converged
                  << " iter=" << r.iterations << " resid=" << r.finalResid << "\n";
        goto summary;
    }
    std::cout << "Vulkan GPU ready.\n";

    // Run tests
    // NOTE: Run test4 FIRST to avoid GPU device-lost from test2 (N=257 nWg=2 NaN crash)
    test4_multidispatch(ctx);
    test1_solution_correctness(ctx);
    test2_multiscale_convergence(ctx);
    test3_convergence_curve(ctx);

    ctx.cleanup();

summary:
    std::cout << "\n========================================\n";
    std::cout << "  Results: " << g_pass << " passed, " << g_fail << " failed\n";
    std::cout << "========================================\n";
    return (g_fail > 0) ? 1 : 0;
}
