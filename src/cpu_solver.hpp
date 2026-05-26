// CpuSolver.H — CPU Reference Solvers (BiCGStab, CG)
//
// Part of VulkanSolver project.
//
// Provides:
//   1. bicgStab()       — BiCGStab with diagonal Jacobi preconditioner
//   2. conjugateGrad()  — Conjugate Gradient for SPD matrices
//
// All solvers operate on CsrMatrix (from CsrMatrix.H) and return SolverResult.
//
// Usage:
//   #include "CpuSolver.H"    // includes CsrMatrix.H transitively
//   auto A = buildPoisson1D(256, 1.0f/257.0f);
//   auto b = uniform(A.n, 1.0f);
//   auto x = zeros(A.n);
//   auto res = bicgStab(A, b, x, 1e-6f, 1000);

#ifndef CpuSolver_H
#define CpuSolver_H

#include "csr_matrix.hpp"   // CsrMatrix, spmv, SolverResult, zeros, etc.

// ============================================================================
// BiCGStab — Bi-Conjugate Gradient Stabilized with Diagonal Preconditioner
//
// Solves A·x = b using the BiCGStab algorithm (Van der Vorst, 1992).
// Preconditioner: M = diag(A)  (Jacobi / diagonal scaling).
//
// Algorithm reference:
//   Templates for the Solution of Linear Systems: Building Blocks for
//   Iterative Methods, R. Barrett et al., SIAM 1994.
//
// \param A        CSR matrix (symmetric positive definite preferred)
// \param b        Right-hand side vector (size n)
// \param x        [in/out] Initial guess / solution vector (size n)
// \param tol      Convergence tolerance on ||r||₂
// \param maxIter  Maximum iteration count
// \return         SolverResult with convergence status
// ============================================================================

inline SolverResult bicgStab(const CsrMatrix& A,
                             const std::vector<float>& b,
                             std::vector<float>& x,
                             float tol,
                             uint32_t maxIter)
{
    const uint32_t n = A.n;

    // Work vectors
    auto r      = zeros(n);     // residual r = b - Ax
    auto rTilde = zeros(n);     // shadow residual direction
    auto p      = zeros(n);     // search direction
    auto v      = zeros(n);     // A*p_hat
    auto s      = zeros(n);     // intermediate residual
    auto t      = zeros(n);     // A*s_hat
    auto pHat   = zeros(n);     // preconditioned p
    auto sHat   = zeros(n);     // preconditioned s
    auto AxTmp  = zeros(n);     // temp for SpMV output

    // --- Initial residual: r = b - A*x ---
    spmv(A, x, AxTmp);
    for (uint32_t i = 0; i < n; i++) r[i] = b[i] - AxTmp[i];
    for (uint32_t i = 0; i < n; i++) rTilde[i] = r[i];

    // BiCGStab scalars
    float rho   = 1.0f;
    float alpha = 1.0f;
    float omega = 1.0f;

    bool converged = false;
    uint32_t iter = 0;

    for (uint32_t it = 0; it < maxIter; it++) {
        iter++;

        // (a) rho_new = <r_tilde, r>
        float rhoNew = 0.0f;
        for (uint32_t i = 0; i < n; i++) rhoNew += rTilde[i] * r[i];

        // (b) beta = (rho_new/rho) * (alpha/omega)
        float beta = (rhoNew / rho) * (alpha / omega);

        // (c) p = r + beta * (p - omega*v)
        for (uint32_t i = 0; i < n; i++)
            p[i] = r[i] + beta * (p[i] - omega * v[i]);

        // (d) p_hat = M^{-1} * p  (diagonal preconditioner)
        const float diagMin = 1e-12f;
        for (uint32_t i = 0; i < n; i++)
            pHat[i] = (std::abs(A.diag[i]) > diagMin) ? p[i] / A.diag[i] : p[i];

        // (e) v = A * p_hat
        spmv(A, pHat, v);

        // (f) alpha = rho_new / <r_tilde, v>
        float denom = 0.0f;
        for (uint32_t i = 0; i < n; i++) denom += rTilde[i] * v[i];
        if (std::abs(denom) < 1e-15f) break;
        alpha = rhoNew / denom;

        // (g) s = r - alpha * v
        for (uint32_t i = 0; i < n; i++) s[i] = r[i] - alpha * v[i];

        // (h) s_hat = M^{-1} * s
        for (uint32_t i = 0; i < n; i++)
            sHat[i] = (std::abs(A.diag[i]) > diagMin) ? s[i] / A.diag[i] : s[i];

        // (i) t = A * s_hat
        spmv(A, sHat, t);

        // (j) omega = <t, s> / <t, t>
        float tdotS = 0.0f, tdotT = 0.0f;
        for (uint32_t i = 0; i < n; i++) { tdotS += t[i] * s[i]; tdotT += t[i] * t[i]; }
        if (std::abs(tdotT) < 1e-15f) break;
        omega = tdotS / tdotT;

        // (k) x += alpha * p_hat + omega * s_hat
        for (uint32_t i = 0; i < n; i++)
            x[i] += alpha * pHat[i] + omega * sHat[i];

        // (l) r = s - omega * t
        for (uint32_t i = 0; i < n; i++) r[i] = s[i] - omega * t[i];

        // (m) Check convergence: L2 norm of residual
        float resid = vecL2Norm(r);
        if (resid < tol) { converged = true; break; }

        rho = rhoNew;
    }

    // Compute final "true" residual (recompute from x to avoid drift)
    float finalResid = computeResidual(A, b, x, AxTmp);

    SolverResult result;
    result.converged  = converged;
    result.iterations = iter;
    result.finalResid = finalResid;
    return result;
}

// ============================================================================
// Conjugate Gradient — For Symmetric Positive Definite Systems
//
// Solves A·x = b using the CG algorithm (Hestenes & Stiefel, 1952).
// Preconditioner: diagonal (Jacobi). Falls back to vanilla CG when
// diagonal entries are near-zero.
//
// CG converges faster than BiCGStab for SPD systems but requires A to be
// symmetric positive definite.
// ============================================================================

inline SolverResult conjugateGrad(const CsrMatrix& A,
                                  const std::vector<float>& b,
                                  std::vector<float>& x,
                                  float tol,
                                  uint32_t maxIter)
{
    const uint32_t n = A.n;

    auto r     = zeros(n);
    auto z     = zeros(n);     // preconditioned residual
    auto p     = zeros(n);
    auto Ap    = zeros(n);

    // r = b - A*x
    spmv(A, x, Ap);
    for (uint32_t i = 0; i < n; i++) r[i] = b[i] - Ap[i];

    // z = M^{-1} * r (precondition)
    const float diagMin = 1e-12f;
    for (uint32_t i = 0; i < n; i++)
        z[i] = (std::abs(A.diag[i]) > diagMin) ? r[i] / A.diag[i] : r[i];
    for (uint32_t i = 0; i < n; i++) p[i] = z[i];  // p_0 = z_0

    float rz = 0.0f;
    for (uint32_t i = 0; i < n; i++) rz += r[i] * z[i];

    bool converged = false;
    uint32_t iter = 0;

    for (uint32_t it = 0; it < maxIter; it++) {
        iter++;

        // Ap = A * p
        spmv(A, p, Ap);

        // alpha = rz / <p, Ap>
        float pAp = 0.0f;
        for (uint32_t i = 0; i < n; i++) pAp += p[i] * Ap[i];
        if (std::abs(pAp) < 1e-30f) break;
        float alpha_cg = rz / pAp;

        // x += alpha * p;  r -= alpha * Ap
        for (uint32_t i = 0; i < n; i++) {
            x[i] += alpha_cg * p[i];
            r[i] -= alpha_cg * Ap[i];
        }

        // Check convergence
        float resid = vecL2Norm(r);
        if (resid < tol) { converged = true; break; }

        // z = M^{-1} * r (precondition)
        for (uint32_t i = 0; i < n; i++)
            z[i] = (std::abs(A.diag[i]) > diagMin) ? r[i] / A.diag[i] : r[i];

        float rzNew = 0.0f;
        for (uint32_t i = 0; i < n; i++) rzNew += r[i] * z[i];

        // beta = rzNew / rz
        float beta_cg = rzNew / rz;

        // p = z + beta * p
        for (uint32_t i = 0; i < n; i++)
            p[i] = z[i] + beta_cg * p[i];

        rz = rzNew;
    }

    // True final residual
    auto tmp = zeros(n);
    float finalResid = computeResidual(A, b, x, tmp);

    SolverResult result;
    result.converged  = converged;
    result.iterations = iter;
    result.finalResid = finalResid;
    return result;
}

#endif // CpuSolver_H
