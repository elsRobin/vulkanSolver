// CsrMatrix.H — Generic CSR Sparse Matrix + Mesh Builders
//
// Part of VulkanSolver project.
//
// Provides:
//   1. CsrMatrix          — Generic CSR sparse matrix storage + CPU SpMV
//   2. buildPoisson1D()   — Factory: 1D Poisson (-d²u/dx² = f) CSR matrix
//   3. SolverResult       — Unified solver result struct
//
// Usage:
//   #include "CsrMatrix.H"
//   auto A = buildPoisson1D(256, 1.0f/257.0f);
//   std::vector<float> y(A.n);
//   spmv(A, x, y);                       // y = A*x
//   float res = residualNorm2(A, b, x);  // ||b - Ax||₂

#ifndef CsrMatrix_H
#define CsrMatrix_H

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <iostream>

// ============================================================================
// CsrMatrix — Compressed Sparse Row Sparse Matrix (float, int32)
// ============================================================================
struct CsrMatrix {
    uint32_t                n = 0;        ///< Number of rows (= columns)
    std::vector<int32_t>    rowPtr;       ///< Row pointers (size n+1)
    std::vector<int32_t>    colIdx;       ///< Column indices (size nnz)
    std::vector<float>      values;       ///< Non-zero values (size nnz)
    std::vector<float>      diag;         ///< Diagonal entries (size n)

    /// Total non-zeros
    uint32_t nnz() const { return (uint32_t)values.size(); }

    /// NNZ in row i
    uint32_t rowNnz(uint32_t i) const {
        return (uint32_t)(rowPtr[i + 1] - rowPtr[i]);
    }

    /// Check matrix is well-formed (basic sanity)
    bool valid() const {
        if (n == 0 || rowPtr.size() != n + 1) return false;
        if (rowPtr[n] != (int32_t)nnz()) return false;
        if (colIdx.size() != nnz() || values.size() != nnz()) return false;
        if (diag.size() != n) return false;
        return true;
    }

    /// Print summary to stdout
    void printSummary(const char* name = "A") const {
        std::cout << "  [" << name << "] " << n << "×" << n
                  << " nnz=" << nnz()
                  << " density=" << (n > 0 ? (double)nnz()/((double)n*n) : 0.0)
                  << "\n";
    }
};

// ============================================================================
// CPU SpMV:  y = A * x
// ============================================================================
inline void spmv(const CsrMatrix& A,
                 const std::vector<float>& x,
                 std::vector<float>& y)
{
    uint32_t n = A.n;
    for (uint32_t i = 0; i < n; i++) {
        float sum = 0.0f;
        for (uint32_t j = (uint32_t)A.rowPtr[i]; j < (uint32_t)A.rowPtr[i + 1]; j++)
            sum += A.values[j] * x[A.colIdx[j]];
        y[i] = sum;
    }
}

// ============================================================================
// Residual:  r = b - A*x  (computed in-place into r)
// Returns L2 norm of residual.
// ============================================================================
inline float computeResidual(const CsrMatrix& A,
                             const std::vector<float>& b,
                             const std::vector<float>& x,
                             std::vector<float>& r)
{
    uint32_t n = A.n;
    spmv(A, x, r);               // r = A*x  (reuse r as temp)
    float res2 = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        r[i] = b[i] - r[i];      // r = b - A*x
        res2 += r[i] * r[i];
    }
    return std::sqrt(res2);
}

// ============================================================================
// L2 norm of a vector
// ============================================================================
inline float vecL2Norm(const std::vector<float>& v) {
    float s = 0.0f;
    for (uint32_t i = 0; i < v.size(); i++) s += v[i] * v[i];
    return std::sqrt(s);
}

// ============================================================================
// Check vector for NaN / Inf
// ============================================================================
inline bool hasNaNOrInf(const std::vector<float>& v) {
    for (uint32_t i = 0; i < v.size(); i++) {
        if (std::isnan(v[i]) || std::isinf(v[i])) return true;
    }
    return false;
}

// ============================================================================
// Solver Result — unified return type for all solvers
// ============================================================================
struct SolverResult {
    bool     converged  = false;
    uint32_t iterations = 0;
    float    finalResid = 0.0f;

    void print(const char* label = "") const {
        std::cout << "  [" << label << "] converged=" << converged
                  << " iter=" << iterations
                  << " resid=" << finalResid << "\n";
    }
};

// ============================================================================
// 1D Poisson Matrix Builder (Factory Function)
//
// Generates the CSR matrix for the 1D Poisson equation on [0,1]:
//   -d²u/dx² = f,  with Dirichlet BCs (u(0)=u(1)=0)
//
// Discretized with centered finite differences on a uniform grid of N
// interior points (excluding boundary nodes):
//   (2/h²)·u[i] - (1/h²)·u[i-1] - (1/h²)·u[i+1] = f[i]
//
// Matrix is symmetric positive definite, tridiagonal, with 2N-1 or 3N-2 nnz
// (N-1 interior rows have 3 entries, first/last have 2).
// ============================================================================

/// Build a 1D Poisson CSR matrix.
/// \param N   Number of interior grid points (matrix dimension)
/// \param h   Grid spacing h = 1/(N+1)
/// \return    Filled CsrMatrix ready for SpMV / solver use
inline CsrMatrix buildPoisson1D(uint32_t N, float h) {
    CsrMatrix A;
    A.n = N;
    A.rowPtr.resize(N + 1);

    // --- Pass 1: count NNZ per row ---
    uint32_t totalNnz = 0;
    A.rowPtr[0] = 0;
    for (uint32_t i = 0; i < N; i++) {
        int cnt = 2;                     // always diagonal + one off-diagonal
        if (i > 0 && i < N - 1) cnt++;  // interior: 3-point stencil
        totalNnz += cnt;
        A.rowPtr[i + 1] = totalNnz;
    }

    // --- Pass 2: fill CSR arrays ---
    A.colIdx.resize(totalNnz);
    A.values.resize(totalNnz);
    A.diag.resize(N);

    const float invH2 = 1.0f / (h * h);
    uint32_t pos = 0;

    for (uint32_t i = 0; i < N; i++) {
        // Lower diagonal (i > 0)
        if (i > 0) {
            A.colIdx[pos] = int32_t(i - 1);
            A.values[pos] = -invH2;
            pos++;
        }
        // Diagonal
        A.colIdx[pos] = int32_t(i);
        A.values[pos] = 2.0f * invH2;
        A.diag[i] = A.values[pos];
        pos++;
        // Upper diagonal (i < N-1)
        if (i < N - 1) {
            A.colIdx[pos] = int32_t(i + 1);
            A.values[pos] = -invH2;
            pos++;
        }
    }

    return A;
}

// ============================================================================
// Zero-vector factory
// ============================================================================
inline std::vector<float> zeros(uint32_t n) {
    return std::vector<float>(n, 0.0f);
}

/// Uniform vector (all elements = val)
inline std::vector<float> uniform(uint32_t n, float val = 1.0f) {
    return std::vector<float>(n, val);
}

#endif // CsrMatrix_H
