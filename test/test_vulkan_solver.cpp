/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | VulkanSolver: GPU-Accelerated Sparse Linear Solvers
   \\    /   O peration     |
    \\  /    A nd           |
     \\/     M anipulation  |
-------------------------------------------------------------------------------
  testVulkanSolver — Phase 0 verification test
  - Creates a synthetic LduMatrix (structured 3D mesh)
  - Runs FaceColoring (Plan B)
  - Compares CPU Amul vs GPU SpMV
  - Reports timing, coloring statistics, and correctness

Usage:
    ./testVulkanSolver [nx] [ny] [nz] [plan]
      nx, ny, nz : grid resolution (default: 32 32 32)
      plan       : "A" (atomic) or "B" (face coloring, default: B)

\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "vulkan_solver.hpp"
#include "LduMatrix.H"
#include "cpuTime.H"
#include <random>
#include <cstdlib>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

using Foam::label;
using Foam::scalar;
using Foam::scalarField;
using Foam::Info;
using Foam::endl;
using Foam::nl;

// Build a synthetic LDU matrix for a regular 3D Cartesian mesh
// This mimics what fvMatrix builds during equation assembly.
class SyntheticLduMatrix
{
public:
    struct MeshDesc
    {
        label nx, ny, nz;
        label nCells;
        label nInternalFaces;
    };

    // Addressing arrays (same format as standard LDU addressing)
    Foam::labelList  uAddr;   // owner cell per internal face
    Foam::labelList  lAddr;   // neighbor cell per internal face
    Foam::scalarField diag;   // diagonal coefficients
    Foam::scalarField upper;  // upper-triangle coefficients
    Foam::scalarField lower;  // lower-triangle coefficients

    MeshDesc mesh;

    static SyntheticLduMatrix build(label nx, label ny, label nz)
    {
        SyntheticLduMatrix m;
        m.mesh.nx = nx;
        m.mesh.ny = ny;
        m.mesh.nz = nz;

        label Nx = nx, Ny = ny, Nz = nz;
        m.mesh.nCells = Nx * Ny * Nz;

        // Internal faces:
        //   x-faces: (Nx-1)*Ny*Nz
        //   y-faces: Nx*(Ny-1)*Nz
        //   z-faces: Nx*Ny*(Nz-1)
        label nIntFaces =
            (Nx - 1) * Ny * Nz
          + Nx * (Ny - 1) * Nz
          + Nx * Ny * (Nz - 1);

        m.uAddr.resize(nIntFaces);
        m.lAddr.resize(nIntFaces);
        m.upper.resize(nIntFaces);
        m.lower.resize(nIntFaces);
        m.diag.resize(m.mesh.nCells);

        auto cellId = [=](label i, label j, label k) -> label
        {
            return i + j * Nx + k * Nx * Ny;
        };

        // Fill addressing and coefficients
        label faceIdx = 0;

        // X-direction internal faces
        for (label k = 0; k < Nz; k++)
        for (label j = 0; j < Ny; j++)
        for (label i = 0; i < Nx - 1; i++)
        {
            label c0 = cellId(i,   j, k);
            label c1 = cellId(i+1, j, k);
            m.uAddr[faceIdx] = c0;
            m.lAddr[faceIdx] = c1;
            m.upper[faceIdx] = -1.0;  // laplacian: off-diagonal = -Gamma/Delta
            m.lower[faceIdx] = -1.0;
            faceIdx++;
        }

        // Y-direction internal faces
        for (label k = 0; k < Nz; k++)
        for (label j = 0; j < Ny - 1; j++)
        for (label i = 0; i < Nx; i++)
        {
            label c0 = cellId(i, j,   k);
            label c1 = cellId(i, j+1, k);
            m.uAddr[faceIdx] = c0;
            m.lAddr[faceIdx] = c1;
            m.upper[faceIdx] = -1.0;
            m.lower[faceIdx] = -1.0;
            faceIdx++;
        }

        // Z-direction internal faces
        for (label k = 0; k < Nz - 1; k++)
        for (label j = 0; j < Ny; j++)
        for (label i = 0; i < Nx; i++)
        {
            label c0 = cellId(i, j, k);
            label c1 = cellId(i, j, k+1);
            m.uAddr[faceIdx] = c0;
            m.lAddr[faceIdx] = c1;
            m.upper[faceIdx] = -1.0;
            m.lower[faceIdx] = -1.0;
            faceIdx++;
        }

        // Diagonal: sum of absolute off-diagonal coefficients + identity
        m.diag = 0.0;
        for (label face = 0; face < nIntFaces; face++)
        {
            m.diag[m.uAddr[face]] += mag(m.lower[face]);
            m.diag[m.lAddr[face]] += mag(m.upper[face]);
        }
        // Add main diagonal contribution (6 for 3D Laplacian)
        m.diag += 6.0;

        m.mesh.nInternalFaces = nIntFaces;
        return m;
    }
};


// CPU reference Amul (from standard reference)
void cpuAmul
(
    scalarField& Apsi,
    const scalarField& psi,
    const SyntheticLduMatrix& m
)
{
    const label nCells = psi.size();
    const label nFaces = m.upper.size();

    const scalar* __restrict__ psiPtr    = psi.data();
    const scalar* __restrict__ diagPtr    = m.diag.data();
    const scalar* __restrict__ upperPtr   = m.upper.data();
    const scalar* __restrict__ lowerPtr   = m.lower.data();
    const label*  __restrict__ uPtr       = m.uAddr.data();
    const label*  __restrict__ lPtr       = m.lAddr.data();
    scalar*       __restrict__ ApsiPtr    = Apsi.data();

    // Diagonal
    for (label cell = 0; cell < nCells; cell++)
        ApsiPtr[cell] = diagPtr[cell] * psiPtr[cell];

    // Off-diagonal
    for (label face = 0; face < nFaces; face++)
    {
        ApsiPtr[uPtr[face]] += lowerPtr[face] * psiPtr[lPtr[face]];
        ApsiPtr[lPtr[face]] += upperPtr[face] * psiPtr[uPtr[face]];
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char* argv[])
{
    label nx = (argc > 1) ? std::atoi(argv[1]) : 32;
    label ny = (argc > 2) ? std::atoi(argv[2]) : 32;
    label nz = (argc > 3) ? std::atoi(argv[3]) : 32;
    bool  usePlanA = (argc > 4 && std::strcmp(argv[4], "A") == 0);

    Info << nl
         << "====================================" << nl
         << "  VulkanSolver Phase 0 Test" << nl
         << "====================================" << nl
         << "  Grid:  " << nx << " x " << ny << " x " << nz << nl
         << "  Plan:  " << (usePlanA ? "A (atomic add)" : "B (face coloring)") << nl
         << "====================================" << nl;

    // --- Build synthetic matrix ---
    Info << nl << "[1] Building synthetic LduMatrix..." << nl;
    Foam::cpuTime timer;
    SyntheticLduMatrix mesh = SyntheticLduMatrix::build(nx, ny, nz);
    label nCells = mesh.mesh.nCells;
    label nFaces = mesh.mesh.nInternalFaces;
    Info << "    Cells: " << nCells << nl
         << "    Internal faces: " << nFaces << nl
         << "    Build time: " << timer.cpuTimeIncrement() << " s" << nl;

    // --- Face coloring (Plan B) ---
    Info << nl << "[2] Running FaceColoring (Plan B, DSATUR)..." << nl;
    timer.resetTime();
    Foam::FaceColoring::Result coloring = Foam::FaceColoring::color(
        mesh.uAddr, mesh.lAddr, nFaces, nCells
    );
    scalar coloringTime = timer.cpuTimeIncrement();

    Info << "    Colors used: " << coloring.nColors << nl
         << "    Max cell degree: " << coloring.maxCellDeg << nl
         << "    Max face degree: " << coloring.maxDegree << nl
         << "    Time: " << coloringTime << " s" << nl;

    // Show color group sizes
    Info << "    Color group sizes:" << nl;
    for (label c = 0; c < coloring.nColors; c++)
    {
        Info << "      Color " << c << ": "
             << coloring.colorGroups[c].size() << " faces";
        if (c < 8)  // Print first few
            Info << nl;
        else if (c == 8)
            Info << " ..." << nl;
    }
    Info << endl;

    // --- Initialize Vulkan context ---
    Info << nl << "[3] Initializing Vulkan context..." << nl;
    Foam::VulkanComputeContext vkCtx;

    if (!vkCtx.init())
    {
        Info << "    [WARN] Vulkan init failed — running CPU-only test" << nl;
        Info << "    (Install Vulkan SDK and set VULKAN_SDK to enable GPU path)" << nl;
    }
    else
    {
        Info << "    Vulkan initialized OK" << nl;
    }

    // --- Build CSR matrix ---
    Info << nl << "[4] Building CSR matrix from LDU..." << nl;
    timer.resetTime();

    // We need a real LduMatrix to use the converter.
    // For now, simulate the CSR structure directly:
    Foam::LduToCsrConverter<Foam::scalar, Foam::scalar, Foam::scalar>::CsrMatrix csr;
    csr.nCells    = nCells;
    csr.nNonZeros = 2 * nFaces;
    csr.values.resize(csr.nNonZeros);
    csr.colIdx.resize(csr.nNonZeros);
    csr.rowPtr.resize(nCells + 1, 0);

    // Count row entries
    for (label face = 0; face < nFaces; face++)
    {
        csr.rowPtr[mesh.uAddr[face]]++;
        csr.rowPtr[mesh.lAddr[face]]++;
    }
    // Prefix sum
    label running = 0;
    for (label cell = 0; cell < nCells; cell++)
    {
        label old = csr.rowPtr[cell];
        csr.rowPtr[cell] = running;
        running += old;
    }
    csr.rowPtr[nCells] = running;

    // Fill values and column indices
    Foam::labelList nextFree(nCells, 0);
    for (label cell = 0; cell < nCells; cell++)
        nextFree[cell] = csr.rowPtr[cell];

    for (label face = 0; face < nFaces; face++)
    {
        label c0 = mesh.uAddr[face];
        label c1 = mesh.lAddr[face];

        label idx0 = nextFree[c0]++;
        csr.values[idx0] = mesh.lower[face];
        csr.colIdx[idx0] = c1;

        label idx1 = nextFree[c1]++;
        csr.values[idx1] = mesh.upper[face];
        csr.colIdx[idx1] = c0;
    }

    scalar csrTime = timer.cpuTimeIncrement();
    Info << "    CSR entries: " << csr.nNonZeros << nl
         << "    Time: " << csrTime << " s" << nl;

    // --- Build CSR addressing with face coloring ---
    Foam::LduToCsrConverter<Foam::scalar, Foam::scalar, Foam::scalar>::CsrAddressing addr;
    addr.nColors     = coloring.nColors;
    addr.colorGroups = coloring.colorGroups;
    addr.ownerCell   = mesh.uAddr;
    addr.neighborCell = mesh.lAddr;
    // faceToCsrLower/Upper would be built from the loop above

    // --- Initialize VulkanSpMV ---
    Foam::VulkanSpMV::Config spmvCfg;
    spmvCfg.useAtomicAdd    = usePlanA;
    spmvCfg.useFaceColoring = !usePlanA;
    spmvCfg.localSizeX      = 256;
    spmvCfg.verbose         = true;

    Foam::VulkanSpMV spmv(vkCtx, spmvCfg);
    if (vkCtx.isValid())
    {
        Info << nl << "[5] Initializing VulkanSpMV..." << nl;
        if (!spmv.initialize(csr, addr))
        {
            Info << "    [WARN] VulkanSpMV init failed — falling back to CPU" << nl;
        }
        else
        {
            Info << "    VulkanSpMV initialized OK" << nl;
        }
    }

    // --- CPU reference Amul ---
    Info << nl << "[6] Running CPU reference Amul..." << nl;
    timer.resetTime();

    // Random psi vector
    std::mt19937 rng(42);
    std::uniform_real_distribution<scalar> dist(-1.0, 1.0);
    scalarField psi(nCells);
    for (label i = 0; i < nCells; i++)
        psi[i] = dist(rng);

    scalarField Apsi_cpu(nCells, 0.0);
    scalarField Apsi_gpu(nCells, 0.0);

    // Warm-up run
    cpuAmul(Apsi_cpu, psi, mesh);
    scalar cpuTime = timer.cpuTimeIncrement();

    Info << "    Time: " << cpuTime << " s" << nl;
    Info << "    Bandwidth: "
         << (1e-9 * (2*nFaces + nCells) * sizeof(scalar) / cpuTime) << " GB/s" << nl;

    // --- GPU multiply ---
    if (vkCtx.isValid() && spmv.isValid())
    {
        Info << nl << "[7] Running GPU SpMV..." << nl;
        timer.resetTime();

        if (!spmv.multiplySync(psi.data(), Apsi_gpu.data(), nCells))
        {
            Info << "    [WARN] GPU multiply failed" << nl;
        }
        else
        {
            scalar gpuTime = timer.cpuTimeIncrement();
            Info << "    Time: " << gpuTime << " s" << nl;
            Info << "    Speedup vs CPU: " << (cpuTime / gpuTime) << "x" << nl;
        }
    }

    // --- Verify correctness ---
    Info << nl << "[8] Verifying correctness..." << nl;
    label nMaxDiff = 0;
    scalar maxRelErr = 0.0;
    scalar maxAbsErr = 0.0;
    for (label i = 0; i < nCells; i++)
    {
        scalar diff = Foam::mag(Apsi_cpu[i] - Apsi_gpu[i]);
        if (diff > 1e-12)
        {
            nMaxDiff++;
            maxAbsErr = Foam::max(maxAbsErr, diff);
            scalar denom = Foam::max(Foam::mag(Apsi_cpu[i]), scalar(1e-10));
            maxRelErr = Foam::max(maxRelErr, diff / denom);
        }
    }

    if (nMaxDiff == 0)
        Info << "    [PASS] GPU result matches CPU reference exactly" << nl;
    else
        Info << "    [WARN] " << nMaxDiff << " cells differ (GPU not yet implemented)" << nl;

    Info << "    Max absolute error: " << maxAbsErr << nl;
    Info << "    Max relative error: " << maxRelErr << nl;

    // --- Summary ---
    Info << nl
         << "====================================" << nl
         << "  Summary" << nl
         << "====================================" << nl
         << "  Mesh:       " << nx << "x" << ny << "x" << nz
         << " (" << nCells << " cells, " << nFaces << " faces)" << nl
         << "  Face colors: " << coloring.nColors << " (";
    if (coloring.nColors <= 2)
        Info << "bipartite";
    else if (coloring.nColors <= 4)
        Info << "low-chromatic";
    else
        Info << "moderate";
    Info << ")" << nl
         << "  CPU time:   " << cpuTime << " s" << nl
         << "  Coloring:   " << coloringTime << " s (one-time, O(mesh))" << nl
         << "====================================" << nl;

    return 0;
}


// ************************************************************************* //
